"""Enregistrement des parties et lecture des sessions sauvegardées.

Arborescence d'une session ::

    artifacts/sessions/2026-11-27_15-04-05_SuperTuxKart/
        session.json        métadonnées de session + index des images
        performance.csv     une ligne par image enregistrée
        original/f000001.png
        enhanced/f000001.png   même identifiant que l'original
        reprocessed/f000001_SPAN_x2.png   (traitements ultérieurs depuis l'historique)
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import datetime
import json
from pathlib import Path
import queue
import re
import threading
import time

import cv2

ROOT = Path(__file__).resolve().parents[1]
from desktop.paths import legacy_captures_dir, sessions_dir

SESSIONS_ROOT = sessions_dir()
LEGACY_ROOT = legacy_captures_dir()
FORMAT = "sup-eirb-session/1"
CSV_FIELDS = ["frame_id", "timestamp", "game", "model", "scale", "backend", "device",
              "input_width", "input_height", "output_width", "output_height",
              "capture_ms", "inference_ms", "network_ms", "latency_ms", "fps", "manual"]
PNG_FAST = [cv2.IMWRITE_PNG_COMPRESSION, 1]  # sans perte, compression rapide


def _iso(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp).astimezone().isoformat(timespec="milliseconds")


def _atomic_json(path: Path, payload) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    temporary.replace(path)


class SessionRecorder:
    """Écrit les paires original / super-résolu dans un thread dédié.

    ``offer`` est appelé depuis le thread d'inférence et ne bloque jamais : la
    file est bornée et les images excédentaires sont comptées puis ignorées.
    """

    def __init__(self, root: Path = SESSIONS_ROOT, queue_size: int = 12):
        self.root = Path(root)
        # File non bornée pour les messages de contrôle ; les images sont limitées à
        # ``queue_size`` en attente par un compteur : put() ne bloque jamais.
        self.queue: queue.Queue = queue.Queue()
        self.queue_size = queue_size
        self._pending_frames = 0
        self.interval = 1.0
        self.session: Path | None = None
        self.recording = False
        self.dropped = 0
        self.written = 0
        self.error: str | None = None
        self._next_at = 0.0
        self._counter = 0
        self._lock = threading.Lock()
        self._worker = threading.Thread(target=self._write_loop, name="recorder", daemon=True)
        self._worker.start()
        self._state: dict | None = None

    # -- contrôle (thread de l'interface) ----------------------------------
    def start(self, game: str, settings: dict) -> Path:
        with self._lock:
            self._finish_locked()
            self.session = self._new_folder(game)
            self.recording = True
            self._counter = 0
            self._next_at = 0.0
            self.dropped = 0
            self._put(("open", self.session, game, settings, time.time()), force=True)
            return self.session

    def stop(self) -> None:
        with self._lock:
            self._finish_locked()

    def _finish_locked(self):
        if self.session is not None:
            self._put(("close", self.session, time.time()), force=True)
        self.session = None
        self.recording = False

    def set_interval(self, seconds: float) -> None:
        self.interval = max(0.0, float(seconds))

    def _new_folder(self, game: str) -> Path:
        safe = re.sub(r"[^A-Za-z0-9_-]+", "_", game).strip("_") or "session"
        base = self.root / f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_{safe}"
        path, suffix = base, 1
        while path.exists():
            suffix += 1
            path = base.with_name(f"{base.name}_{suffix}")
        return path

    # -- alimentation -----------------------------------------------------
    def offer(self, result, game: str, now: float | None = None) -> bool:
        """Enregistrement périodique (thread d'inférence)."""
        now = time.perf_counter() if now is None else now
        with self._lock:
            if not self.recording or now < self._next_at:
                return False
            # Échéancier régulier : la cadence demandée est tenue en moyenne même si les
            # images SR arrivent à un rythme qui ne tombe pas pile sur l'intervalle.
            behind = now - self._next_at
            self._next_at = (self._next_at if 0 <= behind < self.interval else now) + self.interval
            return self._enqueue(result, game, manual=False)

    def capture(self, result, game: str) -> bool:
        """Capture manuelle : ouvre une session si aucun enregistrement n'est actif."""
        with self._lock:
            if self.session is None:
                self.session = self._new_folder(game)
                self._counter = 0
                self._put(("open", self.session, game, {"manual_only": True}, time.time()),
                          force=True)
            return self._enqueue(result, game, manual=True)

    def _enqueue(self, result, game, manual) -> bool:
        self._counter += 1
        frame_id = f"f{self._counter:06d}"
        item = ("frame", self.session, frame_id, result, game, manual)
        if not self._put(item):
            self._counter -= 1
            self.dropped += 1
            return False
        return True

    def _put(self, item, force=False) -> bool:
        if item is not None and item[0] == "frame":
            if self._pending_frames >= self.queue_size:
                return False  # disque en retard : image ignorée, le jeu n'attend jamais
            self._pending_frames += 1
        self.queue.put_nowait(item)
        return True

    # -- écriture (thread dédié) ------------------------------------------
    def _write_loop(self):
        states: dict[Path, dict] = {}
        while True:
            item = self.queue.get()
            try:
                if item is None:
                    for path in list(states):
                        self._close(states.pop(path), time.time())
                    return
                kind, path = item[0], item[1]
                if kind == "open":
                    _, _, game, settings, started = item
                    states[path] = self._open(path, game, settings, started)
                elif kind == "close":
                    if path in states:
                        self._close(states.pop(path), item[2])
                elif kind == "frame":
                    with self._lock:
                        self._pending_frames -= 1
                    if path in states:
                        self._write_frame(states[path], *item[2:])
            except Exception as exc:  # disque plein, droits…
                self.error = f"Enregistrement : {exc}"
            finally:
                self.queue.task_done()

    def _open(self, path: Path, game, settings, started) -> dict:
        (path / "original").mkdir(parents=True, exist_ok=True)
        (path / "enhanced").mkdir(exist_ok=True)
        csv_file = open(path / "performance.csv", "w", newline="")
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        state = {"path": path, "csv": csv_file, "writer": writer, "dirty": 0,
                 "meta": {"format": FORMAT, "game": game, "started": _iso(started),
                          "ended": None, "settings": settings, "frames": []}}
        _atomic_json(path / "session.json", state["meta"])
        return state

    def _write_frame(self, state, frame_id, result, game, manual):
        path = state["path"]
        original = result.frame.image
        output = result.output
        original_rel = f"original/{frame_id}.png"
        enhanced_rel = f"enhanced/{frame_id}.png"
        if not cv2.imwrite(str(path / original_rel), original, PNG_FAST):
            raise OSError(f"écriture impossible : {path / original_rel}")
        if not cv2.imwrite(str(path / enhanced_rel), output, PNG_FAST):
            raise OSError(f"écriture impossible : {path / enhanced_rel}")
        timings = result.timings
        record = {
            "id": frame_id, "original": original_rel, "enhanced": enhanced_rel,
            "timestamp": _iso(result.frame.wall_time), "game": game,
            "model": result.spec.method, "scale": result.spec.scale,
            "backend": result.spec.backend, "device": result.device,
            "input_size": [int(original.shape[1]), int(original.shape[0])],
            "output_size": [int(output.shape[1]), int(output.shape[0])],
            "capture_ms": round(result.frame.capture_ms, 3),
            "inference_ms": round(result.inference_ms, 3),
            "network_ms": round(float(timings.get("network_ms", result.inference_ms)), 3),
            "latency_ms": round(result.latency_ms, 3), "fps": round(result.fps, 2),
            "manual": bool(manual),
        }
        if getattr(result, "fallback", ""):
            record["fallback"] = result.fallback  # bicubique de secours, modèle indisponible
        if "capture_size" in timings:
            record["capture_size"] = timings["capture_size"]  # fenêtre avant réduction éventuelle
        if "remote_input" in timings:
            record["remote_input_size"] = timings["remote_input"]
        state["meta"]["frames"].append(record)
        state["writer"].writerow({
            "frame_id": frame_id, "timestamp": record["timestamp"], "game": game,
            "model": record["model"], "scale": record["scale"], "backend": record["backend"],
            "device": record["device"], "input_width": record["input_size"][0],
            "input_height": record["input_size"][1], "output_width": record["output_size"][0],
            "output_height": record["output_size"][1], "capture_ms": record["capture_ms"],
            "inference_ms": record["inference_ms"], "network_ms": record["network_ms"],
            "latency_ms": record["latency_ms"], "fps": record["fps"], "manual": int(manual)})
        state["csv"].flush()
        self.written += 1
        state["dirty"] += 1
        if state["dirty"] >= 10:  # index JSON à jour même en cas d'arrêt brutal
            _atomic_json(path / "session.json", state["meta"])
            state["dirty"] = 0

    def _close(self, state, ended):
        meta = state["meta"]
        meta["ended"] = _iso(ended)
        frames = meta["frames"]
        if frames:
            meta["summary"] = {
                "frames": len(frames),
                "mean_inference_ms": round(sum(f["inference_ms"] for f in frames) / len(frames), 3),
                "mean_latency_ms": round(sum(f["latency_ms"] for f in frames) / len(frames), 3),
                "mean_fps": round(sum(f["fps"] for f in frames) / len(frames), 2),
                "dropped": self.dropped,
            }
        state["csv"].close()
        _atomic_json(state["path"] / "session.json", meta)

    def flush(self, timeout: float = 10.0) -> None:
        deadline = time.time() + timeout
        while self.queue.unfinished_tasks and time.time() < deadline:
            time.sleep(0.02)

    def close(self, timeout: float = 10.0) -> None:
        self.stop()
        self.queue.put(None)
        self._worker.join(timeout)


# --------------------------------------------------------------------------
# Lecture des sessions (onglet Historique)
# --------------------------------------------------------------------------

@dataclass
class SavedFrame:
    id: str
    original: Path
    enhanced: Path | None
    meta: dict = field(default_factory=dict)


@dataclass
class SavedSession:
    path: Path
    title: str
    game: str
    started: str
    frames: list[SavedFrame]
    legacy: bool = False


def load_session(path: Path) -> SavedSession:
    path = Path(path)
    meta_path = path / "session.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text())
        frames = [SavedFrame(f["id"], path / f["original"],
                             path / f["enhanced"] if f.get("enhanced") else None, f)
                  for f in meta.get("frames", []) if (path / f["original"]).is_file()]
        return SavedSession(path, path.name, meta.get("game", "?"), meta.get("started", ""),
                            frames)
    # Ancien format : originaux seuls dans artifacts/captures/<date>/.
    originals = sorted(path.glob("*.png"))
    frames = [SavedFrame(p.stem, p, None, {}) for p in originals]
    return SavedSession(path, path.name, "capture (ancien format)", path.name, frames, legacy=True)


def list_sessions(root: Path = SESSIONS_ROOT, legacy_root: Path = LEGACY_ROOT) -> list[Path]:
    paths = []
    for base in (root, legacy_root):
        if base.is_dir():
            paths.extend(p for p in base.iterdir() if p.is_dir())
    return sorted(paths, key=lambda p: p.name, reverse=True)
