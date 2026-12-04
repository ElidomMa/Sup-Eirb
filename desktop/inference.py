"""Worker d'inférence : un seul thread possède les modèles et le contexte CUDA."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import queue
import threading
import time
import traceback

import numpy as np

from desktop.capture import Frame, LatestSlot
import cv2

from desktop.engines import EngineCache, EngineSpec, is_out_of_memory, release_cuda_cache


log = logging.getLogger("sup-eirb.inference")

# Paliers de résolution d'entrée pour le mode « Auto » (même rapport 16:9).
AUTO_LADDER = [(640, 360), (560, 315), (480, 270), (400, 225), (320, 180)]
AUTO = "auto"


def limit_size(image: np.ndarray, limit: tuple[int, int] | None) -> np.ndarray:
    """Réduit l'image (sans déformation) pour qu'elle tienne dans ``limit``."""
    if limit is None:
        return image
    height, width = image.shape[:2]
    ratio = min(limit[0] / width, limit[1] / height)
    if ratio >= 1:
        return image
    size = (max(2, round(width * ratio)), max(2, round(height * ratio)))
    return cv2.resize(image, size, interpolation=cv2.INTER_CUBIC)


@dataclass
class Result:
    frame: Frame
    output: np.ndarray
    spec: EngineSpec
    device: str
    timings: dict
    done_at: float  # time.perf_counter()
    fps: float = 0.0
    fallback: str = ""  # raison si le modèle neuronal est indisponible (bicubique de secours)

    @property
    def inference_ms(self) -> float:
        return float(self.timings.get("inference_ms", 0.0))

    @property
    def latency_ms(self) -> float:
        """Capture terminée -> image super-résolue disponible."""
        return (self.done_at - self.frame.captured_at) * 1000


@dataclass
class Job:
    """Traitement ponctuel (historique) prioritaire sur le flux en direct."""
    image: np.ndarray
    spec: EngineSpec
    callback: object  # callable(Result | None, str | None)
    tag: object = None
    submitted_at: float = field(default_factory=time.perf_counter)


class ConnectionPending(Exception):
    """Connexion distante en cours : bicubique en attendant."""


class InferenceWorker(threading.Thread):
    def __init__(self, frames: LatestSlot, results: LatestSlot, remote_url: str,
                 on_result=None, on_status=None):
        super().__init__(name="inference", daemon=True)
        self.frames = frames
        self.results = results
        self.cache = EngineCache(remote_url)
        self.on_result = on_result
        self.on_status = on_status
        self.jobs: queue.Queue[Job] = queue.Queue(maxsize=4)
        self.stop_event = threading.Event()
        self._spec: EngineSpec | None = None
        self._spec_lock = threading.Lock()
        self._failed: tuple[EngineSpec, float] | None = None
        self._released = None
        self._connecting: dict = {}
        self._done: list[float] = []
        self.processed = 0
        self.last: Result | None = None
        # Taille maximale de l'entrée du modèle (None : fenêtre du jeu telle quelle).
        # Taille d'entrée choisie par l'utilisateur ; « auto » seulement si demandé explicitement.
        self.max_input: tuple[int, int] | None | str = (640, 360)
        self.target_fps = 30.0
        self.auto_step = 0
        self.fallback_reason = ""
        self._auto_checked = time.perf_counter()
        self._pending: Frame | None = None

    # -- commandes depuis l'interface ------------------------------------
    def set_spec(self, spec: EngineSpec | None) -> None:
        with self._spec_lock:
            self._spec = spec
            self._failed = None
            self.fallback_reason = ""
            self._pending = None
            self._done.clear()
        self.frames.wake()

    @property
    def spec(self) -> EngineSpec | None:
        with self._spec_lock:
            return self._spec

    def submit(self, job: Job) -> bool:
        try:
            self.jobs.put_nowait(job)
        except queue.Full:
            return False
        self.frames.wake()
        return True

    def set_remote_url(self, url: str, options: dict | None = None) -> None:
        self.submit_control(lambda: self._reset_remote(url, options))

    def submit_control(self, action) -> None:
        self.submit(Job(np.empty((0, 0, 3), np.uint8), None, action))

    def _reset_remote(self, url, options=None):
        for spec in [s for s in self.cache.engines if s.backend == "remote"]:
            self.cache.engines.pop(spec).close()
        self.cache.remote_url = url
        if options is not None:
            self.cache.remote_options = options

    @property
    def fps(self) -> float:
        done = self._done
        if len(done) < 2 or time.perf_counter() - done[-1] > 2.0:
            return 0.0
        return (len(done) - 1) / (done[-1] - done[0])

    # -- boucle ----------------------------------------------------------
    def _status(self, kind: str, message: str) -> None:
        if self.on_status is not None:
            self.on_status(kind, message)

    def _connect_remote(self, spec: EngineSpec):
        """Connexion DeepEIRB en arrière-plan : le flux n'est jamais figé pendant l'attente."""
        state = self._connecting.get(spec)
        if state is None:
            state = self._connecting[spec] = {"engine": None, "error": None}

            def connect():
                try:
                    from desktop.engines import create_engine
                    state["engine"] = create_engine(spec, self.cache.remote_url,
                                                    self.cache.remote_options)
                except Exception as exc:
                    state["error"] = exc

            threading.Thread(target=connect, name="ws-connect", daemon=True).start()
            if not self.fallback_reason:  # pendant une panne, le message d'erreur reste affiché
                self._status("loading", f"Connexion à DeepEIRB pour {spec.label}…")
        if state["error"] is not None:
            del self._connecting[spec]
            raise state["error"]
        if state["engine"] is None:
            raise ConnectionPending()
        del self._connecting[spec]
        self.cache.engines[spec] = state["engine"]
        self._status("ready", f"{spec.label} prêt sur {state['engine'].device}")
        return state["engine"]

    def _engine(self, spec: EngineSpec):
        if spec.backend == "remote" and spec.method not in ("Original", "Bicubique") \
                and spec not in self.cache.engines:
            return self._connect_remote(spec)
        if spec not in self.cache.engines:
            self._status("loading", f"Chargement de {spec.label} ({spec.backend})…")
            engine = self.cache.get(spec)
            self._status("ready", f"{spec.label} prêt sur {engine.device}")
            return engine
        return self.cache.get(spec)

    @property
    def input_limit(self):
        return AUTO_LADDER[self.auto_step] if self.max_input == AUTO else self.max_input

    def _adapt(self):
        """Mode Auto : vise ``target_fps`` en ajustant la taille d'entrée par paliers."""
        now = time.perf_counter()
        if self.max_input != AUTO or now - self._auto_checked < 1.5 or len(self._done) < 8:
            return
        self._auto_checked = now
        fps = self.fps
        if fps < self.target_fps * 0.9 and self.auto_step < len(AUTO_LADDER) - 1:
            self.auto_step += 1
            self._done.clear()
        elif fps > self.target_fps * 1.35 and self.auto_step > 0:
            self.auto_step -= 1
            self._done.clear()

    def _limited(self, frame: Frame) -> Frame:
        image = limit_size(frame.image, self.input_limit)
        if image is frame.image:
            return frame
        # L'original enregistré est l'entrée réelle du modèle ; la taille capturée est notée.
        limited = Frame(image, frame.index, frame.captured_at, frame.wall_time, frame.capture_ms)
        limited.capture_size = frame.image.shape[1::-1]
        return limited

    def _run(self, frame: Frame, spec: EngineSpec, limit=True) -> Result:
        engine = self._engine(spec)
        capture_size = getattr(frame, "capture_size", frame.image.shape[1::-1])
        if limit:
            frame = self._limited(frame)
            capture_size = getattr(frame, "capture_size", capture_size)
        try:
            output, timings = engine.process(frame.image)
        except Exception as exc:
            if not is_out_of_memory(exc):
                raise
            # Mémoire GPU saturée : on libère les autres modèles et on réessaie une fois.
            self.cache.keep_only(spec)
            try:
                output, timings = engine.process(frame.image)
            except Exception as again:
                release_cuda_cache()
                if is_out_of_memory(again):
                    height, width = frame.image.shape[:2]
                    raise RuntimeError(f"mémoire GPU insuffisante pour {width}×{height} : "
                                       "réduisez l'entrée SR ou la fenêtre du jeu.") from again
                raise
        timings["capture_size"] = list(capture_size)
        return Result(frame, output, spec, engine.device, timings, time.perf_counter())

    def _run_job(self, job: Job) -> None:
        if job.spec is None:  # action de contrôle exécutée dans ce thread
            job.callback()
            return
        frame = Frame(job.image, 0, time.perf_counter(), time.time(), 0.0)
        try:
            result = self._run(frame, job.spec, limit=False)
        except Exception as exc:
            job.callback(None, f"{job.spec.label} : {exc}", job.tag)
            return
        job.callback(result, None, job.tag)

    def _publish(self, result: Result, spec: EngineSpec) -> None:
        if spec != self.spec:
            return  # modèle changé pendant le calcul : résultat obsolète
        self._done = (self._done + [result.done_at])[-30:]
        result.fps = self.fps
        self.processed += 1
        self.last = result
        self.results.put(result)
        if self.on_result is not None:
            self.on_result(result)
        self._adapt()

    def _fallback(self, frame: Frame, spec: EngineSpec, reason: str) -> None:
        """Bicubique au même facteur : le jeu et l'affichage continuent sans le réseau."""
        frame = self._limited(frame)
        started = time.perf_counter()
        height, width = frame.image.shape[:2]
        output = cv2.resize(frame.image, (width * spec.scale, height * spec.scale),
                            interpolation=cv2.INTER_CUBIC)
        timings = {"inference_ms": (time.perf_counter() - started) * 1000,
                   "capture_size": list(getattr(frame, "capture_size", (width, height)))}
        result = Result(frame, output, spec, "CPU (bicubique de secours)", timings,
                        time.perf_counter(), fallback=reason)
        self._publish(result, spec)

    def _fail(self, spec: EngineSpec, exc: Exception) -> None:
        self._failed = (spec, time.perf_counter())
        message = f"{spec.label} indisponible : {exc}"
        if message != self.fallback_reason:
            self.fallback_reason = message
            self._status("error", f"{message} — interpolation bicubique en attendant "
                                  "(nouvel essai toutes les 3 s).")

    def _stream_step(self, spec: EngineSpec, engine) -> None:
        """Backend distant en flux : envoi et réception se chevauchent."""
        frame = self.frames.take(timeout=0.002 if engine.inflight else 0.05)
        if frame is not None:
            self._pending = frame  # seule la plus récente attend
        if self._pending is not None and engine.can_submit():
            frame, self._pending = self._limited(self._pending), None
            engine.submit(frame)
        for frame, output, timings in engine.drain(timeout=0.002):
            timings["capture_size"] = list(getattr(frame, "capture_size",
                                                   frame.image.shape[1::-1]))
            self._publish(Result(frame, output, spec, engine.device, timings,
                                 time.perf_counter()), spec)
            if self.fallback_reason:
                self.fallback_reason = ""
                self._status("ready", f"{spec.label} rétabli sur {engine.device}")

    def run(self):
        try:
            while not self.stop_event.is_set():
                try:
                    self._run_job(self.jobs.get_nowait())
                    continue
                except queue.Empty:
                    pass
                spec = self.spec
                engine = self.cache.engines.get(spec) if spec else None
                if engine is not None and getattr(engine, "stream", False):
                    try:
                        self._stream_step(spec, engine)
                    except Exception as exc:
                        log.warning("flux distant %s : %s", spec.label, exc)
                        self.cache.engines.pop(spec, None)
                        engine.close()
                        self._fail(spec, exc)
                    continue
                frame = self.frames.take(timeout=0.1)
                spec = self.spec
                if frame is None or spec is None:
                    continue
                failed = self._failed
                if failed and failed[0] == spec and time.perf_counter() - failed[1] < 3.0:
                    self._fallback(frame, spec, self.fallback_reason)  # nouvel essai après 3 s
                    continue
                if self._released != spec:
                    release_cuda_cache()  # activations de l'ancien modèle/taille rendues au GPU
                    self._released = spec
                try:
                    engine = self._engine(spec)
                    if getattr(engine, "stream", False):
                        self._pending = frame
                        continue
                    result = self._run(frame, spec)
                except ConnectionPending:
                    self._fallback(frame, spec, "connexion à DeepEIRB en cours")
                    continue
                except Exception as exc:
                    log.exception("inférence %s", spec.label)
                    self._fail(spec, exc)
                    self._fallback(frame, spec, self.fallback_reason)
                    continue
                if self.fallback_reason:
                    self.fallback_reason = ""
                    self._status("ready", f"{spec.label} rétabli sur {result.device}")
                self._publish(result, spec)
        finally:
            self.cache.close()

    def stop(self, timeout: float = 5.0):
        self.stop_event.set()
        self.frames.wake()
        if self.is_alive():
            self.join(timeout)
