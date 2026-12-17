"""Mesures en partie réelle, mode jeu plein écran (X11) : SuperTuxKart, SuperTux, Xonotic, Warfork.

    .venv/bin/python scripts/soak_test.py --game xonotic --size 960x540 --method U-Net --minutes 1

Le jeu est lancé par l'application, le mode jeu est activé et de vraies entrées
sont injectées par XTest pendant toute la durée (avancer, tourner ; jeux 3D :
mouvements de souris = caméra).  Mesures : FPS de capture, d'inférence (images
SR produites) et réellement affichés ; latence par étape (capture, attente,
inférence, affichage) et totale capture -> écran (médiane, p95) ; CPU et RAM de
Sup-Eirb et du jeu ; GPU NVIDIA (utilisation, VRAM) ; réactivité de l'interface.
Enregistrement facultatif (--record-rate).  Option : secours bicubique quand le
serveur distant est injoignable.  Aucune valeur estimée.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from desktop import games
from desktop.engines import EngineSpec
from desktop.main_window import MainWindow, setup_logging


def percentile(values, q):
    return round(float(np.percentile(values, q)), 2) if len(values) else None


class GpuSampler(threading.Thread):
    def __init__(self, pid):
        super().__init__(daemon=True)
        self.pid, self.rows, self.stop = pid, [], threading.Event()

    def run(self):
        while not self.stop.wait(2.0):
            try:
                total = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                        "--format=csv,noheader,nounits"], capture_output=True,
                                       text=True, timeout=5).stdout.split(",")
                apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                       "--format=csv,noheader,nounits"], capture_output=True,
                                      text=True, timeout=5).stdout.splitlines()
                own = sum(int(line.split(",")[1]) for line in apps
                          if line.split(",")[0].strip() == str(self.pid))
                self.rows.append({"util": int(total[0]), "vram_total": int(total[1]),
                                  "vram_process": own})
            except Exception:
                pass


def rss_mib(pid="self"):
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return 0.0


def cpu_ticks(pid="self"):
    """Temps CPU (utilisateur + système) d'un processus, en tops d'horloge."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return int(fields[11]) + int(fields[12])
    except (OSError, IndexError, ValueError):
        return 0


def pids_by_name(name: str) -> set[int]:
    """Processus dont le nom (comm, 15 caractères) correspond : jeux lancés par Steam."""
    found = set()
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            try:
                if (entry / "comm").read_text().strip() == name[:15]:
                    found.add(int(entry.name))
            except OSError:
                pass
    return found


class CpuSampler(threading.Thread):
    """CPU de Sup-Eirb, du jeu (processus et descendants) et du système, RAM du jeu."""

    def __init__(self, game_pids):
        super().__init__(daemon=True)
        self.game_pids, self.rows, self.stop = game_pids, [], threading.Event()
        self.hz, self.cores = os.sysconf("SC_CLK_TCK"), os.cpu_count() or 1

    @staticmethod
    def _system():
        values = [int(v) for v in Path("/proc/stat").read_text().split("\n")[0].split()[1:]]
        return sum(values), values[3] + values[4]  # total, inactif (idle + iowait)

    def run(self):
        last_t, last_self = time.perf_counter(), cpu_ticks()
        pids = self.game_pids()
        last_game = {pid: cpu_ticks(pid) for pid in pids}
        last_sys = self._system()
        while not self.stop.wait(2.0):
            now, own = time.perf_counter(), cpu_ticks()
            pids = self.game_pids()
            game = {pid: cpu_ticks(pid) for pid in pids}
            total, idle = self._system()
            span = (now - last_t) * self.hz
            self.rows.append({
                "sup_eirb_pct": 100 * (own - last_self) / span,  # 100 % = un cœur
                "jeu_pct": 100 * sum(game[p] - last_game.get(p, game[p]) for p in game) / span,
                "systeme_pct": 100 * (1 - (idle - last_sys[1]) / max(1, total - last_sys[0])),
                "jeu_rss_mib": sum(rss_mib(p) for p in pids)})
            last_t, last_self, last_game, last_sys = now, own, game, (total, idle)


def interactive_checks(window, d, key, pump, overlay_set_frame, frozen, method):
    """Focus, souris confinée, absence de boucle de capture, jeu réactif, SR on/off."""
    from Xlib import X
    from Xlib.ext import xtest
    from desktop.x11 import X11Connection
    checks = {}
    game = window.game_window
    focus = d.get_input_focus().focus
    focus_id = focus.id if hasattr(focus, "id") else int(focus)
    chain, w = set(), d.create_resource_object("window", focus_id)
    try:
        while w and w.id != d.screen().root.id:
            chain.add(w.id)
            w = w.query_tree().parent
    except Exception:
        pass
    checks["focus_clavier_au_jeu"] = game.xid in chain or focus_id == game.xid
    connection = X11Connection()
    x, y, width, height = window.play.game_rect
    inside = True
    for dx, dy in ((4000, 0), (0, 4000), (-4000, 0), (0, -4000)):
        xtest.fake_input(d, X.MotionNotify, detail=1, x=dx, y=dy)
        d.sync()
        pump(0.1)
        px, py = connection.pointer()
        inside &= x <= px < x + width and y <= py < y + height
    checks["souris_confinee_au_jeu"] = bool(inside)
    under = d.screen().root.query_pointer().child
    checks["fenetre_sous_le_pointeur"] = hex(under.id) if under else None
    connection.close()
    # Boucle de capture : la surcouche affiche du magenta pur pendant 1,5 s ; aucune image
    # capturée du jeu ne doit en contenir.
    magenta = np.zeros((window.play.overlay.widget.height(), window.play.overlay.widget.width(), 3), np.uint8)
    magenta[:, :] = (255, 0, 255)
    frozen[0] = True
    overlay_set_frame(magenta, "")
    pump(0.3)
    worst, seen, end = 0.0, 0, time.time() + 1.5
    while time.time() < end:
        pump(0.02)
        frame = window.last_frame
        if frame is not None:
            image = frame.image
            share = float(np.mean((image[:, :, 0] > 230) & (image[:, :, 1] < 30) & (image[:, :, 2] > 230)))
            worst, seen = max(worst, share), seen + 1
    frozen[0] = False
    checks["boucle_de_capture"] = {"images_verifiees": seen, "part_max_magenta": round(worst, 5),
                                   "absente": worst < 0.001}
    # Le jeu réagit aux touches réelles (XTest) : les images capturées changent.
    before = window.last_frame.image.copy()
    key("Escape", True); pump(0.08); key("Escape", False); pump(1.0)
    after = window.last_frame.image.copy()
    key("Escape", True); pump(0.08); key("Escape", False); pump(1.0)  # referme le menu
    checks["jeu_reactif_au_clavier"] = float(np.mean(np.abs(after.astype(np.int16) - before))) > 1.0
    # SR on/off pendant le jeu : vrai raccourci global Ctrl+F6.
    def ctrl_f6():
        key("Control_L", True); key("F6", True); pump(0.05); key("F6", False); key("Control_L", False)
        pump(1.5)
        return window.last_result.spec.method if window.last_result else None
    off = ctrl_f6()
    on = ctrl_f6()
    checks["sr_on_off"] = {"apres_premier_appui": off, "apres_second_appui": on,
                           "ok": off == "Original" and on == method}
    checks["mode_jeu_toujours_actif"] = window.play.active
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--minutes", type=float, default=10)
    parser.add_argument("--game", choices=("supertuxkart", "supertux", "xonotic", "warfork"),
                        default="supertuxkart")
    parser.add_argument("--record-rate", type=float, default=0.0,
                        help="intervalle d'enregistrement en secondes (0 = sans enregistrement)")
    parser.add_argument("--screenshot", type=Path, default=None,
                        help="enregistre la fenêtre Sup-Eirb (vue côte à côte) dans ce fichier PNG")
    parser.add_argument("--no-fallback", action="store_true", help="sans test du secours bicubique")
    parser.add_argument("--size", default="640x360", help="résolution source (fenêtre du jeu)")
    parser.add_argument("--no-checks", action="store_true", help="sans contrôles clavier (session verrouillée)")
    parser.add_argument("--method", default="U-Net")
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--backend", default="cuda")
    parser.add_argument("--remote", default=os.environ.get("SUP_EIRB_REMOTE",
                                                           "http://127.0.0.1:18000"))
    parser.add_argument("--output", default=str(ROOT / "artifacts" / "performance" /
                                                "soak_test.json"))
    args = parser.parse_args()
    log_path = setup_logging()
    app = QApplication([])
    window = MainWindow(args.remote)
    window.show()
    if args.game == "supertuxkart":
        stk = next(g for g in games.builtin_games() if g.name == "SuperTuxKart")
        race = games.Game("SuperTuxKart (course)", stk.command + ["-R", "--laps=999", "--numkarts=4"],
                          stk.window_class, stk.size_args, stk.flatpak_id, builtin=True)
        drive, turns = "Up", ("Left", "Right")
    elif args.game == "supertux":
        race = next(g for g in games.builtin_games() if g.name == "SuperTux")
        drive, turns = "Right", ("space", "Up")  # carte du monde / niveau : avancer, sauter
    elif args.game == "xonotic":
        # Partie locale hors ligne contre 3 robots, fenêtrée à la taille source, vsync désactivée.
        script = Path(os.environ.get("XONOTIC_DIR", Path.home() / "Games/Xonotic")) / "xonotic-linux-sdl.sh"
        race = games.Game("Xonotic", [str(script), "+set", "bot_number", "3", "+set", "g_maplist", "stormkeep",
                                      "+map", "stormkeep"], r"(?i)xonotic",
                          ["+vid_fullscreen", "0", "+vid_width", "{w}", "+vid_height", "{h}", "+vid_vsync", "0"])
        drive, turns = "w", ("a", "d")
    else:
        # Warfork (Steam) : partie locale contre des robots, sans serveur en ligne.
        race = games.Game("Warfork", ["flatpak", "run", "com.valvesoftware.Steam", "-applaunch", "671610",
                                      "+set", "g_numbots", "3", "+map", os.environ.get("WARFORK_MAP", "wfdm1")],
                          r"(?i)warfork|steam_app_671610\b",
                          ["+set", "vid_fullscreen", "0", "+set", "vid_width", "{w}",
                           "+set", "vid_height", "{h}", "+set", "r_swapinterval", "0"])
        drive, turns = "w", ("a", "d")
    camera = args.game in ("xonotic", "warfork")
    window.games.insert(0, race)
    window.game_combo.insertItem(0, race.name)
    window.game_combo.setCurrentIndex(0)
    width, height = map(int, args.size.split("x"))
    window.input_width.setValue(width)
    window.input_height.setValue(height)

    results, beats = [], []
    last_beat = [time.perf_counter()]
    original = window.inference.on_result

    def collect(result):
        results.append((result.done_at, result.latency_ms, bool(result.fallback),
                        result.frame.image.shape[1], result.spec.method, result.inference_ms,
                        result.frame.capture_ms, result.output.shape[1], result.output.shape[0]))
        original(result)

    window.inference.on_result = collect
    displayed = []
    play_set_frame = window.play.set_frame

    frozen = [False]

    def on_display(image, hud=""):
        if frozen[0]:
            return  # test de boucle de capture : la surcouche garde l'image de contrôle
        if window.last_result is not None:
            now = time.perf_counter()
            displayed.append((now, (now - window.last_result.frame.captured_at) * 1000,
                              (now - window.last_result.done_at) * 1000))
        play_set_frame(image, hud)

    window.play.set_frame = on_display

    def beat():
        now = time.perf_counter()
        beats.append((now - last_beat[0]) * 1000)
        last_beat[0] = now

    timer = QTimer()
    timer.timeout.connect(beat)
    timer.start(10)

    def pump(seconds):
        end = time.time() + seconds
        while time.time() < end:
            app.processEvents()
            time.sleep(0.001)

    report = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "log": str(log_path),
              "spec": f"{args.method} x{args.scale} ({args.backend})", "source": args.size,
              "jeu": args.game, "enregistrement_intervalle_s": args.record_rate}
    sampler = GpuSampler(os.getpid())
    from Xlib import X, XK, display as xdisplay
    from Xlib.ext import xtest
    d = xdisplay.Display()
    held = set()

    def key(name, down):
        code = d.keysym_to_keycode(getattr(XK, "XK_" + name))
        xtest.fake_input(d, X.KeyPress if down else X.KeyRelease, code)
        d.sync()
        (held.add if down else held.discard)(name)

    try:
        window.launch_game()
        end = time.time() + 60
        while window.capture is None and time.time() < end:
            pump(0.1)
        if window.capture is None:
            raise RuntimeError("Jeu non détecté : " + window.status.text())
        selector = window.selector
        selector.method.setCurrentText(args.method)
        selector.backend.setCurrentIndex(selector.backend.findData(args.backend))
        selector.scale.setCurrentIndex(selector.scale.findData(args.scale))
        window._spec_changed()
        if args.record_rate > 0:
            index = window.record_rate.findData(args.record_rate)
            if index < 0:
                raise RuntimeError(f"Fréquence d'enregistrement indisponible : {args.record_rate} s")
            window.record_rate.setCurrentIndex(index)
            window.record_button.setChecked(True)
        pump(15 if camera else 8)  # partie lancée (carte chargée), modèle chargé
        if args.screenshot:  # interface réelle, jeu en cours : vue côte à côte
            window.set_view_mode("side")
            window.mode_buttons["side"].setChecked(True)
            pump(2)
            args.screenshot.parent.mkdir(parents=True, exist_ok=True)
            window.grab().save(str(args.screenshot))
            window.set_view_mode("enhanced")
            window.mode_buttons["enhanced"].setChecked(True)
        window.toggle_play()
        pump(1)
        if not window.play.active:
            raise RuntimeError("Mode jeu non activé.")
        if args.game == "warfork":  # Warfork s'ouvre sur le menu d'équipe : Échap -> spectateur libre
            key("Escape", True); pump(0.08); key("Escape", False); pump(1.0)
        if not args.no_checks:
            report["controles"] = interactive_checks(window, d, key, pump, play_set_frame, frozen,
                                                     args.method)
            if camera:  # mouvement de souris réel -> la caméra du jeu tourne
                before = window.last_frame.image.copy()
                for _ in range(10):
                    xtest.fake_input(d, X.MotionNotify, detail=1, x=40, y=0)
                    d.sync()
                    pump(0.03)
                pump(0.5)
                after = window.last_frame.image.copy()
                report["controles"]["camera_souris"] = float(np.mean(np.abs(
                    after.astype(np.int16) - before))) > 2.0
            print(json.dumps(report["controles"], ensure_ascii=False), flush=True)
        sampler.start()
        game_name = {"supertuxkart": "supertuxkart", "supertux": "supertux2",
                     "xonotic": "xonotic-linux64-sdl", "warfork": "warfork.x86_64"}[args.game]

        def game_pids():
            pids = window.process.pids() if window.process and window.process.running() else set()
            return pids | (pids_by_name(game_name) if game_name else set())

        cpu = CpuSampler(game_pids)
        report["processus_jeu"] = game_name
        cpu.start()
        start_index, start_capture = len(results), window.capture.index
        capture_ref = window.capture
        started = time.perf_counter()
        rss_start = rss_mib()
        key(drive, True)
        turn = 0
        while time.perf_counter() - started < args.minutes * 60:
            # Fin de partie : la fenêtre du jeu a disparu (avec Steam, la commande de lancement
            # se termine aussitôt alors que le jeu continue).
            if window.capture is None:
                report["arret_du_jeu_s"] = round(time.perf_counter() - started, 1)
                break  # mesures conservées jusqu'à l'arrêt (fin de course, fermeture)
            turn += 1
            side = turns[turn % 2]
            key(side, True)
            pump(0.4)
            key(side, False)
            if camera:  # balayage de caméra à la souris (va-et-vient)
                for _ in range(8):
                    xtest.fake_input(d, X.MotionNotify, detail=1, x=30 if turn % 2 else -30, y=0)
                    d.sync()
                    pump(0.05)
                pump(0.8)
            else:
                pump(1.2)
        elapsed = time.perf_counter() - started
        key(drive, False)
        sampler.stop.set()
        cpu.stop.set()
        rows = results[start_index:]
        times = np.array([r[0] for r in rows])
        per_second = np.histogram(times, bins=np.arange(started, started + int(elapsed) + 1))[0]
        latencies = [r[1] for r in rows]
        shown_rows = [row for row in displayed if row[0] >= started]
        shown = [row[1] for row in shown_rows]
        inference = [r[5] for r in rows]
        waits = [max(0.0, r[1] - r[5]) for r in rows]
        gpu, cpu_rows = sampler.rows, cpu.rows

        def mean(key):
            return round(statistics.mean(r[key] for r in cpu_rows), 1) if cpu_rows else None
        report.update({
            "duree_s": round(elapsed, 1),
            "images_sr": len(rows),
            "fps_moyen": round(len(rows) / elapsed, 2),
            "fps_min_1s": int(per_second.min()), "fps_p5_1s": percentile(per_second, 5),
            "secondes_sous_30fps": int((per_second < 30).sum()),
            "fps_capture": round(((window.capture or capture_ref).index - start_capture) / elapsed, 2),
            "fps_affiches": round(len(shown_rows) / elapsed, 2),
            "sorties": sorted({f"{r[7]}x{r[8]}" for r in rows}),
            "etapes_ms_mediane": {
                "capture": percentile([r[6] for r in rows], 50),
                "attente_avant_inference": percentile(waits, 50),
                "inference": percentile(inference, 50),
                "affichage": percentile([row[2] for row in shown_rows], 50)},
            "etapes_ms_p95": {
                "capture": percentile([r[6] for r in rows], 95),
                "attente_avant_inference": percentile(waits, 95),
                "inference": percentile(inference, 95),
                "affichage": percentile([row[2] for row in shown_rows], 95)},
            "cpu_sup_eirb_pct_coeur": mean("sup_eirb_pct"), "cpu_jeu_pct_coeur": mean("jeu_pct"),
            "cpu_systeme_pct": mean("systeme_pct"), "coeurs": os.cpu_count(),
            "ram_jeu_mib_max": round(max((r["jeu_rss_mib"] for r in cpu_rows), default=0), 1),
            "latence_sr_ms_mediane": percentile(latencies, 50),
            "latence_sr_ms_p95": percentile(latencies, 95),
            "latence_affichage_ms_mediane": percentile(shown, 50),
            "latence_affichage_ms_p95": percentile(shown, 95),
            "entrees": sorted({r[3] for r in rows}),
            "images_secours_bicubique": sum(r[2] for r in rows),
            "ui_tick_ms_p99": percentile(beats[-len(per_second) * 100:], 99),
            "ui_tick_ms_max": round(max(beats[-len(per_second) * 100:]), 1),
            "gpu_util_moyenne": round(statistics.mean(g["util"] for g in gpu), 1) if gpu else None,
            "gpu_util_max": max((g["util"] for g in gpu), default=None),
            "vram_processus_mib_max": max((g["vram_process"] for g in gpu), default=None),
            "vram_totale_mib_max": max((g["vram_total"] for g in gpu), default=None),
            "rss_debut_mib": round(rss_start, 1), "rss_fin_mib": round(rss_mib(), 1),
            "enregistrement": {"ecrites": window.recorder.written,
                               "ignorees": window.recorder.dropped,
                               "erreur": window.recorder.error},
            "jeu_toujours_actif": window.capture is not None,
        })
        print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
        if args.no_fallback:
            return
        # Secours : serveur injoignable -> bicubique, sans arrêter le jeu ni l'application.
        window.remote_edit.setText("http://127.0.0.1:9")
        window.check_remote()
        pump(1)
        window.inference.set_spec(EngineSpec("U-Net", 2, "remote"))
        mark = len(results)
        pump(10)
        fallback_rows = results[mark:]
        report["secours"] = {
            "images": len(fallback_rows),
            "toutes_bicubiques": bool(fallback_rows) and all(r[2] for r in fallback_rows),
            "fps": round(len(fallback_rows) / 10, 1),
            "message": window.status.text(),
            "jeu_actif": window.capture is not None, "mode_jeu_actif": window.play.active,
        }
        print("secours", report["secours"], flush=True)
    except Exception as exc:
        report["erreur"] = repr(exc)
        print("ERREUR", exc, flush=True)
    finally:
        for name in list(held):
            key(name, False)
        sampler.stop.set()
        if window.play.active:
            window.play.stop("")
        window.record_button.setChecked(False)
        if window.process is not None:
            window.process.stop()
        import signal
        for pid in pids_by_name({"xonotic": "xonotic-linux64-sdl", "warfork": "warfork.x86_64"}.get(args.game, "")):
            try:  # jeu lancé par Steam : pas un descendant du processus lancé
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
        window.shutdown()
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False))
        print("Rapport :", output)


if __name__ == "__main__":
    main()
