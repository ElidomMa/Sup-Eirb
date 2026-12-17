import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import stream_protocol
from desktop import games
from desktop.capture import Frame, LatestSlot
from desktop.engines import EngineCache, EngineSpec, scales_for
from desktop.inference import AUTO_LADDER, InferenceWorker, Result, limit_size
from desktop.recorder import SessionRecorder, list_sessions, load_session
from desktop.x11 import WindowInfo
from desktop.play import hotkey_label


def window(xid, wm_class="", pid=None, width=640, height=360, title="titre"):
    return WindowInfo(xid, title, wm_class, pid, 0, 0, width, height, True)


class ProtocolTests(unittest.TestCase):
    def test_lossless_codecs_roundtrip(self):
        image = np.random.default_rng(0).integers(0, 256, (37, 53, 3), dtype=np.uint8)
        for codec in ("png", "raw"):
            data = stream_protocol.encode(image, codec)
            np.testing.assert_array_equal(stream_protocol.decode(data, codec), image)

    def test_jpeg_is_close_and_message_framing(self):
        image = stream_protocol.validation_image()
        decoded = stream_protocol.decode(stream_protocol.encode(image, "jpeg", 95), "jpeg")
        self.assertLess(np.mean(np.abs(decoded.astype(int) - image)), 8)  # image bruitée (σ = 6)
        header, payload = stream_protocol.unpack(stream_protocol.pack({"id": 7}, b"abc"))
        self.assertEqual((header["id"], bytes(payload)), (7, b"abc"))


class PipelineTests(unittest.TestCase):
    def test_latest_slot_keeps_only_newest(self):
        slot = LatestSlot()
        for i in range(50):
            slot.put(i)
        self.assertEqual(slot.take(), 49)
        self.assertEqual(slot.replaced, 49)
        self.assertIsNone(slot.take(timeout=0.01))

    def test_limit_size_keeps_aspect_and_never_enlarges(self):
        image = np.zeros((638, 857, 3), np.uint8)
        small = limit_size(image, (640, 360))
        self.assertEqual(small.shape[:2], (360, 484))
        self.assertIs(limit_size(small, (640, 360)), small)
        self.assertIs(limit_size(small, None), small)

    def test_auto_mode_lowers_then_raises_input_size(self):
        worker = InferenceWorker(LatestSlot(), LatestSlot(), "http://127.0.0.1:1")
        worker.max_input = "auto"
        start = worker.auto_step
        now = time.perf_counter()
        worker._done = [now - 1 + i * 0.1 for i in range(10)]  # ~10 FPS < 30
        worker._auto_checked = 0
        worker._adapt()
        self.assertEqual(worker.auto_step, start + 1)
        worker._done = [now - 0.2 + i * 0.02 for i in range(10)]  # ~50 FPS
        worker._auto_checked = 0
        worker._adapt()
        self.assertEqual(worker.input_limit, AUTO_LADDER[start])
        worker.cache.close()


class WindowMatchTests(unittest.TestCase):
    def test_quit_hotkey_label_uses_control_shift(self):
        self.assertEqual(hotkey_label("F12", "quit"), "Ctrl+Maj+F12")
        self.assertEqual(hotkey_label("F9", "capture"), "Ctrl+F9")

    def test_steam_shortcut_is_detected_as_launcher_handoff(self):
        steam_game = games.Game("Firewatch", ["steam", "steam://rungameid/2680190"])
        direct_game = games.Game("Jeu", ["/usr/bin/jeu"])
        self.assertTrue(games.launches_via_steam(steam_game))
        self.assertFalse(games.launches_via_steam(direct_game))

    def test_steam_game_window_is_matched_by_title(self):
        game = games.Game("Firewatch", ["steam", "steam://rungameid/2680190"])
        firewatch = window(5, pid=999, title="Firewatch")
        self.assertIs(games.match_window([firewatch], game, set(), {5}, 100), firewatch)

    def test_steam_launcher_window_is_not_matched_as_game(self):
        game = games.Game("Firewatch", ["steam", "steam://rungameid/2680190"])
        launcher = window(6, wm_class="steam", pid=50, title="Steam")
        self.assertIsNone(games.match_window([launcher], game, {50}, set(), 100))

    def test_steam_launcher_pid_does_not_beat_game_title(self):
        game = games.Game("Firewatch", ["steam", "steam://rungameid/2680190"])
        launcher = window(6, wm_class="steam", pid=50, title="Steam")
        firewatch = window(7, wm_class="fw.x86_64.fw.x86_64", pid=51, title="Firewatch")
        self.assertIs(games.match_window([launcher, firewatch], game, {50, 51}, set(), 100),
                      firewatch)

    def test_browser_tab_open_before_launch_is_not_the_game(self):
        game = games.Game("Firewatch", ["steam", "steam://rungameid/2680190"])
        tab = window(8, wm_class="Navigator.firefox", pid=60, title="Firewatch - Wikipédia")
        self.assertIsNone(games.match_window([tab], game, set(), {8}, 100))
    def test_priority_pid_then_class_then_unique_new_window(self):
        game = games.Game("Jeu", ["jeu"], window_class=r"(?i)supertuxkart")
        own = window(1, "python3", pid=100)
        old = window(2, "firefox", pid=5)
        by_class = window(3, "supertuxkart.supertuxkart", pid=2)
        self.assertIs(games.match_window([own, old, by_class], game, {50}, {1, 2}, 100), by_class)
        by_pid = window(4, "autre", pid=50)
        self.assertIs(games.match_window([by_class, by_pid], game, {50}, set(), 100), by_pid)
        custom = games.Game("Perso", ["perso"])
        new = window(5, "perso", pid=999)
        self.assertIs(games.match_window([own, old, new], custom, set(), {1, 2}, 100), new)
        self.assertIsNone(games.match_window([own, old], custom, set(), {1, 2}, 100))

    def test_launcher_popup_is_not_taken_for_the_game(self):
        # Steam affiche « Launching… » avant le jeu : seule nouvelle fenêtre, mais pas le jeu.
        game = games.Game("Warfork", ["steam"], window_class=r"(?i)steam_app_671610\b|Warfork")
        popup = window(7, "steamwebhelper.steam", pid=300)
        self.assertIsNone(games.match_window([popup], game, set(), set(), 100))
        real = window(8, "warfork.x86_64.warfork.x86_64", pid=301)
        self.assertIs(games.match_window([popup, real], game, set(), set(), 100), real)

    def test_own_windows_are_never_selected(self):
        game = games.Game("Jeu", ["jeu"], window_class=".*")
        self.assertIsNone(games.match_window([window(1, "sup", pid=42)], game, {42}, set(), 42))

    def test_custom_games_persist(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "games.json"
            game = games.game_from_executable("/bin/true", "--foo 'a b'")
            games.save_custom_games([game], path)
            loaded = games.load_custom_games(path)
            self.assertEqual(loaded[0].command, ["/usr/bin/true", "--foo", "a b"])
            self.assertEqual(loaded[0].launch_command((640, 360)), loaded[0].command)


class RemoteCatalogTests(unittest.TestCase):
    def test_scales_follow_server_catalog(self):
        info = {"scale": 2, "models": ["U-Net", "SPAN"],
                "stream": {"models": {"U-Net": [2, 3, 4], "SPAN": [2]}}}
        self.assertEqual(scales_for("U-Net", "remote", info), (2, 3, 4))
        self.assertEqual(scales_for("ESPCN", "remote", info), ())
        self.assertEqual(scales_for("SPAN", "remote", None), ())
        legacy = {"scale": 3, "models": ["U-Net", "SPAN"]}
        self.assertEqual(scales_for("SPAN", "remote", legacy), (3,))
        self.assertEqual(scales_for("Bicubique", "remote", None), (2, 3, 4))

    def test_engine_cache_loads_once_and_limits_gpu_models(self):
        created = []

        class Fake:
            def __init__(self, spec):
                self.spec, self.closed = spec, False
                created.append(self)

            def close(self):
                self.closed = True

        with patch("desktop.engines.create_engine", lambda spec, *a: Fake(spec)):
            cache = EngineCache(gpu_capacity=2)
            specs = [EngineSpec(m, 2, "cuda") for m in ("U-Net", "SPAN", "EDSR")]
            first = cache.get(specs[0])
            self.assertIs(cache.get(specs[0]), first)
            for spec in specs[1:]:
                cache.get(spec)
            self.assertTrue(first.closed)
            self.assertEqual(len(created), 3)


def fake_result(index, spec=EngineSpec("U-Net", 2, "cuda")):
    image = np.full((18, 32, 3), index, np.uint8)
    frame = Frame(image, index, time.perf_counter(), time.time(), 1.0)
    output = cv2.resize(image, (64, 36))
    return Result(frame, output, spec, "test", {"inference_ms": 5.0, "network_ms": 4.0},
                  time.perf_counter() + 0.01, fps=20.0)


class RecorderTests(unittest.TestCase):
    def test_session_files_metadata_and_history(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "sessions"
            recorder = SessionRecorder(root)
            try:
                path = recorder.start("Super Jeu", {"model": "U-Net"})
                recorder.set_interval(0.5)
                self.assertTrue(recorder.offer(fake_result(1), "Super Jeu", now=10.0))
                self.assertFalse(recorder.offer(fake_result(2), "Super Jeu", now=10.2))
                self.assertTrue(recorder.offer(fake_result(3), "Super Jeu", now=10.6))
                self.assertTrue(recorder.capture(fake_result(4), "Super Jeu"))
                recorder.stop()
                recorder.flush()
            finally:
                recorder.close()
            meta = json.loads((path / "session.json").read_text())
            self.assertEqual([f["id"] for f in meta["frames"]], ["f000001", "f000002", "f000003"])
            self.assertEqual(meta["frames"][2]["manual"], True)
            self.assertIsNotNone(meta["ended"])
            for record in meta["frames"]:
                original = cv2.imread(str(path / record["original"]))
                enhanced = cv2.imread(str(path / record["enhanced"]))
                self.assertEqual(list(original.shape[1::-1]), record["input_size"])
                self.assertEqual(list(enhanced.shape[1::-1]), record["output_size"])
                for key in ("game", "model", "scale", "backend", "timestamp", "inference_ms",
                            "latency_ms", "fps"):
                    self.assertIn(key, record)
            # Pixel exact : PNG sans perte.
            np.testing.assert_array_equal(cv2.imread(str(path / "original/f000002.png")),
                                          np.full((18, 32, 3), 3, np.uint8))
            rows = (path / "performance.csv").read_text().splitlines()
            self.assertEqual(len(rows), 4)
            session = load_session(path)
            self.assertEqual(len(session.frames), 3)
            self.assertEqual(session.frames[0].enhanced, path / "enhanced/f000001.png")
            self.assertEqual(list_sessions(root, Path(folder) / "none"), [path])

    def test_legacy_capture_folder_is_readable(self):
        with tempfile.TemporaryDirectory() as folder:
            cv2.imwrite(str(Path(folder) / "00000001.png"), np.zeros((4, 4, 3), np.uint8))
            session = load_session(Path(folder))
            self.assertTrue(session.legacy)
            self.assertIsNone(session.frames[0].enhanced)


class WebSocketServerTests(unittest.TestCase):
    def test_stream_endpoint_answers_latest_frame(self):
        try:
            from fastapi.testclient import TestClient
            import inference_server
        except Exception as exc:  # serveur sans dépendances
            self.skipTest(str(exc))

        def fake_infer(header, payload, received_at):
            image = stream_protocol.decode(payload, header["codec"])
            output = cv2.resize(image, None, fx=header["scale"], fy=header["scale"])
            return stream_protocol.encode(output, header["out_codec"]), {"server_ms": 1.0,
                                                                         "infer_ms": 0.5}

        app = inference_server.FastAPI()
        app.add_api_websocket_route("/ws", inference_server.stream)
        image = np.random.default_rng(1).integers(0, 256, (20, 30, 3), dtype=np.uint8)
        with patch.object(inference_server, "_stream_infer", fake_infer):
            with TestClient(app).websocket_connect("/ws") as socket:
                header = {"id": 1, "model": "U-Net", "scale": 2, "codec": "png",
                          "out_codec": "png"}
                socket.send_bytes(stream_protocol.pack(header, stream_protocol.encode(image, "png")))
                reply, payload = stream_protocol.unpack(socket.receive_bytes())
        self.assertEqual(reply["id"], 1)
        self.assertEqual(stream_protocol.decode(payload, "png").shape, (40, 60, 3))



class CatalogTests(unittest.TestCase):
    def test_catalog_is_team_models_and_bicubic_reference(self):
        from desktop.engines import HORS_CATALOGUE, METHODS
        self.assertEqual(METHODS, ("Original", "Bicubique", "U-Net", "U-Net v2", "SPAN", "EDSR"))
        self.assertEqual(HORS_CATALOGUE, ("ESPCN", "Sup-EirbNet Tiny", "Sup-EirbNet Fast",
                                          "Sup-EirbNet Quality"))

    def test_team_models_are_installed_with_expected_scales(self):
        from desktop.engines import local_scales
        expected = {"U-Net": (2, 3, 4), "U-Net v2": (4,), "SPAN": (2, 3, 4), "EDSR": (2, 3, 4),
                    "Bicubique": (2, 3, 4)}
        for method, scales in expected.items():
            with self.subTest(method=method):
                self.assertEqual(tuple(sorted(local_scales(method))), scales)

    def test_profiles_only_use_catalog_models(self):
        from desktop.engines import METHODS
        from desktop.pages import PROFILES, profile_choice
        for profile in PROFILES[:-1]:
            with self.subTest(profile=profile):
                self.assertIn(profile_choice(profile)[0], METHODS)


if __name__ == "__main__":
    unittest.main()


class SteamLibraryTests(unittest.TestCase):
    def test_flatpak_steam_game_is_launched_through_flatpak_and_matched_by_class(self):
        import os
        from desktop import library
        with tempfile.TemporaryDirectory() as home:
            apps = Path(home, ".var/app/com.valvesoftware.Steam/.local/share/Steam/steamapps")
            apps.mkdir(parents=True)
            (apps / "libraryfolders.vdf").write_text('"libraryfolders" {}')
            (apps / "appmanifest_671610.acf").write_text('"AppState" { "appid" "671610" "name" "Warfork" }')
            (apps / "appmanifest_1070560.acf").write_text(
                '"AppState" { "appid" "1070560" "name" "Steam Linux Runtime 1.0 (scout)" }')
            with patch.dict(os.environ, {"HOME": home}):
                items = library.steam_games()
        self.assertEqual([i.name for i in items], ["Warfork"])
        self.assertEqual(items[0].command, ["flatpak", "run", "com.valvesoftware.Steam",
                                            "steam://rungameid/671610"])
        import re
        pattern = re.compile(items[0].window_class)
        self.assertTrue(pattern.search("warfork"))
        self.assertTrue(pattern.search("steam_app_671610"))
        self.assertFalse(pattern.search("steam_app_6716100"))
