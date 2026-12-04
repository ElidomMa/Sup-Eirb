"""Vérification Qt : paires, saturation, navigation et libération mémoire."""

import argparse
import json
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox

from capture import Window
from interface import MainWindow


class SlowProcessor:
    device = "cpu"
    use_half = False

    def __init__(self, name, scale, calls):
        self.name, self.scale, self.calls = name, scale, calls

    def upscale(self, image):
        self.calls.append((self.name, id(image), image.shape))
        time.sleep(0.06)
        return cv2.resize(image, None, fx=self.scale, fy=self.scale), 60.0

    def close(self):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    app = QApplication.instance() or QApplication([])
    heartbeats = []
    heartbeat = QTimer()
    heartbeat.timeout.connect(lambda: heartbeats.append(time.perf_counter()))
    heartbeat.start(10)

    def wait(condition, timeout=60):
        deadline = time.perf_counter() + timeout
        while not condition():
            app.processEvents()
            if time.perf_counter() > deadline:
                raise AssertionError("Délai dépassé : " + window.status.text())
            time.sleep(0.002)
        app.processEvents()

    calls = []
    factory = (None if args.real else patch("interface.create_processor",
               side_effect=lambda name, scale: SlowProcessor(name, scale, calls)))
    if factory:
        factory.start()
    window = MainWindow(("U-Net", "SPAN"), 2)
    window.show()
    wait(lambda: window.processors is not None and window.future is None)
    window.timer.stop()
    assert window.history.limit == 100 and len(window.history) == 0
    assert not window.history_slider.isEnabled()
    image = cv2.imread("test_data/HR/0801.png")
    assert image is not None
    window.sync_mode = True
    window._accept_capture(image)
    wait(lambda: window.last_displayed_sequence == window.sequence)
    assert window.displayed_frames == (window.sequence, window.sequence)
    entry = list(window.history)[-1]
    assert entry.frame == window.sequence
    assert entry.result_1 is window.left.pixels and entry.result_2 is window.right.pixels
    assert entry.low_resolution.shape == (180, 320, 3)
    initial = len(calls)
    for _ in range(5):
        window._schedule_workers(window.latest_frame)
    assert window.future is None and len(calls) == initial

    # Le GPU reste occupé pendant que Qt reçoit de nouvelles captures.
    for _ in range(20):
        window._accept_capture(image)
    target = window.sequence
    wait(lambda: window.last_displayed_sequence == target)
    assert window.displayed_frames == (target, target)
    if not args.real:
        assert len(calls) - initial <= 4, calls
        for index in range(0, len(calls), 2):
            assert calls[index][1] == calls[index + 1][1]
        assert len(window.history) == len(calls) // 2
    assert len(window.history) < window.sequence

    # La navigation relit les tableaux mémorisés, sans inférence ni FPS supplémentaires.
    displayed = (len(window.left.finished), len(window.right.finished))
    before_navigation = len(calls)
    QTest.mouseClick(window.history_previous_button, Qt.MouseButton.LeftButton)
    window.history_slider.setFocus()
    QTest.keyClick(window.history_slider, Qt.Key.Key_Home)
    app.processEvents()
    entry = list(window.history)[0]
    assert window.displayed_frames == (entry.frame, entry.frame)
    assert window.left.pixels is entry.result_1 and window.right.pixels is entry.result_2
    assert window.history_counter.text() == f"Image 1 / {len(window.history)}"
    QTest.mouseClick(window.history_next_button, Qt.MouseButton.LeftButton)
    app.processEvents()
    assert window.history_slider.value() == 1
    assert len(calls) == before_navigation
    assert (len(window.left.finished), len(window.right.finished)) == displayed
    QTest.mouseClick(window.return_live_button, Qt.MouseButton.LeftButton)
    assert window.history_entry is None and window.last_displayed_sequence == target

    for label, size in (("480 × 270", (480, 270)), ("640 × 360", (640, 360))):
        window.resolution.setCurrentText(label)
        assert len(window.history) == 0 and window.history_entry is None
        wait(lambda: window.last_comparison is not None and window.future is None)
        assert len(window.history) == 1
        assert window.last_comparison.request.size == size
        assert window.left.pixels.shape == (size[1] * 2, size[0] * 2, 3)
    window.change_zoom(2)
    window.resize(700, 500)
    window.toggle_expanded()
    app.processEvents()
    window.reset_zoom()
    window.toggle_expanded()

    # Une ancienne inférence en cours ne doit pas repeupler l'historique après changement de source.
    window._accept_capture(image)
    assert window.future is not None
    with patch("interface.QFileDialog.getOpenFileName", return_value=("test_data/HR/0801.png", "")):
        window.open_image()
    assert len(window.history) == 0
    wait(lambda: window.last_comparison is not None and window.last_comparison.request.fixed)
    assert len(window.history) == 0 and not window.history_slider.isEnabled()
    assert "PSNR" in window.left.stats.text() and "SSIM" in window.right.stats.text()
    window.toggle_difference()
    window.toggle_difference()
    assert window.fixed_first.shape == (720, 1280, 3)

    with tempfile.TemporaryDirectory() as folder:
        for i in range(3):
            cv2.imwrite(str(Path(folder) / f"frame_{i}.png"), image[::4, ::4])
        with patch("interface.QFileDialog.getExistingDirectory", return_value=folder):
            window.open_sequence()
        assert len(window.history) == 0
        wait(lambda: window.last_comparison is not None and window.future is None)
        assert list(window.history)[0].filename == "frame_0.png"
        window.next_sequence_frame()
        wait(lambda: window.last_displayed_sequence == window.sequence and window.capture_future is None and window.future is None)
        assert window.sequence_index == 1
        window.previous_sequence_frame()
        wait(lambda: window.capture_future is None and window.future is None)
        assert window.sequence_index == 0
        window.history_slider.setValue(0)
        viewed = window.history_entry
        assert viewed is not None
        window.toggle_sequence_playback()
        wait(lambda: not window.sequence_playing and window.capture_future is None and window.future is None)
        assert window.sequence_index == 2
        assert window.displayed_frames == (viewed.frame, viewed.frame)
        assert window.original_panel.pixels is viewed.low_resolution
        QTest.mouseClick(window.return_live_button, Qt.MouseButton.LeftButton)
        assert window.history_entry is None
        assert window.last_displayed_sequence == list(window.history)[-1].frame
        window.restart_sequence()
        wait(lambda: window.capture_future is None and window.future is None)
        assert window.sequence_index == 0

    # Le navigateur reste le même lors du changement des modèles.
    browser = window.game.browser
    with patch("interface.ModelSelectionDialog") as dialog:
        dialog.return_value.exec.return_value = QDialog.DialogCode.Accepted
        dialog.return_value.selection.return_value = ("EDSR", "U-Net", 3)
        window.change_models()
    assert len(window.history) == 0 and window.history_entry is None
    wait(lambda: window.model_change is None and window.future is None)
    assert len(window.history) == 1
    assert window.game.browser is browser
    assert window.scale == 3
    assert window.left.pixels.shape == (1080, 1920, 3)

    # Capture locale du navigateur, sans dépendre d'un site extérieur.
    window.resolution.setCurrentText("320 × 180")
    loaded = []
    browser.loadFinished.connect(loaded.append)
    with tempfile.TemporaryDirectory() as folder:
        page = Path(folder) / "capture.html"
        page.write_text("<html><body style='background:#246;color:white'>Sup-Eirb — test capture</body></html>")
        window.url.setText(page.as_uri())
        window.open_url()
        assert len(window.history) == 0
        wait(lambda: bool(loaded))
    # Une petite limite exerce le même débordement que les 100 entrées du mode normal.
    window.history.limit = 3
    wait(lambda: len(window.history) == 3)
    window.history_slider.setValue(1)
    viewed = window.history_entry
    assert viewed is not None
    heartbeats_before = len(heartbeats)
    captures_before = window.sequence
    wait(lambda: window.history.get(viewed.frame) is None)
    assert window.timer.isActive() and window.sequence > captures_before
    assert len(heartbeats) > heartbeats_before + 2
    assert window.game.isVisible()
    assert window.displayed_frames == (viewed.frame, viewed.frame)
    assert window.left.pixels is viewed.result_1 and window.right.pixels is viewed.result_2
    assert len(window.history) == 3 and "conservée" in window.history_counter.text()
    assert not window.history_previous_button.isEnabled()
    QTest.mouseClick(window.history_next_button, Qt.MouseButton.LeftButton)
    assert window.history_entry is list(window.history)[0]
    QTest.mouseClick(window.return_live_button, Qt.MouseButton.LeftButton)
    assert window.history_entry is None
    assert window.last_displayed_sequence == list(window.history)[-1].frame
    window.toggle_sync()
    wait(lambda: window.future is None and window.capture_future is None)
    assert not window.timer.isActive()

    # Le curseur suit l'identifiant sélectionné lorsque les entrées précédentes disparaissent.
    window.history_slider.setValue(1)
    viewed = window.history_entry
    window._accept_capture(image)
    wait(lambda: window.future is None)
    assert window.history_entry is viewed and window.history_slider.value() == 0
    assert window.history_counter.text() == "Image 1 / 3"
    window._accept_capture(image)
    wait(lambda: window.future is None)
    assert window.history.get(viewed.frame) is None
    assert window.displayed_frames == (viewed.frame, viewed.frame)
    window.grab().save(str(args.output.with_name(args.output.stem + "_history.png")))
    QTest.mouseClick(window.return_live_button, Qt.MouseButton.LeftButton)
    assert not window.timer.isActive()
    assert window.last_displayed_sequence == list(window.history)[-1].frame
    window.history.limit = 100

    # En X11, MSS capture uniquement le navigateur local de cette fenêtre de test.
    external_checked = False
    if app.platformName() == "xcb":
        position = browser.mapToGlobal(QPoint(0, 0))
        source = Window(int(window.winId()), "Source de test", position.x(), position.y(),
                        browser.width(), browser.height())
        label = f"{source.title} ({source.width}×{source.height})"
        with patch("interface.list_windows", return_value=[source]), \
             patch("PySide6.QtWidgets.QInputDialog.getItem", return_value=(label, True)), \
             patch("interface.QMessageBox.question", return_value=QMessageBox.StandardButton.Yes):
            window.open_firefox()
        assert len(window.history) == 0 and window.history_entry is None
        wait(lambda: len(window.history) >= 2)
        window.history_slider.setValue(0)
        viewed = window.history_entry
        last_frame = list(window.history)[-1].frame
        wait(lambda: list(window.history)[-1].frame > last_frame)
        assert window.displayed_frames == (viewed.frame, viewed.frame)
        window.toggle_sync()
        wait(lambda: window.capture_future is None and window.future is None)
        QTest.mouseClick(window.return_live_button, Qt.MouseButton.LeftButton)
        assert window.last_displayed_sequence == list(window.history)[-1].frame
        external_checked = True

    captured = window.game.capture()
    assert captured is not None and captured.ndim == 3
    window.grab().save(str(args.output.with_suffix(".png")))

    before_close = len(heartbeats)
    window._accept_capture(image)
    window.close()
    wait(lambda: getattr(window, "_shutdown_complete", False))
    assert window.processors is None
    assert len(heartbeats) > before_close
    heartbeat.stop()
    report = dict(real=args.real, qt_platform=app.platformName(), checks="passed",
                  displayed_same_frame=True, model_calls=len(calls),
                  history_navigation=True, history_background_capture=True,
                  history_eviction=True, history_reset=True, history_limit=window.history.limit,
                  external_capture_checked=external_checked,
                  heartbeat_max_ms=max(np.diff(heartbeats), default=0) * 1000,
                  heartbeat_p95_ms=float(np.percentile(np.diff(heartbeats), 95) * 1000),
                  browser_capture_shape=list(captured.shape))
    if args.real:
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
        report["allocated_after_close_mib"] = torch.cuda.memory_allocated() / 2**20
        report["reserved_after_close_mib"] = torch.cuda.memory_reserved() / 2**20
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)
    if factory:
        factory.stop()


if __name__ == "__main__":
    main()
