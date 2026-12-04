"""Backend macOS 12.3+ (API officielles via PyObjC).  NON TESTÉ sur Mac réel.

* Fenêtres : ``CGWindowListCopyWindowInfo`` (titres visibles seulement avec
  l'autorisation « Enregistrement de l'écran »).
* Capture : ScreenCaptureKit (``SCStream`` sur la seule fenêtre du jeu, donc sans
  la surcouche) ; repli ``CGWindowListCreateImage``.  Les deux nécessitent
  l'autorisation « Enregistrement de l'écran » accordée par l'utilisateur.
* Mode jeu : surcouche Qt ignorant la souris (``ignoresMouseEvents``) et non
  activable ; le jeu est activé par ``NSRunningApplication`` et reçoit clavier,
  souris et manette.  Raccourcis globaux par ``NSEvent`` (autorisation
  « Accessibilité »).
* Limites : macOS ne fournit pas d'API pour confiner le pointeur à une zone :
  les clics hors de la fenêtre du jeu atteignent d'autres applications ; les jeux
  à souris relative (caméra FPS) ne sont pas concernés.
"""

from __future__ import annotations

import threading

import numpy as np

from desktop.backends import Backend, WindowInfo
from desktop.play import BasePlayController

F_KEYCODES = {f"F{i}": code for i, code in enumerate(
    (122, 120, 99, 118, 96, 97, 98, 100, 101, 109, 103, 111), start=1)}
CONTROL_FLAG = 1 << 18


def _windows():
    import Quartz
    options = Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements
    for item in Quartz.CGWindowListCopyWindowInfo(options, Quartz.kCGNullWindowID) or []:
        if item.get("kCGWindowLayer", 1) != 0:
            continue
        bounds = item.get("kCGWindowBounds", {})
        title = item.get("kCGWindowName") or item.get("kCGWindowOwnerName", "")
        yield WindowInfo(int(item["kCGWindowNumber"]), str(title), str(item.get("kCGWindowOwnerName", "")),
                         int(item.get("kCGWindowOwnerPID", 0)), int(bounds.get("X", 0)),
                         int(bounds.get("Y", 0)), int(bounds.get("Width", 0)),
                         int(bounds.get("Height", 0)), bool(item.get("kCGWindowIsOnscreen", True)))


class CGImageSource:
    """Repli : CGWindowListCreateImage sur la fenêtre seule (déprécié depuis macOS 14)."""

    def __init__(self, window_id: int):
        self.window_id = window_id

    def grab(self):
        import Quartz
        from desktop.capture import SourceClosed
        image = Quartz.CGWindowListCreateImage(
            Quartz.CGRectNull, Quartz.kCGWindowListOptionIncludingWindow, self.window_id,
            Quartz.kCGWindowImageBoundsIgnoreFraming | Quartz.kCGWindowImageNominalResolution)
        if image is None:
            if not any(w.xid == self.window_id for w in _windows()):
                raise SourceClosed("La fenêtre du jeu a été fermée.")
            return None
        width, height = Quartz.CGImageGetWidth(image), Quartz.CGImageGetHeight(image)
        stride = Quartz.CGImageGetBytesPerRow(image)
        data = Quartz.CGDataProviderCopyData(Quartz.CGImageGetDataProvider(image))
        pixels = np.frombuffer(data, np.uint8).reshape(height, stride // 4, 4)[:, :width, :3]
        return np.ascontiguousarray(pixels)  # BGRA -> BGR

    def close(self):
        pass


class ScreenCaptureKitSource:
    """SCStream limité à la fenêtre du jeu ; garde la dernière image reçue."""

    name = "ScreenCaptureKit"

    def __init__(self, window: WindowInfo, fps: int = 60):
        import objc
        import ScreenCaptureKit as SCK
        import CoreMedia
        import Quartz
        from Foundation import NSObject
        import dispatch
        self.window, self._latest, self._error = window, None, None
        ready = threading.Event()
        found = {}

        def on_content(content, error):
            if content is not None:
                found["window"] = next((w for w in content.windows()
                                        if w.windowID() == window.xid), None)
            self._error = error
            ready.set()

        SCK.SCShareableContent.getShareableContentExcludingDesktopWindows_onScreenWindowsOnly_completionHandler_(
            True, True, on_content)
        if not ready.wait(5) or found.get("window") is None:
            raise RuntimeError("ScreenCaptureKit : fenêtre introuvable ou autorisation refusée.")
        content_filter = SCK.SCContentFilter.alloc().initWithDesktopIndependentWindow_(found["window"])
        config = SCK.SCStreamConfiguration.alloc().init()
        config.setWidth_(window.width)
        config.setHeight_(window.height)
        config.setPixelFormat_(Quartz.kCVPixelFormatType_32BGRA)
        config.setShowsCursor_(False)
        config.setQueueDepth_(3)
        config.setMinimumFrameInterval_(CoreMedia.CMTimeMake(1, fps))
        source = self

        class Output(NSObject):
            def stream_didOutputSampleBuffer_ofType_(self, stream, buffer, kind):
                pixel = CoreMedia.CMSampleBufferGetImageBuffer(buffer)
                if pixel is None:
                    return
                Quartz.CVPixelBufferLockBaseAddress(pixel, 1)
                try:
                    height = Quartz.CVPixelBufferGetHeight(pixel)
                    width = Quartz.CVPixelBufferGetWidth(pixel)
                    stride = Quartz.CVPixelBufferGetBytesPerRow(pixel)
                    base = Quartz.CVPixelBufferGetBaseAddress(pixel)
                    raw = np.frombuffer(base.as_buffer(stride * height), np.uint8)
                    image = raw.reshape(height, stride // 4, 4)[:, :width, :3]
                    source._latest = np.ascontiguousarray(image)
                finally:
                    Quartz.CVPixelBufferUnlockBaseAddress(pixel, 1)

        self.output = Output.alloc().init()
        self.stream = SCK.SCStream.alloc().initWithFilter_configuration_delegate_(content_filter, config, None)
        queue = dispatch.dispatch_queue_create(b"sup-eirb.capture", None)
        ok, error = self.stream.addStreamOutput_type_sampleHandlerQueue_error_(
            self.output, SCK.SCStreamOutputTypeScreen, queue, objc.NULL)
        if not ok:
            raise RuntimeError(f"ScreenCaptureKit : {error}")
        started = threading.Event()
        self.stream.startCaptureWithCompletionHandler_(lambda err: (setattr(self, "_error", err), started.set()))
        started.wait(5)
        if self._error is not None:
            raise RuntimeError(f"ScreenCaptureKit : {self._error}")

    def grab(self):
        from desktop.capture import SourceClosed
        if self._error is not None:
            raise SourceClosed(f"Capture interrompue : {self._error}")
        image, self._latest = self._latest, None
        return image

    def close(self):
        try:
            self.stream.stopCaptureWithCompletionHandler_(lambda err: None)
        except Exception:
            pass


class MacBackend(Backend):
    name = "macOS"
    capture_label = "ScreenCaptureKit"
    supports_play = True
    play_limitations = ("Non validé sur Mac réel. macOS n'offre pas de confinement du pointeur : "
                        "les clics hors de la fenêtre du jeu atteignent d'autres applications. "
                        "Autorisations requises : Enregistrement de l'écran, Accessibilité.")

    def list_windows(self):
        return list(_windows())

    def make_source(self, window):
        try:
            return ScreenCaptureKitSource(window)
        except Exception:
            return CGImageSource(window.xid)

    def make_play(self, parent, hotkeys):
        return MacPlayController(parent, hotkeys)


class MacPlayController(BasePlayController):
    def __init__(self, parent=None, hotkeys=None):
        super().__init__(parent, hotkeys)
        from PySide6.QtCore import QTimer
        self.monitor = None
        self.window = None
        self.timer = QTimer(self)
        self.timer.setInterval(16)
        self.timer.timeout.connect(self._tick)

    @property
    def active(self):
        return self.window is not None

    def start(self, window, screen):
        from AppKit import NSApplicationActivateIgnoringOtherApps, NSEvent, NSRunningApplication
        info = next((w for w in _windows() if w.xid == window), None)
        if info is None:
            raise RuntimeError("La fenêtre du jeu n'est pas visible.")
        self.window = info
        self._show_overlay(screen)
        app = NSRunningApplication.runningApplicationWithProcessIdentifier_(info.pid)
        if app is not None:
            app.activateWithOptions_(NSApplicationActivateIgnoringOtherApps)
        actions = {F_KEYCODES[key]: name for name, key in self.hotkeys.items() if key in F_KEYCODES}

        def on_key(event):
            if event.modifierFlags() & CONTROL_FLAG and event.keyCode() in actions:
                self.action.emit(actions[event.keyCode()])

        self.monitor = NSEvent.addGlobalMonitorForEventsMatchingMask_handler_(1 << 10, on_key)
        self.timer.start()

    def _tick(self):
        from AppKit import NSEvent, NSScreen
        from PySide6.QtCore import QPointF
        if not any(w.xid == self.window.xid for w in _windows()):
            self.stop("La fenêtre du jeu a été fermée.")
            return
        location = NSEvent.mouseLocation()  # origine en bas à gauche de l'écran principal
        screen_height = NSScreen.screens()[0].frame().size.height
        px, py = location.x, screen_height - location.y
        w = self.window
        widget = self.overlay.widget
        target = widget.target
        if w.width and w.height:
            widget.cursor_pos = QPointF(target.x() + (px - w.x) * target.width() / w.width,
                                        target.y() + (py - w.y) * target.height() / w.height)
        widget.update()

    def stop(self, reason=""):
        was_active = self.active
        self.timer.stop()
        if self.monitor is not None:
            from AppKit import NSEvent
            NSEvent.removeMonitor_(self.monitor)
            self.monitor = None
        self.window = None
        self._hide_overlay()
        if was_active:
            self.stopped.emit(reason)
