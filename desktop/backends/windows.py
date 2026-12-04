"""Backend Windows 10/11 (API Win32 officielles).  NON TESTÉ sur Windows réel.

* Fenêtres : EnumWindows, GetClientRect + ClientToScreen (zone cliente, sans bordure).
* Capture : Windows Graphics Capture via le paquet ``windows-capture`` (fenêtre
  ciblée, fonctionne fenêtre recouverte, sans capturer la surcouche) ; repli
  ``PrintWindow(PW_CLIENTONLY | PW_RENDERFULLCONTENT)``.
* Mode jeu : surcouche Qt transparente aux entrées (WS_EX_TRANSPARENT |
  WS_EX_LAYERED) et non activable ; le jeu reçoit clavier, souris et manette ;
  ``ClipCursor`` confine le pointeur à la zone cliente du jeu ; raccourcis
  globaux ``RegisterHotKey`` (Ctrl+F1..F12).
* Limites : le curseur matériel reste visible à sa position réelle si le jeu ne
  le masque pas ; les jeux en plein écran exclusif (DirectX) et ceux protégés par
  un anti-triche peuvent refuser la capture ou la surcouche : utiliser le mode
  fenêtré sans bordure.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import threading
import time

import numpy as np

from desktop.backends import Backend, WindowInfo

user32 = ctypes.WinDLL("user32", use_last_error=True) if hasattr(ctypes, "WinDLL") else None
gdi32 = ctypes.WinDLL("gdi32") if hasattr(ctypes, "WinDLL") else None
kernel32 = ctypes.WinDLL("kernel32") if hasattr(ctypes, "WinDLL") else None

GWL_EXSTYLE, WS_EX_TOOLWINDOW = -20, 0x00000080
PW_CLIENTONLY, PW_RENDERFULLCONTENT = 0x1, 0x2
WM_HOTKEY, WM_QUIT, MOD_CONTROL, MOD_NOREPEAT = 0x0312, 0x0012, 0x0002, 0x4000
VK_F1 = 0x70


class RECT(ctypes.Structure):
    _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long),
                ("right", ctypes.c_long), ("bottom", ctypes.c_long)]


class POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


def _client_rect(hwnd) -> tuple[int, int, int, int] | None:
    rect, origin = RECT(), POINT(0, 0)
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        return None
    user32.ClientToScreen(hwnd, ctypes.byref(origin))
    return origin.x, origin.y, rect.right - rect.left, rect.bottom - rect.top


def _window_info(hwnd) -> WindowInfo | None:
    length = user32.GetWindowTextLengthW(hwnd)
    title = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, title, length + 1)
    klass = ctypes.create_unicode_buffer(256)
    user32.GetClassNameW(hwnd, klass, 256)
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    rect = _client_rect(hwnd)
    if rect is None:
        return None
    visible = bool(user32.IsWindowVisible(hwnd)) and not user32.IsIconic(hwnd)
    return WindowInfo(int(hwnd), title.value, klass.value, pid.value, *rect, visible)


class PrintWindowSource:
    """Repli : PrintWindow sur la zone cliente (fonctionne fenêtre recouverte)."""

    def __init__(self, hwnd: int):
        self.hwnd = hwnd

    def grab(self):
        from desktop.capture import SourceClosed
        if not user32.IsWindow(self.hwnd):
            raise SourceClosed("La fenêtre du jeu a été fermée.")
        rect = _client_rect(self.hwnd)
        if rect is None or rect[2] < 2 or rect[3] < 2 or user32.IsIconic(self.hwnd):
            return None
        width, height = rect[2], rect[3]
        window_dc = user32.GetDC(self.hwnd)
        memory_dc = gdi32.CreateCompatibleDC(window_dc)
        bitmap = gdi32.CreateCompatibleBitmap(window_dc, width, height)
        gdi32.SelectObject(memory_dc, bitmap)
        try:
            user32.PrintWindow(self.hwnd, memory_dc, PW_CLIENTONLY | PW_RENDERFULLCONTENT)
            buffer = (ctypes.c_ubyte * (width * height * 4))()
            header = (ctypes.c_uint32 * 10)(40, width, -height, 1 | (32 << 16), 0, 0, 0, 0, 0, 0)
            gdi32.GetDIBits(memory_dc, bitmap, 0, height, buffer, header, 0)
            image = np.frombuffer(buffer, np.uint8).reshape(height, width, 4)[:, :, :3]
            return np.ascontiguousarray(image)
        finally:
            gdi32.DeleteObject(bitmap)
            gdi32.DeleteDC(memory_dc)
            user32.ReleaseDC(self.hwnd, window_dc)

    def close(self):
        pass


class GraphicsCaptureSource:
    """Windows Graphics Capture (paquet ``windows-capture``) : dernière image reçue."""

    name = "Windows Graphics Capture"

    def __init__(self, window: WindowInfo):
        from windows_capture import WindowsCapture
        self.window = window
        self._latest = None
        self._closed = False
        capture = WindowsCapture(cursor_capture=False, draw_border=False,
                                 window_name=window.title)

        @capture.event
        def on_frame_arrived(frame, control):
            if self._closed:
                control.stop()
                return
            self._latest = np.ascontiguousarray(frame.frame_buffer[:, :, :3])

        @capture.event
        def on_closed():
            self._closed = True

        self.control = capture.start_free_threaded()

    def grab(self):
        from desktop.capture import SourceClosed
        if self._closed or not user32.IsWindow(self.window.xid):
            raise SourceClosed("La fenêtre du jeu a été fermée.")
        image, self._latest = self._latest, None
        return image

    def close(self):
        self._closed = True
        try:
            self.control.stop()
        except Exception:
            pass


class WindowsBackend(Backend):
    name = "Windows"
    capture_label = "Windows Graphics Capture"
    supports_play = True
    play_limitations = ("Non validé sur Windows réel. Jeux en plein écran exclusif ou protégés "
                        "par un anti-triche : utiliser le mode fenêtré sans bordure.")

    def list_windows(self):
        result = []
        callback_type = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)

        def collect(hwnd, _):
            if user32.IsWindowVisible(hwnd) and not (
                    user32.GetWindowLongW(hwnd, GWL_EXSTYLE) & WS_EX_TOOLWINDOW):
                info = _window_info(hwnd)
                if info is not None and info.title:
                    result.append(info)
            return True

        user32.EnumWindows(callback_type(collect), 0)
        return result

    def window_info(self, window_id):
        return _window_info(window_id) if user32.IsWindow(window_id) else None

    def make_source(self, window):
        try:
            return GraphicsCaptureSource(window)
        except Exception:
            return PrintWindowSource(window.xid)

    def make_play(self, parent, hotkeys):
        return WindowsPlayController(parent, hotkeys)


from desktop.play import BasePlayController  # noqa: E402  (après les définitions ctypes)


class _HotkeyThread(threading.Thread):
    """RegisterHotKey appartient au thread qui l'enregistre : boucle de messages dédiée."""

    def __init__(self, hotkeys: dict, emit):
        super().__init__(name="hotkeys", daemon=True)
        self.hotkeys, self.emit, self.thread_id = hotkeys, emit, None
        self.ready = threading.Event()

    def run(self):
        self.thread_id = kernel32.GetCurrentThreadId()
        names = {}
        for index, (name, key) in enumerate(self.hotkeys.items(), start=1):
            vk = VK_F1 + int(key[1:]) - 1
            if user32.RegisterHotKey(None, index, MOD_CONTROL | MOD_NOREPEAT, vk):
                names[index] = name
        self.ready.set()
        message = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(message), None, 0, 0) > 0:
            if message.message == WM_HOTKEY and message.wParam in names:
                self.emit(names[message.wParam])
        for index in names:
            user32.UnregisterHotKey(None, index)

    def stop(self):
        if self.thread_id:
            user32.PostThreadMessageW(self.thread_id, WM_QUIT, 0, 0)


class WindowsPlayController(BasePlayController):
    def __init__(self, parent=None, hotkeys=None):
        super().__init__(parent, hotkeys)
        from PySide6.QtCore import QTimer
        self.window = 0
        self.hotkey_thread = None
        self.game_rect = (0, 0, 0, 0)
        self.timer = QTimer(self)
        self.timer.setInterval(16)
        self.timer.timeout.connect(self._tick)
        self._ticks = 0

    @property
    def active(self):
        return self.hotkey_thread is not None

    def start(self, window, screen):
        info = _window_info(window)
        if info is None or not info.viewable:
            raise RuntimeError("La fenêtre du jeu n'est pas visible.")
        self.window = window
        self._show_overlay(screen)
        user32.SetForegroundWindow(window)  # le jeu garde le focus clavier/manette
        self._confine(info)
        self.hotkey_thread = _HotkeyThread(self.hotkeys, self.action.emit)
        self.hotkey_thread.start()
        self.hotkey_thread.ready.wait(2)
        self.timer.start()

    def _confine(self, info):
        self.game_rect = (info.x, info.y, info.width, info.height)
        rect = RECT(info.x, info.y, info.x + info.width, info.y + info.height)
        user32.ClipCursor(ctypes.byref(rect))

    def _tick(self):
        from PySide6.QtCore import QPointF
        self._ticks += 1
        if not user32.IsWindow(self.window):
            self.stop("La fenêtre du jeu a été fermée.")
            return
        if self._ticks % 20 == 0:
            info = _window_info(self.window)
            if info and (info.x, info.y, info.width, info.height) != self.game_rect:
                self._confine(info)
        point = POINT()
        user32.GetCursorPos(ctypes.byref(point))
        x, y, w, h = self.game_rect
        widget = self.overlay.widget
        target = widget.target
        if w and h:
            widget.cursor_pos = QPointF(target.x() + (point.x - x + 0.5) * target.width() / w,
                                        target.y() + (point.y - y + 0.5) * target.height() / h)
        widget.update()

    def stop(self, reason=""):
        was_active = self.active
        self.timer.stop()
        user32.ClipCursor(None)
        if self.hotkey_thread is not None:
            self.hotkey_thread.stop()
            self.hotkey_thread = None
        self._hide_overlay()
        if was_active:
            self.stopped.emit(reason)
