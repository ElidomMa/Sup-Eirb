"""Backends natifs : liste des fenêtres, capture du jeu et mode jeu plein écran.

| Plateforme      | Fenêtres              | Capture                                   | Mode jeu jouable            | Testé |
|-----------------|-----------------------|-------------------------------------------|-----------------------------|-------|
| Linux X11       | _NET_CLIENT_LIST      | XComposite + XShm                         | oui (barrières XFixes)      | oui   |
| Linux Wayland   | XWayland si possible  | XDG Desktop Portal + PipeWire             | non (refusé par Wayland)    | non   |
| Windows 10/11   | EnumWindows           | Windows Graphics Capture (PrintWindow)    | oui (ClipCursor, RegisterHotKey) | non |
| macOS 12.3+     | CGWindowList          | ScreenCaptureKit (CGWindowListCreateImage)| partiel (pas de confinement)| non   |

Toutes les méthodes passent par les API officielles et les autorisations du
système (aucune injection dans le processus du jeu, aucun contournement).
"""

from __future__ import annotations

import os
import sys

from desktop.x11 import WindowInfo  # structure commune (définie sans dépendance à X11)

__all__ = ["Backend", "WindowInfo", "current"]


class Backend:
    name = "?"
    capture_label = "?"
    supports_play = False
    play_limitations = ""

    def list_windows(self) -> list[WindowInfo]:
        raise NotImplementedError

    def window_info(self, window_id: int) -> WindowInfo | None:
        return next((w for w in self.list_windows() if w.xid == window_id), None)

    def make_source(self, window: WindowInfo):
        raise NotImplementedError

    def make_play(self, parent, hotkeys: dict):
        raise NotImplementedError

    @property
    def own_pid(self) -> int:
        return os.getpid()


class X11Backend(Backend):
    name = "Linux X11"
    capture_label = "XComposite + XShm"
    supports_play = True

    def list_windows(self):
        from desktop.x11 import X11Connection
        with X11Connection() as connection:
            return connection.list_windows()

    def window_info(self, window_id):
        from desktop.x11 import X11Connection
        with X11Connection() as connection:
            return connection.window_info(window_id)

    def make_source(self, window):
        from desktop.capture import X11Source
        return X11Source(window.xid)

    def make_play(self, parent, hotkeys):
        from desktop.play import PlayController
        return PlayController(parent, hotkeys)


class WaylandBackend(X11Backend):
    """Jeux XWayland : fenêtres et capture X11 ; sinon portail. Pas de mode jeu jouable."""

    name = "Linux Wayland"
    capture_label = "XWayland (X11) ou XDG Desktop Portal + PipeWire"
    supports_play = False
    play_limitations = (
        "Wayland interdit à une application de se placer au-dessus d'une autre fenêtre "
        "plein écran sans focus et de confiner le pointeur d'un autre client : le mode "
        "jeu jouable n'est disponible que sous X11 (session « Ubuntu sur Xorg »). "
        "La vue super-résolue peut être affichée en plein écran à côté du jeu (F11).")

    def list_windows(self):
        if not os.environ.get("DISPLAY"):
            return []
        return super().list_windows()

    def make_portal_source(self):
        from desktop.capture import PortalSource
        return PortalSource()


def current() -> Backend:
    if sys.platform.startswith("win"):
        from desktop.backends.windows import WindowsBackend
        return WindowsBackend()
    if sys.platform == "darwin":
        from desktop.backends.macos import MacBackend
        return MacBackend()
    from desktop.capture import session_type
    return WaylandBackend() if session_type() == "wayland" else X11Backend()
