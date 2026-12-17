"""Accès X11 minimal par ctypes : fenêtres, capture XComposite/XShm et pointeur.

Chaque objet ``X11Connection`` possède sa propre connexion au serveur X et ne
doit être utilisé que depuis le thread qui l'a créé.  ``XInitThreads`` est
appelé à l'import pour que plusieurs connexions coexistent sans risque.
"""

from __future__ import annotations

import ctypes
import ctypes.util
from dataclasses import dataclass
import os
import threading

import numpy as np


class X11Error(RuntimeError):
    """Serveur X indisponible ou fenêtre invalide."""


# --------------------------------------------------------------------------
# Bibliothèques et prototypes
# --------------------------------------------------------------------------

def _load(name: str):
    path = ctypes.util.find_library(name)
    if not path:
        raise X11Error(f"Bibliothèque lib{name} introuvable.")
    return ctypes.CDLL(path)


Window = ctypes.c_ulong
Atom = ctypes.c_ulong
c_void_p, c_int, c_uint, c_ulong, c_long = (ctypes.c_void_p, ctypes.c_int, ctypes.c_uint,
                                           ctypes.c_ulong, ctypes.c_long)


class XWindowAttributes(ctypes.Structure):
    _fields_ = [("x", c_int), ("y", c_int), ("width", c_int), ("height", c_int),
                ("border_width", c_int), ("depth", c_int), ("visual", c_void_p),
                ("root", Window), ("class_", c_int), ("bit_gravity", c_int),
                ("win_gravity", c_int), ("backing_store", c_int),
                ("backing_planes", c_ulong), ("backing_pixel", c_ulong),
                ("save_under", c_int), ("colormap", c_ulong), ("map_installed", c_int),
                ("map_state", c_int), ("all_event_masks", c_long),
                ("your_event_mask", c_long), ("do_not_propagate_mask", c_long),
                ("override_redirect", c_int), ("screen", c_void_p)]


class XErrorEvent(ctypes.Structure):
    _fields_ = [("type", c_int), ("display", c_void_p), ("resourceid", c_ulong),
                ("serial", c_ulong), ("error_code", ctypes.c_ubyte),
                ("request_code", ctypes.c_ubyte), ("minor_code", ctypes.c_ubyte)]


class XImage(ctypes.Structure):
    _fields_ = [("width", c_int), ("height", c_int), ("xoffset", c_int), ("format", c_int),
                ("data", c_void_p), ("byte_order", c_int), ("bitmap_unit", c_int),
                ("bitmap_bit_order", c_int), ("bitmap_pad", c_int), ("depth", c_int),
                ("bytes_per_line", c_int), ("bits_per_pixel", c_int),
                ("red_mask", c_ulong), ("green_mask", c_ulong), ("blue_mask", c_ulong),
                ("obdata", c_void_p), ("funcs", c_void_p * 6)]


class XShmSegmentInfo(ctypes.Structure):
    _fields_ = [("shmseg", c_ulong), ("shmid", c_int), ("shmaddr", c_void_p),
                ("readOnly", c_int)]


class XKeyEvent(ctypes.Structure):
    _fields_ = [("type", c_int), ("serial", c_ulong), ("send_event", c_int),
                ("display", c_void_p), ("window", Window), ("root", Window),
                ("subwindow", Window), ("time", c_ulong), ("x", c_int), ("y", c_int),
                ("x_root", c_int), ("y_root", c_int), ("state", c_uint),
                ("keycode", c_uint), ("same_screen", c_int)]


class XClientMessageEvent(ctypes.Structure):
    _fields_ = [("type", c_int), ("serial", c_ulong), ("send_event", c_int),
                ("display", c_void_p), ("window", Window), ("message_type", Atom),
                ("format", c_int), ("data", c_long * 5)]


class XPropertyEvent(ctypes.Structure):
    _fields_ = [("type", c_int), ("serial", c_ulong), ("send_event", c_int),
                ("display", c_void_p), ("window", Window), ("atom", Atom),
                ("time", c_ulong), ("state", c_int)]


class XEvent(ctypes.Union):
    _fields_ = [("type", c_int), ("xkey", XKeyEvent), ("xclient", XClientMessageEvent),
                ("xproperty", XPropertyEvent),
                ("pad", c_long * 24)]


_ERROR_HANDLER = ctypes.CFUNCTYPE(c_int, c_void_p, ctypes.POINTER(XErrorEvent))
_errors: dict[int, int] = {}
_errors_lock = threading.Lock()


@_ERROR_HANDLER
def _on_x_error(display, event):
    # Une fenêtre détruite pendant une requête ne doit pas tuer le processus.
    with _errors_lock:
        _errors[display or 0] = event.contents.error_code
    return 0


try:
    xlib = _load("X11")
    xext = _load("Xext")
    xfixes = _load("Xfixes")
    xcomposite = _load("Xcomposite")
    libc = ctypes.CDLL(None, use_errno=True)
except (OSError, X11Error) as exc:  # pragma: no cover - dépend du système
    xlib = None
    _IMPORT_ERROR: Exception | None = exc
else:
    _IMPORT_ERROR = None
    xlib.XInitThreads()
    for name, res, args in [
        ("XOpenDisplay", c_void_p, [ctypes.c_char_p]),
        ("XCloseDisplay", c_int, [c_void_p]),
        ("XDefaultRootWindow", Window, [c_void_p]),
        ("XDefaultScreen", c_int, [c_void_p]),
        ("XDisplayWidth", c_int, [c_void_p, c_int]),
        ("XDisplayHeight", c_int, [c_void_p, c_int]),
        ("XSync", c_int, [c_void_p, c_int]),
        ("XFlush", c_int, [c_void_p]),
        ("XFree", c_int, [c_void_p]),
        ("XInternAtom", Atom, [c_void_p, ctypes.c_char_p, c_int]),
        ("XGetWindowAttributes", c_int, [c_void_p, Window, ctypes.POINTER(XWindowAttributes)]),
        ("XGetWindowProperty", c_int, [c_void_p, Window, Atom, c_long, c_long, c_int, Atom,
                                       ctypes.POINTER(Atom), ctypes.POINTER(c_int),
                                       ctypes.POINTER(c_ulong), ctypes.POINTER(c_ulong),
                                       ctypes.POINTER(c_void_p)]),
        ("XTranslateCoordinates", c_int, [c_void_p, Window, Window, c_int, c_int,
                                          ctypes.POINTER(c_int), ctypes.POINTER(c_int),
                                          ctypes.POINTER(Window)]),
        ("XQueryPointer", c_int, [c_void_p, Window, ctypes.POINTER(Window), ctypes.POINTER(Window),
                                  ctypes.POINTER(c_int), ctypes.POINTER(c_int),
                                  ctypes.POINTER(c_int), ctypes.POINTER(c_int),
                                  ctypes.POINTER(c_uint)]),
        ("XWarpPointer", c_int, [c_void_p, Window, Window, c_int, c_int, c_uint, c_uint,
                                 c_int, c_int]),
        ("XSetErrorHandler", c_void_p, [_ERROR_HANDLER]),
        ("XGetImage", ctypes.POINTER(XImage), [c_void_p, Window, c_int, c_int, c_uint, c_uint,
                                               c_ulong, c_int]),
        ("XDestroyImage", c_int, [ctypes.POINTER(XImage)]),
        ("XStringToKeysym", c_ulong, [ctypes.c_char_p]),
        ("XKeysymToKeycode", ctypes.c_ubyte, [c_void_p, c_ulong]),
        ("XGrabKey", c_int, [c_void_p, c_int, c_uint, Window, c_int, c_int, c_int]),
        ("XUngrabKey", c_int, [c_void_p, c_int, c_uint, Window]),
        ("XSelectInput", c_int, [c_void_p, Window, c_long]),
        ("XPending", c_int, [c_void_p]),
        ("XNextEvent", c_int, [c_void_p, ctypes.POINTER(XEvent)]),
        ("XSendEvent", c_int, [c_void_p, Window, c_int, c_long, ctypes.POINTER(XEvent)]),
        ("XRaiseWindow", c_int, [c_void_p, Window]),
        ("XCreateSimpleWindow", Window, [c_void_p, Window, c_int, c_int, c_uint, c_uint, c_uint,
                                         c_ulong, c_ulong]),
        ("XDestroyWindow", c_int, [c_void_p, Window]),
        ("XChangeProperty", c_int, [c_void_p, Window, Atom, Atom, c_int, c_int, c_void_p, c_int]),
        ("XWindowEvent", c_int, [c_void_p, Window, c_long, ctypes.POINTER(XEvent)]),
        ("XSetInputFocus", c_int, [c_void_p, Window, c_int, c_ulong]),
        ("XMoveResizeWindow", c_int, [c_void_p, Window, c_int, c_int, c_uint, c_uint]),
    ]:
        function = getattr(xlib, name)
        function.restype, function.argtypes = res, args
    xext.XShmQueryExtension.restype, xext.XShmQueryExtension.argtypes = c_int, [c_void_p]
    xext.XShmCreateImage.restype = ctypes.POINTER(XImage)
    xext.XShmCreateImage.argtypes = [c_void_p, c_void_p, c_uint, c_int, c_void_p,
                                     ctypes.POINTER(XShmSegmentInfo), c_uint, c_uint]
    xext.XShmAttach.restype = c_int
    xext.XShmAttach.argtypes = [c_void_p, ctypes.POINTER(XShmSegmentInfo)]
    xext.XShmDetach.restype = c_int
    xext.XShmDetach.argtypes = [c_void_p, ctypes.POINTER(XShmSegmentInfo)]
    xext.XShmGetImage.restype = c_int
    xext.XShmGetImage.argtypes = [c_void_p, Window, ctypes.POINTER(XImage), c_int, c_int, c_ulong]
    xcomposite.XCompositeRedirectWindow.restype = None
    xcomposite.XCompositeRedirectWindow.argtypes = [c_void_p, Window, c_int]
    xcomposite.XCompositeUnredirectWindow.restype = None
    xcomposite.XCompositeUnredirectWindow.argtypes = [c_void_p, Window, c_int]
    xcomposite.XCompositeNameWindowPixmap.restype = c_ulong
    xcomposite.XCompositeNameWindowPixmap.argtypes = [c_void_p, Window]
    xlib.XFreePixmap.restype, xlib.XFreePixmap.argtypes = c_int, [c_void_p, c_ulong]
    xfixes.XFixesCreatePointerBarrier.restype = c_ulong
    xfixes.XFixesCreatePointerBarrier.argtypes = [c_void_p, Window, c_int, c_int, c_int, c_int,
                                                  c_int, c_int, c_void_p]
    xfixes.XFixesDestroyPointerBarrier.restype = None
    xfixes.XFixesDestroyPointerBarrier.argtypes = [c_void_p, c_ulong]
    xfixes.XFixesHideCursor.restype = None
    xfixes.XFixesHideCursor.argtypes = [c_void_p, Window]
    xfixes.XFixesShowCursor.restype = None
    xfixes.XFixesShowCursor.argtypes = [c_void_p, Window]
    libc.shmget.restype, libc.shmget.argtypes = c_int, [c_int, ctypes.c_size_t, c_int]
    libc.shmat.restype, libc.shmat.argtypes = c_void_p, [c_int, c_void_p, c_int]
    libc.shmdt.restype, libc.shmdt.argtypes = c_int, [c_void_p]
    libc.shmctl.restype, libc.shmctl.argtypes = c_int, [c_int, c_int, c_void_p]
    xlib.XSetErrorHandler(_on_x_error)

IsViewable = 2
ZPixmap = 2
AllPlanes = 0xFFFFFFFF
CompositeRedirectAutomatic = 0
KeyPress = 2
ClientMessage = 33
ShiftMask, ControlMask, LockMask, Mod2Mask = 1 << 0, 1 << 2, 1 << 1, 1 << 4
SubstructureRedirectMask, SubstructureNotifyMask = 1 << 20, 1 << 19
PropertyChangeMask, PropModeAppend = 1 << 22, 2
IPC_PRIVATE, IPC_CREAT, IPC_RMID = 0, 0o1000, 0


def x11_available() -> bool:
    return xlib is not None and bool(os.environ.get("DISPLAY"))


@dataclass(frozen=True)
class WindowInfo:
    xid: int
    title: str
    wm_class: str
    pid: int | None
    x: int
    y: int
    width: int
    height: int
    viewable: bool


class X11Connection:
    """Connexion X11 propriétaire d'un thread."""

    def __init__(self, display_name: str | None = None):
        if xlib is None:
            raise X11Error(f"Xlib indisponible : {_IMPORT_ERROR}")
        name = display_name or os.environ.get("DISPLAY")
        if not name:
            raise X11Error("Variable DISPLAY absente : aucune session X11.")
        self.display = xlib.XOpenDisplay(name.encode())
        if not self.display:
            raise X11Error(f"Connexion au serveur X {name} impossible.")
        self.root = xlib.XDefaultRootWindow(self.display)
        self._atoms: dict[str, int] = {}

    # -- utilitaires ------------------------------------------------------
    def close(self) -> None:
        if self.display:
            xlib.XCloseDisplay(self.display)
            self.display = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def sync_error(self) -> int:
        """Synchronise et retourne puis efface la dernière erreur X."""
        xlib.XSync(self.display, 0)
        with _errors_lock:
            return _errors.pop(self.display, 0)

    def atom(self, name: str) -> int:
        if name not in self._atoms:
            self._atoms[name] = xlib.XInternAtom(self.display, name.encode(), 0)
        return self._atoms[name]

    def screen_size(self) -> tuple[int, int]:
        screen = xlib.XDefaultScreen(self.display)
        return xlib.XDisplayWidth(self.display, screen), xlib.XDisplayHeight(self.display, screen)

    def _property(self, window: int, name: str, kind: int = 0, length: int = 4096):
        actual, fmt = Atom(), c_int()
        count, after, data = c_ulong(), c_ulong(), c_void_p()
        status = xlib.XGetWindowProperty(self.display, window, self.atom(name), 0, length, 0,
                                         kind, ctypes.byref(actual), ctypes.byref(fmt),
                                         ctypes.byref(count), ctypes.byref(after),
                                         ctypes.byref(data))
        if status != 0 or not data.value:
            return None, 0, 0
        try:
            if fmt.value == 8:
                return ctypes.string_at(data.value, count.value), 8, count.value
            if fmt.value == 32:  # Les éléments 32 bits sont des long C.
                return list((c_ulong * count.value).from_address(data.value)), 32, count.value
            return None, fmt.value, count.value
        finally:
            xlib.XFree(data)

    # -- fenêtres --------------------------------------------------------
    def client_windows(self) -> list[int]:
        values, fmt, _ = self._property(self.root, "_NET_CLIENT_LIST")
        return list(values) if fmt == 32 and values else []

    def attributes(self, window: int) -> XWindowAttributes | None:
        attrs = XWindowAttributes()
        ok = xlib.XGetWindowAttributes(self.display, window, ctypes.byref(attrs))
        if self.sync_error() or not ok:
            return None
        return attrs

    def root_position(self, window: int) -> tuple[int, int] | None:
        x, y, child = c_int(), c_int(), Window()
        xlib.XTranslateCoordinates(self.display, window, self.root, 0, 0,
                                   ctypes.byref(x), ctypes.byref(y), ctypes.byref(child))
        if self.sync_error():
            return None
        return x.value, y.value

    def window_info(self, window: int) -> WindowInfo | None:
        attrs = self.attributes(window)
        position = self.root_position(window) if attrs else None
        if attrs is None or position is None:
            return None
        raw, _, _ = self._property(window, "_NET_WM_NAME", self.atom("UTF8_STRING"))
        if not raw:
            raw, _, _ = self._property(window, "WM_NAME")
        title = (raw or b"").decode("utf-8", "replace")
        raw_class, _, _ = self._property(window, "WM_CLASS")
        wm_class = ".".join(part.decode("utf-8", "replace")
                            for part in (raw_class or b"").split(b"\0") if part)
        pid_values, fmt, _ = self._property(window, "_NET_WM_PID")
        pid = int(pid_values[0]) if fmt == 32 and pid_values else None
        self.sync_error()
        return WindowInfo(window, title, wm_class, pid, position[0], position[1],
                          attrs.width, attrs.height, attrs.map_state == IsViewable)

    def list_windows(self) -> list[WindowInfo]:
        result = []
        for window in self.client_windows():
            info = self.window_info(window)
            if info is not None:
                result.append(info)
        return result

    def server_time(self) -> int:
        """Horodatage courant du serveur X (écriture vide d'une propriété, ICCCM §2.1)."""
        helper = xlib.XCreateSimpleWindow(self.display, self.root, -10, -10, 1, 1, 0, 0, 0)
        try:
            xlib.XSelectInput(self.display, helper, PropertyChangeMask)
            xlib.XChangeProperty(self.display, helper, self.atom("_SUP_EIRB_TIME"),
                                 self.atom("STRING"), 8, PropModeAppend, None, 0)
            event = XEvent()
            xlib.XWindowEvent(self.display, helper, PropertyChangeMask, ctypes.byref(event))
            return int(event.xproperty.time)
        finally:
            xlib.XDestroyWindow(self.display, helper)
            xlib.XFlush(self.display)

    def activate(self, window: int) -> None:
        """Donne le focus clavier au jeu par le gestionnaire de fenêtres (EWMH).

        L'horodatage doit être réel : GNOME/Mutter ignore une demande d'horodatage 0
        (prévention du vol de focus).  Source 2 = outil de type « pager ».
        """
        timestamp = self.server_time()
        event = XEvent()
        event.xclient.type = ClientMessage
        event.xclient.send_event = 1
        event.xclient.window = window
        event.xclient.message_type = self.atom("_NET_ACTIVE_WINDOW")
        event.xclient.format = 32
        event.xclient.data[0] = 2
        event.xclient.data[1] = timestamp
        event.xclient.data[2] = 0
        xlib.XSendEvent(self.display, self.root, 0,
                        SubstructureRedirectMask | SubstructureNotifyMask, ctypes.byref(event))
        xlib.XFlush(self.display)

    def active_window(self) -> int:
        values, fmt, _ = self._property(self.root, "_NET_ACTIVE_WINDOW")
        return int(values[0]) if fmt == 32 and values else 0

    def move_resize(self, window: int, x: int, y: int, width: int, height: int) -> None:
        xlib.XMoveResizeWindow(self.display, window, x, y, width, height)
        self.sync_error()

    # -- pointeur ---------------------------------------------------------
    def pointer(self) -> tuple[int, int]:
        root, child = Window(), Window()
        rx, ry, wx, wy, mask = c_int(), c_int(), c_int(), c_int(), c_uint()
        xlib.XQueryPointer(self.display, self.root, ctypes.byref(root), ctypes.byref(child),
                           ctypes.byref(rx), ctypes.byref(ry), ctypes.byref(wx),
                           ctypes.byref(wy), ctypes.byref(mask))
        return rx.value, ry.value

    def warp(self, x: int, y: int) -> None:
        xlib.XWarpPointer(self.display, 0, self.root, 0, 0, 0, 0, x, y)
        xlib.XFlush(self.display)

    def confine_pointer(self, x: int, y: int, width: int, height: int) -> list[int]:
        """Barrières XFixes autour d'un rectangle : aucune saisie exclusive."""
        right, bottom = x + width, y + height
        lines = [(x, y, x, bottom), (right, y, right, bottom),
                 (x, y, right, y), (x, bottom, right, bottom)]
        barriers = [xfixes.XFixesCreatePointerBarrier(self.display, self.root, *line, 0, 0, None)
                    for line in lines]
        if self.sync_error():
            self.release_barriers(barriers)
            raise X11Error("Barrières XFixes refusées par le serveur X.")
        return barriers

    def release_barriers(self, barriers: list[int]) -> None:
        for barrier in barriers:
            if barrier:
                xfixes.XFixesDestroyPointerBarrier(self.display, barrier)
        self.sync_error()

    def hide_cursor(self, hidden: bool) -> None:
        (xfixes.XFixesHideCursor if hidden else xfixes.XFixesShowCursor)(self.display, self.root)
        self.sync_error()

    # -- raccourci global ------------------------------------------------
    def grab_hotkey(self, keysym_name: str, modifiers: int = ControlMask) -> tuple[int, int]:
        keycode = xlib.XKeysymToKeycode(self.display, xlib.XStringToKeysym(keysym_name.encode()))
        if not keycode:
            raise X11Error(f"Touche {keysym_name} inconnue.")
        for extra in (0, LockMask, Mod2Mask, LockMask | Mod2Mask):
            xlib.XGrabKey(self.display, keycode, modifiers | extra, self.root, 0, 1, 1)
        if self.sync_error():
            self.ungrab_hotkey((keycode, modifiers))
            raise X11Error(f"Raccourci {'Ctrl+Maj' if modifiers & ShiftMask else 'Ctrl'}+{keysym_name} "
                           "déjà utilisé par une autre application.")
        return keycode, modifiers

    def ungrab_hotkey(self, grab: tuple[int, int]) -> None:
        keycode, modifiers = grab
        for extra in (0, LockMask, Mod2Mask, LockMask | Mod2Mask):
            xlib.XUngrabKey(self.display, keycode, modifiers | extra, self.root)
        self.sync_error()

    def pressed_keycodes(self) -> set[int]:
        """Touches saisies par ``grab_hotkey`` pressées depuis le dernier appel."""
        pressed = set()
        event = XEvent()
        while xlib.XPending(self.display):
            xlib.XNextEvent(self.display, ctypes.byref(event))
            if event.type == KeyPress:
                pressed.add(event.xkey.keycode)
        return pressed


class WindowCapturer:
    """Capture le contenu d'une fenêtre cliente (sans bordures), même recouverte.

    La fenêtre est redirigée par XComposite en mode automatique : le serveur X
    conserve son contenu dans un pixmap hors écran, que ``XShmGetImage`` lit
    dans un segment de mémoire partagée.  Le bureau, les décorations et les
    fenêtres placées au-dessus (dont la vue Sup-Eirb) ne sont jamais lus.
    """

    def __init__(self, window: int, connection: X11Connection | None = None):
        self.connection = connection or X11Connection()
        self._owns_connection = connection is None
        self.window = window
        self.display = self.connection.display
        self.use_shm = bool(xext.XShmQueryExtension(self.display))
        self._image = None
        self._shm = XShmSegmentInfo()
        self._size = (0, 0, 0)
        self._pixmap = 0
        self.redirected = False
        xcomposite.XCompositeRedirectWindow(self.display, window, CompositeRedirectAutomatic)
        # BadAccess si un autre client a déjà redirigé la fenêtre : la lecture reste possible.
        self.redirected = self.connection.sync_error() == 0

    def _release_pixmap(self) -> None:
        if self._pixmap:
            xlib.XFreePixmap(self.display, self._pixmap)
            self.connection.sync_error()
            self._pixmap = 0

    def _release_image(self) -> None:
        self._release_pixmap()
        if self._image is not None:
            xext.XShmDetach(self.display, ctypes.byref(self._shm))
            self.connection.sync_error()
            xlib.XDestroyImage(self._image)  # libère aussi la structure, pas le segment.
            libc.shmdt(self._shm.shmaddr)
            self._image = None

    def _prepare(self, attrs: XWindowAttributes) -> None:
        key = (attrs.width, attrs.height, attrs.depth)
        if self._image is not None and self._size == key:
            if not self._pixmap:
                self._name_pixmap()
            return
        self._release_image()
        image = xext.XShmCreateImage(self.display, attrs.visual, attrs.depth, ZPixmap, None,
                                     ctypes.byref(self._shm), attrs.width, attrs.height)
        if not image:
            raise X11Error("XShmCreateImage a échoué.")
        size = image.contents.bytes_per_line * image.contents.height
        shmid = libc.shmget(IPC_PRIVATE, size, IPC_CREAT | 0o600)
        if shmid < 0:
            xlib.XDestroyImage(image)
            raise X11Error("Segment de mémoire partagée indisponible.")
        address = libc.shmat(shmid, None, 0)
        self._shm.shmid, self._shm.shmaddr, self._shm.readOnly = shmid, address, 0
        image.contents.data = address
        ok = xext.XShmAttach(self.display, ctypes.byref(self._shm))
        error = self.connection.sync_error()
        libc.shmctl(shmid, IPC_RMID, None)  # libéré automatiquement au détachement.
        if not ok or error:
            libc.shmdt(address)
            xlib.XDestroyImage(image)
            raise X11Error("XShmAttach a échoué.")
        self._image, self._size = image, key
        self._name_pixmap()

    def _name_pixmap(self) -> None:
        # Le pixmap XComposite contient la fenêtre entière, même hors écran ou
        # recouverte ; il doit être renommé après chaque redimensionnement.
        if self.redirected:
            pixmap = xcomposite.XCompositeNameWindowPixmap(self.display, self.window)
            self._pixmap = 0 if self.connection.sync_error() else pixmap

    def grab(self) -> np.ndarray | None:
        """Retourne une image BGR uint8 ou ``None`` si la fenêtre est masquée/réduite.

        Lève ``X11Error`` si la fenêtre n'existe plus.
        """
        attrs = self.connection.attributes(self.window)
        if attrs is None:
            raise X11Error("La fenêtre du jeu a été fermée.")
        if attrs.map_state != IsViewable or attrs.width < 2 or attrs.height < 2:
            return None
        if self.use_shm:
            self._prepare(attrs)
            drawable = self._pixmap or self.window
            ok = xext.XShmGetImage(self.display, drawable, self._image, 0, 0, AllPlanes)
            if self.connection.sync_error() or not ok:
                self._release_pixmap()  # redimensionnement en cours : image suivante.
                return None
            image = self._image.contents
            raw = np.ctypeslib.as_array(ctypes.cast(image.data, ctypes.POINTER(ctypes.c_uint8)),
                                        shape=(image.height, image.bytes_per_line))
        else:  # pragma: no cover - X distant sans MIT-SHM
            pointer = xlib.XGetImage(self.display, self.window, 0, 0, attrs.width,
                                     attrs.height, AllPlanes, ZPixmap)
            if self.connection.sync_error() or not pointer:
                return None
            image = pointer.contents
            raw = np.ctypeslib.as_array(ctypes.cast(image.data, ctypes.POINTER(ctypes.c_uint8)),
                                        shape=(image.height, image.bytes_per_line)).copy()
            xlib.XDestroyImage(pointer)
        if image.bits_per_pixel != 32:
            raise X11Error(f"Format de pixel non pris en charge : {image.bits_per_pixel} bits.")
        pixels = raw.reshape(image.height, image.bytes_per_line // 4, 4)[:, :image.width, :3]
        # Une seule copie : sortie de la mémoire partagée vers un tableau BGR contigu.
        return np.ascontiguousarray(pixels)

    def close(self) -> None:
        if self.display is None:
            return
        self._release_image()
        if self.redirected:
            xcomposite.XCompositeUnredirectWindow(self.display, self.window,
                                                  CompositeRedirectAutomatic)
            self.connection.sync_error()
        if self._owns_connection:
            self.connection.close()
        self.display = None
