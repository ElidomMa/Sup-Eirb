"""Mode jeu plein écran : on voit l'image super-résolue, on joue au vrai jeu.

Principe (X11) :

* une fenêtre plein écran *override-redirect*, non focalisable et transparente
  aux entrées (forme d'entrée vide) affiche le rendu super-résolu au-dessus du
  jeu ;
* le jeu garde le focus clavier : le clavier lui parvient directement ;
* le pointeur réel est confiné au rectangle de la fenêtre du jeu par des
  barrières XFixes (aucune saisie exclusive, aucun événement synthétique) :
  clics, molette et mouvements relatifs arrivent nativement au jeu ;
* le curseur système est masqué et un curseur virtuel est dessiné à la
  position correspondante sur l'image agrandie ;
* Ctrl+F12 (raccourci global X11) quitte le mode jeu.

La capture du jeu passe par XComposite : la surcouche n'est jamais capturée.
"""

from __future__ import annotations

import time

import cv2
import numpy as np
from PySide6.QtCore import QObject, QPointF, QRect, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen

from desktop.x11 import ControlMask, ShiftMask, X11Connection, X11Error, xlib

# Raccourcis globaux du mode jeu (Ctrl + touche de fonction), configurables dans
# les paramètres : action -> touche.  Ctrl+F1..F12 évite les conflits avec les jeux.
DEFAULT_HOTKEYS = {"quit": "F12", "capture": "F9", "next_model": "F5", "toggle_sr": "F6"}
ACTION_LABELS = {"quit": "quitter", "capture": "capture", "next_model": "modèle suivant",
                 "toggle_sr": "SR on/off"}
HOTKEY = DEFAULT_HOTKEYS["quit"]
HOTKEY_LABEL = "Ctrl+Maj+F12"
CAPTURE_KEY = DEFAULT_HOTKEYS["capture"]
CAPTURE_LABEL = "Ctrl+F9"
MODEL_KEY = DEFAULT_HOTKEYS["next_model"]
MODEL_LABEL = "Ctrl+F5"


def hotkey_label(key: str, action: str | None = None) -> str:
    modifier = "Ctrl+Maj" if action == "quit" else "Ctrl"
    return f"{modifier}+{key}"


def banner_text(hotkeys: dict) -> str:
    return " · ".join(f"{hotkey_label(hotkeys[a], a)} : {ACTION_LABELS[a]}" for a in ACTION_LABELS
                      if a in hotkeys)


def fit_rect(width: int, height: int, area_w: int, area_h: int) -> QRect:
    if width <= 0 or height <= 0:
        return QRect(0, 0, area_w, area_h)
    ratio = min(area_w / width, area_h / height)
    w, h = max(1, round(width * ratio)), max(1, round(height * ratio))
    return QRect((area_w - w) // 2, (area_h - h) // 2, w, h)


def to_qimage(image: np.ndarray) -> QImage:
    """Vue sans copie d'un tableau BGR contigu ; le tableau doit rester vivant."""
    height, width = image.shape[:2]
    return QImage(image.data, width, height, image.strides[0], QImage.Format.Format_BGR888)


class PlayOverlay(QObject):
    """Encapsule le QWidget plein écran (créé à la demande)."""

    def __init__(self):
        super().__init__()
        from PySide6.QtWidgets import QWidget

        class Surface(QWidget):
            def __init__(inner):
                super().__init__(None, Qt.WindowType.Window
                                 | Qt.WindowType.FramelessWindowHint
                                 | Qt.WindowType.WindowStaysOnTopHint
                                 | Qt.WindowType.X11BypassWindowManagerHint
                                 | Qt.WindowType.WindowDoesNotAcceptFocus
                                 | Qt.WindowType.WindowTransparentForInput)
                inner.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
                inner.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
                inner.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
                inner.setWindowTitle("Sup-Eirb — mode jeu")
                inner.frame = None
                inner.qimage = None
                inner.target = QRect()
                inner.cursor_pos = None
                inner.hud = ""
                inner.banner_until = 0.0
                inner.banner = banner_text(DEFAULT_HOTKEYS)

            def paintEvent(inner, event):
                painter = QPainter(inner)
                painter.fillRect(inner.rect(), Qt.GlobalColor.black)
                if inner.qimage is not None:
                    painter.drawImage(inner.target.topLeft(), inner.qimage)
                if inner.cursor_pos is not None:
                    _draw_cursor(painter, inner.cursor_pos)
                if inner.hud:
                    painter.setFont(QFont("Sans", 10))
                    painter.setPen(QColor(255, 255, 255, 200))
                    painter.drawText(12, inner.height() - 12, inner.hud)
                if time.monotonic() < inner.banner_until:
                    painter.setFont(QFont("Sans", 16, QFont.Weight.Bold))
                    box = QRect(0, 24, inner.width(), 40)
                    painter.fillRect(box.adjusted(inner.width() // 6, 0, -inner.width() // 6, 0),
                                     QColor(0, 0, 0, 160))
                    painter.setPen(Qt.GlobalColor.white)
                    painter.drawText(box, Qt.AlignmentFlag.AlignCenter, inner.banner)
                painter.end()

        self.widget = Surface()

    def set_frame(self, image: np.ndarray) -> None:
        widget = self.widget
        rect = fit_rect(image.shape[1], image.shape[0], widget.width(), widget.height())
        if (image.shape[1], image.shape[0]) != (rect.width(), rect.height()):
            # Agrandissement final bilinéaire vers la taille d'écran (≈1 ms en 1080p).
            image = cv2.resize(image, (rect.width(), rect.height()), interpolation=cv2.INTER_LINEAR)
        widget.frame = np.ascontiguousarray(image)
        widget.qimage = to_qimage(widget.frame)
        widget.target = rect
        widget.update()


def _draw_cursor(painter: QPainter, position: QPointF) -> None:
    path = QPainterPath(position)
    x, y = position.x(), position.y()
    for dx, dy in ((0, 17), (4.5, 13), (8, 20), (10.5, 19), (7, 12), (12.5, 12)):
        path.lineTo(x + dx, y + dy)
    path.closeSubpath()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.fillPath(path, Qt.GlobalColor.white)
    painter.setPen(QPen(Qt.GlobalColor.black, 1.2))
    painter.drawPath(path)


class BasePlayController(QObject):
    """Partie commune à toutes les plateformes : surcouche, signaux, raccourcis.

    ``action`` est émis avec « quit », « capture », « next_model » ou « toggle_sr ».
    """

    stopped = Signal(str)
    action = Signal(str)
    capture_requested = Signal()
    next_model_requested = Signal()

    def __init__(self, parent=None, hotkeys: dict | None = None):
        super().__init__(parent)
        self.overlay: PlayOverlay | None = None
        self.hotkeys = dict(hotkeys or DEFAULT_HOTKEYS)
        self.action.connect(self._dispatch)

    def _dispatch(self, name: str):
        if name == "capture":
            self.capture_requested.emit()
        elif name == "next_model":
            self.next_model_requested.emit()
        elif name == "quit":
            self.stop(f"Mode jeu quitté ({hotkey_label(self.hotkeys['quit'], 'quit')}).")

    def _show_overlay(self, screen):
        self.overlay = PlayOverlay()
        widget = self.overlay.widget
        widget.banner = banner_text(self.hotkeys)
        widget.setGeometry(screen.geometry())
        widget.banner_until = time.monotonic() + 4
        widget.show()
        return widget

    def _hide_overlay(self):
        if self.overlay is not None:
            self.overlay.widget.close()
            self.overlay.widget.deleteLater()
            self.overlay = None

    def set_frame(self, image: np.ndarray, hud: str = "") -> None:
        if self.overlay is not None:
            self.overlay.widget.hud = hud
            self.overlay.set_frame(image)

    @property
    def active(self) -> bool:
        raise NotImplementedError

    def start(self, window: int, screen) -> None:
        raise NotImplementedError

    def stop(self, reason: str = "") -> None:
        raise NotImplementedError


class PlayController(BasePlayController):
    """Mode jeu X11 ; toutes les requêtes X11 restent dans le thread GUI."""

    def __init__(self, parent=None, hotkeys: dict | None = None):
        super().__init__(parent, hotkeys)
        self.connection: X11Connection | None = None
        self.window = 0
        self.barriers: list[int] = []
        self.grabs: dict[str, list[tuple[int, int]]] = {}
        self.cursor_hidden = False
        self.game_rect = (0, 0, 0, 0)
        self.last_motion = 0.0
        self.last_pointer = None
        self.timer = QTimer(self)
        self.timer.setInterval(8)
        self.timer.timeout.connect(self._tick)
        self._ticks = 0

    @property
    def active(self) -> bool:
        return self.connection is not None

    def start(self, window: int, screen) -> None:
        """``screen`` : QScreen qui contient la fenêtre du jeu."""
        if self.active:
            return
        self.connection = X11Connection()
        try:
            info = self.connection.window_info(window)
            if info is None or not info.viewable:
                raise X11Error("La fenêtre du jeu n'est pas visible.")
            self.window = window
            self._show_overlay(screen)
            self.connection.activate(window)  # focus clavier au jeu
            self._confine(info)
            self.connection.warp(info.x + info.width // 2, info.y + info.height // 2)
            self.connection.hide_cursor(True)
            self.cursor_hidden = True
            for name, key in self.hotkeys.items():
                try:
                    modifiers = ControlMask | ShiftMask if name == "quit" else ControlMask
                    self.grabs[name] = [self.connection.grab_hotkey(key, modifiers=modifiers)]
                except X11Error:
                    if name == "quit":
                        raise  # sans raccourci de sortie, le mode jeu n'est pas activé
                    # sinon : raccourci pris par une autre application, action ignorée
        except Exception:
            self.stop("")
            raise
        self.timer.start()

    def _confine(self, info) -> None:
        if self.barriers:
            self.connection.release_barriers(self.barriers)
            self.barriers = []
        self.game_rect = (info.x, info.y, info.width, info.height)
        self.barriers = self.connection.confine_pointer(*self.game_rect)

    def _tick(self) -> None:
        if not self.active:
            return
        self._ticks += 1
        try:
            pressed = self.connection.pressed_keycodes()
            for name, grabs in list(self.grabs.items()):
                if any(grab[0] in pressed for grab in grabs):
                    self.action.emit(name)
            if not self.active:
                return
            if self._ticks % 40 == 0:  # ~3 fois par seconde : déplacement / fermeture
                info = self.connection.window_info(self.window)
                if info is None:
                    self.stop("La fenêtre du jeu a été fermée.")
                    return
                rect = (info.x, info.y, info.width, info.height)
                if rect != self.game_rect:
                    self._confine(info)
                # Le jeu activé peut repasser au-dessus : la surcouche est remontée.
                xlib.XRaiseWindow(self.connection.display, int(self.overlay.widget.winId()))
                self.connection.sync_error()
            pointer = self.connection.pointer()
            widget = self.overlay.widget
            if pointer != self.last_pointer:
                self.last_pointer = pointer
                self.last_motion = time.monotonic()
            x, y, w, h = self.game_rect
            target = widget.target
            # Curseur virtuel masqué après 2 s d'immobilité (jeux au clavier).
            if time.monotonic() - self.last_motion < 2.0 and w and h:
                widget.cursor_pos = QPointF(target.x() + (pointer[0] - x + 0.5) * target.width() / w,
                                            target.y() + (pointer[1] - y + 0.5) * target.height() / h)
            else:
                widget.cursor_pos = None
            if self._ticks % 2 == 0:
                widget.update()
        except X11Error as exc:
            self.stop(str(exc))

    def stop(self, reason: str = "") -> None:
        self.timer.stop()
        connection, self.connection = self.connection, None
        if connection is not None:
            try:
                for grabs in self.grabs.values():
                    for grab in grabs:
                        connection.ungrab_hotkey(grab)
                if self.barriers:
                    connection.release_barriers(self.barriers)
                if self.cursor_hidden:
                    connection.hide_cursor(False)
            finally:
                connection.close()  # le serveur X libère de toute façon les ressources
        self.grabs = {}
        self.barriers, self.cursor_hidden = [], False
        self._hide_overlay()
        if connection is not None:
            self.stopped.emit(reason)
