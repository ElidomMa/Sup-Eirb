"""Widgets d'affichage : vue simple, côte à côte et comparaison à curseur."""

from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QWidget

from desktop.play import fit_rect, to_qimage

MODES = ("original", "enhanced", "side", "split")
MODE_LABELS = {"original": "Original", "enhanced": "Super-résolu", "side": "Côte à côte",
               "split": "Curseur"}


class _Scaled:
    """Cache d'une image redimensionnée pour un rectangle cible donné."""

    def __init__(self):
        self.key = None
        self.source = None  # référence conservée : l'identité ne peut pas être recyclée
        self.array = None
        self.qimage = None

    def get(self, image: np.ndarray, width: int, height: int, nearest: bool):
        key = (width, height, nearest)
        if key != self.key or image is not self.source:
            self.source = image
            if (image.shape[1], image.shape[0]) == (width, height):
                scaled = image
            else:
                if width < image.shape[1]:
                    # Réduction : même filtre des deux côtés, comparaison équitable.
                    method = cv2.INTER_AREA
                elif nearest:
                    method = cv2.INTER_NEAREST  # pixels d'origine visibles à l'agrandissement
                else:
                    method = cv2.INTER_LINEAR
                scaled = cv2.resize(image, (width, height), interpolation=method)
            self.array = np.ascontiguousarray(scaled)
            self.qimage = to_qimage(self.array)
            self.key = key
        return self.qimage


class CompareView(QWidget):
    """Affiche une image ou compare deux images de la même scène.

    L'image de gauche est agrandie au plus proche voisin (pixels d'origine
    visibles) ; celle de droite en bilinéaire si l'écran l'exige.
    """

    def __init__(self, placeholder: str = "", parent=None):
        super().__init__(parent)
        self.setMinimumSize(320, 200)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.mode = "side"
        self.left = self.right = None
        self.left_label = "Original"
        self.right_label = "Super-résolu"
        self.placeholder = placeholder
        self.split = 0.5
        self._scaled = [_Scaled(), _Scaled()]
        self.setMouseTracking(False)

    def set_mode(self, mode: str):
        self.mode = mode
        self.update()

    def set_images(self, left, right, left_label=None, right_label=None):
        self.left, self.right = left, right
        if left_label is not None:
            self.left_label = left_label
        if right_label is not None:
            self.right_label = right_label
        self.update()

    def clear(self, placeholder: str | None = None):
        self.left = self.right = None
        if placeholder is not None:
            self.placeholder = placeholder
        self.update()

    # -- interaction curseur ---------------------------------------------
    def _set_split(self, x):
        self.split = min(1.0, max(0.0, x / max(1, self.width())))
        self.update()

    def mousePressEvent(self, event):
        if self.mode == "split":
            self._set_split(event.position().x())

    def mouseMoveEvent(self, event):
        if self.mode == "split" and event.buttons() & Qt.MouseButton.LeftButton:
            self._set_split(event.position().x())

    # -- dessin ------------------------------------------------------------
    def _draw(self, painter, slot, image, area: QRect, nearest: bool, label: str):
        rect = fit_rect(image.shape[1], image.shape[0], area.width(), area.height())
        rect.translate(area.topLeft())
        painter.drawImage(rect.topLeft(), self._scaled[slot].get(image, rect.width(),
                                                                  rect.height(), nearest))
        self._label(painter, rect, label, image)
        return rect

    def _label(self, painter, rect, text, image):
        text = f"{text}  {image.shape[1]}×{image.shape[0]}"
        painter.setFont(QFont("Sans", 9))
        metrics = painter.fontMetrics()
        box = QRect(rect.x() + 6, rect.y() + 6, metrics.horizontalAdvance(text) + 12,
                    metrics.height() + 6)
        painter.fillRect(box, QColor(0, 0, 0, 150))
        painter.setPen(Qt.GlobalColor.white)
        painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(24, 24, 27))
        left, right = self.left, self.right
        if left is None and right is None:
            painter.setPen(QColor(160, 160, 170))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.placeholder)
            painter.end()
            return
        area = self.rect()
        mode = self.mode
        if mode == "original" or right is None:
            self._draw(painter, 0, left if left is not None else right, area, True,
                       self.left_label if left is not None else self.right_label)
        elif mode == "enhanced" or left is None:
            self._draw(painter, 1, right, area, False, self.right_label)
        elif mode == "side":
            half = area.width() // 2
            self._draw(painter, 0, left, QRect(0, 0, half - 2, area.height()), True,
                       self.left_label)
            self._draw(painter, 1, right, QRect(half + 2, 0, area.width() - half - 2,
                                                area.height()), False, self.right_label)
        else:  # curseur : les deux images superposées dans le même rectangle
            rect = fit_rect(right.shape[1], right.shape[0], area.width(), area.height())
            split_x = round(self.split * area.width())
            painter.save()
            painter.setClipRect(QRect(0, 0, split_x, area.height()))
            painter.drawImage(rect.topLeft(), self._scaled[0].get(left, rect.width(),
                                                                  rect.height(), True))
            painter.restore()
            painter.save()
            painter.setClipRect(QRect(split_x, 0, area.width() - split_x, area.height()))
            painter.drawImage(rect.topLeft(), self._scaled[1].get(right, rect.width(),
                                                                  rect.height(), False))
            painter.restore()
            painter.setPen(QPen(QColor(255, 255, 255, 220), 2))
            painter.drawLine(split_x, rect.top(), split_x, rect.bottom())
            self._label(painter, rect, f"◀ {self.left_label}", left)
            text_rect = QRect(rect.right() - 260, rect.y(), 260, 30)
            self._label(painter, text_rect, f"{self.right_label} ▶", right)
        painter.end()
