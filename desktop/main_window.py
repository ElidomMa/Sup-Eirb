"""Fenêtre principale de l'application desktop Sup-Eirb."""

from __future__ import annotations

import json
import os
from pathlib import Path
import threading
import time

from PySide6.QtCore import QObject, QPoint, QSettings, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QGuiApplication, QIcon, QKeySequence, QShortcut
from PySide6.QtWidgets import (QApplication, QButtonGroup, QComboBox, QFileDialog, QFormLayout,
                               QGridLayout, QGroupBox, QHBoxLayout, QInputDialog, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QMainWindow, QMessageBox,
                               QPushButton, QSizePolicy, QSpinBox, QStackedWidget, QToolButton,
                               QVBoxLayout, QWidget)

from desktop import games as games_mod
from desktop.capture import CaptureWorker, LatestSlot, PortalSource, session_type
from desktop.engines import (BACKEND_LABELS, BACKENDS, METHODS, EngineSpec, cuda_available,
                             remote_health, scales_for)
from desktop.inference import InferenceWorker, Job
from desktop import backends
from desktop.play import CAPTURE_LABEL, DEFAULT_HOTKEYS, HOTKEY_LABEL, hotkey_label
from desktop.recorder import SESSIONS_ROOT, SessionRecorder, list_sessions, load_session
from desktop.widgets import MODE_LABELS, CompareView

REMOTE_CODECS = [("JPEG 95 → JPEG 90 (défaut)", {"out_codec": "jpeg", "quality": 90}),
                 ("JPEG 95 → JPEG 80 (réseau lent)", {"out_codec": "jpeg", "quality": 80}),
                 ("Brut, sans perte (réseau local rapide)",
                  {"out_codec": "raw", "quality": 0, "in_codec": "raw"})]
RECORD_RATES = [("1 image / s", 1.0), ("2 images / s", 0.5), ("5 images / s", 0.2),
                ("10 images / s", 0.1), ("Chaque image", 0.0), ("1 image / 5 s", 5.0),
                ("1 image / 30 s", 30.0)]

STYLE = """
QMainWindow, QWidget { background: #18181b; color: #e4e4e7; font-size: 10pt; }
QGroupBox { border: 1px solid #3f3f46; border-radius: 6px; margin-top: 14px; padding: 8px 6px 6px 6px; }
QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; color: #a1a1aa; }
QPushButton, QToolButton { background: #27272a; border: 1px solid #3f3f46; border-radius: 5px; padding: 5px 10px; }
QPushButton:hover, QToolButton:hover { background: #3f3f46; }
QPushButton:checked, QToolButton:checked { background: #2563eb; border-color: #2563eb; color: white; }
QPushButton:disabled { color: #71717a; }
QPushButton#primary { background: #2563eb; border-color: #2563eb; color: white; font-weight: bold; }
QPushButton#danger { background: #7f1d1d; border-color: #991b1b; }
QComboBox, QLineEdit { background: #27272a; border: 1px solid #3f3f46; border-radius: 5px; padding: 4px 6px; }
QListWidget { background: #1f1f23; border: 1px solid #3f3f46; border-radius: 5px; }
QTabWidget::pane { border: none; }
QTabBar::tab { background: #27272a; padding: 6px 16px; border-top-left-radius: 5px; border-top-right-radius: 5px; margin-right: 2px; }
QTabBar::tab:selected { background: #2563eb; color: white; }
QLabel#stats { font-family: monospace; color: #a1a1aa; }
QLabel#status { color: #fbbf24; }
QListWidget#nav { background: #0f0f12; border: none; border-right: 1px solid #27272a; font-size: 11pt; padding: 10px 6px; }
QListWidget#nav::item { padding: 10px 12px; margin: 2px 0; border-radius: 6px; }
QListWidget#nav::item:selected { background: #2563eb; color: white; }
QListWidget#nav::item:hover:!selected { background: #1f1f23; }
QTableWidget { background: #1f1f23; gridline-color: #3f3f46; border: 1px solid #3f3f46; }
QHeaderView::section { background: #27272a; padding: 4px; border: none; }
QProgressBar { border: 1px solid #3f3f46; border-radius: 4px; text-align: center; }
QProgressBar::chunk { background: #2563eb; }
"""


class Bridge(QObject):
    """Signaux émis depuis les threads de travail, reçus dans le thread GUI."""
    status = Signal(str, str)
    capture_closed = Signal(str)
    job_done = Signal(object, object, object)
    remote_checked = Signal(object)
    game_stopped = Signal()


def _segmented(labels: dict, parent_layout, on_change, initial, columns=4):
    group = QButtonGroup(parent_layout)
    row = QGridLayout()
    row.setSpacing(3)
    buttons = {}
    for key, text in labels.items():
        button = QToolButton()
        button.setText(text)
        button.setCheckable(True)
        button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        group.addButton(button)
        buttons[key] = button
        position = len(buttons) - 1
        row.addWidget(button, position // columns, position % columns)
        button.clicked.connect(lambda _=False, k=key: on_change(k))
    buttons[initial].setChecked(True)
    parent_layout.addLayout(row)
    return buttons


class SpecSelector(QWidget):
    """Choix modèle / facteur / backend, limité aux combinaisons réellement disponibles."""

    changed = Signal()

    def __init__(self, methods=METHODS, default_method="U-Net"):
        super().__init__()
        form = QFormLayout(self)
        form.setContentsMargins(0, 0, 0, 0)
        self.method = QComboBox()
        self.method.addItems(methods)
        self.scale = QComboBox()
        self.backend = QComboBox()
        for key in BACKENDS:
            self.backend.addItem(BACKEND_LABELS[key], key)
        form.addRow("Modèle", self.method)
        form.addRow("Facteur", self.scale)
        form.addRow("Backend", self.backend)
        self.remote_info = None
        self.method.setCurrentText(default_method)
        self.backend.setCurrentIndex(0 if cuda_available() else 1)
        self.method.currentIndexChanged.connect(self._refresh)
        self.backend.currentIndexChanged.connect(self._refresh)
        self.scale.currentIndexChanged.connect(lambda _: self.changed.emit())
        self._refresh()

    def set_remote_info(self, info):
        self.remote_info = info
        self._refresh()

    def _refresh(self):
        model = self.backend.model()
        for row, key in enumerate(BACKENDS):
            enabled = {"cuda": cuda_available(), "cpu": True,
                       "remote": self.remote_info is not None}[key]
            model.item(row).setEnabled(enabled)
        current = self.scale.currentData()
        scales = scales_for(self.method.currentText(), self.backend.currentData(),
                            self.remote_info)
        self.scale.blockSignals(True)
        self.scale.clear()
        for scale in scales:
            self.scale.addItem("—" if scale == 1 else f"x{scale}", scale)
        if current in scales:
            self.scale.setCurrentIndex(scales.index(current))
        self.scale.blockSignals(False)
        self.scale.setEnabled(len(scales) > 1)
        self.changed.emit()

    def spec(self) -> EngineSpec | None:
        scale = self.scale.currentData()
        if scale is None:
            return None
        return EngineSpec(self.method.currentText(), int(scale), self.backend.currentData())

    def unavailable_reason(self) -> str:
        method, backend = self.method.currentText(), self.backend.currentData()
        if backend == "remote" and self.remote_info is None:
            return "Serveur DeepEIRB injoignable (tunnel SSH ?)."
        if backend == "remote":
            return f"{method} n'est pas servi par DeepEIRB ({', '.join(self.remote_info.get('models', []))})."
        if backend == "cuda" and not cuda_available():
            return "Aucun GPU compatible détecté : choisissez le backend CPU (plus lent)."
        return f"Aucun poids {method} disponible."


class HistoryTab(QWidget):
    def __init__(self, window: "MainWindow"):
        super().__init__()
        self.window = window
        self.session = None
        self.index = 0
        self.results: dict[str, dict[str, object]] = {}  # frame id -> libellé -> image
        layout = QHBoxLayout(self)
        side = QVBoxLayout()
        side.addWidget(QLabel("Sessions enregistrées"))
        self.sessions = QListWidget()
        self.sessions.currentItemChanged.connect(self._open_selected)
        side.addWidget(self.sessions, 1)
        row = QHBoxLayout()
        refresh = QPushButton("Actualiser")
        refresh.clicked.connect(self.refresh)
        folder = QPushButton("Ouvrir le dossier")
        folder.clicked.connect(self._open_folder)
        row.addWidget(refresh)
        row.addWidget(folder)
        side.addLayout(row)
        box = QGroupBox("Appliquer un modèle à l'image")
        box_layout = QVBoxLayout(box)
        self.selector = SpecSelector(methods=[m for m in METHODS if m != "Original"],
                                     default_method="SPAN")
        box_layout.addWidget(self.selector)
        self.apply_button = QPushButton("Appliquer")
        self.apply_button.setObjectName("primary")
        self.apply_button.clicked.connect(self.apply)
        box_layout.addWidget(self.apply_button)
        self.save_button = QPushButton("Enregistrer le résultat affiché")
        self.save_button.clicked.connect(self.save_result)
        box_layout.addWidget(self.save_button)
        side.addWidget(box)
        side_widget = QWidget()
        side_widget.setLayout(side)
        side_widget.setFixedWidth(300)
        layout.addWidget(side_widget)

        main = QVBoxLayout()
        compare = QHBoxLayout()
        compare.addWidget(QLabel("Gauche"))
        self.left_choice = QComboBox()
        compare.addWidget(self.left_choice, 1)
        compare.addWidget(QLabel("Droite"))
        self.right_choice = QComboBox()
        compare.addWidget(self.right_choice, 1)
        self.left_choice.currentIndexChanged.connect(self._show)
        self.right_choice.currentIndexChanged.connect(self._show)
        main.addLayout(compare)
        self.view = CompareView("Choisissez une session.")
        main.addWidget(self.view, 1)
        modes = {k: MODE_LABELS[k] for k in ("side", "split")}
        modes.update({"original": "Gauche seule", "enhanced": "Droite seule"})
        _segmented(modes, main, self.view.set_mode, "side")
        nav = QHBoxLayout()
        self.previous = QPushButton("◀ Précédente")
        self.previous.clicked.connect(lambda: self.move(-1))
        self.position = QLabel("—")
        self.position.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.next = QPushButton("Suivante ▶")
        self.next.clicked.connect(lambda: self.move(1))
        nav.addWidget(self.previous)
        nav.addWidget(self.position, 1)
        nav.addWidget(self.next)
        main.addLayout(nav)
        self.details = QLabel("")
        self.details.setObjectName("stats")
        self.details.setWordWrap(True)
        main.addWidget(self.details)
        layout.addLayout(main, 1)
        QShortcut(QKeySequence(Qt.Key.Key_Left), self, lambda: self.move(-1))
        QShortcut(QKeySequence(Qt.Key.Key_Right), self, lambda: self.move(1))
        self.refresh()

    def refresh(self):
        current = self.session.path if self.session else None
        self.sessions.blockSignals(True)
        self.sessions.clear()
        for path in list_sessions():
            item = QListWidgetItem(path.name + ("  (ancien format)" if path.parent.name == "captures" else ""))
            item.setData(Qt.ItemDataRole.UserRole, str(path))
            self.sessions.addItem(item)
            if current and path == current:
                self.sessions.setCurrentItem(item)
        self.sessions.blockSignals(False)

    def _open_folder(self):
        target = self.session.path if self.session else SESSIONS_ROOT
        target.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))

    def _open_selected(self, item, _previous=None):
        if item is None:
            return
        try:
            self.session = load_session(Path(item.data(Qt.ItemDataRole.UserRole)))
        except Exception as exc:
            self.window.set_status(f"Session illisible : {exc}")
            return
        self.index = 0
        self.results.clear()
        self._load_frame()

    def move(self, offset):
        if self.session and self.session.frames:
            self.index = (self.index + offset) % len(self.session.frames)
            self._load_frame()

    def _frame(self):
        if not self.session or not self.session.frames:
            return None
        return self.session.frames[self.index]

    def _read(self, path):
        import cv2
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        return image

    def _load_frame(self):
        frame = self._frame()
        if frame is None:
            self.view.clear("Session vide.")
            self.position.setText("—")
            self.details.setText("")
            return
        images = self.results.setdefault(frame.id, {})
        if "Original" not in images:
            images["Original"] = self._read(frame.original)
            if frame.enhanced and frame.enhanced.is_file():
                meta = frame.meta
                label = f"Enregistrée : {meta.get('model', '?')} x{meta.get('scale', '?')}"
                images[label] = self._read(frame.enhanced)
            for path in sorted((self.session.path / "reprocessed").glob(f"{frame.id}_*.png")):
                images["Fichier : " + path.stem.split("_", 1)[1]] = self._read(path)
        self.position.setText(f"Image {self.index + 1} / {len(self.session.frames)} — {frame.id}")
        meta = frame.meta
        if meta:
            self.details.setText(
                f"{meta.get('timestamp', '')} · jeu {meta.get('game', '?')} · {meta.get('model')} "
                f"x{meta.get('scale')} · {meta.get('backend')} ({meta.get('device', '')}) · entrée "
                f"{meta.get('input_size')} → sortie {meta.get('output_size')} · inférence "
                f"{meta.get('inference_ms')} ms · latence {meta.get('latency_ms')} ms · "
                f"{meta.get('fps')} FPS")
        else:
            self.details.setText(str(frame.original))
        self._fill_choices(images, prefer_right=None)

    def _fill_choices(self, images, prefer_right):
        labels = list(images)
        left, right = self.left_choice.currentText(), self.right_choice.currentText()
        for combo in (self.left_choice, self.right_choice):
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(labels)
        self.left_choice.setCurrentText(left if left in labels else "Original")
        if prefer_right in labels:
            self.right_choice.setCurrentText(prefer_right)
        elif right in labels and right != "Original":
            self.right_choice.setCurrentText(right)
        else:
            self.right_choice.setCurrentIndex(len(labels) - 1)
        for combo in (self.left_choice, self.right_choice):
            combo.blockSignals(False)
        self._show()

    def _show(self):
        frame = self._frame()
        if frame is None:
            return
        images = self.results.get(frame.id, {})
        left = images.get(self.left_choice.currentText())
        right = images.get(self.right_choice.currentText())
        self.view.set_images(left, right, self.left_choice.currentText(),
                             self.right_choice.currentText())

    def apply(self):
        frame = self._frame()
        spec = self.selector.spec()
        if frame is None:
            return
        if spec is None:
            self.window.set_status(self.selector.unavailable_reason())
            return
        original = self.results[frame.id]["Original"]
        job = Job(original, spec, self.window.bridge.job_done.emit, tag=(frame.id, spec))
        if not self.window.inference.submit(job):
            self.window.set_status("Inférence occupée, réessayez.")
            return
        self.apply_button.setEnabled(False)
        self.window.set_status(f"Application de {spec.label} sur {frame.id}…")

    def job_done(self, result, error, tag):
        self.apply_button.setEnabled(True)
        if error:
            self.window.set_status(error)
            return
        frame_id, spec = tag
        label = f"{spec.label} ({BACKEND_LABELS[spec.backend]})"
        self.results.setdefault(frame_id, {})[label] = result.output
        self.window.set_status(f"{spec.label} : {result.inference_ms:.1f} ms sur {result.device}")
        frame = self._frame()
        if frame is not None and frame.id == frame_id:
            self._fill_choices(self.results[frame_id], prefer_right=label)

    def save_result(self):
        import cv2
        frame = self._frame()
        label = self.right_choice.currentText()
        if frame is None or not label or label == "Original":
            return
        image = self.results.get(frame.id, {}).get(label)
        name = label.split(" (")[0].replace("Fichier : ", "").replace("Enregistrée : ", "")
        target = self.session.path / "reprocessed" / f"{frame.id}_{name.replace(' ', '_')}.png"
        target.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(target), image)
        self.window.set_status(f"Enregistré : {target}")


class MainWindow(QMainWindow):
    def __init__(self, remote_url: str):
        super().__init__()
        from desktop import __version__
        self.setWindowTitle(f"Sup-Eirb Studio {__version__} — AI Real-Time Super Resolution")
        self.setStyleSheet(STYLE)
        self.remote_url = remote_url
        self.session_kind = session_type()
        self.bridge = Bridge()
        self.inference_frames = LatestSlot()
        self.display_frames = LatestSlot()
        self.results = LatestSlot()
        self.recorder = SessionRecorder()
        self.inference = InferenceWorker(self.inference_frames, self.results, remote_url,
                                         on_result=self._record_result,
                                         on_status=self.bridge.status.emit)
        self.inference.start()
        self.capture: CaptureWorker | None = None
        self.process: games_mod.GameProcess | None = None
        self.game: games_mod.Game | None = None
        self.game_window = None
        self.finder_state = None
        self.last_result = None
        self.last_frame = None
        self.view_mode = "side"
        self._shown: list[float] = []
        from desktop.hardware import GpuMonitor
        self.gpu_monitor = GpuMonitor()
        self.gpu_monitor.start()
        self._fallback_shown = False
        self.display_latency = 0.0
        self.backend = backends.current()
        self.hotkeys = self._load_hotkeys()
        self._sr_saved = None
        self.play = self.backend.make_play(self, self.hotkeys) if self.backend.supports_play \
            else _NoPlay()
        self._connect_play()
        self.bridge.status.connect(self._worker_status)
        self.bridge.capture_closed.connect(self._capture_closed)
        self.bridge.remote_checked.connect(self._remote_checked)
        self.bridge.game_stopped.connect(lambda: self.set_status("Jeu arrêté."))
        self._build()
        self.bridge.job_done.connect(self.history.job_done)
        self.display_timer = QTimer(self)
        self.display_timer.setInterval(8)
        self.display_timer.timeout.connect(self._display_tick)
        self.display_timer.start()
        self.finder_timer = QTimer(self)
        self.finder_timer.setInterval(250)
        self.finder_timer.timeout.connect(self._finder_tick)
        self.watch_timer = QTimer(self)
        self.watch_timer.setInterval(500)
        self.watch_timer.timeout.connect(self._watch_tick)
        self.watch_timer.start()
        self.check_remote()
        self._load_settings()
        self._spec_changed()

    # ------------------------------------------------------------------ UI
    def _build(self):
        root = QWidget()
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.nav = QListWidget()
        self.nav.setObjectName("nav")
        self.nav.setFixedWidth(170)
        self.stack = QStackedWidget()
        outer.addWidget(self.nav)
        outer.addWidget(self.stack, 1)
        live = QWidget()
        layout = QHBoxLayout(live)
        side = QVBoxLayout()
        side.setSpacing(6)

        box = QGroupBox("Jeu")
        form = QVBoxLayout(box)
        row = QHBoxLayout()
        self.game_combo = QComboBox()
        row.addWidget(self.game_combo, 1)
        add = QToolButton()
        add.setText("+")
        add.setToolTip("Ajouter un jeu en choisissant son exécutable")
        add.clicked.connect(self.add_game)
        remove = QToolButton()
        remove.setText("−")
        remove.setToolTip("Retirer le jeu personnalisé sélectionné")
        remove.clicked.connect(self.remove_game)
        row.addWidget(add)
        row.addWidget(remove)
        form.addLayout(row)
        res_row = QHBoxLayout()
        self.input_width = QSpinBox()
        self.input_width.setRange(64, 1920)
        self.input_height = QSpinBox()
        self.input_height.setRange(64, 1080)
        for box_ in (self.input_width, self.input_height):
            box_.setSingleStep(2)
            box_.setSuffix(" px")
            box_.valueChanged.connect(self._size_changed)
        self.input_width.setToolTip("Résolution réduite d'entrée : taille de la fenêtre du jeu "
                                    "au lancement et taille maximale envoyée au modèle.")
        self.input_height.setToolTip(self.input_width.toolTip())
        res_row.addWidget(QLabel("Entrée"))
        res_row.addWidget(self.input_width, 1)
        res_row.addWidget(QLabel("×"))
        res_row.addWidget(self.input_height, 1)
        form.addLayout(res_row)
        buttons = QHBoxLayout()
        self.launch_button = QPushButton("▶ Lancer")
        self.launch_button.setObjectName("primary")
        self.launch_button.clicked.connect(self.launch_game)
        self.stop_button = QPushButton("■ Arrêter")
        self.stop_button.setObjectName("danger")
        self.stop_button.clicked.connect(self.stop_game)
        buttons.addWidget(self.launch_button)
        buttons.addWidget(self.stop_button)
        form.addLayout(buttons)
        self.game_label = QLabel("Aucun jeu lancé.")
        self.game_label.setWordWrap(True)
        form.addWidget(self.game_label)
        side.addWidget(box)

        box = QGroupBox("Super-résolution")
        box_layout = QVBoxLayout(box)
        self.selector = SpecSelector(default_method="U-Net" if cuda_available() else "Bicubique")
        self.selector.changed.connect(self._spec_changed)
        box_layout.addWidget(self.selector)
        remote_row = QHBoxLayout()
        self.remote_edit = QLineEdit(self.remote_url)
        self.remote_edit.setToolTip("Adresse locale du tunnel SSH vers DeepEIRB")
        self.remote_edit.editingFinished.connect(self.check_remote)
        test = QToolButton()
        test.setText("Tester")
        test.clicked.connect(self.check_remote)
        remote_row.addWidget(self.remote_edit, 1)
        remote_row.addWidget(test)
        box_layout.addLayout(remote_row)
        codec_form = QFormLayout()
        self.remote_codec = QComboBox()
        for label, options in REMOTE_CODECS:
            self.remote_codec.addItem(label, options)
        self.remote_codec.setToolTip("Compression envoi → retour (messages WebSocket binaires).")
        self.remote_codec.currentIndexChanged.connect(lambda _: self.check_remote())
        codec_form.addRow("Transfert", self.remote_codec)
        box_layout.addLayout(codec_form)
        self.remote_label = QLabel("DeepEIRB : vérification…")
        self.remote_label.setWordWrap(True)
        box_layout.addWidget(self.remote_label)
        side.addWidget(box)

        box = QGroupBox("Affichage")
        box_layout = QVBoxLayout(box)
        self.mode_buttons = _segmented(MODE_LABELS, box_layout, self.set_view_mode, "side",
                                       columns=2)
        self.play_button = QPushButton(self._play_label())
        self.play_button.setObjectName("primary")
        self.play_button.setToolTip(f"Rendu super-résolu en plein écran, commandes envoyées au "
                                    f"jeu. {HOTKEY_LABEL} pour quitter.")
        self.play_button.clicked.connect(self.toggle_play)
        box_layout.addWidget(self.play_button)
        side.addWidget(box)

        box = QGroupBox("Captures")
        box_layout = QVBoxLayout(box)
        rate_form = QFormLayout()
        self.record_rate = QComboBox()
        for label, interval in RECORD_RATES:
            self.record_rate.addItem(label, interval)
        self.record_rate.currentIndexChanged.connect(
            lambda _: self.recorder.set_interval(self.record_rate.currentData()))
        rate_form.addRow("Fréquence", self.record_rate)
        box_layout.addLayout(rate_form)
        row = QHBoxLayout()
        snap = QPushButton("📷 Capture")
        snap.setToolTip(f"Enregistre l'image courante (F9, ou {CAPTURE_LABEL} en mode jeu)")
        snap.clicked.connect(self.manual_capture)
        self.record_button = QPushButton("● Enregistrer")
        self.record_button.setCheckable(True)
        self.record_button.toggled.connect(self.toggle_recording)
        row.addWidget(snap)
        row.addWidget(self.record_button)
        box_layout.addLayout(row)
        self.record_label = QLabel("")
        self.record_label.setWordWrap(True)
        box_layout.addWidget(self.record_label)
        side.addWidget(box)
        side.addStretch(1)
        self.stats = QLabel("")
        self.stats.setObjectName("stats")
        side.addWidget(self.stats)

        side_widget = QWidget()
        side_widget.setLayout(side)
        side_widget.setFixedWidth(310)
        layout.addWidget(side_widget)
        center = QVBoxLayout()
        self.view = CompareView("Choisissez un jeu puis cliquez sur « Lancer ».")
        center.addWidget(self.view, 1)
        self.status = QLabel("")
        self.status.setObjectName("status")
        self.status.setWordWrap(True)
        center.addWidget(self.status)
        layout.addLayout(center, 1)

        self.history = HistoryTab(self)
        self.reload_games()
        from desktop.pages import BenchmarkPage, HardwarePage, LibraryPage, ModelsPage, SettingsPage
        self.models_page = ModelsPage(self)
        self.pages = {}
        for key, label, widget in [("home", "🏠  Accueil", live), ("library", "🎮  Bibliothèque", LibraryPage(self)),
                                   ("models", "🧠  Modèles", self.models_page),
                                   ("history", "🕘  Historique", self.history),
                                   ("bench", "⏱  Benchmarks", BenchmarkPage(self)),
                                   ("hardware", "🖥  Matériel", HardwarePage(self)),
                                   ("settings", "⚙  Paramètres", SettingsPage(self))]:
            self.pages[key] = self.stack.addWidget(widget)
            self.nav.addItem(QListWidgetItem(label))
        self.nav.currentRowChanged.connect(self._page_changed)
        self.nav.setCurrentRow(0)
        QShortcut(QKeySequence(Qt.Key.Key_F9), self, self.manual_capture)
        fullscreen = QShortcut(QKeySequence(Qt.Key.Key_F11), self, self.toggle_window_fullscreen)
        fullscreen.setContext(Qt.ShortcutContext.ApplicationShortcut)
        # Échap quitte le plein écran (fenêtre principale seulement : les boîtes de
        # dialogue gardent Échap pour Annuler).
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, self.exit_fullscreen)
        self.resize(1400, 860)

    def show_page(self, key: str):
        self.nav.setCurrentRow(self.pages[key])

    def _page_changed(self, row: int):
        self.stack.setCurrentIndex(row)
        if row == self.pages.get("history"):
            self.history.refresh()
        elif row == self.pages.get("models"):
            self.models_page.refresh()

    # ------------------------------------------------------------- statut
    def set_status(self, text: str):
        self.status.setText(text)

    def _worker_status(self, kind, message):
        import logging
        logging.getLogger("sup-eirb").log(logging.WARNING if kind == "error" else logging.INFO,
                                          message)
        self.set_status(message)

    # -------------------------------------------------------------- jeux
    def reload_games(self, select: str | None = None):
        self.games = games_mod.all_games()
        self.game_combo.clear()
        for game in self.games:
            self.game_combo.addItem(game.name + ("" if game.builtin else "  (perso)"))
        if not self.games:
            self.game_combo.addItem("Aucun jeu : installez SuperTuxKart ou ajoutez-en un")
        if select:
            names = [g.name for g in self.games]
            if select in names:
                self.game_combo.setCurrentIndex(names.index(select))

    def selected_game(self):
        index = self.game_combo.currentIndex()
        return self.games[index] if 0 <= index < len(self.games) else None

    def add_game(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choisir l'exécutable du jeu",
                                              "/usr/games" if Path("/usr/games").is_dir() else str(Path.home()))
        if not path:
            return
        arguments, ok = QInputDialog.getText(self, "Arguments", "Arguments éventuels (facultatif) :")
        if not ok:
            return
        try:
            game = games_mod.game_from_executable(path, arguments)
        except ValueError as exc:
            QMessageBox.warning(self, "Jeu invalide", str(exc))
            return
        name, ok = QInputDialog.getText(self, "Nom du jeu", "Nom affiché :", text=game.name)
        if ok and name.strip():
            game.name = name.strip()
        custom = games_mod.load_custom_games() + [game]
        games_mod.save_custom_games(custom)
        self.reload_games(select=game.name)
        self.set_status(f"{game.name} ajouté.")

    def remove_game(self):
        game = self.selected_game()
        if game is None or game.builtin:
            self.set_status("Seuls les jeux ajoutés peuvent être retirés.")
            return
        custom = [g for g in games_mod.load_custom_games()
                  if not (g.name == game.name and g.command == game.command)]
        games_mod.save_custom_games(custom)
        self.reload_games()

    def launch_game(self):
        if self.process is not None and self.process.running():
            self.set_status("Un jeu est déjà lancé : arrêtez-le d'abord.")
            return
        game = self.selected_game()
        if game is None:
            self.set_status("Aucun jeu disponible.")
            return
        self._stop_capture()
        self.game = game
        size = self.input_size()
        self._save_settings()
        if self.session_kind == "wayland" and not os.environ.get("DISPLAY"):
            self.process = games_mod.GameProcess(game, size)
            self._start_portal()
            return
        try:
            windows = self.backend.list_windows()
        except Exception as exc:
            self.set_status(f"Liste des fenêtres indisponible : {exc}")
            return
        existing = games_mod.match_window(windows, game, set(), {w.xid for w in windows},
                                          os.getpid())
        if existing is not None and existing.viewable:
            self.set_status(f"{game.name} est déjà ouvert : capture de sa fenêtre.")
            self._start_capture(existing)
            return
        try:
            self.process = games_mod.GameProcess(game, size)
        except OSError as exc:
            self.set_status(f"Lancement impossible : {exc}")
            return
        self.finder_state = {"ignored": {w.xid for w in windows}, "deadline": time.monotonic() + 90,
                             "last": None, "since": time.monotonic()}
        self.finder_timer.start()
        self.game_label.setText(f"{game.name} : lancement (PID {self.process.pid})…\n"
                                f"Journal : {self.process.log_path.name}")
        self.set_status("Recherche automatique de la fenêtre du jeu…")

    def _finder_tick(self):
        state, game, process = self.finder_state, self.game, self.process
        if state is None or game is None:
            self.finder_timer.stop()
            return
        # Un lanceur (Steam, Rockstar Launcher…) se termine normalement (code 0) après avoir
        # démarré le jeu : la recherche de la fenêtre continue jusqu'au délai.
        if process is not None and not process.running() and process.popen.returncode == 0:
            if not state.get("launcher_done"):
                state["launcher_done"] = True
                self.set_status(f"{game.name} : lanceur terminé, recherche de la fenêtre du jeu…")
        elif process is not None and not process.running():
            self.finder_timer.stop()
            self.finder_state = None
            tail = ""
            try:
                tail = process.log_path.read_text(errors="replace")[-600:]
            except OSError:
                pass
            self.set_status(f"{game.name} s'est arrêté (code {process.popen.returncode}). {tail}")
            self.game_label.setText("Jeu arrêté.")
            return
        if time.monotonic() > state["deadline"]:
            self.finder_timer.stop()
            self.finder_state = None
            self.set_status("Fenêtre du jeu introuvable après 90 s.")
            return
        try:
            windows = self.backend.list_windows()
        except Exception as exc:
            self.set_status(f"Liste des fenêtres indisponible : {exc}")
            return
        pids = process.pids() if process else set()
        window = games_mod.match_window(windows, game, pids, state["ignored"], os.getpid())
        if window is None or not window.viewable:
            return
        # Taille stable sur deux relevés : le jeu a fini d'ouvrir sa fenêtre.
        geometry = (window.xid, window.width, window.height)
        if state["last"] != geometry:
            state["last"] = geometry
            return
        self.finder_timer.stop()
        self.finder_state = None
        self._start_capture(window)

    def _start_capture(self, window):
        self.game_window = window
        try:
            source = self.backend.make_source(window)
        except Exception as exc:
            self.set_status(f"Capture impossible : {exc}")
            return
        self.capture = CaptureWorker(source, [self.inference_frames, self.display_frames], fps=60,
                                     on_closed=self.bridge.capture_closed.emit)
        self.capture.start()
        self.game_label.setText(
            f"{self.game.name if self.game else window.title}\nFenêtre 0x{window.xid:x} "
            f"« {window.title} » {window.width}×{window.height}\nCapture : "
            f"{getattr(source, 'name', self.backend.capture_label)} ({self.backend.name})")
        self.set_status("Jeu détecté, capture automatique en cours.")
        self._spec_changed()

    def _start_portal(self):
        self.set_status("Wayland : choisissez la fenêtre du jeu dans le sélecteur du système.")
        source = PortalSource()
        self.capture = CaptureWorker(source, [self.inference_frames, self.display_frames], fps=60,
                                     on_closed=self.bridge.capture_closed.emit)
        self.capture.start()
        self.game_label.setText(f"{self.game.name}\nCapture : XDG Desktop Portal + PipeWire")

    def _capture_closed(self, reason):
        self.capture = None
        self.game_window = None
        if self.play.active:
            self.play.stop(reason)
        if self.process is not None and self.game is not None and (
                self.process.running() or games_mod.launches_via_steam(self.game)):
            # La fenêtre a pu être recréée (changement de résolution dans le jeu) ; un jeu
            # Steam continue après la fin de son lanceur.
            self.set_status(f"{reason} Nouvelle recherche de la fenêtre…")
            self.finder_state = {"ignored": set(), "deadline": time.monotonic() + 30,
                                 "last": None, "since": time.monotonic()}
            self.finder_timer.start()
        else:
            self.set_status(reason)
            self.game_label.setText("Jeu fermé.")
            self._stop_recording_ui()

    def _stop_capture(self):
        self.finder_timer.stop()
        self.finder_state = None
        if self.play.active:
            self.play.stop("")
        if self.capture is not None:
            self.capture.on_closed = None
            self.capture.stop()
            self.capture = None
        self.game_window = None

    def stop_game(self):
        self._stop_capture()
        self._stop_recording_ui()
        process, self.process = self.process, None
        if process is not None:
            # L'arrêt peut attendre quelques secondes : hors du thread GUI.
            threading.Thread(target=lambda: (process.stop(), self.bridge.game_stopped.emit()),
                             daemon=True).start()
            self.set_status("Arrêt du jeu…")
        self.game_label.setText("Aucun jeu lancé.")
        self.view.clear("Choisissez un jeu puis cliquez sur « Lancer ».")
        self.last_result = None

    # -------------------------------------------------------- inférence
    def _spec_changed(self):
        spec = self.selector.spec()
        if spec is None:
            self.set_status(self.selector.unavailable_reason())
        self.inference.set_spec(spec)

    def input_size(self) -> tuple[int, int]:
        return self.input_width.value(), self.input_height.value()

    def _size_changed(self, _value=None):
        # Taille choisie par l'utilisateur, jamais modifiée automatiquement. Si le jeu
        # impose une fenêtre plus grande, l'image est réduite à cette taille (proportions gardées).
        self.inference.max_input = self.input_size()

    # Réglages mémorisés d'un lancement à l'autre (QSettings), restaurés tels quels.
    def _load_settings(self):
        settings = QSettings("Sup-Eirb", "desktop")
        self.input_width.setValue(int(settings.value("width", 640)))
        self.input_height.setValue(int(settings.value("height", 360)))
        selector = self.selector
        method = settings.value("method", selector.method.currentText())
        if selector.method.findText(method) >= 0:
            selector.method.setCurrentText(method)
        index = selector.backend.findData(settings.value("backend", selector.backend.currentData()))
        if index >= 0 and selector.backend.model().item(index).isEnabled():
            selector.backend.setCurrentIndex(index)
        scale = selector.scale.findData(int(settings.value("scale", 2)))
        if scale >= 0:
            selector.scale.setCurrentIndex(scale)
        self._size_changed()

    def _save_settings(self):
        settings = QSettings("Sup-Eirb", "desktop")
        spec = self.selector.spec()
        settings.setValue("width", self.input_width.value())
        settings.setValue("height", self.input_height.value())
        settings.setValue("method", self.selector.method.currentText())
        settings.setValue("backend", self.selector.backend.currentData())
        if spec is not None:
            settings.setValue("scale", spec.scale)

    def check_remote(self):
        url = self.remote_edit.text().strip() if hasattr(self, "remote_edit") else self.remote_url
        self.remote_url = url
        options = self.remote_codec.currentData() if hasattr(self, "remote_codec") else None
        self.inference.set_remote_url(url, dict(options) if options else None)
        threading.Thread(target=lambda: self.bridge.remote_checked.emit(remote_health(url)),
                         daemon=True).start()

    def _remote_checked(self, info):
        self.selector.set_remote_info(info)
        self.history.selector.set_remote_info(info)
        if info and "stream" in info:
            models = ", ".join(f"{name} x{'/'.join(map(str, scales))}"
                               for name, scales in info["stream"]["models"].items())
            self.remote_label.setText(f"DeepEIRB : {info.get('gpu')} — WebSocket, "
                                      f"{info['stream'].get('precision', '').upper()} — {models}")
        elif info:
            self.remote_label.setText(f"DeepEIRB (HTTP, ancien serveur) : {info.get('gpu')} — "
                                      f"{', '.join(info.get('models', []))} x{info.get('scale')}")
        else:
            self.remote_label.setText("DeepEIRB : injoignable (ouvrez le tunnel SSH, voir README).")

    def _record_result(self, result):
        # Thread d'inférence : jamais bloquant (file bornée).
        if self.recorder.recording:
            self.recorder.offer(result, self.game.name if self.game else "jeu")

    # ---------------------------------------------------------- affichage
    def set_view_mode(self, mode):
        self.view_mode = mode
        self.view.set_mode(mode)

    def _display_tick(self):
        result = self.results.take()
        frame = self.display_frames.take()
        if frame is not None:
            self.last_frame = frame
        if result is not None:
            self.last_result = result
            self.display_latency = (time.perf_counter() - result.frame.captured_at) * 1000
            fallback = bool(result.fallback)
            if fallback != self._fallback_shown:
                self._fallback_shown = fallback
                self.status.setStyleSheet("color: #f87171; font-weight: bold;" if fallback else "")
            self._shown = (self._shown + [time.perf_counter()])[-60:]
            if self.play.active:
                self.play.set_frame(result.output, self._hud(result))
        if self.play.active:
            return  # la fenêtre principale est masquée : pas de travail inutile
        if self.view_mode == "original":
            if frame is not None:
                self.view.set_images(frame.image, None, "Original (capture)")
        elif result is not None:
            label = result.spec.label if result.spec.method != "Original" else "Original"
            if result.fallback:
                label = f"BICUBIQUE (secours) — {result.spec.method} indisponible"
            self.view.set_images(result.frame.image, result.output, "Original", label)

    @property
    def displayed_fps(self) -> float:
        shown = self._shown
        if len(shown) < 2 or time.perf_counter() - shown[-1] > 1.0:
            return 0.0
        return (len(shown) - 1) / (shown[-1] - shown[0])

    def _hud(self, result):
        if result.fallback:
            return (f"⚠ {result.spec.method} indisponible — bicubique x{result.spec.scale} · "
                    f"{self.inference.fps:.1f} FPS")
        return (f"{result.spec.label} · {result.device} · {self.inference.fps:.1f} FPS · "
                f"inférence {result.inference_ms:.1f} ms · latence {self.display_latency:.0f} ms")

    def _watch_tick(self):
        if self.process is not None and not self.process.running() and self.capture is None \
                and self.finder_state is None and self.game_label.text() != "Jeu fermé.":
            self.game_label.setText("Jeu fermé.")
        capture = self.capture
        result = self.last_result
        lines = []
        if capture is not None:
            lines.append(f"Capture  {capture.fps:5.1f} FPS {capture.last_ms:5.1f} ms")
        if result is not None and capture is not None:
            lines.append(f"SR       {self.inference.fps:5.1f} FPS {result.inference_ms:5.1f} ms")
            lines.append(f"Affiché  {self.displayed_fps:5.1f} FPS")
            lines.append(f"Modèle   {result.inference_ms:5.1f} ms (inférence)")
            lines.append(f"Latence  {self.display_latency:5.0f} ms capture→écran")
            if "transfer_ms" in result.timings:
                t = result.timings
                lines.append(f"Réseau   {t['transfer_ms']:5.1f} ms  serveur {t['server_ms']:.1f} ms")
                lines.append(f"Débit    ↑{t['upload_bytes'] / 1024:.0f} ko ↓{t['download_bytes'] / 1024:.0f} ko")
            lines.append(f"Taille   {result.frame.image.shape[1]}×{result.frame.image.shape[0]} → "
                         f"{result.output.shape[1]}×{result.output.shape[0]}")
            lines.append(f"Sautées  {self.inference_frames.replaced} (dernière gardée)")
            lines.append(f"Calcul   {result.device.replace('NVIDIA GeForce ', '')}")
        monitor = self.gpu_monitor
        if monitor.utilization is not None:
            lines.append(f"GPU      {monitor.utilization:3d} %  VRAM {monitor.vram_used}/{monitor.vram_total} Mio")
        self.stats.setText("\n".join(lines))
        if self.recorder.session is not None:
            text = f"{'● ' if self.recorder.recording else ''}{self.recorder.session.name}\n" \
                   f"{self.recorder.written} paires écrites, {self.recorder.dropped} ignorées"
            if self.recorder.error:
                text += f"\n{self.recorder.error}"
            self.record_label.setText(text)

    # ---------------------------------------------------------- captures
    def _settings(self):
        spec = self.inference.spec
        return {"model": spec.method if spec else None, "scale": spec.scale if spec else None,
                "backend": spec.backend if spec else None,
                "input_size": list(self.input_size()),
                "interval_s": self.record_rate.currentData()}

    def toggle_recording(self, enabled):
        if enabled:
            if self.capture is None:
                self.set_status("Lancez un jeu avant d'enregistrer.")
                self.record_button.setChecked(False)
                return
            self.recorder.set_interval(self.record_rate.currentData())
            path = self.recorder.start(self.game.name if self.game else "jeu", self._settings())
            self.record_button.setText("■ Arrêter l'enregistrement")
            self.set_status(f"Enregistrement dans {path}")
        else:
            self.recorder.stop()
            self.record_button.setText("● Enregistrer")
            self.history.refresh()

    def _stop_recording_ui(self):
        if self.record_button.isChecked():
            self.record_button.setChecked(False)
        else:
            self.recorder.stop()

    def manual_capture(self):
        result = self.last_result
        if result is None:
            self.set_status("Aucune image super-résolue à capturer.")
            return
        if self.recorder.capture(result, self.game.name if self.game else "jeu"):
            self.set_status(f"Capture enregistrée dans {self.recorder.session.name}")
        else:
            self.set_status("Capture ignorée : écriture disque saturée.")

    # ---------------------------------------------------------- plein écran
    def _play_label(self) -> str:
        return "⛶ Plein écran jouable" if self.backend.supports_play else "⛶ Vue améliorée plein écran"

    def toggle_play(self):
        if self.play.active:
            self.play.stop("Mode jeu quitté.")
            return
        if not self.backend.supports_play and self.isFullScreen():
            self.exit_fullscreen()
            return
        if self.capture is None or self.game_window is None:
            self.set_status("Lancez d'abord un jeu : sa fenêtre doit être détectée.")
            return
        if not self.backend.supports_play:
            self._wayland_viewer()
            return
        window = self.game_window
        center = QPoint(window.x + window.width // 2, window.y + window.height // 2)
        screen = QGuiApplication.screenAt(center) or QGuiApplication.primaryScreen()
        try:
            self.play.start(self.game_window.xid, screen)
        except Exception as exc:
            QMessageBox.warning(self, "Mode jeu indisponible", str(exc))
            return
        self.play_button.setText(f"Quitter le mode jeu ({hotkey_label(self.hotkeys['quit'], 'quit')})")
        self.showMinimized()  # une seule image visible : le rendu super-résolu
        if self.last_result is not None:
            self.play.set_frame(self.last_result.output, self._hud(self.last_result))

    def _connect_play(self):
        self.play.stopped.connect(self._play_stopped)
        self.play.capture_requested.connect(self.manual_capture)
        self.play.next_model_requested.connect(self.next_model)
        self.play.action.connect(lambda name: self.toggle_sr() if name == "toggle_sr" else None)

    def _load_hotkeys(self) -> dict:
        settings = QSettings("Sup-Eirb", "desktop")
        return {name: str(settings.value(f"hotkeys/{name}", key))
                for name, key in DEFAULT_HOTKEYS.items()}

    def set_hotkeys(self, hotkeys: dict):
        """Nouveaux raccourcis : enregistrés et appliqués au prochain mode jeu."""
        settings = QSettings("Sup-Eirb", "desktop")
        for name, key in hotkeys.items():
            settings.setValue(f"hotkeys/{name}", key)
        self.hotkeys = dict(hotkeys)
        if self.backend.supports_play and not self.play.active:
            self.play.deleteLater()
            self.play = self.backend.make_play(self, self.hotkeys)
            self._connect_play()

    def toggle_sr(self):
        """Raccourci en jeu : bascule entre la super-résolution et l'image originale."""
        if self._sr_saved is None:
            self._sr_saved = self.selector.method.currentText()
            self.selector.method.setCurrentText("Original")
            self.set_status("Super-résolution désactivée (image originale).")
        else:
            self.selector.method.setCurrentText(self._sr_saved)
            self._sr_saved = None
            self.set_status("Super-résolution réactivée.")

    def _play_stopped(self, reason):
        self.play_button.setText(self._play_label())
        if reason:
            self.set_status(reason)
        self.showNormal()
        self.raise_()

    def next_model(self):
        """Ctrl+F5 en jeu : méthode suivante disponible pour le backend courant."""
        combo = self.selector.method
        for step in range(1, combo.count() + 1):
            index = (combo.currentIndex() + step) % combo.count()
            backend = self.selector.backend.currentData()
            if scales_for(combo.itemText(index), backend, self.selector.remote_info):
                combo.setCurrentIndex(index)
                break

    def _wayland_viewer(self):
        QMessageBox.information(
            self, "Wayland",
            "Sous Wayland, une application ne peut ni se placer au-dessus d'une autre fenêtre "
            "plein écran sans être focalisée, ni confiner le pointeur dans la fenêtre d'un autre "
            "client. Le mode jeu interactif n'est donc disponible que sous X11 (session "
            "« Ubuntu sur Xorg »).\n\nMode parallèle : la vue super-résolue passe en plein écran "
            "sur cet écran ; jouez dans la fenêtre du jeu (autre écran ou Alt+Tab). F11 pour "
            "quitter.")
        self.set_view_mode("enhanced")
        self.mode_buttons["enhanced"].setChecked(True)
        self.play_button.setText("Quitter le plein écran")
        self.showFullScreen()

    def toggle_window_fullscreen(self):
        if self.isFullScreen():
            self.exit_fullscreen()
        else:
            self.showFullScreen()
            if not self.backend.supports_play:
                self.play_button.setText("Quitter le plein écran")

    def exit_fullscreen(self):
        if not self.isFullScreen():
            return
        self.showNormal()
        if not self.backend.supports_play:
            self.play_button.setText(self._play_label())

    # ---------------------------------------------------------- fermeture
    def closeEvent(self, event):
        if self.isFullScreen() and not self.backend.supports_play:
            event.ignore()  # première fermeture : sortie du plein écran
            self.exit_fullscreen()
            return
        if self.process is not None and self.process.running():
            answer = QMessageBox.question(
                self, "Fermer Sup-Eirb", "Arrêter aussi le jeu ?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
                | QMessageBox.StandardButton.Cancel)
            if answer == QMessageBox.StandardButton.Cancel:
                event.ignore()
                return
            if answer == QMessageBox.StandardButton.Yes:
                self.process.stop()
        self.shutdown()
        event.accept()

    def shutdown(self):
        self._save_settings()
        self.gpu_monitor.stop()
        self.display_timer.stop()
        self.watch_timer.stop()
        self._stop_capture()
        self.inference.stop()
        self.recorder.close()


class _NoPlay(QObject):
    """Plateformes sans mode jeu jouable (Wayland) : interface identique, jamais actif."""

    stopped = Signal(str)
    action = Signal(str)
    capture_requested = Signal()
    next_model_requested = Signal()
    active = False

    def stop(self, reason=""):
        pass

    def set_frame(self, image, hud=""):
        pass


def setup_logging() -> Path:
    """Journal persistant (erreurs CUDA, réseau, capture) + traces en cas de plantage natif."""
    import faulthandler
    import logging
    from desktop.paths import logs_dir
    log_dir = logs_dir()
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / f"sup-eirb_{time.strftime('%Y%m%d_%H%M%S')}.log"
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    faulthandler.enable(open(path.with_suffix(".fault"), "w"), all_threads=True)
    return path


def run(argv=None) -> int:
    import sys
    argv = sys.argv if argv is None else argv
    if "--diagnose" in argv:  # compatibilité de la machine, sans interface
        from desktop.diagnose import main as diagnose
        return diagnose()
    if "--install-gpu-pack" in argv:  # pack GPU NVIDIA (install.sh), sans interface
        from desktop import gpu_pack
        try:
            path = gpu_pack.install(lambda done, total: print(
                f"\r  {done / 1e6:.0f} / {total / 1e6:.0f} Mo", end="", flush=True))
        except Exception as exc:
            print(f"\nPack GPU NVIDIA non installé : {exc}")
            return 1
        print(f"\nPack GPU NVIDIA installé : {path}")
        return 0
    log_path = setup_logging()
    print(f"Journal : {log_path}")
    # URL DeepEIRB : variable existante, sans activer l'ancien mode « distant seulement ».
    remote = os.environ.pop("SUP_EIRB_SERVER", "") or os.environ.get("SUP_EIRB_REMOTE",
                                                                      "http://127.0.0.1:18000")
    if session_type() == "x11":
        os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
    app = QApplication(argv)
    app.setApplicationName("Sup-Eirb")
    app.setDesktopFileName("sup-eirb-studio")  # association au lanceur (dock GNOME, Wayland)
    icon = Path(__file__).resolve().parents[1] / "packaging" / "icons" / "sup-eirb-256.png"
    if icon.is_file():
        app.setWindowIcon(QIcon(str(icon)))
    window = MainWindow(remote)
    window.show()
    if "--self-test" in argv:  # vérification d'une installation (empaquetage, CI)
        result = {}

        def check():
            result.update(self_test(window))
            print(json.dumps(result, indent=1, ensure_ascii=False), flush=True)
            window.shutdown()
            app.exit(0 if result.get("ok") else 1)

        QTimer.singleShot(500, check)
    return app.exec()


def self_test(window) -> dict:
    """Interface construite + inférence réelle de chaque modèle installé (320×180)."""
    import sys
    import numpy as np
    from desktop import hardware
    from desktop.engines import create_engine, local_scales
    from stream_protocol import validation_image
    image = validation_image()[:180, :320].copy()
    from desktop import __version__
    report = {"version": __version__, "platform": sys.platform, "frozen": bool(getattr(sys, "frozen", False)),
              "torch_loaded": "torch" in sys.modules, "pages": list(window.pages),
              "backend": window.backend.name, "hardware": hardware.describe(), "models": []}
    ok = True
    combos = [(m, s) for m in METHODS[1:] for s in sorted(local_scales(m))]  # tout le catalogue
    for method, scale in combos:
        for backend in (["cuda"] if hardware.gpu_available() else []) + ["cpu"]:
            row = {"model": method, "scale": scale, "backend": backend}
            try:
                engine = create_engine(EngineSpec(method, scale, backend))
                output, _ = engine.process(image)
                times = [engine.process(image)[1]["inference_ms"] for _ in range(3)]
                row.update(device=engine.device, output=list(output.shape),
                           median_ms=round(float(np.median(times)), 2),
                           ok=output.shape == (180 * scale, 320 * scale, 3))
                engine.close()
            except Exception as exc:
                row.update(ok=False, error=str(exc))
            ok &= row["ok"]
            report["models"].append(row)
    report["ok"] = ok and bool(report["models"]) and not report["torch_loaded"]
    return report
