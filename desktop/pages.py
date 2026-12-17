"""Pages de l'interface : bibliothèque, modèles, paramètres, benchmarks, matériel."""

from __future__ import annotations

import os
import platform
import threading

import cv2
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFormLayout, QGroupBox, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QMessageBox, QProgressBar, QPushButton, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from desktop import games as games_mod
from desktop import hardware, library, model_registry
from desktop.engines import METHODS, EngineSpec, create_engine, local_scales
from desktop.play import ACTION_LABELS, DEFAULT_HOTKEYS

PROFILES = ("Performance", "Balanced", "Quality", "Custom")
TARGETS = [("Écran (natif)", None), ("1280 × 720", (1280, 720)), ("1920 × 1080", (1920, 1080)),
           ("2560 × 1440", (2560, 1440)), ("3840 × 2160", (3840, 2160))]


def profile_choice(profile: str) -> tuple[str, int] | None:
    """Modèle et facteur d'un profil, parmi les modèles réellement installés."""
    preferences = {
        # Ordre fondé sur les mesures GTX 1650 (docs/results/inference_gtx1650.json).
        "Performance": [("U-Net", 4), ("U-Net", 2), ("Bicubique", 2)],
        "Balanced": [("U-Net v2", 4), ("U-Net", 3), ("U-Net", 2)],
        "Quality": [("SPAN", 2), ("EDSR", 2), ("U-Net", 2)],
    }
    for method, scale in preferences.get(profile, []):
        if scale in local_scales(method):
            return method, scale
    return None


def source_for(target: tuple[int, int], scale: int) -> tuple[int, int]:
    """Résolution source = cible / facteur, arrondie au multiple de 8 inférieur."""
    return max(64, target[0] // scale // 8 * 8), max(64, target[1] // scale // 8 * 8)


def _title(text: str) -> QLabel:
    label = QLabel(text)
    label.setStyleSheet("font-size: 16pt; font-weight: 600; margin-bottom: 6px;")
    return label


# --------------------------------------------------------------------------
class LibraryPage(QWidget):
    def __init__(self, window):
        super().__init__()
        self.window = window
        layout = QVBoxLayout(self)
        layout.addWidget(_title("Bibliothèque"))
        row = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Rechercher un jeu ou une application…")
        self.search.textChanged.connect(self._fill)
        self.games_only = QCheckBox("Jeux uniquement")
        self.games_only.setChecked(True)
        self.games_only.toggled.connect(self._fill)
        refresh = QPushButton("Actualiser")
        refresh.clicked.connect(self.refresh)
        row.addWidget(self.search, 1)
        row.addWidget(self.games_only)
        row.addWidget(refresh)
        layout.addLayout(row)
        self.list = QListWidget()
        self.list.itemDoubleClicked.connect(lambda _: self.choose())
        layout.addWidget(self.list, 1)
        buttons = QHBoxLayout()
        choose = QPushButton("Choisir ce jeu")
        choose.setObjectName("primary")
        choose.clicked.connect(self.choose)
        buttons.addStretch(1)
        buttons.addWidget(choose)
        layout.addLayout(buttons)
        self.items: list[library.LibraryItem] = []
        self.refresh()

    def refresh(self):
        self.items = library.scan(include_applications=True)
        self._fill()

    def _fill(self):
        text = self.search.text().lower()
        self.list.clear()
        for item in self.items:
            if self.games_only.isChecked() and not item.is_game:
                continue
            if text and text not in item.name.lower():
                continue
            entry = QListWidgetItem(f"{'🎮' if item.is_game else '🗔'}  {item.name}    ·  {item.source}")
            entry.setData(Qt.ItemDataRole.UserRole, item)
            self.list.addItem(entry)

    def choose(self):
        entry = self.list.currentItem()
        if entry is None:
            return
        item = entry.data(Qt.ItemDataRole.UserRole)
        game = item.to_game()
        known = {g.name for g in self.window.games}
        if game.name not in known:
            custom = games_mod.load_custom_games() + [game]
            games_mod.save_custom_games(custom)
        self.window.reload_games(select=game.name)
        self.window.show_page("home")
        self.window.set_status(f"{game.name} sélectionné : réglez le modèle puis cliquez sur « Lancer ».")


# --------------------------------------------------------------------------
class _Downloader(QObject):
    progress = Signal(str, int, int)
    finished = Signal(str, str)


class ModelsPage(QWidget):
    def __init__(self, window):
        super().__init__()
        self.window = window
        layout = QVBoxLayout(self)
        layout.addWidget(_title("Modèles de super-résolution"))
        layout.addWidget(QLabel(f"Dossier des modèles : {model_registry.user_models_dir()}"))
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Modèle", "Facteur", "Taille", "État", "Licence",
                                              "Description"])
        self.table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        layout.addWidget(self.table, 1)
        from desktop import gpu_pack
        if gpu_pack.supported():
            pack = QHBoxLayout()
            self.pack_label = QLabel("")
            self.pack_button = QPushButton("")
            self.pack_button.clicked.connect(self.toggle_gpu_pack)
            pack.addWidget(self.pack_label, 1)
            pack.addWidget(self.pack_button)
            layout.addLayout(pack)
        self.bar = QProgressBar()
        self.bar.hide()
        layout.addWidget(self.bar)
        row = QHBoxLayout()
        self.download_button = QPushButton("Télécharger")
        self.download_button.setObjectName("primary")
        self.download_button.clicked.connect(self.download)
        remove = QPushButton("Supprimer")
        remove.clicked.connect(self.remove)
        online = QPushButton("Rechercher de nouveaux modèles")
        online.clicked.connect(self.refresh_online)
        row.addWidget(online)
        row.addStretch(1)
        row.addWidget(remove)
        row.addWidget(self.download_button)
        layout.addLayout(row)
        self.signals = _Downloader()
        self.signals.progress.connect(self._progress)
        self.signals.finished.connect(self._finished)
        self.refresh()

    def _update_pack(self):
        from desktop import gpu_pack
        if not gpu_pack.supported():
            return
        if gpu_pack.installed():
            self.pack_label.setText("Accélération GPU NVIDIA (CUDA 13, cuDNN 9) : installée — "
                                    f"active : {'oui' if hardware.gpu_available() else 'redémarrez Sup-Eirb'}")
            self.pack_button.setText("Supprimer le pack GPU")
        else:
            self.pack_label.setText("Accélération GPU NVIDIA : non installée (≈ 1,1 Go à télécharger, "
                                    "bibliothèques officielles NVIDIA depuis PyPI).")
            self.pack_button.setText("Installer le pack GPU NVIDIA")

    def toggle_gpu_pack(self):
        from desktop import gpu_pack
        if gpu_pack.installed():
            gpu_pack.remove()
            self._update_pack()
            return
        self.pack_button.setEnabled(False)
        self.bar.show()

        def work():
            try:
                gpu_pack.install(lambda d, t: self.signals.progress.emit("gpu", d, t))
                self.signals.finished.emit("gpu", "Pack GPU installé : redémarrez Sup-Eirb.")
            except Exception as exc:
                self.signals.finished.emit("gpu", f"Pack GPU : {exc}")

        threading.Thread(target=work, daemon=True).start()

    def refresh(self):
        self._update_pack()
        self.entries = [e for e in model_registry.load_manifest() if e.method in METHODS]
        self.table.setRowCount(len(self.entries))
        for row, entry in enumerate(self.entries):
            state = "installé" if entry.installed else ("disponible" if entry.url else "non publié")
            values = [entry.method, f"x{entry.scale}", f"{entry.size / 1e6:.1f} Mo", state,
                      entry.license, entry.description]
            for column, value in enumerate(values):
                self.table.setItem(row, column, QTableWidgetItem(value))

    def refresh_online(self):
        try:
            count = model_registry.refresh_online()
            self.window.set_status(f"Catalogue en ligne : {count} modèle(s).")
        except Exception as exc:
            self.window.set_status(f"Catalogue en ligne indisponible : {exc}")
        self.refresh()

    def _selected(self):
        row = self.table.currentRow()
        return self.entries[row] if 0 <= row < len(self.entries) else None

    def download(self):
        entry = self._selected()
        if entry is None or entry.installed:
            return
        if not entry.url:
            QMessageBox.information(self, "Modèle", "Ce modèle n'est pas encore publié en "
                                    "téléchargement.")
            return
        self.download_button.setEnabled(False)
        self.bar.show()

        def work():
            try:
                model_registry.download(entry, lambda d, t: self.signals.progress.emit(entry.id, d, t))
                self.signals.finished.emit(entry.id, "")
            except Exception as exc:
                self.signals.finished.emit(entry.id, str(exc))

        threading.Thread(target=work, daemon=True).start()

    def _progress(self, _id, done, total):
        self.bar.setMaximum(max(1, total))
        self.bar.setValue(done)

    def _finished(self, model_id, error):
        self.bar.hide()
        self.download_button.setEnabled(True)
        if model_id == "gpu":
            self.pack_button.setEnabled(True)
            self.window.set_status(error)
            self._update_pack()
            return
        self.window.set_status(error or f"{model_id} installé.")
        self.refresh()
        self.window.selector._refresh()

    def remove(self):
        entry = self._selected()
        if entry is not None and model_registry.remove(entry):
            self.window.set_status(f"{entry.id} supprimé.")
            self.refresh()
            self.window.selector._refresh()


# --------------------------------------------------------------------------
class SettingsPage(QWidget):
    def __init__(self, window):
        super().__init__()
        self.window = window
        layout = QVBoxLayout(self)
        layout.addWidget(_title("Paramètres graphiques"))
        box = QGroupBox("Profil")
        form = QFormLayout(box)
        self.profile = QComboBox()
        self.profile.addItems(PROFILES)
        self.target = QComboBox()
        for label, size in TARGETS:
            self.target.addItem(label, size)
        form.addRow("Profil", self.profile)
        form.addRow("Résolution cible", self.target)
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        form.addRow(self.summary)
        apply = QPushButton("Appliquer le profil")
        apply.setObjectName("primary")
        apply.clicked.connect(self.apply_profile)
        form.addRow(apply)
        layout.addWidget(box)
        box = QGroupBox("Raccourcis du mode jeu")
        form = QFormLayout(box)
        self.keys = {}
        for name, label in ACTION_LABELS.items():
            combo = QComboBox()
            combo.addItems([f"F{i}" for i in range(1, 13)])
            combo.setCurrentText(window.hotkeys.get(name, DEFAULT_HOTKEYS[name]))
            self.keys[name] = combo
            form.addRow(f"{label.capitalize()} ({'Ctrl+Maj' if name == 'quit' else 'Ctrl'})", combo)
        save = QPushButton("Enregistrer les raccourcis")
        save.clicked.connect(self.save_hotkeys)
        form.addRow(save)
        layout.addWidget(box)
        layout.addStretch(1)
        self.profile.currentIndexChanged.connect(self._describe)
        self.target.currentIndexChanged.connect(self._describe)
        self._describe()

    def _target(self):
        size = self.target.currentData()
        if size is None:
            screen = self.window.screen().geometry()
            size = (screen.width(), screen.height())
        return size

    def _describe(self):
        profile = self.profile.currentText()
        if profile == "Custom":
            self.summary.setText("Réglages libres dans l'accueil (modèle, facteur, entrée).")
            return
        choice = profile_choice(profile)
        if choice is None:
            self.summary.setText("Aucun modèle installé pour ce profil (voir la page Modèles).")
            return
        method, scale = choice
        source = source_for(self._target(), scale)
        self.summary.setText(f"{method} x{scale} — source {source[0]}×{source[1]} → cible "
                             f"{source[0] * scale}×{source[1] * scale} (affichage adapté à l'écran).")

    def apply_profile(self):
        profile = self.profile.currentText()
        choice = profile_choice(profile) if profile != "Custom" else None
        if choice is None:
            self.window.show_page("home")
            return
        method, scale = choice
        selector = self.window.selector
        selector.method.setCurrentText(method)
        index = selector.scale.findData(scale)
        if index >= 0:
            selector.scale.setCurrentIndex(index)
        width, height = source_for(self._target(), scale)
        self.window.input_width.setValue(width)
        self.window.input_height.setValue(height)
        self.window.set_status(f"Profil {profile} appliqué : {method} x{scale}, source {width}×{height}.")
        self.window.show_page("home")

    def save_hotkeys(self):
        hotkeys = {name: combo.currentText() for name, combo in self.keys.items()}
        if len(set(hotkeys.values())) != len(hotkeys):
            QMessageBox.warning(self, "Raccourcis", "Chaque action doit avoir une touche différente.")
            return
        self.window.set_hotkeys(hotkeys)
        self.window.set_status("Raccourcis enregistrés (appliqués au prochain mode jeu).")


# --------------------------------------------------------------------------
class _BenchSignals(QObject):
    row = Signal(list)
    done = Signal(str)


class BenchmarkPage(QWidget):
    RESOLUTIONS = [(320, 180), (640, 360), (960, 540), (1280, 720)]

    def __init__(self, window):
        super().__init__()
        self.window = window
        layout = QVBoxLayout(self)
        layout.addWidget(_title("Benchmarks"))
        layout.addWidget(QLabel("Mesure réelle de chaque modèle installé (inférence + conversions, "
                                "médiane et p95 sur 20 images après échauffement)."))
        row = QHBoxLayout()
        self.backend = QComboBox()
        self.backend.addItem("GPU local", "cuda")
        self.backend.addItem("CPU", "cpu")
        if not hardware.gpu_available():
            self.backend.setCurrentIndex(1)
        self.start = QPushButton("Lancer")
        self.start.setObjectName("primary")
        self.start.clicked.connect(self.run)
        row.addWidget(QLabel("Backend"))
        row.addWidget(self.backend)
        row.addStretch(1)
        row.addWidget(self.start)
        layout.addLayout(row)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Modèle", "Entrée", "Sortie", "Médiane (ms)",
                                              "p95 (ms)", "FPS"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.table, 1)
        self.signals = _BenchSignals()
        self.signals.row.connect(self._add)
        self.signals.done.connect(self._done)

    def run(self):
        if self.window.capture is not None:
            QMessageBox.information(self, "Benchmarks", "Arrêtez le jeu avant de mesurer : "
                                    "les mesures se partageraient le GPU.")
            return
        self.table.setRowCount(0)
        self.start.setEnabled(False)
        backend = self.backend.currentData()

        def work():
            from stream_protocol import validation_image
            base = validation_image()
            # Chaque méthode du catalogue à son plus petit facteur installé.
            methods = [(m, min(local_scales(m))) for m in METHODS[1:] if local_scales(m)]
            try:
                for method, scale in methods:
                    engine = create_engine(EngineSpec(method, scale, backend))
                    for width, height in self.RESOLUTIONS:
                        image = cv2.resize(base, (width, height), interpolation=cv2.INTER_AREA)
                        for _ in range(3):
                            engine.process(image)
                        samples = sorted(engine.process(image)[1]["inference_ms"] for _ in range(20))
                        median, p95 = samples[10], samples[18]
                        self.signals.row.emit([f"{method} x{scale}", f"{width}×{height}",
                                               f"{width * scale}×{height * scale}",
                                               f"{median:.1f}", f"{p95:.1f}", f"{1000 / median:.1f}"])
                    engine.close()
                self.signals.done.emit("")
            except Exception as exc:
                self.signals.done.emit(str(exc))

        threading.Thread(target=work, daemon=True).start()

    def _add(self, values):
        row = self.table.rowCount()
        self.table.insertRow(row)
        for column, value in enumerate(values):
            self.table.setItem(row, column, QTableWidgetItem(value))

    def _done(self, error):
        self.start.setEnabled(True)
        self.window.set_status(error or "Benchmark terminé.")


# --------------------------------------------------------------------------
class HardwarePage(QWidget):
    def __init__(self, window):
        super().__init__()
        self.window = window
        layout = QVBoxLayout(self)
        layout.addWidget(_title("Informations matérielles"))
        self.info = QLabel("")
        self.info.setObjectName("stats")
        self.info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        self.live = QLabel("")
        self.live.setObjectName("stats")
        layout.addWidget(self.live)
        layout.addStretch(1)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._live)
        self.timer.start(1000)
        self.refresh()

    def refresh(self):
        details = hardware.describe()
        memory = ""
        if os.path.exists("/proc/meminfo"):
            total = int(open("/proc/meminfo").readline().split()[1]) / 2**20
            memory = f"{total:.1f} Gio"
        backend = self.window.backend
        lines = [f"Système        {details['system']}",
                 f"Processeur     {platform.processor() or platform.machine()} ({os.cpu_count()} cœurs)",
                 f"Mémoire        {memory or '—'}",
                 f"GPU            {details['gpu']}",
                 f"ONNX Runtime   {details['onnxruntime']}",
                 f"Fournisseurs   {', '.join(hardware.PROVIDER_LABELS.get(p, p) for p in details['working'])}"
                 f"  (annoncés : {', '.join(hardware.PROVIDER_LABELS.get(p, p) for p in details['available'])})",
                 f"GPU retenu     {hardware.PROVIDER_LABELS.get(details['gpu_provider'], 'aucun (CPU)')}",
                 f"Capture        {backend.capture_label} ({backend.name})",
                 f"Mode jeu       {'disponible' if backend.supports_play else 'indisponible'}"]
        if backend.play_limitations:
            lines.append(f"Limites        {backend.play_limitations}")
        self.info.setText("\n".join(lines))

    def _live(self):
        monitor = self.window.gpu_monitor
        if monitor.utilization is None:
            self.live.setText("Utilisation GPU : non disponible (nvidia-smi absent)."
                              if not monitor.enabled else "Utilisation GPU : mesure en cours…")
            return
        self.live.setText(f"Utilisation GPU  {monitor.utilization} %\n"
                          f"VRAM             {monitor.vram_used} / {monitor.vram_total} Mio")
