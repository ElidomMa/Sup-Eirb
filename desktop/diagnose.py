"""Diagnostic de compatibilité de la machine : ``Sup-Eirb --diagnose``.

Vérifie le système, la session graphique, les GPU présents, les backends ONNX
Runtime réellement utilisables (inférence de test), les modèles installés et
les dossiers de données, puis donne un verdict et des conseils compréhensibles.
Le rapport est affiché et écrit dans le dossier des journaux (l'application
Windows empaquetée n'a pas de console).  Code de sortie : 0 si Sup-Eirb est
utilisable (au moins en CPU), 1 sinon.
"""

from __future__ import annotations

import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

OK, WARN, ERROR = "OK", "ATTENTION", "ERREUR"
VENDORS = {"0x10de": "NVIDIA", "0x1002": "AMD", "0x8086": "Intel"}


def _run(command: list[str], timeout: float = 10) -> str:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=timeout).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def gpu_adapters() -> list[str]:
    """Cartes graphiques présentes (indépendamment des pilotes et de CUDA)."""
    if sys.platform.startswith("linux"):
        names = []
        for card in sorted(Path("/sys/class/drm").glob("card[0-9]")):
            vendor = (card / "device" / "vendor")
            if vendor.is_file():
                names.append(VENDORS.get(vendor.read_text().strip(), vendor.read_text().strip()))
        lspci = [line.split(": ", 1)[-1] for line in _run(["lspci"]).splitlines()
                 if "VGA" in line or "3D controller" in line or "Display" in line]
        return lspci or names
    if sys.platform.startswith("win"):
        out = _run(["powershell", "-NoProfile", "-Command",
                    "Get-CimInstance Win32_VideoController | ForEach-Object Name"])
        return [line.strip() for line in out.splitlines() if line.strip()]
    if sys.platform == "darwin":
        out = _run(["system_profiler", "SPDisplaysDataType"], timeout=20)
        return [line.split(":", 1)[1].strip() for line in out.splitlines() if "Chipset Model" in line]
    return []


def checks() -> list[tuple[str, str, str]]:
    """Liste de (statut, sujet, détail ou conseil)."""
    from desktop import hardware, model_registry
    from desktop.paths import logs_dir, user_data_dir
    rows = []
    system, machine = platform.system(), platform.machine()
    release = platform.release() if system != "Darwin" else platform.mac_ver()[0]
    supported = (system == "Linux" and machine in ("x86_64", "AMD64")) or \
        (system == "Windows" and machine in ("AMD64", "x86_64")) or system == "Darwin"
    rows.append((OK if supported else ERROR, "Système", f"{system} {release} ({machine})"
                 + ("" if supported else " : non pris en charge (Linux/Windows x86-64, macOS)")))
    if system == "Windows" and release not in ("10", "11"):
        rows.append((WARN, "Windows", "Windows 10 ou 11 requis pour la capture de fenêtres."))

    if system == "Linux":
        session = os.environ.get("XDG_SESSION_TYPE", "")
        if os.environ.get("DISPLAY") and session != "wayland":
            rows.append((OK, "Session graphique", "X11 : capture et mode jeu plein écran disponibles."))
        elif os.environ.get("WAYLAND_DISPLAY"):
            rows.append((WARN, "Session graphique",
                         "Wayland : capture par le portail du bureau, mode jeu interactif indisponible. "
                         "Pour jouer en plein écran avec la SR, choisir « Ubuntu sur Xorg » à la connexion."))
        else:
            rows.append((ERROR, "Session graphique", "aucun écran détecté (DISPLAY/WAYLAND_DISPLAY absents)."))

    adapters = gpu_adapters()
    rows.append((OK if adapters else WARN, "Cartes graphiques",
                 ", ".join(adapters) if adapters else "aucune détectée (mode CPU)"))

    try:
        ort = hardware.onnxruntime()
        working = [p for p in ort.get_available_providers() if hardware.provider_works(p)]
        labels = ", ".join(hardware.PROVIDER_LABELS.get(p, p) for p in working)
        rows.append((OK if working else ERROR, "ONNX Runtime", f"{ort.__version__} ; backends fonctionnels : {labels}"))
        gpu = hardware.gpu_provider()
        if gpu:
            rows.append((OK, "Accélération GPU", f"{hardware.PROVIDER_LABELS[gpu]} ({hardware.gpu_name()})"))
        else:
            advice = "le mode CPU fonctionne (plus lent : ESPCN ou Bicubique, petites résolutions)."
            if system == "Linux" and any("NVIDIA" in a for a in adapters):
                from desktop import gpu_pack
                advice = ("GPU NVIDIA présent mais CUDA indisponible : installer le « pack GPU NVIDIA » "
                          "(page Matériel) et vérifier le pilote (nvidia-smi). " + advice)
                if gpu_pack.installed():
                    advice = "pack GPU installé mais inutilisable : pilote NVIDIA ≥ 580 requis. " + advice
            elif system == "Linux" and any(v in " ".join(adapters) for v in ("AMD", "Radeon", "Intel")):
                advice = "GPU AMD/Intel sous Linux : pas d'accélération ONNX Runtime ; " + advice
            elif system == "Windows":
                advice = "DirectML indisponible : mettre à jour le pilote graphique (DirectX 12). " + advice
            rows.append((WARN, "Accélération GPU", advice))
    except Exception as exc:  # bibliothèque native absente ou corrompue
        rows.append((ERROR, "ONNX Runtime", f"chargement impossible : {exc}"))

    entries = model_registry.load_manifest()
    installed = sorted({f"{e.method} x{e.scale}" for e in entries if e.installed})
    rows.append((OK if installed else ERROR, "Modèles installés",
                 f"{len(installed)} / {len(entries)}" + ("" if installed else " : réinstaller l'application")))

    for label, folder in (("Données", user_data_dir()), ("Journaux", logs_dir())):
        try:
            folder.mkdir(parents=True, exist_ok=True)
            probe = folder / ".write-test"
            probe.write_text("ok")
            probe.unlink()
            free = shutil.disk_usage(folder).free / 1e9
            rows.append((OK if free > 1 else WARN, f"Dossier {label.lower()}",
                         f"{folder} ({free:.1f} Go libres)" + ("" if free > 1 else " : espace faible")))
        except OSError as exc:
            rows.append((ERROR, f"Dossier {label.lower()}", f"{folder} non accessible en écriture ({exc})"))
    return rows


def report() -> tuple[str, bool]:
    from desktop import __version__
    rows = checks()
    width = max(len(subject) for _, subject, _ in rows)
    lines = [f"Sup-Eirb Studio {__version__} — diagnostic du {time.strftime('%Y-%m-%d %H:%M')}", ""]
    lines += [f"[{status:9s}] {subject:{width}s}  {detail}" for status, subject, detail in rows]
    usable = not any(status == ERROR for status, _, _ in rows)
    lines += ["", "Verdict : " + ("Sup-Eirb est utilisable sur cette machine." if usable else
                                  "Sup-Eirb ne peut pas fonctionner tel quel (voir les lignes ERREUR).")]
    return "\n".join(lines), usable


def main() -> int:
    from desktop.paths import logs_dir
    text, usable = report()
    path = logs_dir() / "diagnostic.txt"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")
        text += f"\nRapport enregistré : {path}"
    except OSError:
        pass
    if sys.stdout is not None:
        print(text, flush=True)
    elif not os.environ.get("SUP_EIRB_QUIET"):  # application Windows empaquetée, sans console : fenêtre de dialogue
        from PySide6.QtGui import QFont
        from PySide6.QtWidgets import QApplication, QMessageBox
        app = QApplication.instance() or QApplication([])
        box = QMessageBox(QMessageBox.Icon.Information if usable else QMessageBox.Icon.Warning,
                          "Sup-Eirb Studio — diagnostic", text)
        box.setFont(QFont("Consolas", 9))
        box.exec()
        app.processEvents()
    return 0 if usable else 1
