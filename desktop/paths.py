"""Dossiers de données accessibles en écriture.

Dans le dépôt (développement), les données restent dans ``artifacts/`` comme
avant.  Dans l'application installée (AppImage, .exe, .app : dossier de
l'application en lecture seule), elles vont dans le dossier utilisateur :
Linux ``~/.local/share/Sup-Eirb``, Windows ``%LOCALAPPDATA%\\Sup-Eirb``,
macOS ``~/Library/Application Support/Sup-Eirb``.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def user_data_dir() -> Path:
    if sys.platform.startswith("win"):
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return base / "Sup-Eirb"


def data_dir() -> Path:
    if os.environ.get("SUP_EIRB_DATA"):
        return Path(os.environ["SUP_EIRB_DATA"])
    if getattr(sys, "frozen", False) or not os.access(ROOT, os.W_OK):
        return user_data_dir()
    return ROOT / "artifacts"


def sessions_dir() -> Path:
    return data_dir() / "sessions"


def legacy_captures_dir() -> Path:
    return data_dir() / "captures"


def logs_dir() -> Path:
    path = data_dir() / "logs"
    path.mkdir(parents=True, exist_ok=True)
    return path
