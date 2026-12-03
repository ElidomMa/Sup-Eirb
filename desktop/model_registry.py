"""Registre et gestionnaire de téléchargement des modèles ONNX.

Les modèles ne sont pas inclus dans l'application : seuls ceux que
l'utilisateur choisit sont téléchargés (empreinte SHA-256 vérifiée) dans son
dossier de données.  Le manifeste ``models/manifest.json`` décrit chaque
modèle ; un modèle déjà présent localement (dossier utilisateur ou dossier
``models/`` de l'application) est utilisé sans téléchargement.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "models" / "manifest.json"


def user_models_dir() -> Path:
    if sys.platform.startswith("win"):
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    path = Path(os.environ.get("SUP_EIRB_MODELS", base / "Sup-Eirb" / "models"))
    path.mkdir(parents=True, exist_ok=True)
    return path


@dataclass(frozen=True)
class ModelEntry:
    id: str
    method: str          # nom affiché dans le choix « Modèle »
    scale: int
    file: str
    sha256: str
    size: int
    url: str = ""
    kind: str = "rgb"    # rgb : (1,3,H,W)->(1,3,sH,sW) ; y : luminance (ESPCN) ; recurrent : Sup-EirbNet
    memory: int = 0      # canaux d'état (modèles récurrents)
    pad: int = 0         # entrée complétée (miroir) à un multiple de pad, sortie recadrée
    license: str = ""
    description: str = ""

    def local_path(self) -> Path | None:
        for folder in (user_models_dir(), ROOT / "models", ROOT / "models" / "onnx"):
            path = folder / self.file
            if path.is_file() and path.stat().st_size == self.size:
                return path
        return None

    @property
    def installed(self) -> bool:
        return self.local_path() is not None


def load_manifest(path: Path = MANIFEST) -> list[ModelEntry]:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return []
    return [ModelEntry(**item) for item in data.get("models", [])]


def find(method: str, scale: int, entries: list[ModelEntry] | None = None) -> ModelEntry | None:
    for entry in entries if entries is not None else load_manifest():
        if entry.method == method and entry.scale == scale:
            return entry
    return None


def installed_scales(method: str) -> tuple[int, ...]:
    return tuple(sorted(e.scale for e in load_manifest() if e.method == method and e.installed))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(entry: ModelEntry, progress=None, timeout: float = 30) -> Path:
    """Télécharge dans un fichier temporaire, vérifie taille et SHA-256, puis installe."""
    if not entry.url:
        raise RuntimeError(f"{entry.id} : aucune adresse de téléchargement publiée.")
    target = user_models_dir() / entry.file
    request = Request(entry.url, headers={"User-Agent": "Sup-Eirb-model-manager"})
    with urlopen(request, timeout=timeout) as response, tempfile.NamedTemporaryFile(
            dir=target.parent, delete=False, suffix=".part") as handle:
        done = 0
        while True:
            block = response.read(1 << 16)
            if not block:
                break
            handle.write(block)
            done += len(block)
            if progress:
                progress(done, entry.size)
        temporary = Path(handle.name)
    if temporary.stat().st_size != entry.size or sha256(temporary) != entry.sha256:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"{entry.id} : fichier corrompu (taille ou SHA-256 incorrects).")
    temporary.replace(target)
    return target


def remove(entry: ModelEntry) -> bool:
    path = user_models_dir() / entry.file
    if path.is_file():
        path.unlink()
        return True
    return False
