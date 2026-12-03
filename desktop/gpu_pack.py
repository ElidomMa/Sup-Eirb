"""Pack GPU NVIDIA facultatif (Linux) : bibliothèques CUDA 12 / cuDNN 9 pour ONNX Runtime.

L'AppImage ne contient pas ces bibliothèques (≈ 2,2 Go).  Ce module télécharge
les roues officielles NVIDIA depuis PyPI (empreintes SHA-256 publiées par PyPI
vérifiées), n'en extrait que les fichiers ``nvidia/*/lib/*.so*`` dans le dossier
de données de l'utilisateur, puis ONNX Runtime les charge
(``onnxruntime.preload_dlls(directory=...)``).  Sous Windows, DirectML ne
nécessite aucun pack ; sous macOS, Core ML est intégré au système.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
from urllib.request import Request, urlopen
import zipfile

from desktop.paths import data_dir

# Versions vérifiées avec onnxruntime-gpu 1.31 (CUDA 12, cuDNN 9) sur GTX 1650.
PACKAGES = [("nvidia-cuda-runtime-cu12", "12.6.77"), ("nvidia-cuda-nvrtc-cu12", "12.6.85"),
            ("nvidia-cublas-cu12", "12.6.4.1"), ("nvidia-cufft-cu12", "11.3.0.4"),
            ("nvidia-curand-cu12", "10.3.7.77"), ("nvidia-cudnn-cu12", "9.10.2.21")]


def pack_dir() -> Path:
    return data_dir() / "gpu-runtime"


def supported() -> bool:
    return sys.platform.startswith("linux")


def installed() -> bool:
    return (pack_dir() / ".complete").is_file()


def _wheel(package: str, version: str) -> dict:
    request = Request(f"https://pypi.org/pypi/{package}/{version}/json",
                      headers={"User-Agent": "Sup-Eirb-gpu-pack"})
    with urlopen(request, timeout=30) as response:
        files = json.load(response)["urls"]
    for item in files:
        name = item["filename"]
        if name.endswith(".whl") and "manylinux" in name and "x86_64" in name:
            return item
    raise RuntimeError(f"{package} {version} : aucune roue Linux x86-64 sur PyPI.")


def download_size() -> int:
    return sum(_wheel(p, v)["size"] for p, v in PACKAGES)


def install(progress=None) -> Path:
    """Télécharge, vérifie et extrait les bibliothèques ; idempotent."""
    if not supported():
        raise RuntimeError("Le pack GPU NVIDIA ne concerne que Linux.")
    target = pack_dir()
    staging = target.with_name("gpu-runtime.partial")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    wheels = [_wheel(p, v) for p, v in PACKAGES]
    total, done = sum(w["size"] for w in wheels), 0
    for wheel in wheels:
        digest = hashlib.sha256()
        with tempfile.NamedTemporaryFile(suffix=".whl", dir=staging) as handle:
            with urlopen(Request(wheel["url"], headers={"User-Agent": "Sup-Eirb-gpu-pack"}),
                         timeout=60) as response:
                while block := response.read(1 << 20):
                    handle.write(block)
                    digest.update(block)
                    done += len(block)
                    if progress:
                        progress(done, total)
            handle.flush()
            if digest.hexdigest() != wheel["digests"]["sha256"]:
                raise RuntimeError(f"{wheel['filename']} : empreinte SHA-256 incorrecte.")
            with zipfile.ZipFile(handle.name) as archive:
                for member in archive.namelist():
                    parts = Path(member).parts
                    if len(parts) >= 4 and parts[0] == "nvidia" and parts[2] == "lib" \
                            and ".so" in parts[-1]:
                        (staging / parts[-1]).write_bytes(archive.read(member))
    (staging / ".complete").write_text(json.dumps(dict(PACKAGES)))
    shutil.rmtree(target, ignore_errors=True)
    staging.replace(target)
    return target


def remove() -> None:
    shutil.rmtree(pack_dir(), ignore_errors=True)
