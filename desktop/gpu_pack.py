"""Pack GPU NVIDIA facultatif (Linux) : bibliothèques CUDA 13 / cuDNN 9 pour ONNX Runtime.

L'AppImage ne contient pas ces bibliothèques (≈ 1,1 Go téléchargés, ≈ 2 Go installés).  Ce module télécharge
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

# onnxruntime-gpu 1.31 est compilé pour CUDA 13 et cuDNN 9 : versions vérifiées sur GTX 1650
# (pilote 580).  libnvrtc et libnvJitLink sont requis par certains moteurs de cuDNN.
PACKAGES = [("nvidia-cuda-runtime", "13.4.92"), ("nvidia-cublas", "13.8.2.12"),
            ("nvidia-curand", "10.4.4.72"), ("nvidia-cuda-nvrtc", "13.4.92"),
            ("nvidia-nvjitlink", "13.4.92"), ("nvidia-cudnn-cu13", "9.27.0.42")]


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


def preload() -> int:
    """Charge les bibliothèques du pack en portée globale (RTLD_GLOBAL).

    Les dépendances internes (cuBLAS -> cuBLASLt, cuDNN -> ses sous-bibliothèques)
    sont résolues par passes successives ; ONNX Runtime retrouve ensuite chaque
    bibliothèque déjà chargée par son nom.  Retourne le nombre de bibliothèques chargées.
    """
    import ctypes
    pending = sorted(p for p in pack_dir().glob("*.so*"))
    loaded = 0
    while pending:
        remaining = []
        for path in pending:
            try:
                ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
                loaded += 1
            except OSError:
                remaining.append(path)
        if len(remaining) == len(pending):
            break  # plus aucun progrès : dépendance absente
        pending = remaining
    return loaded
