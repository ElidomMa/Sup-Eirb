"""Détection du matériel et des backends ONNX Runtime réellement utilisables.

Un backend n'est proposé que s'il exécute effectivement un petit graphe ONNX :
la présence d'un fournisseur dans ``get_available_providers()`` ne suffit pas
(bibliothèques CUDA/cuDNN absentes, pilote trop ancien…).
"""

from __future__ import annotations

from functools import lru_cache
import platform
import shutil
import subprocess
import sys
import threading
import time

# Ordre de préférence pour « GPU local » selon la plateforme.
GPU_PROVIDERS = {
    "linux": ["CUDAExecutionProvider", "OpenVINOExecutionProvider"],
    "win32": ["CUDAExecutionProvider", "DmlExecutionProvider", "OpenVINOExecutionProvider"],
    "darwin": ["CoreMLExecutionProvider"],
}
PROVIDER_LABELS = {
    "CUDAExecutionProvider": "CUDA", "TensorrtExecutionProvider": "TensorRT",
    "DmlExecutionProvider": "DirectML", "CoreMLExecutionProvider": "Core ML",
    "OpenVINOExecutionProvider": "OpenVINO", "CPUExecutionProvider": "CPU",
}


def _platform_key() -> str:
    return "win32" if sys.platform.startswith("win") else ("darwin" if sys.platform == "darwin" else "linux")


def _tiny_model() -> bytes:
    """Graphe ONNX minimal (convolution 3×3) construit sans dépendance au paquet onnx."""
    import onnx
    from onnx import TensorProto, helper
    import numpy as np
    weight = helper.make_tensor("w", TensorProto.FLOAT, [3, 3, 3, 3],
                                np.full(81, 1 / 27, np.float32).tolist())
    node = helper.make_node("Conv", ["x", "w"], ["y"], pads=[1, 1, 1, 1])
    graph = helper.make_graph([node], "probe",
                              [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 8, 8])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, 8, 8])],
                              [weight])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    return model.SerializeToString()


@lru_cache(maxsize=1)
def onnxruntime():
    import onnxruntime as ort
    ort.set_default_logger_severity(3)  # erreurs seulement (sondes de fournisseurs bruyantes)
    from desktop import gpu_pack
    if gpu_pack.installed() and hasattr(ort, "preload_dlls"):
        try:  # pack GPU NVIDIA téléchargé par l'utilisateur (application installée)
            ort.preload_dlls(directory=str(gpu_pack.pack_dir()))
        except Exception:
            pass
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()  # bibliothèques CUDA/cuDNN des paquets nvidia-* si présentes
        except Exception:
            pass
    return ort


@lru_cache(maxsize=None)
def provider_works(provider: str) -> bool:
    try:
        ort = onnxruntime()
        if provider not in ort.get_available_providers():
            return False
        if provider == "TensorrtExecutionProvider":
            import ctypes.util
            if not (ctypes.util.find_library("nvinfer") or ctypes.util.find_library("nvinfer_10")):
                return False  # bibliothèques TensorRT absentes : sonde inutile (et bruyante)
        import numpy as np
        from pathlib import Path
        probe = Path(__file__).resolve().parents[1] / "models" / "probe.onnx"
        data = probe.read_bytes() if probe.is_file() else _tiny_model()
        options = ort.SessionOptions()
        options.log_severity_level = 3
        session = ort.InferenceSession(data, options, providers=[provider])
        if session.get_providers()[0] != provider:
            return False  # repli silencieux d'ORT vers le CPU : refusé
        session.run(None, {"x": np.ones((1, 3, 8, 8), np.float32)})
        return True
    except Exception:
        return False


@lru_cache(maxsize=1)
def gpu_provider() -> str | None:
    for provider in GPU_PROVIDERS[_platform_key()]:
        if provider_works(provider):
            return provider
    return None


def gpu_available() -> bool:
    return gpu_provider() is not None


def provider_options(provider: str) -> list:
    if provider == "CUDAExecutionProvider":
        # Arène bornée : la VRAM reste disponible pour le jeu ; algorithmes cuDNN
        # choisis une fois par taille d'entrée (tailles stables pendant une partie).
        return [(provider, {"arena_extend_strategy": "kSameAsRequested",
                            "cudnn_conv_algo_search": "HEURISTIC"}), "CPUExecutionProvider"]
    if provider == "CoreMLExecutionProvider":
        return [(provider, {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"}),
                "CPUExecutionProvider"]
    if provider == "DmlExecutionProvider":
        return [provider, "CPUExecutionProvider"]
    return [provider]


@lru_cache(maxsize=1)
def gpu_name() -> str:
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=5).stdout.strip()
            if out:
                return out.splitlines()[0]
        except (OSError, subprocess.TimeoutExpired):
            pass
    if sys.platform == "darwin":
        return f"Apple {platform.machine()}"
    return "GPU"


def describe() -> dict:
    ort = onnxruntime()
    return {"system": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "python": platform.python_version(), "onnxruntime": ort.__version__,
            "available": ort.get_available_providers(),
            "working": [p for p in ort.get_available_providers() if provider_works(p)],
            "gpu_provider": gpu_provider(), "gpu": gpu_name()}


class GpuMonitor(threading.Thread):
    """Utilisation GPU et VRAM (NVIDIA via nvidia-smi), relevées toutes les secondes."""

    def __init__(self, interval: float = 1.0):
        super().__init__(name="gpu-monitor", daemon=True)
        self.interval = interval
        self.utilization: int | None = None
        self.vram_used: int | None = None
        self.vram_total: int | None = None
        self.stop_event = threading.Event()
        self.enabled = shutil.which("nvidia-smi") is not None

    def run(self):
        while self.enabled and not self.stop_event.wait(self.interval):
            try:
                row = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                                      "--format=csv,noheader,nounits"], capture_output=True,
                                     text=True, timeout=3).stdout.splitlines()[0]
                self.utilization, self.vram_used, self.vram_total = (int(v) for v in row.split(","))
            except Exception:
                self.enabled = False

    def stop(self):
        self.stop_event.set()


def benchmark_session(session, feeds: dict, runs: int = 20) -> dict:
    for _ in range(3):
        session.run(None, feeds)
    samples = []
    for _ in range(runs):
        started = time.perf_counter()
        session.run(None, feeds)
        samples.append((time.perf_counter() - started) * 1000)
    samples.sort()
    return {"median_ms": samples[len(samples) // 2], "p95_ms": samples[int(0.95 * (runs - 1))]}
