"""Méthodes de super-résolution disponibles pour l'application desktop.

Tous les modèles s'exécutent avec ONNX Runtime (fichiers décrits par
``models/manifest.json``, voir ``desktop/model_registry.py``) sur le meilleur
fournisseur validé : CUDA, DirectML, Core ML, OpenVINO ou CPU
(``desktop/hardware.py``).  PyTorch n'est plus nécessaire ; s'il est installé
(poste de développement), les poids PyTorch de l'équipe restent utilisables en
repli quand l'ONNX correspondant n'est pas installé.  Chaque moteur est chargé
une seule fois ; aucun facteur n'est simulé par un redimensionnement ultérieur.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import json

import sys

import cv2
import numpy as np

import super_resolution
from super_resolution import ModelError
from desktop import hardware, model_registry

ROOT = Path(__file__).resolve().parents[1]
ESPCN_ONNX = ROOT / "models" / "espcn" / "ESPCN_x2.onnx"
# Variante dont les conversions YCrCb et la chrominance s'exécutent dans le graphe (GPU).
ESPCN_BGR8 = ROOT / "models" / "espcn" / "ESPCN_x2_bgr8.onnx"
DEFAULT_REMOTE_URL = "http://127.0.0.1:18000"
REMOTE_MAX_INPUT = (640, 360)

SUPEIRBNET = ("Sup-EirbNet Tiny", "Sup-EirbNet Fast", "Sup-EirbNet Quality")
METHODS = ("Original", "Bicubique", "ESPCN", "U-Net", "SPAN", "EDSR") + SUPEIRBNET
TRAINED = ("U-Net", "SPAN", "EDSR")
# « cuda » désigne le GPU local quel que soit le fournisseur ONNX Runtime retenu
# (CUDA, DirectML, Core ML, OpenVINO) : la clé est conservée pour les réglages existants.
BACKENDS = ("cuda", "cpu", "remote")
BACKEND_LABELS = {"cuda": "GPU local", "cpu": "CPU", "remote": "Serveur DeepEIRB"}


@dataclass(frozen=True)
class EngineSpec:
    method: str
    scale: int
    backend: str

    @property
    def label(self) -> str:
        if self.method == "Original":
            return "Original"
        return f"{self.method} x{self.scale}"


# --------------------------------------------------------------------------
# Disponibilité
# --------------------------------------------------------------------------

def cuda_available() -> bool:
    """Un GPU local est utilisable par ONNX Runtime (vérifié par une vraie inférence)."""
    return hardware.gpu_available()


def cuda_name() -> str:
    return hardware.gpu_name()


def _torch_cuda() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


def _torch_weights(method: str) -> tuple[int, ...]:
    if method not in TRAINED or os.environ.get("SUP_EIRB_NO_TORCH"):
        return ()
    try:
        import torch  # noqa: F401  (repli de développement uniquement)
    except ImportError:
        return ()
    return tuple(scale for scale in (2, 3, 4)
                 if super_resolution._weight_path(method, scale).is_file()
                 and super_resolution._weight_path(method, scale).stat().st_size > 0)


def local_scales(method: str) -> tuple[int, ...]:
    """Facteurs dont un modèle est réellement installé sur ce poste."""
    if method == "Original":
        return (1,)
    if method == "Bicubique":
        return (2, 3, 4)
    return tuple(sorted(set(model_registry.installed_scales(method)) | set(_torch_weights(method))))


def scales_for(method: str, backend: str, remote_info: dict | None = None) -> tuple[int, ...]:
    if method in ("Original", "Bicubique"):
        return local_scales(method)  # opérations locales légères, quel que soit le backend
    if backend == "remote":
        if not remote_info:
            return ()
        catalog = remote_info.get("stream", {}).get("models")
        if catalog is not None:
            return tuple(catalog.get(method, ()))
        return (int(remote_info["scale"]),) if method in remote_info.get("models", ()) else ()
    if backend == "cuda" and not cuda_available():
        return ()
    return local_scales(method)


def remote_health(url: str, timeout: float = 1.5) -> dict | None:
    """Retourne la description du serveur DeepEIRB ou ``None`` s'il est injoignable."""
    try:
        with urlopen(url.rstrip("/") + "/health", timeout=timeout) as response:
            info = json.load(response)
    except (HTTPError, URLError, TimeoutError, OSError, ValueError):
        return None
    return info if isinstance(info, dict) and "scale" in info else None


# --------------------------------------------------------------------------
# Moteurs
# --------------------------------------------------------------------------

class Engine:
    spec: EngineSpec
    device = "CPU"

    def process(self, image: np.ndarray) -> tuple[np.ndarray, dict]:
        raise NotImplementedError

    def close(self) -> None:
        pass


class OriginalEngine(Engine):
    def __init__(self, spec):
        self.spec = spec

    def process(self, image):
        return image, {"inference_ms": 0.0}


class BicubicEngine(Engine):
    def __init__(self, spec):
        self.spec = spec

    def process(self, image):
        started = time.perf_counter()
        height, width = image.shape[:2]
        output = cv2.resize(image, (width * self.spec.scale, height * self.spec.scale),
                            interpolation=cv2.INTER_CUBIC)
        return output, {"inference_ms": (time.perf_counter() - started) * 1000}


# Part maximale de la VRAM laissée à Sup-Eirb : le jeu partage le même GPU
# (4 Go sur GTX 1650) et plante s'il ne peut plus allouer ses textures.
CUDA_MEMORY_FRACTION = float(os.environ.get("SUP_EIRB_CUDA_FRACTION", "0.55"))
_cuda_limited = False


def limit_cuda_memory():
    global _cuda_limited
    if not _cuda_limited and _torch_cuda():
        import torch
        torch.cuda.set_per_process_memory_fraction(CUDA_MEMORY_FRACTION, 0)
        _cuda_limited = True


def release_cuda_cache():
    torch = sys.modules.get("torch")  # seulement si le repli PyTorch a été chargé
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def is_out_of_memory(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "out of memory" in text or "outofmemory" in type(exc).__name__.lower() \
        or "failed to allocate memory" in text


PRECISION_FILE = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) \
    / "sup-eirb" / "precision.json"


def _bench(processor, image, runs=3):
    import torch
    processor.upscale(image)
    torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(runs):
        output, _ = processor.upscale(image)
    torch.cuda.synchronize()
    return (time.perf_counter() - started) * 1000 / runs, output


def choose_precision(spec) -> str:
    """FP16 seulement s'il est mesuré plus rapide ET fidèle (PSNR ≥ 40 dB vs FP32).

    La décision est mesurée une fois par GPU/modèle/facteur puis mémorisée.
    """
    requested = os.environ.get("SUP_EIRB_LOCAL_PRECISION", "auto")
    if requested in ("fp16", "fp32"):
        return requested
    import torch
    if torch.cuda.get_device_capability(0) < (8, 0):
        # Turing GTX 16xx (GTX 1650) : FP16 mesuré 4x plus lent et faux (4,4 dB vs FP32).
        return "fp32"
    key = f"{cuda_name()}|{spec.method}|x{spec.scale}"
    try:
        cache = json.loads(PRECISION_FILE.read_text())
    except (OSError, ValueError):
        cache = {}
    if key in cache:
        return cache[key]["precision"]
    from stream_protocol import validation_image
    image = validation_image()
    fp32 = super_resolution.create_processor(spec.method, spec.scale, device="cuda:0",
                                             precision="fp32")
    ms32, ref = _bench(fp32, image)
    fp32.close()
    fp16 = super_resolution.create_processor(spec.method, spec.scale, device="cuda:0",
                                             precision="fp16")
    ms16, out = _bench(fp16, image)
    fp16.close()
    mse = float(np.mean((ref.astype(np.float32) - out.astype(np.float32)) ** 2))
    psnr = 99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)
    precision = "fp16" if ms16 < ms32 * 0.95 and psnr >= 40 else "fp32"
    cache[key] = {"precision": precision, "fp32_ms": round(ms32, 2), "fp16_ms": round(ms16, 2),
                  "psnr_fp16_db": round(psnr, 2), "input": [640, 360]}
    PRECISION_FILE.parent.mkdir(parents=True, exist_ok=True)
    PRECISION_FILE.write_text(json.dumps(cache, indent=2))
    release_cuda_cache()
    return precision


class TorchEngine(Engine):
    """Réutilise les adaptateurs existants (inference_mode, transferts uint8, CUDA events)."""

    def __init__(self, spec):
        self.spec = spec
        device = "cuda:0" if spec.backend == "cuda" else "cpu"
        precision = "fp32"
        if spec.backend == "cuda":
            limit_cuda_memory()
            # cudnn.benchmark reste désactivé : mesuré sans gain ici, et il bloquerait
            # l'affichage à chaque changement de taille du mode Auto.
            precision = choose_precision(spec)
        if spec.backend == "cpu":
            import torch
            torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
        self.processor = super_resolution.create_processor(spec.method, spec.scale, device=device,
                                                           precision=precision)
        self.precision = precision
        self.device = (f"CUDA {cuda_name()} ({precision.upper()})" if spec.backend == "cuda"
                       else "CPU")

    def process(self, image):
        started = time.perf_counter()
        tensor = self.processor.prepare_input(image)
        output, _ = self.processor.infer_prepared(tensor, image.shape)
        timings = dict(self.processor.last_timings)
        timings["inference_ms"] = (time.perf_counter() - started) * 1000
        return output, timings

    def close(self):
        self.processor.close()


class EspcnEngine(Engine):
    """ESPCN x2 (TF-ESPCN, Apache 2.0) : luminance par le réseau, chrominance bilinéaire."""

    def __init__(self, spec):
        if spec.scale != 2 or not ESPCN_ONNX.is_file():
            raise ModelError("ESPCN n'est disponible qu'en x2 (models/espcn/ESPCN_x2.onnx).")
        # Sur GPU, graphe fusionné (mesuré 10,9 ms contre 16,2 ms à 640×360 sur GTX 1650) ;
        # sur CPU, les conversions OpenCV restent plus rapides que celles du graphe.
        self.fused = spec.backend == "cuda" and ESPCN_BGR8.is_file()
        self.session, self.provider = open_session(ESPCN_BGR8 if self.fused else ESPCN_ONNX,
                                                   spec.backend)
        self.spec = spec
        self.device = device_label(self.provider)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def process(self, image):
        started = time.perf_counter()
        if self.fused:
            output = self.session.run(None, {"bgr8": np.ascontiguousarray(image)})[0]
            elapsed = (time.perf_counter() - started) * 1000
            return output, {"inference_ms": elapsed, "network_ms": elapsed}
        ycc = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
        luminance = ycc[:, :, 0].astype(np.float32)
        luminance *= 1 / 255
        network = time.perf_counter()
        y = self.session.run([self.output_name], {self.input_name: luminance[None, :, :, None]})[0]
        network_ms = (time.perf_counter() - network) * 1000
        # convertScaleAbs prend la valeur absolue : les valeurs négatives sont d'abord ramenées à 0.
        y = cv2.convertScaleAbs(np.maximum(y[0, 0], 0), alpha=255.0)
        height, width = image.shape[:2]
        chroma = cv2.resize(ycc[:, :, 1:], (width * 2, height * 2), interpolation=cv2.INTER_LINEAR)
        output = cv2.cvtColor(np.dstack((y, chroma)), cv2.COLOR_YCrCb2BGR)
        return output, {"inference_ms": (time.perf_counter() - started) * 1000,
                        "network_ms": network_ms}

    def close(self):
        self.session = None


class RemoteEngine(Engine):
    """Client HTTP du serveur DeepEIRB (tunnel SSH), sans repli local."""

    def __init__(self, spec, url: str):
        from remote_inference import call_server
        self.call = call_server
        self.url = url.rstrip("/")
        info = call_server("/health", base_url=self.url)
        if not info or spec.method not in info.get("models", ()) or spec.scale != info["scale"]:
            raise ModelError(f"Le serveur ne propose pas {spec.method} x{spec.scale}.")
        self.spec = spec
        self.device = f"DeepEIRB / {info.get('gpu', 'GPU')}"

    def process(self, image):
        from remote_inference import decode_image, encode_image
        started = time.perf_counter()
        height, width = image.shape[:2]
        limit_w, limit_h = REMOTE_MAX_INPUT
        if width > limit_w or height > limit_h:  # limite imposée par le serveur
            ratio = min(limit_w / width, limit_h / height)
            image = cv2.resize(image, (max(1, int(width * ratio)), max(1, int(height * ratio))),
                               interpolation=cv2.INTER_AREA)
        result = self.call("/infer", {"image": encode_image(image), "scale": self.spec.scale,
                                      "models": [self.spec.method]}, base_url=self.url)
        output = decode_image(result["images"][self.spec.method])
        expected = (image.shape[0] * self.spec.scale, image.shape[1] * self.spec.scale, 3)
        if output.shape != expected:
            raise ModelError("Dimensions de sortie distantes incorrectes.")
        return output, {"inference_ms": (time.perf_counter() - started) * 1000,
                        "network_ms": float(result["network_ms"][self.spec.method]),
                        "remote_input": [image.shape[1], image.shape[0]]}


class RemoteStreamEngine(Engine):
    """Connexion WebSocket persistante vers DeepEIRB.

    Une image en vol au plus (``depth``) et une seule en attente côté client,
    remplacée par chaque nouvelle capture : aucun retard ne s'accumule.
    Messages binaires (entête JSON court + JPEG/brut), jamais de Base64.
    """

    stream = True

    def __init__(self, spec, url: str, out_codec: str = "jpeg", quality: int = 90,
                 in_codec: str = "jpeg", depth: int = 1):
        import queue as _queue
        import threading as _threading
        from websockets.sync.client import connect
        info = remote_health(url, timeout=2)
        catalog = (info or {}).get("stream", {}).get("models", {})
        if not info:
            raise ModelError("Serveur DeepEIRB injoignable (tunnel SSH ?).")
        if spec.scale not in catalog.get(spec.method, []):
            raise ModelError(f"Le serveur ne propose pas {spec.method} x{spec.scale} en flux.")
        ws_url = url.replace("http://", "ws://").replace("https://", "wss://").rstrip("/") + "/ws"
        self.socket = connect(ws_url, max_size=64 * 2**20, compression=None, open_timeout=3)
        self.spec = spec
        self.gpu = info.get("gpu", "GPU")
        self.device = f"DeepEIRB / {self.gpu}"
        self.out_codec, self.quality, self.in_codec, self.depth = out_codec, quality, in_codec, depth
        self.inflight: dict[int, tuple] = {}
        self.lock = _threading.Lock()
        self.replies: _queue.Queue = _queue.Queue()
        self.counter = 0
        self.error = None
        # Première réponse : chargement + validation FP16 côté serveur (quelques secondes).
        self.reply_timeout = 30.0
        self.receiver = _threading.Thread(target=self._receive, name="ws-receive", daemon=True)
        self.receiver.start()

    def _receive(self):
        import stream_protocol
        try:
            for message in self.socket:
                received = time.perf_counter()
                header, payload = stream_protocol.unpack(message)
                with self.lock:
                    entry = self.inflight.pop(header.get("id"), None)
                    # Les images envoyées avant celle-ci ont été ignorées par le serveur.
                    for stale in [k for k in self.inflight if k < header.get("id", 0)]:
                        self.inflight.pop(stale)
                if entry is None:
                    continue
                if "error" in header:
                    self.error = header["error"]
                    continue
                decode_start = time.perf_counter()
                output = stream_protocol.decode(payload, header["codec"])
                frame, sent_at, encode_ms, size = entry
                server = header["timings"]
                round_trip = (received - sent_at) * 1000
                timings = {"encode_ms": encode_ms,
                           "decode_ms": (time.perf_counter() - decode_start) * 1000,
                           "server_ms": server["server_ms"], "network_ms": server["infer_ms"],
                           "gpu_ms": server.get("gpu_ms"),
                           "queue_ms": server.get("queue_ms", 0.0),
                           "transfer_ms": max(0.0, round_trip - server["server_ms"]
                                              - server.get("queue_ms", 0.0)),
                           "upload_bytes": size, "download_bytes": len(payload),
                           "precision": server.get("precision")}
                timings["inference_ms"] = round_trip + timings["encode_ms"] + timings["decode_ms"]
                self.reply_timeout = 2.0  # ensuite : au-delà, secours bicubique et reconnexion
                if server.get("precision"):
                    self.device = f"DeepEIRB / {self.gpu} ({server['precision'].upper()})"
                self.replies.put((frame, output, timings))
        except Exception as exc:  # connexion perdue
            self.error = f"Connexion DeepEIRB perdue : {exc}"

    def can_submit(self) -> bool:
        with self.lock:
            return len(self.inflight) < self.depth

    def submit(self, frame) -> None:
        import stream_protocol
        if self.error:
            raise ModelError(self.error)
        started = time.perf_counter()
        data = stream_protocol.encode(frame.image, self.in_codec, 95)
        self.counter += 1
        header = {"id": self.counter, "model": self.spec.method, "scale": self.spec.scale,
                  "codec": self.in_codec, "out_codec": self.out_codec, "quality": self.quality}
        message = stream_protocol.pack(header, data)
        encode_ms = (time.perf_counter() - started) * 1000
        with self.lock:
            self.inflight[self.counter] = (frame, time.perf_counter(), encode_ms, len(data))
        self.socket.send(message)

    def drain(self, timeout: float = 0.0) -> list:
        import queue as _queue
        items = []
        try:
            items.append(self.replies.get(timeout=timeout) if timeout else self.replies.get_nowait())
            while True:
                items.append(self.replies.get_nowait())
        except _queue.Empty:
            pass
        if self.error and not items:
            raise ModelError(self.error)
        if not items:
            with self.lock:
                oldest = min((entry[1] for entry in self.inflight.values()), default=None)
            if oldest is not None and time.perf_counter() - oldest > self.reply_timeout:
                raise ModelError(f"pas de réponse de DeepEIRB depuis {self.reply_timeout:.0f} s")
        return items

    def process(self, image):
        """Usage ponctuel (historique) : une image, attente du résultat."""
        from desktop.capture import Frame
        self.drain()
        frame = Frame(image, 0, time.perf_counter(), time.time(), 0.0)
        self.submit(frame)
        deadline = time.perf_counter() + 30
        while time.perf_counter() < deadline:
            for item in self.drain(timeout=0.1):
                if item[0] is frame:
                    return item[1], item[2]
        raise ModelError("Pas de réponse du serveur DeepEIRB.")

    def close(self):
        try:
            self.socket.close()
        except Exception:
            pass


def open_session(path, backend: str):
    """Session ONNX Runtime sur le fournisseur demandé, sans repli silencieux."""
    ort = hardware.onnxruntime()
    provider = hardware.gpu_provider() if backend == "cuda" else "CPUExecutionProvider"
    if provider is None:
        raise ModelError("Aucun GPU utilisable par ONNX Runtime : choisissez le backend CPU.")
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if provider == "CPUExecutionProvider":
        options.intra_op_num_threads = max(1, (os.cpu_count() or 2) - 1)
    session = ort.InferenceSession(str(path), options, providers=hardware.provider_options(provider))
    active = session.get_providers()[0]
    if active != provider:
        raise ModelError(f"ONNX Runtime n'a pas pu activer {hardware.PROVIDER_LABELS[provider]}.")
    return session, provider


def device_label(provider: str) -> str:
    name = hardware.PROVIDER_LABELS.get(provider, provider)
    if provider == "CPUExecutionProvider":
        return "CPU (ONNX Runtime)"
    return f"{hardware.gpu_name()} ({name})"


def _to_nchw(image: np.ndarray) -> np.ndarray:
    """BGR uint8 HWC -> RGB float32 NCHW dans [0, 1], en une passe OpenCV."""
    return cv2.dnn.blobFromImage(image, 1 / 255, swapRB=True)


def _to_bgr(output: np.ndarray, height: int, width: int) -> np.ndarray:
    hwc = np.maximum(output[0, :, :height, :width].transpose(1, 2, 0), 0)  # copie contiguë, ≥ 0
    # convertScaleAbs arrondit et sature à 255 ; le passage par 0 évite sa valeur absolue.
    return cv2.cvtColor(cv2.convertScaleAbs(hwc, alpha=255.0), cv2.COLOR_RGB2BGR)


class OnnxEngine(Engine):
    """Modèle RGB (1,3,H,W) -> (1,3,sH,sW) : U-Net, SPAN, EDSR exportés en ONNX."""

    def __init__(self, spec: EngineSpec, entry: model_registry.ModelEntry):
        path = entry.local_path()
        if path is None:
            raise ModelError(f"{spec.label} n'est pas installé : ouvrez le gestionnaire de modèles.")
        self.spec, self.entry = spec, entry
        self.session, self.provider = open_session(path, spec.backend)
        self.device = device_label(self.provider)
        self.input = self.session.get_inputs()[0].name

    def _padded(self, image):
        pad = self.entry.pad
        height, width = image.shape[:2]
        if not pad:
            return image
        bottom, right = (-height) % pad, (-width) % pad
        if bottom or right:
            image = cv2.copyMakeBorder(image, 0, bottom, 0, right, cv2.BORDER_REFLECT_101)
        return image

    def process(self, image):
        started = time.perf_counter()
        height, width = image.shape[:2]
        if self.entry.io == "bgr8":  # conversions dans le graphe : uint8 en entrée et en sortie
            output = self.session.run(None, {self.input: np.ascontiguousarray(self._padded(image))})[0]
            elapsed = (time.perf_counter() - started) * 1000
            return output[:height * self.spec.scale, :width * self.spec.scale], {
                "inference_ms": elapsed, "network_ms": elapsed}
        blob = _to_nchw(self._padded(image))
        network = time.perf_counter()
        output = self.session.run(None, {self.input: blob})[0]
        network_ms = (time.perf_counter() - network) * 1000
        result = _to_bgr(output, height * self.spec.scale, width * self.spec.scale)
        return result, {"inference_ms": (time.perf_counter() - started) * 1000,
                        "network_ms": network_ms}

    def close(self):
        self.session = None


class SupEirbEngine(OnnxEngine):
    """Sup-EirbNet : l'image précédente et l'état récurrent restent sur le GPU entre deux appels."""

    def __init__(self, spec, entry):
        super().__init__(spec, entry)
        self.memory = max(1, entry.memory)
        self.shape = None
        self.previous = self.state = None
        self.device_type = {"CUDAExecutionProvider": "cuda"}.get(self.provider, "cpu")
        # « h_prev » : Core ML (ML Program) refuse une entrée nommée « state ».
        names = {i.name for i in self.session.get_inputs()}
        self.state_name = "h_prev" if "h_prev" in names else "state"

    def reset(self):
        self.shape = self.previous = self.state = None

    def process(self, image):
        ort = hardware.onnxruntime()
        started = time.perf_counter()
        height, width = image.shape[:2]
        if self.shape != (height, width):  # nouvelle taille : mémoire temporelle remise à zéro
            self.reset()
            self.shape = (height, width)
        bgr8 = self.entry.io == "bgr8"
        x = ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(image) if bgr8 else _to_nchw(image),
                                             self.device_type, 0)
        if self.state is None:
            self.state = ort.OrtValue.ortvalue_from_numpy(
                np.zeros((1, self.memory, height, width), np.float32), self.device_type, 0)
            self.previous = x
        binding = self.session.io_binding()
        binding.bind_ortvalue_input("bgr8" if bgr8 else "x", x)
        binding.bind_ortvalue_input("previous8" if bgr8 else "previous", self.previous)
        binding.bind_ortvalue_input(self.state_name, self.state)
        binding.bind_output("out8" if bgr8 else "y", "cpu")
        binding.bind_output("next_state", self.device_type, 0)
        network = time.perf_counter()
        self.session.run_with_iobinding(binding)
        outputs = binding.get_outputs()
        network_ms = (time.perf_counter() - network) * 1000
        self.previous, self.state = x, outputs[1]  # restent sur le périphérique
        result = outputs[0].numpy() if bgr8 else _to_bgr(outputs[0].numpy(), height * self.spec.scale,
                                                          width * self.spec.scale)
        return result, {"inference_ms": (time.perf_counter() - started) * 1000,
                        "network_ms": network_ms}


def create_engine(spec: EngineSpec, remote_url: str = DEFAULT_REMOTE_URL,
                  remote_options: dict | None = None) -> Engine:
    if spec.method == "Original":
        return OriginalEngine(spec)
    if spec.method == "Bicubique":
        return BicubicEngine(spec)
    if spec.backend == "remote":
        info = remote_health(remote_url, timeout=3)
        if info and "stream" in info:
            return RemoteStreamEngine(spec, remote_url, **(remote_options or {}))
        return RemoteEngine(spec, remote_url)  # ancien serveur : HTTP /infer
    if spec.backend == "cuda" and not cuda_available():
        raise ModelError("Aucun GPU utilisable : choisissez le backend CPU.")
    if spec.method == "ESPCN":
        return EspcnEngine(spec)
    entry = model_registry.find(spec.method, spec.scale)
    if entry is not None and entry.installed:
        return SupEirbEngine(spec, entry) if entry.kind == "recurrent" else OnnxEngine(spec, entry)
    if spec.method in TRAINED and spec.scale in _torch_weights(spec.method):
        if spec.backend == "cuda" and not _torch_cuda():
            raise ModelError("PyTorch sans CUDA : installez le modèle ONNX ou choisissez le CPU.")
        return TorchEngine(spec)  # repli de développement (PyTorch installé)
    if spec.method in METHODS:
        raise ModelError(f"{spec.label} n'est pas installé : ouvrez le gestionnaire de modèles.")
    raise ModelError(f"Méthode inconnue : {spec.method}.")


class EngineCache:
    """Garde les moteurs chargés ; à n'utiliser que depuis le thread d'inférence.

    Les poids sont chargés une seule fois.  Au plus ``gpu_capacity`` moteurs
    restent sur le GPU (ordre LRU) pour ne pas priver le jeu de VRAM.
    """

    def __init__(self, remote_url: str = DEFAULT_REMOTE_URL, capacity: int = 6,
                 gpu_capacity: int = 2):
        self.remote_url = remote_url
        self.capacity = capacity
        self.gpu_capacity = gpu_capacity
        self.remote_options: dict = {}
        self.engines: dict[EngineSpec, Engine] = {}

    def get(self, spec: EngineSpec) -> Engine:
        engine = self.engines.pop(spec, None)
        if engine is None:
            engine = create_engine(spec, self.remote_url, self.remote_options)
        self.engines[spec] = engine  # réinsertion : ordre LRU
        self._evict()
        return engine

    def _evict(self):
        evicted = False
        while len(self.engines) > self.capacity:
            self.engines.pop(next(iter(self.engines))).close()
            evicted = True
        gpu = [s for s in self.engines if s.backend == "cuda" and s.method not in ("Original", "Bicubique")]
        for spec in gpu[:max(0, len(gpu) - self.gpu_capacity)]:
            self.engines.pop(spec).close()
            evicted = True
        if evicted:
            release_cuda_cache()

    def keep_only(self, spec: EngineSpec) -> None:
        """Libère tous les autres moteurs (après un manque de mémoire GPU)."""
        for other in [s for s in self.engines if s != spec]:
            self.engines.pop(other).close()
        release_cuda_cache()

    def close(self):
        for engine in self.engines.values():
            try:
                engine.close()
            except Exception:
                pass
        self.engines.clear()
