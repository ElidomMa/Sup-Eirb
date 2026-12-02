"""Client HTTP sans chargement de modèles locaux."""

import base64
import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import cv2
import numpy as np

from super_resolution import ModelError


def server_url():
    return os.environ.get("SUP_EIRB_SERVER", "").rstrip("/")


def encode_image(image):
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise ModelError("Encodage PNG impossible.")
    return base64.b64encode(data).decode("ascii")


def decode_image(data):
    raw = base64.b64decode(data, validate=True)
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Image PNG illisible.")
    return image


def call_server(path, payload=None, base_url=None):
    body = None if payload is None else json.dumps(payload).encode()
    request = Request((base_url or server_url()).rstrip("/") + path, data=body,
                      headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=15) as response:
            return json.load(response)
    except (HTTPError, URLError, TimeoutError, OSError, ValueError) as exc:
        raise ModelError(f"Serveur distant inaccessible : {exc}. Vérifiez le serveur et le tunnel SSH.") from exc


class RemotePair:
    def __init__(self, names, scale):
        info = call_server("/health")
        if set(names) != {"U-Net", "SPAN"} or scale != info["scale"]:
            raise ModelError("Choisissez U-Net et SPAN avec le facteur du serveur.")
        self.names, self.scale = names, scale
        self.device = f"DeepEIRB / {info['gpu']} / CUDA"
        self.use_half = False

    def infer_pair(self, image):
        result = call_server("/infer", {"image": encode_image(image), "scale": self.scale})
        images = tuple(decode_image(result["images"][name]) for name in self.names)
        expected = (image.shape[0] * self.scale, image.shape[1] * self.scale, 3)
        if any(output.shape != expected for output in images):
            raise ModelError("Dimensions de sortie distantes incorrectes.")
        return (images, tuple(result["milliseconds"][name] for name in self.names),
                tuple(result["network_ms"][name] for name in self.names))

    def close(self):
        pass
