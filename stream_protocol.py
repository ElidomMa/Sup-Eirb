"""Protocole binaire du flux WebSocket Sup-Eirb (client desktop <-> DeepEIRB).

Un message binaire = ``uint32 longueur_entête`` + entête JSON UTF-8 + image encodée.

* client -> serveur : {"id", "model", "scale", "codec", "out_codec", "quality"}
* serveur -> client : {"id", "model", "scale", "codec", "timings": {...}} ou {"id", "error"}

Codecs : ``png`` (sans perte, compression rapide), ``jpeg`` (qualité réglable),
``raw`` (BGR brut, réseau local très rapide).  Seuls OpenCV et NumPy sont requis.
"""

from __future__ import annotations

import json
import struct

import cv2
import numpy as np

CODECS = ("png", "jpeg", "raw")


def encode(image: np.ndarray, codec: str, quality: int = 90) -> bytes:
    if codec == "raw":
        height, width = image.shape[:2]
        return struct.pack("<II", width, height) + np.ascontiguousarray(image).tobytes()
    if codec == "png":
        ok, data = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    elif codec == "jpeg":
        ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    else:
        raise ValueError(f"Codec inconnu : {codec}")
    if not ok:
        raise ValueError("Encodage impossible.")
    return data.tobytes()


def decode(data: bytes | memoryview, codec: str) -> np.ndarray:
    if codec == "raw":
        width, height = struct.unpack_from("<II", data)
        if len(data) != 8 + width * height * 3:
            raise ValueError("Image brute tronquée.")
        return np.frombuffer(data, np.uint8, offset=8).reshape(height, width, 3).copy()
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Image illisible.")
    return image


def pack(header: dict, payload: bytes = b"") -> bytes:
    raw = json.dumps(header, separators=(",", ":")).encode()
    return struct.pack("<I", len(raw)) + raw + payload


def unpack(message: bytes) -> tuple[dict, memoryview]:
    view = memoryview(message)
    (length,) = struct.unpack_from("<I", view)
    header = json.loads(bytes(view[4:4 + length]))
    return header, view[4 + length:]


def validation_image() -> np.ndarray:
    """Image 640×360 de type jeu (dégradés, contours nets, texte, bruit léger).

    Sert à vérifier qu'un modèle FP16 reste fidèle à FP32 et à mesurer sa vitesse.
    """
    y, x = np.mgrid[0:360, 0:640].astype(np.float32)
    image = np.stack([x / 640 * 255, y / 360 * 255, (x + y) % 255], axis=2)
    image[100:260:8] = 255
    image[:, 300:340] = (30, 160, 60)
    image += np.random.default_rng(0).normal(0, 6, image.shape)
    image = np.clip(image, 0, 255).astype(np.uint8)
    cv2.putText(image, "SUP-EIRB 0123", (40, 330), cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                (255, 255, 255), 3)
    return image
