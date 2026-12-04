"""Données d'entraînement et d'évaluation de Sup-EirbNet.

Trois sources, combinables par la configuration :

* ``images`` : dossiers d'images HR (DIV2K, Flickr2K, captures de jeux).  Les
  paires sont créées à la volée par une chaîne de dégradations réalistes.
* ``clips`` : séquences synthétiques construites à partir des images HR :
  caméra en mouvement (fenêtre glissante, zoom léger), changements de scène
  occasionnels et HUD statique (texte, barres) incrusté en HR, identique sur
  toutes les images du clip.  Elles servent la mémoire temporelle et les pertes
  temporelle / HUD.
* ``pairs`` : vraies paires de jeux rendues aux deux résolutions
  (``<racine>/<jeu>/<séquence>/{hr,lr}/000001.png``), sans dégradation simulée.

Découpage entraînement / validation / test : par groupe (image source, ou
séquence entière pour les vidéos), par hachage stable du nom — deux images
voisines d'une même séquence ne peuvent pas tomber dans deux ensembles.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
from pathlib import Path
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def split_of(group: str, fractions=(0.90, 0.05, 0.05)) -> str:
    """Ensemble ('train', 'val', 'test') déterminé par le hachage du groupe."""
    value = int(hashlib.sha1(group.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    if value < fractions[0]:
        return "train"
    return "val" if value < fractions[0] + fractions[1] else "test"


def list_images(root: Path) -> list[Path]:
    return sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)


# --------------------------------------------------------------------------
# Dégradations
# --------------------------------------------------------------------------

def render_sample(image: np.ndarray, s: int) -> np.ndarray:
    """Rendu de jeu en basse résolution : un échantillon au CENTRE de chaque pixel LR.

    Pas de préfiltrage sur l'empreinte s×s : le crénelage des contours et des
    textures fines est conservé, comme dans un moteur sans anticrénelage.  Le
    centre d'un pixel LR tombe sur un pixel HR si s est impair, entre quatre
    pixels HR si s est pair (interpolation bilinéaire = moyenne des 4 pixels
    centraux).  Un échantillon décentré (phase aléatoire) introduirait des
    décalages de ±0,5 pixel impossibles à apprendre (mesuré : −4,7 dB en bicubique).
    """
    image = image[:image.shape[0] // s * s, :image.shape[1] // s * s]
    if s % 2:
        c = (s - 1) // 2
        return np.ascontiguousarray(image[c::s, c::s])
    a, b = s // 2 - 1, s // 2
    total = (image[a::s, a::s].astype(np.uint16) + image[a::s, b::s] + image[b::s, a::s]
             + image[b::s, b::s])
    return ((total + 2) // 4).astype(np.uint8)


@dataclass
class Degradation:
    """Chaîne aléatoire HR -> LR.  Les probabilités sont réglables par la configuration."""

    scale: int
    p_blur: float = 0.3
    blur_sigma: tuple[float, float] = (0.2, 1.2)
    downsample: dict = field(default_factory=lambda: {"bicubic": 0.35, "area": 0.2,
                                                      "bilinear": 0.15, "point": 0.30})
    p_jpeg: float = 0.25
    jpeg_quality: tuple[int, int] = (60, 95)
    p_noise: float = 0.15
    noise_sigma: tuple[float, float] = (0.5, 3.0)

    def sample(self, rng: random.Random) -> dict:
        """Tire les paramètres une fois (réutilisés pour toutes les images d'un clip)."""
        methods, weights = zip(*self.downsample.items())
        return {"blur": rng.uniform(*self.blur_sigma) if rng.random() < self.p_blur else 0.0,
                "method": rng.choices(methods, weights)[0],
                "phase": (rng.randrange(self.scale), rng.randrange(self.scale)),
                "jpeg": rng.randint(*self.jpeg_quality) if rng.random() < self.p_jpeg else 0,
                "noise": rng.uniform(*self.noise_sigma) if rng.random() < self.p_noise else 0.0,
                "seed": rng.randrange(2**31)}

    def apply(self, hr: np.ndarray, params: dict) -> np.ndarray:
        s = self.scale
        image = hr
        if params["blur"] > 0:
            image = cv2.GaussianBlur(image, (0, 0), params["blur"])
        h, w = image.shape[0] // s, image.shape[1] // s
        method = params["method"]
        if method == "point":
            lr = render_sample(image, s)[:h, :w]
        elif method in ("bicubic", "bilinear"):
            # Réduction anticrénelée (noyau élargi d'un facteur s), proche de imresize
            # MATLAB utilisé pour DIV2K ; cv2.INTER_CUBIC n'est pas anticrénelé en réduction.
            tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)[None].float()
            tensor = torch.nn.functional.interpolate(tensor, size=(h, w), mode=method,
                                                     antialias=True, align_corners=False)
            lr = tensor[0].permute(1, 2, 0).round().clamp(0, 255).byte().numpy()
        else:
            lr = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
        if params["noise"] > 0:
            noise = np.random.default_rng(params["seed"]).normal(0, params["noise"], lr.shape)
            lr = np.clip(lr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        if params["jpeg"]:
            ok, data = cv2.imencode(".jpg", lr, [cv2.IMWRITE_JPEG_QUALITY, params["jpeg"]])
            lr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return np.ascontiguousarray(lr)


# --------------------------------------------------------------------------
# HUD synthétique
# --------------------------------------------------------------------------

FONTS = [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_PLAIN,
         cv2.FONT_HERSHEY_COMPLEX_SMALL]


def draw_hud(height: int, width: int, rng: random.Random):
    """Calque HUD (BGR + masque) : textes, compteurs, barres — axes alignés, fort contraste."""
    layer = np.zeros((height, width, 3), np.uint8)
    mask = np.zeros((height, width), np.uint8)
    for _ in range(rng.randint(1, 4)):
        color = tuple(rng.choice([255, 230, 40, 0]) for _ in range(3))
        x, y = rng.randrange(0, max(1, width // 2)), rng.randrange(12, max(13, height - 4))
        if rng.random() < 0.65:
            text = rng.choice(["SCORE", "LAP", "HP", "AMMO", "TIME", "x", "1/3", "FPS"])
            text += f" {rng.randint(0, 99999)}" if rng.random() < 0.8 else ""
            scale = rng.uniform(0.35, 0.9) * height / 256
            thickness = max(1, int(round(scale * 2)))
            font = rng.choice(FONTS)
            for target, value in ((layer, color), (mask, 255)):
                cv2.putText(target, text, (x, y), font, scale, value, thickness, cv2.LINE_AA)
        else:
            w, h = rng.randint(width // 10, width // 3), rng.randint(3, max(4, height // 20))
            fill = rng.uniform(0.1, 1.0)
            for target, value, border in ((layer, color, (255, 255, 255)), (mask, 255, 255)):
                cv2.rectangle(target, (x, y), (x + w, y + h), border, 1)
                cv2.rectangle(target, (x + 1, y + 1), (x + int(w * fill), y + h - 1), value, -1)
    return layer, mask


# --------------------------------------------------------------------------
# Jeux de données
# --------------------------------------------------------------------------

def to_tensor(image: np.ndarray) -> torch.Tensor:
    """BGR uint8 HWC -> RGB float CHW dans [0, 1]."""
    return torch.from_numpy(np.ascontiguousarray(image[:, :, ::-1])).permute(2, 0, 1).float() / 255


def _augment(image, ops):
    flip_h, flip_v, transpose = ops
    if flip_h:
        image = image[:, ::-1]
    if flip_v:
        image = image[::-1]
    if transpose:
        image = image.transpose(1, 0, 2)
    return np.ascontiguousarray(image)


class ImagePatches(Dataset):
    """Patchs HR aléatoires et LR dégradés à la volée (T = 1)."""

    def __init__(self, files: list[Path], scale: int, patch: int, degradation: Degradation,
                 repeat: int = 1, train: bool = True, seed: int = 0):
        self.files, self.scale, self.patch = files, scale, patch
        self.degradation, self.repeat, self.train, self.seed = degradation, repeat, train, seed
        self._cache: dict[int, np.ndarray] = {}

    def __len__(self):
        return len(self.files) * self.repeat

    def _image(self, index):
        image = self._cache.get(index)
        if image is None:
            image = cv2.imread(str(self.files[index]), cv2.IMREAD_COLOR)
            if image is None:
                raise OSError(f"Image illisible : {self.files[index]}")
            if len(self._cache) < 64:
                self._cache[index] = image
        return image

    def __getitem__(self, item):
        index = item % len(self.files)
        rng = random.Random(None if self.train else self.seed * 1_000_003 + item)
        hr = self._image(index)
        size = self.patch * self.scale
        h, w = hr.shape[:2]
        if h < size or w < size:
            hr = cv2.resize(hr, (max(w, size), max(h, size)), interpolation=cv2.INTER_CUBIC)
            h, w = hr.shape[:2]
        y, x = rng.randrange(h - size + 1), rng.randrange(w - size + 1)
        hr = hr[y:y + size, x:x + size]
        if self.train:
            hr = _augment(hr, (rng.random() < 0.5, rng.random() < 0.5, rng.random() < 0.5))
        lr = self.degradation.apply(hr, self.degradation.sample(rng))
        return {"lr": to_tensor(lr).unsqueeze(0), "hr": to_tensor(hr).unsqueeze(0),
                "hud": torch.zeros(1, 1, size, size)}


class SyntheticClips(Dataset):
    """Clips de T images : panoramique + zoom, coupures de scène, HUD statique."""

    def __init__(self, files: list[Path], scale: int, patch: int, frames: int,
                 degradation: Degradation, p_cut: float = 0.15, p_hud: float = 0.7,
                 max_speed: float = 6.0, repeat: int = 1, train: bool = True, seed: int = 0):
        self.files, self.scale, self.patch, self.frames = files, scale, patch, frames
        self.degradation, self.p_cut, self.p_hud = degradation, p_cut, p_hud
        self.max_speed, self.repeat, self.train, self.seed = max_speed, repeat, train, seed

    def __len__(self):
        return len(self.files) * self.repeat

    def _load(self, index):
        image = cv2.imread(str(self.files[index % len(self.files)]), cv2.IMREAD_COLOR)
        if image is None:
            raise OSError(f"Image illisible : {self.files[index % len(self.files)]}")
        return image

    def __getitem__(self, item):
        rng = random.Random(None if self.train else self.seed * 1_000_003 + item)
        size = self.patch * self.scale
        image = self._load(item)
        cut_at = rng.randrange(1, self.frames) if self.frames > 1 and rng.random() < self.p_cut else -1
        hud, hud_mask = draw_hud(size, size, rng) if rng.random() < self.p_hud else (None, None)
        params = self.degradation.sample(rng)
        lrs, hrs, huds = [], [], []
        state = self._camera(image, size, rng)
        for t in range(self.frames):
            if t == cut_at:  # changement brusque de scène
                image = self._load(rng.randrange(len(self.files)))
                state = self._camera(image, size, rng)
            frame = self._render(image, size, state)
            state = self._move(state, image.shape, size, rng)
            mask = np.zeros((size, size), np.uint8)
            if hud is not None:
                frame = np.where(hud_mask[:, :, None] > 0, hud, frame)
                mask = hud_mask
            lrs.append(to_tensor(self.degradation.apply(frame, params)))
            hrs.append(to_tensor(frame))
            huds.append(torch.from_numpy(mask).float().unsqueeze(0) / 255)
        return {"lr": torch.stack(lrs), "hr": torch.stack(hrs), "hud": torch.stack(huds)}

    def _camera(self, image, size, rng):
        h, w = image.shape[:2]
        zoom = rng.uniform(1.0, 1.25)
        span = size * zoom
        if h < span + 2 or w < span + 2:
            zoom, span = 1.0, size
        x = rng.uniform(0, max(0.0, w - span))
        y = rng.uniform(0, max(0.0, h - span))
        angle = rng.uniform(0, 2 * math.pi)
        speed = rng.uniform(0, self.max_speed)
        return {"x": x, "y": y, "zoom": zoom, "vx": speed * math.cos(angle),
                "vy": speed * math.sin(angle), "dz": rng.uniform(-0.004, 0.004)}

    def _move(self, state, shape, size, rng):
        h, w = shape[:2]
        state = dict(state)
        state["zoom"] = min(1.3, max(1.0, state["zoom"] + state["dz"]))
        span = size * state["zoom"]
        for key, velocity, limit in (("x", "vx", w - span), ("y", "vy", h - span)):
            state[key] += state[velocity] + rng.gauss(0, 0.3)
            if state[key] < 0 or state[key] > max(0.0, limit):
                state[velocity] = -state[velocity]
                state[key] = min(max(state[key], 0.0), max(0.0, limit))
        return state

    @staticmethod
    def _render(image, size, state):
        z = state["zoom"]
        matrix = np.float32([[z, 0, state["x"]], [0, z, state["y"]]])
        return cv2.warpAffine(image, matrix, (size, size), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REFLECT)


class PairedSequences(Dataset):
    """Vraies paires de jeux : <racine>/<jeu>/<séquence>/{hr,lr}/*.png, clips de T images."""

    def __init__(self, sequences: list[Path], scale: int, patch: int, frames: int,
                 train: bool = True, seed: int = 0):
        self.items = []
        for sequence in sequences:
            names = sorted(p.name for p in (sequence / "hr").glob("*.png")
                           if (sequence / "lr" / p.name).is_file())
            for start in range(0, max(0, len(names) - frames + 1), max(1, frames // 2)):
                self.items.append((sequence, names[start:start + frames]))
        self.scale, self.patch, self.frames, self.train, self.seed = scale, patch, frames, train, seed

    def __len__(self):
        return len(self.items)

    def __getitem__(self, item):
        rng = random.Random(None if self.train else self.seed * 1_000_003 + item)
        sequence, names = self.items[item]
        lr0 = cv2.imread(str(sequence / "lr" / names[0]))
        h, w = lr0.shape[:2]
        y, x = rng.randrange(h - self.patch + 1), rng.randrange(w - self.patch + 1)
        ops = (rng.random() < 0.5, False, False) if self.train else (False, False, False)
        s = self.scale
        lrs, hrs = [], []
        for name in names:
            lr = cv2.imread(str(sequence / "lr" / name))[y:y + self.patch, x:x + self.patch]
            hr = cv2.imread(str(sequence / "hr" / name))[y * s:(y + self.patch) * s,
                                                        x * s:(x + self.patch) * s]
            lrs.append(to_tensor(_augment(lr, ops)))
            hrs.append(to_tensor(_augment(hr, ops)))
        hr = torch.stack(hrs)
        return {"lr": torch.stack(lrs), "hr": hr, "hud": torch.zeros_like(hr[:, :1])}


def collect(config: dict, split: str):
    """Fichiers / séquences de l'ensemble demandé, selon la configuration ``data``."""
    images, sequences = [], []
    explicit = config.get(f"{split}_roots")
    if explicit is not None:  # découpage officiel (ex. DIV2K train / valid) : dossiers entiers
        for root in explicit:
            images.extend(list_images(root))
        return images, sequences
    for root in config.get("image_roots", []):
        for path in list_images(root):
            if split_of(f"{Path(root).name}/{path.relative_to(root)}") == split:
                images.append(path)
    # Images issues de vidéos / sessions de jeu : une séquence (dossier parent) entière
    # va dans un seul ensemble, pour éviter toute fuite entre images voisines.
    excluded = set(config.get("exclude_dirs", ["enhanced", "reprocessed"]))
    for root in config.get("sequence_roots", []):
        for path in list_images(root):
            relative = path.relative_to(root)
            if excluded & set(relative.parts[:-1]):
                continue  # sorties de modèles : jamais utilisées comme vérité terrain
            if split_of(f"{Path(root).name}/{relative.parts[0]}") == split:
                images.append(path)
    for root in config.get("pair_roots", []):
        for sequence in sorted(Path(root).glob("*/*")):
            if (sequence / "hr").is_dir() and split_of(
                    f"{sequence.parent.name}/{sequence.name}") == split:
                sequences.append(sequence)
    return images, sequences
