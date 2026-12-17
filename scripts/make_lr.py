"""Crée un jeu DIV2K dont les images LR ne sont pas réduites en bicubique.

Réutilise les dégradations de ``supeirbnet/data.py`` (mêmes formules que
``supeirbnet/evaluate.py``), et écrit l'arborescence lue par
``Existing_Models/UNet/unet.py`` et ``eval.py`` :

    <sortie>/train/HR/0001.png      (lien vers l'image d'origine)
    <sortie>/train/LR_X2/0001x2.png
    <sortie>/test/HR/0801.png
    <sortie>/test/LR_X2/0801x2.png

Exemples (depuis la racine du projet) :
    python scripts/make_lr.py --hr-train data/DIV2K/train/HR --hr-test Images/test/HR \
        --out data/DIV2K_point --scale 2 --method point
    python scripts/make_lr.py ... --out data/DIV2K_mix --method mix   # point/area/bicubic au hasard

Méthodes : point (rendu de jeu crénelé), area (moyenne, proche des textures
mipmappées), bicubic (DIV2K d'origine), bilinear, mix (une méthode tirée au
hasard par image, graine fixe, pondérée par --mix).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import random
import sys

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from supeirbnet.data import Degradation, list_images  # noqa: E402

METHODS = ("point", "area", "bicubic", "bilinear")


def parse_mix(text: str) -> dict[str, float]:
    weights = {}
    for part in text.split(","):
        name, value = part.split("=")
        if name not in METHODS:
            raise ValueError(f"Méthode inconnue dans --mix : {name}")
        weights[name] = float(value)
    return weights


def convert(hr_dir: Path, out_dir: Path, scale: int, method: str, mix: dict, seed: int,
            copy: bool) -> dict[str, int]:
    files = [p for p in list_images(hr_dir) if p.suffix.lower() == ".png"]
    if not files:
        raise SystemExit(f"Aucune image PNG dans {hr_dir}")
    (out_dir / "HR").mkdir(parents=True, exist_ok=True)
    (out_dir / f"LR_X{scale}").mkdir(parents=True, exist_ok=True)
    degradation = Degradation(scale)
    rng = random.Random(seed)
    counts: dict[str, int] = {}
    for index, path in enumerate(files, 1):
        hr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if hr is None:
            raise OSError(f"Image illisible : {path}")
        chosen = method
        if method == "mix":
            names, weights = zip(*mix.items())
            chosen = rng.choices(names, weights)[0]
        # Aucun flou, bruit ni JPEG : uniquement la méthode de réduction choisie.
        params = {"blur": 0.0, "method": chosen, "phase": (0, 0), "jpeg": 0, "noise": 0.0,
                  "seed": 0}
        lr = degradation.apply(hr, params)
        target = out_dir / f"LR_X{scale}" / f"{path.stem}x{scale}.png"
        if not cv2.imwrite(str(target), lr, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise OSError(f"Écriture impossible : {target}")
        link = out_dir / "HR" / path.name
        if not link.exists():
            if copy:
                cv2.imwrite(str(link), hr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            else:
                os.symlink(path.resolve(), link)
        counts[chosen] = counts.get(chosen, 0) + 1
        if index % 50 == 0 or index == len(files):
            print(f"  {out_dir.name} : {index}/{len(files)}", flush=True)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--hr-train", type=Path, help="images HR d'entraînement (DIV2K 0001-0800)")
    parser.add_argument("--hr-test", type=Path, help="images HR de test (DIV2K 0801-0900)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--method", default="point", choices=METHODS + ("mix",))
    parser.add_argument("--mix", default="point=0.5,area=0.3,bicubic=0.2",
                        help="poids de --method mix")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--copy", action="store_true",
                        help="copier les HR au lieu de créer des liens symboliques")
    args = parser.parse_args()
    if not args.hr_train and not args.hr_test:
        parser.error("donnez --hr-train et/ou --hr-test")
    mix = parse_mix(args.mix)
    for split, hr_dir in (("train", args.hr_train), ("test", args.hr_test)):
        if hr_dir:
            counts = convert(hr_dir, args.out / split, args.scale, args.method, mix,
                             args.seed, args.copy)
            print(f"{split} : {counts}")


if __name__ == "__main__":
    main()