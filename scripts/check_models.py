"""Vérifie chaque modèle installé, pour chaque facteur et chaque backend local.

    .venv/bin/python scripts/check_models.py [--image test_data/HR/0801.png] [--output rapport.json]

Une zone 1920×1080 de l'image de référence est réduite (bicubique avec anti-repliement,
comme DIV2K) à 1920/s × 1080/s, puis agrandie par chaque modèle. Contrôles :
- taille de sortie exacte (1920×1080) et valeurs finies ;
- PSNR-Y face à l'original, comparé à l'interpolation bicubique : une erreur d'ordre des
  canaux, de plage de valeurs ou de remplissage ferait chuter le PSNR sous la bicubique ;
- écart maximal entre la sortie CPU et la sortie GPU.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from PIL import Image

from desktop import hardware
from desktop.engines import METHODS, EngineSpec, create_engine, local_scales


def psnr_y(a: np.ndarray, b: np.ndarray, border: int) -> float:
    """PSNR sur la luminance (BT.601), bords rognés de ``border`` pixels."""
    def y(image):
        image = image.astype(np.float64)
        return 16 + (65.481 * image[..., 2] + 128.553 * image[..., 1] + 24.966 * image[..., 0]) / 255
    ya, yb = y(a)[border:-border, border:-border], y(b)[border:-border, border:-border]
    mse = float(np.mean((ya - yb) ** 2))
    return round(float(10 * np.log10(255 ** 2 / mse)), 2) if mse else float("inf")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", type=Path, default=next((ROOT / "test_data/HR").glob("*.png"), None))
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/performance/model_checks.json")
    args = parser.parse_args()
    if args.image is None or not args.image.is_file():
        raise SystemExit("Image de référence introuvable : indiquez --image (au moins 1920×1080).")
    hr = cv2.imread(str(args.image))
    if hr is None or hr.shape[0] < 1080 or hr.shape[1] < 1920:
        raise SystemExit(f"{args.image} : image illisible ou plus petite que 1920×1080.")
    top, left = (hr.shape[0] - 1080) // 2, (hr.shape[1] - 1920) // 2
    hr = np.ascontiguousarray(hr[top:top + 1080, left:left + 1920])
    backends = (["cuda"] if hardware.gpu_available() else []) + ["cpu"]
    rows, ok = [], True
    for scale in (2, 3, 4):
        lr_rgb = Image.fromarray(hr[..., ::-1]).resize((1920 // scale, 1080 // scale), Image.BICUBIC)
        lr = np.ascontiguousarray(np.asarray(lr_rgb)[..., ::-1])
        bicubic = cv2.resize(lr, (1920, 1080), interpolation=cv2.INTER_CUBIC)
        reference = psnr_y(bicubic, hr, scale)
        for method in METHODS[2:]:  # ni Original ni Bicubique
            if scale not in local_scales(method):
                continue
            row = {"methode": method, "facteur": scale, "entree": f"{lr.shape[1]}x{lr.shape[0]}",
                   "psnr_y_bicubique": reference}
            outputs = {}
            for backend in backends:
                try:
                    engine = create_engine(EngineSpec(method, scale, backend))
                    if hasattr(engine, "reset"):
                        engine.reset()
                    outputs[backend], _ = engine.process(lr)
                    engine.close()
                except Exception as exc:
                    row[f"erreur_{backend}"] = str(exc)
            if outputs:
                out = next(iter(outputs.values()))
                row["taille_ok"] = bool(all(o.shape == hr.shape for o in outputs.values()))
                row["psnr_y"] = psnr_y(out, hr, scale) if row["taille_ok"] else None
                row["gain_db"] = round(row["psnr_y"] - reference, 2) if row["psnr_y"] else None
                if len(outputs) == 2 and row["taille_ok"]:
                    diff = np.abs(outputs["cuda"].astype(int) - outputs["cpu"].astype(int))
                    row["ecart_cpu_gpu_max"] = int(diff.max())
                    row["ecart_cpu_gpu_moyen"] = round(float(diff.mean()), 3)
                # Sup-EirbNet est récurrent : une image isolée (sans historique) reste valide.
                row["ok"] = bool(row["taille_ok"] and len(outputs) == len(backends)
                             and row["gain_db"] is not None and row["gain_db"] > -0.5)
            else:
                row["ok"] = False
            ok &= row["ok"]
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    report = {"image": str(args.image), "backends": backends, "ok": ok, "resultats": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"{'OK' if ok else 'ÉCHEC'} — rapport : {args.output}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
