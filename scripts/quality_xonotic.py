"""Qualité visuelle face au rendu natif, sur de vraies images de jeu (Xonotic).

    .venv/bin/python scripts/quality_xonotic.py --output artifacts/performance/quality_xonotic.json

La démo officielle the-big-keybench est rejouée plusieurs fois avec ``cl_capturevideo`` :
le moteur avance alors d'un pas de temps fixe par image enregistrée, si bien que les images
des différentes résolutions montrent les mêmes instants du jeu.  Chaque image basse
résolution (vraiment rendue par le jeu, pas réduite) est agrandie par chaque modèle puis
comparée à l'image native de même taille : PSNR-Y et SSIM-Y.  Un instant est aussi
exporté en vignettes côte à côte (docs/images) pour la présentation.

Nécessite l'écran (la fenêtre du jeu doit être visible pour être rendue).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from desktop.engines import EngineSpec, create_engine, local_scales

CONFIGS = [((640, 360), 2), ((960, 540), 2), ((640, 360), 3), ((480, 270), 4)]
METHODS = ("Bicubique", "U-Net", "U-Net v2", "SPAN", "EDSR")


def capture_demo(xonotic: Path, size: tuple[int, int], fps: float, workdir: Path) -> list[np.ndarray]:
    """Rejoue la démo à cette résolution et renvoie les images enregistrées (BGR)."""
    user = workdir / f"user_{size[0]}x{size[1]}"
    user.mkdir(parents=True, exist_ok=True)
    command = [str(xonotic / "xonotic-linux64-sdl"), "-userdir", str(user),
               "+vid_fullscreen", "0", "+vid_width", str(size[0]), "+vid_height", str(size[1]),
               "+vid_vsync", "0", "+volume", "0", "+cl_capturevideo_ogg", "0",
               "+cl_capturevideo_fps", str(fps), "+cl_capturevideo_realtime", "0",
               "-capturedemo", "demos/the-big-keybench"]  # rejoue, enregistre, quitte
    subprocess.run(command, cwd=xonotic, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                   timeout=900, check=False)
    videos = sorted(user.rglob("*.avi"))
    if not videos:
        raise RuntimeError(f"Aucune vidéo enregistrée à {size[0]}x{size[1]}")
    frames = []
    reader = cv2.VideoCapture(str(videos[-1]))
    while True:
        ok, frame = reader.read()
        if not ok:
            break
        if frame.shape[1] != size[0] or frame.shape[0] != size[1]:
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        frames.append(frame)
    reader.release()
    shutil.rmtree(user, ignore_errors=True)  # vidéo brute volumineuse : seules les images servent
    return frames


def y_channel(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)[..., 0].astype(np.float64)


def psnr(a, b) -> float:
    mse = float(np.mean((a - b) ** 2))
    return 99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)


def ssim(a, b) -> float:
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    blur = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)  # noqa: E731
    mu_a, mu_b = blur(a), blur(b)
    var_a, var_b, cov = blur(a * a) - mu_a ** 2, blur(b * b) - mu_b ** 2, blur(a * b) - mu_a * mu_b
    value = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2))
    return float(value.mean())


def align(low: list, native: list, window: int = 3) -> list[tuple[int, int]]:
    """Associe chaque image basse résolution à l'image native du même instant (±window)."""
    pairs = []
    for i, image in enumerate(low):
        best, best_j = None, None
        for j in range(max(0, i - window), min(len(native), i + window + 1)):
            reference = cv2.resize(native[j], (image.shape[1], image.shape[0]), interpolation=cv2.INTER_AREA)
            error = float(np.mean(np.abs(reference.astype(np.int16) - image)))
            if best is None or error < best:
                best, best_j = error, j
        if best_j is not None and best < 25:  # écarte chargements et changements de plan
            pairs.append((i, best_j))
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--xonotic", type=Path, default=Path(os.environ.get("XONOTIC_DIR",
                                                                           Path.home() / "Games/Xonotic")))
    parser.add_argument("--fps", type=float, default=0.5, help="images enregistrées par seconde de démo")
    parser.add_argument("--backend", default="cuda")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/performance/quality_xonotic.json")
    parser.add_argument("--figure", type=Path, default=ROOT / "docs/images/qualite_xonotic.png")
    args = parser.parse_args()
    sizes = sorted({(w * s, h * s) for (w, h), s in CONFIGS} | {size for size, _ in CONFIGS})
    with tempfile.TemporaryDirectory(dir=ROOT / "artifacts") as work:
        captured = {size: capture_demo(args.xonotic, size, args.fps, Path(work)) for size in sizes}
    for size, frames in captured.items():
        print(f"{size[0]}x{size[1]} : {len(frames)} images", flush=True)
    rows, figure_tiles = [], []
    for (width, height), scale in CONFIGS:
        target = (width * scale, height * scale)
        pairs = align(captured[(width, height)], captured[target])
        for method in METHODS:
            if scale not in local_scales(method):
                continue
            engine = create_engine(EngineSpec(method, scale, args.backend))
            scores_p, scores_s = [], []
            for k, (i, j) in enumerate(pairs):
                output, _ = engine.process(captured[(width, height)][i])
                native = captured[target][j]
                scores_p.append(psnr(y_channel(output), y_channel(native)))
                scores_s.append(ssim(y_channel(output), y_channel(native)))
                if (width, height, scale) == (480, 270, 4) and k == len(pairs) // 2:
                    figure_tiles.append((method, output, native))
            engine.close()
            row = {"entree": f"{width}x{height}", "facteur": scale, "sortie": f"{target[0]}x{target[1]}",
                   "methode": method, "images": len(pairs),
                   "psnr_y_moyen": round(float(np.mean(scores_p)), 2),
                   "ssim_y_moyen": round(float(np.mean(scores_s)), 4)}
            print(json.dumps(row, ensure_ascii=False), flush=True)
            rows.append(row)
    if figure_tiles:  # même zone 480x270 du centre : natif puis chaque méthode
        native = figure_tiles[0][2]
        y, x = native.shape[0] // 2 - 135, native.shape[1] // 2 - 240
        tiles = [("Natif 1920x1080", native)] + [(m, o) for m, o, _ in figure_tiles]
        crops = []
        for label, image in tiles:
            crop = image[y:y + 270, x:x + 480].copy()
            cv2.putText(crop, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(crop, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            crops.append(crop)
        while len(crops) % 3:
            crops.append(np.zeros_like(crops[0]))
        grid = np.vstack([np.hstack(crops[r:r + 3]) for r in range(0, len(crops), 3)])
        args.figure.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.figure), grid, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"jeu": "Xonotic 0.8.6, démo the-big-keybench",
                                       "images_par_seconde_de_demo": args.fps, "resultats": rows},
                                      indent=2, ensure_ascii=False))
    print(f"Rapport : {args.output}")


if __name__ == "__main__":
    main()
