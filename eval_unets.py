"""Compare tous les U-Net (v1, v2, fine-tunés) sur un même jeu de test.

Jeu de test attendu (comme DIV2K) :
    <root>/test/HR/0801.png ...
    <root>/test/LR_X2/0801x2.png ...   (idem LR_X3, LR_X4)

Modèles évalués (ceux dont le fichier est absent sont simplement ignorés) :
    U-Net v1 DIV2K            Existing_Models/UNet/checkpoints/x{s}/unet_x{s}_best.pt
    U-Net v1 Firewatch ancien Existing_Models/UNet/checkpoints/firewatch_x2/unet_x2_best.pt
    U-Net v1 Firewatch2       Existing_Models/UNet/checkpoints/firewatch2_x{s}/unet_x{s}_best.pt
    U-Net v2 L1 DIV2K         <v2-dir>/checkpoints_v2_l1/unet_x4_best.pt
    U-Net v2 perc DIV2K       <v2-dir>/checkpoints_v2_perc/unet_x4_best.pt
    U-Net v2 Firewatch2       <v2-dir>/checkpoints_firewatch2_x{s}/unet_x{s}_best.pt
Si Existing_Models/UNet/unet.py est absent (branche unet_optim), le code v1 est
repris de la branche main avec git.
On peut en ajouter avec --extra "nom:v1|v2:echelle:chemin".

Exemple (depuis la racine du projet) :
    python eval_unets.py --root Images_Firewatch2 --scales 2 3 4

Métriques : PSNR-Y et SSIM-Y, bords rognés de s pixels (mêmes formules
qu'Existing_Models/UNet/eval.py), temps d'inférence moyen par image.
"""

from __future__ import annotations

import argparse
import csv
import glob
import importlib.util
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parent
V1_DIR = ROOT / "Existing_Models" / "UNet"


# ---------------------------------------------------------------- métriques
def rgb2y(x):
    w = torch.tensor([65.481, 128.553, 24.966], device=x.device).view(1, 3, 1, 1) / 255.0
    return (x.clamp(0, 1) * w).sum(1, keepdim=True) + 16.0 / 255.0


def psnr(y1, y2):
    mse = (y1 - y2).pow(2).mean().item()
    return float("inf") if mse == 0 else 10 * math.log10(1.0 / mse)


def ssim(y1, y2):
    k = torch.arange(11, dtype=torch.float32, device=y1.device) - 5
    g = torch.exp(-k ** 2 / (2 * 1.5 ** 2))
    g = g / g.sum()
    win = (g[:, None] * g[None, :]).view(1, 1, 11, 11)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu1, mu2 = F.conv2d(y1, win), F.conv2d(y2, win)
    s11 = F.conv2d(y1 * y1, win) - mu1 ** 2
    s22 = F.conv2d(y2 * y2, win) - mu2 ** 2
    s12 = F.conv2d(y1 * y2, win) - mu1 * mu2
    m = ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1 ** 2 + mu2 ** 2 + c1) * (s11 + s22 + c2))
    return m.mean().item()


def metrics(sr, hr, shave):
    a, b = rgb2y(sr), rgb2y(hr)
    a, b = a[..., shave:-shave, shave:-shave], b[..., shave:-shave, shave:-shave]
    return psnr(a, b), ssim(a, b)


# ---------------------------------------------------------------- modèles
def import_unet(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.UNetSR


def v1_code(given: str | None) -> Path:
    """Code du U-Net v1 : Existing_Models/UNet/unet.py, sinon celui de la branche main (git)."""
    if given:
        return Path(given)
    local = V1_DIR / "unet.py"
    if local.is_file():
        return local
    for ref in ("main", "origin/main"):
        result = subprocess.run(["git", "-C", str(ROOT), "show", f"{ref}:Existing_Models/UNet/unet.py"],
                                capture_output=True, text=True)
        if result.returncode == 0:
            path = Path(tempfile.gettempdir()) / "sup_eirb_unet_v1.py"
            path.write_text(result.stdout)
            print(f"U-Net v1 : {local} absent, code repris de la branche {ref}")
            return path
    raise SystemExit(f"Code du U-Net v1 introuvable ({local}) : donnez-le avec --v1-code")


def default_models(v2_dir: Path, scales):
    ck = V1_DIR / "checkpoints"
    models = []
    for s in scales:
        models.append(("U-Net v1 DIV2K", "v1", s, ck / f"x{s}" / f"unet_x{s}_best.pt"))
        if s == 2:
            models.append(("U-Net v1 Firewatch ancien", "v1", 2,
                           ck / "firewatch_x2" / "unet_x2_best.pt"))
        models.append(("U-Net v1 Firewatch2", "v1", s, ck / f"firewatch2_x{s}" / f"unet_x{s}_best.pt"))
        if s == 4:
            models.append(("U-Net v2 L1 DIV2K", "v2", 4, v2_dir / "checkpoints_v2_l1" / "unet_x4_best.pt"))
            models.append(("U-Net v2 perc DIV2K", "v2", 4,
                           v2_dir / "checkpoints_v2_perc" / "unet_x4_best.pt"))
        models.append(("U-Net v2 Firewatch2", "v2", s,
                       v2_dir / f"checkpoints_firewatch2_x{s}" / f"unet_x{s}_best.pt"))
    return models


def find_v2_dir(given: str | None) -> Path | None:
    candidates = [Path(given)] if given else [ROOT / "ia_sem_serveur",
                                              ROOT.parent / "Sup-Eirb-unet_optim" / "ia_sem_serveur"]
    for candidate in candidates:
        if (candidate / "unet.py").is_file():
            return candidate.resolve()
    return Path(given).resolve() if given else None


# ---------------------------------------------------------------- évaluation
def load(path, device):
    a = np.array(Image.open(path).convert("RGB"))
    return torch.from_numpy(a).permute(2, 0, 1).float().unsqueeze(0).div(255.0).to(device)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default="Images_Firewatch2")
    ap.add_argument("--split", default="test")
    ap.add_argument("--scales", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--v1-code", default=None, help="fichier unet.py du U-Net v1")
    ap.add_argument("--v2-dir", default=None, help="dossier ia_sem_serveur de la branche unet_optim")
    ap.add_argument("--extra", action="append", default=[], help='"nom:v1|v2:echelle:chemin"')
    ap.add_argument("--limit", type=int, default=0, help="nombre max d'images (0 = toutes)")
    ap.add_argument("--csv", default="results/eval_unets.csv")
    ap.add_argument("--save-images", default=None, help="dossier où enregistrer les sorties")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = Path(args.root) / args.split
    hr_paths = sorted(glob.glob(str(data / "HR" / "*.png")))
    if args.limit:
        hr_paths = hr_paths[:args.limit]
    if not hr_paths:
        raise SystemExit(f"Aucune image dans {data / 'HR'}")

    v2_dir = find_v2_dir(args.v2_dir)
    models = default_models(v2_dir or Path("ia_sem_serveur_absent"), args.scales)
    for item in args.extra:
        name, arch, scale, path = item.split(":", 3)
        models.append((name, arch, int(scale), Path(path)))

    classes = {"v1": import_unet(v1_code(args.v1_code), "unet_v1")}
    if v2_dir and (v2_dir / "unet.py").is_file():
        classes["v2"] = import_unet(v2_dir / "unet.py", "unet_v2")

    name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Device : {name} | {len(hr_paths)} images de {data}\n")

    rows, summary = [], []
    for s in args.scales:
        lr_dir = data / f"LR_X{s}"
        if not lr_dir.is_dir():
            print(f"x{s} : {lr_dir} absent, ignoré\n")
            continue
        pairs = [(Path(p).stem, p, lr_dir / f"{Path(p).stem}x{s}.png") for p in hr_paths]
        missing = [str(lr) for _, _, lr in pairs if not lr.is_file()]
        if missing:
            raise SystemExit(f"x{s} : {len(missing)} images LR manquantes (ex. {missing[0]})")

        runners = [("Bicubique", lambda x, s=s: F.interpolate(x, scale_factor=s, mode="bicubic",
                                                                align_corners=False))]
        for label, arch, scale, path in models:
            if scale != s:
                continue
            if not Path(path).is_file():
                print(f"  (ignoré) {label} x{s} : {path} introuvable")
                continue
            if arch not in classes:
                print(f"  (ignoré) {label} : code {arch} introuvable (--v2-dir)")
                continue
            net = classes[arch](s, 32, 3).to(device)
            net.load_state_dict(torch.load(path, map_location=device))
            net.eval()
            runners.append((label, net))

        print(f"=== x{s} : {len(runners) - 1} modèle(s) + bicubique ===")
        x0 = load(pairs[0][2], device)
        for _, fn in runners:  # échauffement GPU
            fn(x0)
        for label, fn in runners:
            ps, ss, ts = [], [], []
            for stem, hr_path, lr_path in pairs:
                lr = load(lr_path, device)
                hr = load(hr_path, device)[..., :lr.shape[-2] * s, :lr.shape[-1] * s]
                sync(device)
                t0 = time.perf_counter()
                sr = fn(lr)
                sync(device)
                ms = (time.perf_counter() - t0) * 1000
                p, q = metrics(sr, hr, s)
                ps.append(p), ss.append(q), ts.append(ms)
                rows.append((s, label, stem, f"{p:.3f}", f"{q:.4f}", f"{ms:.2f}"))
                if args.save_images:
                    out = Path(args.save_images) / f"x{s}" / label.replace(" ", "_")
                    out.mkdir(parents=True, exist_ok=True)
                    img = sr[0].clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
                    Image.fromarray(img).save(out / f"{stem}.png")
            summary.append((s, label, float(np.mean(ps)), float(np.mean(ss)), float(np.median(ts))))
            print(f"  {label:<28} {np.mean(ps):6.2f} dB  SSIM {np.mean(ss):.4f}  "
                  f"{np.median(ts):7.2f} ms", flush=True)
        print()

    print("=" * 74)
    print(f"{'x':<3}{'Modèle':<30}{'PSNR-Y':>9}{'SSIM-Y':>9}{'Gain bic.':>11}{'ms/img':>10}")
    print("-" * 74)
    for s in args.scales:
        lines = [r for r in summary if r[0] == s]
        base = next((r[2] for r in lines if r[1] == "Bicubique"), None)
        for _, label, p, q, t in sorted(lines, key=lambda r: -r[2]):
            gain = f"{p - base:+.2f}" if base is not None else ""
            print(f"{s:<3}{label:<30}{p:>9.2f}{q:>9.4f}{gain:>11}{t:>10.2f}")
        if lines:
            print("-" * 74)

    Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
    with open(args.csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scale", "model", "image", "psnr_y", "ssim_y", "ms"])
        writer.writerows(rows)
    summary_csv = Path(args.csv).with_name(Path(args.csv).stem + "_resume.csv")
    with open(summary_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scale", "model", "psnr_y", "ssim_y", "ms_median"])
        writer.writerows([(s, l, f"{p:.3f}", f"{q:.4f}", f"{t:.2f}") for s, l, p, q, t in summary])
    print(f"Détail par image : {args.csv}\nRésumé : {summary_csv}")


if __name__ == "__main__":
    main()