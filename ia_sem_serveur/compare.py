"""
Figures de comparaison : bicubique / U-Net L1 / U-Net perceptuel / HR.

Prérequis : avoir lancé eval.py deux fois (un CSV par checkpoint).

Usage :
    python compare.py --root data/DIV2K \
        --ckpt_l1 checkpoints/unet_x4_best.pt --ckpt_perc checkpoints_perc/unet_x4_last.pt \
        --csv_l1 results_l1.csv --csv_perc results_perc.csv

Sorties (dans --out, par défaut figures/) :
    crops.png    crops côte à côte + cartes d'erreur |SR - HR|
    scatter.png  PSNR vs LPIPS, un point par image
    bars.png     moyennes PSNR / SSIM / LPIPS

Par défaut, les images des crops sont celles où LPIPS s'améliore le plus avec la
perceptual loss. C'est un choix favorable : à signaler dans le rapport, ou à
remplacer par --ids 0801 0823 0850 (images choisies à la main / au hasard).
"""
import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from eval import load
from unet import UNetSR


def read_csv(path):
    with open(path) as f:
        return {r["image"]: {k: float(v) for k, v in r.items() if k != "image"}
                for r in csv.DictReader(f)}


def load_model(ckpt, scale, base, depth, device):
    m = UNetSR(scale, base, depth).to(device)
    m.load_state_dict(torch.load(ckpt, map_location=device))
    return m.eval()


def best_window(a, b, size):
    """Fenêtre (y, x) où les deux sorties diffèrent le plus (là où la différence se voit)."""
    d = (a - b).abs().mean(1, keepdim=True)
    stride = max(size // 4, 1)
    score = F.avg_pool2d(d, size, stride=stride)
    y, x = divmod(score.flatten().argmax().item(), score.shape[-1])
    return y * stride, x * stride


def to_np(t):
    return t.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy()


@torch.no_grad()
def fig_crops(args, device, r_l1, r_perc):
    s = args.scale
    m_l1 = load_model(args.ckpt_l1, s, args.base, args.depth, device)
    m_pc = load_model(args.ckpt_perc, s, args.base, args.depth, device)

    if args.ids:
        ids = args.ids
    else:
        gain = {i: r_l1[i]["lpips_unet"] - r_perc[i]["lpips_unet"] for i in r_l1 if i in r_perc}
        ids = sorted(gain, key=gain.get, reverse=True)[:args.n]

    titles = ["Bicubique", "U-Net L1", "U-Net perceptuel", "HR (référence)"]
    fig, axes = plt.subplots(2 * len(ids), 4, figsize=(14, 7 * len(ids)))
    axes = axes.reshape(2 * len(ids), 4)

    for k, i in enumerate(ids):
        lr = load(os.path.join(args.root, "DIV2K_valid_LR_bicubic", f"X{s}", f"{i}x{s}.png"), device)
        hr = load(os.path.join(args.root, "DIV2K_valid_HR", f"{i}.png"), device)
        hr = hr[..., :lr.shape[-2] * s, :lr.shape[-1] * s]
        bic = F.interpolate(lr, scale_factor=s, mode="bicubic", align_corners=False)
        a, b = m_l1(lr), m_pc(lr)

        y, x = best_window(a, b, args.crop)
        c = args.crop
        crops = [t[..., y:y + c, x:x + c] for t in (bic, a, b, hr)]
        errs = [(t - crops[3]).abs().mean(1).squeeze(0).cpu() for t in crops[:3]]
        vmax = max(e.max().item() for e in errs)

        for j in range(4):
            ax = axes[2 * k, j]
            ax.imshow(to_np(crops[j]))
            ax.set_title(f"{titles[j]}" + (f"  (img {i})" if j == 0 else ""), fontsize=11)
            ax.axis("off")
            ax = axes[2 * k + 1, j]
            if j < 3:
                ax.imshow(errs[j].numpy(), cmap="magma", vmin=0, vmax=vmax)
                ax.set_title("erreur |SR − HR|", fontsize=9)
            ax.axis("off")

    fig.tight_layout()
    path = os.path.join(args.out, "crops.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print("->", path, "| images :", ", ".join(ids))


def fig_scatter(args, r_l1, r_perc):
    common = [i for i in r_l1 if i in r_perc]
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.scatter([r_l1[i]["psnr_bic"] for i in common], [r_l1[i]["lpips_bic"] for i in common],
               c="gray", label="Bicubique", alpha=0.7)
    ax.scatter([r_l1[i]["psnr_unet"] for i in common], [r_l1[i]["lpips_unet"] for i in common],
               c="tab:blue", label="U-Net L1", alpha=0.7)
    ax.scatter([r_perc[i]["psnr_unet"] for i in common], [r_perc[i]["lpips_unet"] for i in common],
               c="tab:red", label="U-Net perceptuel", alpha=0.7)
    ax.set_xlabel("PSNR-Y (dB)  →  mieux")
    ax.set_ylabel("LPIPS  ↓  mieux")
    ax.set_title("Fidélité pixel vs qualité perçue (1 point = 1 image)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = os.path.join(args.out, "scatter.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print("->", path)


def fig_bars(args, r_l1, r_perc):
    common = [i for i in r_l1 if i in r_perc]

    def mean(rows, key):
        return sum(rows[i][key] for i in common) / len(common)

    methods = ["Bicubique", "U-Net L1", "U-Net perceptuel"]
    colors = ["gray", "tab:blue", "tab:red"]
    panels = [("PSNR-Y (dB) ↑", "psnr"), ("SSIM-Y ↑", "ssim"), ("LPIPS ↓", "lpips")]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (title, key) in zip(axes, panels):
        vals = [mean(r_l1, f"{key}_bic"), mean(r_l1, f"{key}_unet"), mean(r_perc, f"{key}_unet")]
        bars = ax.bar(methods, vals, color=colors)
        ax.set_title(title)
        ax.bar_label(bars, fmt="%.3f" if key != "psnr" else "%.2f", fontsize=9)
        ax.tick_params(axis="x", labelrotation=20)
        lo, hi = min(vals), max(vals)
        ax.set_ylim(lo - (hi - lo) * 0.6 - 1e-6, hi + (hi - lo) * 0.3 + 1e-6)  # axe zoomé
    fig.suptitle(f"Moyennes sur {len(common)} images (axes zoomés)")
    fig.tight_layout()
    path = os.path.join(args.out, "bars.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print("->", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--ckpt_l1", required=True)
    ap.add_argument("--ckpt_perc", required=True)
    ap.add_argument("--csv_l1", default="results_l1.csv")
    ap.add_argument("--csv_perc", default="results_perc.csv")
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--crop", type=int, default=160, help="taille du crop (pixels HR)")
    ap.add_argument("--n", type=int, default=3, help="nb d'images pour les crops")
    ap.add_argument("--ids", nargs="*", default=None, help="images à montrer (ex. 0801 0823)")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    r_l1, r_perc = read_csv(args.csv_l1), read_csv(args.csv_perc)

    fig_scatter(args, r_l1, r_perc)
    fig_bars(args, r_l1, r_perc)
    fig_crops(args, device, r_l1, r_perc)


if __name__ == "__main__":
    main()