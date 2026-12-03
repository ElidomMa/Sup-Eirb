"""Évaluation comparative : mêmes images, mêmes dégradations, mêmes métriques.

    python -m supeirbnet.evaluate --test-roots datasets/DIV2K_split/test \
        --models bicubic,espcn-official,U-Net,SPAN,ckpt:runs/tiny-x2/best.pt \
        --scale 2 --output results/eval_x2.json

Pour chaque image de test, la référence HR est recadrée au centre à la taille
cible demandée (ex. 1280×720) ; l'entrée LR est obtenue par une dégradation
fixe (``bicubic`` : protocole classique ; ``point`` : rendu de jeu crénelé).
Les clips de test (caméra en mouvement + HUD statique, graine fixe) mesurent le
scintillement et la fidélité du HUD.  Métriques : PSNR-Y, SSIM-Y (bord rogné de
s pixels), LPIPS-Alex (si le paquet ``lpips`` est installé), GMSD (contours),
PSNR du HUD, scintillement.  La latence se mesure à part (scripts/profile_models.py).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from supeirbnet.data import Degradation, SyntheticClips, list_images, to_tensor
from supeirbnet.losses import flicker, gmsd, masked_psnr, psnr_y, ssim_y
from supeirbnet.model import build_model

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class Bicubic(torch.nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, x, previous=None, state=None):
        return F.interpolate(x, scale_factor=self.scale, mode="bicubic",
                             align_corners=False).clamp(0, 1), state


class TeamModel(torch.nn.Module):
    """U-Net, SPAN, EDSR de l'équipe (poids existants, chargés par super_resolution)."""

    def __init__(self, name, scale):
        super().__init__()
        from super_resolution import create_processor
        self.net = create_processor(name, scale, device="cpu", precision="fp32").model

    def forward(self, x, previous=None, state=None):
        return self.net(x).clamp(0, 1), state


class OfficialESPCN(torch.nn.Module):
    """ESPCN x2 préentraîné (TF-ESPCN) via ONNX Runtime : luminance seule, chroma bilinéaire."""

    def __init__(self, scale):
        super().__init__()
        if scale != 2:
            raise ValueError("ESPCN officiel : x2 uniquement")
        import onnxruntime as ort
        self.session = ort.InferenceSession(str(ROOT / "models/espcn/ESPCN_x2.onnx"),
                                            providers=["CPUExecutionProvider"])

    def forward(self, x, previous=None, state=None):
        outputs = []
        for image in x:
            bgr = (image.permute(1, 2, 0).cpu().numpy()[:, :, ::-1] * 255).round().astype(np.uint8)
            ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
            y = self.session.run(None, {self.session.get_inputs()[0].name:
                                        (ycc[:, :, 0:1].astype(np.float32) / 255)[None]})[0]
            y = cv2.convertScaleAbs(np.maximum(y[0, 0], 0), alpha=255.0)  # pas de valeur absolue
            h, w = bgr.shape[:2]
            chroma = cv2.resize(ycc[:, :, 1:], (w * 2, h * 2), interpolation=cv2.INTER_LINEAR)
            out = cv2.cvtColor(np.dstack((y, chroma)), cv2.COLOR_YCrCb2BGR)
            outputs.append(to_tensor(out))
        return torch.stack(outputs).to(x.device), state


def load_model(spec: str, scale: int, device):
    if spec == "bicubic":
        model = Bicubic(scale)
    elif spec == "espcn-official":
        model = OfficialESPCN(scale)
    elif spec in ("U-Net", "SPAN", "EDSR"):
        model = TeamModel(spec, scale)
    elif spec.startswith("ckpt:"):
        state = torch.load(spec[5:], map_location="cpu", weights_only=False)
        cfg = state["config"]
        model = build_model(cfg["model"], cfg["scale"], **cfg.get("overrides", {}))
        model.load_state_dict(state.get("ema") or state["model"])
        if hasattr(model, "reparameterize"):
            model.reparameterize()
    else:
        model = build_model(spec, scale)  # poids aléatoires : test de la mécanique uniquement
    return model.eval().to(device)


def center_crop(image, width, height):
    h, w = image.shape[:2]
    if h < height or w < width:
        ratio = max(width / w, height / h)
        image = cv2.resize(image, (math.ceil(w * ratio), math.ceil(h * ratio)),
                           interpolation=cv2.INTER_CUBIC)
        h, w = image.shape[:2]
    y, x = (h - height) // 2, (w - width) // 2
    return image[y:y + height, x:x + width]


@torch.no_grad()
def evaluate(model, files, scale, size, degradation_name, device, lpips_model=None,
             clips=8, frames=6):
    width, height = size
    degradation = Degradation(scale)
    params = {"blur": 0.0, "method": degradation_name, "phase": (0, 0), "jpeg": 0,
              "noise": 0.0, "seed": 0}
    rows = {"psnr": [], "ssim": [], "lpips": [], "gmsd": []}
    for path in files:
        hr = center_crop(cv2.imread(str(path)), width, height)
        hr = hr[:height // scale * scale, :width // scale * scale]  # ×3 : 640, 1280 non divisibles
        lr = degradation.apply(hr, params)
        x = to_tensor(lr).unsqueeze(0).to(device)
        target = to_tensor(hr).unsqueeze(0).to(device)
        pred, _ = model(x)
        pred = pred[..., :target.shape[-2], :target.shape[-1]].float()
        rows["psnr"].append(psnr_y(pred, target, border=scale))
        rows["ssim"].append(ssim_y(pred, target, border=scale))
        rows["gmsd"].append(gmsd(pred, target))
        if lpips_model is not None:
            rows["lpips"].append(lpips_model(pred * 2 - 1, target * 2 - 1).item())
    result = {k: float(np.mean(v)) for k, v in rows.items() if v}
    # Clips de test reproductibles : scintillement et HUD.
    clip_set = SyntheticClips(files, scale, min(width, height) // scale // 2 * 1, frames,
                              Degradation(scale, p_blur=0, p_jpeg=0, p_noise=0,
                                          downsample={degradation_name: 1.0}),
                              p_cut=0.0, p_hud=1.0, train=False, seed=7)
    flickers, huds = [], []
    for index in range(min(clips, len(clip_set))):
        sample = clip_set[index]
        lr, hr, hud = (sample[k].unsqueeze(0).to(device) for k in ("lr", "hr", "hud"))
        outputs, previous, state = [], None, None
        for t in range(lr.shape[1]):
            y, state = model(lr[:, t], previous if previous is not None else lr[:, t], state)
            outputs.append(y.float())
            previous = lr[:, t]
        pred = torch.stack(outputs, 1)
        flickers.append(flicker(pred, hr))
        huds.append(masked_psnr(pred.flatten(0, 1), hr.flatten(0, 1),
                                F.max_pool2d(hud.flatten(0, 1), 3, 1, 1)))
    result["flicker"] = float(np.nanmean(flickers))
    result["hud_psnr"] = float(np.nanmean(huds))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test-roots", nargs="+", required=True)
    parser.add_argument("--models", required=True)
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--sizes", default="640x360,1280x720,1920x1080",
                        help="résolutions HR cibles (LR = HR / facteur)")
    parser.add_argument("--degradations", default="bicubic,point")
    parser.add_argument("--limit", type=int, default=0, help="nombre max d'images (0 = toutes)")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    files = [p for root in args.test_roots for p in list_images(root)]
    if args.limit:
        files = files[:args.limit]
    lpips_model = None
    try:
        import lpips
        lpips_model = lpips.LPIPS(net="alex", verbose=False).eval().to(device)
    except Exception:
        print("LPIPS indisponible (paquet lpips non installé) : métrique ignorée.")
    report = {"files": len(files), "scale": args.scale, "results": []}
    for spec in args.models.split(","):
        try:
            model = load_model(spec, args.scale, device)
        except Exception as exc:
            print(f"{spec} ignoré : {exc}")
            continue
        for size in args.sizes.split(","):
            hr_size = tuple(map(int, size.split("x")))
            for degradation in args.degradations.split(","):
                try:
                    metrics = evaluate(model, files, args.scale, hr_size, degradation, device,
                                       lpips_model)
                except torch.OutOfMemoryError:
                    metrics = {"error": "mémoire GPU insuffisante"}
                    torch.cuda.empty_cache()
                row = {"model": spec, "hr": list(hr_size), "degradation": degradation, **metrics}
                report["results"].append(row)
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                  for k, v in row.items()}), flush=True)
        del model
        torch.cuda.empty_cache()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    random.seed(0)
    main()
