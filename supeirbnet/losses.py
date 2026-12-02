"""Fonctions de perte et métriques (tenseurs RGB [0, 1], NCHW ou NTCHW).

    L = λ_c·Charbonnier(ŷ, y) + λ_g·Charbonnier(∇ŷ, ∇y) + λ_s·(1 − SSIM(ŷ, y))
        + λ_t·Charbonnier(ŷ_t − ŷ_{t−1}, y_t − y_{t−1}) + λ_h·Charbonnier_HUD(ŷ, y)

La perte temporelle compare les variations d'une image à la suivante plutôt que
les images alignées : elle pénalise le scintillement sans flot optique, et reste
correcte pour les clips synthétiques comme pour les vraies séquences.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

LUMA = torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)


def charbonnier(a, b, eps=1e-3, weight=None):
    error = torch.sqrt((a - b) ** 2 + eps * eps)
    if weight is None:
        return error.mean()
    return (error * weight).sum() / weight.sum().clamp_min(1.0) / a.shape[-3]


def luminance(x):
    return (x * LUMA.to(x)).sum(dim=-3, keepdim=True)


def sobel(x):
    kernel = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=x.device,
                          dtype=x.dtype) / 4
    weight = torch.stack([kernel, kernel.t()]).unsqueeze(1)
    y = luminance(x)
    return F.conv2d(F.pad(y, (1, 1, 1, 1), mode="replicate"), weight)


def gradient_loss(pred, target):
    return charbonnier(sobel(pred), sobel(target))


def _gaussian(window=11, sigma=1.5, device=None, dtype=None):
    coords = torch.arange(window, device=device, dtype=dtype) - window // 2
    g = torch.exp(-coords ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).view(1, 1, window, window)


def ssim(a, b, data_range=1.0):
    """SSIM (Wang et al., 2004) sur la luminance, fenêtre gaussienne 11×11, σ = 1,5."""
    a, b = luminance(a), luminance(b)
    w = _gaussian(device=a.device, dtype=a.dtype)
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    mu_a, mu_b = F.conv2d(a, w), F.conv2d(b, w)
    var_a = F.conv2d(a * a, w) - mu_a ** 2
    var_b = F.conv2d(b * b, w) - mu_b ** 2
    cov = F.conv2d(a * b, w) - mu_a * mu_b
    value = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2))
    return value.mean()


def temporal_loss(pred_clip, target_clip):
    """Charbonnier entre variations temporelles (B, T, C, H, W)."""
    if pred_clip.shape[1] < 2:
        return pred_clip.new_zeros(())
    return charbonnier(pred_clip[:, 1:] - pred_clip[:, :-1], target_clip[:, 1:] - target_clip[:, :-1])


class SRLoss(torch.nn.Module):
    def __init__(self, charbonnier=1.0, gradient=0.1, ssim=0.05, temporal=0.2, hud=0.5,
                 perceptual=0.0):
        super().__init__()
        self.weights = {"charbonnier": charbonnier, "gradient": gradient, "ssim": ssim,
                        "temporal": temporal, "hud": hud, "perceptual": perceptual}
        self.lpips = None
        if perceptual > 0:
            import lpips  # facultatif : n'est utilisé que si le poids est > 0
            self.lpips = lpips.LPIPS(net="alex").eval().requires_grad_(False)

    def forward(self, pred, target, hud=None):
        """pred, target : (B, T, 3, H, W) ; hud : (B, T, 1, H, W) dans [0, 1] ou None."""
        flat_p, flat_t = pred.flatten(0, 1), target.flatten(0, 1)
        terms = {"charbonnier": charbonnier(flat_p, flat_t)}
        if self.weights["gradient"]:
            terms["gradient"] = gradient_loss(flat_p, flat_t)
        if self.weights["ssim"]:
            terms["ssim"] = 1 - ssim(flat_p.float(), flat_t.float())
        if self.weights["temporal"] and pred.shape[1] > 1:
            terms["temporal"] = temporal_loss(pred, target)
        if self.weights["hud"] and hud is not None and hud.sum() > 0:
            mask = F.max_pool2d(hud.flatten(0, 1), 3, 1, 1)  # bord du HUD inclus
            terms["hud"] = charbonnier(flat_p, flat_t, weight=mask)
        if self.lpips is not None:
            self.lpips.to(flat_p.device)
            terms["perceptual"] = self.lpips(flat_p * 2 - 1, flat_t * 2 - 1).mean()
        total = sum(self.weights[k] * v for k, v in terms.items())
        return total, {k: float(v.detach()) for k, v in terms.items()}


# --------------------------------------------------------------------------
# Métriques d'évaluation (protocole classique : luminance Y BT.601, bord rogné)
# --------------------------------------------------------------------------

def y_channel(x):
    """Y en échelle [16, 235] / 255 comme dans les articles de super-résolution."""
    return (16 + 65.481 * x[:, 0:1] + 128.553 * x[:, 1:2] + 24.966 * x[:, 2:3]) / 255


def psnr_y(pred, target, border=0):
    a, b = y_channel(pred), y_channel(target)
    if border:
        a, b = a[..., border:-border, border:-border], b[..., border:-border, border:-border]
    mse = ((a - b) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-12)
    return (10 * torch.log10(1 / mse)).mean().item()


def ssim_y(pred, target, border=0):
    a, b = y_channel(pred), y_channel(target)
    if border:
        a, b = a[..., border:-border, border:-border], b[..., border:-border, border:-border]
    w = _gaussian(device=a.device, dtype=a.dtype)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_a, mu_b = F.conv2d(a, w), F.conv2d(b, w)
    var_a, var_b = F.conv2d(a * a, w) - mu_a ** 2, F.conv2d(b * b, w) - mu_b ** 2
    cov = F.conv2d(a * b, w) - mu_a * mu_b
    value = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2))
    return value.mean().item()


def gmsd(pred, target):
    """Gradient Magnitude Similarity Deviation (Xue et al., 2014) : qualité des contours, ↓."""
    def magnitude(x):
        g = sobel(x) * 4
        return torch.sqrt((g ** 2).sum(1, keepdim=True) + 1e-12)
    ma, mb = magnitude(pred), magnitude(target)
    c = 0.0026
    gms = (2 * ma * mb + c) / (ma ** 2 + mb ** 2 + c)
    return gms.flatten(1).std(dim=1).mean().item()


def flicker(pred_clip, target_clip):
    """Erreur de variation temporelle moyenne (×255) : instabilité / scintillement, ↓."""
    if pred_clip.shape[1] < 2:
        return math.nan
    dp = pred_clip[:, 1:] - pred_clip[:, :-1]
    dt = target_clip[:, 1:] - target_clip[:, :-1]
    return ((dp - dt).abs().mean() * 255).item()


def masked_psnr(pred, target, mask):
    """PSNR (RGB) restreint au masque HUD/texte."""
    weight = mask.expand_as(pred)
    if weight.sum() < 1:
        return math.nan
    mse = (((pred - target) ** 2) * weight).sum() / weight.sum()
    return (10 * torch.log10(1 / mse.clamp_min(1e-12))).item()
