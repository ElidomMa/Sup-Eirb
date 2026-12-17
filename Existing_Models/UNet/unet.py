"""
U-Net pour la super-résolution sur DIV2K (PyTorch).

Arborescence attendue dans --root :
    train/HR/0001.png ...
    train/LR_X4/0001x4.png ...
    test/HR/0801.png ...
    test/LR_X4/0801x4.png ...

Exemples :
    python unet.py --root Images --scale 4
    python unet.py --root Images --scale 4 --bench   # temps par image seulement
"""
import argparse
import glob
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1), nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        return self.body(x)


class UNetSRv1(nn.Module):
    """U-Net v1 retained for checkpoints trained with ConvTranspose2d."""

    def __init__(self, scale=4, base=32, depth=3):
        super().__init__()
        self.scale, self.depth = scale, depth
        chs = [base * 2 ** i for i in range(depth + 1)]

        self.head = nn.Conv2d(3, chs[0], 3, padding=1)
        self.enc = nn.ModuleList([ConvBlock(chs[i], chs[i]) for i in range(depth)])
        self.down = nn.ModuleList([nn.Conv2d(chs[i], chs[i + 1], 4, stride=2, padding=1)
                                   for i in range(depth)])
        self.mid = ConvBlock(chs[depth], chs[depth])
        self.up = nn.ModuleList([nn.ConvTranspose2d(chs[i + 1], chs[i], 2, stride=2)
                                 for i in reversed(range(depth))])
        self.dec = nn.ModuleList([ConvBlock(2 * chs[i], chs[i]) for i in reversed(range(depth))])
        self.tail = nn.Sequential(
            nn.Conv2d(chs[0], 3 * scale ** 2, 3, padding=1),
            nn.PixelShuffle(scale),
        )

    def forward(self, x):
        height, width = x.shape[-2:]
        multiple = 2 ** self.depth
        pad_h = (multiple - height % multiple) % multiple
        pad_w = (multiple - width % multiple) % multiple
        padded = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect") if (pad_h or pad_w) else x

        features = self.head(padded)
        skips = []
        for enc, down in zip(self.enc, self.down):
            features = enc(features)
            skips.append(features)
            features = down(features)
        features = self.mid(features)
        for up, dec in zip(self.up, self.dec):
            features = up(features)
            features = dec(torch.cat([features, skips.pop()], dim=1))

        residual = self.tail(features)[..., :height * self.scale, :width * self.scale]
        base = F.interpolate(x, scale_factor=self.scale, mode="bicubic", align_corners=False)
        return base + residual


# ----------------------------------------------------------------------------
# Données
# ----------------------------------------------------------------------------
class DIV2K(Dataset):
    def __init__(self, root, split, scale, patch=64, repeat=1, n_max=None):
        data_dir = os.path.join(root, split)
        if not os.path.isdir(data_dir):
            data_dir = os.path.join(root, split.capitalize())
        hr_dir = os.path.join(data_dir, "HR")
        lr_dir = os.path.join(data_dir, f"LR_X{scale}")
        hr_paths = sorted(glob.glob(os.path.join(hr_dir, "*.png")))[:n_max]
        lr_paths = [os.path.join(lr_dir, os.path.basename(p)[:-4] + f"x{scale}.png")
                    for p in hr_paths]
        assert hr_paths, f"Aucune image trouvée dans {hr_dir}"

        def preload_shared(paths):
            imgs, shapes = [], []
            for path in paths:
                with Image.open(path) as im:
                    arr = np.array(im.convert("RGB"))
                shapes.append(arr.shape)
                imgs.append(torch.from_numpy(arr).reshape(-1))
            buf = torch.cat(imgs).share_memory_()
            views, pos = [], 0
            for shape in shapes:
                n = math.prod(shape)
                views.append(buf[pos:pos + n].view(shape))
                pos += n
            return views

        print(f"Préchargement {split} ({len(hr_paths)} images) en RAM...", flush=True)
        self.hr = preload_shared(hr_paths)
        self.lr = preload_shared(lr_paths)
        self.scale, self.patch, self.repeat = scale, patch, repeat
        self.train = split == "train"

    def __len__(self):
        return len(self.hr) * self.repeat

    def __getitem__(self, i):
        i %= len(self.hr)
        s = self.scale
        hr, lr = self.hr[i].numpy(), self.lr[i].numpy()
        h, w = lr.shape[:2]

        if self.train:
            p = self.patch
            y, x = random.randint(0, h - p), random.randint(0, w - p)
            lr = lr[y:y + p, x:x + p]
            hr = hr[y * s:(y + p) * s, x * s:(x + p) * s]
            # augmentations : flips + rotation 90°
            if random.random() < 0.5:
                lr, hr = lr[:, ::-1], hr[:, ::-1]
            if random.random() < 0.5:
                lr, hr = lr[::-1], hr[::-1]
            if random.random() < 0.5:
                lr, hr = lr.transpose(1, 0, 2), hr.transpose(1, 0, 2)
        else:
            hr = hr[:h * s, :w * s]  # aligne HR sur la taille LR × scale

        def to_t(a):
            return torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).float() / 255.0

        return to_t(lr), to_t(hr)


# ----------------------------------------------------------------------------
# Modèle
# ----------------------------------------------------------------------------
class ResBlock(nn.Module):
    # Pas de BatchNorm : en SR elle dégrade les résultats (cf. EDSR)
    def __init__(self, cin, cout):
        super().__init__()
        self.proj = nn.Identity() if cin == cout else nn.Conv2d(cin, cout, 1)
        self.body = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1),
        )

    def forward(self, x):
        return self.proj(x) + self.body(x)


class UNetSR(nn.Module):
    """
    U-Net qui travaille en basse résolution (moins cher), puis upsampling par
    PixelShuffle. Le réseau prédit un résidu ajouté à l'upsampling bicubique.
    """

    def __init__(self, scale=4, base=32, depth=3):
        super().__init__()
        self.scale, self.depth = scale, depth
        chs = [base * 2 ** i for i in range(depth + 1)]

        self.head = nn.Conv2d(3, chs[0], 3, padding=1)
        self.enc = nn.ModuleList([ResBlock(chs[i], chs[i]) for i in range(depth)])
        self.down = nn.ModuleList([nn.Conv2d(chs[i], chs[i + 1], 4, stride=2, padding=1)
                                   for i in range(depth)])
        self.mid = ResBlock(chs[depth], chs[depth])
        self.up = nn.ModuleList([
            nn.Sequential(nn.Conv2d(chs[i + 1], chs[i] * 4, 1), nn.PixelShuffle(2))
            for i in reversed(range(depth))
        ])
        self.dec = nn.ModuleList([ResBlock(2 * chs[i], chs[i]) for i in reversed(range(depth))])
        self.tail = nn.Sequential(
            nn.Conv2d(chs[0], 3 * scale ** 2, 3, padding=1),
            nn.PixelShuffle(scale),
        )

    def forward(self, x):
        H, W = x.shape[-2:]
        m = 2 ** self.depth
        ph, pw = (m - H % m) % m, (m - W % m) % m
        xp = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x

        f = self.head(xp)
        skips = []
        for enc, down in zip(self.enc, self.down):
            f = enc(f)
            skips.append(f)
            f = down(f)
        f = self.mid(f)
        for up, dec in zip(self.up, self.dec):
            f = up(f)
            f = dec(torch.cat([f, skips.pop()], dim=1))

        res = self.tail(f)[..., :H * self.scale, :W * self.scale]
        base = F.interpolate(x, scale_factor=self.scale, mode="bicubic", align_corners=False)
        return base + res


def unwrap_unet_state(state):
    if isinstance(state, dict) and isinstance(state.get("params"), dict):
        state = state["params"]
    if not isinstance(state, dict):
        raise TypeError("Le checkpoint U-Net doit contenir un dictionnaire de paramètres.")
    return state


def unet_class_from_state(state):
    keys = unwrap_unet_state(state)
    if "up.0.0.weight" in keys:
        return UNetSR
    if "up.0.weight" in keys:
        return UNetSRv1
    raise ValueError("Architecture U-Net inconnue dans le checkpoint.")


class VGGPerceptual(nn.Module):
    """Distance L1 entre les features VGG19 à conv5_4, avant ReLU."""

    def __init__(self, layer=35):
        super().__init__()
        from torchvision.models import VGG19_Weights, vgg19

        vgg = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features[:layer].eval()
        for p in vgg.parameters():
            p.requires_grad = False
        self.vgg = vgg
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, sr, hr):
        sr_norm = (sr - self.mean) / self.std
        with torch.no_grad():
            hr_norm = (hr - self.mean) / self.std
            hr_feat = self.vgg(hr_norm)
        sr_feat = self.vgg(sr_norm)
        return F.l1_loss(sr_feat.float(), hr_feat.float())


# ----------------------------------------------------------------------------
# Pertes / métriques / benchmark
# ----------------------------------------------------------------------------
def charbonnier_loss(sr, hr, eps=1e-3):
    """Variante lisse de la L1 (calculée en FP32 pour éviter tout underflow sous AMP)."""
    diff = sr.float() - hr.float()
    return torch.sqrt(diff * diff + eps * eps).mean()


def psnr_y(sr, hr, shave):
    """PSNR sur le canal Y (convention standard des papiers SR), bords rognés de `shave` px."""
    w = torch.tensor([65.481, 128.553, 24.966], device=sr.device).view(1, 3, 1, 1) / 255.0
    diff = ((sr.clamp(0, 1) - hr) * w).sum(1)
    if shave > 0:
        diff = diff[..., shave:-shave, shave:-shave]
    mse = diff.pow(2).mean().item()
    return 10 * math.log10(1.0 / mse)


@torch.no_grad()
def evaluate(model, loader, scale, device, perc=None, perc_w=0.0):
    model.eval()
    use_amp = device.type == "cuda"
    s_model, s_bic, s_loss = [], [], []
    for lr, hr in loader:
        lr, hr = lr.to(device), hr.to(device)
        bic = F.interpolate(lr, scale_factor=scale, mode="bicubic", align_corners=False)
        sr = model(lr)
        if perc is not None:
            with torch.autocast(device.type, enabled=use_amp):
                val_l = charbonnier_loss(sr, hr) + perc_w * perc(sr, hr)
            s_loss.append(val_l.item())
        s_model.append(psnr_y(sr, hr, scale))
        s_bic.append(psnr_y(bic, hr, scale))
    model.train()
    n = len(s_model)
    print(f"     (bicubique : {sum(s_bic)/n:.2f} dB)")
    mean_loss = (sum(s_loss) / len(s_loss)) if s_loss else None
    return sum(s_model) / n, mean_loss


@torch.no_grad()
def benchmark(model, scale, device, out_h=1080, out_w=1920, n=50):
    """Temps moyen pour produire une image 1080p (entrée = 1080p / scale)."""
    model.eval()
    x = torch.rand(1, 3, out_h // scale, out_w // scale, device=device)
    for _ in range(10):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / n * 1000
    model.train()
    return ms


# ----------------------------------------------------------------------------
# Entraînement
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--patch", type=int, default=64, help="taille du patch LR")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--iters", type=int, default=100_000)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--val_every", type=int, default=2000)
    ap.add_argument("--n_val", type=int, default=10, help="nb d'images de validation")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--perc", type=float, default=0.0, help="poids de la perceptual loss (0 = désactivée)")
    ap.add_argument("--init", default=None, help="checkpoint de départ (fine-tuning)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNetSR(args.scale, args.base, args.depth).to(device)
    if args.init:
        state = torch.load(args.init, map_location=device, weights_only=True)
        model.load_state_dict(unwrap_unet_state(state), strict=True)
    perc = VGGPerceptual().to(device) if args.perc > 0 else None
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Paramètres : {n_params / 1e6:.2f} M | device : {device}")

    if args.bench:
        print(f"Temps pour une sortie 1080p : {benchmark(model, args.scale, device):.1f} ms")
        return

    train_set = DIV2K(args.root, "train", args.scale, args.patch, repeat=20)
    val_set = DIV2K(args.root, "test", args.scale, n_max=args.n_val)
    train_loader = DataLoader(train_set, args.batch, shuffle=True, num_workers=args.workers,
                              pin_memory=True, drop_last=True, persistent_workers=args.workers > 0)
    val_loader = DataLoader(val_set, 1, num_workers=2)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.iters, eta_min=1e-6)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    os.makedirs(args.out, exist_ok=True)

    it, best_psnr, best_loss, running = 0, 0.0, float("inf"), 0.0
    while it < args.iters:
        for lr_img, hr_img in train_loader:
            lr_img, hr_img = lr_img.to(device, non_blocking=True), hr_img.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=use_amp):
                sr = model(lr_img)
                loss = charbonnier_loss(sr, hr_img)
                if perc is not None:
                    loss = loss + args.perc * perc(sr, hr_img)
            opt.zero_grad(set_to_none=True)
            prev_scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if (not use_amp or scaler.get_scale() >= prev_scale) and sched.last_epoch < args.iters:
                sched.step()
            running += loss.item()
            it += 1

            if it % 100 == 0:
                loss_name = "Loss" if perc is not None else "Charb"
                print(f"[{it}/{args.iters}] {loss_name} {running / 100:.4f}  lr {sched.get_last_lr()[0]:.2e}")
                running = 0.0

            if it % args.val_every == 0 or it == args.iters:
                psnr, val_loss = evaluate(model, val_loader, args.scale, device, perc, args.perc)
                is_best_psnr = psnr > best_psnr
                if is_best_psnr:
                    best_psnr = psnr
                if perc is not None:
                    print(f"  -> PSNR-Y validation : {psnr:.2f} dB | Loss val : {val_loss:.4f}")
                    if val_loss < best_loss:
                        best_loss = val_loss
                        torch.save(model.state_dict(), os.path.join(args.out, f"unet_x{args.scale}_best.pt"))
                else:
                    print(f"  -> PSNR-Y validation : {psnr:.2f} dB")
                    if is_best_psnr:
                        torch.save(model.state_dict(), os.path.join(args.out, f"unet_x{args.scale}_best.pt"))

            if it >= args.iters:
                break

    torch.save(model.state_dict(), os.path.join(args.out, f"unet_x{args.scale}_last.pt"))
    if perc is not None:
        print(f"Meilleure Loss val : {best_loss:.4f} (Meilleur PSNR-Y observé : {best_psnr:.2f} dB)")
    else:
        print(f"Meilleur PSNR-Y : {best_psnr:.2f} dB")
    print(f"Temps pour une sortie 1080p : {benchmark(model, args.scale, device):.1f} ms")


if __name__ == "__main__":
    main()



