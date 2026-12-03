"""Entraînement de Sup-EirbNet et des modèles de référence (un ou plusieurs GPU).

    # un GPU
    python -m supeirbnet.train --config configs/supeirbnet/tiny_x2.yaml
    # plusieurs GPU (DistributedDataParallel)
    torchrun --standalone --nproc_per_node=2 -m supeirbnet.train --config configs/...

Fonctionnalités : précision mixte (bf16 si disponible, sinon fp16 + GradScaler),
DDP, EMA des poids, checkpoints atomiques réguliers (``last.pt``) et meilleur
modèle (``best.pt``), reprise automatique, arrêt anticipé sur le PSNR de
validation, warmup + cosinus, journal CSV + TensorBoard, graines reproductibles.
Les clips sont déroulés image par image avec l'état récurrent (BPTT tronqué).
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import ConcatDataset, DataLoader, DistributedSampler
import yaml

from supeirbnet.data import Degradation, ImagePatches, PairedSequences, SyntheticClips, collect
from supeirbnet.losses import SRLoss, flicker, psnr_y, ssim_y
from supeirbnet.model import build_model

DEFAULTS = {
    "model": "supeirbnet-tiny", "scale": 2, "overrides": {},
    "data": {"image_roots": [], "pair_roots": [], "patch": 64, "frames": 5,
             "clip_fraction": 0.6, "repeat": 20, "val_patch": 128, "val_items": 64,
             "degradation": {}},
    "train": {"batch": 32, "workers": 8, "iterations": 200_000, "lr": 1e-3, "min_lr": 1e-5,
              "warmup": 2000, "weight_decay": 0.0, "grad_clip": 1.0, "ema": 0.999,
              "amp": "auto", "val_every": 2000, "ckpt_every": 1000, "patience": 15,
              "seed": 1234, "deterministic": False},
    "loss": {"charbonnier": 1.0, "gradient": 0.1, "ssim": 0.05, "temporal": 0.2, "hud": 0.5,
             "perceptual": 0.0},
    "output": "runs/supeirbnet-tiny-x2",
}


def merge(base, update):
    result = copy.deepcopy(base)
    for key, value in (update or {}).items():
        result[key] = merge(result[key], value) if isinstance(value, dict) and isinstance(
            result.get(key), dict) else value
    return result


def seed_everything(seed: int, deterministic: bool):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


def worker_init(worker_id):
    seed = torch.initial_seed() % 2**31
    random.seed(seed + worker_id)
    np.random.seed((seed + worker_id) % 2**32)


def build_datasets(cfg, split):
    data, scale = cfg["data"], cfg["scale"]
    images, sequences = collect(data, split)
    degradation = Degradation(scale, **data.get("degradation", {}))
    train = split == "train"
    patch = data["patch"] if train else data["val_patch"]
    parts = []
    if images:
        repeat = data["repeat"] if train else 1
        frames = data["frames"]
        if data["clip_fraction"] > 0 and frames > 1:
            parts.append(SyntheticClips(images, scale, patch, frames, degradation,
                                        repeat=max(1, round(repeat * data["clip_fraction"])),
                                        train=train, seed=cfg["train"]["seed"]))
        if data["clip_fraction"] < 1 or frames == 1:
            single = ImagePatches(images, scale, patch, degradation,
                                  repeat=max(1, round(repeat * (1 - data["clip_fraction"]))),
                                  train=train, seed=cfg["train"]["seed"])
            parts.append(_Repeat(single, frames) if frames > 1 else single)
    if sequences:
        parts.append(PairedSequences(sequences, scale, patch, data["frames"], train=train,
                                     seed=cfg["train"]["seed"]))
    if not parts:
        raise SystemExit(f"Aucune donnée pour l'ensemble « {split} » : vérifiez data.image_roots.")
    return ConcatDataset(parts)


class _Repeat(torch.utils.data.Dataset):
    """Image isolée répétée T fois (clip statique) pour mélanger dans un même lot."""

    def __init__(self, dataset, frames):
        self.dataset, self.frames = dataset, frames

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, item):
        sample = self.dataset[item]
        return {k: v.expand(self.frames, *v.shape[1:]).clone() for k, v in sample.items()}


def run_clip(model, lr):
    """Déroule le modèle sur un clip (B, T, 3, h, w) en propageant l'état récurrent."""
    outputs, previous, state = [], None, None
    for t in range(lr.shape[1]):
        x = lr[:, t]
        y, state = model(x, previous if previous is not None else x, state)
        outputs.append(y)
        previous = x
    return torch.stack(outputs, 1)


@torch.no_grad()
def validate(model, loader, device, scale):
    model.eval()
    psnrs, ssims, flickers = [], [], []
    for batch in loader:
        lr, hr = batch["lr"].to(device), batch["hr"].to(device)
        pred = run_clip(model, lr).float()
        flat_p, flat_t = pred.flatten(0, 1), hr.flatten(0, 1)
        psnrs.append(psnr_y(flat_p, flat_t, border=scale))
        ssims.append(ssim_y(flat_p, flat_t, border=scale))
        if pred.shape[1] > 1:
            flickers.append(flicker(pred, hr))
    model.train()
    return {"psnr": float(np.mean(psnrs)), "ssim": float(np.mean(ssims)),
            "flicker": float(np.mean(flickers)) if flickers else math.nan}


def _sync_done(distributed, device, done):
    """Le rang 0 décide (arrêt anticipé compris) ; tous les rangs s'arrêtent au même pas."""
    if not distributed:
        return done
    flag = torch.tensor([int(done)], device=device)
    dist.broadcast(flag, 0)
    return bool(flag.item())


def save_atomic(payload, path: Path):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", nargs="*", default=[], help="surcharges clé.sous_clé=valeur (YAML)")
    args = parser.parse_args()
    cfg = merge(DEFAULTS, yaml.safe_load(Path(args.config).read_text()))
    for item in args.set:
        key, value = item.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for parent in parents:
            node = node.setdefault(parent, {})
        node[leaf] = yaml.safe_load(value)

    distributed = "LOCAL_RANK" in os.environ
    if distributed:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        rank, world, local_rank = 0, 1, 0
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    main_process = rank == 0
    t = cfg["train"]
    seed_everything(t["seed"] + rank, t["deterministic"])
    output = Path(cfg["output"])
    if main_process:
        output.mkdir(parents=True, exist_ok=True)
        (output / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))

    model = build_model(cfg["model"], cfg["scale"], **cfg.get("overrides", {})).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=t["lr"], betas=(0.9, 0.99),
                                  weight_decay=t["weight_decay"])

    def lr_at(step):  # warmup linéaire puis décroissance cosinus
        if step < t["warmup"]:
            return t["lr"] * (step + 1) / t["warmup"]
        progress = (step - t["warmup"]) / max(1, t["iterations"] - t["warmup"])
        return t["min_lr"] + 0.5 * (t["lr"] - t["min_lr"]) * (1 + math.cos(math.pi * min(1.0, progress)))

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp = t["amp"] if t["amp"] != "auto" else ("bf16" if use_bf16 else ("fp16" if device.type == "cuda" else "off"))
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(amp)
    scaler = torch.amp.GradScaler("cuda", enabled=amp == "fp16")
    criterion = SRLoss(**cfg["loss"]).to(device)

    step, best, stale = 0, -math.inf, 0
    last = output / "last.pt"
    if last.is_file():  # reprise automatique après interruption
        state = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        step, best, stale = state["step"], state["best"], state["stale"]
        random.setstate(state["rng"]["python"])
        np.random.set_state(state["rng"]["numpy"])
        torch.set_rng_state(state["rng"]["torch"].cpu())
        if main_process:
            print(f"Reprise à l'itération {step} (meilleur PSNR {best:.3f} dB)", flush=True)

    net = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank]) if distributed else model
    train_set = build_datasets(cfg, "train")
    if main_process:  # informations lues par scripts/deepeirb/monitor.py
        (output / "run_info.json").write_text(json.dumps({
            "samples": len(train_set), "batch": t["batch"], "iterations": t["iterations"],
            "frames_per_sample": cfg["data"]["frames"], "model": cfg["model"],
            "scale": cfg["scale"], "parameters": sum(p.numel() for p in model.parameters()),
            # Versions exactes : comparaisons entre entraînements traçables.
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "amp": amp}))
    sampler = DistributedSampler(train_set, world, rank, shuffle=True, seed=t["seed"]) if distributed else None
    loader = DataLoader(train_set, batch_size=t["batch"] // world, shuffle=sampler is None,
                        sampler=sampler, num_workers=t["workers"], pin_memory=True,
                        drop_last=True, persistent_workers=t["workers"] > 0,
                        worker_init_fn=worker_init)
    val_loader = None
    if main_process:
        val_set = build_datasets(cfg, "val")
        indices = list(range(min(len(val_set), cfg["data"]["val_items"])))
        val_loader = DataLoader(torch.utils.data.Subset(val_set, indices), batch_size=4,
                                num_workers=min(4, t["workers"]))
        writer = None
        try:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(output / "tensorboard")
        except Exception:
            pass
        log_path = output / "metrics.csv"
        log_file = open(log_path, "a", newline="")
        log = csv.writer(log_file)
        if log_path.stat().st_size == 0:
            log.writerow(["step", "time", "lr", "loss", "terms", "val_psnr", "val_ssim",
                          "val_flicker", "images_per_s"])

    epoch = step // max(1, len(loader))
    started, seen, done = time.time(), 0, False
    model.train()
    while not done:
        if sampler is not None:
            sampler.set_epoch(epoch)
        for batch in loader:
            lr_value = lr_at(step)
            for group in optimizer.param_groups:
                group["lr"] = lr_value
            lr_in = batch["lr"].to(device, non_blocking=True)
            hr = batch["hr"].to(device, non_blocking=True)
            hud = batch["hud"].to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                pred = run_clip(net, lr_in)
            loss, terms = criterion(pred.float(), hr, hud)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            with torch.no_grad():
                decay = min(t["ema"], (1 + step) / (10 + step))
                for e, p in zip(ema.parameters(), model.parameters()):
                    e.lerp_(p.detach(), 1 - decay)
                for e, b in zip(ema.buffers(), model.buffers()):
                    e.copy_(b)
            step += 1
            seen += lr_in.shape[0] * lr_in.shape[1] * world
            if not main_process:
                done = _sync_done(distributed, device, step >= t["iterations"])
                if done:
                    break
                continue
            row = None
            if step % 100 == 0:
                rate = seen / (time.time() - started)
                print(f"it {step:7d} lr {lr_value:.2e} loss {loss.item():.4f} "
                      f"{json.dumps({k: round(v, 4) for k, v in terms.items()})} {rate:.0f} img/s",
                      flush=True)
                row = [step, round(time.time() - started, 1), lr_value, loss.item(), json.dumps(terms),
                       "", "", "", round(rate, 1)]
                if writer:
                    writer.add_scalar("train/loss", loss.item(), step)
                    for key, value in terms.items():
                        writer.add_scalar(f"train/{key}", value, step)
            if step % t["val_every"] == 0 or step >= t["iterations"]:
                metrics = validate(ema, val_loader, device, cfg["scale"])
                improved = metrics["psnr"] > best + 1e-4
                best, stale = (metrics["psnr"], 0) if improved else (best, stale + 1)
                print(f"validation it {step}: PSNR-Y {metrics['psnr']:.3f} dB, SSIM-Y "
                      f"{metrics['ssim']:.4f}, scintillement {metrics['flicker']:.3f}"
                      f"{' (meilleur)' if improved else ''}", flush=True)
                row = (row or [step, round(time.time() - started, 1), lr_value, loss.item(), "", "", "", "", ""])
                row[5:8] = [metrics["psnr"], metrics["ssim"], metrics["flicker"]]
                if writer:
                    for key, value in metrics.items():
                        writer.add_scalar(f"val/{key}", value, step)
                if improved:
                    save_atomic({"ema": ema.state_dict(), "model": model.state_dict(),
                                 "config": cfg, "step": step, "metrics": metrics}, output / "best.pt")
                if stale >= t["patience"]:
                    print(f"Arrêt anticipé : pas d'amélioration depuis {stale} validations.", flush=True)
                    done = True
            if row:
                log.writerow(row)
                log_file.flush()
            if step % t["ckpt_every"] == 0 or done or step >= t["iterations"]:
                save_atomic({"model": model.state_dict(), "ema": ema.state_dict(),
                             "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                             "step": step, "best": best, "stale": stale, "config": cfg,
                             "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                                     "torch": torch.get_rng_state()}}, last)
            done = _sync_done(distributed, device, done or step >= t["iterations"])
            if done:
                break
        epoch += 1
    if main_process:
        (output / "done.json").write_text(json.dumps({"step": step, "best_psnr": best}))
        log_file.close()
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
