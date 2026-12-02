"""Paramètres, MACs/FLOPs et latence mesurée (synchronisation CUDA correcte)."""

from __future__ import annotations

import statistics
import time

import torch
import torch.nn as nn

RESOLUTIONS = [(320, 180), (640, 360), (960, 540), (1280, 720), (1920, 1080)]


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def count_macs(model: nn.Module, height: int, width: int) -> int:
    """MACs des convolutions (dominantes) pour une image H×W, mesurés par hooks.

    Les opérations élémentaires (softmax, sigmoïdes, produits par les masques,
    interpolation bilinéaire) ne sont pas comptées : elles sont limitées par la
    bande passante mémoire, pas par le calcul, et sont visibles dans la latence.
    """
    total = [0]

    def hook(module, inputs, output):
        if isinstance(module, nn.ConvTranspose2d):
            elements = inputs[0].numel() // inputs[0].shape[1]
            per = module.out_channels // module.groups * module.kernel_size[0] * module.kernel_size[1]
            total[0] += elements * inputs[0].shape[1] * per
        else:
            per = module.in_channels // module.groups * module.kernel_size[0] * module.kernel_size[1]
            total[0] += output.numel() * per

    handles = [m.register_forward_hook(hook) for m in model.modules()
               if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d))]
    device = next(model.parameters()).device
    model(torch.zeros(1, 3, height, width, device=device))
    for handle in handles:
        handle.remove()
    return total[0]


@torch.inference_mode()
def measure_latency(model: nn.Module, height: int, width: int, *, dtype=torch.float32,
                    warmup: int = 5, runs: int = 30, recurrent: bool = True) -> dict:
    """Latence GPU de bout en bout du réseau (entrée déjà sur le GPU), mémoire de pointe."""
    device = next(model.parameters()).device
    x = torch.rand(1, 3, height, width, device=device, dtype=dtype)
    previous, state = x, None
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    base = torch.cuda.memory_allocated(device)
    for _ in range(warmup):
        y, state = model(x, previous, state if recurrent else None)
    torch.cuda.synchronize(device)
    samples = []
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    for _ in range(runs):
        start_event.record()
        y, state = model(x, previous, state if recurrent else None)
        end_event.record()
        torch.cuda.synchronize(device)
        samples.append(start_event.elapsed_time(end_event))
    samples.sort()
    return {"mean_ms": statistics.fmean(samples), "median_ms": statistics.median(samples),
            "p95_ms": samples[int(0.95 * (len(samples) - 1))],
            "fps": 1000 / statistics.median(samples),
            "peak_mib": (torch.cuda.max_memory_allocated(device) - base) / 2**20,
            "output": list(y.shape[-2:][::-1])}


def wall_clock(function, runs: int = 30) -> list[float]:
    samples = []
    for _ in range(runs):
        started = time.perf_counter()
        function()
        samples.append((time.perf_counter() - started) * 1000)
    return samples
