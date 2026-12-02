"""Latence, FPS et VRAM mesurés pour chaque modèle et chaque résolution (x2).

    .venv/bin/python scripts/profile_models.py --output artifacts/performance/profile_x2.json

La latence est celle du réseau seul (entrée déjà sur le GPU), mesurée par
événements CUDA après échauffement ; elle ne dépend pas des valeurs des poids.
Les poids entraînés de l'équipe sont utilisés pour U-Net et SPAN.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from supeirbnet.complexity import RESOLUTIONS, count_macs, count_parameters, measure_latency
from supeirbnet.model import build_model


class TeamModel(torch.nn.Module):
    """Adapte U-Net / SPAN (super_resolution.create_processor) à l'interface (y, état)."""

    def __init__(self, name, scale):
        super().__init__()
        from super_resolution import create_processor
        self.processor = create_processor(name, scale, device="cpu", precision="fp32",
                                          optimize=True)
        self.net = self.processor.model

    def forward(self, x, previous=None, state=None):
        return self.net(x).clamp(0, 1), state


def load(name, scale):
    if name in ("U-Net", "SPAN"):
        return TeamModel(name, scale)
    model = build_model(name, scale)
    if hasattr(model, "reparameterize"):
        model.reparameterize()  # forme de déploiement (branches RepConv fusionnées)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default="supeirbnet-tiny,supeirbnet-fast,supeirbnet-quality,"
                                            "espcn,fsrcnn,U-Net,SPAN")
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--precisions", default="fp32,fp16")
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--output", default=str(ROOT / "artifacts/performance/profile_x2.json"))
    args = parser.parse_args()
    device = torch.device("cuda:0")
    report = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
              "scale": args.scale, "rows": []}
    for name in args.models.split(","):
        model = load(name, args.scale).eval().to(device)
        params = count_parameters(model)
        for precision in args.precisions.split(","):
            dtype = torch.float16 if precision == "fp16" else torch.float32
            model.to(dtype)
            for width, height in RESOLUTIONS:
                row = {"model": name, "precision": precision, "params": params,
                       "input": [width, height]}
                try:
                    row["gmac"] = round(count_macs(model.float(), height, width) / 1e9, 2)
                    model.to(dtype)
                    row.update(measure_latency(model, height, width, dtype=dtype, runs=args.runs))
                except torch.OutOfMemoryError:
                    row["error"] = "mémoire GPU insuffisante"
                    torch.cuda.empty_cache()
                report["rows"].append(row)
                print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v)
                                  for k, v in row.items()}), flush=True)
        del model
        torch.cuda.empty_cache()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
