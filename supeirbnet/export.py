"""Export ONNX de Sup-EirbNet (état récurrent explicite) et vérification numérique.

Graphe ONNX :  entrées  x (1,3,H,W), previous (1,3,H,W), state (1,M,H,W)
               sorties  y (1,3,sH,sW), next_state (1,M,H,W)
H et W sont dynamiques.  Pour une image isolée : previous = x, state = 0.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from supeirbnet.model import SupEirbNet, build_model


class _Wrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, previous, state):
        return self.model(x, previous, state)


def export_onnx(model: SupEirbNet, path: Path, opset: int = 17) -> Path:
    model = model.eval().cpu()
    if isinstance(model, SupEirbNet):
        model.reparameterize()  # sans effet si déjà fusionné
    memory = max(1, model.config.memory) if isinstance(model, SupEirbNet) else 1
    x = torch.rand(1, 3, 64, 96)
    state = torch.zeros(1, memory, 64, 96)
    path.parent.mkdir(parents=True, exist_ok=True)
    axes = {"x": {2: "h", 3: "w"}, "previous": {2: "h", 3: "w"}, "state": {2: "h", 3: "w"},
            "y": {2: "H", 3: "W"}, "next_state": {2: "h", 3: "w"}}
    torch.onnx.export(_Wrapper(model), (x, x, state), str(path), opset_version=opset,
                      input_names=["x", "previous", "state"], output_names=["y", "next_state"],
                      dynamic_axes=axes, dynamo=False)
    return path


def verify(model: SupEirbNet, path: Path, providers=("CPUExecutionProvider",),
           height: int = 120, width: int = 200, frames: int = 4) -> dict:
    """Compare PyTorch et ONNX Runtime sur une courte séquence (état récurrent inclus)."""
    import onnxruntime as ort
    session = ort.InferenceSession(str(path), providers=list(providers))
    model = model.eval().cpu()
    torch.manual_seed(0)
    memory = max(1, model.config.memory)
    previous = torch.rand(1, 3, height, width)
    state_t = torch.zeros(1, memory, height, width)
    state_o = state_t.numpy()
    worst = 0.0
    for _ in range(frames):
        x = (previous + 0.05 * torch.randn_like(previous)).clamp(0, 1)
        with torch.no_grad():
            y_t, state_t = model(x, previous, state_t)
        y_o, state_o = session.run(None, {"x": x.numpy(), "previous": previous.numpy(),
                                          "state": state_o})
        worst = max(worst, float(np.abs(y_o - y_t.numpy()).max()))
        previous = x
    return {"max_abs_diff": worst, "provider": session.get_providers()[0], "frames": frames}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="supeirbnet-tiny")
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--checkpoint", help="checkpoint .pt (sinon poids aléatoires)")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    model = build_model(args.model, args.scale)
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state.get("ema") or state["model"])
    path = export_onnx(model, Path(args.output))
    print(json.dumps(verify(model, path)))


if __name__ == "__main__":
    main()
