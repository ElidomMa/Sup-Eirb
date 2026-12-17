"""Exporte les modèles en ONNX, vérifie la concordance avec PyTorch, met à jour le manifeste.

    .venv/bin/python scripts/export_onnx_models.py --team            # U-Net, SPAN, EDSR x2/x3/x4
    .venv/bin/python scripts/export_onnx_models.py --checkpoint runs/tiny_x2/best.pt
    .venv/bin/python scripts/export_onnx_models.py --unet "U-Net v2:4:checkpoints_v2_l1/unet_x4_best.pt"
    .venv/bin/python scripts/export_onnx_models.py --release-url https://github.com/<dépôt>/releases/download/models-v1

Outil de développement (PyTorch requis) ; l'application, elle, n'utilise que les
fichiers ONNX.  Les fichiers sont écrits dans le dossier de modèles utilisateur
(ou --output) et décrits dans models/manifest.json (taille, SHA-256, URL).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import torch

from desktop.model_registry import MANIFEST, sha256, user_models_dir

LICENSES = {"U-Net": "équipe Sup-Eirb", "SPAN": "équipe Sup-Eirb (architecture SPAN, Wan et al.)",
            "EDSR": "équipe Sup-Eirb (architecture EDSR, Lim et al.)",
            "ESPCN": "Apache-2.0 (TF-ESPCN, fannymonori)"}


def check(session_path: Path, reference, inputs: dict) -> float:
    import onnxruntime as ort
    session = ort.InferenceSession(str(session_path), providers=["CPUExecutionProvider"])
    outputs = session.run(None, {k: v.numpy() for k, v in inputs.items()})
    return float(np.abs(outputs[0] - reference.numpy()).max())


def to_bgr8(entry: dict, output: Path) -> dict:
    """Ajoute les conversions BGR 8 bits au graphe (exécutées sur GPU), vérifie l'identité
    avec le graphe float sur une image de type jeu, puis remplace le fichier float."""
    import cv2
    from dataclasses import replace
    from desktop.engines import EngineSpec, OnnxEngine, SupEirbEngine
    from desktop.model_registry import ModelEntry
    from onnx_io import wrap_recurrent, wrap_rgb
    from stream_protocol import validation_image
    source = output / entry["file"]
    target = output / f"{source.stem}_bgr8.onnx"
    (wrap_recurrent if entry["kind"] == "recurrent" else wrap_rgb)(str(source), str(target))
    fields = {k: v for k, v in entry.items() if k in ModelEntry.__dataclass_fields__}
    base = ModelEntry(**{**fields, "sha256": "", "size": source.stat().st_size, "url": ""})
    fused = replace(base, file=target.name, io="bgr8", size=target.stat().st_size)
    spec = EngineSpec(entry["method"], entry["scale"], "cpu")
    engine = SupEirbEngine if entry["kind"] == "recurrent" else OnnxEngine
    import os
    previous = os.environ.get("SUP_EIRB_MODELS")
    os.environ["SUP_EIRB_MODELS"] = str(output)
    try:
        a, b = engine(spec, base), engine(spec, fused)
        worst = 0
        for t in range(3):
            image = cv2.resize(validation_image(), (120 + 8 * t, 72))  # tailles variées
            image = image[:72, :120]
            ra, rb = a.process(image)[0], b.process(image)[0]
            worst = max(worst, int(abs(ra.astype(int) - rb.astype(int)).max()))
    finally:
        if previous is None:
            os.environ.pop("SUP_EIRB_MODELS", None)
        else:
            os.environ["SUP_EIRB_MODELS"] = previous
    if worst > 1:
        raise SystemExit(f"{target.name} : écart {worst} niveaux avec le graphe float")
    print(f"{target.name}: conversions BGR 8 bits intégrées, écart avec le graphe float {worst} niveau")
    source.unlink()
    return {**entry, "file": target.name, "io": "bgr8"}


def export_rgb(model, name: str, scale: int, output: Path, description: str,
               license_: str, pad: int) -> dict:
    """Exporte un réseau RGB x -> y (entrée [0, 1], tailles dynamiques) et vérifie l'écart."""
    from stream_protocol import validation_image
    # Image de type jeu (dégradés, contours, texte) : le bruit uniforme fait diverger
    # l'attention sigmoïde de SPAN sur quelques pixels sans rapport avec l'usage réel.
    x = torch.from_numpy(validation_image()[:72, :120, ::-1].copy()).permute(2, 0, 1)[None].float() / 255
    model = model.eval()
    path = output / f"{name.replace('-', '').replace(' ', '_').lower()}_x{scale}.onnx"
    torch.onnx.export(model, x, str(path), input_names=["x"], output_names=["y"],
                      opset_version=17, dynamic_axes={"x": {2: "h", 3: "w"},
                                                      "y": {2: "H", 3: "W"}}, dynamo=False)
    with torch.no_grad():
        reference = model(x)
    error = check(path, reference, {"x": x})
    if error > 1e-3:
        raise SystemExit(f"{path.name} : écart ONNX/PyTorch {error:.2e} trop grand")
    print(f"{path.name}: écart max {error:.1e}, {path.stat().st_size / 1e6:.1f} Mo")
    return {"id": path.stem.replace("_", "-"), "method": name, "scale": scale,
            "file": path.name, "kind": "rgb", "license": license_, "pad": pad,
            "description": description}


def export_team(output: Path) -> list[dict]:
    from super_resolution import create_processor, supported_scales
    entries = []
    for name in ("U-Net", "SPAN", "EDSR"):
        for scale in supported_scales(name):
            model = create_processor(name, scale, device="cpu", precision="fp32").model
            # U-Net complète l'entrée à un multiple de 8 en interne ; ce calcul serait figé
            # à la taille d'export : l'application fait ce complément (pad = 8).
            entries.append(export_rgb(model, name, scale, output, f"{name} x{scale} (poids de l'équipe)",
                                      LICENSES[name], 8 if name == "U-Net" else 0))
    return entries


def export_unet(spec: str, output: Path) -> dict:
    """« Nom:échelle:chemin » : un checkpoint U-Net (v1 ou v2, architecture détectée)."""
    from Existing_Models.UNet.unet import unet_class_from_state, unwrap_unet_state
    name, scale, path = spec.split(":", 2)
    scale = int(scale)
    state = unwrap_unet_state(torch.load(path, map_location="cpu", weights_only=True))
    model_class = unet_class_from_state(state)
    model = model_class(scale=scale, base=32, depth=3)
    model.load_state_dict(state, strict=True)
    return export_rgb(model, name, scale, output,
                      f"{name} x{scale} ({model_class.__name__}, {Path(path).parent.name}, équipe)",
                      LICENSES["U-Net"], 2 ** model.depth)


def export_checkpoint(checkpoint: Path, output: Path) -> dict:
    from supeirbnet.export import export_onnx, verify
    from supeirbnet.model import SupEirbNet, build_model
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = state["config"]
    model = build_model(cfg["model"], cfg["scale"], **cfg.get("overrides", {}))
    model.load_state_dict(state.get("ema") or state["model"])
    scale = cfg["scale"]
    recurrent = isinstance(model, SupEirbNet)
    if recurrent:
        variant = cfg["model"].split("-", 1)[1]
        method = f"Sup-EirbNet {variant.capitalize()}"
        tag = variant
        if cfg.get("overrides"):  # ablation : nom distinct du modèle complet
            tag = f"{variant}_{checkpoint.parent.name}"
            method += f" ({checkpoint.parent.name})"
        path = output / f"supeirbnet_{tag}_x{scale}.onnx"
        export_onnx(model, path)
        report = verify(model, path, frames=4)
        error = report["max_abs_diff"]
        detail = "4 images, état récurrent"
    else:  # référence réentraînée (ESPCN, FSRCNN) : graphe RGB simple x -> y
        name = cfg["model"].lower()
        method = f"{name.upper()} (réentraîné)"
        path = output / f"{name}_retrained_x{scale}.onnx"
        model = model.eval()

        class Plain(torch.nn.Module):
            def __init__(self, net):
                super().__init__()
                self.net = net

            def forward(self, x):
                return self.net(x)[0]

        plain = Plain(model)
        x = torch.rand(1, 3, 72, 120)
        torch.onnx.export(plain, x, str(path), input_names=["x"], output_names=["y"],
                          opset_version=17, dynamic_axes={"x": {2: "h", 3: "w"},
                                                          "y": {2: "H", 3: "W"}}, dynamo=False)
        with torch.no_grad():
            error = check(path, plain(x), {"x": x})
        detail = "image aléatoire 120×72"
    if error > 1e-3:
        raise SystemExit(f"{path.name} : écart ONNX/PyTorch {error:.2e}")
    print(f"{path.name}: écart max {error:.1e} ({detail})")
    metrics = state.get("metrics", {})
    return {"id": path.stem.replace("_", "-"), "method": method,
            "scale": scale, "file": path.name, "kind": "recurrent" if recurrent else "rgb",
            "memory": max(1, model.config.memory) if recurrent else 0,
            "license": "équipe Sup-Eirb",
            "description": f"{method} x{scale}, itération {state.get('step')}, "
                           f"validation PSNR-Y {metrics.get('psnr', float('nan')):.2f} dB"}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--team", action="store_true")
    parser.add_argument("--checkpoint", type=Path, nargs="*", default=[])
    parser.add_argument("--unet", nargs="*", default=[], metavar="NOM:ECHELLE:CHEMIN",
                        help="checkpoint U-Net (v1 ou v2) à exporter sous ce nom de méthode")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--release-url", default="", help="préfixe des URL de téléchargement publiées")
    parser.add_argument("--manifest", type=Path, default=MANIFEST,
                        help="manifeste à mettre à jour (défaut : models/manifest.json)")
    args = parser.parse_args()
    output = args.output or user_models_dir()
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text()) if args.manifest.is_file() else {"models": []}
    entries = {e["id"]: e for e in manifest["models"]}
    new = export_team(output) if args.team else []
    new += [export_checkpoint(c, output) for c in args.checkpoint]
    new += [export_unet(spec, output) for spec in args.unet]
    new = [to_bgr8(entry, output) for entry in new]
    for entry in new:
        path = output / entry["file"]
        entry.update(size=path.stat().st_size, sha256=sha256(path), url="")
        entries[entry["id"]] = entry
    for entry in entries.values():  # ESPCN et Sup-EirbNet sont fournis avec l'application
        if args.release_url and not entry["file"].startswith(("espcn/", "supeirbnet/", "team/")):
            entry["url"] = f"{args.release_url.rstrip('/')}/{entry['file']}"
    manifest["models"] = sorted(entries.values(), key=lambda e: (e["method"], e["scale"]))
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"{len(new)} modèle(s) exporté(s) ; manifeste : {args.manifest}")


if __name__ == "__main__":
    main()
