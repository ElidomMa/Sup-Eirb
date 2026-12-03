"""Exporte les modèles en ONNX, vérifie la concordance avec PyTorch, met à jour le manifeste.

    .venv/bin/python scripts/export_onnx_models.py --team            # U-Net, SPAN, EDSR x2/x3/x4
    .venv/bin/python scripts/export_onnx_models.py --checkpoint runs/tiny_x2/best.pt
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


def export_team(output: Path) -> list[dict]:
    from super_resolution import create_processor, supported_scales
    from stream_protocol import validation_image
    entries = []
    # Image de type jeu (dégradés, contours, texte) : le bruit uniforme fait diverger
    # l'attention sigmoïde de SPAN sur quelques pixels sans rapport avec l'usage réel.
    x = torch.from_numpy(validation_image()[:72, :120, ::-1].copy()).permute(2, 0, 1)[None].float() / 255
    for name in ("U-Net", "SPAN", "EDSR"):
        for scale in supported_scales(name):
            model = create_processor(name, scale, device="cpu", precision="fp32").model.eval()
            path = output / f"{name.replace('-', '').lower()}_x{scale}.onnx"
            torch.onnx.export(model, x, str(path), input_names=["x"], output_names=["y"],
                              opset_version=17, dynamic_axes={"x": {2: "h", 3: "w"},
                                                              "y": {2: "H", 3: "W"}}, dynamo=False)
            with torch.no_grad():
                reference = model(x)
            error = check(path, reference, {"x": x})
            if error > 1e-3:
                raise SystemExit(f"{path.name} : écart ONNX/PyTorch {error:.2e} trop grand")
            print(f"{path.name}: écart max {error:.1e}, {path.stat().st_size / 1e6:.1f} Mo")
            # U-Net complète l'entrée à un multiple de 8 en interne ; ce calcul serait figé
            # à la taille d'export : l'application fait ce complément (pad = 8).
            entries.append({"id": path.stem.replace("_", "-"), "method": name, "scale": scale,
                            "file": path.name, "kind": "rgb", "license": LICENSES[name],
                            "pad": 8 if name == "U-Net" else 0,
                            "description": f"{name} x{scale} (poids de l'équipe)"})
    return entries


def export_checkpoint(checkpoint: Path, output: Path) -> dict:
    from supeirbnet.export import export_onnx, verify
    from supeirbnet.model import SupEirbNet, build_model
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = state["config"]
    model = build_model(cfg["model"], cfg["scale"], **cfg.get("overrides", {}))
    model.load_state_dict(state.get("ema") or state["model"])
    variant = cfg["model"].split("-", 1)[1]
    path = output / f"supeirbnet_{variant}_x{cfg['scale']}.onnx"
    export_onnx(model, path)
    report = verify(model, path, frames=4)
    if report["max_abs_diff"] > 1e-3:
        raise SystemExit(f"{path.name} : écart ONNX/PyTorch {report['max_abs_diff']:.2e}")
    print(f"{path.name}: écart max {report['max_abs_diff']:.1e} (4 images, état récurrent)")
    recurrent = isinstance(model, SupEirbNet)
    metrics = state.get("metrics", {})
    return {"id": path.stem.replace("_", "-"), "method": f"Sup-EirbNet {variant.capitalize()}",
            "scale": cfg["scale"], "file": path.name, "kind": "recurrent" if recurrent else "rgb",
            "memory": max(1, model.config.memory) if recurrent else 0,
            "license": "équipe Sup-Eirb",
            "description": f"Sup-EirbNet {variant} x{cfg['scale']}, itération {state.get('step')}, "
                           f"validation PSNR-Y {metrics.get('psnr', float('nan')):.2f} dB"}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--team", action="store_true")
    parser.add_argument("--checkpoint", type=Path, nargs="*", default=[])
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
    new = [to_bgr8(entry, output) for entry in new]
    for entry in new:
        path = output / entry["file"]
        entry.update(size=path.stat().st_size, sha256=sha256(path), url="")
        entries[entry["id"]] = entry
    for entry in entries.values():  # ESPCN est fourni avec l'application
        if args.release_url and not entry["file"].startswith("espcn/"):
            entry["url"] = f"{args.release_url.rstrip('/')}/{entry['file']}"
    manifest["models"] = sorted(entries.values(), key=lambda e: (e["method"], e["scale"]))
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"{len(new)} modèle(s) exporté(s) ; manifeste : {args.manifest}")


if __name__ == "__main__":
    main()
