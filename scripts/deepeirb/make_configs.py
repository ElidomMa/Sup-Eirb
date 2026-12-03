"""Génère les configurations d'entraînement DeepEIRB (variantes, références, ablations).

    python scripts/deepeirb/make_configs.py [--datasets datasets]
"""

import argparse
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser()
# Chemin relatif au dépôt : « datasets » est un lien vers le dossier des données du serveur.
parser.add_argument("--datasets", default="datasets")
parser.add_argument("--iterations", type=int, default=200_000)
parser.add_argument("--flickr", action="store_true", help="ajouter Flickr2K (DF2K) si préparé")
args = parser.parse_args()
d = args.datasets


def config(model, scale, output, overrides=None, comment=""):
    cfg = {
        "model": model, "scale": scale,
        "data": {
            # Tuiles 480×480 de DIV2K train (+ Flickr2K avec --flickr) ; validation = DIV2K
            # 0801-0850 ; DIV2K 0851-0900 réservé au test (jamais utilisé pour choisir un modèle).
            "train_roots": [f"{d}/DIV2K_train_sub"] + ([f"{d}/Flickr2K_sub"] if args.flickr else []),
            "val_roots": [f"{d}/DIV2K_split/val"],
            "patch": 64, "frames": 5, "clip_fraction": 0.6, "repeat": 1,
            "val_patch": 128, "val_items": 100,
        },
        "train": {"batch": 32, "workers": 24, "iterations": args.iterations, "lr": 1e-3,
                  "warmup": 2000, "val_every": 5000, "ckpt_every": 1000, "patience": 10,
                  "amp": "bf16"},
        "output": output,
    }
    if overrides:
        cfg["overrides"] = overrides
    path = ROOT / "configs" / "supeirbnet" / f"{Path(output).name}.yaml"
    path.write_text(f"# {comment}\n" + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    return path


for variant in ("tiny", "fast", "quality"):
    for scale in (2, 3, 4):
        config(f"supeirbnet-{variant}", scale, f"runs/{variant}_x{scale}",
               comment=f"Sup-EirbNet-{variant.capitalize()} x{scale}")
for baseline in ("espcn", "fsrcnn"):
    config(baseline, 2, f"runs/{baseline}_x2", comment=f"Référence {baseline.upper()} x2, même protocole")
ABLATIONS = {"no_router": {"experts": 1}, "no_memory": {"memory": 0},
             "no_descriptor": {"use_descriptor": False}, "no_scene_gate": {"use_scene_gate": False},
             "no_rep": {"rep": False}, "no_base": {"base": "none"}}
for name, overrides in ABLATIONS.items():
    config("supeirbnet-tiny", 2, f"runs/ablation_{name}", overrides, f"Ablation Tiny x2 : {name}")
print("configurations écrites")
