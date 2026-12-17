"""Temps d'inférence seuls (sans capture ni affichage) avec les moteurs de l'application.

    .venv/bin/python scripts/bench_inference.py --output artifacts/performance/inference_matrix.json

Pour chaque configuration du cahier des charges et chaque méthode installée, mesure la
durée de ``engine.process`` (conversion, transfert, réseau, retour en image BGR) sur le GPU
local et sur le CPU. Aucun écran n'est nécessaire ; l'image d'entrée est une image de jeu
redimensionnée (le contenu n'influe pas sur la durée).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from desktop import hardware
from desktop.engines import EngineSpec, create_engine, local_scales

CONFIGS = [((640, 360), 2), ((960, 540), 2), ((640, 360), 3), ((480, 270), 4)]
METHODS = ("Bicubique", "ESPCN", "U-Net", "U-Net v2", "SPAN", "EDSR")


def vram_mib() -> int | None:
    """Mémoire GPU occupée par ce processus (nvidia-smi), None si indisponible."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    for line in out.splitlines():
        pid, _, used = line.partition(",")
        if pid.strip() == str(os.getpid()):
            return int(used)
    return 0


def rss_mib() -> float:
    with open(f"/proc/{os.getpid()}/status") as status:
        for line in status:
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024, 1)
    return 0.0


def measure(method, scale, backend, image, repeats):
    engine = create_engine(EngineSpec(method, scale, backend))
    try:
        for _ in range(3):
            output, _ = engine.process(image)
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            output, _ = engine.process(image)
            times.append((time.perf_counter() - start) * 1000)
        return {"device": getattr(engine, "device", backend),
                "sortie": f"{output.shape[1]}x{output.shape[0]}",
                "mediane_ms": round(float(np.median(times)), 2),
                "p95_ms": round(float(np.percentile(times, 95)), 2),
                "fps_max_inference": round(1000 / float(np.median(times)), 1),
                "vram_processus_mib": vram_mib() if backend == "cuda" else None,
                "rss_mib": rss_mib()}
    finally:
        engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/performance/inference_matrix.json")
    parser.add_argument("--repeats-gpu", type=int, default=50)
    parser.add_argument("--repeats-cpu", type=int, default=8)
    parser.add_argument("--image", type=Path, default=ROOT / "artifacts/demo_sequence/frame_001.png")
    parser.add_argument("--methods", nargs="*", default=list(METHODS),
                        help="méthodes à mesurer ; les autres lignes d'un rapport existant sont gardées")
    args = parser.parse_args()
    frame = cv2.imread(str(args.image))
    if frame is None:
        raise SystemExit(f"Image illisible : {args.image}")
    backends = (["cuda"] if hardware.gpu_available() else []) + ["cpu"]
    report = {"date": time.strftime("%Y-%m-%d %H:%M:%S"),
              "materiel": hardware.describe(), "image": str(args.image.relative_to(ROOT)),
              "resultats": []}
    for (width, height), scale in CONFIGS:
        image = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        for method in args.methods:
            if method != "Bicubique" and scale not in local_scales(method):
                continue
            for backend in backends:
                row = {"entree": f"{width}x{height}", "facteur": scale, "methode": method,
                       "backend": backend}
                try:
                    row.update(measure(method, scale, backend, image,
                                       args.repeats_gpu if backend == "cuda" else args.repeats_cpu))
                except Exception as exc:  # modèle absent, mémoire insuffisante…
                    row["erreur"] = str(exc)
                print(json.dumps(row, ensure_ascii=False), flush=True)
                report["resultats"].append(row)
    if set(args.methods) != set(METHODS) and args.output.is_file():
        previous = json.loads(args.output.read_text())["resultats"]
        report["resultats"] = [r for r in previous if r["methode"] not in args.methods] \
            + report["resultats"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Rapport : {args.output}")


if __name__ == "__main__":
    main()
