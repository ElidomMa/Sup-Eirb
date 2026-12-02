"""Compare GPU local et serveur DeepEIRB, modèle par modèle (mesures réelles).

    # tunnel SSH ouvert vers DeepEIRB (voir README), puis sur le PC :
    .venv/bin/python scripts/benchmark_remote.py --url http://127.0.0.1:18000 \
        --output artifacts/performance/remote_vs_local.json

Pour chaque modèle/facteur/taille d'entrée : FPS en flux (2 images en vol pour
le distant), et séparément encodage, transfert réseau, attente serveur,
inférence GPU, décodage et latence totale (médianes).  Image de test : capture
d'un jeu si --image est fourni, sinon une image synthétique de type jeu.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from desktop.capture import Frame
from desktop.engines import (EngineSpec, create_engine, cuda_available, local_scales,
                             remote_health)
from stream_protocol import validation_image


def median(rows, key):
    values = [r[key] for r in rows if r.get(key) is not None]
    return round(statistics.median(values), 2) if values else None


def run_local(spec, image, seconds):
    engine = create_engine(spec)
    for _ in range(3):
        engine.process(image)
    rows, started = [], time.perf_counter()
    while time.perf_counter() - started < seconds:
        _, timings = engine.process(image)
        rows.append(timings)
    elapsed = time.perf_counter() - started
    engine.close()
    return {"fps": round(len(rows) / elapsed, 2), "total_ms": median(rows, "inference_ms"),
            "gpu_ms": median(rows, "network_ms"), "device": engine.device}


def run_remote(spec, image, seconds, url, options):
    engine = create_engine(spec, url, options)
    engine.process(image)  # chargement + validation FP16 côté serveur
    rows, sent, started = [], 0, time.perf_counter()
    latencies = []
    while time.perf_counter() - started < seconds:
        if engine.can_submit():
            engine.submit(Frame(image, sent, time.perf_counter(), time.time(), 0.0))
            sent += 1
        for frame, _, timings in engine.drain(timeout=0.002):
            rows.append(timings)
            latencies.append((time.perf_counter() - frame.captured_at) * 1000)
    elapsed = time.perf_counter() - started
    engine.close()
    return {"fps": round(len(rows) / elapsed, 2), "latency_ms": round(statistics.median(latencies), 2),
            "encode_ms": median(rows, "encode_ms"), "transfer_ms": median(rows, "transfer_ms"),
            "queue_ms": median(rows, "queue_ms"), "server_ms": median(rows, "server_ms"),
            "gpu_ms": median(rows, "gpu_ms"), "decode_ms": median(rows, "decode_ms"),
            "upload_kib": round(median(rows, "upload_bytes") / 1024, 1),
            "download_kib": round(median(rows, "download_bytes") / 1024, 1),
            "device": engine.device, "precision": rows[0].get("precision") if rows else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:18000")
    parser.add_argument("--image", help="capture PNG d'un jeu (sinon image synthétique)")
    parser.add_argument("--sizes", default="640x360,480x270,320x180")
    parser.add_argument("--models", default="ESPCN,U-Net,SPAN,EDSR")
    parser.add_argument("--scales", default="2,3,4")
    parser.add_argument("--seconds", type=float, default=4.0)
    parser.add_argument("--codec", default="jpeg", choices=("jpeg", "png", "raw"))
    parser.add_argument("--quality", type=int, default=90)
    parser.add_argument("--no-local", action="store_true")
    parser.add_argument("--output", default=str(ROOT / "artifacts" / "performance" /
                                                "remote_vs_local.json"))
    args = parser.parse_args()
    base = cv2.imread(args.image) if args.image else validation_image()
    info = remote_health(args.url, timeout=3)
    catalog = (info or {}).get("stream", {}).get("models", {})
    options = {"out_codec": args.codec, "quality": args.quality}
    if args.codec == "raw":
        options["in_codec"] = "raw"
    report = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "server": info, "codec": options,
              "rows": []}
    for size in args.sizes.split(","):
        width, height = map(int, size.split("x"))
        image = cv2.resize(base, (width, height), interpolation=cv2.INTER_AREA)
        for model in args.models.split(","):
            for scale in map(int, args.scales.split(",")):
                row = {"model": model, "scale": scale, "input": [width, height]}
                if not args.no_local and cuda_available() and scale in local_scales(model):
                    row["local"] = run_local(EngineSpec(model, scale, "cuda"), image,
                                             args.seconds)
                if scale in catalog.get(model, []):
                    try:
                        row["remote"] = run_remote(EngineSpec(model, scale, "remote"), image,
                                                   args.seconds, args.url, options)
                    except Exception as exc:
                        row["remote"] = {"error": str(exc)}
                if "local" in row or "remote" in row:
                    report["rows"].append(row)
                    print(json.dumps(row, ensure_ascii=False), flush=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("Rapport :", output)


if __name__ == "__main__":
    main()
