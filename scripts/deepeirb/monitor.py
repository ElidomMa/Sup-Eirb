"""Tableau de bord des entraînements DeepEIRB.

    .venv/bin/python scripts/deepeirb/monitor.py            # sur DeepEIRB
    scripts/deepeirb/monitor.sh                              # depuis le PC (via SSH)

Affiche pour chaque entraînement : état, itération, époques, dernière perte,
dernier et meilleur PSNR-Y / SSIM-Y de validation, débit, temps restant estimé,
meilleur checkpoint ; puis l'utilisation des GPU et la file d'attente.
"""

import csv
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"


def alive(run: Path) -> bool:
    try:
        pid = int((run / "pid").read_text())
        os.kill(pid, 0)
    except (OSError, ValueError):
        return False
    # Le PID d'un travailleur de file reste vivant après la fin : vérifier l'activité récente.
    log = run / "metrics.csv"
    return log.is_file() and time.time() - log.stat().st_mtime < 900


def summary(run: Path) -> dict:
    info = {"name": run.name, "state": "en attente"}
    rows = []
    if (run / "metrics.csv").is_file():
        with open(run / "metrics.csv") as handle:
            rows = list(csv.DictReader(handle))
    meta = {}
    if (run / "run_info.json").is_file():
        meta = json.loads((run / "run_info.json").read_text())
    if (run / "done.json").is_file():
        info["state"] = "terminé"
    elif alive(run):
        info["state"] = "en cours"
    elif rows:
        info["state"] = "interrompu"
    if rows:
        last = rows[-1]
        step = int(last["step"])
        info["step"] = step
        info["loss"] = float(last["loss"])
        rate_rows = [r for r in rows if r["images_per_s"]]
        if rate_rows:
            frames = meta.get("frames_per_sample", 5) * meta.get("batch", 32)
            its = float(rate_rows[-1]["images_per_s"]) / max(1, frames)
            total = meta.get("iterations")
            if total and info["state"] == "en cours" and its > 0:
                info["eta_h"] = (total - step) / its / 3600
            info["it_s"] = its
        if meta.get("samples"):
            info["epochs"] = step * meta.get("batch", 32) / meta["samples"]
        vals = [r for r in rows if r["val_psnr"]]
        if vals:
            best = max(vals, key=lambda r: float(r["val_psnr"]))
            info["val_psnr"], info["val_ssim"] = float(vals[-1]["val_psnr"]), float(vals[-1]["val_ssim"])
            info["best_psnr"], info["best_ssim"] = float(best["val_psnr"]), float(best["val_ssim"])
            info["best_step"] = int(best["step"])
    if (run / "best.pt").is_file():
        info["best_ckpt"] = str((run / "best.pt").relative_to(ROOT))
    return info


def fmt(value, spec):
    return format(value, spec) if isinstance(value, (int, float)) else "—"


def main():
    print(f"Sup-EirbNet — {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    header = f"{'run':24s} {'état':11s} {'itér.':>8s} {'époq.':>6s} {'perte':>7s} {'PSNR':>7s} {'SSIM':>7s} {'meilleur PSNR':>14s} {'it/s':>6s} {'reste':>6s}"
    print(header)
    print("-" * len(header))
    for run in sorted(p for p in RUNS.iterdir() if p.is_dir() and not p.name.startswith("_")) if RUNS.is_dir() else []:
        s = summary(run)
        best = f"{fmt(s.get('best_psnr'), '.3f')} @{s.get('best_step', '—')}" if "best_psnr" in s else "—"
        print(f"{s['name']:24s} {s['state']:11s} {fmt(s.get('step'), 'd'):>8s} {fmt(s.get('epochs'), '.1f'):>6s} "
              f"{fmt(s.get('loss'), '.4f'):>7s} {fmt(s.get('val_psnr'), '.3f'):>7s} {fmt(s.get('val_ssim'), '.4f'):>7s} "
              f"{best:>14s} {fmt(s.get('it_s'), '.1f'):>6s} {fmt(s.get('eta_h'), '.1f') + 'h' if 'eta_h' in s else '—':>6s}")
    print("\nGPU :")
    try:
        print(subprocess.run(["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                              "--format=csv,noheader"], capture_output=True, text=True).stdout)
    except OSError:
        print("nvidia-smi indisponible")
    queue = RUNS / "queue.txt"
    if queue.is_file():
        pending = [l.strip() for l in queue.read_text().splitlines() if l.strip()]
        print(f"File d'attente ({len(pending)}) : " + ", ".join(Path(p).stem for p in pending))
    print("\nMeilleurs checkpoints :")
    for best in sorted(RUNS.glob("*/best.pt")):
        print(f"  {best.relative_to(ROOT)}  ({time.strftime('%d/%m %H:%M', time.localtime(best.stat().st_mtime))})")


if __name__ == "__main__":
    main()
