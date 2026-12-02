"""Choisit les GPU libres (mémoire et charge faibles) sans dépasser --max.

    CUDA_VISIBLE_DEVICES=$(python scripts/deepeirb/free_gpus.py --max 2)
"""
import argparse
import subprocess

parser = argparse.ArgumentParser()
parser.add_argument("--max", type=int, default=1)
parser.add_argument("--max-used-mib", type=int, default=1000)
parser.add_argument("--max-util", type=int, default=10)
args = parser.parse_args()
rows = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu",
                       "--format=csv,noheader,nounits"], capture_output=True, text=True,
                      check=True).stdout.strip().splitlines()
free = []
for row in rows:
    index, uuid, used, util = (v.strip() for v in row.split(","))
    if int(used) <= args.max_used_mib and int(util) <= args.max_util:
        free.append((int(used), uuid))
chosen = [uuid for _, uuid in sorted(free)[:args.max]]
if not chosen:
    raise SystemExit("Aucun GPU libre actuellement : réessayez plus tard.")
print(",".join(chosen))
