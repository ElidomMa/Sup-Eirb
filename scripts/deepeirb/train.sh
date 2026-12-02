#!/usr/bin/env bash
# Lance un entraînement persistant (survit à la déconnexion SSH) sur les GPU libres.
#   scripts/deepeirb/train.sh configs/supeirbnet/tiny_x2.yaml [nombre_de_gpu=1]
# Suivi : tail -f runs/<nom>/train.log ; arrêt propre : kill $(cat runs/<nom>/pid)
# Relancer la même commande reprend automatiquement depuis runs/<nom>/last.pt.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
config="$1"; gpus="${2:-1}"
name="$(basename "$config" .yaml)"
out="runs/$name"; mkdir -p "$out"
export CUDA_VISIBLE_DEVICES="$(.venv/bin/python scripts/deepeirb/free_gpus.py --max "$gpus")"
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=8
n=$(awk -F, '{print NF}' <<< "$CUDA_VISIBLE_DEVICES")
echo "$(date -Is) GPU $CUDA_VISIBLE_DEVICES ($n)" >> "$out/train.log"
if [[ "$n" -gt 1 ]]; then
  cmd=(.venv/bin/torchrun --standalone --nproc_per_node="$n" -m supeirbnet.train)
else
  cmd=(.venv/bin/python -m supeirbnet.train)
fi
nohup nice -n 5 "${cmd[@]}" --config "$config" --set "output=$out" >> "$out/train.log" 2>&1 &
echo $! > "$out/pid"
echo "Lancé : PID $(cat "$out/pid"), journal $out/train.log"
