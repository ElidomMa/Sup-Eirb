#!/usr/bin/env bash
# Évaluation comparative sur l'ensemble de TEST (DIV2K 0851-0900, jamais utilisé pour
# choisir un modèle) : bicubique, ESPCN officiel, U-Net et SPAN de l'équipe, ESPCN/FSRCNN
# réentraînés et tous les checkpoints Sup-EirbNet disponibles (best.pt), par facteur.
#   scripts/deepeirb/evaluate_all.sh [facteurs="2 3 4"] [gpu=0]
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
scales="${1:-2 3 4}"; export CUDA_VISIBLE_DEVICES="${2:-0}" CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p results
for s in $scales; do
  models="bicubic,U-Net,SPAN"
  [[ "$s" == 2 ]] && models="$models,espcn-official"
  for run in runs/*_x"$s"; do
    [[ -f "$run/best.pt" ]] && models="$models,ckpt:$run/best.pt"
  done
  echo "== x$s : $models"
  nice -n 5 .venv/bin/python -m supeirbnet.evaluate --test-roots datasets/DIV2K_split/test \
      --models "$models" --scale "$s" --sizes 640x360,1280x720,1920x1080 \
      --degradations bicubic,point --output "results/eval_x$s.json"
done
