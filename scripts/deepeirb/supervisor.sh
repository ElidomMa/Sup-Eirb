#!/usr/bin/env bash
# Superviseur DeepEIRB (une passe ; à lancer toutes les 5 minutes par cron ou en boucle).
#
# 1. Reprise : si un travailleur de file (tmux gpu0/gpu1) a disparu (redémarrage du
#    serveur, plantage), les entraînements interrompus (last.pt sans done.json) sont
#    remis en tête de file puis le travailleur est relancé : reprise depuis last.pt.
# 2. Post-traitement de chaque entraînement terminé (done.json), une seule fois :
#    export ONNX du meilleur checkpoint (choisi sur la VALIDATION) avec contrôle de
#    concordance PyTorch/ONNX, puis évaluation a posteriori sur l'ensemble de TEST
#    (jamais utilisée pour choisir un modèle).
set -uo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
log=runs/supervisor.log
exec 9>runs/supervisor.lock
flock -n 9 || exit 0   # une seule passe à la fois

for gpu in 0 1; do
  if ! tmux has-session -t "gpu$gpu" 2>/dev/null; then
    for run in runs/*/; do
      name=$(basename "$run"); config="configs/supeirbnet/$name.yaml"
      [[ "$name" == _* || -f "$run/done.json" || ! -f "$run/last.pt" || ! -f "$config" ]] && continue
      # Entraînement interrompu sans travailleur actif : remis en tête de file.
      if ! pgrep -f -- "--set output=runs/$name" >/dev/null && ! grep -qx "$config" runs/queue.txt; then
        flock runs/queue.lock bash -c "{ echo $config; cat runs/queue.txt; } > runs/queue.tmp && mv runs/queue.tmp runs/queue.txt"
        echo "$(date -Is) reprise programmée : $name" >> "$log"
      fi
    done
    if [[ -s runs/queue.txt ]]; then
      tmux new-session -d -s "gpu$gpu" "scripts/deepeirb/queue_worker.sh $gpu"
      echo "$(date -Is) travailleur gpu$gpu relancé" >> "$log"
    fi
  fi
done

for run in runs/*/; do
  name=$(basename "$run")
  [[ "$name" == _* || ! -f "$run/done.json" || ! -f "$run/best.pt" || -f "$run/post.done" ]] && continue
  echo "$(date -Is) post-traitement : $name" >> "$log"
  mkdir -p "$run/onnx" results
  if CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/export_onnx_models.py --checkpoint "$run/best.pt" \
       --output "$run/onnx" --manifest "$run/onnx/manifest.json" >> "$run/post.log" 2>&1; then
    scale=$(.venv/bin/python -c "import json; print(json.load(open('$run/run_info.json'))['scale'])")
    CUDA_VISIBLE_DEVICES=0 nice -n 10 .venv/bin/python -m supeirbnet.evaluate \
        --test-roots datasets/DIV2K_split/test --models "ckpt:$run/best.pt" \
        --scale "$scale" --sizes 640x360,1280x720,1920x1080 --degradations bicubic,point \
        --output "results/$name.json" >> "$run/post.log" 2>&1 && date -Is > "$run/post.done"
  fi
done
