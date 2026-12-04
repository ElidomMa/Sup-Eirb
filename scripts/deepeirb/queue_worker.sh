#!/usr/bin/env bash
# Exécute la file d'entraînements sur un GPU donné, un entraînement à la fois.
#   tmux new -d -s gpu0 'scripts/deepeirb/queue_worker.sh 0 [PID_à_attendre]'
# La file (runs/queue.txt) contient un chemin de configuration par ligne ; chaque
# travailleur retire la première ligne sous verrou (flock).  Un entraînement déjà
# terminé (done.json) est ignoré ; un entraînement interrompu reprend (last.pt).
set -uo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
gpu="$1"; wait_pid="${2:-}"
queue=runs/queue.txt
if [[ -n "$wait_pid" ]]; then
  while kill -0 "$wait_pid" 2>/dev/null; do sleep 60; done
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=4
while true; do
  config=$(flock runs/queue.lock bash -c "head -n1 $queue; sed -i '1d' $queue")
  [[ -z "$config" ]] && { echo "$(date -Is) GPU $gpu : file vide"; break; }
  name="$(basename "$config" .yaml)"; out="runs/$name"; mkdir -p "$out"
  [[ -f "$out/done.json" ]] && continue
  echo "$(date -Is) GPU $gpu : $config" | tee -a "$out/train.log"
  echo $$ > "$out/pid"
  nice -n 5 .venv/bin/python -m supeirbnet.train --config "$config" --set "output=$out" >> "$out/train.log" 2>&1
  echo "$(date -Is) GPU $gpu : fin de $name (code $?)" >> runs/queue.log
done
