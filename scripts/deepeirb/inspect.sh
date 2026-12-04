#!/usr/bin/env bash
# Inventaire avant tout entraînement : GPU (occupation par d'autres utilisateurs),
# disque, quotas, datasets déjà présents.  Lecture seule.
set -u
echo "== Hôte"; hostname; uptime
echo "== GPU"; nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
echo "== Processus GPU (tous utilisateurs)"
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader | while IFS=, read -r uuid pid mem; do
  echo "$uuid $(ps -o user= -p "$pid" 2>/dev/null) pid=$pid $mem"; done
echo "== Disque"; df -h /data1 "$HOME" 2>/dev/null; quota -s 2>/dev/null || true
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"; base="$(dirname "$repo")"
echo "== $base"; du -sh "$base"/* 2>/dev/null | sort -h | tail -20
echo "== Datasets candidats (DIV2K, Flickr2K, ...)"
find /data1 -maxdepth 4 -type d \( -iname "*div2k*" -o -iname "*flickr2k*" -o -iname "*df2k*" \
     -o -iname "*set5*" -o -iname "*urban100*" \) 2>/dev/null | head -40
echo "== Logiciels"; which tmux screen nohup python3 uv 2>/dev/null
[[ -x "$repo/.venv/bin/python" ]] && "$repo/.venv/bin/python" -c \
  "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpus', torch.cuda.device_count())"
