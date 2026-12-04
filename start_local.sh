#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
# Aucune inférence CUDA locale, même en cas de panne réseau.
export CUDA_VISIBLE_DEVICES=""
export SUP_EIRB_SERVER="http://127.0.0.1:18000"
export SUP_EIRB_SCALE="${SUP_EIRB_SCALE:-2}"
exec ./run.sh
