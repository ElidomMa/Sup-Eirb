#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
# L'UUID fixe le GPU physique 1 malgré la renumérotation CUDA.
gpu_uuid="$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)"
export CUDA_VISIBLE_DEVICES="$gpu_uuid"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
unset SUP_EIRB_SERVER
export SUP_EIRB_SCALE="${SUP_EIRB_SCALE:-2}"
exec .venv/bin/python -m uvicorn inference_server:app --host 127.0.0.1 --port 8000 --workers 1
