#!/usr/bin/env bash
# Lance l'application desktop Sup-Eirb : cd ~/Sup-Eirb && ./launch.sh
#   SUP_EIRB_REMOTE=http://127.0.0.1:18000  adresse du tunnel vers DeepEIRB (défaut)
#   CUDA_VISIBLE_DEVICES=""                 force l'absence de GPU local
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ -z "${DISPLAY:-}" && -z "${WAYLAND_DISPLAY:-}" ]]; then
    echo "Aucun écran graphique : lancez ./launch.sh depuis un terminal de la session Ubuntu." >&2
    exit 1
fi
if [[ ! -x .venv/bin/python ]]; then
    echo "Création de l'environnement Python (.venv)…"
    python3 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
fi
# Bibliothèques Qt extraites localement sur ce poste (voir README), si présentes.
runtime="$PWD/artifacts/runtime/root/usr/lib/x86_64-linux-gnu"
if [[ -d "$runtime" ]]; then
    export LD_LIBRARY_PATH="$runtime${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
exec .venv/bin/python -m desktop "$@"
