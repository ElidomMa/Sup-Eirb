#!/usr/bin/env bash
set -e
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export LD_LIBRARY_PATH="$project_dir/artifacts/runtime/root/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ -z "${DISPLAY:-}" && -z "${WAYLAND_DISPLAY:-}" && -z "${QT_QPA_PLATFORM:-}" ]]; then
    echo "Aucun écran graphique accessible (DISPLAY et WAYLAND_DISPLAY absents)." >&2
    echo "Ouvrez un terminal dans une session graphique, ou reconnectez-vous avec ssh -Y." >&2
    echo "Puis relancez ./run.sh depuis le dossier du projet." >&2
    exit 1
fi
# Ancien client et démo : PyTorch et QtWebEngine ne font plus partie de .venv (allégé,
# voir docs/DEVELOPER.md).  Installation à la demande : ≈ 1 Go (PyTorch CPU) à 5 Go (CUDA).
if ! "$project_dir/.venv/bin/python" -c "import torch, PySide6.QtWebEngineCore, mss" 2>/dev/null; then
    echo "Ce mode nécessite les dépendances de l'ancien client :" >&2
    echo "  .venv/bin/pip install -r requirements-client.txt torch Pillow" >&2
    exit 1
fi
exec "$project_dir/.venv/bin/python" "$project_dir/main.py" "$@"
