#!/usr/bin/env bash
# Démo en direct de Sup-Eirb pour l'entretien (aucun réseau, aucun entraînement, GPU si disponible).
#   ./demo.sh                 scène animée locale + sélection d'une région de l'écran + U-Net / SPAN en direct
#   ./demo.sh navigateur      la même scène dans le navigateur intégré (sans sélection de région)
#   ./demo.sh image           comparaison bicubique / ESPCN / U-Net / SPAN / EDSR sur l'image DIV2K 0801 (PSNR, SSIM, ms)
#   ./demo.sh appli           l'application d'origine, sans préconfiguration
# Options transmises : --modeles EDSR SPAN · --resolution "480 × 270" · --echelle 3
# Touches : Q / Échap quitter · R nouvelle région · M changer de modèles · P pause · F11 plein écran
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
DEMO="$HOME/demo_lim_group"
if [[ -z "${DISPLAY:-}" && -z "${WAYLAND_DISPLAY:-}" ]]; then
    echo "Aucun écran graphique : lancez ce script depuis un terminal de la session Ubuntu." >&2; exit 1
fi
# Environnement virtuel du projet + bibliothèques Qt locales (comme run.sh), jamais le mode serveur DeepEIRB
source .venv/bin/activate
# Ancien client et démo : PyTorch et QtWebEngine ne font plus partie de .venv (allégé,
# voir docs/DEVELOPER.md).  Installation à la demande : ≈ 1 Go (PyTorch CPU) à 5 Go (CUDA).
if ! "python" -c "import torch, PySide6.QtWebEngineCore, mss" 2>/dev/null; then
    echo "Ce mode nécessite les dépendances de l'ancien client :" >&2
    echo "  .venv/bin/pip install -r requirements-client.txt torch Pillow" >&2
    exit 1
fi
export LD_LIBRARY_PATH="$PWD/artifacts/runtime/root/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset SUP_EIRB_SERVER CUDA_VISIBLE_DEVICES
python -c "import torch; print('GPU :', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'aucun (CPU, lent)')" 2>/dev/null || true
mode="${1:-region}"
case "$mode" in
    region|navigateur) shift || true; exec python "$DEMO/supeirb_live.py" "$mode" "$@" ;;
    image)             shift; exec python "$DEMO/supeirb_demo.py" "$@" ;;
    appli)             exec ./run.sh ;;
    -h|--help|aide)    sed -n '2,9p' "$0" ;;
    *) echo "Mode inconnu : $mode (region, navigateur, image, appli)" >&2; exit 2 ;;
esac
