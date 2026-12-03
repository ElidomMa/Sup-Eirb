#!/usr/bin/env bash
# Depuis le PC : tableau de bord des entraînements DeepEIRB (rafraîchi toutes les 60 s avec -w).
# L'adresse SSH et le dossier distant sont lus dans scripts/deepeirb/local.env (non versionné) :
#   DEEPEIRB_SSH=utilisateur@hote
#   DEEPEIRB_DIR=/chemin/vers/Sup-Eirb
here="$(dirname -- "${BASH_SOURCE[0]}")"
[[ -f "$here/local.env" ]] && source "$here/local.env"
: "${DEEPEIRB_SSH:?définissez DEEPEIRB_SSH dans scripts/deepeirb/local.env}"
: "${DEEPEIRB_DIR:?définissez DEEPEIRB_DIR dans scripts/deepeirb/local.env}"
cmd="cd $DEEPEIRB_DIR && .venv/bin/python scripts/deepeirb/monitor.py"
if [[ "${1:-}" == "-w" ]]; then
  while true; do clear; ssh -o BatchMode=yes "$DEEPEIRB_SSH" "$cmd"; sleep 60; done
else
  ssh -o BatchMode=yes "$DEEPEIRB_SSH" "$cmd"
fi
