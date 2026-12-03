#!/usr/bin/env bash
# Depuis le PC : tableau de bord des entraînements DeepEIRB (rafraîchi toutes les 60 s avec -w).
cmd='cd /data1/<utilisateur>/Sup-Eirb && .venv/bin/python scripts/deepeirb/monitor.py'
if [[ "${1:-}" == "-w" ]]; then
  while true; do clear; ssh -o BatchMode=yes <utilisateur>@deepeirb "$cmd"; sleep 60; done
else
  ssh -o BatchMode=yes <utilisateur>@deepeirb "$cmd"
fi
