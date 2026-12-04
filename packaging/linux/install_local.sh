#!/usr/bin/env bash
# Installe Sup-Eirb Studio pour l'utilisateur (menu des applications + bureau) depuis ce dépôt :
#   packaging/linux/install_local.sh
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
for n in 16 32 48 64 128 256 512; do
  install -Dm644 "$repo/packaging/icons/sup-eirb-$n.png" "$HOME/.local/share/icons/hicolor/${n}x${n}/apps/sup-eirb-studio.png"
done
install -Dm644 "$repo/packaging/icons/sup-eirb.svg" "$HOME/.local/share/icons/hicolor/scalable/apps/sup-eirb-studio.svg"
entry="$HOME/.local/share/applications/sup-eirb-studio.desktop"
cat > "$entry" <<DESKTOP
[Desktop Entry]
Type=Application
Name=Sup-Eirb Studio
GenericName=Super Resolution
Comment=AI Real-Time Super Resolution
Exec=$repo/launch.sh
Path=$repo
Icon=sup-eirb-studio
Terminal=false
Categories=Graphics;
Keywords=super-resolution;upscaling;AI;gaming;
StartupNotify=true
StartupWMClass=Sup-Eirb
DESKTOP
chmod +x "$entry"
desktop="$(xdg-user-dir DESKTOP 2>/dev/null || echo "$HOME/Desktop")"
if [[ -d "$desktop" ]]; then
  install -m755 "$entry" "$desktop/sup-eirb-studio.desktop"
  gio set "$desktop/sup-eirb-studio.desktop" metadata::trusted true 2>/dev/null || true
fi
gtk-update-icon-cache -q "$HOME/.local/share/icons/hicolor" 2>/dev/null || true
update-desktop-database "$HOME/.local/share/applications" 2>/dev/null || true
echo "Sup-Eirb Studio installé (menu des applications et bureau)."
