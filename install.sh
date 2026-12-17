#!/usr/bin/env bash
# Installation de Sup-Eirb Studio sous Linux (x86-64), pour l'utilisateur courant.
#
#   bash install.sh                        télécharge l'AppImage de la release et l'installe
#   bash install.sh --file Sup-Eirb.AppImage   installe une AppImage déjà téléchargée
#   bash install.sh --yes                  accepte les paquets système manquants et le pack GPU NVIDIA
#   bash install.sh --uninstall            désinstalle
#
# Facultatif : l'AppImage se lance aussi directement (double-clic).  Ce script ajoute
# l'application au menu et au bureau, l'extrait (aucun besoin de FUSE), vérifie les
# bibliothèques système et ne propose d'installer que celles qui manquent (gestionnaire
# de paquets officiel de la distribution, avec confirmation), propose le pack GPU NVIDIA
# si une carte NVIDIA est présente, puis lance un diagnostic.  Réexécutable sans risque.
set -euo pipefail

REPO="ElidomMa/Sup-Eirb"
TAG="${SUP_EIRB_TAG:-v0.2.0}"
BASE_URL="https://github.com/$REPO/releases/download/$TAG"
PREFIX="${XDG_DATA_HOME:-$HOME/.local/share}/sup-eirb-studio"
APPS="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
ICONS="${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor/256x256/apps"
ENTRY="$APPS/sup-eirb-studio.desktop"

file="" assume_yes=0 uninstall=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --file) file="$(realpath "$2")"; shift 2 ;;
    --yes|-y) assume_yes=1; shift ;;
    --uninstall) uninstall=1; shift ;;
    -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
    *) echo "Option inconnue : $1" >&2; exit 2 ;;
  esac
done

say() { printf '\033[1m%s\033[0m\n' "$*"; }
fail() { printf '\033[31mErreur : %s\033[0m\n' "$*" >&2; exit 1; }
ask() { [[ $assume_yes -eq 1 ]] && return 0; read -r -p "$1 [o/N] " r; [[ "$r" =~ ^[oOyY] ]]; }
desktop_dir() { xdg-user-dir DESKTOP 2>/dev/null || echo "$HOME/Desktop"; }
SUDO=""; [[ $(id -u) -ne 0 ]] && SUDO=sudo   # conteneur ou session root : pas de sudo

if [[ $uninstall -eq 1 ]]; then
  rm -rf "$PREFIX" "$ENTRY" "$(desktop_dir)/sup-eirb-studio.desktop" "$ICONS/sup-eirb-studio.png"
  say "Sup-Eirb Studio désinstallé (sessions et réglages conservés dans ~/.local/share/Sup-Eirb)."
  exit 0
fi

# 1. Système
[[ "$(uname -s)" == Linux ]] || fail "ce script est destiné à Linux (Windows : install.ps1, macOS : install-macos.sh)."
[[ "$(uname -m)" == x86_64 ]] || fail "processeur $(uname -m) non pris en charge (x86-64 requis)."
glibc=$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{print $2}'); glibc=${glibc:-0}
if [[ "$(printf '%s\n2.35\n' "$glibc" | sort -V | head -1)" != 2.35 ]]; then
  fail "glibc $glibc trop ancienne (2.35 requise : Ubuntu 22.04, Debian 12, Fedora 36 ou plus récent)."
fi
. /etc/os-release 2>/dev/null || true
say "Système : ${PRETTY_NAME:-Linux} (glibc $glibc)"

# 2. AppImage : fichier fourni ou téléchargement depuis la release GitHub (HTTPS, SHA-256 vérifié)
work="$(mktemp -d)"; trap 'rm -rf "$work"' EXIT
if [[ -z "$file" ]]; then
  command -v curl >/dev/null || fail "curl est requis pour télécharger (ou utilisez --file)."
  say "Téléchargement de Sup-Eirb.AppImage ($TAG)…"
  curl -fL --progress-bar -o "$work/Sup-Eirb.AppImage" "$BASE_URL/Sup-Eirb.AppImage" \
    || fail "téléchargement impossible ($BASE_URL). Téléchargez l'AppImage depuis https://github.com/$REPO/releases puis relancez avec --file."
  file="$work/Sup-Eirb.AppImage"
  if curl -fsL -o "$work/SHA256SUMS.txt" "$BASE_URL/SHA256SUMS.txt"; then
    expected=$(awk '/Sup-Eirb.AppImage$/ {print $1}' "$work/SHA256SUMS.txt")
    [[ -n "$expected" && "$(sha256sum "$file" | cut -d' ' -f1)" == "$expected" ]] \
      || fail "empreinte SHA-256 incorrecte : fichier corrompu, relancez l'installation."
    say "Empreinte SHA-256 vérifiée."
  fi
fi
[[ -f "$file" ]] || fail "fichier introuvable : $file"

# 3. Extraction (aucun besoin de FUSE / libfuse2), remplacement atomique d'une version précédente
chmod +x "$file"
(cd "$work" && "$file" --appimage-extract >/dev/null) || fail "extraction de l'AppImage impossible."
mkdir -p "$(dirname "$PREFIX")"
rm -rf "$PREFIX.old"; [[ -d "$PREFIX" ]] && mv "$PREFIX" "$PREFIX.old"
mv "$work/squashfs-root" "$PREFIX" && rm -rf "$PREFIX.old"
say "Application installée dans $PREFIX"

# 4. Bibliothèques système manquantes, pour les composants indispensables (Qt, affichage X11,
#    ONNX Runtime CPU) ; les modules facultatifs (CUDA, TensorRT, thèmes GTK) sont ignorés, ainsi
#    que les bibliothèques déjà embarquées sous un nom haché.
shopt -s globstar nullglob
essential=("$PREFIX"/**/libQt6{Core,Gui,Widgets,DBus,XcbQpa,OpenGL}.so.6 "$PREFIX"/**/platforms/libqxcb.so
           "$PREFIX"/**/libonnxruntime.so.*)
known_libs=$(/sbin/ldconfig -p 2>/dev/null || ldconfig -p 2>/dev/null || true)
# Même recherche qu'à l'exécution : le lanceur PyInstaller ajoute _internal au chemin.
bundle="$PREFIX/usr/bin/_internal"
mapfile -t missing < <({ for lib in "${essential[@]}"; do LD_LIBRARY_PATH="$bundle" ldd "$lib" 2>/dev/null; done \
                         | awk '/not found/ {print $1}' | grep -vE -- '-[0-9a-f]{8}\.so'
                       # chargées dynamiquement (ctypes) par la capture X11 : invisibles pour ldd
                       for lib in libX11.so.6 libXext.so.6 libXfixes.so.3 libXcomposite.so.1; do
                         [[ "$known_libs" == *"$lib ("* ]] || echo "$lib"; done } | sort -u)
if [[ ${#missing[@]} -gt 0 ]]; then
  say "Bibliothèques système manquantes : ${missing[*]}"
  declare -A apt=( [libGL.so.1]=libgl1 [libEGL.so.1]=libegl1 [libOpenGL.so.0]=libopengl0
    [libfontconfig.so.1]=libfontconfig1 [libxkbcommon.so.0]=libxkbcommon0
    [libxkbcommon-x11.so.0]=libxkbcommon-x11-0 [libdbus-1.so.3]=libdbus-1-3
    [libglib-2.0.so.0]=libglib2.0-0 [libX11-xcb.so.1]=libx11-xcb1 [libxcb-cursor.so.0]=libxcb-cursor0
    [libxcb-icccm.so.4]=libxcb-icccm4 [libxcb-image.so.0]=libxcb-image0 [libxcb-keysyms.so.1]=libxcb-keysyms1
    [libxcb-randr.so.0]=libxcb-randr0 [libxcb-render-util.so.0]=libxcb-render-util0
    [libxcb-shape.so.0]=libxcb-shape0 [libxcb-xkb.so.1]=libxcb-xkb1 [libXcomposite.so.1]=libxcomposite1
    [libXfixes.so.3]=libxfixes3 [libXext.so.6]=libxext6 [libXtst.so.6]=libxtst6 [libgomp.so.1]=libgomp1
    [libX11.so.6]=libx11-6 [libxcb.so.1]=libxcb1 [libxcb-render.so.0]=libxcb-render0 [libxcb-shm.so.0]=libxcb-shm0
    [libxcb-sync.so.1]=libxcb-sync1 [libxcb-xfixes.so.0]=libxcb-xfixes0 [libxcb-glx.so.0]=libxcb-glx0
    [libxcb-util.so.1]=libxcb-util1 [libfreetype.so.6]=libfreetype6 [libpng16.so.16]=libpng16-16
    [libexpat.so.1]=libexpat1 [libharfbuzz.so.0]=libharfbuzz0b [libwayland-client.so.0]=libwayland-client0
    [libdrm.so.2]=libdrm2 )
  declare -A dnf=( [libGL.so.1]=libglvnd-glx [libEGL.so.1]=libglvnd-egl [libOpenGL.so.0]=libglvnd-opengl
    [libfontconfig.so.1]=fontconfig [libxkbcommon.so.0]=libxkbcommon [libxkbcommon-x11.so.0]=libxkbcommon-x11
    [libdbus-1.so.3]=dbus-libs [libglib-2.0.so.0]=glib2 [libX11-xcb.so.1]=libX11-xcb
    [libxcb-cursor.so.0]=xcb-util-cursor [libxcb-icccm.so.4]=xcb-util-wm [libxcb-image.so.0]=xcb-util-image
    [libxcb-keysyms.so.1]=xcb-util-keysyms [libxcb-render-util.so.0]=xcb-util-renderutil
    [libXcomposite.so.1]=libXcomposite [libXfixes.so.3]=libXfixes [libXext.so.6]=libXext
    [libXtst.so.6]=libXtst [libgomp.so.1]=libgomp
    [libX11.so.6]=libX11 [libxcb.so.1]=libxcb [libfreetype.so.6]=freetype [libpng16.so.16]=libpng
    [libexpat.so.1]=expat [libharfbuzz.so.0]=harfbuzz [libwayland-client.so.0]=libwayland-client [libdrm.so.2]=libdrm )
  pkgs=() cmd=() update=()
  if command -v apt-get >/dev/null; then
    for l in "${missing[@]}"; do [[ -n "${apt[$l]:-}" ]] && pkgs+=("${apt[$l]}"); done
    cmd=($SUDO apt-get install -y --no-install-recommends); update=($SUDO apt-get update -qq)
  elif command -v dnf >/dev/null; then
    for l in "${missing[@]}"; do [[ -n "${dnf[$l]:-}" ]] && pkgs+=("${dnf[$l]}"); done
    cmd=($SUDO dnf install -y)
  fi
  if [[ ${#pkgs[@]} -gt 0 ]] && ask "Installer avec le gestionnaire de paquets : ${pkgs[*]} ?"; then
    { [[ ${#update[@]} -eq 0 ]] || "${update[@]}"; } && "${cmd[@]}" $(printf '%s\n' "${pkgs[@]}" | sort -u) || say "Installation des paquets échouée : installez-les manuellement."
  else
    say "Installez ces bibliothèques avec le gestionnaire de paquets de votre distribution."
  fi
fi

# 5. Pack GPU NVIDIA facultatif (bibliothèques CUDA officielles depuis PyPI, ≈ 1,1 Go) :
#    sans lui, les modèles s'exécutent sur le CPU (beaucoup plus lent).
pack="${XDG_DATA_HOME:-$HOME/.local/share}/Sup-Eirb/gpu-runtime/.complete"
driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || true)"
[[ "$driver" =~ ^[0-9]+\. ]] || driver=""   # nvidia-smi présent mais pilote non chargé
if [[ -n "$driver" && ! -f "$pack" ]]; then
  if (( ${driver%%.*} < 580 )); then
    say "Carte NVIDIA détectée, pilote $driver : mettez le pilote à jour (≥ 580) pour l'accélération GPU."
  elif ask "Carte NVIDIA détectée (pilote $driver) : télécharger le pack GPU (≈ 1,1 Go) ?"; then
    "$PREFIX/AppRun" --install-gpu-pack || say "Pack GPU non installé : installable plus tard depuis la page Modèles."
  fi
fi

# 6. Menu des applications, icône et raccourci sur le bureau
mkdir -p "$APPS" "$ICONS"
cp "$PREFIX/sup-eirb.png" "$ICONS/sup-eirb-studio.png"
cat > "$ENTRY" <<DESKTOP
[Desktop Entry]
Type=Application
Name=Sup-Eirb Studio
GenericName=Super Resolution
Comment=AI Real-Time Super Resolution
Exec="$PREFIX/AppRun"
Icon=sup-eirb-studio
Terminal=false
Categories=Graphics;
Keywords=super-resolution;upscaling;AI;gaming;
StartupNotify=true
StartupWMClass=Sup-Eirb
DESKTOP
chmod +x "$ENTRY"
desk="$(desktop_dir)"
if [[ -d "$desk" ]]; then
  install -m755 "$ENTRY" "$desk/sup-eirb-studio.desktop"
  gio set "$desk/sup-eirb-studio.desktop" metadata::trusted true 2>/dev/null || true
fi
update-desktop-database "$APPS" 2>/dev/null || true
gtk-update-icon-cache -q "$(dirname "$(dirname "$ICONS")")" 2>/dev/null || true

# 7. Diagnostic de compatibilité
say "Diagnostic :"
"$PREFIX/AppRun" --diagnose || true
say "Terminé : lancez « Sup-Eirb Studio » depuis le menu des applications ou le bureau."
say "(Ubuntu : au premier lancement depuis le bureau, clic droit > « Autoriser l'exécution ».)"
