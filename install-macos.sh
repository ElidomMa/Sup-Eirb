#!/usr/bin/env bash
# Installation de Sup-Eirb Studio sous macOS (Apple Silicon ou Intel).
#
#   bash install-macos.sh                      télécharge le DMG adapté au processeur et l'installe
#   bash install-macos.sh --file Sup-Eirb.dmg  installe un DMG déjà téléchargé
#   bash install-macos.sh --yes                sans questions
#
# Facultatif : le DMG s'installe aussi en glissant l'application dans Applications.  Ce script
# choisit le bon DMG (arm64 / x86_64), vérifie son SHA-256, copie l'application dans
# /Applications (ou ~/Applications), retire l'attribut de quarantaine avec votre accord
# (application non signée : sinon macOS bloque le premier lancement) et affiche le diagnostic.
# Réexécutable : une nouvelle exécution remplace la version installée.
set -euo pipefail

REPO="ElidomMa/Sup-Eirb"
TAG="${SUP_EIRB_TAG:-v0.1.0-alpha}"
BASE_URL="https://github.com/$REPO/releases/download/$TAG"
file="" assume_yes=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --file) file="$2"; shift 2 ;;
    --yes|-y) assume_yes=1; shift ;;
    -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
    *) echo "Option inconnue : $1" >&2; exit 2 ;;
  esac
done
say() { printf '\033[1m%s\033[0m\n' "$*"; }
fail() { printf '\033[31mErreur : %s\033[0m\n' "$*" >&2; exit 1; }
ask() { [[ $assume_yes -eq 1 ]] && return 0; read -r -p "$1 [o/N] " r; [[ "$r" =~ ^[oOyY] ]]; }

[[ "$(uname -s)" == Darwin ]] || fail "ce script est destiné à macOS."
version=$(sw_vers -productVersion)
# ScreenCaptureKit (capture de fenêtres) : macOS 12.3 ou plus récent.
[[ "$(printf '%s\n12.3\n' "$version" | sort -V | head -1)" == 12.3 ]] || fail "macOS $version trop ancien (12.3 requis)."
case "$(uname -m)" in
  arm64) dmg=Sup-Eirb-macOS-AppleSilicon.dmg ;;
  x86_64) dmg=Sup-Eirb-macOS-Intel.dmg
          # Mac Apple Silicon sous Rosetta : préférer la version native.
          [[ "$(sysctl -n sysctl.proc_translated 2>/dev/null || echo 0)" == 1 ]] && dmg=Sup-Eirb-macOS-AppleSilicon.dmg ;;
  *) fail "processeur $(uname -m) non pris en charge." ;;
esac
say "Système : macOS $version ($(uname -m)) → $dmg"

work="$(mktemp -d)"; mount="$work/mnt"
cleanup() { hdiutil detach "$mount" -quiet 2>/dev/null || true; rm -rf "$work"; }
trap cleanup EXIT
if [[ -z "$file" ]]; then
  say "Téléchargement de $dmg ($TAG)…"
  curl -fL --progress-bar -o "$work/$dmg" "$BASE_URL/$dmg" \
    || fail "téléchargement impossible. Téléchargez $dmg depuis https://github.com/$REPO/releases puis relancez avec --file."
  file="$work/$dmg"
  if curl -fsL -o "$work/SHA256SUMS.txt" "$BASE_URL/SHA256SUMS.txt"; then
    expected=$(awk -v f="$dmg" '$2 ~ f"$" {print $1}' "$work/SHA256SUMS.txt")
    [[ -n "$expected" && "$(shasum -a 256 "$file" | cut -d' ' -f1)" == "$expected" ]] \
      || fail "empreinte SHA-256 incorrecte : fichier corrompu, relancez l'installation."
    say "Empreinte SHA-256 vérifiée."
  fi
fi
[[ -f "$file" ]] || fail "fichier introuvable : $file"

mkdir -p "$mount"
hdiutil attach "$file" -nobrowse -readonly -mountpoint "$mount" -quiet || fail "impossible d'ouvrir le DMG."
target=/Applications
[[ -w "$target" ]] || { target="$HOME/Applications"; mkdir -p "$target"; }
rm -rf "$target/Sup-Eirb.app"
cp -R "$mount/Sup-Eirb.app" "$target/"
say "Application installée : $target/Sup-Eirb.app"

if xattr -p com.apple.quarantine "$target/Sup-Eirb.app" >/dev/null 2>&1; then
  if ask "Application non signée : retirer l'attribut de quarantaine pour autoriser son lancement ?"; then
    xattr -dr com.apple.quarantine "$target/Sup-Eirb.app"
  else
    say "Au premier lancement : clic droit sur Sup-Eirb > Ouvrir, puis confirmer."
  fi
fi

say "Diagnostic :"
"$target/Sup-Eirb.app/Contents/MacOS/Sup-Eirb" --diagnose || true
say "Terminé : lancez Sup-Eirb depuis Applications ou le Launchpad."
say "Au premier usage, autorisez « Enregistrement de l'écran » (Réglages Système > Confidentialité et sécurité)."
