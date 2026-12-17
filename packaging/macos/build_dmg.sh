#!/usr/bin/env bash
# Construit dist/Sup-Eirb.dmg (macOS, architecture de la machine de construction).
# Application non signée ni notarisée : au premier lancement, clic droit > Ouvrir.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
build=build/macos; mkdir -p "$build" dist
python3 -m venv "$build/venv"
"$build/venv/bin/pip" install --no-cache-dir -q --upgrade pip
"$build/venv/bin/pip" install --no-cache-dir -q -r requirements-app.txt "pyinstaller>=6.11"
"$build/venv/bin/pyinstaller" --noconfirm --clean --distpath "$build/pyinstaller" \
    --workpath "$build/work" packaging/sup-eirb.spec
staging="$build/dmg"; rm -rf "$staging"; mkdir -p "$staging"
cp -R "$build/pyinstaller/Sup-Eirb.app" "$staging/"
ln -s /Applications "$staging/Applications"
hdiutil create -volname "Sup-Eirb Studio" -srcfolder "$staging" -ov -format UDZO dist/Sup-Eirb.dmg
ls -lh dist/Sup-Eirb.dmg
