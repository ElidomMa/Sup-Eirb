#!/usr/bin/env bash
# Construit dist/Sup-Eirb.AppImage (Linux x86-64) dans un environnement propre, sans PyTorch.
#   packaging/linux/build_appimage.sh [--with-cuda]
# --with-cuda : inclut les bibliothèques CUDA 12 / cuDNN 9 (≈ +1,5 Go) pour l'inférence GPU
# NVIDIA sans installation système ; sinon le GPU n'est utilisé que si elles sont présentes.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
root="$PWD"; build="$root/build/linux"; dist="$root/dist"
with_cuda="${1:-}"
need_gb=3; [[ "$with_cuda" == "--with-cuda" ]] && need_gb=7
avail=$(df --output=avail -BG "$root" | tail -1 | tr -dc 0-9)
[[ "$avail" -lt "$need_gb" ]] && { echo "Espace disque insuffisant ($avail Go < $need_gb Go)."; exit 1; }
mkdir -p "$build" "$dist"
python3 -m venv "$build/venv"
"$build/venv/bin/pip" install --no-cache-dir -q --upgrade pip
"$build/venv/bin/pip" install --no-cache-dir -q -r requirements-app.txt "pyinstaller>=6.11"
if [[ "$with_cuda" == "--with-cuda" ]]; then
  "$build/venv/bin/pip" install --no-cache-dir -q "nvidia-cudnn-cu12==9.*" "nvidia-cublas-cu12==12.*" \
      "nvidia-cufft-cu12==11.*" "nvidia-curand-cu12==10.*" "nvidia-cuda-runtime-cu12==12.*" \
      "nvidia-cuda-nvrtc-cu12==12.*"
fi
"$build/venv/bin/pyinstaller" --noconfirm --clean --distpath "$build/pyinstaller" \
    --workpath "$build/work" packaging/sup-eirb.spec
appdir="$build/AppDir"; rm -rf "$appdir"; mkdir -p "$appdir/usr/bin" "$appdir/usr/lib"
cp -a "$build/pyinstaller/Sup-Eirb/." "$appdir/usr/bin/"
# libxcb-cursor : requis par Qt ≥ 6.5 (plugin xcb), absent de certaines distributions.
for lib in libxcb-cursor.so.0; do
  path=$(ldconfig -p | awk -v l="$lib" '$1==l {print $NF; exit}')
  [[ -n "$path" ]] && cp -L "$path" "$appdir/usr/lib/"
done
cp packaging/sup-eirb.png "$appdir/sup-eirb.png"
cat > "$appdir/sup-eirb.desktop" <<DESKTOP
[Desktop Entry]
Type=Application
Name=Sup-Eirb
Comment=Super-résolution de jeux en temps réel
Exec=Sup-Eirb
Icon=sup-eirb
Categories=Game;Graphics;
DESKTOP
cat > "$appdir/AppRun" <<'APPRUN'
#!/bin/sh
here="$(dirname "$(readlink -f "$0")")"
export LD_LIBRARY_PATH="$here/usr/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$here/usr/bin/Sup-Eirb" "$@"
APPRUN
chmod +x "$appdir/AppRun"
# appimagetool : version stable épinglée, empreinte SHA-256 publiée par GitHub vérifiée.
tool="$build/appimagetool-1.9.1"
tool_sha256=ed4ce84f0d9caff66f50bcca6ff6f35aae54ce8135408b3fa33abfc3cb384eb0
if [[ ! -x "$tool" ]] || ! echo "$tool_sha256  $tool" | sha256sum -c --quiet; then
  curl -sSL -o "$tool.part" https://github.com/AppImage/appimagetool/releases/download/1.9.1/appimagetool-x86_64.AppImage
  echo "$tool_sha256  $tool.part" | sha256sum -c --quiet || { echo "appimagetool : empreinte incorrecte"; rm -f "$tool.part"; exit 1; }
  mv "$tool.part" "$tool"; chmod +x "$tool"
fi
ARCH=x86_64 "$tool" --appimage-extract-and-run --no-appstream "$appdir" "$dist/Sup-Eirb.AppImage"
rm -rf "$build/work"
ls -lh "$dist/Sup-Eirb.AppImage"
