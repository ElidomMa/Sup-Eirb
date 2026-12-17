#!/usr/bin/env bash
# FPS natifs de Xonotic (démo officielle the-big-keybench, timedemo, vsync et plafond désactivés)
# à plusieurs résolutions, sur le GPU par défaut et sur le GPU NVIDIA (PRIME offload).
#   scripts/native_fps_xonotic.sh [dossier Xonotic] [sortie.jsonl]
#   GPUS="nvidia" SIZES="960x540 1920x1080" scripts/native_fps_xonotic.sh   (sous-ensemble)
set -uo pipefail
dir="${1:-$HOME/Games/Xonotic}"; out="${2:-artifacts/performance/native_xonotic.jsonl}"
user="$(mktemp -d)"   # configuration par défaut, identique pour chaque passe
mkdir -p "$(dirname "$out")"; : > "$out"
for gpu in ${GPUS:-defaut nvidia}; do
  env=(); [[ $gpu == nvidia ]] && env=(--setenv=__NV_PRIME_RENDER_OFFLOAD=1 --setenv=__GLX_VENDOR_LIBRARY_NAME=nvidia)
  for size in ${SIZES:-480x270 640x360 960x540 1280x720 1920x1080}; do
    w=${size%x*}; h=${size#*x}
    log=$(systemd-run --user --wait --pipe --collect "${env[@]}" --working-directory="$dir" \
          "$dir/xonotic-linux64-sdl" -userdir "$user" -benchmark demos/the-big-keybench \
          +vid_fullscreen 0 +vid_width "$w" +vid_height "$h" +vid_vsync 0 +cl_maxfps 0 +volume 0 2>&1)
    renderer=$(grep -m1 GL_RENDERER <<<"$log" | cut -d: -f2- | xargs)
    line=$(grep "one-second fps" <<<"$log" | tail -1)
    read -r frames _ seconds _ fps _ <<<"$line"
    read -r fmin favg fmax <<<"$(sed -E 's/.*min\/avg\/max: ([0-9]+) ([0-9]+) ([0-9]+).*/\1 \2 \3/' <<<"$line")"
    printf '{"gpu":"%s","renderer":"%s","resolution":"%s","frames":%s,"secondes":%s,"fps":%s,"fps_1s_min":%s,"fps_1s_moy":%s,"fps_1s_max":%s}\n' \
      "$gpu" "$renderer" "$size" "${frames:-null}" "${seconds:-null}" "${fps:-null}" "${fmin:-null}" "${favg:-null}" "${fmax:-null}" | tee -a "$out"
  done
done
rm -rf "$user"
