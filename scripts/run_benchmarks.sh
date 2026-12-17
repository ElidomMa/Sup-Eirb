#!/usr/bin/env bash
# Campagne de mesures de la version de présentation (≈ 2 h, écran, clavier et souris
# réservés aux tests : ne pas utiliser le PC pendant l'exécution).
#
#   scripts/run_benchmarks.sh [dossier de sortie]      (défaut : artifacts/performance/presentation)
#   ETAPES="natif qualite xonotic warfork endurance" scripts/run_benchmarks.sh
#
# 1. natif     : FPS natifs de Xonotic (démo officielle) aux résolutions d'entrée et de sortie.
# 2. qualite   : qualité visuelle face au rendu natif (images réellement rendues par le jeu).
# 3. xonotic / warfork : chaque modèle de l'équipe et la bicubique, pour les 4 configurations,
#    1 minute de jeu réel en mode plein écran jouable (FPS, latences, CPU, GPU, mémoire).
# 4. endurance : 30 minutes, U-Net v2 x4 (480x270 -> 1920x1080), une capture toutes les 30 s.
set -u
cd "$(dirname "$0")/.."
out="${1:-artifacts/performance/presentation}"
steps="${ETAPES:-natif qualite xonotic warfork endurance}"
py=.venv/bin/python
mkdir -p "$out"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$out/campagne.log"; }

for step in $steps; do
  case $step in
    natif)
      log "FPS natifs Xonotic"
      SIZES="480x270 640x360 960x540 1280x720 1920x1080" scripts/native_fps_xonotic.sh \
        "${XONOTIC_DIR:-$HOME/Games/Xonotic}" "$out/natif_xonotic.jsonl" ;;
    qualite)
      log "Qualité visuelle face au rendu natif"
      timeout 3600 "$py" scripts/quality_xonotic.py --output "$out/qualite_xonotic.json" \
        || log "ÉCHEC qualité" ;;
    xonotic|warfork)
      # Première mesure de chaque jeu : contrôles interactifs complets et capture d'écran.
      checks="--screenshot docs/images/interface_$step.png"
      for cfg in "640x360 2" "960x540 2" "640x360 3" "480x270 4"; do
        read -r size scale <<<"$cfg"
        for method in U-Net "U-Net v2" SPAN EDSR Bicubique; do
          [[ $method == "U-Net v2" && $scale != 4 ]] && continue   # U-Net v2 : x4 seulement
          name="${step}_${method// /_}_x${scale}_${size}"
          log "$name"
          timeout 420 "$py" scripts/soak_test.py --game "$step" --size "$size" --method "$method" \
            --scale "$scale" --backend cuda --minutes 1 $checks --output "$out/$name.json" \
            >"$out/$name.log" 2>&1 || log "ÉCHEC $name (voir $out/$name.log)"
          checks="--no-checks --no-fallback"   # contrôles et secours : une fois par jeu
          sleep 5
        done
      done ;;
    endurance)
      log "Endurance 30 minutes"
      timeout 2700 "$py" scripts/soak_test.py --game xonotic --size 480x270 --method "U-Net v2" \
        --scale 4 --backend cuda --minutes 30 --record-rate 30 \
        --output "$out/endurance_xonotic_unetv2_x4_30min.json" >"$out/endurance.log" 2>&1 \
        || log "ÉCHEC endurance (voir $out/endurance.log)" ;;
  esac
done
log "Terminé"
