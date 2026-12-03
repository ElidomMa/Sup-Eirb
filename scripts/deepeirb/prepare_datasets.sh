#!/usr/bin/env bash
# Télécharge DIV2K (train/valid HR) et Flickr2K dans le dossier « datasets » voisin du dépôt
# (ou $SUP_EIRB_DATASETS) s'ils sont absents.
# Vérifie d'abord l'espace disque ; n'écrase rien.
set -euo pipefail
root="${SUP_EIRB_DATASETS:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)/datasets}"
mkdir -p "$root"; cd "$root"
avail=$(df --output=avail -BG "$root" | tail -1 | tr -dc 0-9)
[[ "$avail" -lt 30 ]] && { echo "Moins de 30 Go libres sur /data1 ($avail Go) : arrêt."; exit 1; }
get() { [[ -d "$2" ]] && { echo "$2 déjà présent"; return; }
        wget -q --show-progress -c "$1" -O "$2.zip" && unzip -q "$2.zip" && rm "$2.zip"; }
get https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip DIV2K_train_HR
get https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip DIV2K_valid_HR
if [[ ! -d Flickr2K ]]; then
  wget -q --show-progress -c https://cv.snu.ac.kr/research/EDSR/Flickr2K.tar && tar xf Flickr2K.tar && rm Flickr2K.tar
fi
du -sh "$root"/*
