#!/usr/bin/env bash
# Download the two audio datasets (both open, no sign-up). wget -c resumes if the connection drops.
#   bash scripts/download_audio.sh            # both
#   bash scripts/download_audio.sh itw        # only In-the-Wild
#   bash scripts/download_audio.sh asvspoof   # only ASVspoof 2019 LA
set -euo pipefail
cd "$(dirname "$0")/.."
RAW="${RAW:-data/raw}"   # where datasets end up      (override: RAW=/kaggle/working/raw)
DL="${DL:-$RAW}"          # where zips are downloaded   (override: DL=/tmp, keeps zips off a small disk)
mkdir -p "$RAW" "$DL"
want="${1:-all}"

if [[ "$want" == all || "$want" == itw ]]; then
  echo "== In-the-Wild (evaluation set: real-world celebrity/politician voice deepfakes)"
  wget -c -O "$DL/release_in_the_wild.zip" \
    https://huggingface.co/datasets/mueller91/In-The-Wild/resolve/main/release_in_the_wild.zip
  unzip -q -n "$DL/release_in_the_wild.zip" -d "$RAW"
  rm "$DL/release_in_the_wild.zip"
fi

if [[ "$want" == all || "$want" == asvspoof ]]; then
  echo "== ASVspoof 2019 LA (training set: 19 known TTS / voice-conversion attacks)"
  wget -c -O "$DL/LA.zip" https://datashare.ed.ac.uk/bitstream/handle/10283/3336/LA.zip
  unzip -q -n "$DL/LA.zip" -d "$RAW"
  rm "$DL/LA.zip"
fi
echo "done"
