#!/usr/bin/env bash
# DFDC needs a sign-in, so this script does not fetch the 50 big parts itself.
#
# Route A (try first, Kaggle):
#   1. kaggle.com account with a VERIFIED PHONE NUMBER (unverified accounts get 403 errors).
#   2. Open kaggle.com/competitions/deepfake-detection-challenge -> Rules -> accept.
#   3. Kaggle -> Settings -> API -> "Create New Token" -> save kaggle.json to ~/.kaggle/
#   4. bash scripts/dfdc_prepare.sh sample      # small labelled sample, for testing our pipeline
#   5. On the competition's Data tab, download training parts dfdc_train_part_N.zip
#      (about 10 GB each) into data/raw/DFDC/zips/
#
# Route B (official, Meta): ai.meta.com/datasets/dfdc -> needs an AWS account ID and sign-up.
#
#   bash scripts/dfdc_prepare.sh unpack         # unzip every part in data/raw/DFDC/zips/
set -euo pipefail
cd "$(dirname "$0")/.."
DFDC=data/raw/DFDC
mkdir -p "$DFDC/zips"

case "${1:-}" in
  sample)
    kaggle competitions download -c deepfake-detection-challenge -p "$DFDC"
    unzip -q -n "$DFDC/deepfake-detection-challenge.zip" -d "$DFDC"
    rm "$DFDC/deepfake-detection-challenge.zip"
    ;;
  unpack)
    shopt -s nullglob
    for z in "$DFDC"/zips/dfdc_train_part_*.zip; do
      echo "unpacking $(basename "$z")"
      unzip -q -n "$z" -d "$DFDC"
    done
    ;;
  *)
    echo "usage: bash scripts/dfdc_prepare.sh sample|unpack"; exit 1 ;;
esac
echo "done"
