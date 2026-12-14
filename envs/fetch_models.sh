#!/bin/bash
# Download released predictor checkpoints and the shared V-JEPA 2.1 ViT-G encoder into models/,
# in the layout `python -m experiments` expects. Resumable: re-run to continue a partial download.
#   bash envs/fetch_models.sh 100m 1b        # sizes to fetch (default: 22m 50m 100m 300m 1b)
set -euo pipefail
cd "$(dirname "$0")/.."
declare -A STEP=([22m]=150k [50m]=120k [100m]=150k [300m]=300k [1b]=300k [2b]=450k [4b]=450k [8b]=300k)
SIZES=("$@"); [ ${#SIZES[@]} -eq 0 ] && SIZES=(22m 50m 100m 300m 1b)
BASE=https://dl.fbaipublicfiles.com
mkdir -p models
get() { curl -fL --retry 5 --retry-delay 5 -C - -sS -o "$2" "$1" || [ $? -eq 33 ] || [ $? -eq 22 ]; }
for s in "${SIZES[@]}"; do
  d=models/wm-scaling-$s-norms
  mkdir -p "$d"
  cp configs/released/wm-$s/config.json "$d/config.json"
  f=cooldown_${s}_${STEP[$s]}.pth.tar
  echo "[$(date +%T)] $f"
  get "$BASE/robojepa/wm/wm-$s/$f" "$d/$f"
  ln -sfn ../vjepa2_1_vitG_384.pt "$d/encoder.pth.tar"
done
echo "[$(date +%T)] encoder (30 GB)"
get "$BASE/vjepa2/vjepa2_1_vitG_384.pt" models/vjepa2_1_vitG_384.pt
echo "[$(date +%T)] done"
ls -la models models/*/
