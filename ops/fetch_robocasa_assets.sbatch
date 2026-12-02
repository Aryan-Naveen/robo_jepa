#!/bin/bash
#SBATCH --job-name=rj_assets
#SBATCH --partition=pi_paris
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/orcd/pool/006/yutong12/robojepa/logs/assets_%j.log
#
# RoboCasa kitchen assets, fetched directly from the Box links that
# robocasa/scripts/download_kitchen_assets.py resolves, into the shared pool.
# Independent of the conda environment: the package's assets directory is
# symlinked at this location once the environment exists.
#
# Layout reproduces what the script would produce under models/assets/:
#   textures/  generative_textures/  fixtures/
#   objects/objaverse/  objects/aigen_objs/  objects/lightwheel/
# Nothing is deleted; an existing target folder is left alone and reported.
set -uo pipefail

ASSETS=/orcd/pool/007/paris_shared/yutong12/robojepa/robocasa_assets
STAGE="$ASSETS/_zips"
mkdir -p "$ASSETS/objects" "$STAGE"

echo "=== $(date) start on $(hostname) ==="
df -h /orcd/pool/007/paris_shared | tail -1

# name|box_shared_id|extract_dir_relative_to_ASSETS|expected_top_dir
SPECS=(
  "textures|4i85ileasdvstmlln5sbvzptz7keuoy1|.|textures"
  "generative_textures|ebaad09k82tmfmlq6ohdkmrh8izl9vn5|.|generative_textures"
  "fixtures|idbncsadpnaz1jfl4i6m8qejawk7p9pi|.|fixtures"
  "objaverse|03eionyo8fk3a9dsksq9jb8du5lqfw8h|objects|objaverse"
  "aigen_objs|nwi1vrn5pgbo95kushkasa3nx1i012ff|objects|aigen_objs"
  "lightwheel|vckqvvkh1z8t69k8qcpcmee6k66stii4|objects|lightwheel"
)

echo "--- downloading ${#SPECS[@]} archives in parallel ---"
pids=()
for spec in "${SPECS[@]}"; do
  IFS='|' read -r name sid sub top <<< "$spec"
  url="https://utexas.box.com/shared/static/${sid}.zip"
  out="$STAGE/${name}.zip"
  if [ -s "$out" ]; then echo "[$name] zip already staged ($(du -h "$out" | cut -f1))"; continue; fi
  (
    code=$(curl -sL --retry 3 --retry-delay 5 --max-time 3600 \
                -o "$out.part" -w "%{http_code}" "$url")
    sz=$(stat -c %s "$out.part" 2>/dev/null || echo 0)
    if [ "$code" = "200" ] && [ "$sz" -gt 1000000 ]; then
      mv "$out.part" "$out"
      echo "[$name] ok http=$code $(numfmt --to=iec "$sz")"
    else
      echo "[$name] FAILED http=$code bytes=$sz (left as $out.part)"
    fi
  ) &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done

echo "--- staged archives ---"
ls -la "$STAGE"
du -sh "$STAGE"

echo "--- extracting to the layout the script would produce ---"
for spec in "${SPECS[@]}"; do
  IFS='|' read -r name sid sub top <<< "$spec"
  zip="$STAGE/${name}.zip"
  dest="$ASSETS/$sub"
  [ -s "$zip" ] || { echo "[$name] no archive, skipping"; continue; }
  if [ -d "$dest/$top" ]; then
    echo "[$name] $dest/$top already present, left untouched"
    continue
  fi
  mkdir -p "$dest"
  echo "[$name] unzip -> $dest"
  unzip -q -n "$zip" -d "$dest" && echo "[$name] extracted" || echo "[$name] UNZIP FAILED"
done

echo "--- result ---"
for d in textures generative_textures fixtures objects/objaverse objects/aigen_objs objects/lightwheel; do
  printf "%-26s " "$d"
  if [ -d "$ASSETS/$d" ]; then
    echo "$(du -sh "$ASSETS/$d" | cut -f1)  files=$(find "$ASSETS/$d" -type f | wc -l)"
  else
    echo "MISSING"
  fi
done
echo "--- totals ---"
du -sh "$ASSETS"
df -h /orcd/pool/007/paris_shared | tail -1
echo "=== $(date) done ==="
