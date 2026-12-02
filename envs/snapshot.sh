#!/bin/bash
# Freeze the code that queued jobs will run, so later edits to the checkout cannot change them mid-wave.
#   RJ_CODE=$(envs/snapshot.sh <label>) envs/fast_arms.sh "0 1 2" t1b_n128
# Copies the checkout (no results/, models/, logs/, .git) to ~/robo_jepa_snap/<time>-<label>/ and records the
# commit and the uncommitted diff there. Each trial's commands.json points into the snapshot it ran from.
set -euo pipefail
MAIN="$(cd "$(dirname "$0")/.." && pwd)"
dest="$HOME/robo_jepa_snap/$(date +%Y%m%d-%H%M%S)-${1:-snap}"
mkdir -p "$dest"
rsync -a --exclude /results --exclude /models --exclude /logs --exclude /outputs --exclude /data --exclude /.git --exclude /reports --exclude __pycache__ "$MAIN/" "$dest/"
(cd "$dest" && PYTHONPATH="$dest" python -c "import app.robo_jepa.world_model, experiments.instrument") >&2  # the copy must import
{ echo "commit $(git -C "$MAIN" rev-parse HEAD)"; echo "branch $(git -C "$MAIN" rev-parse --abbrev-ref HEAD)"; } > "$dest/SNAPSHOT_INFO"
git -C "$MAIN" diff HEAD > "$dest/SNAPSHOT_uncommitted.patch"
echo "$dest"
