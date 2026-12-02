#!/bin/bash
#SBATCH --job-name=rj_env2
#SBATCH --partition=pi_paris
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/orcd/pool/006/yutong12/robojepa/logs/env2_%j.log
#
# Build the simulator environment from experiments/environment-cu128.yml, with
# the two git+https requirements redirected to local source trees unpacked from
# GitHub archive tarballs at the SAME pinned commits:
#   robosuite 5ce6643f3092639d08f7b0f90ed1c6a84f50552c
#   robocasa  456174f62b89b8fca99eaaf33949c29fec9cfc2a
# Reason: `pip install git+https://...` hangs on this cluster — a robosuite
# clone ran 27 minutes without finishing, because the repo is ~645 MB. The
# archive of a single commit is 260 MB and downloads in under a minute. The
# installed code is identical; only the transport differs, and the commit is
# pinned either way.
#
# The canonical yml is never edited: it is copied and rewritten per build, so
# there is one source of truth for the 152 pins.
set -euo pipefail

REPO=/orcd/pool/006/yutong12/robojepa/repo/robo_jepa
VENDOR=/orcd/pool/006/yutong12/robojepa/vendor
TARGET=/orcd/pool/006/yutong12/sw/envs/robojepa-sim
LOGDIR=/orcd/pool/006/yutong12/robojepa/logs
mkdir -p "$LOGDIR"

echo "=== $(date) start on $(hostname), $(nproc) cores visible ==="

if [ -f "$TARGET/.rj_complete" ]; then
  echo "already complete: $TARGET"; exit 0
fi

# Never delete: move an incomplete previous attempt aside.
if [ -e "$TARGET" ]; then
  ASIDE="${TARGET}.partial_$(date +%Y%m%d_%H%M%S)"
  mv "$TARGET" "$ASIDE"
  echo "moved incomplete previous env aside: $ASIDE"
fi

SRC_YML="$REPO/experiments/environment-cu128.yml"
GEN_YML="$LOGDIR/environment-cu128-local.${SLURM_JOB_ID:-manual}.yml"
sed -e "s|robosuite @ git+https://github.com/ARISE-Initiative/robosuite@5ce6643f3092639d08f7b0f90ed1c6a84f50552c|robosuite @ file://$VENDOR/robosuite-src|" \
    -e "s|robocasa @ git+https://github.com/robocasa/robocasa@456174f62b89b8fca99eaaf33949c29fec9cfc2a|robocasa @ file://$VENDOR/robocasa-src|" \
    "$SRC_YML" > "$GEN_YML"

echo "--- substitutions applied (must be 2) ---"
grep -nE "robosuite|robocasa" "$GEN_YML" || true
if grep -q "git+https" "$GEN_YML"; then
  echo "ERROR: a git+https requirement survived the rewrite; aborting"; grep -n "git+https" "$GEN_YML"; exit 1
fi
for d in robosuite-src robocasa-src; do
  [ -f "$VENDOR/$d/setup.py" ] || { echo "ERROR: $VENDOR/$d/setup.py missing"; exit 1; }
done

module load miniforge/26.7.2-0
echo "--- conda env create ---"
date
conda env create --prefix "$TARGET" --file "$GEN_YML" --yes
echo "--- conda rc=$? ---"
date

echo "--- sageattention (not in the yml) ---"
"$TARGET/bin/pip" install --no-deps --no-input sageattention==1.0.6

echo "--- verify ---"
"$TARGET/bin/python" - <<'PY'
import importlib.metadata as md
for p in ["torch","mujoco","robosuite","robocasa","sageattention","numpy","gymnasium","h5py","imageio"]:
    try:
        print("%-14s %s" % (p, md.version(p)))
    except Exception:
        print("%-14s MISSING" % p)
import torch
print("torch cuda", torch.version.cuda)
PY

touch "$TARGET/.rj_complete"
cp "$GEN_YML" "$TARGET/.rj_environment.yml"
echo "=== DONE $(date) ==="
