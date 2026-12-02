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
# It also drops one pin that cannot install on this cluster:
#   rerun-sdk==0.22.1 ships ONLY manylinux_2_31 wheels and no sdist, while
#   Engaging runs glibc 2.28, so pip reports "no matching distribution" and the
#   lowest installable version is 0.23.4. The pin is not stale upstream - the
#   release exists and is not yanked - it is simply not portable to this glibc.
#   rerun-sdk is a visualization logger and nothing in the repo imports it
#   (`grep -rn "import rerun"` returns nothing), so it is dropped rather than
#   bumped, which keeps every remaining version identical to the canonical file.
#
# Every other pin was pre-flighted against PyPI for existence and for
# linux/x86_64 wheel compatibility with glibc 2.28; rerun-sdk was the only
# failure. One pin is yanked upstream but still installs because it is pinned
# exactly: av==18.1.0, yanked for a double free when decoding audio with custom
# channel layouts (upstream says use 18.1.1). This project decodes video, not
# audio, and changing a shared pin is a team decision, so it is left as written
# and reported instead.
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
    -e "/rerun-sdk==0.22.1/d" \
    "$SRC_YML" > "$GEN_YML"

echo "--- substitutions applied (must be 2) ---"
grep -nE "robosuite|robocasa" "$GEN_YML" || true
if grep -q "git+https" "$GEN_YML"; then
  echo "ERROR: a git+https requirement survived the rewrite; aborting"; grep -n "git+https" "$GEN_YML"; exit 1
fi
if grep -q "rerun-sdk" "$GEN_YML"; then
  echo "ERROR: rerun-sdk survived the drop; aborting"; exit 1
fi
echo "--- pin count: canonical $(grep -cE '^      - ' "$SRC_YML"), generated $(grep -cE '^      - ' "$GEN_YML") (expect one fewer) ---"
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
