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
# It also drops two pins that cannot install on this cluster, for one reason:
#   rerun-sdk==0.22.1 ships ONLY manylinux_2_31 wheels and no sdist, while
#   Engaging runs glibc 2.28, so the lowest installable version here is 0.23.4.
#   The pin is not stale upstream - the release exists and is not yanked - it is
#   simply not portable to this glibc, which is why it installs elsewhere.
#   lerobot==0.3.3 then requires `rerun-sdk<0.23.0,>=0.21.0`, a range with no
#   glibc-2.28-compatible member, so lerobot 0.3.3 is itself uninstallable here
#   and dropping rerun-sdk alone does not help: pip just resolves the same
#   constraint through lerobot and fails again.
#   Neither package is imported anywhere in the repo. `import rerun` and
#   `import lerobot` both return nothing; the 277 "LeRobot" mentions are
#   documentation and dataset-format references, not uses of the library, and
#   the AV1 LeRobot videos are decoded by decord2, which is unaffected. So both
#   are dropped and every remaining version stays identical to the canonical
#   file.
#
# That alone is still not enough, because robocasa's OWN setup.py lists
# `lerobot==0.3.3` in install_requires, so pip pulls the same unsatisfiable
# chain back in through robocasa however the yml is written. robocasa is
# therefore installed separately with --no-deps, AFTER the environment is
# otherwise complete. That is safe here and not a shortcut: every one of
# robocasa's eighteen requirements is already pinned explicitly in the
# canonical yml (numpy, numba, scipy, mujoco, pygame, Pillow, opencv-python,
# pyyaml, pynput, tqdm, termcolor, imageio, h5py, lxml, hidapi, tianshou,
# gymnasium), so the only thing --no-deps leaves out is lerobot, which is the
# package being dropped on purpose. The build verifies each of those
# requirements is present afterwards rather than assuming it.
# robosuite needs none of this: its install_requires has no lerobot, so it
# installs normally from its local source tree.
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
    -e "/robocasa @ git+https:/d" \
    -e "/rerun-sdk==0.22.1/d" \
    -e "/lerobot==0.3.3/d" \
    "$SRC_YML" > "$GEN_YML"

echo "--- rewrite check: robosuite redirected, robocasa removed (installed later, --no-deps) ---"
grep -nE "robosuite|robocasa" "$GEN_YML" || true
if grep -q "robocasa" "$GEN_YML"; then
  echo "ERROR: robocasa survived removal from the yml; aborting"; exit 1
fi
if ! grep -q "robosuite @ file://" "$GEN_YML"; then
  echo "ERROR: robosuite was not redirected to the local tree; aborting"; exit 1
fi
if grep -q "git+https" "$GEN_YML"; then
  echo "ERROR: a git+https requirement survived the rewrite; aborting"; grep -n "git+https" "$GEN_YML"; exit 1
fi
for dropped in rerun-sdk lerobot; do
  if grep -q "$dropped" "$GEN_YML"; then
    echo "ERROR: $dropped survived the drop; aborting"; exit 1
  fi
done
echo "--- pin count: canonical $(grep -cE '^      - ' "$SRC_YML"), generated $(grep -cE '^      - ' "$GEN_YML") (expect three fewer: rerun-sdk, lerobot, robocasa) ---"
for d in robosuite-src robocasa-src; do
  [ -f "$VENDOR/$d/setup.py" ] || { echo "ERROR: $VENDOR/$d/setup.py missing"; exit 1; }
done

module load miniforge/26.7.2-0
echo "--- conda env create ---"
date
conda env create --prefix "$TARGET" --file "$GEN_YML" --yes
echo "--- conda rc=$? ---"
date

echo "--- robocasa, --no-deps (its lerobot requirement is unsatisfiable here) ---"
"$TARGET/bin/pip" install --no-deps --no-input "file://$VENDOR/robocasa-src"

echo "--- confirm robocasa's own requirements are all satisfied anyway ---"
"$TARGET/bin/python" - <<'PYCHK'
import importlib.metadata as md
# robocasa setup.py install_requires, minus lerobot which is dropped on purpose
need = ["numpy", "numba", "scipy", "mujoco", "pygame", "Pillow", "opencv-python",
        "pyyaml", "pynput", "tqdm", "termcolor", "imageio", "h5py", "lxml",
        "hidapi", "tianshou", "gymnasium"]
missing = []
for p in need:
    try:
        print("  %-16s %s" % (p, md.version(p)))
    except Exception:
        missing.append(p)
        print("  %-16s MISSING" % p)
raise SystemExit(1 if missing else 0)
PYCHK
if [ $? -ne 0 ]; then
  echo "ERROR: robocasa installed with --no-deps but a requirement is missing; aborting"; exit 1
fi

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
