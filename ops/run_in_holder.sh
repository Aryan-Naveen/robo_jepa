#!/bin/bash
# Run one experiment inside an existing GPU-holder allocation.
#
# Why holders: GPUs on this partition get taken within minutes of being freed,
# so the cards are held by long-lived placeholder jobs (one GPU, 8 cores, 96 GB
# each) and work is run inside them as job steps. Cancelling a holder to
# resubmit with sbatch risks losing the card, so nothing here ever does that.
#
# The step requests exactly the holder's shape, so every run sees the same
# resources as the repeatability gate: 1 GPU, RJ_CPUS cores, thread pools pinned
# by ops/run_uniform.sh.
#
# Usage:
#   ops/run_in_holder.sh <holder_jobid> run --task obstacle_reach --samples 64 ...
#   ops/run_in_holder.sh <holder_jobid> bench --model-size 1b ...
set -euo pipefail

if [ $# -lt 2 ]; then
  echo "usage: $0 <holder_jobid> <experiments args...>" >&2
  exit 2
fi
HOLDER="$1"; shift
: "${RJ_CPUS:=8}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec srun --jobid="$HOLDER" --overlap -n1 --cpus-per-task="$RJ_CPUS" \
     --chdir="$HERE" "$HERE/ops/run_uniform.sh" "$@"
