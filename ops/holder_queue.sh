#!/bin/bash
# Spread a list of runs across the GPU holders, one run at a time per holder.
#
# Each holder owns one GPU and RJ_CPUS cores, and runs exactly one experiment at
# a time. Two processes per holder is deliberately NOT done: it would halve the
# cores per process and so change the thread count, and the thread count changes
# the summation order of CPU-side float reductions, which is the thing
# ops/run_uniform.sh exists to hold fixed. Concurrency comes from holders, not
# from sharing one.
#
# Usage:
#   ops/holder_queue.sh cells.txt 31290321 31290322 31290323
# where cells.txt has one `experiments` argument list per line, e.g.
#   run --task obstacle_reach --model-size 1b --samples 64 --output outputs/e1/...
# Blank lines and lines starting with # are skipped.
set -uo pipefail

if [ $# -lt 2 ]; then
  echo "usage: $0 <cmdfile> <holder_jobid> [holder_jobid...]" >&2
  exit 2
fi
CMDFILE="$1"; shift
HOLDERS=("$@")
: "${RJ_CPUS:=8}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="$(mktemp "${TMPDIR:-/tmp}/holderq.XXXXXX")"
LOCK="$WORK.lock"
grep -vE '^[[:space:]]*(#|$)' "$CMDFILE" > "$WORK"
: > "$LOCK"
TOTAL=$(wc -l < "$WORK" | tr -d ' ')
echo "[queue] $TOTAL runs over ${#HOLDERS[@]} holders, $RJ_CPUS cores each"
trap 'rm -f "$WORK" "$LOCK"' EXIT

pop() {
  # Atomically take the first remaining line.
  flock "$LOCK" bash -c "head -n1 '$WORK'; sed -i '1d' '$WORK'"
}

worker() {
  local holder="$1" n=0 line rc
  while :; do
    line="$(pop)"
    [ -n "$line" ] || break
    n=$((n + 1))
    echo "[$holder #$n] start: $line"
    # Unquoted on purpose: the line is an argument list from the command file.
    srun --jobid="$holder" --overlap -n1 --cpus-per-task="$RJ_CPUS" \
         --chdir="$HERE" "$HERE/ops/run_uniform.sh" $line
    rc=$?
    echo "[$holder #$n] rc=$rc"
    [ "$rc" -eq 0 ] || echo "[$holder #$n] FAILED: $line" >> "$HERE/outputs/holder_queue_failures.txt"
  done
  echo "[$holder] finished $n runs"
}

mkdir -p "$HERE/outputs"
for h in "${HOLDERS[@]}"; do worker "$h" & done
wait
echo "[queue] all holders idle"
if [ -s "$HERE/outputs/holder_queue_failures.txt" ]; then
  echo "[queue] failures recorded in outputs/holder_queue_failures.txt:"
  cat "$HERE/outputs/holder_queue_failures.txt"
fi
