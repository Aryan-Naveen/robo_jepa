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
#   ops/holder_queue.sh --shared /tmp/holderq.XXXXXX 31296519
# where cells.txt has one `experiments` argument list per line, e.g.
#   run --task obstacle_reach --model-size 1b --samples 64 --output outputs/e1/...
# Blank lines and lines starting with # are skipped.
#
# --shared takes an EXISTING queue's work file instead of copying a command file,
# so a holder that frees up mid-run can join a queue already in progress rather
# than needing its cells split off by hand. Every instance pops under the same
# flock, so no cell is ever handed to two holders -- which matters because two
# runs writing one output directory would corrupt it. The instance that owns the
# file (the one started without --shared) is the only one that deletes it.
set -uo pipefail

SHARED=""
if [ "${1:-}" = "--shared" ]; then SHARED="${2:-}"; shift 2; fi

if { [ -n "$SHARED" ] && [ $# -lt 1 ]; } || { [ -z "$SHARED" ] && [ $# -lt 2 ]; }; then
  echo "usage: $0 [--shared <workfile>] <cmdfile> <holder_jobid> [holder_jobid...]" >&2
  exit 2
fi
if [ -z "$SHARED" ]; then CMDFILE="$1"; shift; fi
HOLDERS=("$@")
: "${RJ_CPUS:=8}"
# Offset this instance's port blocks so two instances never collide.
: "${RJ_PORT_BASE:=0}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -n "$SHARED" ]; then
  WORK="$SHARED"
  LOCK="$WORK.lock"
  [ -f "$WORK" ] || { echo "no such shared work file: $WORK" >&2; exit 2; }
  [ -f "$LOCK" ] || : > "$LOCK"
  echo "[queue] joining shared queue $WORK with ${#HOLDERS[@]} holder(s), $RJ_CPUS cores each"
else
  WORK="$(mktemp "${TMPDIR:-/tmp}/holderq.XXXXXX")"
  LOCK="$WORK.lock"
  grep -vE '^[[:space:]]*(#|$)' "$CMDFILE" > "$WORK"
  : > "$LOCK"
  TOTAL=$(wc -l < "$WORK" | tr -d ' ')
  echo "[queue] $TOTAL runs over ${#HOLDERS[@]} holders, $RJ_CPUS cores each"
  trap 'rm -f "$WORK" "$LOCK"' EXIT
fi

pop() {
  # Atomically take the first remaining line.
  flock "$LOCK" bash -c "head -n1 '$WORK'; sed -i '1d' '$WORK'"
}

# A computed port is a guess about a shared machine. Probe it: step forward until a
# port is free, so another user's job cannot cost us an episode. Checks with bash's
# own /dev/tcp, so there is no dependency on ss, lsof or python being present.
rj_free_port() {
  local p="$1" limit=$(( $1 + 400 ))
  while [ "$p" -lt "$limit" ]; do
    if ! (exec 3<>"/dev/tcp/127.0.0.1/$p") 2>/dev/null; then
      echo "$p"; return 0
    fi
    exec 3<&- 2>/dev/null
    p=$(( p + 1 ))
  done
  echo "$1"   # nothing free in range: fall back to the computed value
  return 1
}

# Each concurrent planner needs its own --port and --master-port, and the handoff
# warns a port stays reserved for 45-90 s after an episode. So each worker gets its
# own block of ten ports and rotates through them, which means a port is reused
# only after nine further runs on that holder - far longer than the reservation.
worker() {
  local holder="$1" idx="$2" n=0 line rc port mport
  while :; do
    line="$(pop)"
    [ -n "$line" ] || break
    n=$((n + 1))
    port=$(( 7300 + RJ_PORT_BASE + idx * 10 + n % 10 ))
    mport=$(( 29531 + RJ_PORT_BASE + idx * 10 + n % 10 ))
    port=$(rj_free_port "$port")
    mport=$(rj_free_port "$mport")
    # Only `run` takes ports; bench and calibrate do not.
    case "$line" in
      run\ *) line="$line --port $port --master-port $mport" ;;
    esac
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
i=0
for h in "${HOLDERS[@]}"; do worker "$h" "$i" & i=$((i + 1)); done
wait
echo "[queue] all holders idle"
if [ -s "$HERE/outputs/holder_queue_failures.txt" ]; then
  echo "[queue] failures recorded in outputs/holder_queue_failures.txt:"
  cat "$HERE/outputs/holder_queue_failures.txt"
fi
