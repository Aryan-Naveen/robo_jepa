#!/bin/bash
# Single entry point for starting a queue. Refuses to start a second driver on the
# same work file, and refuses to place work on a holder that already has a step.
#
# WHY THIS EXISTS. Fixing a bug meant relaunching a grid three times, and each
# `setsid nohup ops/holder_queue.sh ... &` started a fresh driver while the previous
# one was still alive: nine drivers on one work file, two to three concurrent runs
# per holder, independently overwriting each other's output. Timed runs assume one
# run per holder, so that silently corrupted them. A relaunch is not a fix unless
# the thing being replaced is stopped first -- this makes the shell enforce that
# instead of relying on remembering it.
#
# Usage: ops/queue_launch.sh [--shared <workfile>] <cmdfile> <holder> [holder...]
# Exit 4: another driver holds this work file. Exit 5: a holder is already busy.
set -u

ARGS=("$@")
SHARED=""
if [ "${1:-}" = "--shared" ]; then SHARED="${2:-}"; shift 2; fi
CMDFILE="${1:-}"; shift || true
HOLDERS=("$@")

if [ -z "$CMDFILE" ] || [ "${#HOLDERS[@]}" -eq 0 ]; then
  echo "usage: $0 [--shared <workfile>] <cmdfile> <holder_jobid> [holder_jobid...]" >&2
  exit 2
fi

# One lock per work file, named after it so two different grids never block
# each other -- only two drivers on the SAME work file do.
LOCKDIR="${RJ_LOCKDIR:-/orcd/pool/006/yutong12/robojepa/locks}"
mkdir -p "$LOCKDIR"
LOCKFILE="$LOCKDIR/$(basename "${SHARED:-$CMDFILE}").lock"

exec 9>"$LOCKFILE"
if ! flock -n 9; then
  holder_pid=$(cat "$LOCKFILE" 2>/dev/null)
  echo "[launch] REFUSED: a driver already holds $(basename "$LOCKFILE")${holder_pid:+ (pid $holder_pid)}." >&2
  echo "[launch] Stop it first -- kill that pid, then cancel its job steps -- or pass --shared to join it." >&2
  exit 4
fi
echo $$ >&9

# A holder with a step already running must not be given a second one: that is the
# oversubscription this guards against, and squeue is the only honest witness.
BUSY=""
for h in "${HOLDERS[@]}"; do
  n=$(squeue -s -h -j "$h" -o "%j" 2>/dev/null | grep -v batch | grep -v extern | wc -l | tr -d ' ')
  [ "${n:-0}" -gt 0 ] && BUSY="$BUSY $h($n)"
done
if [ -n "$BUSY" ]; then
  echo "[launch] REFUSED: these holders already have a step running:$BUSY" >&2
  echo "[launch] Cancel those steps (scancel <jobid>.<stepid>) before placing more work." >&2
  exit 5
fi

echo "[launch] lock $(basename "$LOCKFILE") held by pid $$; ${#HOLDERS[@]} holder(s) verified idle"
# exec keeps fd 9 open, so the lock is held for the driver's whole life and is
# released by the kernel when it exits, however it exits.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec ops/holder_queue.sh "${ARGS[@]}"
