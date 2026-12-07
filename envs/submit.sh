#!/bin/bash
# One Slurm job (one GPU) per run configuration of the handoff experiments: all its episodes, in seed order.
#   envs/submit.sh <name> <python -m experiments run args...>        writes outputs/<name>/ (the handoff's layout)
#   envs/submit.sh e1/1b_Toaster/n0064 --obstacle-class Toaster --samples 64
# Skips a configuration whose summary is complete or whose job is queued. envs/run_episode.sh picks free ports.
# Accounts: the first ACAD (default 8) of these jobs go to the default account, the rest to burst (lower priority);
# envs/balance_h.sh moves waiting burst jobs over as academic slots free up. SBATCH_EXTRA="<options>" overrides.
# RJ_CODE=<dir> runs from a frozen code snapshot (envs/snapshot.sh); outputs/, models/ and logs/ stay here.
set -euo pipefail
MAIN="$(cd "$(dirname "$0")/.." && pwd)"
CODE="${RJ_CODE:-$MAIN}"
cd "$MAIN"
name=$1; shift
out=$MAIN/outputs/$name
job="h_${name//\//_}"
if [ -e "$out/summary.json" ] && python - "$out/summary.json" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
sys.exit(0 if s["completed_trials"] == s["requested_trials"] else 1)
PY
then echo "$name: complete, skipping"; exit 0; fi
if squeue -u "$USER" -h -n "$job" | grep -q .; then echo "$name: job $job already queued or running, skipping"; exit 0; fi
extra=${SBATCH_EXTRA-auto}
if [ "$extra" = auto ]; then
  n=$(squeue -u "$USER" -h -A academic -t PENDING,RUNNING,CONFIGURING -o '%j %q' | awk '$1 ~ /^h_/ && $2 != "interactive"' | grep -c . || true)
  if [ "$n" -lt "${ACAD:-8}" ]; then extra=""; else extra="--account=burst --qos=burst"; fi
fi
# shellcheck disable=SC2086  (extra is a list of sbatch options)
id=$(sbatch --parsable --job-name="$job" --time="${TIME:-08:00:00}" --export=ALL,RJ_CODE="$CODE" $extra \
  "$CODE/envs/job.sh" envs/run_episode.sh --task obstacle_reach --models-dir "$MAIN/models" "$@" --output "$out" --resume)
echo "$name: job $id ${extra:-academic}"
