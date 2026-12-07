#!/usr/bin/env bash
set -eo pipefail
mapfile -t pids < <(pgrep -f '^/usr/bin/python3 /home/agilex/joey_ws/install/joey_arm/lib/joey_arm/ee_delta_planner ')
(( ${#pids[@]} == 1 )) || { echo "Expected one running Joey planner"; exit 1; }
shopt -s nullglob
logs=(/home/agilex/multy/robojepa_connectivity/log/python3_${pids[0]}_*.log)
(( ${#logs[@]} == 1 )) || { echo "Planner log unavailable"; exit 1; }
echo "Plan history, oldest first. Read the LAST event. Review in RViz; confirm in the original confirmation pane."
tail --pid="${pids[0]}" -n +1 -f "${logs[0]}" | awk -W interactive -F '\\[nero_right.ee_delta_planner\\]: ' '
NF == 2 && $2 ~ /plan [0-9]+|could not plan|FK failed|dropping|reject/ {
    if ($2 ~ /^plan [0-9]+ is waiting:/) print "READY FOR REVIEW: " $2
    else print $2
    fflush()
}'
