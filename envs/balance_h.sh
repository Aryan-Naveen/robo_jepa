#!/bin/bash
# Keep ACAD (default 8) of the handoff experiment jobs (names h_*) in the default account and the rest in burst.
# The default account runs 16 of my GPU jobs at once; the other 8 are left to the distillation jobs (names d_*).
# Burst allows 48 more at lower cluster priority. Moves only PENDING h_* jobs, never interactive-QOS ones.
#   setsid nohup envs/balance_h.sh >> logs/balance_h.log 2>&1 < /dev/null &     (exits when no h_* job is pending)
ACAD=${ACAD:-8}
mine() { timeout 60 squeue -u "$USER" -h -o '%i %j %a %T %q %Q' 2>/dev/null | awk '$2 ~ /^h_/ && $5 != "interactive"'; }
idle=0
while [ $idle -lt 10 ]; do
  q=$(mine) || { sleep 30; continue; }
  pend=$(echo "$q" | awk '$4=="PENDING"' | grep -c . || true)
  if [ "$pend" -eq 0 ]; then idle=$((idle + 1)); sleep 30; continue; fi
  idle=0
  acad=$(echo "$q" | awk '$3=="academic"' | grep -c . || true)
  room=$((ACAD - acad))
  if [ $room -gt 0 ]; then  # oldest waiting burst jobs first
    ids=$(echo "$q" | awk '$3=="burst" && $4=="PENDING" {print $1}' | sort -n | head -n $room)
    n=0; for i in $ids; do scontrol update jobid="$i" account=academic qos=normal >/dev/null 2>&1 && n=$((n + 1)); done
    [ $n -gt 0 ] && echo "$(date +%T) moved $n waiting jobs from burst to academic"
  fi
  sleep 30
done
echo "$(date +%T) nothing pending; balancer exits"
