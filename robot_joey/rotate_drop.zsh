#!/usr/bin/env zsh
# Use the same workstation lock as the automatic trial loop.
lock=${0:A:h}/../../runs/joey_live/.confirmed-loop.lock
exec flock -n -E 75 "$lock" ssh -o BatchMode=yes -o ConnectTimeout=5 agilex@10.29.138.97 \
  'cd /home/agilex/multy/robojepa_connectivity && source /home/agilex/joey_ws/install/setup.bash && source ./setup.bash robot && exec /usr/bin/python3 ./rotate_drop.py'
