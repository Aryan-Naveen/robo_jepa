#!/bin/bash
# python -m experiments run "$@" with a free simulator port and planner port chosen on this node.
# Nodes are shared: fixed ports collided with other users' processes (EADDRINUSE), both in the ephemeral range
# (32768+) and in 10000-19999 (Ray's default worker range). Candidates start from the job id in 20000-24999
# (planner port: +5000) and are probed with bind() until a free pair is found.
set -euo pipefail
read -r P M < <(python - <<'PY'
import os
import socket


def free(port):
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


start = int(os.environ.get("SLURM_JOB_ID", os.getpid())) % 5000
for k in range(500):
    p = 20000 + (start + 37 * k) % 5000
    if free(p) and free(p + 5000):
        print(p, p + 5000)
        break
PY
)
[ -n "${P:-}" ] || { echo "no free port pair found" >&2; exit 1; }
exec python -m experiments run "$@" --port "$P" --master-port "$M"
