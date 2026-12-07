#!/bin/bash
# The benchmark episode (ObstacleReach, 1B, N = 64, seed 10) once per RoPE mode, back to back on the job's GPU.
# usage: envs/rope_episodes.sh <outdir> <mode>...
out=$1; shift
for mode in "$@"; do
  RJ_ROPE=$mode envs/run_episode.sh --task obstacle_reach --samples 64 --trials 1 --attn sdpa \
    --defer-camera-rendering --output "$out/episode_$mode" 2>&1 | tail -1
  python - "$out/episode_$mode/trial_00010/metrics.json" "$mode" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
p = m["modules"]["predictor"]
print(f"{sys.argv[2]}: final distance {m['final_distance_m'] * 100:.6f} cm, planning {m['planning_latency_total_s']:.2f} s, "
      f"predictor {p['forward_calls']} calls, {p.get('latency_total_s', float('nan')):.2f} s")
PY
done
