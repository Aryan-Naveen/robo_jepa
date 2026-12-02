"""Serial paired reruns; stop immediately if trajectories cease to reproduce."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


def compare(a, b):
    rows = {}
    with np.load(a / 'episode_task_0.npz') as x, np.load(b / 'episode_task_0.npz') as y:
        for key in x.files:
            rows[key] = {'identical': np.array_equal(x[key], y[key]),
                         'max_abs_difference': float(np.max(np.abs(x[key].astype(float)-y[key].astype(float))))}
    x, y = [json.loads((p / 'action_diagnostics.json').read_text())['steps'] for p in [a, b]]
    xa, ya = [np.array([v['intended_xyz_base_m'] for v in d]) for d in [x, y]]
    rows['commanded_actions'] = {'identical': np.array_equal(xa, ya), 'max_abs_difference': float(np.max(np.abs(xa-ya)))}
    for name in ['goal_img_0.png', 'goal_img_1.png', 'scene.json']:
        rows[name] = {'identical': (a/name).read_bytes() == (b/name).read_bytes()}
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--worktree', type=Path, required=True)
    p.add_argument('--models-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seeds', nargs='+', type=int, default=[13,12,10,11,14,15,16,17,18,19])
    p.add_argument('--deadline', default='2026-12-01T21:18:14+00:00')
    a = p.parse_args()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    results = []
    deadline = dt.datetime.fromisoformat(a.deadline).timestamp()
    for seed in a.seeds:
        episodes = []
        for repeat in ['a', 'b']:
            dest = out / f'seed_{seed:05d}_{repeat}'
            trial = dest / f'trial_{seed:05d}'
            metric = trial / 'metrics.json'
            if not metric.exists():
                if time.time()+300 > deadline:
                    raise SystemExit('Verification deadline reached')
                command = [sys.executable, '-m', 'experiments', 'run', '--task', 'obstacle_reach',
                           '--model-size', '1b', '--samples', '256', '--seed', str(seed), '--trials', '1',
                           '--render-samples', '0', '--models-dir', str(a.models_dir.resolve()),
                           '--port', '7450', '--master-port', '29671', '--output', str(dest),
                           '--no-report', '--flops', 'off']
                state = {'running': True, 'seed': seed, 'repeat': repeat, 'started': time.time()}
                (out/'status.json').write_text(json.dumps(state, indent=2)+'\n')
                with (out/f'seed_{seed:05d}_{repeat}.log').open('w') as log:
                    result = subprocess.run(command, cwd=a.worktree.resolve(), env={**os.environ, 'PYTHONNOUSERSITE':'1'},
                                            stdout=log, stderr=subprocess.STDOUT, timeout=600)
                if result.returncode or not metric.exists():
                    raise RuntimeError(f'Incomplete verification: {dest}')
            m = json.loads(metric.read_text())
            episodes.append({'repeat': repeat, 'success': m['success'], 'final_cm': m['final_distance_m']*100,
                             'wall_s': m['trial_wall_s'], 'planning_s': m['planning_latency_total_s']})
            print(json.dumps({'seed': seed, **episodes[-1]}), flush=True)
        x, y = [out/f'seed_{seed:05d}_{r}'/f'trial_{seed:05d}' for r in ['a','b']]
        comparison = compare(x, y)
        identical = all(v['identical'] for v in comparison.values())
        results.append({'seed': seed, 'episodes': episodes, 'identical': identical, 'comparison': comparison})
        (out/'paired_results.json').write_text(json.dumps(results, indent=2)+'\n')
        print(json.dumps({'seed': seed, 'paired_identical': identical}), flush=True)
        if not identical:
            (out/'status.json').write_text(json.dumps({'running':False, 'phase':'mismatch', 'seed':seed},indent=2)+'\n')
            raise SystemExit('Paired verification diverged; inspect before continuing')
    (out/'status.json').write_text(json.dumps({'running':False, 'phase':'complete', 'pairs':len(results)},indent=2)+'\n')


if __name__ == '__main__':
    main()
