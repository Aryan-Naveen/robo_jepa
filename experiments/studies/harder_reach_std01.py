"""Bounded geometry search with paired models and separate confirmation seeds."""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/harder_reach_std01_20261201'
WORK = ROOT.parent / 'robo_jepa_repro_fixed_20261201'
DEADLINE = dt.datetime.fromisoformat('2026-12-01T21:18:14+00:00').timestamp()
EXTRA_FLAGS = []
INIT_STD = '0.1'
PORT = '7460'
MASTER_PORT = '29681'
SCREEN = [10, 16]
HOLDOUT = [20, 21, 22]
CANDIDATES = {'below_07': .07, 'below_09': .09}


def write(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2) + '\n')


def run(name, model, seed, phase):
    dest = OUT / name / model / f'seed_{seed:05d}'
    metric = dest / f'trial_{seed:05d}/metrics.json'
    if not metric.exists():
        estimate = 270 if model == '1b' else 160
        if time.time()+estimate > DEADLINE-120:
            return None
        cmd = [sys.executable, '-m', 'experiments', 'run', '--task', 'obstacle_reach',
               '--model-size', model, '--samples', '256', '--batch-size', '16', '--robot-init-std', INIT_STD,
               '--seed', str(seed), '--trials', '1', '--render-samples', '0',
               '--obstacle-endpoint-below-top', str(CANDIDATES[name]),
               '--models-dir', str(ROOT.parent/'models'), '--port', PORT,
               '--master-port', MASTER_PORT, '--output', str(dest), '--no-report', '--flops', 'off']
        cmd += EXTRA_FLAGS
        side = OUT / '_logs' / name / model
        side.mkdir(parents=True, exist_ok=True)
        write('status.json', {'running': True, 'phase': phase, 'candidate': name, 'model':model,
                              'seed':seed, 'started_epoch':time.time()})
        (side/f'{seed}_command.json').write_text(json.dumps(cmd,indent=2)+'\n')
        with (side/f'{seed}.log').open('w') as log:
            result = subprocess.run(cmd, cwd=WORK, env={**os.environ, 'PYTHONNOUSERSITE':'1'},
                                    stdout=log, stderr=subprocess.STDOUT,
                                    timeout=min(600, max(1, DEADLINE-time.time())))
        if result.returncode or not metric.exists():
            raise RuntimeError(f'Run incomplete: {dest}; inspect logs before continuing')
    m = json.loads(metric.read_text())
    row = {'candidate':name,'phase':phase,'model':model,'seed':seed,'success':m['success'],
           'final_cm':100*m['final_distance_m'],'env_target_cm':100*m['final_distance_target_m'],
           'wall_s':m['trial_wall_s'],'source':str(metric)}
    print(json.dumps(row),flush=True)
    return row


def pair(name, seed, phase):
    # Alternate order to reduce correlation with machine/runtime conditions.
    order = ['100m','1b'] if seed%2==0 else ['1b','100m']
    rows = [run(name,model,seed,phase) for model in order]
    if not all(rows):
        return None
    paths = [Path(r['source']).parent for r in rows]
    scenes = [json.loads((p/'scene.json').read_text()) for p in paths]
    assert scenes[0] == scenes[1], 'Models did not receive identical starting scenes'
    for camera in [0,1]:
        assert (paths[0]/f'goal_img_{camera}.png').read_bytes() == (paths[1]/f'goal_img_{camera}.png').read_bytes()
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    critical=['experiments/runner.py','experiments/instrument.py','app/robo_jepa/mpc/mpc_utils.py',
              'scripts/deployment/robots/robocasa/robot_env.py','scripts/deployment/robots/robocasa/blocking_robot_env.py']
    protocol={'candidates':CANDIDATES,'screen_seeds':SCREEN,'confirmation_seeds':HOLDOUT,
              'model_sizes':['100m','1b'],'samples':256,'render_samples':0,'robot_init_std':0.1,'momentum_std':0.3,'deadline_utc':'2026-12-01T21:18:14+00:00',
              'fixed':'Original task direction, clearance, scene, 8 actions, horizon2 and all planner settings unchanged.',
              'selection':'Require 2/2 1B successes and strictly more than 100M. Rank by success gap, then 1B successes, then lower 1B mean final error. Confirm only the best eligible candidate on unused seeds20–22. No seed substitution.',
              'limitations':'Screen seeds are development seeds. Checkpoint training durations differ: 100M150k vs1B300k. Confirmation is not used for further candidate selection.',
              'source_hashes':{p:hashlib.sha256((WORK/p).read_bytes()).hexdigest() for p in critical}}
    write('protocol.json',protocol)
    rows=[]
    for seed in SCREEN:
        for name in CANDIDATES:
            result=pair(name,seed,'screen')
            if result is None:
                write('status.json',{'running':False,'phase':'budget_exhausted'});return
            rows.extend(result);write('results.json',rows)
    eligible=[]
    for name in CANDIDATES:
        small=[r for r in rows if r['candidate']==name and r['model']=='100m']
        large=[r for r in rows if r['candidate']==name and r['model']=='1b']
        ns,nl=sum(r['success'] for r in small),sum(r['success'] for r in large)
        if nl>=2 and nl>ns:
            eligible.append(((nl-ns,nl,-statistics.mean(r['final_cm'] for r in large)),name))
    chosen=max(eligible)[1] if eligible else None
    write('selection.json',{'chosen':chosen,'eligible':eligible,'selection_uses_screen_only':True})
    if chosen:
        for seed in HOLDOUT:
            result=pair(chosen,seed,'confirmation')
            if result is None:
                write('status.json',{'running':False,'phase':'budget_exhausted'});return
            rows.extend(result);write('results.json',rows)
    write('status.json',{'running':False,'phase':'complete','chosen':chosen,
                         'conclusion':'See separate confirmation results' if chosen else 'Neither candidate met the prespecified screening criterion'})


if __name__ == '__main__':
    # Let the already-running old-std episode finish and clean up its server.
    while Path('/proc/1409787/stat').exists():
        if Path('/proc/1409787/stat').read_text().split()[2] == 'Z':
            break
        time.sleep(1)
    main()
