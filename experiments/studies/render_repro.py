"""Compare lossless reset observations across independent simulator processes."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--commands', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--hash-seeds', nargs='+', default=['random', 'random', '0', '0'])
    a = p.parse_args()
    command = json.loads(a.commands.read_text())['server']
    work = Path(command[1]).parents[4]
    sys.path.insert(0, str(work / 'scripts/deployment'))
    from gym_tcp import GymEnvClient
    from experiments.runner import stop
    task = json.loads((a.commands.parent / 'tasks/task.json').read_text())
    a.output.mkdir(parents=True, exist_ok=True)
    for i, seed in enumerate(a.hash_seeds):
        out = a.output / f'{i:02d}_hash_{seed}'
        out.mkdir(exist_ok=True)
        port = 7440 + i
        cmd = command.copy()
        cmd[cmd.index('--port')+1] = str(port)
        env = {**os.environ, 'PYTHONHASHSEED': seed, 'REPRO_RENDER_DIR': str((out / 'renderer').resolve()), 'MUJOCO_GL': 'egl',
               'PYOPENGL_PLATFORM': 'egl', 'PYTHONNOUSERSITE': '1',
               'PYTHONPATH': os.pathsep.join([str(work), str(work / 'scripts/deployment')])}
        started = time.monotonic()
        with (out / 'server.log').open('w') as log:
            server = subprocess.Popen(cmd, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT,
                                      start_new_session=True)
            client = None
            try:
                while '[GymEnvServer] listening' not in (out / 'server.log').read_text(errors='replace'):
                    if server.poll() is not None or time.monotonic()-started > 120:
                        raise RuntimeError(f'Server startup failed: {out}')
                    time.sleep(.5)
                client = GymEnvClient(port=port, timeout_ms=120000)
                for mode in ['goal', 'init']:
                    obs, _ = client.reset(**task[mode])
                    np.savez(out / f'{mode}.npz', **{k:v for k,v in obs.items() if isinstance(v, np.ndarray)})
                print(json.dumps({'run': str(out), 'seconds': time.monotonic()-started}), flush=True)
            finally:
                if client is not None:
                    client.close()
                stop(server)


if __name__ == '__main__':
    main()
