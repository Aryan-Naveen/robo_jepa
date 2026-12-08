"""Replan after each successful move in the selected controller mode. Run from repository root."""
import argparse
import fcntl
from itertools import count
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

import torch
from robot_joey.offline_joey_plan import HEAD_FILES, load_model, plan

# Read the installed controller's own per-process log. Keying on PID prevents
# mistaking a previous process's plan ID for the current run's plan.
STATUS = """set -e
p=$(pgrep -f '^/usr/bin/python3 /home/agilex/joey_ws/install/joey_arm/lib/joey_arm/ee_delta_planner ' )
test "$(echo "$p" | wc -l)" -eq 1
set -- /home/agilex/multy/robojepa_connectivity/log/python3_${p}_*.log
test "$#" -eq 1
echo "$p"
grep -F '[nero_right.ee_delta_planner]:' "$1"
"""


def controller(automatic):
    result = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=5',
                             'agilex@10.29.138.97',STATUS], capture_output=True,
                            text=True, timeout=10, check=True)
    pid, *lines = result.stdout.splitlines()
    mode = 'executing as soon as planned' if automatic else 'waiting for execute_plan before moving'
    if not any(mode in line for line in lines):
        raise RuntimeError(f'Expected planner startup mode: {mode}')
    return pid, [line.split('[nero_right.ee_delta_planner]: ',1)[-1] for line in lines]


def wait_done(pid, prefix, expected, automatic):
    deadline = time.monotonic()+30
    announced = False
    while True:
        # A transient timeout during review can be retried without resending a command.
        try:
            new_pid, lines = controller(automatic)
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
            if isinstance(exc, subprocess.CalledProcessError) and exc.returncode != 255:
                raise
            print('Lost SSH status. Waiting to verify this same plan; no new delta sent.',flush=True)
            time.sleep(3)
            continue
        if new_pid != pid or lines[:len(prefix)] != prefix:
            raise RuntimeError('Controller restarted or log changed')
        recent = lines[len(prefix):]
        for msg in recent:
            if any(x in msg.lower() for x in ('failed','replaced','dropping','not executing','could not plan','reject','ignoring')):
                raise RuntimeError(msg)
            if re.search(r'\bplan (\d+)\b',msg) and any(int(x)!=expected for x in re.findall(r'\bplan (\d+)\b',msg)):
                raise RuntimeError('Unexpected plan ID; inspect controller')
        waiting = any(m.startswith(f'plan {expected} is waiting:') for m in recent)
        if waiting and not announced:
            print(f'Plan {expected} waiting in RViz; confirm on Joey.',flush=True)
            announced=True
        if (automatic or waiting) and f'executing plan {expected}' in recent and recent[-1:] == [f'plan {expected} done']:
            print(recent[-1],flush=True)
            return lines
        if not waiting and time.monotonic()>deadline:
            raise RuntimeError(f'Timed out waiting for plan {expected}; inspect Joey before resuming')
        time.sleep(2)


@torch.inference_mode()
def record_outcome(directory, encode, before, report, controller_pid):
    after = json.loads((directory / "after.json").read_text())
    if (after["sec"], after["nanosec"]) <= (before["sec"], before["nanosec"]):
        raise RuntimeError("Post-move image timestamp did not advance")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        observed = encode(directory / "after.png")[0, 0, 0].detach().cpu().float()
    prediction = torch.load(directory / "prediction.pt", map_location="cpu", weights_only=True)
    predicted, initial = prediction["predicted"].float(), prediction["before"].float()
    if observed.shape != predicted.shape or observed.shape != initial.shape:
        raise ValueError("Observed and predicted patch grids differ in shape")
    patch_error = (predicted - observed).abs().mean(dim=-1)
    achieved = [a-b for a, b in zip(after["state"][:3], before["state"][:3])]
    metrics = dict(plan_id=report["expected_plan_id"], controller_pid=controller_pid,
                   commanded_xyz_m=report["first_delta_m"], measured_xyz_m=achieved,
                   latent_mae=patch_error.mean().item(),
                   unchanged_frame_mae=(initial-observed).abs().mean().item())
    torch.save({"observed": observed, "patch_mae": patch_error}, directory / "outcome.pt")
    (directory / "comparison.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--after-plan',type=int,required=True,help='Last successfully completed plan ID on Joey')
    p.add_argument('--automatic', action='store_true', help='Use a planner launched without confirmation')
    p.add_argument('--record-latents', action='store_true', help='Save predicted and observed patch features for each completed move')
    limit=p.add_mutually_exclusive_group()
    limit.add_argument('--max-steps',type=int,default=10)
    limit.add_argument('--episode',action='store_true',help='Continue until hold, operator stop, or failure')
    p.add_argument('--checkpoint',type=Path,default=Path('../checkpoints/joey-finetune'))
    p.add_argument('--head', choices=HEAD_FILES, default='progress')
    p.add_argument('--progress-start-image', type=Path, help='Original trial-start frame when continuing a progress-head episode')
    p.add_argument('--goal',type=Path,default=Path('../runs/joey_live/demo_001_goal.png'))
    args=p.parse_args()
    if args.progress_start_image and (args.head != 'progress' or not args.progress_start_image.is_file()):
        p.error('--progress-start-image requires the progress head and an existing image')
    if args.max_steps<1: p.error('max-steps must be positive')
    root=Path('../runs/joey_live')
    lock=(root/'.confirmed-loop.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    run=Path(tempfile.mkdtemp(prefix='confirmed_loop_',dir=root))
    print('Run directory:',run.resolve(),flush=True)
    pid,history=controller(args.automatic)
    fresh = args.after_plan == 0 and history[-1].startswith('ready:')
    if not fresh and history[-1:] != [f'plan {args.after_plan} done']:
        raise RuntimeError('Specified plan is not the latest completed controller event')
    ros_env = dict(os.environ, PYTHONPATH=os.environ["JOEY_ROS_PYTHONPATH"])
    print(f'Planning head: {args.checkpoint / HEAD_FILES[args.head]}', flush=True)
    model=load_model(args.checkpoint, args.head)
    with torch.inference_mode():
        goal=model[2](args.goal)
    start_features = None
    for i in (count(1) if args.episode else range(1,args.max_steps+1)):
        d=run/f'step_{i:03}'
        d.mkdir()
        subprocess.run(['/usr/bin/python3','-m','robot_joey.capture_arm_frame',str(d/'current.png')],env=ros_env,check=True)
        obs=json.loads((d/'current.json').read_text())
        # Measure from the paired observation through action selection. Exclude
        # earlier GPU work (e.g. encoding the goal once at startup).
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        allocated_before = torch.cuda.memory_allocated()
        planning_start = time.perf_counter()
        if args.head == 'progress' and start_features is None:
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                start_features = model[2](args.progress_start_image or d/'current.png')
        candidate,scores=plan(model,d/'current.png',obs['state'],goal,7,
                              start_features=start_features, latent_dir=d if args.record_latents else None)
        advance=bool(scores[0]>scores[1])
        delta=candidate[0,:3].tolist() if advance else [0.,0.,0.]
        torch.cuda.synchronize()
        planning_seconds = time.perf_counter() - planning_start
        peak_allocated = torch.cuda.max_memory_allocated()
        peak_reserved = torch.cuda.max_memory_reserved()
        report=dict(first_delta_m=delta, score_plan=scores[0].item(),score_hold=scores[1].item(),
                    planning_metrics=dict(wall_seconds=planning_seconds,
                                          cuda_allocated_at_start_bytes=allocated_before,
                                          cuda_peak_allocated_bytes=peak_allocated,
                                          cuda_peak_reserved_bytes=peak_reserved),
                    frame='base_link',goal=str(args.goal),head=args.head,
                    head_checkpoint=str(args.checkpoint / HEAD_FILES[args.head]),
                    progress_start_image=os.path.relpath(args.progress_start_image or run/'step_001/current.png', d)
                    if args.head == 'progress' else None,
                    expected_plan_id=args.after_plan+i)
        (d/'proposal.json').write_text(json.dumps(report,indent=2))
        print(f'Step {i} planning took {planning_seconds:.2f} s | PyTorch GPU peak '
              f'{peak_allocated / 2**30:.2f} GiB allocated, '
              f'{peak_reserved / 2**30:.2f} GiB reserved', flush=True)
        if not advance:
            print('Model selected hold. Loop finished.',flush=True)
            return
        if controller(args.automatic) != (pid,history):
            raise RuntimeError('Controller state changed during inference')
        sender = ['/usr/bin/python3', '-m', 'robot_joey.send_confirmed_step', str(d)]
        if args.automatic:
            sender.append('--automatic')
        subprocess.run(sender, env=ros_env, check=True)
        history=wait_done(pid,history,args.after_plan+i,args.automatic)
        if args.record_latents:
            subprocess.run(['/usr/bin/python3', '-m', 'robot_joey.capture_arm_frame', str(d/'after.png')],
                           env=ros_env, check=True)
            if controller(args.automatic) != (pid, history):
                raise RuntimeError('Controller state changed during outcome capture')
            record_outcome(d, model[2], obs, report, pid)
    print('Reached configured step limit.',flush=True)


if __name__=='__main__':
    main()
