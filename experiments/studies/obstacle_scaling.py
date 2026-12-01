"""Bounded, serial wrist-weight and model/sample study using the public runner.

Runs in a frozen checkout supplied by --worktree. Existing completed episodes are
reused on resume, including their original timing. No task failures are discarded.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time


SEEDS = list(range(10, 20))
PILOT = [11, 13, 17]
MODELS = ["100m", "300m", "1b"]
SAMPLES = [16, 64, 256]
CRITICAL = ["experiments/runner.py", "experiments/instrument.py", "experiments/metrics.py",
            "experiments/fast_planner.py", "experiments/quant.py",
            "app/robo_jepa/mpc/mpc_utils.py", "scripts/deployment/agents/world_model/policy_client.py",
            "scripts/deployment/robots/robocasa/robot_env.py",
            "scripts/deployment/robots/robocasa/blocking_robot_env.py",
            "scripts/deployment/robots/robocasa/robot_env_server.py"]


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


class Study:
    def __init__(self, args):
        self.a = args
        self.out = args.output.resolve()
        self.work = args.worktree.resolve()
        self.deadline = dt.datetime.fromisoformat(args.deadline).timestamp()
        self.grid_deadline = self.deadline - 1800  # reserve profiling and plotting time
        self.child = None
        self.hashes = {p: hashlib.sha256((self.work / p).read_bytes()).hexdigest() for p in CRITICAL}
        protocol = self.out / "protocol.json"
        if protocol.exists():
            assert read(protocol)["source_hashes"] == self.hashes, "Frozen source changed"
        else:
            write(protocol, {
                "started_utc": "2026-12-01T16:18:14+00:00", "deadline_utc": args.deadline,
                "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.work, text=True).strip(),
                "source_hashes": self.hashes, "worktree": str(self.work),
                "task": "Original left-to-right CoffeeMachine, 5cm-below-top anchor, 3cm clearance, 20–35cm band",
                "success": "Final goal-image-pose distance <=0.05m after all 8 actions",
                "wrist_pilot": {"seeds": PILOT, "weights": [0.2, 0.1],
                                "promotion": "Rank by successes then lower mean final error; promote the best weight if it beats baseline pilot. Complete all ten before selection."},
                "wrist_selection": "Require full-ten success count >=baseline; break equal success counts by lower mean final error. Otherwise keep zero wrist weight.",
                "grid": {"models": MODELS + ["4b"], "samples": SAMPLES,
                         "core_seeds": SEEDS, "four_b_seeds": "10–12 first, extend to13–14 only after core-ten grid if budget permits",
                         "order": "core first five, 4B first three, core remaining five, optional4B13–14; rotate cell order by seed",
                         "batch_size": "16 for 100M/300M/1B; 8 for 4B due memory"},
                "profiles": "One separate N16, SDPA, FLOPs-once episode/model; not pooled into timing/SR grid",
                "no_speculative_decoding": True,
                "limitations": "Development seeds; released checkpoints have different training durations. Fixed elite fraction changes elite counts with N. No seed substitution or early task-failure stopping."
            })
        signal.signal(signal.SIGTERM, self.stop)
        signal.signal(signal.SIGINT, self.stop)

    def event(self, kind, **values):
        row = {"utc": dt.datetime.now(dt.timezone.utc).isoformat(), "event": kind, **values}
        with (self.out / "events.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    def stop(self, signum, _frame):
        if self.child and self.child.poll() is None:
            os.killpg(self.child.pid, signal.SIGTERM)
        self.event("interrupted", signal=signum)
        raise SystemExit(128 + signum)

    def cell(self, weight, model, samples, profile=False):
        if profile:
            return self.out / "profiles" / model
        return self.out / "cells" / f"w{round(weight * 100):03d}" / model / f"n{samples:04d}"

    def metric(self, weight, model, samples, seed, profile=False):
        return self.cell(weight, model, samples, profile) / f"seed_{seed:05d}" / f"trial_{seed:05d}" / "metrics.json"

    def estimated_seconds(self, model, samples):
        # Conservative end-to-end estimates, including a fresh model/simulator.
        base, per_sample = {"100m": (85, .14), "300m": (90, .25), "1b": (95, .49), "4b": (120, 1.50)}[model]
        return base + per_sample * samples

    def run(self, weight, model, samples, seed, phase, profile=False):
        path = self.metric(weight, model, samples, seed, profile)
        if path.exists():
            return read(path)
        limit = self.deadline - 600 if profile else self.grid_deadline
        estimate = self.estimated_seconds(model, samples) * (1.5 if profile else 1)
        if time.time() + estimate > limit:
            self.event("budget_skip", phase=phase, model=model, samples=samples, seed=seed)
            return None
        for p, digest in self.hashes.items():
            assert hashlib.sha256((self.work / p).read_bytes()).hexdigest() == digest, p
        output = path.parent.parent
        output.mkdir(parents=True, exist_ok=True)
        sidecar = output.parent / "_study" / output.name
        sidecar.mkdir(parents=True, exist_ok=True)
        batch = 8 if model == "4b" else 16
        command = [sys.executable, "-m", "experiments", "run", "--task", "obstacle_reach",
                   "--model-size", model, "--samples", str(samples), "--batch-size", str(batch),
                   "--view-weights", str(1 - weight), str(weight), "--seed", str(seed), "--trials", "1",
                   "--models-dir", str(self.a.models_dir.resolve()), "--port", "7420", "--master-port", "29651",
                   "--output", str(output), "--no-report", "--flops", "once" if profile else "off"]
        if profile:
            command += ["--attn", "sdpa"]
        if (output / "config.json").exists():
            command += ["--resume"]
        write(sidecar / "study_command.json", command)
        write(sidecar / "study_metadata.json", {"phase": phase, "wrist_weight": weight, "profile": profile,
                                                "model": model, "samples": samples, "seed": seed})
        try:
            gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.used,utilization.gpu",
                                           "--format=csv"], text=True)
            (sidecar / "gpu_before.txt").write_text(gpu)
        except (OSError, subprocess.CalledProcessError):
            pass
        self.event("start", phase=phase, model=model, samples=samples, seed=seed, wrist=weight)
        write(self.out / "status.json", {"running": True, "phase": phase, "model": model, "samples": samples,
                                         "seed": seed, "wrist": weight, "started_epoch": time.time()})
        timeout = min(max(600, estimate * 3), self.deadline - time.time() - 600)
        with (sidecar / "runner.log").open("a") as log:
            self.child = subprocess.Popen(command, cwd=self.work,
                                          env={**os.environ, "PYTHONNOUSERSITE": "1"},
                                          stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                rc = self.child.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(self.child.pid, signal.SIGTERM)
                self.child.wait(timeout=30)
                rc = -15
        self.child = None
        if rc or not path.exists():
            self.event("runtime_failure", phase=phase, model=model, samples=samples, seed=seed, returncode=rc)
            write(sidecar / "study_failure.json", {"returncode": rc, "phase": phase})
            return False
        result = read(path)
        assert result["planning_steps_executed"] == 8
        assert result["success"] == (result["final_distance_m"] <= .05)
        self.event("completed", phase=phase, model=model, samples=samples, seed=seed, wrist=weight,
                   success=result["success"], final_cm=100 * result["final_distance_m"], wall_s=result["trial_wall_s"])
        return result

    @staticmethod
    def rank(rows):
        return sum(r["success"] for r in rows), -statistics.mean(r["final_distance_m"] for r in rows)

    def reference(self):
        # The initial public-runner reference was launched while this controller
        # was prepared. Wait for it rather than contend for the GPU.
        if self.a.reference_pid:
            while True:
                try:
                    state = Path(f"/proc/{self.a.reference_pid}/stat").read_text().split()[2]
                except FileNotFoundError:
                    break
                if state == "Z":
                    break
                time.sleep(5)
        current = self.run(0, "1b", 256, 11, "reference")
        assert current, "Reference episode did not complete"
        old = self.a.baseline.resolve()
        rows = [read(old / f"seed_{s}/trial_{s:05d}/metrics.json") for s in SEEDS]
        previous = next(r for r in rows if r["seed"] == 11)
        delta = abs(previous["final_distance_m"] - current["final_distance_m"])
        old_scene = read(old / "seed_11/trial_00011/scene.json")
        new_scene = read(self.metric(0, "1b", 256, 11).with_name("scene.json"))
        poses_match = all(old_scene[k]["pose"] == new_scene[k]["pose"] for k in ("init", "goal"))
        use_history = poses_match and delta <= .001 and previous["success"] == current["success"]
        write(self.out / "reference_validation.json", {"final_distance_difference_m": delta,
                  "actual_poses_match": poses_match, "historical_camera_reference_accepted": use_history,
                  "historical_source": str(old), "note": "Scaling-grid episodes are fresh/current-study, not historical."})
        if not use_history:
            rows = [self.run(0, "1b", 256, seed, "fresh_camera_reference") for seed in SEEDS]
            assert all(rows), "Fresh camera reference incomplete"
        return rows

    def choose_weight(self):
        selected = self.out / "camera_selection.json"
        if selected.exists():
            return read(selected)["selected_wrist_weight"]
        baseline = self.reference()
        base_pilot = [r for r in baseline if r["seed"] in PILOT]
        candidates = [(0., base_pilot)]
        for weight in (.2, .1):
            rows = [self.run(weight, "1b", 256, seed, "wrist_pilot") for seed in PILOT]
            if all(rows):
                candidates.append((weight, rows))
        best_weight, best_rows = max(candidates, key=lambda item: self.rank(item[1]))
        selected_weight = 0.
        confirmation = None
        if best_weight and self.rank(best_rows) > self.rank(base_pilot):
            confirmation = [self.run(best_weight, "1b", 256, seed, "wrist_confirmation") for seed in SEEDS]
            if all(confirmation) and self.rank(confirmation) > self.rank(baseline):
                selected_weight = best_weight
        result = {"selected_wrist_weight": selected_weight,
                  "pilot": [{"weight": w, "successes": self.rank(r)[0], "n": len(r),
                             "mean_final_cm": -100*self.rank(r)[1]} for w, r in candidates],
                  "baseline": {"successes": self.rank(baseline)[0], "n": len(baseline),
                               "mean_final_cm": -100*self.rank(baseline)[1]},
                  "nominated_weight": best_weight,
                  "confirmation": None if not confirmation else
                      {"completed": sum(bool(r) for r in confirmation),
                       "successes": sum(r["success"] for r in confirmation if r),
                       "mean_final_cm": statistics.mean(100*r["final_distance_m"] for r in confirmation if r)}}
        write(selected, result)
        self.event("camera_selected", **result)
        return selected_weight

    def grid(self, weight, models, seeds, phase):
        cells = [(model, samples) for samples in SAMPLES for model in models]
        for seed in seeds:
            shift = (seed - SEEDS[0]) % len(cells)
            order = cells[shift:] + cells[:shift]
            for model, samples in order:
                if self.run(weight, model, samples, seed, phase) is None:
                    return False
        return True

    def execute(self):
        weight = self.choose_weight()
        if self.grid(weight, MODELS, SEEDS[:5], "core_first_five"):
            self.grid(weight, ["4b"], SEEDS[:3], "four_b_first_three")
            self.grid(weight, MODELS, SEEDS[5:], "core_extension")
            for seed in SEEDS[3:5]:
                required = sum(self.estimated_seconds("4b", n) for n in SAMPLES)
                if time.time() + required > self.grid_deadline:
                    break
                self.grid(weight, ["4b"], [seed], "four_b_extension")
        for model in MODELS + ["4b"]:
            if self.run(weight, model, 16, 10, "flop_profile", profile=True) is None:
                break
        for p, digest in self.hashes.items():
            assert hashlib.sha256((self.work / p).read_bytes()).hexdigest() == digest, p
        write(self.out / "status.json", {"running": False, "phase": "finished",
                                         "selected_wrist_weight": weight, "finished_epoch": time.time()})
        self.event("study_finished", selected_wrist_weight=weight)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worktree", type=Path, required=True)
    p.add_argument("--models-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--deadline", required=True, help="ISO UTC deadline, e.g.2026-12-01T21:18:14+00:00")
    p.add_argument("--reference-pid", type=int)
    Study(p.parse_args()).execute()


if __name__ == "__main__":
    main()
