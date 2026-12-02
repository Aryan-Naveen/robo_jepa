"""Read immutable study artifacts and export paired metric/coverage tables."""
import csv
import json
import math
from pathlib import Path
import statistics


MODELS = ["100m", "300m", "1b", "4b"]
SAMPLES = [16, 64, 256]
IDENTIFIERS = {"seed", "task", "model_size", "samples", "elites", "distance_reference"}


def read(path):
    return json.loads(Path(path).read_text())


def flatten(value, prefix=""):
    result = {}
    for key, item in value.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(item, dict):
            result.update(flatten(item, name))
        elif not isinstance(item, list):
            result[name] = item
    return result


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def wilson(successes, n):
    if not n:
        return None, None
    z = 1.959963984540054
    p = successes / n
    d = 1 + z*z/n
    mid = (p + z*z/(2*n)) / d
    half = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return mid-half, mid+half


def profile_costs(root, row, metric):
    """Estimate arithmetic from a separate same-shape SDPA/FLOP profile.

    Timing/SR runs retain FLOPs-off. Active CEM calls scale with N; context and
    encoder calls do not. Reject extrapolation if observed call/token counts do
    not agree. The estimates do not claim to count Sage kernel instructions.
    """
    model, n = row["model"], row["samples"]
    path = root / "profiles" / model / "seed_00010/trial_00010/efficiency.json"
    if not path.exists():
        return {}, {}, "no separate FLOP profile"
    prof = read(path)
    actual = read(Path(row["source"]) / "efficiency.json")
    ratio = n / 16
    derived, sequences = {}, {}
    for module in ("encoder", "predictor"):
        p = [c for c in prof["calls"] if c["module"] == module]
        a = [c for c in actual["calls"] if c["module"] == module]
        if not p or any(not finite(c.get("flops")) for c in p):
            return {}, {}, "profile has missing FLOPs"
        total = 0
        for active in (False, True):
            pp = [c for c in p if (c["decision"] is not None) == active]
            aa = [c for c in a if (c["decision"] is not None) == active]
            scale = ratio if active else 1
            if len(aa) != len(pp)*scale or sum(c["output_tokens"] for c in aa) != sum(c["output_tokens"] for c in pp)*scale:
                return {}, {}, "call/token counts differ from profile extrapolation"
            total += scale*sum(c["flops"] for c in pp)
        derived[f"estimated.{module}.flops"] = total
        derived[f"estimated.{module}.macs"] = total / 2
    sequences["estimated.predictor.flops"] = [
        ratio*sum(c["flops"] for c in prof["calls"] if c["module"] == "predictor" and c["decision"] == d["index"])
        for d in metric["decisions"]]
    return derived, sequences, "separate SDPA profile; active calls scaled by candidate count"


def collect(root):
    root = Path(root)
    rows, sequences, profiles = [], {}, []
    for path in sorted((root / "cells").glob("w*/*/n*/seed_*/trial_*/metrics.json")):
        trial = path.parent
        config = read(trial.parent / "config.json")
        metric = read(path)
        hardware = read(trial / "hardware.json")
        assert metric["planning_steps_executed"] == 8
        assert metric["distance_reference"] == "goal_pose"
        assert metric["success"] == (metric["final_distance_m"] <= .05)
        weight = config.get("view_weights", [.5, .5])[1]
        row = {"model": config["model_size"], "samples": config["samples"], "seed": metric["seed"],
               "wrist_weight": weight, "batch_size": config["batch_size"], "source": str(trial),
               "predictor_parameters": hardware["predictor_parameters"],
               "checkpoint_step": config["checkpoint_step"], "metrics": flatten(metric)}
        row["metrics"].update({
            "success_at_10cm": metric["final_distance_m"] <= .10,
            "success_at_15cm": metric["final_distance_m"] <= .15,
            "planning_latency_per_decision_s": metric["planning_latency_total_s"] / metric["planning_steps_executed"],
        })
        seq = {key: metric[key] for key in ("distance_by_step", "progress_by_step")}
        for d in metric["decisions"]:
            for key, value in flatten(d).items():
                if key not in {"index", "global_step", "first_call", "last_call_exclusive"}:
                    seq.setdefault("decisions." + key, []).append(value)
        derived, derived_seq, reason = profile_costs(root, row, metric)
        row["metrics"].update(derived)
        seq.update(derived_seq)
        profiles.append({"source": str(trial), "status": reason})
        rows.append(row)
        sequences[str(trial)] = seq
    failures = []
    for path in (root / "cells").glob("w*/*/n*/_study/seed_*/study_failure.json"):
        data = read(path.parent / "study_metadata.json")
        cell = path.parent.parent.parent
        if not (cell / path.parent.name / f"trial_{data['seed']:05d}/metrics.json").exists():
            failures.append({**data, "source": str(path)})
    return rows, sequences, failures, profiles


def group(rows, weight, seeds=None, models=None):
    result = {}
    for row in rows:
        if abs(row["wrist_weight"] - weight) > 1e-8:
            continue
        if seeds is not None and row["seed"] not in seeds:
            continue
        if models is not None and row["model"] not in models:
            continue
        key = row["model"], row["samples"]
        result.setdefault(key, []).append(row)
    for key, items in result.items():
        seeds_found = [r["seed"] for r in items]
        if len(seeds_found) != len(set(seeds_found)):
            raise ValueError(f"Duplicate seed in cell {key}")
    return result


def summary(rows, weight, failures=()):
    groups = group(rows, weight)
    result = []
    for model in MODELS:
        for n in SAMPLES:
            rr = groups.get((model, n), [])
            failed = [r for r in failures if r["model"] == model and r["samples"] == n
                      and abs(r["wrist_weight"]-weight) < 1e-8]
            successes = sum(r["metrics"]["success"] for r in rr)
            fields = sorted(set().union(*(r["metrics"] for r in rr))) if rr else []
            means, counts = {}, {}
            for key in fields:
                if key in IDENTIFIERS:
                    continue
                values = [r["metrics"].get(key) for r in rr if finite(r["metrics"].get(key))
                          and (key != "planning_steps_to_success" or r["metrics"]["success"])]
                means[key] = statistics.mean(values) if values else None
                counts[key] = len(values)
            result.append({"model": model, "samples": n, "completed": len(rr), "runtime_failures": len(failed),
                           "successes": successes, "success_rate_completed": successes/len(rr) if rr else None,
                           "success_rate_including_runtime_failures": successes/(len(rr)+len(failed)) if rr or failed else None,
                           "wilson95": wilson(successes, len(rr)), "seeds": sorted(r["seed"] for r in rr),
                           "means": means, "metric_observation_counts": counts})
    return result


def export(root, destination):
    root, destination = Path(root), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    rows, sequences, failures, profiles = collect(root)
    selection = read(root / "camera_selection.json") if (root / "camera_selection.json").exists() else {"selected_wrist_weight": 0, "pending": True}
    weight = selection["selected_wrist_weight"]
    table = summary(rows, weight, failures)
    payloads = {"episodes.json": rows, "per_step_metrics.json": sequences, "cell_summary.json": table,
                "runtime_failures.json": failures, "flop_profile_coverage.json": profiles,
                "camera_selection.json": selection}
    for name, data in payloads.items():
        (destination / name).write_text(json.dumps(data, indent=2) + "\n")
    from experiments.metrics import module_metrics
    pooled = []
    for (model, n), items in group(rows, weight).items():
        calls = [c for r in items for c in read(Path(r["source"]) / "efficiency.json")["calls"]]
        pooled.append({"model": model, "samples": n, "n_episodes": len(items),
                       "modules": {name: module_metrics([c for c in calls if c["module"] == name])
                                   for name in ("encoder", "predictor")}})
    (destination / "pooled_module_metrics.json").write_text(json.dumps(pooled, indent=2) + "\n")
    flat = [{**{k: v for k, v in r.items() if k != "metrics"}, **r["metrics"]} for r in rows]
    if flat:
        fields = sorted(set().union(*(r.keys() for r in flat)))
        with (destination / "episodes.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fields)
            writer.writeheader()
            writer.writerows(flat)
    keys = sorted(set().union(*(r["metrics"].keys() for r in rows))) if rows else []
    catalog = {}
    for key in keys:
        values = [r["metrics"].get(key) for r in rows]
        numeric = sum(finite(v) for v in values)
        catalog[key] = {"numeric_observations": numeric, "total_episodes": len(rows),
                        "role": "identifier/control" if key in IDENTIFIERS else "metric",
                        "plottable": numeric > 0 and key not in IDENTIFIERS,
                        "note": "Unmeasured in timing runs; see separately profiled estimates" if not numeric and key.endswith(("flops", "macs")) else None}
    (destination / "metric_catalog.json").write_text(json.dumps(catalog, indent=2) + "\n")
    return rows, sequences, failures, table, catalog, selection
