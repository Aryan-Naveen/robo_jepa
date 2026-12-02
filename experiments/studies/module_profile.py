"""Encoder against predictor calls and seconds per episode (handoff.md, experiment 2):

    python experiments/studies/module_profile.py outputs/e2/1b/n*

One row per run directory, averaged over its episodes. Calls and seconds are per episode; candidate forwards is
predictor calls times their batch size; encoder share is encoder seconds over encoder plus predictor seconds; the
ms per call are medians; planner overhead is the part of a planning decision's time that is not a model call.
"""
import glob, json, statistics as st, sys

print("| run | N | B | encoder calls | encoder s | predictor calls | candidate forwards | predictor s "
      "| encoder share | encoder ms/call | predictor ms/call | planner overhead |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for run in sys.argv[1:]:
    cfg = json.load(open(f"{run}/config.json"))
    enc_n, enc_s, enc_ms, pred_n, pred_s, pred_ms, fwd, over = [], [], [], [], [], [], [], []
    for path in sorted(glob.glob(f"{run}/trial_*/efficiency.json")):
        e = json.load(open(path))
        calls = e["calls"]
        enc = [c["latency_s"] for c in calls if c["module"] == "encoder"]
        pred = [c for c in calls if c["module"] == "predictor"]
        enc_n.append(len(enc)); enc_s.append(sum(enc)); enc_ms += enc
        pred_n.append(len(pred)); pred_s.append(sum(c["latency_s"] for c in pred))
        pred_ms += [c["latency_s"] for c in pred]; fwd.append(sum(c["batch_size"] for c in pred))
        for d in e["decisions"]:  # time inside a planning decision that is not a model call
            inside = sum(c["latency_s"] for c in calls[d["first_call"]:d["last_call_exclusive"]])
            over.append(1 - inside / d["latency_s"])
    m = st.mean
    print(f"| {run} | {cfg['samples']} | {cfg['batch_size']} | {m(enc_n):.0f} | {m(enc_s):.2f} | {m(pred_n):.0f} "
          f"| {m(fwd):.0f} | {m(pred_s):.1f} | {100 * m(enc_s) / (m(enc_s) + m(pred_s)):.1f}% "
          f"| {1000 * st.median(enc_ms):.0f} | {1000 * st.median(pred_ms):.0f} | {100 * m(over):.1f}% |")
