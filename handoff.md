# Handoff: experiments for cheaper RoboJEPA planning with the 1B predictor

RoboJEPA plans robot motion by scoring many candidate action sequences with a latent world model (the *predictor*,
22M to 1B parameters). The predictor is almost all of the planning time. These experiments ask how to make planning
with the 1B predictor cheaper without losing the task outcome, by quantization and by a cascade in which a small
predictor filters candidates for 1B.

## 1. Experiments at a glance

| # | experiment | produces |
|---|---|---|
| 1 | Sweep the number of candidates N for 1B alone | the outcome-versus-N curve and **N\***, the sample size at its knee |
| 2 | Runtime profile: predictor calls against encoder calls as N grows | the case for quantizing the predictor: its calls scale with the sample size, the encoder's do not |
| 3 | Quantization of 1B, by method, bit width and batch size | prediction error, runtime, peak memory and tensor distributions per variant |
| 4 | Cascade at N\*: 22M, 50M, 100M (and, on the MI325X, a distilled 22M) score N\* candidates, 1B re-scores the top N\*/4 | whether each keeps 1B's outcome, and at what planning time |
| 5 | The same cascade with the quantized 1B at N\* | whether the two speed-ups stack |
| 6 | Iso-latency: 1B alone at the sample size that costs what the 22M + 1B cascade costs at N\* | which planner ends closer to the goal at equal planning time |

Experiment 1 gates 4, 5 and 6: N\* is fixed from it. Experiment 2 is a half-hour run per machine and can go first.
Experiment 3 does not depend on N\* and can run alongside. The distillation (4.7) is for the MI325X recipient only,
and starts only after that recipient has confirmed a plan for it.

Everything runs on three machines: an **AMD Instinct MI325X**, **NVIDIA H200s** and an **RTX 4090**. The code has
to run on all three (section 5). Start from branch **`michal-team-cascade`** (`b199781`) of
`https://github.com/Aryan-Naveen/robo_jepa`.

| piece | state |
|---|---|
| Benchmark; 1B and small models alone; cascade with any released draft size | exists |
| SmoothQuant W8A8 (`--quant w8a8_smooth`), SageAttention (`--attn sage`) | exist; calibration files for 100M, 300M, 1B only |
| Speed, memory and prediction-error bench without the simulator (`experiments bench`) | exists |
| Time and peak memory per predictor call, per decision, per episode | recorded by every run |
| N = 1, 20 and 24 in the sweep | N = 1 needs a code change; N = 20 and 24 need `--batch-size 10` and `12` |
| Per-operation profile inside the predictor (experiment 3) | to build |
| QuaRot; 4-bit activations (W8A4); FlashAttention-3 in FP8 | to build |
| Tensor-distribution capture before and after quantization | to build |
| Quantizing the target but not the draft; loading a draft from a custom checkpoint | to build (two flags) |
| Distilling 1B into 22M | to build; MI325X recipient only, after confirming a plan (4.7) |
| A ROCm environment for the MI325X | to build; the pinned environment is CUDA only |

## 2. Context

### 2.1 Planner and terms

- **Decision.** The planner replans before every executed action; an episode here has 8 decisions.
- **CEM.** Within a decision: sample N action sequences from a Gaussian, roll the predictor forward for each, score
  each by how close its predicted frame is to the goal image, keep the best (the *elites*), refit, repeat. Four
  iterations on the first decision, two on each later one.
- **N** (`--samples`): candidates per CEM iteration, the "sample size".
- **B** (`--batch-size`, default 16): candidates per predictor call. N = 64 is scored in N/16 = 4 batches.
- **Cascade** (the team's "spec dec"): a small *draft* predictor (the speculator) scores all N candidates and the
  *target* (1B) re-scores only the draft's best M (`--rescore M`). Elites, the refit and the executed plan use the
  target's scores only.
- **Reached**: the episode ends with the end effector within 5 cm of the goal pose.
- **Final distance**: that distance in cm (`final_distance_goal_pose_m` in `trials.csv`), the primary metric.

### 2.2 Benchmark

RoboCasa ObstacleReach with this branch's defaults: the arm moves from one side of a kitchen fixture to the other.
`python -m experiments run --task obstacle_reach` resolves to:

| setting | value |
|---|---|
| obstacle | CoffeeMachine, kitchen scene 0, left to right, start to goal 20–35 cm |
| episodes | seeds 10–19 |
| horizon, executed actions | 2, 8 |
| CEM | 4 iterations then 2; Gaussian proposals; elites 25% of N; executes the best sampled plan |
| actions | up to 0.12 m, one predictor call per action |
| score | goal similarity, half last step and half mean over steps; external camera only |
| predictor arithmetic | **fp16 weights with SageAttention** (`quant: fp16`, `attn: sage`), not the stock kernel |
| model, N, B | 1B, 256, 16 |

Each outcome experiment runs on **30 episodes: three obstacles × seeds 10–19**. The obstacles are the coffee
machine, the toaster (`--obstacle-class Toaster`) and the paper towel holder (`--obstacle-class Accessory`).

The 1B predictor has 40 blocks at width 1536, 12 query heads sharing 4 key/value heads, RMSNorm, normalised queries
and keys, RoPE, attention over a window of 8 frames, 600 tokens per frame and 202 linear layers. 22M has 7 blocks
at width 512, 50M has 10 blocks. All sizes share one frozen encoder and feature space.

### 2.3 Reference points for 1B alone (RTX 4090, coffee machine, seeds 10–19)

Planning seconds are per episode.

| planner | flags after the base command | reached | mean cm | planning s | episode s |
|---|---|---|---|---|---|
| 1B alone, N = 64 | `--samples 64` | 6/10 | 10.3 | 37.6 | 132 |
| 1B alone, N = 256 | (defaults) | 7/10 | 5.0 | 149.2 | 244 |

- **More candidates help 1B.** N = 256 against N = 64: paired difference −5.3 cm (95% bootstrap interval −11.3 to
  −0.4) for 4.0 times the planning time.
- **About 70 to 95 s of every episode is not planning** (model loading, simulator, rendering).
- **Memory.** Peak allocated for 1B alone at B = 16: 9.8 GiB. In the bench (1B, B = 16, 4 context frames, 5
  rollout steps) the peak is 9.3 GB: KV cache 6.0 GB, weights 2.0 GB. int8 weights take the weights to 1.0 GB and
  the peak to 8.5 GB, so a large memory reduction has to come from the KV cache and activations.
- **Quantization so far** (RTX 5090, 1B, B = 16): fp16 255 ms per predictor step; SmoothQuant W8A8 215 ms (−16%);
  SageAttention alone 238 ms (−7%); both 197 ms (−23%). Rollout L1 on DROID holdout against fp16's 0.2309: +0.52%,
  +0.009%, +0.53%; plain W8A8 without SmoothQuant +1.81%. int8 1B has not been run on this benchmark.

## 3. Setup

```bash
git clone https://github.com/Aryan-Naveen/robo_jepa.git && cd robo_jepa
git checkout michal-team-cascade
micromamba create -y -p ./env -f experiments/environment-cu128.yml   # Python 3.11, torch 2.7.1+cu128, mujoco 3.3.1
export PATH=$PWD/env/bin:$PATH
pip install --no-deps sageattention==1.0.6
# RoboCasa, once, from a directory with no robocasa/ folder in it (about 23 GB of kitchen assets)
echo n | python -m robocasa.scripts.setup_macros; echo n | python -m robosuite.scripts.setup_macros
echo y | python -m robocasa.scripts.download_kitchen_assets
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
```

- **Models.** Predictors from `https://dl.fbaipublicfiles.com/robojepa/wm/wm-<size>/cooldown_<size>_<step>.pth.tar`
  (22m 150k, 50m 120k, 100m 150k, 1b 300k) into `models/wm-scaling-<size>-norms/`, each with `config.json` from
  `configs/released/wm-<size>/` and `encoder.pth.tar` linked to the 28.8 GB encoder
  `https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitG_384.pt`.
- **DROID holdout** (prediction error, calibration, tensor distributions): convert with
  `scripts/data_processing/convert_droid.py`. The published L1 numbers use 1024 clips. Use one clip set for every
  variant and machine.
- **On the 4090 host** everything is in place under `R=/data2/mlewkowicz/6.5940-TinyML`: environment `$R/env`,
  models `$R/models`, data `$R/droid`, existing results `$R/results/team/`, job scripts `$R/ops/` (download and
  DROID-fetch scripts, the job queue), table scripts `$R/project/compressed_report/`. The GPU there is shared: one
  project job at a time through `$R/ops/queue.sh`, and never stop the other jobs.
- **The MI325X** needs its own environment with a ROCm build of PyTorch.

Base command, and the check to run first on each machine:

```bash
RUN="python -m experiments run --task obstacle_reach --models-dir models"
$RUN --samples 64 --trials 1 --output outputs/check/smoke        # one episode, seed 10
$RUN --samples 64 --output outputs/check/1b_n0064 --resume       # ten seeds
$RUN --samples 64 --output outputs/check/1b_n0064_again --resume # the same again
```

The two ten-seed runs must give the same ten distances. On the 4090 they do, to the digit (2.8, 32.7, 2.6, 31.1,
1.8, 4.8, 2.3, 7.4, 1.7, 16.2 cm). On an RTX 5090 they did not, because anti-aliased renders differed by a few
pixels between processes; `--render-samples 0` removed that. If a machine does not repeat itself, use
`--render-samples 0` for every run on it. `--dry-run` prints the resolved configuration without running.

Several jobs on one host each need their own `--gpu`, `--port` (default 7300) and `--master-port` (default 29531).
Timed runs get a GPU to themselves.

## 4. The experiments

### 4.1 Experiment 1: outcome and latency against sample size

How does the final distance fall as N grows, and where does it flatten?

| | |
|---|---|
| model | 1B alone |
| N | 1, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 32, 64, 128, 256 |
| episodes | 3 obstacles × seeds 10–19 |
| everything else | benchmark defaults |
| report | mean final distance with a bootstrap interval, reached, and planning seconds per decision, each against N; per obstacle and pooled |

```bash
for OBS in CoffeeMachine Toaster Accessory; do
  for N in 2 4 6 8 10 12 14 16 20 24 32 64 128 256; do
    B=16; [ $N -eq 20 ] && B=10; [ $N -eq 24 ] && B=12
    $RUN --model-size 1b --obstacle-class $OBS --samples $N --batch-size $B \
         --output outputs/e1/1b_$OBS/n$(printf %04d $N) --resume
  done
done
```

What the runner does with each N:

| N | 1 | 2 | 4 | 6 | 8 | 10–16 | 20 | 24 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| batch | refused | N | N | N | N | N | 10 (set by hand) | 12 (set by hand) | 16 | 16 | 16 | 16 |
| elites | – | 2 | 2 | 3 | 4 | 4 | 5 | 6 | 8 | 16 | 32 | 64 |

- **N = 1 is refused** by `experiments/runner.py` (CEM needs two candidates to refit). It needs a small change and a
  definition; the natural one is a single plan drawn from the proposal and executed, with no refit.
- **N = 20 and N = 24** are not divisible by the default batch of 16; the loop sets 10 and 12, so each is scored
  in two batches.
- **At N = 2 every candidate is an elite**, so CEM selects nothing beyond the final best-of-two.
- On the 4090 a ten-episode run takes 16–19 min up to N = 32, 22 min at 64 and 41 min at 256: roughly 14 to 16 GPU
  hours for the sweep on three obstacles.

**N\*.** The sample size at the knee of the curve, or just before the plateau. It is then fixed for experiments 4,
5 and 6. Write the rule for picking it down before reading the curve (a proposal is in section 8). Ten seeds
resolve differences of about 5 cm, so if compute allows run every N a second time with
`--planner-seed-offset 1000` (same tasks, another draw of the planner's noise) and pool.

### 4.2 Experiment 2: runtime profile

Why quantize the predictor and not the encoder? Because the planner's compute is set by predictor calls, and those
are set by the sampling strategy. This experiment shows that with one table per machine, from a run of about half
an hour.

What to expect, per episode on this benchmark:

- **Encoder calls: 20, whatever N is.** The encoder runs on observations and the goal image, at batch 1, never on
  candidates.
- **Predictor calls: 34 · N/B + 7.** Every CEM iteration rolls all N candidates forward in N/B batches, one call
  per rollout step: 4 iterations on the first decision and 2 on each later one, 2 steps per rollout (1 on the last
  decision), plus 7 calls between decisions.

**Protocol**, on each of the three machines:

**Step 1: conditions.** Nothing else on the GPU (`nvidia-smi`, or `rocm-smi` on the MI325X). The same commit and
environment as experiment 1. Benchmark defaults for everything not set below, which means fp16 weights, the default
attention kernel, B = 16 and FLOP counting off. Every model call is then timed with a GPU synchronise before and
after it and written to `efficiency.json`; nothing needs to be added to the code.

**Step 2: runs.** 1B alone on the coffee machine, three episodes (seeds 10–12) at four sample sizes, about half an
hour on the 4090:

```bash
for N in 2 16 64 256; do
  $RUN --model-size 1b --samples $N --trials 3 --output outputs/e2/1b/n$(printf %04d $N)
done
```

**Step 3: extract.** Save the script below as `module_profile.py` and run
`python module_profile.py outputs/e2/1b/n*`. It prints one row per run, averaged over its episodes.

```python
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
```

Columns: calls and seconds are per episode; *candidate forwards* is predictor calls times their batch size;
*encoder share* is encoder seconds over encoder plus predictor seconds; the ms per call are medians; *planner
overhead* is the part of a planning decision's time that is not a model call (CEM's sampling, selection and refit).

**Step 4: check the counts before reading the times.** Encoder calls must be 20 at every N. Predictor calls must be
41, 41, 143 and 551 for N = 2, 16, 64, 256 (143 and 551 are measured on the 4090; 41 follows from the formula
above). Anything else means the configuration is not the benchmark's.

**Step 5: report**, per machine: the table; a plot of encoder seconds and predictor seconds per episode against N;
the GPU, the torch and CUDA or ROCm versions and the attention kernel, from `hardware.json`. The first encoder call
and the first predictor call of an episode include warm-up (165 against 56 ms and 538 against 268 ms on the 4090);
the seconds columns include it, the medians do not.

**Step 6: read it.** The claim holds on a machine if encoder calls and seconds do not change with N while predictor
seconds grow with it, and planner overhead stays at a few percent or less, so that planning time is predictor time.

**Step 7: the full curve, later.** When experiment 1 has finished, run the same script over all its directories
(`outputs/e1/1b_*/n*`) to get the table at every N, and report the encoder's share at N\*.

Reference output on the 4090 (ten episodes each):

| N | B | encoder calls | encoder s | predictor calls | candidate forwards | predictor s | encoder share | encoder ms/call | predictor ms/call | planner overhead |
|---|---|---|---|---|---|---|---|---|---|---|
| 64 | 16 | 20 | 1.27 | 143 | 2183 | 37.9 | 3.2% | 56 | 268 | 0.9% |
| 256 | 16 | 20 | 1.27 | 551 | 8711 | 148.9 | 0.8% | 56 | 268 | 0.6% |

The encoder is the larger network (1.85B parameters against 1.02B) and it is not free per call. It is the call
count that makes the predictor the cost, which is why experiment 3 quantizes the 1B predictor.

The rest of an episode's wall time (70 to 95 s of simulator, rendering and model loading) is not model compute and
is the same for every planner.

### 4.3 Experiment 3: quantization of 1B

Two families, for the two parts of a block:

| part of the block | methods | state |
|---|---|---|
| outside the attention computation: every linear layer | SmoothQuant and QuaRot, each at **W8A8** and **W8A4** | SmoothQuant W8A8 exists; the other three are to build |
| the attention computation itself | SageAttention (int8 QK<sup>T</sup>) and FlashAttention-3 in FP8 | SageAttention exists; FA3 FP8 is to build and runs on the H200 only |

QuaRot and FA3 FP8 are the two expected to bring a significant memory reduction. Reference rows: fp16 weights with
stock attention (`--quant fp16 --attn sdpa`, PyTorch's FlashAttention backend) and plain W8A8 without SmoothQuant
(`w8a8_fused`).

| | |
|---|---|
| model | 1B |
| grid | {fp16, SmoothQuant W8A8, SmoothQuant W8A4, QuaRot W8A8, QuaRot W8A4} × {stock, SageAttention, FA3 FP8} |
| batch size | B = 1, 4, 16, 64, with N fixed |
| metrics | rollout L1 on DROID holdout; runtime; peak memory split into weights, KV cache and the rest; the per-operation profile per variant |
| also | tensor distributions before and after each method |

**Per-operation profile (to build).** Split one predictor call into: the attention kernel (QK<sup>T</sup>, softmax,
PV); the linear layers, separated into attention projections and MLP; norms, RoPE and elementwise work; KV-cache
handling. Run it first on fp16 with stock attention at B = 1, 4, 16, 64, then per variant. It says how much each
family can save: SmoothQuant and QuaRot act on the linear layers, SageAttention and FA3 on the kernel. The existing
recorder (`Recorder` in `experiments/instrument.py`) times whole forwards with `torch.cuda.synchronize` around them;
the per-operation profile needs the same care one level down, and its total should be checked against an
uninstrumented call. Code to hook: `app/robo_jepa/robo_jepa/models/utils/attention.py` and `modules.py`,
`experiments/sage_attn.py`, `experiments/quant.py`. Priors to confirm or refute: the first and second call of a
rollout cost 268 and 281 ms at B = 16 on the 4090, so attention over a longer cache adds little and the linear
layers look like most of the cost; SageAttention on top of int8 linears removes a further 8–12% of a step in the
bench.

For the variants that exist today, without the simulator:

```bash
for B in 1 4 16 64; do
  python -m experiments bench --model-size 1b --models-dir models --batch-size $B --ctx-frames 2 --horizon 2 \
      --variants fp16 fp16+sage w8a8_fused w8a8_smooth w8a8_smooth+sage --out results/bench/1b_b$B.json
done
python -m experiments bench --model-size 1b --models-dir models --holdout --holdout-data data/droid \
    --variants fp16 fp16+sage w8a8_fused w8a8_smooth w8a8_smooth+sage --out results/bench/1b_holdout.json
```

`--ctx-frames 2 --horizon 2` is this benchmark's planner shape; the defaults (4 and 5) are the shape of the
published tables, so run both. `bench` reports ms per step, peak GPU memory, KV-cache size and predictor size, and
with `--holdout` the rollout L1 over steps 1–9.

In the planner, "N fixed" means the same N candidates scored in N/B calls:
`$RUN --samples 64 --batch-size $B --quant ... --attn ...`. B cannot exceed N, so if N\* is below 64 run this at
N = 64 and at N\* for the B that divide it. 1B at B = 64 probably does not fit in the 4090's 24 GB; an
out-of-memory there is a result to record.

For the variants worth keeping, the outcome check: 1B alone at N\* with the variant against 1B alone at N\* in
fp16, same 30 episodes, paired.

**Tensor distributions**, before and after each method:
- Linear path: per layer, the input activation's per-channel maximum and tail and the weight's per-channel range,
  before and after SmoothQuant's scaling and QuaRot's rotation; then the layer's output error at W8A8 and W8A4.
- Attention path: queries and keys (after their norm and RoPE), values, and the attention output; the output's
  error under SageAttention and under FA3 FP8 against fp16.
- End to end: rollout L1 per step, to show how error grows along a rollout.

`python -m experiments calibrate` already hooks every predictor linear and records per-input-channel maxima on
DROID holdout rollouts; `experiments/smoothquant.py` documents which layers its scaling folds into.

Notes on the pieces to build:
- **4-bit activations.** The int8 path is a real int8 matrix product (`torch._int_mm` in a compiled graph); stock
  PyTorch has nothing narrower. W8A4 therefore gives accuracy, distributions and outcomes as simulated arithmetic
  on every machine (`w8a8_fake` in `experiments/quant.py` is the template) but no speed or memory number without a
  kernel. Activations are quantized per token, symmetric and dynamic; weights per output channel.
- **QuaRot** (`github.com/spcl/QuaRot`) fuses randomised Hadamard rotations into the weights so hidden states lose
  their outlier channels, and adds online Hadamard transforms inside attention so keys and values can be quantized.
  For this model: fold RMSNorm gains into the next linear before rotating; carry the rotation through everything
  that reads or writes the residual stream (input embedding, action and state tokens, output projection); put the
  query/key transform after their norm and RoPE; allow for 12 query heads sharing 4 key/value heads. Its KV-cache
  quantization is the part that addresses the 6 GB.
- **SageAttention** is used only when the head dimension is 64, 96 or 128 and the call is unmasked; otherwise the
  wrapper silently uses the stock kernel and counts it (`STATS` in `experiments/sage_attn.py`). Check the counter
  for each model size.
- **FA3 FP8**: wire it in where `sage_attn.py` patches attention. Take its accuracy from the real kernel on the
  H200; casting to FP8 and back is not the same arithmetic.

### 4.4 Experiment 4: the cascade at N\*

At the fixed sample size, does a small draft choosing which candidates 1B scores keep 1B's outcome, and at what
planning time?

| | |
|---|---|
| target | 1B |
| drafts | 22M, 50M, 100M as released; on the MI325X also the 22M distilled from 1B (4.7) |
| sample size | N\*: the draft scores N\* candidates |
| re-scored by 1B | the draft's top M = N\*/4 |
| episodes | 3 obstacles × seeds 10–19 per arm |
| reference | 1B alone at N\*, from experiment 1, on the same 30 episodes |
| report | reached, mean final distance, paired difference to the reference with a 95% bootstrap interval, planning seconds split into target and draft, peak memory |

```bash
M=$((NSTAR / 4))
for OBS in CoffeeMachine Toaster Accessory; do
  for D in 22m 50m 100m; do
    $RUN --obstacle-class $OBS --samples $NSTAR --cascade-draft $D --rescore $M \
         --output outputs/e4/${D}_1b_$OBS/n$(printf %04d $NSTAR) --resume
  done
done
```

The runner sets a cascade's elite count from the M re-scored candidates (a quarter of M, at least 4, at most M/2),
not from N\* as for 1B alone.

### 4.5 Experiment 5: the cascade with the quantized 1B

The arms of 4.4 with the 1B target replaced by its quantized variant, at the same N\* and M, on the same 30
episodes. Use the variant experiment 3 selects, by a rule fixed before reading experiment 3. Add **quantized 1B
alone at N\*** as a reference.

```bash
$RUN --obstacle-class $OBS --samples $NSTAR --cascade-draft 22m --rescore $M --quant w8a8_smooth --attn sage \
     --output outputs/e5/22m_1bint8_$OBS/n$(printf %04d $NSTAR) --resume
```

- The runner gives the draft the target's `--quant` and `--attn`. Quantizing only the target needs a new flag.
- With `--quant w8a8_smooth` the draft needs calibration statistics, which exist for 100M, 300M and 1B only:
  `python -m experiments calibrate --model-size 22m --holdout-data data/droid` (and `50m`).

### 4.6 Experiment 6: iso-latency

At the same planning time, does the cascade end closer to the goal than 1B alone?

1. Take the 22M + 1B cascade at N\* from experiment 4 and its planning seconds per decision on this machine.
2. From experiment 1's latency-against-N curve on the same machine, find the sample size N<sub>iso</sub> at which
   1B alone takes approximately that time. It lies below N\* and need not be a swept value; above 16 it has to be
   divisible by the batch size.
3. Run 1B alone at N<sub>iso</sub> on the same 30 episodes, check that its measured planning time is within the
   tolerance fixed beforehand (±5% proposed), and compare with the cascade, paired.

N<sub>iso</sub> is found per machine, because the ratio of 22M's to 1B's call time differs between GPUs. The same
procedure applies to the quantized cascade of experiment 5 against quantized 1B alone.

### 4.7 Distilling 1B into 22M (MI325X recipient only)

**Only the recipient with the MI325X attempts this.** The H200 and the 4090 do no training; they run experiment 4
with the released drafts.

The cascade uses the released 22M checkpoint unchanged. The task is to distil 1B into the 22M architecture and test
whether the distilled draft chooses candidates more like 1B does.

**Confirm and plan before anything trains.** What follows is a starting proposal, not a specification, and nothing
here has been run. If an agent runs the experiments for you, do not let it start distillation from this section
alone. First have it write a plan, go through it, and approve it yourself. The plan has to settle:

1. **Objective**: the loss or losses, and which ranking measure they are meant to move.
2. **Data**: where the contexts and candidate action sequences come from, how 1B's labels are produced (inside the
   training loop or cached beforehand), how much of it, and which seeds are held back for evaluation.
3. **Training on ROCm**: the upstream training code has not been run on ROCm by the team. Which entry point and
   configuration, what precision, and what has to change for the MI325X.
4. **Budget and stopping**: GPU hours, steps, how often it checkpoints, and the rule for stopping early.
5. **Evaluation and the decision rule**, fixed before training (the two steps below).
6. **A smoke run first**: a few hundred steps that show the loss falling and a checkpoint loading into the cascade,
   reported back to you before the full run is launched.
7. **Outputs**: where checkpoints, logs, the configuration and the commit are kept.

The agent should not launch the full run, or change the plan part-way, without your say.

Starting proposal for that plan:

- **What the draft is for.** Only the order of its scores matters, and only whether 1B's elites are inside its best
  M. Matching 1B's frames is a means to that.
- **Starting point.** The released 22M weights. Upstream training code is `app/robo_jepa/train.py` with
  `configs/scaling/wm_22m.yaml` (written for 16 nodes with 8 tasks each and a data mixture that is not local);
  `wm_100m_local_2k.yaml` is a single-node, 2,000-step example. There is no distillation loss in the repository.
- **Data.** The planner's own queries: contexts from RoboCasa episodes with the candidate action sequences CEM
  samples, labelled with 1B's predicted latents and scores. Never from seeds used for evaluation (10–19).
- **Loss.** L1 between the student's and 1B's predictions over the rollout as the baseline; a ranking loss on 1B's
  candidate scores within a CEM batch as the variant aimed at what the draft does.
- **Judge it in two steps**, each against the released 22M: agreement with 1B's ranking on held-out planning
  problems (Spearman, and the share of 1B's elites in the draft's top N\*/4); then the cascade of 4.4 with the
  distilled draft, paired.
- **Loading it.** `--cascade-draft` takes a size and loads the released file. Add a flag for a draft checkpoint
  directory, or build a second models directory in which `wm-scaling-22m-norms/` holds the distilled weights under
  the released file name.

## 5. The three machines

Outcomes and times are compared within one machine only, so each machine runs its own references.

| | RTX 4090, 24 GB | H200 | MI325X |
|---|---|---|---|
| environment | exists; all results above ran here | the CUDA 12.8 pins should install; untested | needs a ROCm PyTorch build and a new environment file |
| stock attention (`--attn sdpa`) | works | expected to work | PyTorch serves it through AOTriton on ROCm (fp16, bf16); untested |
| SageAttention 1.0.6 (Triton kernels) | works; the benchmark default | expected to work; untested | depends on Triton under ROCm; untested |
| FlashAttention-3 FP8 | not supported | the target platform: upstream lists H100/H800, CUDA 12.3 or newer, FP8 forward only, built from `hopper/` in `Dao-AILab/flash-attention`; confirm on the H200 | not supported |
| int8 linears (`torch._int_mm` in a `torch.compile` graph) | works | expected to work | unknown; test the kernel and the compiler |
| simulator rendering (MuJoCo, EGL) | works | check EGL on the node | check EGL on the node |
| 1B at B = 64 | probably does not fit | fits | fits |
| distillation (4.7) | no | no | yes, this machine only |

None of the H200 or MI325X entries has been run by the team.

What the code needs so that one pipeline runs everywhere:
- Each `--quant` and `--attn` variant checks at start whether its kernel exists on the machine. If not, the run
  stops or the row is written as unavailable. It never substitutes another kernel silently (`sage_attn.py` falls
  back today and only counts it).
- `hardware.json` records torch, CUDA, GPU, the variant and the attention kernel requested. Add the kernel actually
  used and the ROCm version.
- Accuracy numbers (L1, distributions, outcomes) for the linear-layer methods use simulated arithmetic where no
  kernel exists, so every machine produces them. Speed and memory are reported only where the real kernel ran.
- First on a new machine: the check runs of section 3, then `bench` with
  `fp16 fp16+sage w8a8_smooth w8a8_smooth+sage` at B = 16.

## 6. What comes back

Per machine, with the result directories behind each (`config.json`, `trials.csv`, `summary.json`, and per trial
`metrics.json`, `efficiency.json`, `hardware.json`):

1. The curve of experiment 1 (final distance and planning time against N, per obstacle and pooled), and N\*.
2. Encoder and predictor calls and seconds per episode against N, and the encoder's share of model time.
3. The quantization table: variant × B with L1, ms per step, peak memory and its split; the per-operation
   breakdown of a predictor call; the distribution figures.
4. The cascade table and its quantized twin, with the reference rows and paired differences.
5. The iso-latency pair: N<sub>iso</sub>, both planning times, both outcomes, the paired difference.
6. From the MI325X only, for the distilled draft: the confirmed plan, ranking agreement before and after, and its
   rows in tables 4 and 5.

## 7. Rules for evidence

- Compare planners on the same seeds on the same machine, paired, by final distance to the goal pose, with reached
  counts beside it.
- Compare times within one machine only, with nothing else on the GPU during a timed run.
- Fix every decision rule before the run it judges. The rule used so far: a cheaper planner *keeps the outcome* if
  it reaches at most one seed in ten fewer and the 95% interval of the paired mean difference includes zero or lies
  on the closer side; it *loses* it with three or more fewer or an interval wholly on the further side; anything
  else is undecided.
- Never judge from one episode, and do not read a one-seed gap in ten as evidence.
- Every table carries a row that should lose (a small N, for example), to show the benchmark can show a loss.
- Every reported number is generated from result files.

Practical points: leave 45–90 s between runs on one port (it stays reserved after an episode); `--resume` needs an
identical configuration, so use one output directory per configuration; the benchmark default is already fp16 with
SageAttention, so set `--quant` and `--attn` on every arm of a quantization comparison, including the reference;
the fork is public and a push notifies the team.

## 8. Open decisions

Each has a default in the plan above. Confirm or change before the runs it affects.

1. **The three tasks.** Three obstacles × ten seeds: coffee machine, toaster, paper towel holder. Report per
   obstacle and pooled.
2. **"W8A4"** is taken as 8-bit weights and 4-bit activations. QuaRot's own setting is 4-bit weights and
   activations; confirm W4A8 or W4A4 is not meant.
3. **The rule for N\*.** Proposed: the plateau is the pooled mean final distance over N = 64, 128, 256; N\* is the
   smallest N within 2 cm of it whose paired difference to N = 256 has a 95% interval that includes zero. N\* has to
   be divisible by 4 for the cascade.
4. **N = 1**: define it and change the runner, or drop it.
5. **Rendering.** Existing numbers have anti-aliasing on. If a machine does not repeat itself its runs use
   `--render-samples 0`; decide whether the 4090 rows are then re-run to match.
6. **The draft's arithmetic in experiment 5.** Default: the draft stays fp16 and only 1B is quantized.
7. **Distillation** (MI325X recipient): the plan of 4.7 is confirmed by the recipient before any training. Also
   open: whether the distilled checkpoint is then passed on and evaluated on the H200 and the 4090.
8. **N\* once or per machine.** Default: once, from the first complete sweep, then checked on the other machines.
9. **The reference arithmetic for 1B.** Default: the benchmark's (fp16 with SageAttention) where SageAttention
   runs, plus one stock-attention row at N\* as the unquantized reference for the quantization rows.
