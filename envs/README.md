# Running on the AMD cluster (MI325X, ROCm)

The repo's instructions assume an NVIDIA GPU with CUDA wheels and a GPU EGL driver. These files run the handoff's
experiments (`handoff.md`) on a Slurm cluster of AMD Instinct MI325X GPUs. Paths assume the checkout is
`~/robo_jepa_main`.

```bash
source envs/amd_env.sh                      # venv, software GL, caches; cd to the repo root
python -m unittest discover -s experiments/tests
RJ_CODE=$(envs/snapshot.sh mywave) envs/submit.sh e1/1b_Toaster/n0064 --model-size 1b --attn sdpa \
    --defer-camera-rendering --obstacle-class Toaster --samples 64
setsid nohup envs/balance_h.sh >> logs/balance_h.log 2>&1 < /dev/null &
python -m experiments.studies.nstar outputs/e1 outputs/e1r
```

## What differs from the NVIDIA setup

| | NVIDIA (handoff section 3) | here |
|---|---|---|
| Python env | micromamba, torch 2.7.1+cu128 | `~/.venv/rj` (uv, Python 3.11), torch 2.11.0+rocm7.1, triton-rocm 3.6.0; the other pins of `experiments/environment-cu128.yml` installed with `--no-deps` (`envs/requirements-rocm-pinned.txt`); no xformers, no torchcodec |
| Simulator rendering | GPU EGL | Mesa llvmpipe from conda-forge in `~/.local/opt/mesa` (the nodes ship no libEGL/libGL). `LIBGL_ALWAYS_SOFTWARE=1` is required: without it Mesa lists the node's eight MI325X DRM devices first and EGL initialisation fails ("radeonsi: driver missing") |
| Simulator speed | 70 to 95 s of an episode is not planning | software rendering makes the stock server about 590 s per episode; `--defer-camera-rendering` brings it to about 105 s with the same commands and distances step for step (checked on seed 10: `outputs/check/smoke_sdpa` against `smoke_sdpa_defer`). Every run here uses it |
| Encoder architecture | `torch.hub` from GitHub | local clone in `~/.local/opt/vjepa2` (`VJEPA2_HUB_REPO`), so parallel jobs do not each hit GitHub |
| Stock attention (`--attn sdpa`) | works | works in fp16 and bf16. With an attention mask the fused kernels refuse fp32 inputs ("No available kernel"); the planner never does that, a training loop has to use autocast |
| SageAttention (`--attn sage`) | the benchmark default | **does not run**: the Triton AMD backend fails to compile its kernel (`PassManager::run failed` in `make_ttgir`). Every run here sets `--attn sdpa`; nothing is substituted silently |
| int8 linears (`--quant w8a8_*`) | faster than fp16 | run, at the same speed per call as fp16 for 1B (116 against 118 ms at batch 16), plus about 40 s of `torch.compile` in each planner process |
| Repeatability | 4090 repeats; a 5090 needed `--render-samples 0` | repeats to the digit (seed 10, N = 64: 2.412 cm in every run) |

`python envs/egl_check.py` lists the EGL devices and renders a frame; run it inside a job when rendering breaks.

## Slurm

- Site options go in `envs/local.sh`, which is not tracked and which `envs/amd_env.sh` sources: for example
  `export SBATCH_WCKEY=<key>` where Slurm requires a wckey, or `export SBATCH_PARTITION=<name>`. `sbatch` reads
  these variables, so source `envs/amd_env.sh` in the shell that submits.
- `envs/job.sh` is a one-GPU job, `envs/job_cpu.sh` a CPU-only one.
- Accounts: `envs/submit.sh` puts the first `ACAD` (default 8) jobs in the default account (`academic`) and the
  rest in a lower-priority one (`--account=burst --qos=burst`); `SBATCH_EXTRA="<options>"` overrides. Rename these
  for another cluster.
- Nodes are shared, so `envs/run_episode.sh` probes for a free simulator/planner port pair at job start.

## Running the handoff's experiments

- `envs/snapshot.sh <label>` copies the code to `~/robo_jepa_snap/` and jobs run from that copy (`RJ_CODE`), so
  editing the checkout cannot change queued jobs. `outputs/`, `models/` and `logs/` stay in the checkout.
- `envs/submit.sh <name> <run args>` is one job for one run configuration (all its seeds, `--resume`), writing
  `outputs/<name>/` in the handoff's layout. It skips complete or queued configurations.
- `envs/balance_h.sh` keeps 8 of these jobs in the default account and the rest in burst.
- `envs/distilled_arms.sh <run>` submits ranking agreement, cascade and draft-alone arms for a distilled draft.
- `envs/loo_arms.sh <Obstacle>` does the same for a leave-one-obstacle-out draft; `envs/hard_arms.sh <run>` for
  the harder setting of `reports/distill_20261202/plan.md` section 10.
- `RJ_ROPE=fused envs/submit.sh ...` runs the planner with the RoPE fast path (same predictions bit for bit, about
  30% less planning time; `reports/mi325x_20261202/rope/`). Unset is the reference path; `hardware.json` records
  the mode.
- Directory names: `e1`, `e2`, `e4`, `e5`, `e6` are the handoff's experiments on seeds 10–19; a trailing `r` is the
  second planner-noise replicate (`--planner-seed-offset 1000`); `x` and `dx` are the same arms on seeds 20–49;
  `ctx` holds the saved planning contexts (`run --save-contexts`); `distill` the training runs; `d4` the arms with
  a distilled draft.
- Analysis, all from result files: `experiments/studies/nstar.py` (experiment 1 and the N\* rule),
  `module_profile.py` (experiment 2), `compare.py` (paired comparisons and the keep / lose verdict), `iso.py`
  (the equal-time sample size of experiment 6), `python -m experiments.distill agree | compare` (ranking agreement).
