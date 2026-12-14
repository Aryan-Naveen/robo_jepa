# Running on AMD GPUs (ROCm) and under Slurm

The main instructions assume an NVIDIA GPU with CUDA wheels and a GPU EGL driver. The files here run the same
commands on AMD Instinct GPUs with ROCm, on nodes without an OpenGL driver, and inside Slurm jobs.

```bash
source envs/rocm/env.sh                               # venv, software GL, caches; cd to the repo root
python -m unittest discover -s experiments/tests
mkdir -p logs && sbatch --job-name smoke envs/rocm/job.sh ./reproduce.sh smoke      # one GPU; log in logs/
```

## What differs from the NVIDIA setup

| | NVIDIA | ROCm |
|---|---|---|
| Python environment | `experiments/environment-cu128.yml` (torch 2.7.1+cu128) | a venv with Python 3.11, torch 2.11.0+rocm7.1 and triton-rocm 3.6.0; the other pins installed with `--no-deps` from `requirements-rocm-pinned.txt`; no xformers, no torchcodec |
| Simulator rendering | GPU EGL | Mesa llvmpipe from conda-forge (`~/.local/opt/mesa`). `LIBGL_ALWAYS_SOFTWARE=1` is required: without it Mesa lists the node's GPUs as DRM devices first and EGL initialisation fails ("radeonsi: driver missing") |
| Simulator speed | about 70 to 95 s of an episode is not planning | software rendering makes that about 590 s; `--defer-camera-rendering` brings it to about 105 s with the same commands and the same distances step for step. `reproduce.sh` adds the option when `LIBGL_ALWAYS_SOFTWARE=1` |
| Encoder architecture | `torch.hub` from GitHub | a local clone of facebookresearch/vjepa2 in `~/.local/opt/vjepa2` (`VJEPA2_HUB_REPO`), so parallel jobs do not each fetch it |
| Stock attention (`--attn sdpa`) | works | works in fp16 and bf16. With an attention mask the fused kernels refuse fp32 inputs ("No available kernel"); the planner never does that, a training loop has to use autocast |
| SageAttention (`--attn sage`) | the default | does not run: the Triton AMD backend fails to compile its kernel. `reproduce.sh` selects `sdpa` here; nothing is substituted silently |
| 8-bit linear layers (`--quant w8a8_*`, `quarot_w8a8_*`) | faster than fp16 | run, at about the speed of fp16, plus about 40 s of `torch.compile` in each planner process |
| Repeatability | repeats on an RTX 4090 | repeats to the digit (same seed and settings give the same final distance) |

`python envs/rocm/egl_check.py` lists the EGL devices and renders a frame; run it inside a job when rendering breaks.

## Slurm

- `envs/rocm/job.sh` is a one-GPU job that sources `env.sh` and runs its arguments. Submit it from the repo root,
  where it writes `logs/<job name>_<job id>.out`.
- Site options go in `envs/local.sh`, which is not tracked and which `env.sh` sources: for example
  `export SBATCH_WCKEY=<key>` where Slurm requires one, or `export SBATCH_PARTITION=<name>`. `sbatch` reads these
  variables, so source `env.sh` in the shell that submits.
- Nodes are shared, so `envs/run_episode.sh` probes for a free simulator and planner port pair at job start.
- The RoPE fast path is selected by `RJ_ROPE=off|tables|fused|keys` in the environment; each run's `hardware.json`
  records the mode.
