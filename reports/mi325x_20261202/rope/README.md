# RoPE fast paths in the predictor (prototype, 2026-12-02, MI325X)

`rope_cache.patch` adds three opt-in modes to `RoPEAttention` (`app/robo_jepa/robo_jepa/models/utils/modules.py`),
selected by the environment variable `RJ_ROPE` (or `modules.set_rope_mode`). Unset or `off` is the existing path.

| mode | what it does |
|---|---|
| `tables` | token positions and sine/cosine tables are built once per distinct layout (query frames, key frames, grid, extra tokens, first frame, slab widths, dtype, device, autocast state) and reused by every layer and step |
| `fused` | `tables`, and one rotation over the concatenated time/height/width/view slabs instead of one per slab |
| `keys` | `fused`, and the KV cache holds rotated keys: a step rotates only the keys of its new frame. A cache filled in this mode must be read in this mode (set it once per process). No extra memory |

Calls the tables cannot describe take the existing path: a tensor as the cache's first frame (the compiled step
programs), the functional cache, a token mask.

## Proof of identity (all with `torch.equal`)

- `identity_final/{off,tables,fused,keys}.txt`: 22M and 1B, 54 rollouts each, against a dump from unmodified code
  (`identity/unmodified/`, made from the frozen copy `code_unmodified/`). 54/54 bit-identical in every mode. The
  rollouts: three saved decisions from each of two context files; the planner's path (batch-1 warm-up, repeat to 16
  candidates, cached steps under fp16 autocast) with the GPU-state step and the stock step, 2, 5 and 10 actions at
  action_repeat 1 and 2 (18 rollouts evict from the 8-frame cache, up to 13 frames); and uncached full forwards
  under fp16 autocast. `identity/` is the same check before a last guard line was added to the model file.
- `identity_final/unit_tests_cuda.txt`: `experiments/tests/test_rope_cache.py` on the GPU under fp16 autocast; the
  same tests pass on the CPU in fp32.
- `episode_table.md`: the benchmark episode ends at the same distance after every step in every mode.

## Speed

- `bench_table.md`: ms per predictor step, 22m / 50m / 100m / 1b, batch 1 / 4 / 16 / 64, both shapes.
  Result files: `bench/<mode>/`, `bench2/<mode>/` (second pass), `bench_unmodified/`.
- `episode_table.md`: planning seconds of the benchmark episode.

## Reproduce

    git apply outputs/rope/rope_cache.patch
    python -m unittest experiments.tests.test_rope_cache
    sbatch ... envs/job.sh envs/rope_identity.sh <dir holding unmodified/>     # GPU unit tests + checkpoints
    MODES="off tables fused keys" envs/rope_bench.sh <outdir> 1b               # inside a GPU job
    envs/rope_episodes.sh <outdir> off keys                                    # inside a GPU job
