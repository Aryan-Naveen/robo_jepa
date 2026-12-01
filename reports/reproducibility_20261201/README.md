# ObstacleReach reproducibility investigation

Status: **full-episode verification in progress**. The wrist/scaling sweep is paused.

## Observed failure and isolation

The historical 1B/N256 result was 9/10, but a fresh run did not reproduce several
trajectories. Seed 12 changed from 1.23 cm final error to 7.18 cm; seed 13 changed
from 4.57 cm to 23.51 cm. The task geometry, initial robot poses/joints, predictor
settings and explicit planner seeds matched. The first commanded action already
differed, before simulator execution.

Two independent first-decision diagnostics for seed 13 reproduced both first
actions. Initial CEM proposals were identical. The left-camera encoder inputs
differed at only five goal-image pixels and four initial-observation pixels near
the top-right edge. Wrist inputs and encoder outputs were identical. The changed
left-camera features changed candidate scores and the final selected action.
See [trace comparisons](trace_comparisons.json).

![Five changed background pixels](render_difference.png)

In the final CEM iteration of one original-rendering diagnostic, the best two
candidate scores were separated by approximately 0.000069. Across the repeated
diagnostics, score changes reached approximately 0.000196 in that iteration.
Small image changes can therefore alter the winner even with fixed candidate
sampling; subsequent closed-loop actions amplify the trajectory difference.

Simulator-only tests then reproduced the image variation **without stepping the
simulator**, repeatedly rendering the same scene. Separate processes had identical
saved model XML and compared model/data arrays, including poses, geometry,
textures and lighting. Fixing `PYTHONHASHSEED` did not eliminate it. This isolates
an observed rendering problem rather than a CEM RNG-seeding error.

## Rendering intervention

Test machine: NVIDIA RTX 5090, driver 580.126.20. Each rendering variant was
evaluated ten times at goal and start states in two independent processes.
Disabling shadows, reflections, fog, haze or dithering did not consistently
remove the variation. **Disabling offscreen multisample anti-aliasing (MSAA)**
made all tested repeated frames and corresponding frames across processes
identical. See [rendering comparisons](render_variants.json). This identifies a
working intervention on this stack; it does not establish the underlying driver
or MuJoCo implementation defect or guarantee other hardware behaves identically.

With MSAA disabled, two independent seed-13 diagnostics matched bit-for-bit in
all saved first-decision encoder inputs/outputs, CEM candidate actions, scores,
elite indices, and the final selected action. Full-episode repetitions are the
next validation gate; first-decision agreement alone is not sufficient.

The public runner now accepts **`--render-samples 0`**, records the setting in
`config.json`, and passes it to the simulator. It rebuilds the offscreen
framebuffer only when the requested sample count differs, including after a
simulator reset replaces the rendering context. Physics/control parameters are
unchanged. This option is currently explicit; existing defaults are unchanged.

```bash
python -m experiments run --task obstacle_reach --model-size 1b \
  --samples 256 --trials 10 --render-samples 0 \
  --models-dir models --output outputs/obstacle-msaa0
```

**MSAA changes image-edge appearance.** The old 9/10 must not be presented as
the success rate of this new rendering setting. Fresh success and timing
measurements are required. Full verification runs use all eight actions and
the existing final-distance threshold of 5 cm, including task failures.

## Verification and provenance

- `experiments/studies/render_repro.py`: independent simulator resets and
  lossless observation capture, without loading the world model.
- `experiments/studies/repro_analysis.py`: diagnostic tensor and rendering
  comparisons; intentionally truncated diagnostics are not counted as episodes.
- `experiments/studies/verify_repro.py`: two independent full runs per seed,
  comparing all saved episode arrays, commands, goal PNGs and scene metadata;
  stops at the first mismatch rather than continuing a potentially invalid sweep.
- Raw evidence: `outputs/repro_20261201/`. Diagnostic code is isolated in
  `../robo_jepa_repro_20261201`; normal full-run validation uses
  `../robo_jepa_repro_fixed_20261201` with the public rendering option.
- CPU/integration test suite: **66 tests passed** after adding the rendering
  option. Full GPU verification is tracked separately.

The original benchmark artifacts remain unchanged. Scaling comparisons must
use one fixed, recorded rendering configuration and fresh compatible results.
