"""Launch an `experiments` subcommand with every thread pool pinned.

Why this exists: per-episode time on this benchmark is dominated by MuJoCo
physics, offscreen rendering and model loading, which are effectively
single-threaded, so adding cores to one job buys little. What cores DO change is
the summation order of CPU-side float reductions (BLAS, NumPy, torch intra-op),
which CEM can amplify into a different candidate ranking and therefore a
different episode. Every run in this study is therefore launched through this
wrapper with the SAME core count and the SAME thread settings, including the
repeatability gate, so timings are comparable and outcomes are reproducible.

RJ_THREADS sets the pinned count; ops/run_uniform.sh exports it from the Slurm
allocation. This file does not change any shared experiment code: it only sets
thread limits and then hands off to `python -m experiments`.
"""
import os
import runpy
import sys


def main() -> None:
    # `python ops/uniform_launch.py` puts ops/ on sys.path[0], NOT the repo root,
    # so runpy cannot find the `experiments` package the way `python -m` would.
    # Put the repo root first explicitly.
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if root not in sys.path:
        sys.path.insert(0, root)

    n = max(1, int(os.environ.get("RJ_THREADS", "1")))
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = str(n)
    import torch
    torch.set_num_threads(n)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass  # already initialised; intra-op pinning above is what matters
    print(f"[uniform] threads={n} torch={torch.get_num_threads()} "
          f"interop={torch.get_num_interop_threads()}", flush=True)
    sys.argv = ["experiments", *sys.argv[1:]]
    runpy.run_module("experiments", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
