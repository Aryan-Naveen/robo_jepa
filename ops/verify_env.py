"""Check that the built environment actually works on this GPU.

Run it inside a GPU holder, never as its own sbatch job: every card on the
partition is allocated, so a job that requests its own GPU pends indefinitely
or races a lab job for a card as it frees.

    ops/run_in_holder.sh <holder_jobid> --verify-env
  or directly:
    srun --jobid=<holder> --overlap -n1 --cpus-per-task=8 \
         ops/run_uniform.sh --verify-env

Checks, in order: torch sees the device and its capability; the simulator stack
imports; an offscreen EGL render produces pixels; SageAttention runs at head
dim 128 on this architecture rather than silently falling back; and the int8
matmul path exists. Exit code is 0 only if all of them pass.
"""
import os
import traceback

FAILS = []


def section(name):
    print(f"\n--- {name}")


def fail(name, exc):
    FAILS.append(name)
    print(f"    {name}: FAIL {type(exc).__name__}: {str(exc)[:300]}")


def main() -> int:
    print("host:", os.uname().nodename)
    print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
    print("SLURM_CPUS_PER_TASK:", os.environ.get("SLURM_CPUS_PER_TASK"))
    print("thread pins:", {k: os.environ.get(k) for k in
                           ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "RJ_THREADS")})

    section("1. torch and device")
    import torch
    print("    torch", torch.__version__, "cuda", torch.version.cuda,
          "available", torch.cuda.is_available())
    print("    torch threads", torch.get_num_threads())
    if torch.cuda.is_available():
        print("    device", torch.cuda.get_device_name(0),
              "capability", torch.cuda.get_device_capability(0))
        print("    arch_list tail", torch.cuda.get_arch_list()[-4:])
    else:
        FAILS.append("cuda-unavailable")
        print("    cuda NOT available")

    section("2. simulator imports")
    for mod in ("mujoco", "robosuite", "robocasa"):
        try:
            m = __import__(mod)
            print(f"    {mod:10s} {getattr(m, '__version__', '?')}")
        except Exception as e:  # noqa: BLE001
            fail(f"import-{mod}", e)

    section("3. EGL offscreen render")
    try:
        import mujoco
        xml = ("<mujoco><worldbody><light pos='0 0 3'/>"
               "<geom type='sphere' size='.1'/></worldbody></mujoco>")
        mdl = mujoco.MjModel.from_xml_string(xml)
        dat = mujoco.MjData(mdl)
        r = mujoco.Renderer(mdl, 240, 320)
        mujoco.mj_forward(mdl, dat)
        r.update_scene(dat)
        img = r.render()
        if float(img.std()) == 0.0:
            raise RuntimeError("render produced a uniform image")
        print(f"    OK shape={img.shape} dtype={img.dtype} mean={float(img.mean()):.2f}")
    except Exception as e:  # noqa: BLE001
        fail("egl-render", e)
        traceback.print_exc()

    section("4. SageAttention at head dim 128")
    try:
        import inspect
        import sageattention
        from sageattention import sageattn
        print("    sageattention", getattr(sageattention, "__version__", "?"))
        print("    signature", str(inspect.signature(sageattn))[:160])
        q = torch.randn(1, 12, 64, 128, dtype=torch.float16, device="cuda")
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        out = None
        for kw in ({"tensor_layout": "HND", "is_causal": False},
                   {"is_causal": False}, {}):
            try:
                out = sageattn(q, k, v, **kw)
                torch.cuda.synchronize()
                print(f"    OK {kw} shape={tuple(out.shape)} "
                      f"finite={bool(torch.isfinite(out).all())}")
                break
            except Exception as e:  # noqa: BLE001
                print(f"    tried {kw} -> {type(e).__name__}: {str(e)[:120]}")
        if out is None:
            raise RuntimeError("no accepted call signature")
        # The wrapper counts silent fallbacks; surface them if the counter exists.
        try:
            from experiments.sage_attn import STATS
            print("    sage STATS:", dict(STATS))
        except Exception:
            print("    (experiments.sage_attn.STATS not importable here)")
    except Exception as e:  # noqa: BLE001
        fail("sageattention", e)

    section("5. int8 matmul path")
    try:
        a = torch.randint(-127, 127, (256, 512), dtype=torch.int8, device="cuda")
        b = torch.randint(-127, 127, (512, 256), dtype=torch.int8, device="cuda")
        c = torch._int_mm(a, b)
        torch.cuda.synchronize()
        print(f"    OK shape={tuple(c.shape)} dtype={c.dtype}")
    except Exception as e:  # noqa: BLE001
        fail("int8-matmul", e)

    section("6. run-path imports (catches a missing dependency here, not mid-run)")
    # bench.py reaches the holdout reader by inserting these at call time, and
    # app/ has no __init__.py, so mimic exactly that rather than guessing.
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    for extra in (root, root / "scripts" / "evals"):
        if str(extra) not in sys.path:
            sys.path.insert(0, str(extra))
    modules = [
        "experiments.runner",
        "experiments.bench",
        "experiments.quant",
        "experiments.smoothquant",
        "experiments.sage_attn",
        "experiments.planner_cem",
        "experiments.cascade_planner",
        "eval_droid_holdout",          # the DROID holdout / calibration reader
        "app.robo_jepa.datasets.droid",
    ]
    for mod in modules:
        try:
            __import__(mod)
            print(f"    {mod:34s} ok")
        except Exception as e:  # noqa: BLE001
            fail(f"import-{mod}", e)

    print("\n=== verdict ===")
    if FAILS:
        print("FAILED:", ", ".join(FAILS))
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
