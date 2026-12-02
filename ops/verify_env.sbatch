#!/bin/bash
#SBATCH --job-name=rj_verify
#SBATCH --partition=pi_paris
#SBATCH --nodelist=node5204
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/orcd/pool/006/yutong12/robojepa/logs/verify_%j.log
set -o pipefail
E=/orcd/pool/006/yutong12/sw/envs/robojepa-sim
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export PYTHONNOUSERSITE=1
echo "=== node $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader
"$E/bin/python" -I - <<'PYEOF'
import traceback
print("--- 1. torch / device")
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "avail", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device", torch.cuda.get_device_name(0), "cap", torch.cuda.get_device_capability(0))
    print("arch_list tail", torch.cuda.get_arch_list()[-4:])

print("--- 2. sim imports")
for m in ["mujoco", "robosuite", "robocasa"]:
    try:
        mod = __import__(m)
        print("%-10s OK" % m, getattr(mod, "__version__", "?"))
    except Exception as e:
        print("%-10s FAIL" % m, type(e).__name__, str(e)[:160])

print("--- 3. EGL offscreen render")
try:
    import mujoco
    xml = "<mujoco><worldbody><light pos='0 0 3'/><geom type='sphere' size='.1'/></worldbody></mujoco>"
    mdl = mujoco.MjModel.from_xml_string(xml)
    dat = mujoco.MjData(mdl)
    r = mujoco.Renderer(mdl, 240, 320)
    mujoco.mj_forward(mdl, dat)
    r.update_scene(dat)
    img = r.render()
    print("EGL RENDER OK", img.shape, img.dtype, "mean", float(img.mean()))
except Exception as e:
    print("EGL RENDER FAIL", type(e).__name__, str(e)[:300])
    traceback.print_exc()

print("--- 4. SageAttention on sm_120")
try:
    import inspect, sageattention
    from sageattention import sageattn
    print("sageattention", getattr(sageattention, "__version__", "?"))
    print("sig", str(inspect.signature(sageattn))[:200])
    q = torch.randn(1, 12, 64, 128, dtype=torch.float16, device="cuda")
    k = torch.randn_like(q); v = torch.randn_like(q)
    for kw in ({"tensor_layout": "HND", "is_causal": False}, {"is_causal": False}, {}):
        try:
            o = sageattn(q, k, v, **kw)
            torch.cuda.synchronize()
            print("SAGE OK", kw, tuple(o.shape), o.dtype, "finite", bool(torch.isfinite(o).all()))
            break
        except Exception as e:
            print("   try", kw, "->", type(e).__name__, str(e)[:140])
except Exception as e:
    print("SAGE FAIL", type(e).__name__, str(e)[:300])
    traceback.print_exc()

print("--- 5. int8 matmul path (torch._int_mm)")
try:
    a = torch.randint(-127, 127, (256, 512), dtype=torch.int8, device="cuda")
    b = torch.randint(-127, 127, (512, 256), dtype=torch.int8, device="cuda")
    c = torch._int_mm(a, b)
    torch.cuda.synchronize()
    print("INT8 OK", tuple(c.shape), c.dtype)
except Exception as e:
    print("INT8 FAIL", type(e).__name__, str(e)[:200])
PYEOF
echo "=== verify done ==="
