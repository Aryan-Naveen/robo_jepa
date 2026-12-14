"""Diagnostic: list the EGL devices robosuite/MuJoCo will see and render one frame.  python envs/rocm/egl_check.py"""
import os
import time

import mujoco
from mujoco.egl import egl_ext as EGL
from OpenGL import EGL as E

devs = EGL.eglQueryDevicesEXT()
print("EGL devices:", len(devs), "| CUDA_VISIBLE_DEVICES =", os.environ.get("CUDA_VISIBLE_DEVICES"),
      "| MUJOCO_EGL_DEVICE_ID =", os.environ.get("MUJOCO_EGL_DEVICE_ID"))
for i, dv in enumerate(devs):
    try:
        disp = EGL.eglGetPlatformDisplayEXT(EGL.EGL_PLATFORM_DEVICE_EXT, dv, None)
        ok = bool(E.eglInitialize(disp, None, None))
        vendor = E.eglQueryString(disp, E.EGL_VENDOR) if ok else None
        print(f"  device {i}: init={ok} vendor={vendor}")
    except Exception as exc:  # noqa: BLE001
        print(f"  device {i}: unusable ({type(exc).__name__})")
xml = """<mujoco><worldbody><light pos="0 0 3"/><geom type="plane" size="1 1 .1"/>
<body pos="0 0 .3"><freejoint/><geom type="box" size=".1 .1 .1" rgba="1 0 0 1"/></body></worldbody></mujoco>"""
m = mujoco.MjModel.from_xml_string(xml)
d = mujoco.MjData(m)
r = mujoco.Renderer(m, 240, 320)
mujoco.mj_forward(m, d)
t = time.time()
for _ in range(20):
    r.update_scene(d)
    img = r.render()
print(f"rendered {img.shape}, mean pixel {img.mean():.1f}, {(time.time() - t) / 20 * 1e3:.1f} ms/frame")
os._exit(0)  # skip Mesa's noisy context teardown
