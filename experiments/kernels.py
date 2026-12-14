# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""Does a `--quant` / `--attn` variant's kernel exist on this machine?

Each variant is probed with a tiny real call on the device before a model is touched. If the kernel does not run,
`require` stops the run (`KernelUnavailable`) and `bench` writes the row as unavailable; no variant is ever replaced
by another kernel silently. A planner trial also gets `<trial>/kernels.json`: what was requested, the kernel that
ran, and the torch / CUDA / ROCm versions.

  quant none, fp16, w8a16      floating-point GEMM: always available
  quant w8a8                   torch._int_mm (int8 x int8 -> int32) on the device
  quant w8a8_fused, w8a8_smooth  the same inside a torch.compile graph (Inductor emits a Triton int8 GEMM)
  quant w8a8_smoothon/both, quarot_*_fused*  the same kernel with run-time SmoothQuant / under QuaRot's rotations
  quant *_fake, w8a4*, quarot* simulated arithmetic in floating point: runs everywhere, gives accuracy only
  attn  sdpa                   torch scaled_dot_product_attention (FlashAttention / memory-efficient backends;
                               AOTriton on ROCm)
  attn  sage                   SageAttention's Triton kernel (pip sageattention==1.0.6)
"""

import atexit
import json
import os
import re
from pathlib import Path

import torch

INT8_COMPILED = ("w8a8_fused", "w8a8_smooth", "w8a8_smoothon", "w8a8_smoothboth")


def int8_compiled(quant):
    """Variants whose linears run torch._int_mm inside a compiled graph: the W8A8 ones above, and QuaRot's `_fused`
    variants (quarot_w8a8[_smooth*]_fused[_offline|_online]; experiments/quarot.py)."""
    return quant in INT8_COMPILED or (quant.startswith("quarot_") and "_fused" in quant)
_cache = {}
_noted = {}


class KernelUnavailable(RuntimeError):
    """The requested kernel does not run on this machine (or cannot take this call)."""


def reset():
    _cache.clear()
    _noted.clear()


def simulated(quant):
    """Variants computed in floating point that only imitate the rounding: accuracy numbers, no speed or memory."""
    if int8_compiled(quant):
        return False
    return bool(quant.endswith("_fake") or quant.startswith(("w8a4", "w4a", "quarot")) or re.search(r"_e\d+$", quant))


def _first_line(exc):
    text = str(exc).strip() or type(exc).__name__
    return f"{type(exc).__name__}: {text.splitlines()[0][:200]}"


def _probe_device():
    return "cuda" if torch.cuda.is_available() else None


def _int_mm_probe(device):
    a = torch.ones(32, 64, dtype=torch.int8, device=device)
    return torch._int_mm(a, a.t().contiguous())


def _int_mm_compiled_probe(device):
    from .quant import _w8a8_linear_compiled
    x = torch.randn(32, 64, device=device, dtype=torch.float16 if device != "cpu" else torch.float32)
    w = torch.ones(64, 32, dtype=torch.int8, device=device)
    return _w8a8_linear_compiled(x, w, torch.ones(1, 32, device=device), None, x.dtype)


def _sage_probe(device):
    """A small grouped-query call (12 query heads on 4 key/value heads, head dim 128, fp16), as the 1B predictor
    makes; compiles the Triton kernel."""
    from sageattention import sageattn
    q = torch.randn(1, 12, 64, 128, device=device, dtype=torch.float16)
    kv = torch.randn(1, 4, 128, 128, device=device, dtype=torch.float16)
    out = sageattn(q, kv, kv, tensor_layout="HND", is_causal=False)
    if not torch.isfinite(out.float()).all():
        raise RuntimeError("SageAttention probe returned non-finite values")


def quant_error(quant, device=None):
    """None if the variant's linear-layer kernel runs on `device`, else a one-line reason."""
    device = device or _probe_device()
    key = ("quant", quant, device)
    if key not in _cache:
        reason = None
        if device is not None and (quant == "w8a8" or int8_compiled(quant)):
            try:
                _int_mm_probe(device)
                if int8_compiled(quant) and device != "cpu":
                    _int_mm_compiled_probe(device)
            except Exception as exc:  # noqa: BLE001  any failure means the kernel is not usable here
                reason = f"int8 GEMM (torch._int_mm) does not run here: {_first_line(exc)}"
        _cache[key] = reason
    return _cache[key]


def attn_error(attn, device=None):
    """None if the attention kernel runs on `device`, else a one-line reason."""
    device = device or _probe_device()
    key = ("attn", attn, device)
    if key not in _cache:
        reason = None
        if attn == "sage" and device is not None:
            try:
                _sage_probe(device)
            except Exception as exc:  # noqa: BLE001
                reason = f"SageAttention kernel does not run here: {_first_line(exc)}"
        elif attn not in ("sdpa", "sage"):
            reason = f"unknown attention kernel {attn!r}"
        _cache[key] = reason
    return _cache[key]


def error(quant, attn, device=None):
    return quant_error(quant, device) or attn_error(attn, device)


def require(quant, attn, device=None):
    reason = error(quant, attn, device)
    if reason:
        raise KernelUnavailable(f"--quant {quant} --attn {attn} is unavailable on this machine: {reason}. "
                                f"No other kernel is substituted.")


def quant_kernel(quant):
    if int8_compiled(quant):
        return "torch._int_mm in a torch.compile graph (Triton int8 GEMM)"
    if quant == "w8a8":
        return "torch._int_mm (eager)"
    if simulated(quant):
        return "simulated in floating point (accuracy only)"
    return "floating-point GEMM"


def describe():
    """Versions and device for hardware records."""
    cuda = torch.cuda.is_available()
    return {"torch": torch.__version__, "cuda": torch.version.cuda, "rocm": getattr(torch.version, "hip", None),
            "gpu": torch.cuda.get_device_name() if cuda else None,
            "sdpa_backends": {"flash": torch.backends.cuda.flash_sdp_enabled(),
                              "mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
                              "math": torch.backends.cuda.math_sdp_enabled()}}


def note(quant=None, attn=None):
    """Remember what this process was asked to run; a planner trial writes it to kernels.json at exit."""
    first = not _noted
    if quant is not None:  # the planner loads the target first, then a cascade's draft
        _noted.setdefault("quant", quant)
        _noted.setdefault("quant_by_model", []).append(quant)
    if attn is not None:
        _noted["attn"] = attn
    if first and os.environ.get("EXPERIMENT_TRIAL"):
        atexit.register(write, Path(os.environ["EXPERIMENT_TRIAL"]))


def record():
    from . import sage_attn
    quant, attn = _noted.get("quant", "none"), _noted.get("attn", "sdpa")
    out = {**describe(), "quant_requested": quant, "quant_kernel": quant_kernel(quant),
           "quant_by_model": _noted.get("quant_by_model", [quant]), "attn_requested": attn,
           "attn_used": sage_attn.used() if attn == "sage" else "sdpa"}
    if attn == "sage":
        out["sage_calls"] = {k: v for k, v in sage_attn.STATS.items()}
    if any(q.startswith("quarot") for q in out["quant_by_model"]):  # which run-time Hadamard ran (kernel / fallback)
        from . import quarot
        out["hadamard_calls"], out["hadamard_used"] = dict(quarot.HADAMARD_STATS), quarot.hadamard_used()
    return out


def write(trial):
    path = Path(trial) / "kernels.json"
    if path.parent.is_dir():
        path.write_text(json.dumps(record(), indent=2) + "\n")
