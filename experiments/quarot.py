# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""QuaRot (Ashkboos et al., NeurIPS 2024) for the predictor, simulated: the `quarot_*` variants.

QuaRot rotates the hidden states with orthogonal (randomised Hadamard) matrices so that no channel carries outliers,
which is what makes few-bit activations and a few-bit KV cache workable. Every rotation is fused into the weights or
undone by a matching one, so in exact arithmetic the rotated model computes the same function (`quarot_fp`;
experiments/tests/test_e3_quarot.py checks it in fp64 on the uncached and the KV-cached path). What changes the
output is only the quantization applied afterwards.

Rotations, for a predictor Block (pre-norm RMSNorm, per-head q/k RMSNorm, RoPE, grouped-query attention, GELU MLP):

  residual stream   x -> x Q, Q = diag(+-1) H / sqrt(C), one Q for the whole network. RMSNorm commutes with Q once
                    its gain is folded into the linears that read it (norm1 -> q, kv; norm2 -> fc1; predictor_norm
                    -> predictor_proj), so those take W diag(g) Q and everything that writes the stream takes Q^T W:
                    predictor_embed, attn.proj, mlp.fc2, the view / embodiment tokens, and the action / state token
                    encoders (their output is multiplied by Q at run time: one token per frame).
  values            v -> v H_d per head (fused into the V rows of kv); attention is linear in v, so attn.proj takes
                    the inverse. The same H_d for every head, so it holds with 12 query heads on 4 key/value heads.
  attn.proj input   additionally mixed across heads at run time: a product with a heads x heads Hadamard matrix on
                    the attention output (`_attention`), its inverse and the 1 / heads fused into attn.proj. Its
                    randomising sign flips are not a run-time step: one sign per (KV head, dimension) is fused into
                    the V rows and one per query head into the mix matrix.
  mlp.fc2 input     x -> x H at run time (after the GELU, where nothing can be fused); the inverse and the 1 / n are
                    fused in fc2. The sign flips are applied by the activation itself (ScaledActivation).
  queries and keys  q -> q H_d, k -> k H_d at run time, AFTER the per-head norm and RoPE (q k^T is unchanged). A
                    cached key always gets the same absolute-position RoPE, so the rotated post-RoPE key is what a
                    quantized KV cache would store. Only run where something rounds keys (a `_kv<bits>` variant) and
                    in the simulated variants.

"Offline" rotations are the first two (fused into weights once); "online" ones the last three (a floating-point step
at run time where nothing can be fused). Every Hadamard above is randomised: fixed random sign flips, then the
transform. A plain Hadamard collects the mean of a non-centred activation (a GELU output) into one coordinate, which
creates the outlier it is meant to remove.

Quantization after the rotations (experiments/quant.py): weights per output channel, round to nearest (no GPTQ);
activations per token, symmetric, dynamic; with `_kv<bits>` also the keys and values, per token and head.

  quarot_fp          rotations only
  quarot_w8a8        + 8-bit weights, 8-bit activations (KV cache in floating point)
  quarot_w8a4        + 8-bit weights, 4-bit activations
  quarot_w8a8_kv8    + 8-bit keys and values       quarot_w8a4_kv4, quarot_w4a4_kv4 likewise
These are arithmetic simulated in floating point (FakeQuantLinear): accuracy, distributions and outcomes, no speed
or memory number.

Suffixes, in this order: quarot_<bits>[_smooth|_smoothon|_smoothboth][_fused][_offline|_online]
  _fused    the linears on the real int8 kernel (W8A8FusedLinear: torch._int_mm in a compiled graph), so the variant
            has a speed and a memory number, and that speed pays for its run-time steps: the Hadamard at mlp.fc2's
            input (in the caller's half precision, by fast_hadamard_transform's CUDA kernel where installed; see
            "run-time Hadamard" below), the head mix, and the token-encoder rotation. The query / key Hadamards are
            skipped: q k^T is the same with and without them and nothing rounds q or k here (they would run over
            the whole key cache at every step). Only W8A8 without a quantized KV cache: nothing narrower has a kernel.
  _offline  only the offline rotations: no run-time step in the blocks, so the cost is the unrotated model's.
            attn.proj then reads activations rotated per head only, and the MLP's down projection unrotated ones.
  _online   only the online rotations (mlp.fc2's input and the head mix); the residual stream is left alone.
  _smooth*  SmoothQuant's steps first (experiments/smoothquant.py: the released basis and the shipped calibration
            statistics, exactly as w8a8_smooth / w8a8_smoothon / w8a8_smoothboth), then the rotations. With the
            offline rotations, the scaling SmoothQuant folds into a norm gain is undone exactly when QuaRot folds
            that gain into the same linears (W diag(s) diag(g / s) Q = W diag(g) Q): q, kv, fc1 and predictor_proj
            are then the same as without it, and what survives is the V -> attn.proj scaling. The run-time scale at
            mlp.fc2 (_smoothon, _smoothboth) survives in full: x / s, then the sign flips, then the Hadamard, the
            first two in the activation's own pass.

Not implemented: LayerNorm predictors (the mean subtraction is not rotation-invariant), patch_size > 1 (convolutional
embed / proj), SwiGLU is handled, tensor-parallel head-major weights are refused.
"""

import importlib
import os
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

VARIANT = re.compile(r"^quarot_(?:fp|w(\d+)a(\d+)(?:_kv(\d+))?)$")
FUSED, OFFLINE, ONLINE = "_fused", "_offline", "_online"
SMOOTH = {"_smoothboth": (True, True), "_smoothon": (False, True), "_smooth": (True, False)}  # (offline, run time)


def split(variant):
    """`quarot_<bits>[_smooth|_smoothon|_smoothboth][_fused][_offline|_online]` ->
    (quarot_<bits>, SmoothQuant (offline, online), int8 kernel, QuaRot offline, QuaRot online).
    _smooth*: SmoothQuant's steps first; _fused: the linears on the int8 kernel; _offline / _online: only the
    rotations fused into weights / only the run-time ones (default: both)."""
    offline = online = True
    if variant.endswith(OFFLINE):
        variant, online = variant[:-len(OFFLINE)], False
    elif variant.endswith(ONLINE):
        variant, offline = variant[:-len(ONLINE)], False
    fused = variant.endswith(FUSED)
    if fused:
        variant = variant[:-len(FUSED)]
    smooth = (False, False)
    for suffix, steps in SMOOTH.items():
        if variant.endswith(suffix):
            variant, smooth = variant[:-len(suffix)], steps
            break
    return variant, smooth, fused, offline, online


_PALEY = (12, 20)  # orders q + 1 for the primes q = 11, 19 (Paley construction I)
_ACTIVE = []       # configurations of the rotated attention modules currently executing (innermost last)
_hook = {"installed": None, "stock": None}
_small = {}


def parse(variant):
    m = VARIANT.match(variant)
    if not m:
        raise ValueError(f"bad QuaRot variant {variant!r}: quarot_fp or quarot_w<bits>a<bits>[_kv<bits>]")
    w, a, kv = (int(g) if g else None for g in m.groups())
    return dict(w_bits=w, a_bits=a, kv_bits=kv)


# ------------------------------------------------------------------------------------------------- Hadamard
def _paley(order):
    q = order - 1
    residues = {(i * i) % q for i in range(1, q)}
    chi = [0] + [1 if a in residues else -1 for a in range(1, q)]
    s = torch.zeros(order, order, dtype=torch.float64)
    s[0, 1:], s[1:, 0] = 1, -1
    for i in range(q):
        for j in range(q):
            s[i + 1, j + 1] = chi[(i - j) % q]
    return torch.eye(order, dtype=torch.float64) + s


def _split(n):
    """n = m * 2**k with m in (1, 12, 20), or None."""
    for m in (1,) + _PALEY:
        if n % m == 0 and (n // m) & (n // m - 1) == 0:
            return m, n // m
    return None


def hadamard(n):
    """A Hadamard matrix of order n (entries +-1, H H^T = n I), or None if n is not m * 2**k with m in 1, 12, 20."""
    parts = _split(n)
    if parts is None:
        return None
    m, s = parts
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < s:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h if m == 1 else torch.kron(_paley(m), h)


def _factor(m, like):
    key = (m, like.dtype, like.device)
    if key not in _small:
        _small[key] = _paley(m).to(device=like.device, dtype=like.dtype)
    return _small[key]


def hadamard_transform(x, inverse=False):
    """x @ H / sqrt(n) over the last dimension (x @ H^T / sqrt(n) with `inverse`), H = hadamard(n), in O(n log n)."""
    n = x.shape[-1]
    m, s = _split(n)
    y = x.reshape(*x.shape[:-1], m, s)
    h = 1
    while h < s:  # fast Walsh-Hadamard over the power-of-two factor (symmetric, so its own inverse)
        y = y.reshape(*y.shape[:-1], s // (2 * h), 2, h)
        y = torch.stack((y[..., 0, :] + y[..., 1, :], y[..., 0, :] - y[..., 1, :]), dim=-2)
        y = y.reshape(*y.shape[:-3], s)
        h *= 2
    if m > 1:  # x @ (A kron B) = A^T X B for x read as an m x s matrix X
        y = torch.einsum("...ik,ji->...jk" if inverse else "...ik,ij->...jk", y, _factor(m, y))
    return y.reshape(x.shape) / n ** 0.5


def orthogonal(n, generator=None):
    """A random orthogonal matrix (QR of a Gaussian), the fallback where no Hadamard matrix is constructed."""
    q, r = torch.linalg.qr(torch.randn(n, n, generator=generator, dtype=torch.float64))
    return q * torch.sign(torch.diagonal(r))


def random_rotation(n, generator=None):
    """Randomised Hadamard diag(+-1) H / sqrt(n) (fp64), or a random orthogonal matrix. Returns (Q, kind)."""
    h = hadamard(n)
    if h is None:
        return orthogonal(n, generator), "random orthogonal"
    signs = torch.randint(0, 2, (n,), generator=generator).double() * 2 - 1
    return signs[:, None] * h / n ** 0.5, "randomized Hadamard"


# ------------------------------------------------------------------------------------- run-time Hadamard
# The transform in front of the MLP's down projection is the one run-time step that costs a pass over a wide
# activation, so it is the bare transform and nothing else: not normalised (the 1 / n is fused into the weight that
# reads it), in the caller's dtype on the int8 kernel (no fp32 round trip), its sign flips applied by the
# activation that produces its input. Three implementations, in order of preference:
#   kernel       fast_hadamard_transform (github.com/Dao-AILab/fast-hadamard-transform), the CUDA kernel QuaRot's
#                own code uses: ONE call for the whole size (hadamard_transform_12N for 6144 = 12 * 512). The
#                package's 12N matrix is its own, so the matrix the weights are folded with is read off the kernel
#                (its output on the identity) and checked to be a Hadamard matrix.
#   kernel_pow2  QuaRot's recipe (fake_quant/hadamard_utils.py: matmul_hadU_cuda): the package's power-of-two kernel
#                on the 2**k part, then our own Paley factor as one small product. The same matrix as `tensor`.
#   tensor       where the package is not installed (it does not build on ROCm): one half-precision GEMM with the
#                dense H_(2**k) and the same small product for the Paley factor.
# The package is a C++/CUDA extension behind a custom autograd Function, so it cannot be traced into a torch.compile
# graph: it runs between the compiled activation (GELU * signs, one pointwise kernel) and the compiled quantize ->
# int8 GEMM graph of the linear that reads it. The tensor fallback can be traced, and is faster inside: there the
# activation, the transform and the linear are one max-autotune graph (`_fc2_graph`; measured on the MI325X at the
# 1B shapes: 0.55 ms per block against 0.66 ms for the three calls one after the other).
# A model folded for a kernel refuses to run without it; nothing is substituted silently.
# RJ_HADAMARD=tensor | pow2 forces the fallback / QuaRot's recipe (to time them against each other).
HADAMARD_STATS = {"kernel": 0, "kernel_pow2": 0, "tensor": 0}
HADAMARD_NAMES = {"kernel": "fast_hadamard_transform CUDA kernel (one call)",
                  "kernel_pow2": "fast_hadamard_transform CUDA kernel (power-of-two part) + Paley product",
                  "tensor": "tensor operations (fallback)"}
_KERNELS = {1: "hadamard_transform", 12: "hadamard_transform_12N", 20: "hadamard_transform_20N"}
_plans, _tables = {}, {}


# where the package keeps its functions: 1.1.0 exports only hadamard_transform from the package itself; the 12N /
# 20N ones live in its interface module
_KERNEL_MODULES = ("fast_hadamard_transform", "fast_hadamard_transform.fast_hadamard_transform_interface")


def _kernel_find(m):
    """(the package's function for sizes m * 2**k, the dotted name it was found under), or (None, None)."""
    name = _KERNELS.get(m)
    if name is None or os.environ.get("RJ_HADAMARD", "") == "tensor":
        return None, None
    for module in _KERNEL_MODULES:
        try:
            fn = getattr(importlib.import_module(module), name, None)
        except Exception:  # noqa: BLE001  not installed, or built for another torch / CUDA
            continue
        if fn is not None:
            return fn, f"{module}.{name}"
    return None, None


def _kernel_fn(m):
    """The package's function for sizes m * 2**k, or None."""
    return _kernel_find(m)[0]


def _probe_device():
    return "cuda" if torch.cuda.is_available() else None


def _short(exc):
    return f"{type(exc).__name__}: {str(exc).splitlines()[0][:160] if str(exc) else ''}"


def _probe_one_call(fn, n, dev):
    """The matrix R of a kernel (y = x @ R), read off the kernel and checked: Hadamard, and right in half precision."""
    r = fn(torch.eye(n, device=dev, dtype=torch.float32), 1.0).double()
    if not (bool((r.abs() - 1).abs().max() < 1e-4)
            and torch.equal(r.sign() @ r.sign().T, n * torch.eye(n, device=dev, dtype=torch.float64))):
        raise RuntimeError("its matrix is not a Hadamard matrix")
    r = r.sign()
    work = torch.float16 if dev != "cpu" else torch.float32
    x = torch.randn(8, 3, n, device=dev, dtype=work, generator=torch.Generator(device=dev).manual_seed(0))
    ref = x.double() @ r
    if float((fn(x.contiguous(), 1.0).double() - ref).abs().max() / ref.abs().max()) > 0.02:
        raise RuntimeError("its half-precision result is not x @ R")
    return r.cpu()


def hadamard_plan(n):
    """How the run-time Hadamard of size n is computed on this machine: (implementation, R, note). R is the fp64
    matrix the one-call kernel multiplies by (y = x @ R); None for the two implementations whose matrix is
    hadamard(n). The note names the function, or says why a preferred implementation is not used."""
    if n in _plans:
        return _plans[n]
    m, s = _split(n)
    forced, dev, why = os.environ.get("RJ_HADAMARD", ""), _probe_device(), []
    plan = None
    if forced == "tensor":
        why.append("RJ_HADAMARD=tensor")
    elif dev is None:
        why.append("no CUDA device")
    else:
        one, pow2 = (_kernel_fn(m) if m > 1 else None), _kernel_fn(1)
        if forced == "pow2":
            why.append("RJ_HADAMARD=pow2")
        elif one is not None:
            where = _kernel_find(m)[1] or f"fast_hadamard_transform.{_KERNELS[m]}"
            try:
                with torch.no_grad():
                    plan = ("kernel", _probe_one_call(one, n, dev), where)
            except Exception as exc:  # noqa: BLE001
                why.append(f"{where} is not usable ({_short(exc)})")
        elif m > 1 and pow2 is not None:
            why.append(f"no {_KERNELS[m]} in {' or '.join(_KERNEL_MODULES)}")
        if plan is None and pow2 is not None:
            try:
                with torch.no_grad():
                    if not torch.equal(_probe_one_call(pow2, s, dev), hadamard(s)):
                        raise RuntimeError("its matrix is not the Sylvester matrix")
                plan = ("kernel_pow2", None, "; ".join(["fast_hadamard_transform.hadamard_transform on the "
                                                        f"{s} part, {m} x {m} Paley product"] + why))
            except Exception as exc:  # noqa: BLE001
                why.append(f"fast_hadamard_transform.hadamard_transform is not usable ({_short(exc)})")
        elif plan is None:
            why.append("fast_hadamard_transform is not importable here")
    _plans[n] = plan or ("tensor", None, "; ".join(why))
    return _plans[n]


def _table(kind, size, like):
    key = (kind, size, like.dtype, like.device)
    if key not in _tables:
        t = hadamard(size) if kind == "sylvester" else _paley(size).T  # paley_t: out[j] = sum_i P[i, j] in[i]
        _tables[key] = t.to(device=like.device, dtype=like.dtype).contiguous()
    return _tables[key]


def _paley_product(pt, y):
    return torch.matmul(pt, y)


_paley_product_compiled = torch.compile(_paley_product, mode="max-autotune-no-cudagraphs", dynamic=False)


def run_time_hadamard(x, impl="tensor", compiled=False):
    """x @ H_n over the last dimension, NOT normalised, in x's dtype. `impl` (hadamard_plan): "kernel" multiplies by
    the matrix of the package's one-call kernel; "kernel_pow2" and "tensor" by hadamard(n). `compiled`: the Paley
    product that follows the power-of-two kernel as a max-autotune graph."""
    n = x.shape[-1]
    m, s = _split(n)
    if impl != "tensor":
        fn = _kernel_fn(m if impl == "kernel" else 1)
        if fn is None:
            from .kernels import KernelUnavailable
            raise KernelUnavailable("this model's weights were folded for fast_hadamard_transform's kernel, which "
                                    "does not run here (not importable, or RJ_HADAMARD=tensor). No other transform "
                                    "is substituted.")
        HADAMARD_STATS[impl] += 1
        if impl == "kernel":
            return fn(x, 1.0)
        y = fn(x.reshape(-1, m, s), 1.0)  # a view: the kernel reads the activation's own memory
    else:
        HADAMARD_STATS["tensor"] += 1
        y = x.reshape(-1, m, s)
        if s > 1024:  # a dense H_s would cost more than the layer it feeds: butterflies
            h = 1
            while h < s:
                y = y.reshape(*y.shape[:-1], s // (2 * h), 2, h)
                y = torch.stack((y[..., 0, :] + y[..., 1, :], y[..., 0, :] - y[..., 1, :]), dim=-2)
                y = y.reshape(*y.shape[:-3], s)
                h *= 2
        elif s > 1:
            y = y @ _table("sylvester", s, y)  # one GEMM over all tokens: [tokens * m, s] x [s, s]
    if m > 1:
        product = _paley_product_compiled if compiled and impl == "kernel_pow2" else _paley_product
        y = product(_table("paley_t", m, y), y)
    return y.reshape(x.shape)


def hadamard_used():
    """Which implementation the run-time Hadamards of this process ran on (for result records)."""
    ran = [k for k, v in HADAMARD_STATS.items() if v]
    return " + ".join(HADAMARD_NAMES[k] for k in ran) if ran else "none ran"


# ---------------------------------------------------------------------------------------------- run-time ops
def _work(x):
    """The simulated variants compute their run-time transforms in fp32 whatever the caller's autocast is, so their
    error is the rounding of the grid and nothing else; fp64 stays fp64."""
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


class RotatedOutput(nn.Module):
    """A token encoder whose output is written to the rotated residual stream: inner(...) @ Q."""

    def __init__(self, inner, q):
        super().__init__()
        self.inner = inner
        self.register_buffer("q", q)  # in the predictor's parameter dtype; follows .to() / .half() with it

    def forward(self, *args, **kwargs):
        out = self.inner(*args, **kwargs)
        with torch.autocast(out.device.type, enabled=False):
            work = _work(out)
            return (work @ self.q.to(work.dtype)).to(out.dtype)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__("inner"), name)


def _use_compiled(x):
    """The compiled forms of the run-time steps are for the GPU; on the CPU (the unit tests) the same arithmetic
    runs eagerly."""
    return x.is_cuda


def _scaled_gelu(x, vec, approximate: str):
    y = F.gelu(x, approximate=approximate)
    return y if vec is None else y * vec


_scaled_gelu_compiled = torch.compile(_scaled_gelu, dynamic=False)  # one pointwise kernel: GELU and the multiply


def _fc2_graph(x, vec, pt, hs, w_int8_t, w_scale, bias, out_dtype: torch.dtype, approximate: str):
    """activation (* signs) -> Hadamard by tensor operations -> quantize -> int8 GEMM -> rescale, as one graph.
    x [rows, n]; vec [n] or None; hs the dense [s, s] Sylvester factor and pt the [m, m] Paley factor, n = m * s
    (None: that factor is absent / the transform is knocked out)."""
    from .quant import _w8a8_linear
    y = F.gelu(x, approximate=approximate)
    if vec is not None:
        y = y * vec
    n = y.shape[-1]
    if hs is not None:
        y = y.reshape(-1, n // hs.shape[0], hs.shape[0]) @ hs
    if pt is not None:
        y = torch.matmul(pt, y.reshape(-1, pt.shape[0], n // pt.shape[0]))
    return _w8a8_linear(y.reshape(-1, n), w_int8_t, w_scale, bias, out_dtype)


# max-autotune: Inductor times its Triton GEMM / batched-GEMM templates against the library calls on this machine
_fc2_graph_compiled = torch.compile(_fc2_graph, mode="max-autotune-no-cudagraphs", dynamic=False)


def _head_mix(out, mix):
    """out [B, heads, tokens, head dim] -> sum_h mix[g, h] out[:, h]: one small batched product, not normalised."""
    b, h = out.shape[:2]
    return torch.bmm(mix.expand(b, h, h), out.reshape(b, h, -1)).reshape(out.shape)


_head_mix_compiled = torch.compile(_head_mix, mode="max-autotune-no-cudagraphs", dynamic=False)


class ScaledActivation(nn.Module):
    """act(x) * vec: the sign flips of the randomised Hadamard that follows (and a run-time SmoothQuant scale, if
    there is one), applied by the activation that produces the transform's input. On the int8 kernel the two are
    one compiled pointwise kernel, so the multiply is not a pass of its own.
    `deferred`: the layer that follows computes the activation inside its own compiled graph (MixThenLinear with
    the tensor fallback); this module then passes its input through. `skip_signs`: knock-out, for timing."""

    def __init__(self, act, vec):
        super().__init__()
        if not isinstance(act, nn.GELU):
            raise NotImplementedError(f"ScaledActivation: {type(act).__name__}")
        self.act, self.compiled, self.deferred, self.skip_signs = act, False, False, False
        self.register_buffer("vec", vec)
        self._cast = {}

    def cast(self, x):
        key = (x.dtype, x.device)
        if key not in self._cast:
            self._cast = {key: self.vec.to(device=x.device, dtype=x.dtype)}
        return self._cast[key]

    def forward(self, x):
        if self.deferred and _use_compiled(x):
            return x
        if self.skip_signs:
            return self.act(x)
        fn = _scaled_gelu_compiled if self.compiled and _use_compiled(x) else _scaled_gelu
        return fn(x, self.cast(x), self.act.approximate)


class MixThenLinear(nn.Module):
    """linear(x @ H): a run-time Hadamard in front of a linear layer whose weight has the inverse and the 1 / n
    fused in. `signs`: the randomising sign flips (and any run-time SmoothQuant scale), applied here first; None
    when the producer of x applies them (ScaledActivation). The sign flips matter: activations with a non-zero
    mean (a GELU output) would otherwise have that mean collected into a single coordinate by a constant row of H.
    `keep_dtype`: transform in the caller's dtype (the int8-kernel variants); else in fp32 (`_work`).
    `one_graph(act)`: with the tensor fallback on the int8 kernel, the activation, the transform and the linear
    run as one compiled graph (`_fc2_graph`). `skip_transform`: knock-out, for timing."""

    def __init__(self, linear, signs=None, impl="tensor"):
        super().__init__()
        self.linear, self.impl, self.keep_dtype, self.skip_transform = linear, impl, False, False
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.register_buffer("signs", None if signs is None else signs.to(linear.weight.dtype))
        self._act = ()  # (ScaledActivation,) when this layer computes it: not a submodule of this one

    def one_graph(self, act):
        """Take over `act` if this layer's steps can share one compiled graph. Returns whether it did."""
        from .quant import W8A8FusedLinear
        m, s = _split(self.in_features)
        ok = (self.impl == "tensor" and s <= 1024 and self.signs is None and isinstance(act, ScaledActivation)
              and isinstance(self.linear, W8A8FusedLinear) and self.linear.input_scale is None)
        if ok:
            self._act, act.deferred = (act,), True
        return ok

    def mix(self, x):
        with torch.autocast(x.device.type, enabled=False):
            if not self.keep_dtype:
                x = _work(x)
            if self.signs is not None:
                x = x * self.signs.to(x.dtype)
            if self.skip_transform:
                return x
            return run_time_hadamard(x, self.impl, compiled=self.keep_dtype and _use_compiled(x))

    def forward(self, x):
        if not (self._act and _use_compiled(x)):
            return self.linear(self.mix(x)).to(x.dtype)
        act, lin = self._act[0], self.linear  # x is the activation's input here (ScaledActivation.deferred)
        out_dtype = x.dtype if x.dtype in (torch.float16, torch.bfloat16) else torch.float16
        x2 = x.reshape(-1, x.shape[-1])
        rows = x2.shape[0]
        if rows <= 16:  # torch._int_mm needs more than 16 rows (as W8A8FusedLinear)
            x2 = F.pad(x2, (0, 0, 0, 17 - rows))
        m, s = _split(self.in_features)
        hs = pt = None
        if not self.skip_transform:
            HADAMARD_STATS["tensor"] += 1
            hs = _table("sylvester", s, x2) if s > 1 else None
            pt = _table("paley_t", m, x2) if m > 1 else None
        y = _fc2_graph_compiled(x2, None if act.skip_signs else act.cast(x2), pt, hs, lin.w_int8.t(),
                                lin.w_scale[None, :], lin.bias, out_dtype, act.act.approximate)[:rows]
        return y.reshape(*x.shape[:-1], self.out_features).to(x.dtype)


def _attention(q, k, v, *args, **kwargs):
    """modules.attention inside a rotated model. Where a KV cache is quantized (or simulated): Hadamard on queries
    and keys, after norm and RoPE, and the simulated rounding of keys and values. With the online rotations: the
    head mix of the attention output, the transform attn.proj's weight has the inverse of. Outside a rotated model
    it is the function that was installed before."""
    cfg = _ACTIVE[-1] if _ACTIVE else None
    if cfg is None:
        return _hook["stock"](q, k, v, *args, **kwargs)
    if cfg["rotate_qk"]:
        dtype = q.dtype
        with torch.autocast(q.device.type, enabled=False):
            signs = cfg["signs"] = cfg["signs"].to(device=q.device, dtype=_work(q).dtype)
            q, k = hadamard_transform(_work(q) * signs), hadamard_transform(_work(k) * signs)
            v = _work(v)
            if cfg["kv_bits"]:  # per token and head: what a quantized KV cache would hold
                from .quant import fake_quant_per_token
                k, v = fake_quant_per_token(k, cfg["kv_bits"]), fake_quant_per_token(v, cfg["kv_bits"])
            q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
    out = _hook["stock"](q, k, v, *args, **kwargs)
    mix = cfg["head_mix"]
    if mix is not None:  # out [B, heads, new tokens, head dim]: out[:, g] = sum_h mix[g, h] out[:, h], not normalised
        if mix.dtype != out.dtype or mix.device != out.device:
            mix = cfg["head_mix"] = mix.to(device=out.device, dtype=out.dtype).contiguous()
        fn = _head_mix_compiled if cfg.get("compiled") and _use_compiled(out) else _head_mix
        with torch.autocast(out.device.type, enabled=False):
            out = fn(out, mix)
    return out


def install():
    from app.robo_jepa.robo_jepa.models.utils import modules
    if modules.attention is not _attention:
        _hook["stock"] = modules.attention  # whatever is installed now (stock, or SageAttention's wrapper)
        modules.attention = _attention


def remove():
    from app.robo_jepa.robo_jepa.models.utils import modules
    if modules.attention is _attention:
        modules.attention = _hook["stock"]
    _ACTIVE.clear()


def _scope(attn, cfg):
    from app.robo_jepa.robo_jepa.models.utils import modules
    inner = attn.forward

    def forward(*args, **kwargs):
        if modules.attention is not _attention:  # replaced since (SageAttention applied after the rotation): the
            install()                            # head mix lives in the hook, so it goes back around the new one
        _ACTIVE.append(cfg)
        try:
            return inner(*args, **kwargs)
        finally:
            _ACTIVE.pop()

    attn.forward = forward


# ------------------------------------------------------------------------------------------------- rotation
def _set(param, value):
    param.data.copy_(value.to(device=param.device, dtype=param.dtype))


@torch.no_grad()
def _writes(lin, q):
    """A linear whose output is added to the residual stream: y -> y Q."""
    _set(lin.weight, q.T @ lin.weight.data.double().to(q.device))
    if lin.bias is not None:
        _set(lin.bias, lin.bias.data.double().to(q.device) @ q)


@torch.no_grad()
def _reads(norm, lins, q):
    """Linears that read the stream through an RMSNorm: fold its gain, then undo the rotation: W -> W diag(g) Q."""
    g = norm.weight.data.double().to(q.device)
    for lin in lins:
        _set(lin.weight, (lin.weight.data.double().to(q.device) * g[None, :]) @ q)
    norm.weight.data.fill_(1.0)


def _signs(n, generator):
    return torch.randint(0, 2, (n,), generator=generator).double() * 2 - 1


@torch.no_grad()
def _rotate_attention(attn, generator, offline, online):
    """attn.proj's input. Offline: a randomised head-dimension Hadamard on the values, fused into the V rows, and its
    inverse in attn.proj. Online: the mix across heads, a run-time product on the attention output (`_attention`),
    with its inverse and 1 / heads in attn.proj; its randomising sign flips cost nothing at run time, one sign per
    (KV head, dimension) fused into the V rows and one per query head fused into the mix matrix.
    Returns the mix matrix [heads, heads] (entries +-1) or None."""
    if getattr(attn, "_tp_head_major", False):
        raise NotImplementedError("QuaRot: head-major (tensor-parallel) qkv layout")
    hd, hq, hk = attn.head_dim, attn.num_heads, attn.num_kv_heads
    src, start = (attn.qkv, 2 * hq * hd) if hk == hq else (attn.kv, hk * hd)  # rows (3, heads, hd) / (2, kv, hd)
    rows = slice(start, start + hk * hd)
    dev = src.weight.device
    w = src.weight.data.double()[rows].view(hk, hd, -1)   # v_g = x W_g^T: [KV head, dim, in]
    bias = None if src.bias is None else src.bias.data.double()[rows].view(hk, hd)
    p = attn.proj.weight.data.double().view(-1, hq, hd)   # [out, head, dim]
    if offline:  # v_g -> (v_g s) H / sqrt(hd): the columns of W_g^T transformed; the same on proj's input side
        s_v = _signs(hd, generator).to(dev)  # one sign pattern for every head: valid with shared KV heads
        w = hadamard_transform(w.transpose(1, 2) * s_v).transpose(1, 2)
        bias = None if bias is None else hadamard_transform(bias * s_v)
        p = hadamard_transform(p * s_v)
    mix = None
    if online:
        s_kv = _signs(hk * hd, generator).to(dev).view(hk, hd)
        w = w * s_kv[:, :, None]
        bias = None if bias is None else bias * s_kv
        p = p * s_kv.repeat_interleave(hq // hk, 0)  # query head h reads KV head h // (hq / hk)
        h = hadamard(hq)
        if h is not None:
            mix = (h * _signs(hq, generator)[None, :]).to(dev)
            p = torch.einsum("ohd,gh->ogd", p, mix) / hq
    _set(src.weight[rows], w.reshape(hk * hd, -1))
    if bias is not None:
        _set(src.bias[rows], bias.reshape(-1))
    _set(attn.proj.weight, p.reshape(-1, hq * hd))
    return mix


@torch.no_grad()
def rotate(model, seed=0, offline=True, online=True, kernel=False):
    """Apply the QuaRot rotations to a predictor in place (function-preserving). Returns metadata.
    offline  the rotations fused into weights: the residual stream (with the norm gains folded) and the values.
    online   the run-time transforms where nothing can be fused: the Hadamard at the input of the MLP's down
             projection and the head mix at attn.proj's input (and, for a quantized KV cache, queries and keys).
    kernel   fold the down projection for fast_hadamard_transform's kernel where it runs (hadamard_plan); else, and
             by default, for hadamard(n), so the result does not depend on the machine."""
    from app.robo_jepa.robo_jepa.models.utils.modules import RoPEAttention
    if not (offline or online):
        raise ValueError("QuaRot: neither the offline nor the online rotations were asked for")
    blocks = list(model.predictor_blocks)
    if not all(isinstance(b.attn, RoPEAttention) for b in blocks):
        raise NotImplementedError("QuaRot: only RoPE attention blocks")
    generator = torch.Generator().manual_seed(seed)
    q, kind, wrapped = None, None, []
    if offline:
        norms = [model.predictor_norm] + [n for b in blocks for n in (b.norm1, b.norm2)]
        if not all(isinstance(n, nn.RMSNorm) for n in norms):
            raise NotImplementedError("QuaRot: only RMSNorm predictors (LayerNorm's mean subtraction is not "
                                      "rotation-invariant)")
        if not isinstance(model.predictor_embed, nn.Linear) or not isinstance(model.predictor_proj, nn.Linear):
            raise NotImplementedError("QuaRot: patch_size > 1 (convolutional embed / proj)")
        if getattr(model, "decode_state", False):
            raise NotImplementedError("QuaRot: decode_state (state_proj reads the stream)")
        q, kind = random_rotation(model.predictor_embed_dim, generator)
        q = q.to(model.predictor_embed.weight.device)
        _writes(model.predictor_embed, q)
        for name in ("view_tokens", "view_assignment_tokens", "embodiment_assignment_tokens"):
            tokens = getattr(model, name, None)
            if isinstance(tokens, torch.Tensor):
                _set(tokens, tokens.data.double() @ q)
        for name in ("action_encoder", "state_encoder", "camera_extrinsics_encoder", "dt_encoder"):
            encoder = getattr(model, name, None)
            if isinstance(encoder, nn.Module) and not isinstance(encoder, RotatedOutput):
                setattr(model, name, RotatedOutput(encoder, q.to(model.predictor_embed.weight.dtype)))
                wrapped.append(name)
    mixed_heads = mixed_mlp = online
    impl, note = None, None
    for block in blocks:
        attn, mlp = block.attn, block.mlp
        down = "fc3" if hasattr(mlp, "fc3") else "fc2"
        lin = getattr(mlp, down)
        if offline:
            _reads(block.norm1, [attn.qkv] if hasattr(attn, "qkv") else [attn.q, attn.kv], q)
            _writes(attn.proj, q)
            _reads(block.norm2, [mlp.fc1, mlp.fc2] if down == "fc3" else [mlp.fc1], q)
            _writes(lin, q)
        mix = _rotate_attention(attn, generator, offline, online)
        mixed_heads &= mix is not None
        n = lin.in_features
        if online and _split(n) is not None:  # run-time randomised Hadamard on the post-activation input
            impl, matrix, note = hadamard_plan(n) if kernel else ("tensor", None, "hadamard(n): the same on every machine")
            vec = _signs(n, generator).to(lin.weight.device)
            w = lin.weight.data.double() * vec  # (W s) H / n reads (x s) H
            if matrix is None:
                w = hadamard_transform(w) / n ** 0.5
            else:
                dev = "cuda" if torch.cuda.is_available() else w.device
                w = ((w.to(dev) @ matrix.to(dev)) / n).to(lin.weight.device)
            _set(lin.weight, w)
            scale = getattr(lin, "input_scale", None)  # run-time SmoothQuant: x / s first, in the same multiply
            if scale is not None:
                vec = vec * scale.double().reshape(-1)
                lin.input_scale = None
            if down == "fc2" and isinstance(mlp.act, nn.GELU):  # the activation applies the signs in its own pass
                mlp.act = ScaledActivation(mlp.act, vec.to(lin.weight.dtype))
                vec = None
            setattr(mlp, down, MixThenLinear(lin, vec, impl))
        else:
            mixed_mlp = False
        attn._quarot = {"kv_bits": None, "signs": _signs(attn.head_dim, generator), "rotate_qk": online,
                        "head_mix": mix}
        _scope(attn, attn._quarot)
    if offline:
        _reads(model.predictor_norm, [model.predictor_proj], q)
    if kernel and torch.cuda.is_available():
        torch.cuda.empty_cache()  # the kernel's probe and the folding products ran on the GPU
    install()
    return {"rotated_blocks": len(blocks), "residual_rotation": kind, "rotation_seed": seed,
            "token_encoders_rotated_at_run_time": wrapped, "head_mix_before_proj": mixed_heads,
            "hadamard_before_mlp_down_projection": mixed_mlp, "offline_rotations": offline,
            "online_rotations": online, "hadamard_impl": impl, "hadamard_impl_note": note}


def apply_quarot(model, variant, seed=0, smooth_alpha=None, calib_stats=None):
    """`apply_variant` for the quarot_* variants: (SmoothQuant's steps,) the rotations, then the weight /
    activation / KV-cache bits: simulated, or with `_fused` on the int8 kernel (W8A8FusedLinear)."""
    from .quant import FakeQuantLinear, W8A8FusedLinear, quantize_model
    base, smooth, fused, offline, online = split(variant)
    cfg = parse(base)
    if fused and (cfg["w_bits"], cfg["a_bits"], cfg["kv_bits"]) != (8, 8, None):
        raise ValueError(f"{variant!r}: the int8 kernel exists for 8-bit weights and activations only, and the KV "
                         f"cache stays in floating point (quarot_w8a8{FUSED})")
    if cfg["kv_bits"] and not online:
        raise ValueError(f"{variant!r}: a quantized KV cache needs the run-time query / key rotation")
    info = {}
    if any(smooth):  # in the released basis, from the released model's calibration statistics, as w8a8_smooth*
        from .smoothquant import apply_smoothing
        info = apply_smoothing(model, torch.load(calib_stats), smooth_alpha, *smooth)
        info["calib_stats"] = str(calib_stats)
    info.update(rotate(model, seed, offline=offline, online=online, kernel=fused))
    replaced = []
    if cfg["w_bits"]:
        factory = W8A8FusedLinear if fused else lambda lin: FakeQuantLinear(lin, cfg["w_bits"], cfg["a_bits"])
        replaced = quantize_model(model, variant, factory=factory)
    # q k^T is unchanged by rotating both: only a quantized KV cache needs it. The simulated variants keep it (their
    # reported numbers were measured with it); the int8-kernel variants, which have a speed, do not pay for it: it
    # would run over the whole key cache at every step.
    rotate_qk = online and (bool(cfg["kv_bits"]) or not fused)
    for block in model.predictor_blocks:
        block.attn._quarot.update(kv_bits=cfg["kv_bits"], rotate_qk=rotate_qk)
    one_graph = False
    if fused:  # the run-time steps in the caller's half precision and compiled
        for block in model.predictor_blocks:
            block.attn._quarot["compiled"] = True
            for name, module in block.mlp.named_children():
                if isinstance(module, MixThenLinear):
                    module.keep_dtype = True
                    drop = getattr(block.mlp, "drop", None)
                    if name == "fc2" and (drop is None or getattr(drop, "p", 0.0) == 0.0):
                        one_graph |= module.one_graph(getattr(block.mlp, "act", None))
                elif isinstance(module, ScaledActivation):
                    module.compiled = True
    info["hadamard_in_compiled_graph"] = one_graph
    info.update(quantized_linears=len(replaced), weight_bits=cfg["w_bits"], activation_bits=cfg["a_bits"],
                kv_bits=cfg["kv_bits"], query_key_rotation=rotate_qk, simulated=not fused)
    return info
