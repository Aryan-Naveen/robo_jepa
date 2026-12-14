# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""8-bit linear quantization of the frozen predictor, in pure PyTorch (`run --quant <mode>`).

Applied after loading to every nn.Linear of the predictor (`WorldModel.transition_model`) whose sizes are multiples
of 8; norms, embeddings, attention softmax and the KV cache stay in floating point. The encoder is not quantized.

  none        stock: fp32 weights under the planner's fp16 autocast (the baseline)
  fp16        weights cast to fp16
  w8a16       int8 weights (symmetric, per output channel), dequantized to fp16 for an fp16 GEMM: saves weight memory
  w8a8        int8 weights + int8 activations (symmetric, per token, dynamic); real int8 GEMM (torch._int_mm, int32
              accumulate) rescaled by s_x * s_w. Eager, so slower than fp16 on this GPU (separate quantize kernels)
  w8a8_fused  same numerics as w8a8, but quantize -> int8 GEMM -> rescale is one torch.compile graph (max-autotune), so
              Inductor emits a fused Triton int8 GEMM. The fast variant (~8-9% faster predictor steps at 50M/100M)
  w8a8_fake   same numerics as w8a8 simulated in fp32: isolates rounding error from kernel speed
  w8a8_smooth, w8a8_smoothon, w8a8_smoothboth
              w8a8_fused after SmoothQuant: folded offline / as a run-time scale at mlp.fc2's input / both
              (experiments/smoothquant.py). The run-time scale is an argument of the compiled graph below.

Simulated bit widths (accuracy only: computed in fp32, so no speed or memory number; stock PyTorch has no GEMM
narrower than int8):
  w8a4_fake     8-bit weights per output channel, 4-bit activations per token (symmetric, dynamic)
  w8a4_smooth   the SmoothQuant scaling of w8a8_smooth (experiments/smoothquant.py), then w8a4_fake
  quarot_*      QuaRot rotations, then simulated weights / activations / KV cache (experiments/quarot.py);
                quarot_w8a8_fused is the exception: its linears are w8a8_fused layers, a real kernel

r = S * q, S = max|r| / 127, q = clamp(round(r / S), -128, 127). Ported from the course workspace's tinyml/quant.py.
"""


import re

import torch
import torch.nn as nn
import torch.nn.functional as F

QMAX = 127


def quantize_per_channel(w: torch.Tensor):
    """Symmetric per-output-channel int8: w [out, in] -> (q int8 [out, in], scale fp32 [out])."""
    scale = w.detach().abs().amax(dim=1).clamp(min=1e-8) / QMAX
    q = torch.clamp(torch.round(w / scale[:, None]), -QMAX - 1, QMAX).to(torch.int8)
    return q, scale.float()


def quantize_per_token(x: torch.Tensor):
    """Symmetric per-row (token) dynamic int8: x [M, K] -> (q int8 [M, K], scale fp32 [M])."""
    scale = x.abs().amax(dim=1).float().clamp(min=1e-8) / QMAX
    q = torch.clamp(torch.round(x.float() / scale[:, None]), -QMAX - 1, QMAX).to(torch.int8)
    return q, scale


class _QLinearBase(nn.Module):
    takes_input_scale = False  # a run-time per-channel input scale (smoothquant.ScaledLinear) is honoured

    def __init__(self, lin: nn.Linear):
        super().__init__()
        self.in_features, self.out_features = lin.in_features, lin.out_features
        scale = getattr(lin, "input_scale", None)
        if scale is not None and not self.takes_input_scale:
            raise NotImplementedError(f"{type(self).__name__} would drop the layer's run-time input scale")
        self.register_buffer("input_scale", None if scale is None else scale.detach().float().reshape(1, -1).clone())
        q, s = quantize_per_channel(lin.weight.data.float())
        self.register_buffer("w_int8", q)
        self.register_buffer("w_scale", s)
        self.register_buffer("bias", None if lin.bias is None else lin.bias.data.float().clone())

    def extra_repr(self):
        return f"in={self.in_features}, out={self.out_features}, mode={self.mode}"


class W8A16Linear(_QLinearBase):
    mode = "w8a16"

    def forward(self, x):
        dt = x.dtype if x.dtype in (torch.float16, torch.bfloat16) else torch.float16
        w = self.w_int8.to(dt) * self.w_scale.to(dt)[:, None]
        b = None if self.bias is None else self.bias.to(dt)
        return F.linear(x.to(dt), w, b)


class W8A8Linear(_QLinearBase):
    mode = "w8a8"

    def forward(self, x):
        out_dtype = x.dtype if x.dtype in (torch.float16, torch.bfloat16) else torch.float16
        shape = x.shape
        x2 = x.reshape(-1, shape[-1])
        m = x2.shape[0]
        xq, xs = quantize_per_token(x2)
        if m <= 16:  # _int_mm needs M > 16: pad rows
            xq = F.pad(xq, (0, 0, 0, 17 - m))
        acc = torch._int_mm(xq, self.w_int8.t())  # mat2 [K, N], column-major view[:m]  # int32 [M, N]
        y = acc.float() * xs[:, None] * self.w_scale[None, :]
        if self.bias is not None:
            y = y + self.bias
        return y.to(out_dtype).reshape(*shape[:-1], self.out_features)


class W8A8FakeLinear(_QLinearBase):
    mode = "w8a8_fake"

    def forward(self, x):
        out_dtype = x.dtype
        shape = x.shape
        x2 = x.reshape(-1, shape[-1])
        xq, xs = quantize_per_token(x2)
        xd = xq.float() * xs[:, None]
        wd = self.w_int8.float() * self.w_scale[:, None]
        y = F.linear(xd, wd, self.bias)
        return y.to(out_dtype).reshape(*shape[:-1], self.out_features)


def fake_quant_per_token(x: torch.Tensor, bits: int):
    """Symmetric per-token dynamic quantization simulated in floating point: every row of x [..., K] is rounded to
    the 2**bits-level grid whose step is max|row| / (2**(bits-1) - 1). Returns fp32 (fp64 for fp64 input)."""
    qmax = 2 ** (bits - 1) - 1
    x = x if x.dtype == torch.float64 else x.float()
    scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / qmax
    return torch.clamp(torch.round(x / scale), -qmax - 1, qmax) * scale


def fake_quant_per_channel(w: torch.Tensor, bits: int):
    """Symmetric per-output-channel weight quantization simulated in floating point: w [out, in] -> fp32 (fp64
    for fp64 input)."""
    qmax = 2 ** (bits - 1) - 1
    w = w.detach() if w.dtype == torch.float64 else w.detach().float()
    scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / qmax
    return torch.clamp(torch.round(w / scale), -qmax - 1, qmax) * scale


class FakeQuantLinear(nn.Module):
    """A linear layer with `w_bits` weights (per output channel) and `a_bits` activations (per token), simulated in
    fp32. W8A8 gives the numerics of the int8 kernel (w8a8_fake); narrower widths have no kernel in stock PyTorch.
    Bits >= 16 leave that side in floating point."""

    def __init__(self, lin: nn.Linear, w_bits=8, a_bits=8):
        super().__init__()
        self.in_features, self.out_features = lin.in_features, lin.out_features
        self.w_bits, self.a_bits = w_bits, a_bits
        w = lin.weight.data if lin.weight.dtype == torch.float64 else lin.weight.data.float()
        self.register_buffer("weight", fake_quant_per_channel(w, w_bits) if w_bits < 16 else w.clone())
        self.register_buffer("bias", None if lin.bias is None else lin.bias.data.to(w.dtype).clone())
        scale = getattr(lin, "input_scale", None)  # run-time SmoothQuant (smoothquant.ScaledLinear): x / s first
        self.register_buffer("input_scale", None if scale is None else scale.detach().to(w.dtype).clone())

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):  # the caller's half-precision autocast would add its own error
            if self.input_scale is not None:
                x = (x if x.dtype == torch.float64 else x.float()) * self.input_scale.to(x.device)
            xq = fake_quant_per_token(x, self.a_bits) if self.a_bits < 16 else x
            return F.linear(xq.to(self.weight.dtype), self.weight, self.bias).to(x.dtype)

    def extra_repr(self):
        return f"in={self.in_features}, out={self.out_features}, W{self.w_bits}A{self.a_bits} (simulated)"


import torch._dynamo
torch._dynamo.config.cache_size_limit = 256  # one static graph per (layer shape, token count)


def _w8a8_linear(x, w_int8_t, w_scale, bias, out_dtype: torch.dtype, in_scale=None):
    """quantise (per-token) -> int8 GEMM -> rescale (+bias). Compiled as ONE graph with max-autotune, so Inductor
    picks a Triton int8 GEMM template and fuses the activation quantisation and the s_x * s_w rescale into it.
    `in_scale` [1, K] (run-time SmoothQuant) multiplies the input inside this graph: the per-token maximum and the
    rounding are pointwise kernels over x already, and the multiply is fused into both, so it adds no pass over x."""
    if in_scale is None:
        xs = x.abs().amax(dim=1, keepdim=True).float().clamp(min=1e-8) / QMAX
        xq = torch.clamp(torch.round(x.float() / xs), -QMAX - 1, QMAX).to(torch.int8)
    else:
        xf = x.float() * in_scale
        xs = xf.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / QMAX
        xq = torch.clamp(torch.round(xf / xs), -QMAX - 1, QMAX).to(torch.int8)
    acc = torch._int_mm(xq, w_int8_t)
    y = acc.float() * xs * w_scale
    if bias is not None:
        y = y + bias
    return y.to(out_dtype)


_w8a8_linear_compiled = torch.compile(_w8a8_linear, mode="max-autotune-no-cudagraphs", dynamic=False)


class W8A8FusedLinear(_QLinearBase):
    """Same numerics as W8A8Linear; the whole quantise/GEMM/rescale chain is compiled and fused (see above)."""
    mode = "w8a8_fused"
    takes_input_scale = True

    def forward(self, x):
        out_dtype = x.dtype if x.dtype in (torch.float16, torch.bfloat16) else torch.float16
        shape = x.shape
        x2 = x.reshape(-1, shape[-1])
        m = x2.shape[0]
        if m <= 16:
            x2 = F.pad(x2, (0, 0, 0, 17 - m))
        if self.input_scale is None:  # the call every earlier variant makes, argument for argument
            y = _w8a8_linear_compiled(x2, self.w_int8.t(), self.w_scale[None, :], self.bias, out_dtype)[:m]
        else:
            y = _w8a8_linear_compiled(x2, self.w_int8.t(), self.w_scale[None, :], self.bias, out_dtype,
                                      self.input_scale)[:m]
        return y.reshape(*shape[:-1], self.out_features)


MODES = {"w8a16": W8A16Linear, "w8a8": W8A8Linear, "w8a8_fake": W8A8FakeLinear, "w8a8_fused": W8A8FusedLinear}


SIMULATED = re.compile(r"^w(\d+)a(\d+)_(fake|smooth)$")
# SmoothQuant on the int8 kernel: variant -> (offline folds, run-time scale at mlp.fc2); experiments/smoothquant.py
SMOOTH_REAL = {"w8a8_smooth": (True, False), "w8a8_smoothon": (False, True), "w8a8_smoothboth": (True, True)}


def variant_steps(quant):
    """Which outlier fixes a variant applies, and where: SmoothQuant / QuaRot, offline (folded into weights) / online
    (a floating-point step at run time)."""
    steps = dict(smooth_offline=False, smooth_online=False, rotate_offline=False, rotate_online=False)
    if quant.startswith("quarot"):
        from .quarot import split
        _, (steps["smooth_offline"], steps["smooth_online"]), _, steps["rotate_offline"], steps["rotate_online"] = \
            split(quant)
    elif quant in SMOOTH_REAL:
        steps["smooth_offline"], steps["smooth_online"] = SMOOTH_REAL[quant]
    elif SIMULATED.match(quant):
        steps["smooth_offline"] = quant.endswith("_smooth")
    return steps


def quantize_model(model: nn.Module, mode: str, skip=(), factory=None):
    """Replace nn.Linear submodules in place. Returns the list of replaced module names. `factory` (a callable
    nn.Linear -> module) overrides the class of `mode`."""
    if mode == "none":
        return []
    if mode == "fp16":
        for m in model.modules():
            if isinstance(m, nn.Linear):
                m.half()
        return [n for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    cls = factory or MODES[mode]
    replaced = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear) and not any(s in full for s in skip):
                if child.in_features % 8 or child.out_features % 8:
                    continue
                setattr(module, child_name, cls(child).to(child.weight.device))
                replaced.append(full)
    return replaced


def apply_variant(model: nn.Module, quant: str, smooth_alpha=None, calib_stats=None):
    """Apply a `--quant` variant to the predictor in place; `w8a8_smooth` first applies SmoothQuant scaling
    (experiments/smoothquant.py) with calibration stats `calib_stats` (a .pt path). Returns metadata for
    hardware.json. The variant's kernel is checked first (experiments/kernels.py): if it does not run on this
    machine the model is left untouched and KernelUnavailable is raised."""
    from . import kernels
    reason = kernels.quant_error(quant) if kernels._probe_device() else None
    if reason:
        raise kernels.KernelUnavailable(f"--quant {quant} is unavailable on this machine: {reason}. No other kernel "
                                        f"is substituted.")
    quant, embed_bits = split_embed_bits(quant)
    if embed_bits is not None:
        if not (quant.startswith("quarot") or SIMULATED.match(quant)) or quant.endswith("_fused"):
            raise ValueError(f"the _e<bits> suffix needs a simulated variant, not {quant!r}")
        kernels.note(quant=f"{quant}_e{embed_bits}")
        info = _apply_simulated(model, quant, smooth_alpha, calib_stats)
        model.predictor_embed.a_bits = embed_bits
        info["embed_activation_bits"] = embed_bits
        return info
    kernels.note(quant=quant)
    if quant.startswith("quarot") or (SIMULATED.match(quant) and quant not in ("w8a8_fake", "w8a8_smooth")):
        return _apply_simulated(model, quant, smooth_alpha, calib_stats)
    info = {}
    if quant in SMOOTH_REAL:  # SmoothQuant offline and / or at run time, then the int8 kernel
        from .smoothquant import apply_smoothing
        info = apply_smoothing(model, torch.load(calib_stats), smooth_alpha, *SMOOTH_REAL[quant])
        info["calib_stats"] = str(calib_stats)
        quant = "w8a8_fused"
    info["quantized_linears"] = len(quantize_model(model, quant))
    return info


EMBED_BITS = re.compile(r"^(.+)_e(\d+)$")


def split_embed_bits(quant):
    """`<variant>_e<bits>` -> (variant, bits): the activation bits of `predictor_embed`, the layer that reads the
    encoder features (16 = floating point). No method reshapes that input: SmoothQuant has no norm in front of it to
    fold into and QuaRot's rotation starts at the residual stream."""
    m = EMBED_BITS.match(quant)
    return (m.group(1), int(m.group(2))) if m else (quant, None)


def _apply_simulated(model, quant, smooth_alpha, calib_stats):
    """The floating-point imitations: QuaRot, and W<w>A<a> plain or after SmoothQuant scaling."""
    info = {}
    if quant.startswith("quarot"):
        from .quarot import apply_quarot
        return apply_quarot(model, quant, smooth_alpha=smooth_alpha, calib_stats=calib_stats)
    sim = SIMULATED.match(quant)
    if sim:
        w_bits, a_bits = int(sim.group(1)), int(sim.group(2))
        if sim.group(3) == "smooth":
            from .smoothquant import smooth_model
            smoothed = smooth_model(model, torch.load(calib_stats), smooth_alpha)
            info = {"smooth_alpha": smooth_alpha, "calib_stats": str(calib_stats), "smoothed_linears": len(smoothed)}
        replaced = quantize_model(model, quant, factory=lambda lin: FakeQuantLinear(lin, w_bits, a_bits))
        info.update(quantized_linears=len(replaced), weight_bits=w_bits, activation_bits=a_bits, simulated=True)
        return info
    raise ValueError(f"not a simulated variant: {quant!r}")


def model_size_bytes(model: nn.Module):
    """Bytes of parameters + persistent buffers as stored (int8 weights count 1 byte)."""
    seen, total = set(), 0
    for t in list(model.parameters()) + [b for _, b in model.named_buffers()]:
        if t is None or id(t) in seen:
            continue
        seen.add(id(t))
        total += t.numel() * t.element_size()
    return total
