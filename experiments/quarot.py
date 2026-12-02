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
  attn.proj input   additionally mixed across heads, (H_heads x I), at run time; fused inverse in attn.proj.
  mlp.fc2 input     x -> x H at run time (after the GELU, where nothing can be fused); fused inverse in fc2.
  queries and keys  q -> q H_d, k -> k H_d at run time, AFTER the per-head norm and RoPE (q k^T is unchanged). A
                    cached key always gets the same absolute-position RoPE, so the rotated post-RoPE key is what a
                    quantized KV cache would store.

Every H above is randomised: fixed random sign flips, then the transform. A plain Hadamard collects the mean of a
non-centred activation (a GELU output) into one coordinate, which creates the outlier it is meant to remove.

Quantization after the rotations (experiments/quant.py: FakeQuantLinear): weights per output channel, round to
nearest (no GPTQ); activations per token, symmetric, dynamic; with `_kv<bits>` also the keys and values, per token
and head. All of it is arithmetic simulated in floating point: it gives accuracy, distributions and outcomes, and no
speed or memory number. The run-time Hadamards are O(d log d) transforms a real kernel would have to pay for.

  quarot_fp          rotations only
  quarot_w8a8        + 8-bit weights, 8-bit activations (KV cache in floating point)
  quarot_w8a4        + 8-bit weights, 4-bit activations
  quarot_w8a8_kv8    + 8-bit keys and values       quarot_w8a4_kv4, quarot_w4a4_kv4 likewise

Not implemented: LayerNorm predictors (the mean subtraction is not rotation-invariant), patch_size > 1 (convolutional
embed / proj), SwiGLU is handled, tensor-parallel head-major weights are refused.
"""

import re

import torch
import torch.nn as nn

VARIANT = re.compile(r"^quarot_(?:fp|w(\d+)a(\d+)(?:_kv(\d+))?)$")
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


# ---------------------------------------------------------------------------------------------- run-time ops
def _work(x):
    """Half precision cannot carry a Hadamard sum: compute in fp32, hand back the caller's dtype."""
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


class MixThenLinear(nn.Module):
    """linear(mix(x)): a run-time randomised Hadamard (sign flips, then the transform) in front of a linear layer
    whose weight has the inverse fused in. `heads` None: the full transform of the input; else H_heads across the
    heads only (x read as [heads, d]). The sign flips matter: activations with a non-zero mean (a GELU output)
    would otherwise have that mean collected into a single coordinate by the all-ones row of H."""

    def __init__(self, linear, signs, heads=None):
        super().__init__()
        self.linear, self.heads = linear, heads
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.register_buffer("signs", signs.to(linear.weight.dtype))

    def mix(self, x):
        with torch.autocast(x.device.type, enabled=False):
            x = _work(x)
            x = x * self.signs.to(x.dtype)
            if self.heads is None:
                return hadamard_transform(x)
            if _split(self.heads) is None:  # no Hadamard matrix of that order: the heads are not mixed
                return x
            y = x.reshape(*x.shape[:-1], self.heads, -1)
            return hadamard_transform(y.transpose(-1, -2)).transpose(-1, -2).reshape(x.shape)

    def forward(self, x):
        return self.linear(self.mix(x)).to(x.dtype)


def _attention(q, k, v, *args, **kwargs):
    """modules.attention inside a rotated model: Hadamard on queries and keys (after norm and RoPE), and the
    simulated KV-cache quantization. Outside one it is the function that was installed before."""
    cfg = _ACTIVE[-1] if _ACTIVE else None
    if cfg is not None:
        dtype = q.dtype
        with torch.autocast(q.device.type, enabled=False):
            signs = cfg["signs"] = cfg["signs"].to(device=q.device, dtype=_work(q).dtype)
            q, k = hadamard_transform(_work(q) * signs), hadamard_transform(_work(k) * signs)
            v = _work(v)
            if cfg["kv_bits"]:  # per token and head: what a quantized KV cache would hold
                from .quant import fake_quant_per_token
                k, v = fake_quant_per_token(k, cfg["kv_bits"]), fake_quant_per_token(v, cfg["kv_bits"])
            q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
    return _hook["stock"](q, k, v, *args, **kwargs)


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
    inner = attn.forward

    def forward(*args, **kwargs):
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
def _rotate_attention(attn, generator):
    """Randomised head-dimension Hadamard on the values (fused), and its inverse plus the head mix on attn.proj."""
    if getattr(attn, "_tp_head_major", False):
        raise NotImplementedError("QuaRot: head-major (tensor-parallel) qkv layout")
    hd, hq, hk = attn.head_dim, attn.num_heads, attn.num_kv_heads
    src, start = (attn.qkv, 2 * hq * hd) if hk == hq else (attn.kv, hk * hd)  # rows (3, heads, hd) / (2, kv, hd)
    rows = slice(start, start + hk * hd)
    s_v = _signs(hd, generator).to(src.weight.device)  # one sign pattern for every head: valid with shared KV heads
    w = src.weight.data.double()[rows].view(hk, hd, -1)  # v_g = x W_g^T -> (v_g s) H: columns of W_g^T transformed
    _set(src.weight[rows], hadamard_transform(w.transpose(1, 2) * s_v).transpose(1, 2).reshape(hk * hd, -1))
    if src.bias is not None:
        _set(src.bias[rows], hadamard_transform(src.bias.data.double()[rows].view(hk, hd) * s_v).reshape(-1))
    p = attn.proj.weight.data.double().view(-1, hq, hd)  # input (heads, hd): undo the value rotation ...
    p = hadamard_transform(p * s_v)
    s_mix = _signs(hq * hd, generator).to(src.weight.device)
    p = p * s_mix.view(hq, hd)                           # ... then the run-time sign flips and head mix
    mixed = _split(hq) is not None
    if mixed:
        p = hadamard_transform(p.transpose(1, 2)).transpose(1, 2)
    _set(attn.proj.weight, p.reshape(-1, hq * hd))
    attn.proj = MixThenLinear(attn.proj, s_mix, heads=hq)
    return mixed


@torch.no_grad()
def rotate(model, seed=0):
    """Apply the QuaRot rotations to a predictor in place (function-preserving). Returns metadata."""
    from app.robo_jepa.robo_jepa.models.utils.modules import RoPEAttention
    blocks = list(model.predictor_blocks)
    norms = [model.predictor_norm] + [n for b in blocks for n in (b.norm1, b.norm2)]
    if not all(isinstance(n, nn.RMSNorm) for n in norms):
        raise NotImplementedError("QuaRot: only RMSNorm predictors (LayerNorm's mean subtraction is not "
                                  "rotation-invariant)")
    if not isinstance(model.predictor_embed, nn.Linear) or not isinstance(model.predictor_proj, nn.Linear):
        raise NotImplementedError("QuaRot: patch_size > 1 (convolutional embed / proj)")
    if not all(isinstance(b.attn, RoPEAttention) for b in blocks):
        raise NotImplementedError("QuaRot: only RoPE attention blocks")
    if getattr(model, "decode_state", False):
        raise NotImplementedError("QuaRot: decode_state (state_proj reads the stream)")
    dim = model.predictor_embed_dim
    generator = torch.Generator().manual_seed(seed)
    q, kind = random_rotation(dim, generator)
    q = q.to(model.predictor_embed.weight.device)
    _writes(model.predictor_embed, q)
    for name in ("view_tokens", "view_assignment_tokens", "embodiment_assignment_tokens"):
        tokens = getattr(model, name, None)
        if isinstance(tokens, torch.Tensor):
            _set(tokens, tokens.data.double() @ q)
    wrapped = []
    for name in ("action_encoder", "state_encoder", "camera_extrinsics_encoder", "dt_encoder"):
        encoder = getattr(model, name, None)
        if isinstance(encoder, nn.Module) and not isinstance(encoder, RotatedOutput):
            setattr(model, name, RotatedOutput(encoder, q.to(model.predictor_embed.weight.dtype)))
            wrapped.append(name)
    mixed_heads = mixed_mlp = True
    for block in blocks:
        attn, mlp = block.attn, block.mlp
        _reads(block.norm1, [attn.qkv] if hasattr(attn, "qkv") else [attn.q, attn.kv], q)
        _writes(attn.proj, q)
        mixed_heads &= _rotate_attention(attn, generator)
        down = "fc3" if hasattr(mlp, "fc3") else "fc2"
        _reads(block.norm2, [mlp.fc1, mlp.fc2] if down == "fc3" else [mlp.fc1], q)
        lin = getattr(mlp, down)
        _writes(lin, q)
        if _split(lin.in_features) is not None:  # run-time randomised Hadamard on the post-activation input
            s_in = _signs(lin.in_features, generator).to(lin.weight.device)
            _set(lin.weight, hadamard_transform(lin.weight.data.double() * s_in))
            setattr(mlp, down, MixThenLinear(lin, s_in))
        else:
            mixed_mlp = False
        attn._quarot = {"kv_bits": None, "signs": _signs(attn.head_dim, generator)}
        _scope(attn, attn._quarot)
    _reads(model.predictor_norm, [model.predictor_proj], q)
    install()
    return {"rotated_blocks": len(blocks), "residual_rotation": kind, "rotation_seed": seed,
            "token_encoders_rotated_at_run_time": wrapped, "head_mix_before_proj": mixed_heads,
            "hadamard_before_mlp_down_projection": mixed_mlp}


def apply_quarot(model, variant, seed=0):
    """`apply_variant` for the quarot_* variants: rotate, then simulate the weight / activation / KV-cache bits."""
    from .quant import FakeQuantLinear, quantize_model
    cfg = parse(variant)
    info = rotate(model, seed)
    replaced = []
    if cfg["w_bits"]:
        replaced = quantize_model(model, variant,
                                  factory=lambda lin: FakeQuantLinear(lin, cfg["w_bits"], cfg["a_bits"]))
    for block in model.predictor_blocks:
        block.attn._quarot["kv_bits"] = cfg["kv_bits"]
    info.update(quantized_linears=len(replaced), weight_bits=cfg["w_bits"], activation_bits=cfg["a_bits"],
                kv_bits=cfg["kv_bits"], simulated=True)
    return info
