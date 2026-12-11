"""Independent prototype: one-pass fused ASAG image-row operator (Triton).

Scope: the positive-anchored, competition-only operator family that the anchored shared-direction
path evaluates (``anchored_fast_path`` arithmetic, diagnostics off, no resolution record, neutral
projection, ``correction_l1`` / ``correction_l2``, shared correction budget), optionally preceded by
the selective token rewrite (``selective_partition``) with ``coupled`` or ``preserve_text_mass``.

Per image token row (all heads at once) the kernel computes, in FP32 registers::

    T'  = selective rewrite of (T, L_T) by the group partitions (or T)
    m   = sigmoid(L_s - L_I + log_gain)                              (per head)
    D   = T' - I ;  B = I + m D
    C   = sum_r  ((D * dq_r) * competition_r) * coef_r,   dq_r = text_mass_difference(L_s, L_Rr, L_I)
    out = cast( C * bound_factor(B, C) + B )                         (bound over all heads x head_dim)

with ``bound_factor`` the ``_bound_factor`` contract of ``krea2_guidance_ops`` (plain FP32 norms
for rows whose peaks lie in [2**-56, 2**56] or are zero, power-of-two-scaled norms otherwise),
and writes the result directly into the model's (batch, tokens, heads * head_dim) output rows.

Nothing of size tokens x features is materialized in FP32. This file is a research artifact; it
runs under ``TRITON_INTERPRET=1`` on CPU for correctness tests.
"""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

_TINY = torch.finfo(torch.float32).tiny
PLAIN_LOW, PLAIN_HIGH = 2.0 ** -56, 2.0 ** 56


@triton.jit
def _expm1_neg(x):
    """expm1 for x <= 0 (Kahan): accurate near 0 without libdevice (interpreter-compatible)."""
    u = tl.exp(x)
    um1 = u - 1.0
    safe = tl.where((u == 1.0) | (um1 == -1.0), 1.0, tl.log(u))
    r = um1 * x / safe
    r = tl.where(u == 1.0, x, r)
    return tl.where(um1 == -1.0, -1.0, r)


@triton.jit
def _sigmoid(x):
    return 1.0 / (1.0 + tl.exp(-x))


@triton.jit
def _pow2(e):
    """Exact FP32 2**e for integer e in [-126, 127]."""
    return ((e + 127).to(tl.int32) << 23).to(tl.float32, bitcast=True)


@triton.jit
def _frexp_exponent(peak):
    """torch.frexp(peak).exponent for peak >= 0 (0 for zero, inf and nan)."""
    bits = peak.to(tl.int32, bitcast=True)
    e_biased = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    sub = ((mant.to(tl.float32).to(tl.int32, bitcast=True) >> 23) & 0xFF) - 275
    e = tl.where(e_biased == 0, tl.where(mant == 0, 0, sub), e_biased - 126)
    return tl.where(e_biased == 255, 0, e)


@triton.jit
def _row_norm(x, ORDER: tl.constexpr):
    if ORDER == 1:
        return tl.sum(tl.sum(tl.abs(x), axis=1), axis=0)
    return tl.sqrt(tl.sum(tl.sum(x * x, axis=1), axis=0))


@triton.jit
def _scaled(x, peak, ORDER: tl.constexpr):
    e = _frexp_exponent(peak)
    half = e >> 1                                   # floor(e / 2)
    s = (x * _pow2(-half)) * _pow2(half - e)
    return _row_norm(s, ORDER), e


@triton.jit
def _min1(x):
    """clamp_max(x, 1) with NaN propagation (torch semantics)."""
    return tl.where(x != x, x, tl.minimum(x, 1.0))


@triton.jit
def _in_range(peak, low, high):
    return (peak == 0.0) | ((peak >= low) & (peak <= high))


@triton.jit
def asag_anchored_kernel(
    img, s_ib, s_ih, s_it, s_id, lse_i, l_ib, l_ih, l_it,
    txt, s_tb, s_th, s_tt, s_td, lse_t, l_tb, l_th, l_tt,
    parts, s_pk, s_pb, s_ph, s_pt, s_pd, lse_p, l_pk, l_pb, l_ph, l_pt, part_em1,
    lse_r, l_rk, l_rb, l_rh, l_rt, ref_comp, ref_coef,
    out, s_ob, s_ot, s_of, out_row0,
    tokens, heads, log_gain, limit, plain_low, plain_high, tiny,
    HEAD_DIM: tl.constexpr, HEADS_P2: tl.constexpr, N_PARTS: tl.constexpr, POLICY: tl.constexpr,
    N_REFS: tl.constexpr, ORDER: tl.constexpr, HAS_GAIN: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // tokens
    t = pid % tokens
    h = tl.arange(0, HEADS_P2)
    d = tl.arange(0, HEAD_DIM)
    hm = h < heads
    m2 = hm[:, None] & (d[None, :] < HEAD_DIM)
    i_val = tl.load(img + b * s_ib + h[:, None] * s_ih + t * s_it + d[None, :] * s_id, mask=m2, other=0.0).to(tl.float32)
    li = tl.load(lse_i + b * l_ib + h * l_ih + t * l_it, mask=hm, other=0.0)
    txt_v = tl.load(txt + b * s_tb + h[:, None] * s_th + t * s_tt + d[None, :] * s_td, mask=m2, other=0.0).to(tl.float32)
    lt = tl.load(lse_t + b * l_tb + h * l_th + t * l_tt, mask=hm, other=0.0)
    ls = lt
    if N_PARTS > 0:
        # selective_partition: acc = T + sum_u (exp(L_u - L_T) (g_u - 1)) H_u ; S = 1 + sum w ; T' = acc / S
        acc = txt_v
        scale = tl.zeros([HEADS_P2], dtype=tl.float32)
        for u in tl.static_range(N_PARTS):
            em1 = tl.load(part_em1 + u)
            lu = tl.load(lse_p + u * l_pk + b * l_pb + h * l_ph + t * l_pt, mask=hm, other=0.0)
            w = tl.exp(lu - lt) * em1
            hu = tl.load(parts + u * s_pk + b * s_pb + h[:, None] * s_ph + t * s_pt + d[None, :] * s_pd,
                         mask=m2, other=0.0).to(tl.float32)
            acc = acc + hu * w[:, None]
            scale = scale + w
        txt_v = acc / (scale + 1.0)[:, None]
        if POLICY == 0:  # coupled: L_T + log1p(S - 1)
            ls = lt + tl.log(1.0 + scale)  # prototype; production: libdevice.log1p
    # text mass and anchored competition coefficient
    a = ls - li
    if HAS_GAIN:
        a = a + log_gain
    mass = _sigmoid(a)
    direction = txt_v - i_val
    base = i_val + mass[:, None] * direction
    corr = tl.zeros([HEADS_P2, HEAD_DIM], dtype=tl.float32)
    for r in tl.static_range(N_REFS):
        lr = tl.load(lse_r + r * l_rk + b * l_rb + h * l_rh + t * l_rt, mask=hm, other=0.0)
        bb = lr - li
        if HAS_GAIN:
            bb = bb + log_gain
        delta = ls - lr
        sgn = tl.where(delta > 0, 1.0, tl.where(delta < 0, -1.0, 0.0))
        diff = _sigmoid(tl.maximum(a, bb)) * _sigmoid(-tl.minimum(a, bb)) * (-_expm1_neg(-tl.abs(delta))) * sgn
        diff = tl.where(hm, diff, 0.0)
        comp = tl.load(ref_comp + r)
        coef = tl.load(ref_coef + r)
        corr = corr + ((direction * diff[:, None]) * comp) * coef
    base = tl.where(m2, base, 0.0)
    corr = tl.where(m2, corr, 0.0)
    # _bound_factor(base, corr, ORDER, limit)
    plain_limit = _row_norm(base, ORDER) * limit
    plain_size = _row_norm(corr, ORDER)
    plain = tl.where(plain_size > 0.0, plain_limit / tl.maximum(plain_size, tiny), 1.0)
    plain = _min1(plain)
    base_peak = tl.max(tl.max(tl.abs(base), axis=1), axis=0)
    size_peak = tl.max(tl.max(tl.abs(corr), axis=1), axis=0)
    base_norm, base_exp = _scaled(base, base_peak, ORDER)
    size, size_exp = _scaled(corr, size_peak, ORDER)
    use_plain = _in_range(base_peak, plain_low, plain_high) & _in_range(size_peak, plain_low, plain_high)
    ratio = (base_norm * limit) / tl.maximum(size, tiny)
    gap = tl.minimum(tl.maximum(base_exp - size_exp, -160), 160)
    half = gap >> 1
    ratio = (ratio * _pow2(half)) * _pow2(gap - half)
    scaled = _min1(tl.where(size > 0.0, ratio, 1.0))
    factor = tl.where(use_plain, plain, scaled)
    result = corr * factor + base
    o = out + b * s_ob + (out_row0 + t) * s_ot + (h[:, None] * HEAD_DIM + d[None, :]) * s_of
    tl.store(o, result.to(out.dtype.element_ty), mask=m2)


POLICIES = {"coupled": 0, "preserve_text_mass": 1}


def _stack(xs, like_shape, dtype, device):
    if xs:
        return torch.stack(list(xs))
    return torch.zeros((1,) + tuple(like_shape), dtype=dtype, device=device)


def asag_anchored(image, lse_image, text, lse_text, references, out, out_row0, log_gain, limit, order,
                  parts=(), policy="preserve_text_mass"):
    """Write the guided image rows into ``out[:, out_row0:out_row0 + tokens]``.

    image, text: (B, H, L, D) any strides (last dim free); lse_*: (B, H, L) FP32.
    references: [(lse_ref (B, H, L), competition, coef), ...] (anchored, competition-only).
    parts: [(H_u (B, H, L, D), L_u (B, H, L), log_gain_u), ...] selective token partitions.
    out: (B, total, H * D).
    """
    bsz, heads, tokens, head_dim = image.shape
    dev = image.device
    p_out = _stack([p[0] for p in parts], image.shape, image.dtype, dev)
    p_lse = _stack([p[1] for p in parts], lse_image.shape, torch.float32, dev)
    em1 = torch.tensor([math.expm1(p[2]) for p in parts] or [0.0], dtype=torch.float32, device=dev)
    r_lse = _stack([r[0] for r in references], lse_image.shape, torch.float32, dev)
    comp = torch.tensor([float(r[1]) for r in references] or [0.0], dtype=torch.float32, device=dev)
    coef = torch.tensor([float(r[2]) for r in references] or [0.0], dtype=torch.float32, device=dev)
    grid = (bsz * tokens,)
    asag_anchored_kernel[grid](
        image, *image.stride(), lse_image, *lse_image.stride(),
        text, *text.stride(), lse_text, *lse_text.stride(),
        p_out, *p_out.stride(), p_lse, *p_lse.stride(), em1,
        r_lse, *r_lse.stride(), comp, coef,
        out, *out.stride(), out_row0,
        tokens, heads, float(log_gain), float(limit), PLAIN_LOW, PLAIN_HIGH, _TINY,
        HEAD_DIM=head_dim, HEADS_P2=triton.next_power_of_2(heads), N_PARTS=len(parts),
        POLICY=POLICIES[policy], N_REFS=len(references), ORDER=order, HAS_GAIN=bool(log_gain),
    )
    return out
