"""Inference-only Krea 2 ASAG kernels. Imported lazily after explicit opt-in.

Stats address [B,H,T] LSE views independently, including sliced queries.
The write kernel reduces one whole token across H*D and never spills a
reconstructed FP32 text partition, baseline or contrast to global tensors.
"""
import logging
import math
from functools import lru_cache

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _pow2(e):
    return ((e + 127) << 23).to(tl.float32, bitcast=True)


@triton.jit
def _scale_exponent(peak):
    # frexp exponent, including subnormal peaks. A zero row has exponent 0.
    small = peak < 1.1754943508222875e-38
    normal = tl.where(small, peak * 18446744073709551616.0, peak)
    e = (normal.to(tl.int32, bitcast=True) >> 23) - 126 - tl.where(small, 64, 0)
    return tl.where(peak > 0, e, 0)


@triton.jit
def _ordinary(peak):
    return (peak == 0) | ((peak >= 1.3877787807814457e-17) & (peak <= 72057594037927936.0))


@triton.jit
def _magnitude(x, e, ORDER: tl.constexpr):
    half = e >> 1
    y = (x * _pow2(-half)) * _pow2(half - e)
    if ORDER == 1:
        return tl.sum(tl.abs(y), 0)
    else:
        return tl.sqrt_rn(tl.sum(y * y, 0))


@triton.jit
def _bound(b, c, limit, ORDER: tl.constexpr):
    bp, cp = tl.max(tl.abs(b), 0), tl.max(tl.abs(c), 0)
    # Use the same joint gate and exponent-gap clamp as the reference.
    plain = _ordinary(bp) & _ordinary(cp)
    be = tl.where(plain, 0, _scale_exponent(bp))
    ce = tl.where(plain, 0, _scale_exponent(cp))
    bn = _magnitude(b, be, ORDER)
    cn = _magnitude(c, ce, ORDER)
    ratio = tl.div_rn(bn * limit, tl.where(cn > 0, cn, 1.0))
    gap = tl.maximum(-160, tl.minimum(160, be - ce))
    half = gap >> 1
    ratio = (ratio * _pow2(half)) * _pow2(gap - half)
    factor = tl.where(cn > 0, tl.where(ratio > 1., 1., ratio), 1.)
    return b + c * factor


@triton.jit
def _bound_rows(B, C, Out, limit, WIDTH: tl.constexpr, BLOCK: tl.constexpr, ORDER: tl.constexpr):
    col = tl.arange(0, BLOCK)
    off = tl.program_id(0).to(tl.int64) * WIDTH + col
    b = tl.load(B + off, col < WIDTH, 0.)
    c = tl.load(C + off, col < WIDTH, 0.)
    tl.store(Out + off, _bound(b, c, limit, ORDER), col < WIDTH)


@triton.jit
def _read(x, stride, b, h, t, mask):
    return tl.load(x + b * stride[0] + h * stride[1] + t * stride[2], mask, 0.).to(tl.float32)


@triton.jit
def _sigmoid(x):
    return tl.div_rn(tl.full(x.shape, 1., tl.float32), 1.0 + libdevice.exp(-x))


@triton.jit
def _stats(LI, LR, L, si, sr, strides, gains, S, offset, H, N, T,
           COUNT: tl.constexpr, MODE: tl.constexpr, COUPLED: tl.constexpr, BLOCK: tl.constexpr):
    # S planes: mass, stable mass difference, then up to three mixture
    # coefficients. For rewrite the first coefficient is the denominator.
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = idx < N
    b, h, t = idx // (H * T), (idx // T) % H, idx % T
    li = _read(LI, si, b, h, t, valid)
    lr = _read(LR, sr, b, h, t, valid)
    lt = _read(L[0], strides[0], b, h, t, valid)
    if MODE == 1:
        scale = tl.full((BLOCK,), 0., tl.float32)
        for j in tl.static_range(1, COUNT):
            lu = _read(L[j], strides[j], b, h, t, valid)
            w = libdevice.exp(lu - lt) * gains[j]
            tl.store(S + (2 + j) * N + idx, w, valid)
            scale += w
        tl.store(S + 2 * N + idx, 1. + scale, valid)
        if COUPLED:
            lt += libdevice.log1p(scale)
    elif MODE == 2:
        # Nonnegative mixtures even with severe attenuation. Include the
        # complement only if present. No subtraction of nearly equal masses.
        native_max = lt
        shifted_max = lt + gains[0]
        for j in tl.static_range(1, COUNT):
            lu = _read(L[j], strides[j], b, h, t, valid)
            native_max = tl.maximum(native_max, lu)
            shifted_max = tl.maximum(shifted_max, lu + gains[j])
        native_sum = tl.full((BLOCK,), 0., tl.float32)
        shifted_sum = tl.full((BLOCK,), 0., tl.float32)
        for j in tl.static_range(COUNT):
            lu = _read(L[j], strides[j], b, h, t, valid)
            native_sum += libdevice.exp(lu - native_max)
            shifted_sum += libdevice.exp((lu + gains[j]) - shifted_max)
        new_lse = shifted_max + libdevice.log(shifted_sum)
        if COUPLED:
            lt = new_lse
        else:
            lt = native_max + libdevice.log(native_sum)
        for j in tl.static_range(COUNT):
            lu = _read(L[j], strides[j], b, h, t, valid)
            tl.store(S + (2 + j) * N + idx, libdevice.exp((lu + gains[j]) - new_lse), valid)

    a, r = (lt - li) + offset, (lr - li) + offset
    delta = lt - lr
    diff = _sigmoid(tl.maximum(a, r)) * _sigmoid(-tl.minimum(a, r))
    diff *= -libdevice.expm1(-tl.abs(delta))
    diff *= tl.where(delta > 0, 1., tl.where(delta < 0, -1., 0.))
    tl.store(S + idx, _sigmoid(a), valid)
    tl.store(S + N + idx, diff, valid)


@triton.jit
def _write(I, X, S, Y, si, strides, sy, competition, coef, limit, T, N,
           H: tl.constexpr, D: tl.constexpr, COUNT: tl.constexpr, MODE: tl.constexpr,
           ORDER: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    b, t = row // T, row % T
    col = tl.arange(0, BLOCK)
    h, d = col // D, col % D
    live = col < H * D
    z = (b * H + h) * T + t
    image = tl.load(
        I + b * si[0] + h * si[1] + t * si[2] + d, live, 0.).to(tl.float32)
    mix = tl.full((BLOCK,), 0., tl.float32)
    for j in tl.static_range(COUNT):
        st = strides[j]
        val = tl.load(X[j] + b * st[0] + h * st[1] + t * st[2] + d, live, 0.).to(tl.float32)
        if j == 0 and MODE != 2:
            mix = val
        else:
            weight = tl.load(S + (2 + j) * N + z, live, 0.)
            mix = tl.fma(val, weight, mix)
    if MODE == 1:
        mix = tl.div_rn(mix, tl.load(S + 2 * N + z, live, 1.))
    p = tl.load(S + z, live, 0.)
    diff = tl.load(S + N + z, live, 0.)
    direction = mix - image
    base = tl.fma(direction, p, image)
    correction = ((direction * diff) * competition) * coef
    out = _bound(base, correction, limit, ORDER)
    tl.store(Y + b * sy[0] + t * sy[1] + col, out, live)


def bound(base, correction, order, limit):
    width = base.shape[-1]
    result = torch.empty_like(base)
    _bound_rows[(base.numel() // width,)](
        base, correction, result, float(limit), width, triton.next_power_of_2(width), order,
        num_warps=8, enable_fp_fusion=False, enable_reflect_ftz=False)
    return result


def launch(image, li, lr, entries, out, mode, coupled, offset, competition, coef, order, limit):
    b, h, t, d = image.shape
    n = b * h * t
    x, logs, gains = zip(*entries)
    if mode == 1:
        gains = tuple(math.expm1(g) for g in gains)
    gains = tuple(float(g) for g in gains)
    stats = torch.empty((2 + (len(x) if mode else 0), n), device=image.device, dtype=torch.float32)
    opts = dict(enable_fp_fusion=False, enable_reflect_ftz=False)
    _stats[(triton.cdiv(n, 256),)](
        li, lr, logs, li.stride(), lr.stride(), tuple(l.stride() for l in logs),
        gains, stats, float(offset), h, n, t, len(x), mode, coupled, 256, **opts)
    _write[(b * t,)](
        image, x, stats, out, image.stride()[:3], tuple(v.stride()[:3] for v in x), out.stride()[:2],
        float(competition), float(coef), float(limit), t, n, h, d, len(x), mode, order,
        triton.next_power_of_2(h * d), num_warps=8, **opts)


def supported():
    import os
    # Tuple arguments and IEEE division/sqrt are required. The interpreter
    # is only for direct operator tests, never a CUDA fallback.
    return (tuple(map(int, triton.__version__.split(".")[:2])) >= (3, 6)
            and os.environ.get("TRITON_INTERPRET") != "1")


@lru_cache(maxsize=32)
def _dispatch_note(message):
    logging.info("ASAG Triton: %s", message)


def _tensor_metadata(x):
    return f"shape={tuple(x.shape)} stride={x.stride()} dtype={x.dtype} device={x.device}"


def try_bound(base, correction, order, limit):
    if (base.dtype != torch.float32 or correction.dtype != torch.float32
            or base.device != correction.device or base.shape != correction.shape
            or not base.is_contiguous() or not correction.is_contiguous()
            or not base.numel() or not 16 <= base.shape[-1] <= 8192
            or base.numel() // base.shape[-1] >= 2**31):
        _dispatch_note("standalone bound ineligible: unsupported shape, dtype, device or layout")
        return None
    try:
        with torch.cuda.device(base.device):
            result = bound(base, correction, order, limit)
        _dispatch_note("standalone bound dispatched")
        return result
    except triton.errors.TritonError as exc:
        _warn(str(exc))
        return None


def try_span(image, li, lr, text, lt, complement, parts, out, start, end, stable,
             policy, offset, competition, coef, spec):
    image = image[:, :, start:end]
    li, lr = li[:, :, start:end], lr[:, :, start:end]
    entries = []
    if not stable:
        entries.append((text[:, :, start:end], lt[:, :, start:end], 0.))
    elif complement is not None:
        entries.append((complement[0][:, :, start:end], complement[1][:, :, start:end], 0.))
    entries.extend(parts)
    b, h, t, d = image.shape
    if (not 1 <= len(entries) <= 3 or not 16 <= h*d <= 8192 or not t or b*h*t >= 2**28
            or out.shape != (b, t, h*d) or out.device != image.device or out.stride(-1) != 1
            or out.dtype not in (torch.float32, torch.float16, torch.bfloat16)):
        _dispatch_note(f"full span ineligible: entries={len(entries)} "
                       f"image({_tensor_metadata(image)}) out({_tensor_metadata(out)})")
        return False
    labels = [*(f"text[{j}]" for j in range(len(entries))), "image", "reference_lse"]
    for label, (x, l, _) in zip(labels, [*entries, (image, li, 0.), (image, lr, 0.)]):
        if (x.shape != image.shape or x.device != image.device or x.stride(-1) != 1
                or x.dtype not in (torch.float32, torch.float16, torch.bfloat16)
                or l.shape != image.shape[:3] or l.dtype != torch.float32 or l.device != image.device):
            _dispatch_note(f"full span ineligible: {label} "
                           f"value({_tensor_metadata(x)}) lse({_tensor_metadata(l)}) "
                           f"expected image({_tensor_metadata(image)})")
            return False
    mode = 2 if stable else int(bool(parts))
    order = 1 if spec.normalization == "correction_l1" else 2
    try:
        with torch.cuda.device(image.device):
            launch(image, li, lr, entries, out, mode, policy == "coupled", offset,
                   competition, coef, order, spec.limit)
    except triton.errors.TritonError as exc:
        _warn(str(exc))
        return False
    return True


def _warn(message):
    import warnings
    warnings.warn(f"ASAG Triton dispatch failed, using eager arithmetic: {message}", RuntimeWarning)
