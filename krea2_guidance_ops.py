"""Numerical building blocks shared by Krea 2 NAG and ASAG.

Everything here is independent of ComfyUI so it can be tested directly:

* FP32 sigma-boundary representation shared by every sigma window.
* Block-range and sigma-schedule parsing.
* Exact partitioned attention: attention over a key set that is split into
  disjoint partitions is recovered from per-partition outputs and their
  natural-log log-sum-exp (LSE) statistics. The same statistics give the
  exact text attention probability mass and its odds rebalancing.
* Per-token correction operators: correction-only L1/L2 bounding, the legacy
  NAG bound, and parallel/orthogonal projection of the correction.

Conventions. Attention partitions use the (batch, heads, tokens, head_dim)
layout. Per-token operators work on (..., tokens, features) where
``features = heads * head_dim``; every norm and inner product reduces over
the feature axis only, so every token of every batch row is independent.
Arithmetic is FP32 in bounded token chunks.
"""
from __future__ import annotations

import contextlib
from functools import lru_cache
import importlib
import inspect
import logging
import os
import math
import struct
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import torch

# FP32 elements per temporary. A handful of temporaries exist at once.
CHUNK_ELEMENTS = 1 << 24
_TINY = torch.finfo(torch.float32).tiny


# ---------------------------------------------------------------------------
# Sigma representation
# ---------------------------------------------------------------------------
def f32(value: float) -> float:
    """``value`` rounded to the nearest IEEE single-precision number.

    Krea 2 receives the denoiser sigma of every evaluation as an FP32 tensor
    and NAG/ASAG read it in FP32. Configured window boundaries are stored as
    Python floats (FP64), so a boundary such as 0.5000000000000001 (the
    nearest FP64 neighbour of 0.5, produced by widget arithmetic) would
    compare as greater than an evaluated FP32 sigma of exactly 0.5. Rounding
    the boundaries to FP32 compares both sides in the representation that is
    actually evaluated. It moves a boundary by at most half an FP32 unit in
    the last place (about 3e-8 near 0.5) and never widens a window beyond
    that, so meaningful narrow windows are preserved.
    """
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def sigma_values(sigmas: torch.Tensor) -> list:
    """Per-row FP32 sigma values of one evaluation (one host transfer)."""
    return [float(v) for v in sigmas.detach().reshape(-1).float().cpu().tolist()]


# ---------------------------------------------------------------------------
# Block selection
# ---------------------------------------------------------------------------
DEPTH_NAMES = ("early", "middle", "late")
# Largest accepted block multiplier. Composed coefficients (strength x block x
# stage) are bounded separately by krea2_asag.
MAX_BLOCK_MULTIPLIER = 10.0


def depth_ranges(blocks: int) -> dict:
    """Zero-based half-open thirds of the native block stack, by depth only.

    ``early`` is [0, ceil(n/3)), ``middle`` [ceil(n/3), ceil(2n/3)) and
    ``late`` the rest. For the 28-block Krea 2 DiT: 0-9, 10-18, 19-27. These
    names describe depth; they assert no functional role for any block.
    """
    if blocks < 1:
        raise ValueError("a model needs at least one block")
    a = -(-blocks // 3)
    b = -(-2 * blocks // 3)
    return {"early": (0, a), "middle": (a, b), "late": (b, blocks), "all": (0, blocks)}


def parse_block_spec(spec: str, blocks: Optional[int] = None):
    """Parse a block selection into per-block strength multipliers.

    Grammar (whitespace ignored, items separated by commas)::

        item  := range [":" multiplier]
        range := "all" | "early" | "middle" | "late" | N | N "-" M

    Indices are zero-based native ``block_index`` values (the convention of
    ComfyUI's Krea 2 model and of ModeExplorer); ``N-M`` is inclusive.
    Unlisted blocks get multiplier 0 (no correction). Overlapping items are
    rejected so that every block's multiplier is stated exactly once.

    With ``blocks`` None only the syntax is validated and the parsed items are
    returned; with a block count the per-block multiplier tuple is returned.
    """
    if not isinstance(spec, str):
        raise ValueError("block selection must be a string")
    text = "".join(spec.split()).lower()
    if not text:
        raise ValueError("block selection is empty; use 'all'")
    items = []
    for raw in text.split(","):
        if not raw:
            raise ValueError(f"block selection {spec!r} has an empty item")
        part, _, mult = raw.partition(":")
        multiplier = 1.0
        if _:
            try:
                multiplier = float(mult)
            except ValueError:
                raise ValueError(f"block multiplier {mult!r} is not a number") from None
            if not math.isfinite(multiplier) or not 0.0 <= multiplier <= MAX_BLOCK_MULTIPLIER:
                raise ValueError(
                    f"block multiplier {mult!r} in item {raw!r} must be within [0, {MAX_BLOCK_MULTIPLIER:g}]"
                )
        if part in ("all",) + DEPTH_NAMES:
            items.append((part, None, multiplier))
            continue
        lo, dash, hi = part.partition("-")
        try:
            start = int(lo)
            stop = int(hi) if dash else start
        except ValueError:
            raise ValueError(
                f"block selection item {raw!r} is not all/early/middle/late, N or N-M"
            ) from None
        if start < 0 or stop < start:
            raise ValueError(f"block range {part!r} must satisfy 0 <= N <= M")
        items.append(("range", (start, stop + 1), multiplier))
    if blocks is None:
        return tuple(items)
    ranges = depth_ranges(blocks)
    weights = [None] * blocks
    for kind, bounds, multiplier in items:
        lo, hi = ranges[kind] if kind != "range" else bounds
        if hi > blocks:
            raise ValueError(f"block selection {spec!r} names block {hi - 1}; the model has blocks 0-{blocks - 1}")
        for index in range(lo, hi):
            if weights[index] is not None:
                raise ValueError(f"block selection {spec!r} lists block {index} more than once")
            weights[index] = multiplier
    return tuple(0.0 if w is None else w for w in weights)


# ---------------------------------------------------------------------------
# Sigma schedules
# ---------------------------------------------------------------------------
SIGMA_SCHEDULES = ("constant", "linear_decay", "linear_rise", "smooth_decay", "smooth_rise")


def sigma_weight(schedule: str, sigma: float, start: float, end: float) -> float:
    """Strength multiplier of an evaluation at FP32 ``sigma`` in [end, start].

    ``u = (sigma - end) / (start - end)`` is 1 at the window's high-noise
    edge and 0 at its low-noise edge. ``*_decay`` schedules are strongest at
    high noise (weight u), ``*_rise`` at low noise (1 - u); ``smooth_*`` use
    the smoothstep ``3u^2 - 2u^3``. A one-point window (``start == end``,
    for example FP64 boundaries that round to the same FP32 value) has
    weight 1 for every schedule: it contains a single sigma, so there is no
    shape to apply. The caller checks window membership.
    """
    if schedule not in SIGMA_SCHEDULES:
        raise ValueError(f"unknown sigma schedule {schedule!r}")
    span = start - end
    if schedule == "constant" or span <= 0.0:
        return 1.0
    u = min(1.0, max(0.0, (sigma - end) / span))
    if schedule.startswith("smooth"):
        u = u * u * (3.0 - 2.0 * u)
    return u if schedule.endswith("decay") else 1.0 - u


# ---------------------------------------------------------------------------
# Attention with log-sum-exp statistics
# ---------------------------------------------------------------------------
def attention_lse_math(q, k, v, scale=None, chunk_elements: int = CHUNK_ELEMENTS):
    """Exact reference attention returning ``(output, lse)``.

    ``lse[b, h, i] = log(sum_j exp(scale * <q_i, k_j>))`` in natural log.
    Logits are materialized one query chunk at a time in FP32 (memory is
    ``chunk x keys x heads``). Intended for tests and for devices without a
    fused LSE kernel; production CUDA uses PyTorch's fused kernels.
    """
    scale = q.shape[-1] ** -0.5 if scale is None else float(scale)
    b, h, lq, d = q.shape
    lk = k.shape[2]
    out = torch.empty(b, h, lq, v.shape[-1], dtype=q.dtype, device=q.device)
    lse = torch.empty(b, h, lq, dtype=torch.float32, device=q.device)
    step = max(1, chunk_elements // max(1, b * h * lk))
    kf, vf = k.float(), v.float()
    for s in range(0, lq, step):
        e = min(lq, s + step)
        logits = torch.matmul(q[:, :, s:e].float(), kf.transpose(-1, -2)).mul_(scale)
        chunk_lse = torch.logsumexp(logits, dim=-1)
        probs = logits.sub_(chunk_lse.unsqueeze(-1)).exp_()
        out[:, :, s:e] = torch.matmul(probs, vf).to(out.dtype)
        lse[:, :, s:e] = chunk_lse
        del logits, probs
    return out, lse


def _flash_cpu(q, k, v, scale):
    res = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu(q, k, v, 0.0, False, scale=scale)
    return res[0], res[1]


def _flash_cuda(q, k, v, scale):
    res = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, 0.0, False, False, scale=scale)
    return res[0], res[1]


def _efficient_cuda(q, k, v, scale):
    res = torch.ops.aten._scaled_dot_product_efficient_attention(q, k, v, None, True, 0.0, False, scale=scale)
    # Memory-efficient attention pads the LSE token axis to a multiple of 32.
    return res[0], res[1][..., :q.shape[2]]


@dataclass(frozen=True)
class LSEKernel:
    name: str
    function: Callable


_KERNEL_CACHE: dict = {}


def _kernel_candidates(device: torch.device, dtype: torch.dtype):
    if device.type == "cuda":
        out = []
        if dtype in (torch.float16, torch.bfloat16):
            out.append(LSEKernel("pytorch_flash", _flash_cuda))
        out.append(LSEKernel("pytorch_memory_efficient", _efficient_cuda))
        return out
    if device.type == "cpu":
        return [LSEKernel("pytorch_flash_cpu", _flash_cpu)]
    return []


def check_lse_result(out, lse, q, k, v) -> Optional[str]:
    """Structural contract of a fused LSE kernel result, or why it fails.

    Checks the exact output shape ``(B, H, Lq, Dv)``, the exact LSE shape
    ``(B, H, Lq)`` (a broadcastable or padded shape is rejected), the device,
    and the dtypes (output in the input dtype, LSE in FP32 or FP64). Values
    are not inspected, so this needs no device synchronization.
    """
    expected_out = (q.shape[0], q.shape[1], q.shape[2], v.shape[-1])
    expected_lse = (q.shape[0], q.shape[1], q.shape[2])
    if not torch.is_tensor(out) or tuple(out.shape) != expected_out:
        return f"output shape {tuple(getattr(out, 'shape', ()))} != {expected_out}"
    if not torch.is_tensor(lse) or tuple(lse.shape) != expected_lse:
        return f"LSE shape {tuple(getattr(lse, 'shape', ()))} != {expected_lse}"
    if out.device != q.device or lse.device != q.device:
        return f"result on {out.device}/{lse.device}, inputs on {q.device}"
    if out.dtype != q.dtype:
        return f"output dtype {out.dtype} != input dtype {q.dtype}"
    if lse.dtype not in (torch.float32, torch.float64):
        return f"LSE dtype {lse.dtype} is not FP32/FP64"
    return None


def _probe_cases(device, dtype, head_dim: int):
    """Tiny qualification problems: (q, k, v) in (B, H, L, D) layout.

    1. Contiguous tensors with unequal query and key lengths.
    2. Token-axis slices of a (B, L, H, D) tensor viewed as (B, H, L, D), the
       non-contiguous layout of the native Krea 2 attention inputs, with an
       offset start (as for the image or text partition of a joint sequence).
    3. A single query against several keys.
    """
    g = torch.Generator(device="cpu").manual_seed(1234)

    def rand(*shape):
        return torch.randn(*shape, generator=g).to(device=device, dtype=dtype)

    yield rand(1, 2, 5, head_dim), rand(1, 2, 7, head_dim), rand(1, 2, 7, head_dim)
    joint_q, joint_k, joint_v = (rand(2, 13, 3, head_dim).permute(0, 2, 1, 3) for _ in range(3))
    yield joint_q[:, :, 4:11], joint_k[:, :, 1:13], joint_v[:, :, 1:13]
    yield rand(1, 2, 1, head_dim), rand(1, 2, 3, head_dim), rand(1, 2, 3, head_dim)


def _self_check(kernel: LSEKernel, device, dtype, head_dim: int) -> Optional[str]:
    """Qualify a fused kernel's output and LSE convention on this device.

    Runs once per (kernel, device, dtype, head_dim) on tiny problems
    (``_probe_cases``) against the FP64 definition. Rejects any structural
    mismatch (``check_lse_result``), any non-finite output or LSE value, and
    any numerical disagreement; comparisons cannot treat NaN as agreement. A
    passing probe establishes the tested conventions and capability only, not
    support, speed or memory use at production sequence lengths.
    """
    tol = 4e-3 if dtype == torch.float32 else 1.2e-1
    for case, (q, k, v) in enumerate(_probe_cases(device, dtype, head_dim)):
        scale = head_dim ** -0.5
        try:
            out, lse = kernel.function(q, k, v, scale)
        except Exception as exc:  # unsupported on this build/device
            return f"{type(exc).__name__}: {exc}"
        problem = check_lse_result(out, lse, q, k, v)
        if problem is not None:
            return f"probe {case}: {problem}"
        out64, lse64 = out.detach().double().cpu(), lse.detach().double().cpu()
        if not bool(torch.isfinite(out64).all()):
            return f"probe {case}: non-finite attention output"
        if not bool(torch.isfinite(lse64).all()):
            return f"probe {case}: non-finite LSE"
        logits = torch.matmul(q.double().cpu(), k.double().cpu().transpose(-1, -2)) * scale
        ref_lse = torch.logsumexp(logits, dim=-1)
        ref_out = torch.matmul(torch.softmax(logits, dim=-1), v.double().cpu())
        lse_error = float((lse64 - ref_lse).abs().max())
        out_error = float((out64 - ref_out).abs().max())
        # Both errors are finite here; ``not <=`` also rejects any NaN.
        if not lse_error <= tol:
            return f"probe {case}: LSE convention mismatch (max error {lse_error:.3g})"
        if not out_error <= tol:
            return f"probe {case}: attention output mismatch (max error {out_error:.3g})"
    return None


def lse_kernel(device: torch.device, dtype: torch.dtype, head_dim: int):
    """Return ``(kernel, failures)``: the first qualified fused LSE kernel.

    Qualification (``_self_check``) runs at the first request for a
    (device, dtype, head_dim) and is cached for the process.
    """
    key = (device.type, device.index, dtype, head_dim)
    cached = _KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    failures = []
    found = None
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        failures.append(f"unsupported dtype {dtype}")
    else:
        for kernel in _kernel_candidates(device, dtype):
            problem = _self_check(kernel, device, dtype, head_dim)
            if problem is None:
                found = kernel
                break
            failures.append(f"{kernel.name}: {problem}")
    result = (found, tuple(failures))
    _KERNEL_CACHE[key] = result
    return result


def attention_lse(kernel: LSEKernel, q, k, v, scale=None):
    """Attention ``(output, lse)`` with a qualified kernel; (B, H, L, D) layout.

    The structural contract is checked on every call (shapes, device and
    dtypes only; no synchronization). Values are not inspected here.
    """
    if q.shape[1] != k.shape[1] or k.shape[1] != v.shape[1]:
        raise ValueError("partitioned attention expects expanded (non-grouped) heads")
    scale = q.shape[-1] ** -0.5 if scale is None else float(scale)
    out, lse = kernel.function(q, k, v, scale)
    problem = check_lse_result(out, lse, q, k, v)
    if problem is not None:
        raise RuntimeError(f"Krea 2 ASAG partition kernel {kernel.name} broke its contract: {problem}")
    if lse.dtype != torch.float32:
        lse = lse.float()
    return out, lse


# ---------------------------------------------------------------------------
# Quantized image-key partition: Comfy Kitchen INT8 attention with LSE
# ---------------------------------------------------------------------------
# Qualification contract of a quantized partition kernel. It is separate from
# the exact-kernel probe (``_self_check``), whose tolerances are unchanged: a
# quantized kernel computes logits from INT8 operands, so its LSE and output
# carry quantization error by design. The bounds cover what partitioned
# guidance consumes: the LSE (cross-partition weights and text masses, max
# absolute error in nats), the output (relative RMS error, the bound Comfy
# Kitchen's own tests use against SDPA), the exact recombination of two
# quantized partitions, and the text mass of two near-equal partitions.
# The deployed hybrid (quantized image keys, exact text keys) is checked
# separately: its competition coefficient p - q must stay within the factor
# exp(+-e) implied by the measured image-LSE error e (with an FP32 slack),
# and its competition term must match FP64 in relative RMS error and in the
# worst per-row cosine on a probe whose text-image feature difference is not
# small. The coefficient bound is analytic; the last two bounds are a
# contract on that probe, not a guarantee for every input: the term's
# error also contains -(p - q) times the image-output error, which is
# unbounded relative to the term where (T + R) / 2 - I is small.
INT8_LSE_TOLERANCE = 0.05
INT8_OUTPUT_NRMSE = 0.03
INT8_MASS_TOLERANCE = 0.02
INT8_COEFFICIENT_SLACK = 1e-4
INT8_COMPETITION_NRMSE = 0.06
INT8_COMPETITION_COSINE = 0.99

_INT8_CACHE: dict = {}


def _kitchen_int8_provider():
    """``(int8_attention, is_available)`` of an LSE-capable Comfy Kitchen, or ``(None, reason)``."""
    try:
        import comfy_kitchen
    except Exception as exc:  # not installed, or a broken build
        return None, f"comfy_kitchen is not importable ({type(exc).__name__}: {exc})"
    function = getattr(comfy_kitchen, "int8_attention", None)
    if function is None:
        return None, "comfy_kitchen has no int8_attention"
    try:
        parameters = inspect.signature(function).parameters
    except (TypeError, ValueError):
        parameters = {}
    if "return_lse" not in parameters:
        return None, ("comfy_kitchen.int8_attention has no return_lse option; this Comfy Kitchen build "
                      "predates INT8 attention log-sum-exp output")
    return (function, getattr(comfy_kitchen, "int8_attention_is_available", None)), None


def _int8_lse_function(function):
    def run(q, k, v, scale):
        return function(q, k, v, scale=scale, return_lse=True)
    return run


def _nrmse(actual: torch.Tensor, expected: torch.Tensor) -> float:
    error = (actual.double() - expected).square().mean().sqrt()
    return float(error / expected.square().mean().sqrt().clamp_min(1e-30))


def _int8_probe_cases(device, dtype, head_dim: int):
    """Named qualification problems ``(name, q, k, v)`` for a quantized kernel.

    Shapes are small but cross the kernel's internal routes: a short strided
    key partition (Krea 2 joint-sequence slices), a long key partition with
    unequal query length, and keys with a large common component (the case in
    which Comfy Kitchen subtracts an anchor key, shifting its raw LSE by tens
    of nats when the shift is not restored).
    """
    g = torch.Generator(device="cpu").manual_seed(4321)

    def rand(*shape):
        return torch.randn(*shape, generator=g)

    joint = rand(2, 400, 3, 2, head_dim).to(device=device, dtype=dtype)
    q, k, v = (joint[:, :, i].transpose(1, 2) for i in range(3))
    yield "strided short keys", q[:, :, 90:], k[:, :, 13:90], v[:, :, 13:90]
    q, k, v = (rand(1, 2, length, head_dim).to(device=device, dtype=dtype) for length in (130, 1100, 1100))
    yield "long keys", q, k, v
    common = rand(1, 2, 1, head_dim)
    common = common * (40.0 / common.square().mean(-1, keepdim=True).sqrt())
    k = (rand(1, 2, 600, head_dim) + common).to(device=device, dtype=dtype)
    yield "large common key component", q, k, v[:, :, :600]


def _reference(q, k, v, scale):
    logits = torch.matmul(q.double().cpu(), k.double().cpu().transpose(-1, -2)) * scale
    return torch.matmul(torch.softmax(logits, dim=-1), v.double().cpu()), torch.logsumexp(logits, dim=-1)


def _run_checked(kernel: LSEKernel, q, k, v, scale):
    out, lse = kernel.function(q, k, v, scale)
    problem = check_lse_result(out, lse, q, k, v)
    if problem is not None:
        raise ValueError(problem)
    out64, lse64 = out.detach().double().cpu(), lse.detach().double().cpu()
    if not bool(torch.isfinite(out64).all()) or not bool(torch.isfinite(lse64).all()):
        raise ValueError("non-finite attention output or LSE")
    return out64, lse64


def _self_check_int8(kernel: LSEKernel, device, dtype, head_dim: int,
                     text_kernel: Optional[LSEKernel] = None) -> Optional[str]:
    """Qualify a quantized LSE kernel against FP64 under the INT8 contract above.

    Every probe must satisfy the structural contract, produce finite values
    and meet the LSE and output bounds. A two-partition probe then splits a
    key set into near-equal halves and requires the LSE-weighted combination
    of the quantized partitions to match FP64 joint attention, and the
    partition mass ``sigmoid(lse_a - lse_b)`` to match FP64. A pass
    establishes these conventions and accuracy on small problems only; it is
    not a production-length, speed or image-quality qualification.
    """
    scale = head_dim ** -0.5
    try:
        for name, q, k, v in _int8_probe_cases(device, dtype, head_dim):
            out, lse = _run_checked(kernel, q, k, v, scale)
            ref_out, ref_lse = _reference(q, k, v, scale)
            lse_error = float((lse - ref_lse).abs().max())
            out_error = _nrmse(out, ref_out)
            if not lse_error <= INT8_LSE_TOLERANCE:
                return f"{name}: LSE error {lse_error:.3g} exceeds {INT8_LSE_TOLERANCE}"
            if not out_error <= INT8_OUTPUT_NRMSE:
                return f"{name}: output relative RMS error {out_error:.3g} exceeds {INT8_OUTPUT_NRMSE}"
        g = torch.Generator(device="cpu").manual_seed(8765)
        q, k, v = (torch.randn(1, 2, n, head_dim, generator=g).to(device=device, dtype=dtype)
                   for n in (130, 700, 700))
        halves = ((0, 350), (350, 700))
        parts = [_run_checked(kernel, q, k[:, :, a:b], v[:, :, a:b], scale) for a, b in halves]
        lses = torch.stack([lse for _, lse in parts])
        total = torch.logsumexp(lses, dim=0)
        merged = sum(out * (lse - total).exp().unsqueeze(-1) for out, lse in parts)
        ref_out, ref_lse = _reference(q, k, v, scale)
        ref_parts = [_reference(q, k[:, :, a:b], v[:, :, a:b], scale)[1] for a, b in halves]
        merge_error = _nrmse(merged, ref_out)
        total_error = float((total - ref_lse).abs().max())
        mass_error = float((torch.sigmoid(lses[0] - lses[1])
                            - torch.sigmoid(ref_parts[0] - ref_parts[1])).abs().max())
        if not merge_error <= INT8_OUTPUT_NRMSE:
            return f"partition recombination: relative RMS error {merge_error:.3g} exceeds {INT8_OUTPUT_NRMSE}"
        if not total_error <= INT8_LSE_TOLERANCE:
            return f"partition recombination: LSE error {total_error:.3g} exceeds {INT8_LSE_TOLERANCE}"
        if not mass_error <= INT8_MASS_TOLERANCE:
            return f"near-equal partition mass error {mass_error:.3g} exceeds {INT8_MASS_TOLERANCE}"
        problem = _check_hybrid_competition(kernel, device, dtype, head_dim, scale, text_kernel)
        if problem is not None:
            return f"hybrid competition: {problem}"
    except Exception as exc:  # unsupported build/device, or a broken contract
        return f"{type(exc).__name__}: {exc}"
    return None


def _hybrid_competition_probe(device, dtype, head_dim: int):
    """``(q, image, text, references)``: ``(k, v)`` pairs of a hybrid probe.

    Text values share an offset so that ``(T + R) / 2 - I`` is not small, and
    text keys are scaled so text masses are substantial. One reference is a
    small perturbation of the text keys (near-equal masses ``p ~ q``), one is
    independent.
    """
    g = torch.Generator(device="cpu").manual_seed(2468)

    def rand(*shape):
        return torch.randn(*shape, generator=g)

    q = rand(1, 2, 256, head_dim)
    image = (rand(1, 2, 700, head_dim), rand(1, 2, 700, head_dim))
    offset = rand(1, 2, 1, head_dim) * 0.5
    text_k = rand(1, 2, 48, head_dim) * 1.5
    text = (text_k, rand(1, 2, 48, head_dim) * 0.5 + offset)
    references = (
        (text_k + rand(1, 2, 48, head_dim) * 1e-3, rand(1, 2, 48, head_dim) * 0.5 + offset),
        (rand(1, 2, 48, head_dim) * 1.5, rand(1, 2, 48, head_dim) * 0.5 + offset),
    )
    cast = lambda t: t.to(device=device, dtype=dtype)  # noqa: E731
    return (cast(q), tuple(map(cast, image)), tuple(map(cast, text)),
            tuple(tuple(map(cast, r)) for r in references))


def _check_hybrid_competition(kernel: LSEKernel, device, dtype, head_dim: int, scale: float,
                              text_kernel: Optional[LSEKernel] = None) -> Optional[str]:
    """Qualify the hybrid using the selected text kernel and device arithmetic.

    Compare against independent FP64 algebra with the same observed text
    partitions and a full-precision image partition. This isolates image
    quantization and correction arithmetic; it does not bound errors in
    text LSEs themselves. The reference-only text path is for CPU fixtures.
    """
    q, (ki, vi), (kt, vt), references = _hybrid_competition_probe(device, dtype, head_dim)
    image, lse_image = _run_checked(kernel, q, ki, vi, scale)
    exact_image, exact_lse_image = _reference(q, ki, vi, scale)
    epsilon = float((lse_image - exact_lse_image).abs().max())
    if not epsilon <= INT8_LSE_TOLERANCE:
        return f"image LSE error {epsilon:.3g} exceeds {INT8_LSE_TOLERANCE}"
    image_error = _nrmse(image, exact_image)
    if not image_error <= INT8_OUTPUT_NRMSE:
        return f"image output relative RMS error {image_error:.3g} exceeds {INT8_OUTPUT_NRMSE}"

    def text_partition(k, v):
        if text_kernel is None:
            out, lse = _reference(q, k, v, scale)
            return out.to(dtype).float(), lse.float()
        out, lse = _run_checked(text_kernel, q, k, v, scale)
        return out.float(), lse.float()

    text, lse_text = text_partition(kt, vt)
    image_dev = image.to(device=device, dtype=torch.float32)
    lse_i = lse_image.to(device=device, dtype=torch.float32)
    text_dev, lse_t = text.to(device), lse_text.to(device)
    for index, (kr, vr) in enumerate(references):
        ref, lse_ref = text_partition(kr, vr)
        ref_dev, lse_r = ref.to(device), lse_ref.to(device)
        difference = text_mass_difference(lse_t, lse_r, lse_i)
        actual = decomposed_contrast(
            image_dev, text_dev, text_mass(lse_t, lse_i).unsqueeze(-1),
            ref_dev, text_mass(lse_r, lse_i).unsqueeze(-1), 0.0, 1.0,
            mass_difference=difference.unsqueeze(-1))
        difference, actual = difference.double().cpu(), actual.double().cpu()
        # Independent oracle: FP64 subtraction is accurate at the scale of
        # this probe. Do not reuse the production coefficient or correction.
        exact_difference = (torch.sigmoid(lse_text.double() - exact_lse_image)
                            - torch.sigmoid(lse_ref.double() - exact_lse_image))
        expected = exact_difference.unsqueeze(-1) * ((text.double() + ref.double()) * 0.5 - exact_image)
        nonzero = exact_difference != 0
        if not bool(nonzero.any()):
            return f"reference {index}: degenerate coefficient probe"
        if not bool((difference[~nonzero] == 0).all()):
            return f"reference {index}: nonzero coefficient at equal masses"
        ratio = difference[nonzero] / exact_difference[nonzero]
        bound = math.exp(epsilon) * (1.0 + INT8_COEFFICIENT_SLACK)
        if not bool((ratio <= bound).all() and (ratio >= 1.0 / bound).all()):
            worst = float((ratio.log().abs()).max()) if bool((ratio > 0).all()) else float("inf")
            return (f"reference {index}: coefficient p - q off by a factor exp({worst:.3g}), beyond "
                    f"exp({epsilon:.3g}) implied by the image LSE error")
        error = _nrmse(actual, expected)
        if not error <= INT8_COMPETITION_NRMSE:
            return f"reference {index}: relative RMS error {error:.3g} exceeds {INT8_COMPETITION_NRMSE}"
        rows = expected.abs().amax(-1) > 0
        if not bool(rows.any()):
            return f"reference {index}: degenerate competition probe"
        # Normalize explicitly: cosine_similarity's default eps would distort
        # the near-equal mass rows, whose vector norms can be very small.
        av, ev = actual[rows], expected[rows]
        an, en = av.norm(dim=-1), ev.norm(dim=-1)
        if not bool((an > 0).all()):
            return f"reference {index}: zero competition vector"
        cosine = float(((av / an.unsqueeze(-1)) * (ev / en.unsqueeze(-1))).sum(-1).min())
        if not cosine >= INT8_COMPETITION_COSINE:
            return f"reference {index}: per-row cosine {cosine:.4g} below {INT8_COMPETITION_COSINE}"
    return None


def int8_lse_kernel(device: torch.device, dtype: torch.dtype, head_dim: int, provider=None,
                    text_kernel: Optional[LSEKernel] = None):
    """Return ``(kernel, failures)``: Comfy Kitchen INT8 attention with LSE, if qualified.

    ``provider`` replaces the Comfy Kitchen lookup (tests); it returns
    ``((int8_attention, is_available), None)`` or ``(None, reason)``. The
    default lookup's qualification (``_self_check_int8``) is cached per
    (device, dtype, head_dim, text kernel) for the process. The selected
    exact text kernel participates in qualification of the hybrid.
    """
    key = (device.type, device.index, dtype, head_dim, text_kernel)
    if provider is None and key in _INT8_CACHE:
        return _INT8_CACHE[key]
    failures = []
    found = None
    if device.type != "cuda":
        failures.append(f"Comfy Kitchen INT8 attention needs a CUDA device, not {device.type}")
    elif dtype not in (torch.float16, torch.bfloat16):
        failures.append(f"Comfy Kitchen INT8 partitions are qualified for FP16/BF16 inputs, not {dtype}")
    else:
        resolved, reason = (provider or _kitchen_int8_provider)()
        if resolved is None:
            failures.append(reason)
        else:
            function, available = resolved
            if available is not None and not available(device):
                failures.append(f"Comfy Kitchen INT8 attention is unavailable on {device}")
            else:
                kernel = LSEKernel("comfy_kitchen_int8_lse", _int8_lse_function(function))
                if text_kernel is None:
                    text_kernel, text_failures = lse_kernel(device, dtype, head_dim)
                else:
                    text_failures = ()
                problem = (_self_check_int8(kernel, device, dtype, head_dim, text_kernel)
                           if text_kernel is not None else
                           "no qualified text kernel: " + "; ".join(text_failures))
                if problem is None:
                    found = kernel
                else:
                    failures.append(f"{kernel.name}: {problem}")
    result = (found, tuple(failures))
    if provider is None:
        _INT8_CACHE[key] = result
    return result


# ---------------------------------------------------------------------------
# LSE-only reference partitions
# ---------------------------------------------------------------------------
# Positive-anchored competition-only guidance reads the reference image-query
# partition only through its log-sum-exp (the reference mass q). These kernels
# return that LSE without forming the attention output: no value aggregation
# and no (B, H, Lq, Dv) output allocation.

# Qualification tolerance (nats) against the FP64 definition. An LSE error e
# changes the reference mass q = sigmoid(lse_R - lse_I + log g) by at most
# q (1 - q) |e| <= |e| / 4 to first order, so the signed mass difference
# p - q moves by at most |e| / 4; its sign can change only where
# |p - q| <= |e| / 4.
LSE_ONLY_TOLERANCE = 1e-4


@dataclass(frozen=True)
class LSEOnlyKernel:
    """``function(q, k, scale) -> lse`` in natural log, FP32 (B, H, Lq)."""
    name: str
    function: Callable
    value_free: bool = True


def reference_lse_math(q, k, scale=None, chunk_elements: int = CHUNK_ELEMENTS):
    """Value-free FP32 score reduction ``logsumexp(scale * q k^T)``.

    Queries are processed in chunks whose FP32 score block holds at most
    ``chunk_elements`` elements; no value tensor is read and no attention
    output is formed. Inputs are upcast to FP32 (exact for FP16/BF16 values)
    and reduced with ``torch.logsumexp``. Used on CPU, where it is the
    qualified LSE-only kernel, and as a test reference.
    """
    scale = q.shape[-1] ** -0.5 if scale is None else float(scale)
    b, h, lq, _ = q.shape
    lk = k.shape[2]
    lse = torch.empty(b, h, lq, dtype=torch.float32, device=q.device)
    # FP32 inputs alone do not keep an active autocast region from running the
    # matmul in a lower precision; disable it for the reduction.
    with torch.autocast(device_type=q.device.type, enabled=False):
        kf = k.float().transpose(-1, -2)
        step = max(1, chunk_elements // max(1, b * h * lk))
        for s in range(0, lq, step):
            e = min(lq, s + step)
            logits = torch.matmul(q[:, :, s:e].float(), kf).mul_(scale)
            lse[:, :, s:e] = torch.logsumexp(logits, dim=-1)
            del logits
    return lse


_TRITON_LSE = {}


def _triton_lse_kernel():
    """Build (once) the Triton online log-sum-exp kernel, or raise ImportError.

    One program reduces ``BLOCK_M`` queries of one (batch, head) over all keys
    in ``BLOCK_N`` tiles with the running maximum ``m`` and rescaled sum
    ``l``: ``m' = max(m, max s)``, ``l' = l exp(m - m') + sum exp(s - m')``,
    ``lse = m + log l``. Scores ``s = scale * q k^T`` accumulate in FP32:
    FP16 inputs use the native FP16 ``tl.dot``; BF16 inputs are upcast to FP32
    and use a TF32 dot, whose products are exact for BF16 values (8-bit
    significands fit TF32's 11); FP32 inputs use IEEE FP32 products (no TF32).
    Key tails are
    masked to ``-inf``; query and feature tails are masked on load and store.
    Keys may be grouped (``kv_group`` query heads per key head).
    """
    if "kernel" in _TRITON_LSE:
        return _TRITON_LSE["kernel"]
    import triton
    import triton.language as tl

    @triton.jit
    def _lse_only(Q, K, OUT, sqb, sqh, sqm, sqd, skb, skh, skn, skd, sob, soh, som,
                  heads, kv_group, m_total, n_total, scale,
                  HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                  BLOCK_D: tl.constexpr, PRECISION: tl.constexpr):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        # Per-program base offsets in 64-bit: batch, head and query-row strides
        # of the native token-major layout exceed 2**31 elements at large
        # sizes. Offsets inside a tile stay 32-bit (bounded by the launcher).
        b = (pid_bh // heads).to(tl.int64)
        h = (pid_bh % heads).to(tl.int64)
        kh = h // kv_group
        row0 = pid_m * BLOCK_M
        offs_m = tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = (row0 + offs_m) < m_total
        mask_d = offs_d < HEAD_DIM
        q_base = Q + b * sqb + h * sqh + row0.to(tl.int64) * sqm
        q = tl.load(q_base + offs_m[:, None] * sqm + offs_d[None, :] * sqd,
                    mask=mask_m[:, None] & mask_d[None, :], other=0.0)
        k_ptrs = K + b * skb + kh * skh + offs_n[None, :] * skn + offs_d[:, None] * skd
        m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
        l_i = tl.zeros([BLOCK_M], tl.float32)
        for start in range(0, n_total, BLOCK_N):
            mask_n = (start + offs_n) < n_total
            kt = tl.load(k_ptrs, mask=mask_d[:, None] & mask_n[None, :], other=0.0)
            if PRECISION == 2:
                s = tl.dot(q, kt, input_precision="ieee")
            elif PRECISION == 1:
                s = tl.dot(q.to(tl.float32), kt.to(tl.float32), input_precision="tf32")
            else:
                s = tl.dot(q, kt)
            s = tl.where(mask_n[None, :], s * scale, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            l_i = l_i * tl.exp(m_i - m_new) + tl.sum(tl.exp(s - m_new[:, None]), 1)
            m_i = m_new
            # Advance the 64-bit pointers by one tile (no start * stride product).
            k_ptrs += BLOCK_N * skn
        o_base = OUT + b * sob + h * soh + row0.to(tl.int64) * som
        tl.store(o_base + offs_m * som, m_i + tl.log(l_i), mask=mask_m)

    _TRITON_LSE["kernel"] = (triton, _lse_only)
    return _TRITON_LSE["kernel"]


def triton_reference_lse(q, k, scale=None, block_m: int = 64, block_n: int = 64):
    """Fused value-free reference LSE (Triton); (B, H, Lq, D) x (B, Hk, Lk, D) -> FP32 (B, H, Lq)."""
    triton, kernel = _triton_lse_kernel()
    scale = q.shape[-1] ** -0.5 if scale is None else float(scale)
    b, h, lq, d = q.shape
    hk, lk = k.shape[1], k.shape[2]
    if k.shape[0] != b or k.shape[-1] != d or hk < 1 or h % hk:
        raise ValueError("reference LSE expects matching batch and head dims and query heads divisible by key heads")
    if lq == 0 or lk == 0:
        raise ValueError("reference LSE needs at least one query and one key")
    if k.device != q.device or k.dtype != q.dtype:
        raise ValueError("reference LSE expects queries and keys on one device with one dtype")
    out = torch.empty(b, h, lq, dtype=torch.float32, device=q.device)
    block_d = max(16, triton.next_power_of_2(d))
    grid = (triton.cdiv(lq, block_m), b * h)
    # Launch limits: the (batch x head) grid axis, and 32-bit offsets inside a
    # tile (base offsets are 64-bit in the kernel). Checked before launch.
    if b * h > 65535:
        raise ValueError(f"reference LSE supports at most 65535 batch x head programs, got {b * h}")
    if min(q.stride() + k.stride()) < 0:
        raise ValueError("reference LSE expects non-negative strides")
    tile = max(block_m * q.stride(2) + block_d * q.stride(3), block_n * k.stride(2) + block_d * k.stride(3),
               block_m * out.stride(2))
    if tile >= 2 ** 31:
        raise ValueError(f"reference LSE tile offsets ({tile} elements) exceed 32-bit indexing")
    # Launch on the tensors' device (Triton uses the current CUDA device).
    with (torch.cuda.device(q.device) if q.device.type == "cuda" else contextlib.nullcontext()):
        kernel[grid](q, k, out, *q.stride(), *k.stride(), *out.stride(), h, h // hk, lq, lk, scale,
                     HEAD_DIM=d, BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_D=block_d,
                     PRECISION=2 if q.dtype == torch.float32 else (1 if q.dtype == torch.bfloat16 else 0))
    return out


_LSE_ONLY_CACHE: dict = {}


def _lse_only_candidates(device: torch.device, dtype: torch.dtype):
    if device.type == "cuda":
        return [LSEOnlyKernel("triton_lse_only", triton_reference_lse)]
    if device.type == "cpu":
        return [LSEOnlyKernel("fp32_score_reduction_cpu", reference_lse_math)]
    return []


def _lse_only_probe_cases(device, dtype, head_dim: int):
    """Qualification problems for LSE-only kernels: (q, k, logit scale factor).

    Unequal lengths; token-axis slices of a (B, L, H, D) tensor (the native
    non-contiguous layout) at an offset; one query; query and key counts that
    cross 64-element tiles (tails); large logits.
    """
    g = torch.Generator(device="cpu").manual_seed(4321)

    def rand(*shape):
        return torch.randn(*shape, generator=g).to(device=device, dtype=dtype)

    yield rand(1, 2, 5, head_dim), rand(1, 2, 7, head_dim), 1.0
    joint_q, joint_k = (rand(2, 150, 3, head_dim).permute(0, 2, 1, 3) for _ in range(2))
    yield joint_q[:, :, 4:75], joint_k[:, :, 6:83], 1.0
    yield rand(1, 2, 1, head_dim), rand(1, 2, 3, head_dim), 1.0
    yield rand(1, 3, 130, head_dim), rand(1, 3, 129, head_dim), 1.0
    yield rand(1, 2, 67, head_dim), rand(1, 2, 70, head_dim), 6.0


def _self_check_lse_only(kernel: LSEOnlyKernel, device, dtype, head_dim: int) -> Optional[str]:
    """Qualify an LSE-only kernel against the FP64 definition (shape, dtype, finiteness, LSE_ONLY_TOLERANCE)."""
    for case, (q, k, factor) in enumerate(_lse_only_probe_cases(device, dtype, head_dim)):
        scale = head_dim ** -0.5 * factor
        try:
            lse = kernel.function(q, k, scale)
        except Exception as exc:  # unsupported on this build/device
            return f"{type(exc).__name__}: {exc}"
        problem = check_lse_only_result(lse, q)
        if problem is not None:
            return f"probe {case}: {problem}"
        lse64 = lse.detach().double().cpu()
        if not bool(torch.isfinite(lse64).all()):
            return f"probe {case}: non-finite LSE"
        ref = torch.logsumexp(torch.matmul(q.double().cpu(), k.double().cpu().transpose(-1, -2)) * scale, dim=-1)
        error = float((lse64 - ref).abs().max())
        if not error <= LSE_ONLY_TOLERANCE:
            return f"probe {case}: LSE error {error:.3g} > {LSE_ONLY_TOLERANCE:g} nats"
    return None


# Agreement of an LSE-only kernel with the selected full-output kernel (nats).
# Two kernels each within LSE_ONLY_TOLERANCE of FP64 agree within twice that.
# The original path computes the positive and reference LSEs with one kernel,
# so an error common to both cancels in p - q; replacing only the reference
# LSE removes that cancellation. Agreement with the full-output kernel on the
# reference partition bounds the change of p - q by LSE_PAIR_TOLERANCE / 4.
LSE_PAIR_TOLERANCE = 2.0 * LSE_ONLY_TOLERANCE
# Signed mass difference: LSE_PAIR_TOLERANCE / 4 plus FP32 rounding.
MASS_DIFFERENCE_TOLERANCE = LSE_PAIR_TOLERANCE / 4.0 + 1e-6
# Weight of the anchored competition term in the pair probe (the production
# strength with competition weight 1).
PAIR_PROBE_STRENGTH = 2.0


def _lse_only_pair_probes(device, dtype, head_dim: int):
    """Pair-qualification problems in the native layout.

    Yields ``(name, q, image, text, references, factor, log_gain)``: image
    queries and ``(k, v)`` partitions sliced from joint (B, L, H, D) tensors
    ``[text | references | image]`` viewed as (B, H, L, D), as the runtime
    slices them. References: identical keys and values to the positive text
    (equal masses, p - q = 0), a 1e-3 perturbation (near-equal masses), and
    an independent prompt of another length (77 against 48 tokens). 130
    image queries cross 64-query tiles. The second problem uses 6x logits
    and a text-attention gain of 1.7.
    """
    g = torch.Generator(device="cpu").manual_seed(8642)
    nt, nr, ni = 48, 77, 130
    heads = 2
    for name, factor, log_gain in (("unit_logits", 1.0, 0.0), ("large_logits_gain", 6.0, math.log(1.7))):
        total = nt + nt + nt + nr + ni
        joint = [torch.randn(1, total, heads, head_dim, generator=g) for _ in range(3)]
        q_joint, k_joint, v_joint = joint
        k_joint[:, :nt] *= 1.5
        offset = torch.randn(1, 1, heads, head_dim, generator=g) * 0.5
        v_joint[:, :total - ni] = v_joint[:, :total - ni] * 0.5 + offset
        # Reference 0: copy of the positive text; reference 1: perturbed copy.
        k_joint[:, nt:2 * nt] = k_joint[:, :nt]
        v_joint[:, nt:2 * nt] = v_joint[:, :nt]
        k_joint[:, 2 * nt:3 * nt] = k_joint[:, :nt] + torch.randn(1, nt, heads, head_dim, generator=g) * 1e-3
        k_joint[:, 3 * nt:3 * nt + nr] *= 1.5
        q_dev, k_dev, v_dev = (t.to(device=device, dtype=dtype).permute(0, 2, 1, 3) for t in joint)
        img = slice(total - ni, total)
        part = lambda a, b: (k_dev[:, :, a:b], v_dev[:, :, a:b])  # noqa: E731
        references = (("identical", *part(nt, 2 * nt)), ("near_equal", *part(2 * nt, 3 * nt)),
                      ("independent_77", *part(3 * nt, 3 * nt + nr)))
        yield (name, q_dev[:, :, img], (k_dev[:, :, img], v_dev[:, :, img]), part(0, nt), references,
               factor, log_gain)


def _check_lse_only_pair(kernel: LSEOnlyKernel, text_kernel: LSEKernel, device, dtype,
                         head_dim: int) -> Optional[str]:
    """Qualify the deployed combination: LSE-only reference with the selected full-output kernel.

    The original path computes ``p`` and ``q`` from the full-output kernel's
    LSEs; the replacement computes ``q`` from the LSE-only kernel. On every
    pair probe the reference LSEs of both kernels must agree within
    ``LSE_PAIR_TOLERANCE``; the signed mass difference with the replaced
    reference LSE must stay within ``MASS_DIFFERENCE_TOLERANCE`` of the
    original's (sign preserved beyond it, and ``|p - q|`` within it for
    identical references), and no further from the FP64 value than the
    original's beyond that tolerance; the same holds for the weighted
    anchored competition term ``s (p - q)(T - I)``, formed as the runtime
    forms it, against the original decomposition and against FP64
    coefficients on the observed ``T`` and ``I``.
    """
    for name, q, (ki, vi), (kt, vt), references, factor, log_gain in _lse_only_pair_probes(
            device, dtype, head_dim):
        scale = head_dim ** -0.5 * factor
        try:
            image, lse_i = text_kernel.function(q, ki, vi, scale)
            text, lse_t = text_kernel.function(q, kt, vt, scale)
        except Exception as exc:
            return f"{name}: full-output kernel {text_kernel.name} failed: {type(exc).__name__}: {exc}"
        for out, lse, k, v in ((image, lse_i, ki, vi), (text, lse_t, kt, vt)):
            problem = check_lse_result(out, lse, q, k, v)
            if problem is not None:
                return f"{name}: full-output kernel {text_kernel.name}: {problem}"
        lse_i, lse_t = lse_i.float(), lse_t.float()
        image_f, text_f = image.float(), text.float()
        exact_i = torch.logsumexp(torch.matmul(q.double().cpu(), ki.double().cpu().transpose(-1, -2)) * scale, -1)
        exact_t = torch.logsumexp(torch.matmul(q.double().cpu(), kt.double().cpu().transpose(-1, -2)) * scale, -1)
        mass = text_mass(lse_t, lse_i, log_gain).unsqueeze(-1)
        direction64 = (text_f.double() - image_f.double()).cpu()
        scale_direction = float(direction64.abs().max())
        for ref_name, kr, vr in references:
            label = f"{name}/{ref_name}"
            try:
                lse_new = kernel.function(q, kr, scale)
                ref_out, lse_old = text_kernel.function(q, kr, vr, scale)
            except Exception as exc:
                return f"{label}: {type(exc).__name__}: {exc}"
            problem = check_lse_only_result(lse_new, q) or check_lse_result(ref_out, lse_old, q, kr, vr)
            if problem is not None:
                return f"{label}: {problem}"
            lse_old = lse_old.float()
            if not bool(torch.isfinite(lse_new).all()):
                return f"{label}: non-finite LSE"
            agreement = float((lse_new.double() - lse_old.double()).abs().max())
            if not agreement <= LSE_PAIR_TOLERANCE:
                return (f"{label}: reference LSE differs from {text_kernel.name} by {agreement:.3g} > "
                        f"{LSE_PAIR_TOLERANCE:g} nats")
            d_new = text_mass_difference(lse_t, lse_new, lse_i, log_gain)
            d_old = text_mass_difference(lse_t, lse_old, lse_i, log_gain)
            exact_r = torch.logsumexp(torch.matmul(q.double().cpu(), kr.double().cpu().transpose(-1, -2)) * scale,
                                      -1)
            d_exact = torch.sigmoid(exact_t - exact_i + log_gain) - torch.sigmoid(exact_r - exact_i + log_gain)
            d_new64, d_old64 = d_new.double().cpu(), d_old.double().cpu()
            shift = float((d_new64 - d_old64).abs().max())
            if not shift <= MASS_DIFFERENCE_TOLERANCE:
                return f"{label}: p - q differs from the full-output path by {shift:.3g}"
            if ref_name == "identical" and not float(d_new64.abs().max()) <= MASS_DIFFERENCE_TOLERANCE:
                return f"{label}: p - q {float(d_new64.abs().max()):.3g} at equal masses"
            decided = d_old64.abs() > MASS_DIFFERENCE_TOLERANCE
            if not bool((torch.sign(d_new64[decided]) == torch.sign(d_old64[decided])).all()):
                return f"{label}: sign of p - q differs from the full-output path"
            err_new = float((d_new64 - d_exact).abs().max())
            err_old = float((d_old64 - d_exact).abs().max())
            if not err_new <= err_old + MASS_DIFFERENCE_TOLERANCE:
                return f"{label}: p - q error {err_new:.3g} against FP64 exceeds the full-output path's {err_old:.3g}"
            # Weighted anchored competition: the runtime's shared-direction form
            # with the replaced LSE, and the original decomposition.
            c_new = (text_f - image_f).mul(d_new.unsqueeze(-1)).mul_(PAIR_PROBE_STRENGTH).double().cpu()
            c_old = decomposed_contrast(
                image_f, text_f, mass, ref_out.float(), text_mass(lse_old, lse_i, log_gain).unsqueeze(-1),
                0.0, PAIR_PROBE_STRENGTH, mass_difference=d_old.unsqueeze(-1),
                basis="positive_anchored").double().cpu()
            c_exact = PAIR_PROBE_STRENGTH * d_exact.unsqueeze(-1) * direction64
            bound = PAIR_PROBE_STRENGTH * MASS_DIFFERENCE_TOLERANCE * scale_direction
            if not bool(torch.isfinite(c_new).all()):
                return f"{label}: non-finite anchored correction"
            c_shift = float((c_new - c_old).abs().max())
            if not c_shift <= bound:
                return f"{label}: anchored correction differs from the full-output path by {c_shift:.3g} > {bound:.3g}"
            c_err_new = float((c_new - c_exact).abs().max())
            c_err_old = float((c_old - c_exact).abs().max())
            if not c_err_new <= c_err_old + bound:
                return (f"{label}: anchored correction error {c_err_new:.3g} against FP64 coefficients exceeds the "
                        f"full-output path's {c_err_old:.3g}")
    return None


def check_lse_only_result(lse, q) -> Optional[str]:
    expected = (q.shape[0], q.shape[1], q.shape[2])
    if not torch.is_tensor(lse) or tuple(lse.shape) != expected:
        return f"LSE shape {tuple(getattr(lse, 'shape', ()))} != {expected}"
    if lse.device != q.device:
        return f"LSE on {lse.device}, inputs on {q.device}"
    if lse.dtype != torch.float32:
        return f"LSE dtype {lse.dtype} is not FP32"
    return None


def lse_only_kernel(device: torch.device, dtype: torch.dtype, head_dim: int,
                    text_kernel: Optional[LSEKernel] = None, candidates=None):
    """Return ``(kernel, failures)``: the first qualified LSE-only kernel, cached per process.

    A candidate must pass the FP64 check (``_self_check_lse_only``) and the
    pair check with the full-output kernel that computes the positive text
    and image partitions (``_check_lse_only_pair``). ``text_kernel`` is that
    kernel (default: the qualified ``lse_kernel`` for the device, dtype and
    head size); it is part of the cache key. ``candidates`` replaces the
    built-in list (tests; not cached).
    """
    if text_kernel is None and dtype in (torch.float16, torch.bfloat16, torch.float32):
        text_kernel, text_failures = lse_kernel(device, dtype, head_dim)
    else:
        text_failures = ()
    key = (device.type, device.index, dtype, head_dim, text_kernel)
    if candidates is None:
        cached = _LSE_ONLY_CACHE.get(key)
        if cached is not None:
            return cached
    failures = []
    found = None
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        failures.append(f"unsupported dtype {dtype}")
    elif text_kernel is None:
        failures.append("no qualified full-output kernel to pair with: " + ("; ".join(text_failures) or "none"))
    else:
        for kernel in (_lse_only_candidates(device, dtype) if candidates is None else candidates):
            problem = (_self_check_lse_only(kernel, device, dtype, head_dim)
                       or _check_lse_only_pair(kernel, text_kernel, device, dtype, head_dim))
            if problem is None:
                found = kernel
                break
            failures.append(f"{kernel.name}: {problem}")
        if not failures and found is None:
            failures.append(f"no LSE-only kernel for {device.type}")
    result = (found, tuple(failures))
    if candidates is None:
        _LSE_ONLY_CACHE[key] = result
    return result


def reference_lse(kernel: LSEOnlyKernel, q, k, scale=None) -> torch.Tensor:
    """Reference log-sum-exp with a qualified LSE-only kernel; structural contract checked per call."""
    if q.shape[1] != k.shape[1]:
        raise ValueError("partitioned attention expects expanded (non-grouped) heads")
    scale = q.shape[-1] ** -0.5 if scale is None else float(scale)
    lse = kernel.function(q, k, scale)
    problem = check_lse_only_result(lse, q)
    if problem is not None:
        raise RuntimeError(f"Krea 2 ASAG LSE-only kernel {kernel.name} broke its contract: {problem}")
    return lse


def combine_partitions(parts: Sequence, out_dtype=None):
    """Exact joint attention from disjoint key partitions.

    ``parts`` is a sequence of ``(output, lse)`` in (B, H, L, D)/(B, H, L).
    Returns ``(output, lse)`` of attention over the union of the partitions.
    """
    lses = torch.stack([p[1] for p in parts], dim=0)
    total = torch.logsumexp(lses, dim=0)
    acc = None
    for out, lse in parts:
        w = (lse - total).exp_().unsqueeze(-1)
        term = out.float() * w
        acc = term if acc is None else acc.add_(term)
    dtype = parts[0][0].dtype if out_dtype is None else out_dtype
    return acc.to(dtype), total


def text_mass(lse_text: torch.Tensor, lse_image: torch.Tensor, log_gain: float = 0.0) -> torch.Tensor:
    """Joint-attention probability mass on text: sigmoid(lse_T - lse_I + log g).

    With ``log_gain = log(g)`` this is the exact mass after adding ``log g``
    to every image-query/text-key logit, i.e. ``g p / (1 - p + g p)``.
    """
    d = lse_text - lse_image
    if log_gain:
        d = d + log_gain
    return torch.sigmoid(d)


def text_mass_difference(lse_text: torch.Tensor, lse_ref: torch.Tensor, lse_image: torch.Tensor,
                         log_gain: float = 0.0) -> torch.Tensor:
    """``text_mass(lse_text, ...) - text_mass(lse_ref, ...)`` without cancellation.

    With ``a = lse_text - lse_image + log g``, ``b = lse_ref - lse_image + log g``
    and ``delta = a - b = lse_text - lse_ref``::

        sigmoid(a) - sigmoid(b) = sign(delta) (1 - exp(-|delta|)) sigmoid(max(a, b)) sigmoid(-min(a, b))

    The factorization avoids subtracting two rounded sigmoids and preserves
    relative accuracy near equal masses in the ordinary finite score range.
    In real arithmetic its sign is ``sign(lse_text - lse_ref)``; floating-point
    saturation, underflow and errors in the input LSEs still apply.
    """
    a = lse_text - lse_image
    b = lse_ref - lse_image
    if log_gain:
        a = a + log_gain
        b = b + log_gain
    delta = lse_text - lse_ref
    result = torch.sigmoid(torch.maximum(a, b)).mul_(torch.sigmoid(-torch.minimum(a, b)))
    return result.mul_(torch.expm1(-delta.abs()).neg_()).mul_(delta.sign())


# ---------------------------------------------------------------------------
# Per-token correction operators
# ---------------------------------------------------------------------------
NORMALIZATIONS = ("legacy_nag", "correction_l1", "correction_l2", "none")
FUSION_POLICIES = ("inherit", "auto", "eager", "bound", "full")


@dataclass(frozen=True)
class CorrectionSpec:
    """How a combined correction ``C`` is shaped and injected into ``B``.

    ``normalization``:
      * ``correction_l1`` / ``correction_l2``: ``out = B + r C`` with
        ``r = min(1, limit * ||B|| / ||C||)`` in the named norm.
      * ``none``: ``out = B + C`` (unbounded; can be unstable at large
        strengths).
      * ``legacy_nag``: NAG's bound of the whole guided vector,
        ``g = B + C``, ``r = min(1, tau ||B||_1 / ||g||_1)``,
        ``out = (1 - alpha) B + alpha r g``.

    Projection (``project``), per token relative to ``B`` and before the
    bound, so the bound applies to the correction actually injected::

        k = <C, B> / ||B||^2            (0 when ||B||^2 <= ENERGY_FLOOR)
        P = k B,  C_perp = C - P
        C' = orthogonal * C_perp + parallel * s(k) * P
        s(k) = expansive (k > 0), contractive (k < 0)

    ``expansive = contractive = 1`` is the symmetric projection
    ``orthogonal * C_perp + parallel * P``.
    """
    normalization: str = "correction_l1"
    limit: float = 1.0
    tau: float = 2.5
    alpha: float = 0.25
    project: bool = False
    orthogonal: float = 1.0
    parallel: float = 1.0
    expansive: float = 1.0
    contractive: float = 1.0
    fusion_policy: str = "inherit"

    def __post_init__(self):
        if self.normalization not in NORMALIZATIONS:
            raise ValueError(f"normalization must be one of {', '.join(NORMALIZATIONS)}")
        if self.fusion_policy not in FUSION_POLICIES:
            raise ValueError(f"fusion_policy must be one of {', '.join(FUSION_POLICIES)}")

    @property
    def effective_fusion(self) -> str:
        return resolve_fusion_policy(self.fusion_policy)

    @property
    def one_sided(self) -> bool:
        return self.expansive != self.contractive

    @property
    def projection_identity(self) -> bool:
        return not self.project or (self.orthogonal == 1.0 and self.parallel == 1.0
                                    and self.expansive == 1.0 and self.contractive == 1.0)

    @property
    def annihilates(self) -> bool:
        """The projection maps every correction to zero."""
        return (self.project and self.orthogonal == 0.0
                and self.parallel * self.expansive == 0.0 and self.parallel * self.contractive == 0.0)


# Squared baseline norms at or below this are treated as a zero baseline by
# the projection (no parallel direction), keeping k = <C, B> / ||B||^2 finite.
ENERGY_FLOOR = 1e-30

# Diagnostic accumulator slots (one FP64 device vector per pass). Squared
# sums are accumulated from FP32 per-token norms, so no FP64 copy of a chunk
# is ever materialized.
DIAG_FIELDS = (
    # Each sum has its own population counter; a mean is only formed over its
    # own population. Elements count feature elements, tokens count
    # (batch row, image token) pairs.
    # Guided population: image rows of every block that corrects or rebalances.
    "tokens", "elements",
    "base_sq",             # sum B^2, B = the baseline the correction is applied to (rebalanced where rebalancing acts)
    # Global contrast population (blocks with a global contrast).
    "global_elements",
    "reference_sq",        # sum R_global^2
    "raw_sq",              # sum (B - R_global)^2 before weights
    # Concept contrast population.
    "concept_elements",
    "concept_sq",          # sum (B - R_concept)^2 before weights
    # Decomposition population (each decomposed contrast counts once).
    "decomposed_samples",
    "content_sq",          # sum (content component, unweighted)^2
    "competition_sq",      # sum (competition component, unweighted)^2
    "content_competition", # sum <content, competition>
    # Pooled correction population (blocks where a contrastive correction is injected).
    "correction_tokens", "correction_elements",
    "correction_sq",       # sum (out - B)^2 before the cast: realized displacement, including the
                           # FP32 rounding of the addition B + correction (see bounded_sq)
    "clipped",             # tokens whose bound factor < 1
    "factor_sum",          # sum of bound factors
    "parallel_sq",         # sum (parallel part of the pre-bound pooled correction)^2
    "orthogonal_sq",       # sum (orthogonal part of the pre-bound pooled correction)^2
    "expansive_sq",        # sum (parallel part with k > 0)^2 before retention
    "contractive_sq",      # sum (parallel part with k < 0)^2 before retention
    # Measured rebalancing population (partitioned execution with rebalancing).
    "rebalanced_elements",
    "native_sq",           # sum B_native^2
    "rebalance_sq",        # sum (B_rebalanced - B_native)^2
    # Rebalanced rows whose native baseline is not measured (backend_key_bias).
    "unmeasured_native_elements",
    # Combined displacement population: every guided element whose native
    # baseline is known (correction-only blocks and measured rebalancing).
    "total_elements",
    "total_sq",            # sum (out - B_native)^2 before the cast
    # Text mass population: (token, head) samples of partitioned blocks.
    "mass_samples",
    "text_mass_native", "text_mass_adjusted",
) + tuple(
    # Reference-specific populations, prefixed "global_ref_" / "concept_ref_".
    # Each counts only evaluations in which that reference contributes.
    prefix + name for prefix in ("global_ref_", "concept_ref_") for name in (
        "contributions",      # guided blocks in which the reference contributes
        "tokens",             # sum of reference text tokens over those blocks (text references)
        # Mass population: (token, head) samples of partitioned blocks (text references).
        "mass_samples",
        "p_sum", "q_sum",     # positive / reference joint text mass (as used, i.e. rebalanced)
        "diff_sum", "diff_sq",  # p - q (cancellation-free)
        "diff_positive", "diff_negative", "diff_zero",
        # Decomposition population: feature elements of decomposed contrasts.
        "decomposed_elements",
        "content_sq", "competition_sq",  # unweighted terms of the reference's own basis
        # Diagnostic-only basis comparison: competition direction of the other basis.
        "alternate_competition_sq", "competition_alternate_dot",
        # Weighted population: elements of the reference's correction strength x w x weighted contrast.
        "weighted_elements", "weighted_sq",
        # positive_anchored competition: extrapolated coefficient p + c (p - q) per (token, head),
        # c = strength x w x competition weight, before projection and bound.
        "coefficient_samples", "coefficient_outside", "coefficient_min", "coefficient_max",
    )
) + (
    # Joint population: elements where both references contribute (pre-projection, pre-bound).
    "joint_elements", "joint_global_sq", "joint_concept_sq", "joint_dot",
) + tuple(
    # continuous basis only (appended; the fields above keep their meaning):
    # the alternate fields hold the symmetric direction, these the
    # positive-anchored direction (diagnostic only), and the coefficient
    # fields the positive coefficient of the mixture below.
    prefix + name for prefix in ("global_ref_", "concept_ref_") for name in (
        "anchored_competition_sq", "competition_anchored_dot",
        # Fixed-input mixture of this reference alone, before projection and bound:
        # B + correction = image_c I + positive_c T + reference_c R.
        "image_coefficient_min", "image_coefficient_max",
        "reference_coefficient_min", "reference_coefficient_max",
    )
)
DIAG_FIELDS = DIAG_FIELDS + (
    # Pooled correction before projection and after projection (before the
    # bound), on the correction population (appended).
    "pre_projection_sq", "pre_bound_sq",
    # Bounded correction attributed to the global and concept references by
    # the realized per-token linear map of the projection and bound
    # (correction_l1/l2 and none only; appended). In exact arithmetic the two
    # attributed parts sum to the bounded correction; delivered_residual_sq
    # holds sum (part_global + part_concept - bounded)^2 as evaluated in FP32.
    "delivered_elements", "delivered_global_sq", "delivered_concept_sq", "delivered_dot",
    "delivered_residual_sq",
    # Bounded correction, on the correction population (appended): the FP32
    # tensor the production arithmetic adds to B (bound factor x projected
    # correction for correction_l1/l2, the projected correction for none,
    # alpha (factor (B + C) - B) for legacy_nag), before the addition. For
    # correction_l1/l2 and none, bounded_sq <= pre_bound_sq holds exactly
    # (factor <= 1, monotone rounding). displacement_residual_sq is
    # sum ((out - B) - bounded)^2: the rounding of the addition and the
    # subtraction, zero in exact arithmetic.
    "bounded_sq", "displacement_residual_sq",
)
DIAG_FIELDS = DIAG_FIELDS + (
    # correction_budget=independent population (appended): rows whose global and concept contrasts
    # were each projected and bounded relative to B and then added (apply_independent). These rows
    # are not in the pooled correction population above; their delivered global/concept parts are
    # the separately bounded corrections themselves (exact attribution, delivered_* fields).
    "independent_tokens", "independent_elements",
    "independent_correction_sq",           # sum (out - B)^2 before the cast
    "independent_bounded_sq",              # sum (bounded_global + bounded_concept)^2
    "independent_displacement_residual_sq",  # sum ((out - B) - (bounded_global + bounded_concept))^2
) + tuple(
    f"independent_{kind}_{name}" for kind in ("global", "concept") for name in (
        "pre_projection_sq", "pre_bound_sq", "bounded_sq", "factor_sum", "clipped")
)
DIAG = {name: i for i, name in enumerate(DIAG_FIELDS)}
_DIAG_MIN = tuple(DIAG[p + f] for p in ("global_ref_", "concept_ref_")
                  for f in ("coefficient_min", "image_coefficient_min", "reference_coefficient_min"))
_DIAG_MAX = tuple(DIAG[p + f] for p in ("global_ref_", "concept_ref_")
                  for f in ("coefficient_max", "image_coefficient_max", "reference_coefficient_max"))

# continuous: content ((1 - a) p + a q)(T - R), competition (p - q)(a T + (1 - a) R - I),
# a in [0.5, 1]; a = 0.5 is symmetric and a = 1 positive_anchored (evaluated by those paths).
COMPETITION_BASES = ("symmetric", "positive_anchored", "continuous")
ANCHOR_RANGE = (0.5, 1.0)


def resolve_basis(basis: str, anchor: Optional[float]):
    """``(basis, anchor)`` with continuous endpoints mapped to the existing bases.

    A continuous basis needs an anchor in ``ANCHOR_RANGE``; ``anchor`` is
    None for the other bases (it is ignored there).
    """
    if basis not in COMPETITION_BASES:
        raise ValueError(f"basis must be one of {', '.join(COMPETITION_BASES)}")
    if basis != "continuous":
        return basis, None
    if (anchor is None or isinstance(anchor, bool) or not isinstance(anchor, (int, float))
            or not ANCHOR_RANGE[0] <= anchor <= ANCHOR_RANGE[1]):
        raise ValueError(f"continuous basis needs an anchor in [{ANCHOR_RANGE[0]:g}, {ANCHOR_RANGE[1]:g}]")
    if anchor == ANCHOR_RANGE[0]:
        return "symmetric", None
    if anchor == ANCHOR_RANGE[1]:
        return "positive_anchored", None
    return "continuous", float(anchor)


def new_diagnostics(device) -> torch.Tensor:
    diag = torch.zeros(len(DIAG_FIELDS), dtype=torch.float64, device=device)
    diag[list(_DIAG_MIN)] = math.inf
    diag[list(_DIAG_MAX)] = -math.inf
    return diag


def diag_masses(diag: torch.Tensor, prefix: str, mass: torch.Tensor, ref_mass: torch.Tensor,
                difference: torch.Tensor) -> None:
    """Count one reference's (token, head) masses in its own mass population."""
    diag[DIAG[prefix + "mass_samples"]] += difference.numel()
    diag[DIAG[prefix + "p_sum"]] += mass.double().sum()
    diag[DIAG[prefix + "q_sum"]] += ref_mass.double().sum()
    diag[DIAG[prefix + "diff_sum"]] += difference.double().sum()
    diag[DIAG[prefix + "diff_sq"]] += difference.double().square().sum()
    diag[DIAG[prefix + "diff_positive"]] += (difference > 0).sum()
    diag[DIAG[prefix + "diff_negative"]] += (difference < 0).sum()
    diag[DIAG[prefix + "diff_zero"]] += (difference == 0).sum()


def diag_coefficient(diag: torch.Tensor, prefix: str, mass: torch.Tensor, difference: torch.Tensor,
                     coefficient: float) -> None:
    """Range of the extrapolated mixture coefficient ``p + c (p - q)`` (positive_anchored)."""
    a = difference.mul(coefficient).add_(mass)
    diag[DIAG[prefix + "coefficient_samples"]] += a.numel()
    diag[DIAG[prefix + "coefficient_outside"]] += ((a < 0) | (a > 1)).sum()
    index = DIAG[prefix + "coefficient_min"]
    diag[index] = torch.minimum(diag[index], a.amin().double())
    index = DIAG[prefix + "coefficient_max"]
    diag[index] = torch.maximum(diag[index], a.amax().double())


def diag_mixture(diag: torch.Tensor, prefix: str, mass: torch.Tensor, ref_mass: torch.Tensor,
                 difference: torch.Tensor, content: float, competition: float, anchor: float) -> None:
    """Fixed-input mixture coefficients of one continuous-basis reference (diagnostics only).

    With effective weights ``content`` and ``competition`` (strength x w x
    decomposition weight) and ``m_a = (1 - a) p + a q``::

        image     = 1 - p - competition (p - q)
        positive  = p + content m_a + competition a (p - q)
        reference = -content m_a + competition (1 - a)(p - q)

    ``positive`` goes to the coefficient fields (``coefficient_outside``
    counts it outside [0, 1]). Other references, the projection and the
    bound are not included.
    """
    weighted = difference.mul(competition)
    image = weighted.add(mass).neg_().add_(1.0)
    content_part = mass.mul(1.0 - anchor).add_(ref_mass, alpha=anchor).mul_(content)
    positive = weighted.mul(anchor).add_(mass).add_(content_part)
    reference = weighted.mul_(1.0 - anchor).sub_(content_part)
    del content_part
    diag[DIAG[prefix + "coefficient_samples"]] += positive.numel()
    diag[DIAG[prefix + "coefficient_outside"]] += ((positive < 0) | (positive > 1)).sum()
    for name, value in (("coefficient", positive), ("image_coefficient", image),
                        ("reference_coefficient", reference)):
        index = DIAG[prefix + name + "_min"]
        diag[index] = torch.minimum(diag[index], value.amin().double())
        index = DIAG[prefix + name + "_max"]
        diag[index] = torch.maximum(diag[index], value.amax().double())


def diag_baseline(diag: torch.Tensor, base: torch.Tensor, tokens: Optional[int] = None) -> None:
    """Count ``base`` in the guided population.

    ``tokens`` defaults to the rows of a (..., tokens, features) layout; pass
    it for a per-head (batch, heads, tokens, head_dim) layout.
    """
    diag[DIAG["tokens"]] += base.numel() // max(1, base.shape[-1]) if tokens is None else tokens
    diag[DIAG["elements"]] += base.numel()
    diag[DIAG["base_sq"]] += sq_sum(base)


def sq_sum(x: torch.Tensor) -> torch.Tensor:
    """FP64 sum of squares via FP32 norms over the last axis (no FP64 copy)."""
    return torch.linalg.vector_norm(x, dim=-1).double().square().sum()


# Startup default for legacy callers and workflows without an explicit policy.
FUSION = os.environ.get("SLRD_ASAG_FUSION", "off").lower()


def resolve_fusion_policy(policy: str) -> str:
    """Resolve an immutable request; backend/operand guards still decide dispatch."""
    if policy == "inherit":
        return FUSION if FUSION in ("bound", "full") else "off"
    if policy in ("auto", "full"):
        return "full"
    if policy == "bound":
        return "bound"
    if policy == "eager":
        return "off"
    raise ValueError(f"fusion_policy must be one of {', '.join(FUSION_POLICIES)}")


@lru_cache(maxsize=1)
def _load_fusion():
    try:
        mod = importlib.import_module(f"{__package__}.krea2_asag_triton" if __package__ else "krea2_asag_triton")
        if mod.supported():
            return mod
    except (ImportError, OSError) as exc:
        logging.warning("ASAG fusion unavailable: %s", exc)
    return None


@lru_cache(maxsize=32)
def _fusion_backend_rejection(reason):
    logging.info("ASAG fusion backend unavailable: %s", reason)


def fusion_backend(x, spec):
    if spec.effective_fusion not in ("bound", "full"):
        return None
    if x.device.type != "cuda" or torch.version.hip:
        reason = "requires NVIDIA CUDA"
    elif torch.is_grad_enabled():
        reason = "gradient recording enabled"
    elif torch.are_deterministic_algorithms_enabled():
        reason = "deterministic algorithms enabled"
    elif spec.normalization not in ("correction_l1", "correction_l2"):
        reason = "unsupported normalization"
    elif not 0.01 <= spec.limit <= 10.0:
        reason = "correction limit outside supported range"
    elif torch.compiler.is_compiling():
        reason = "torch compiler active"
    else:
        with torch.cuda.device(x.device):
            if torch.cuda.is_current_stream_capturing():
                reason = "CUDA graph capture active"
            elif torch.cuda.get_device_capability(x.device)[0] < 8:
                reason = "requires SM80 or newer"
            else:
                backend = _load_fusion()
                if backend is not None:
                    return backend
                reason = "Triton backend import or version qualification failed"
    _fusion_backend_rejection(reason)
    return None


def _norm(x: torch.Tensor, order: int) -> torch.Tensor:
    return torch.linalg.vector_norm(x, ord=order, dim=-1, keepdim=True)


# Rows whose largest magnitude lies in [2**-56, 2**56] (or is zero) keep the
# plain FP32 norms: squares stay normal and sums of up to 2**16 of them stay
# finite. Other rows are bounded through exactly power-of-two-scaled norms.
_PLAIN_PEAK_LOW = 2.0 ** -56
_PLAIN_PEAK_HIGH = 2.0 ** 56


def _pow2(exponent: torch.Tensor) -> torch.Tensor:
    """Exact FP32 ``2 ** exponent`` for integer exponents in [-126, 127]."""
    return torch.bitwise_left_shift(exponent.to(torch.int32) + 127, 23).view(torch.float32)


def _scaled_norm(x: torch.Tensor, order: int):
    """``(norm, exponent, peak)`` per row with ``||x|| = norm * 2**exponent``.

    ``x`` is multiplied by ``2**-exponent`` (``max |x| < 2**exponent``) in two
    exact power-of-two steps before the norm, so ``norm`` is finite for every
    finite ``x``, and zero only for a zero row.
    """
    low, high = torch.aminmax(x, dim=-1, keepdim=True)
    peak = torch.maximum(high, low.neg())
    exponent = torch.frexp(peak).exponent
    half = torch.div(exponent, 2, rounding_mode="floor")
    scaled = x * _pow2(-half)
    scaled.mul_(_pow2(half - exponent))
    return _norm(scaled, order), exponent, peak


def _bound_factor(base: torch.Tensor, correction: torch.Tensor, order: int, limit: float) -> torch.Tensor:
    """``min(1, limit ||B|| / ||C||)`` per row (1 where ``C == 0``), for any finite B and C.

    Rows whose peaks lie in the plain range keep the previous FP32 arithmetic
    bit for bit; other rows (where a plain FP32 norm can overflow or
    underflow) use power-of-two-scaled norms.
    """
    plain_limit = _norm(base, order).mul_(limit)
    plain_size = _norm(correction, order)
    # r = min(1, limit / ||C||). ||C|| == 0 gives r == 1 and an exact
    # identity; ||B|| == 0 with ||C|| > 0 gives r == 0 (nothing injected).
    plain = torch.where(plain_size > 0, plain_limit / plain_size.clamp_min(_TINY),
                        torch.ones_like(plain_size)).clamp_max_(1.0)
    del plain_limit, plain_size
    base_norm, base_exp, base_peak = _scaled_norm(base, order)
    size, size_exp, size_peak = _scaled_norm(correction, order)

    def in_range(peak):
        return (peak == 0) | ((peak >= _PLAIN_PEAK_LOW) & (peak <= _PLAIN_PEAK_HIGH))

    use_plain = in_range(base_peak) & in_range(size_peak)
    # Scaled norms of non-zero rows lie in [0.5, features]; past a power-of-two
    # gap of 160 the factor is 1 or below the smallest FP32 value either way.
    ratio = base_norm.mul_(limit).div_(size.clamp_min(_TINY))
    gap = (base_exp - size_exp).clamp_(-160, 160)
    half = torch.div(gap, 2, rounding_mode="floor")
    ratio.mul_(_pow2(half)).mul_(_pow2(gap - half))
    scaled = torch.where(size > 0, ratio, torch.ones_like(ratio)).clamp_max_(1.0)
    return torch.where(use_plain, plain, scaled)


def _parallel_coefficient(correction: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
    dot = (correction * base).sum(-1, keepdim=True)
    energy = (base * base).sum(-1, keepdim=True)
    live = energy > ENERGY_FLOOR
    return torch.where(live, dot / torch.where(live, energy, torch.ones_like(energy)), torch.zeros_like(dot))


def attribution_supported(spec: CorrectionSpec) -> bool:
    """Whether the delivered correction is a per-token linear map of the pre-projection correction."""
    return spec.normalization != "legacy_nag"


def apply_correction(base: torch.Tensor, correction: torch.Tensor, spec: CorrectionSpec,
                     diag: Optional[torch.Tensor] = None,
                     components: Optional[tuple] = None) -> torch.Tensor:
    """Inject ``correction`` into ``base`` (both FP32 (..., tokens, features)).

    ``correction`` may be modified in place. Returns the FP32 result. Exact
    identities: a zero correction returns ``base`` exactly for every
    normalization; ``legacy_nag`` with ``alpha = 0`` returns ``base``; the
    neutral projection leaves ``correction`` unchanged.

    ``components`` (diagnostics only, with ``diag``): ``(global, concept)``
    pre-projection parts that sum to ``correction``. For correction_l1/l2
    and none the bounded correction is ``L_t(correction)``, where ``L_t``
    is the per-token linear map fixed by the realized projection sign and
    bound factor (the factor is held fixed: the attribution decomposes the
    realized map, not the bound's dependence on the correction). ``L_t`` of
    each part is accumulated; in exact arithmetic they sum to the bounded
    correction, and the FP32 residual of that sum is accumulated as
    ``delivered_residual_sq``. Neither is the realized displacement
    ``out - base``, which also contains the rounding of the addition
    (``correction_sq``; its difference from the bounded correction is
    ``displacement_residual_sq``). The output is unchanged.
    """
    attribute = components is not None and diag is not None and attribution_supported(spec)
    expansive_sign = None
    if diag is not None:
        diag[DIAG["pre_projection_sq"]] += sq_sum(correction)
    if spec.project and (not spec.projection_identity or diag is not None):
        coef = _parallel_coefficient(correction, base)
        if attribute and spec.one_sided:
            expansive_sign = coef > 0
        if diag is not None:
            parallel = base * coef
            diag[DIAG["parallel_sq"]] += sq_sum(parallel)
            diag[DIAG["orthogonal_sq"]] += sq_sum(correction - parallel)
            positive = coef > 0
            diag[DIAG["expansive_sq"]] += sq_sum(parallel * positive)
            diag[DIAG["contractive_sq"]] += sq_sum(parallel * (coef < 0))
            del parallel, positive
        if not spec.projection_identity:
            o = spec.orthogonal
            if not spec.one_sided:
                # o * (C - P) + p * P == o * C + (p - o) * P  (symmetric; unchanged arithmetic)
                parallel = base * coef
                p = spec.parallel * spec.expansive
                if o != 1.0:
                    correction.mul_(o)
                if p != o:
                    correction.add_(parallel, alpha=p - o)
                del parallel
            else:
                # o * C + (s(k) - o) * k * B with s(k) = parallel * (expansive | contractive)
                scale = torch.where(coef > 0, spec.parallel * spec.expansive, spec.parallel * spec.contractive)
                if o != 1.0:
                    correction.mul_(o)
                correction.addcmul_(base, coef.mul_(scale.sub_(o)))
                del scale
        del coef
    if diag is not None:
        diag[DIAG["pre_bound_sq"]] += sq_sum(correction)

    norm = spec.normalization
    if norm == "legacy_nag":
        guided = correction.add_(base)
        base_n = _norm(base, 1).clamp_min_(torch.finfo(torch.float32).eps)
        guided_n = _norm(guided, 1).clamp_min_(torch.finfo(torch.float32).eps)
        factor = base_n.mul_(spec.tau).div_(guided_n).clamp_max_(1.0)
        del guided_n
        bounded = guided.mul_(factor).sub_(base).mul_(spec.alpha)
    elif norm == "none":
        factor = None
        bounded = correction
    else:
        order = 1 if norm == "correction_l1" else 2
        if spec.effective_fusion in ("bound", "full") and diag is None:
            backend = fusion_backend(base, spec)
            if backend is not None:
                result = backend.try_bound(base, correction, order, spec.limit)
                if result is not None:
                    return result
        factor = _bound_factor(base, correction, order, spec.limit)
        bounded = correction.mul_(factor)
    # The addition is performed in place below (same operations as without
    # diagnostics); the bounded tensor is copied only for diagnostics.
    measured = bounded.clone() if diag is not None else None
    result = bounded.add_(base)
    if diag is not None:
        tokens = base.numel() // max(1, base.shape[-1])
        diag[DIAG["correction_tokens"]] += tokens
        diag[DIAG["correction_elements"]] += base.numel()
        displacement = result - base
        diag[DIAG["correction_sq"]] += sq_sum(displacement)
        diag[DIAG["bounded_sq"]] += sq_sum(measured)
        diag[DIAG["displacement_residual_sq"]] += sq_sum(displacement.sub_(measured))
        del displacement
        if factor is None:
            diag[DIAG["factor_sum"]] += tokens
        else:
            diag[DIAG["factor_sum"]] += factor.double().sum()
            diag[DIAG["clipped"]] += (factor < 1.0).sum()
        if attribute:
            parts = [_delivered_part(base, part, spec, expansive_sign, factor) for part in components]
            diag[DIAG["delivered_elements"]] += base.numel()
            diag[DIAG["delivered_global_sq"]] += sq_sum(parts[0])
            diag[DIAG["delivered_concept_sq"]] += sq_sum(parts[1])
            diag[DIAG["delivered_dot"]] += (parts[0] * parts[1]).sum(-1).double().sum()
            diag[DIAG["delivered_residual_sq"]] += sq_sum(parts[0].add_(parts[1]).sub_(measured))
            del parts
        del measured
    return result


def apply_independent(base: torch.Tensor, global_c: torch.Tensor, concept_c: torch.Tensor, spec: CorrectionSpec,
                      diag: Optional[torch.Tensor] = None) -> torch.Tensor:
    """``B + bound(C_global) + bound(C_concept)``, each projected and bounded relative to ``B`` on its own.

    The result is computed as ``(apply(B, C_g) - B) + apply(B, C_c)`` with or without ``diag``.
    With ``diag`` the rows join the ``independent_*`` population (one token population; per-term
    projection and bound statistics) and the delivered attribution (the two bounded corrections as
    realized: ``apply(B, C) - B``); the pooled correction population is not touched.
    """
    if diag is None:
        return apply_correction(base, global_c, spec).sub_(base).add_(apply_correction(base, concept_c, spec))
    applied = []
    for kind, correction in (("global", global_c), ("concept", concept_c)):
        part = new_diagnostics(base.device)
        applied.append(apply_correction(base, correction, spec, part))
        for name in ("pre_projection_sq", "pre_bound_sq", "bounded_sq", "factor_sum", "clipped"):
            diag[DIAG[f"independent_{kind}_{name}"]] += part[DIAG[name]]
    delivered_g = applied[0].sub_(base)
    delivered_c = applied[1] - base
    # The same operations as without diagnostics: (apply_g - B) + apply_c.
    result = delivered_g.clone().add_(applied[1])
    tokens = base.numel() // max(1, base.shape[-1])
    joint = delivered_g + delivered_c
    displacement = result - base
    diag[DIAG["independent_tokens"]] += tokens
    diag[DIAG["independent_elements"]] += base.numel()
    diag[DIAG["independent_correction_sq"]] += sq_sum(displacement)
    diag[DIAG["independent_bounded_sq"]] += sq_sum(joint)
    diag[DIAG["independent_displacement_residual_sq"]] += sq_sum(displacement.sub_(joint))
    diag[DIAG["delivered_elements"]] += base.numel()
    diag[DIAG["delivered_global_sq"]] += sq_sum(delivered_g)
    diag[DIAG["delivered_concept_sq"]] += sq_sum(delivered_c)
    diag[DIAG["delivered_dot"]] += (delivered_g * delivered_c).sum(-1).double().sum()
    diag[DIAG["delivered_residual_sq"]] += sq_sum(joint.sub_(result - base))
    return result


def _delivered_part(base, part, spec, positive, factor):
    """``L_t(part)``: the realized projection and bound of one token applied to one part (linear)."""
    out = part.clone()
    if spec.project and not spec.projection_identity:
        k = _parallel_coefficient(part, base)
        o = spec.orthogonal
        if not spec.one_sided:
            scale = spec.parallel * spec.expansive - o
        else:
            scale = torch.where(positive, spec.parallel * spec.expansive, spec.parallel * spec.contractive) - o
        out.mul_(o).addcmul_(base, k * scale)
    if factor is not None:
        out.mul_(factor)
    return out


def decomposed_contrast(image: torch.Tensor, text: torch.Tensor, mass: torch.Tensor,
                        ref_text: torch.Tensor, ref_mass: torch.Tensor,
                        content: float, competition: float,
                        diag: Optional[torch.Tensor] = None,
                        mass_difference: Optional[torch.Tensor] = None,
                        basis: str = "symmetric", diag_prefix: Optional[str] = None,
                        anchor: Optional[float] = None) -> torch.Tensor:
    """Weighted decomposition of ``A_pos - A_ref`` per head in a chosen basis.

    With image-key attention ``I``, positive and reference text-key attention
    ``T`` and ``R``, and their joint text masses ``p`` and ``q``::

        A_pos = I + p (T - I),  A_ref = I + q (R - I)

        symmetric:          content     = m (T - R),  m = (p + q) / 2
                            competition = (p - q) ((T + R) / 2 - I)
        positive_anchored:  content     = q (T - R)
                            competition = (p - q) (T - I)
        continuous (a):     content     = ((1 - a) p + a q) (T - R)
                            competition = (p - q) (a T + (1 - a) R - I)

        A_pos - A_ref = content + competition      (exact, every basis)

    ``continuous`` needs ``anchor`` = a in [0.5, 1]; its endpoints run the
    symmetric (a = 0.5) and positive-anchored (a = 1) arithmetic exactly.

    The positive-anchored competition term contains no reference value
    output ``R`` (it still depends on the reference through ``q``).

    Returns ``content * content_term + competition * competition_term`` in
    FP32. Inputs are (B, H, tokens, D) (masses (B, H, tokens, 1)).
    ``mass_difference`` replaces ``mass - ref_mass`` (same shape as the
    masses); pass ``text_mass_difference`` to keep the competition
    coefficient's relative accuracy for nearly equal masses. ``ref_text`` is
    not read when the result does not depend on it (positive-anchored
    competition only, without diagnostics); it may then be None. With
    ``diag``, the pooled decomposition fields and, with ``diag_prefix``, the
    reference's own fields (including the other basis's competition
    direction, diagnostics only) are accumulated.
    """
    basis, anchor = resolve_basis(basis, anchor)
    if basis == "continuous":
        return _continuous_contrast(image, text, mass, ref_text, ref_mass, content, competition, diag,
                                    mass_difference, diag_prefix, anchor)
    anchored = basis == "positive_anchored"
    difference = mass - ref_mass if mass_difference is None else mass_difference

    def content_weight():
        return ref_mass if anchored else mass.add(ref_mass).mul_(0.5)

    def competition_feature(positive_anchored):
        if positive_anchored:
            return text - image
        return text.add(ref_text).mul_(0.5).sub_(image)

    # Without diagnostics, do not allocate or evaluate the unused full-size
    # feature term. Both text partitions are still needed for symmetric
    # competition; positive-anchored competition needs only T and I.
    if diag is None:
        if content == 0.0:
            return competition_feature(anchored).mul_(difference).mul_(competition)
        if competition == 0.0:
            return (text - ref_text).mul_(content_weight()).mul_(content)
    content_term = (text - ref_text).mul_(content_weight())
    competition_term = competition_feature(anchored).mul_(difference)
    if diag is not None:
        content_sq, competition_sq = sq_sum(content_term), sq_sum(competition_term)
        diag[DIAG["content_sq"]] += content_sq
        diag[DIAG["competition_sq"]] += competition_sq
        diag[DIAG["content_competition"]] += (content_term * competition_term).sum(-1).double().sum()
        diag[DIAG["decomposed_samples"]] += content_term.numel()
        if diag_prefix is not None:
            diag[DIAG[diag_prefix + "decomposed_elements"]] += content_term.numel()
            diag[DIAG[diag_prefix + "content_sq"]] += content_sq
            diag[DIAG[diag_prefix + "competition_sq"]] += competition_sq
            alternate = competition_feature(not anchored).mul_(difference)
            diag[DIAG[diag_prefix + "alternate_competition_sq"]] += sq_sum(alternate)
            diag[DIAG[diag_prefix + "competition_alternate_dot"]] += (
                (alternate * competition_term).sum(-1).double().sum())
            del alternate
    if content != 1.0:
        content_term.mul_(content)
    return content_term.add_(competition_term, alpha=competition)


def _continuous_contrast(image, text, mass, ref_text, ref_mass, content, competition, diag,
                         mass_difference, diag_prefix, anchor):
    """Interior continuous basis (0.5 < a < 1); see ``decomposed_contrast``.

    The competition feature ``a T + (1 - a) R - I`` reads ``R``, so the
    reference value output is required whenever this basis is evaluated.
    """
    difference = mass - ref_mass if mass_difference is None else mass_difference

    def content_weight():
        return mass.mul(1.0 - anchor).add_(ref_mass, alpha=anchor)

    def competition_feature():
        return torch.lerp(ref_text, text, anchor).sub_(image)

    if diag is None:
        if content == 0.0:
            return competition_feature().mul_(difference).mul_(competition)
        if competition == 0.0:
            return (text - ref_text).mul_(content_weight()).mul_(content)
    content_term = (text - ref_text).mul_(content_weight())
    competition_term = competition_feature().mul_(difference)
    if diag is not None:
        content_sq, competition_sq = sq_sum(content_term), sq_sum(competition_term)
        diag[DIAG["content_sq"]] += content_sq
        diag[DIAG["competition_sq"]] += competition_sq
        diag[DIAG["content_competition"]] += (content_term * competition_term).sum(-1).double().sum()
        diag[DIAG["decomposed_samples"]] += content_term.numel()
        if diag_prefix is not None:
            diag[DIAG[diag_prefix + "decomposed_elements"]] += content_term.numel()
            diag[DIAG[diag_prefix + "content_sq"]] += content_sq
            diag[DIAG[diag_prefix + "competition_sq"]] += competition_sq
            # Diagnostic-only directions, one at a time: symmetric, then positive-anchored.
            for field, dot, make in (
                    ("alternate_competition_sq", "competition_alternate_dot",
                     lambda: text.add(ref_text).mul_(0.5).sub_(image)),
                    ("anchored_competition_sq", "competition_anchored_dot", lambda: text - image)):
                other = make().mul_(difference)
                diag[DIAG[diag_prefix + field]] += sq_sum(other)
                diag[DIAG[diag_prefix + dot]] += (other * competition_term).sum(-1).double().sum()
                del other
    if content != 1.0:
        content_term.mul_(content)
    return content_term.add_(competition_term, alpha=competition)


def token_step(per_token_elements: int, chunk_elements: int = CHUNK_ELEMENTS) -> int:
    return max(1, chunk_elements // max(1, per_token_elements))


# ---------------------------------------------------------------------------
# Resolution diagnostics: per-(block, head) image-query partition statistics
# ---------------------------------------------------------------------------
# Sums over (batch row, image token) samples of one evaluation. LSEs are in
# natural-log logit units; "lme" is the log-mean-exp L - log(N) of a
# partition, so L = log(N) + lme separates the cardinality term from the
# score distribution. logit = L_T - L_I is the native log-odds of text
# attention; logit_eff adds the applied text-key offset. Probabilities,
# log-odds and LSEs are accumulated separately (their means are not
# interchangeable).
RES_FIELDS = (
    "count",
    "lse_image", "lse_image_sq", "lse_text", "lse_text_sq",
    "logit", "logit_sq", "logit_eff",
    "mass", "mass_sq", "mass_eff",
)
RES = {name: i for i, name in enumerate(RES_FIELDS)}
# Per text-reference stream (zero where that reference is not evaluated: a
# reference partition exists only where its correction coefficient is > 0).
REF_FIELDS = (
    "count", "lse_ref", "lse_ref_sq", "logit_ref", "mass_ref", "mass_ref_eff", "diff_eff", "diff_eff_sq",
)
REF = {name: i for i, name in enumerate(REF_FIELDS)}
# Histogram of the native per-(token, head) log-odds, per block; values
# outside [lo, hi) go to the edge bins.
RES_HIST_RANGE = (-24.0, 8.0)
RES_HIST_BINS = 64
# Spatial summary: a RES_GRID x RES_GRID grid of normalized query positions,
# per block, averaged over heads: count, logit, lse_text, lse_image.
RES_GRID = 4
RES_SPATIAL_FIELDS = ("count", "logit", "lse_text", "lse_image")
# Route of each measured block, against the same evaluation with resolution
# diagnostics off: "operator" runs the same partitioned path it would run
# anyway; "measurement_only" has no operator and would run its native route
# (its output is the exact partition recombination of native attention, not
# the native kernel's); "rerouted_operator" has an operator that the
# unmeasured evaluation would execute through its backend (execution=auto
# without another partition consumer).
RES_ROUTES = ("operator", "measurement_only", "rerouted_operator")
# 4: correction records carry the independent-budget population (wider DIAG_FIELDS vector).
RESOLUTION_RECORD_VERSION = 4


def resolution_bins(img_ids: torch.Tensor, grid: int = RES_GRID):
    """(bins, grid_hw) on the ids' device, without host synchronization.

    ``img_ids`` is Krea 2's (batch, tokens, 3) position tensor of the
    generated image (axis 1 row, axis 2 column). Every batch row has the same
    grid, so row 0 defines it. ``bins`` holds each token's flat spatial bin.
    """
    rows, cols = img_ids[0, :, 1], img_ids[0, :, 2]
    height = rows.amax() + 1
    width = cols.amax() + 1
    r = torch.div(rows * grid, height, rounding_mode="floor").clamp_(0, grid - 1)
    c = torch.div(cols * grid, width, rounding_mode="floor").clamp_(0, grid - 1)
    return (r * grid + c).long(), torch.stack((height, width)).double()


def _histogram(values: torch.Tensor) -> torch.Tensor:
    """Counts of ``values`` (FP32) in the RES_HIST bins, edge bins clamped; FP64, no host sync.

    ``torch.histc`` with explicit bounds bins in shared memory without a host
    read; under strict deterministic algorithms (no ``warn_only``) the
    deterministic ``scatter_add_`` path is used instead.
    """
    lo, hi = RES_HIST_RANGE
    flat = values.reshape(-1).clamp(lo, hi)
    if torch.are_deterministic_algorithms_enabled() and not torch.is_deterministic_algorithms_warn_only_enabled():
        width = (hi - lo) / RES_HIST_BINS
        index = flat.sub(lo).div_(width).floor_().clamp_(0, RES_HIST_BINS - 1).long()
        return torch.zeros(RES_HIST_BINS, dtype=torch.float64, device=values.device).scatter_add_(
            0, index, torch.ones_like(index, dtype=torch.float64))
    # FP32 counts are exact below 2**24 per call (one chunk of one block).
    return torch.histc(flat, bins=RES_HIST_BINS, min=lo, max=hi).double()


class ResolutionRecord:
    """On-device statistics of one evaluation; transferred to the host in one copy.

    ``stats`` (blocks, heads, RES_FIELDS): image-query partition statistics.
    ``refs`` (blocks, heads, references, REF_FIELDS): per text-reference stream.
    ``correction`` (blocks, DIAG_FIELDS): the injected correction of each
    block, measured where it is formed (baseline, pre-projection,
    pre-bound and bounded correction squares, bound activations).
    ``hist`` (blocks, bins): native log-odds histogram. ``spatial``
    (blocks, grid cells, RES_SPATIAL_FIELDS): head-summed statistics by
    normalized query position.
    """

    def __init__(self, meta: dict, blocks: int, heads: int, device, bins=None, grid_hw=None, references=()):
        self.meta = dict(meta)
        self.references = tuple(references)
        self.meta["references"] = list(self.references)
        self.stats = torch.zeros((blocks, heads, len(RES_FIELDS)), dtype=torch.float64, device=device)
        self.refs = torch.zeros((blocks, heads, len(self.references), len(REF_FIELDS)), dtype=torch.float64,
                                device=device)
        self.correction = torch.zeros((blocks, len(DIAG_FIELDS)), dtype=torch.float64, device=device)
        self.hist = torch.zeros((blocks, RES_HIST_BINS), dtype=torch.float64, device=device)
        self.spatial = torch.zeros((blocks, RES_GRID * RES_GRID, len(RES_SPATIAL_FIELDS)), dtype=torch.float64,
                                   device=device)
        self.bins = bins
        self.grid_hw = grid_hw
        self.routes = {}        # block -> RES_ROUTES entry
        self.coefficients = {}  # (block, reference) -> correction strength x schedule x operator weight

    def note_route(self, block: int, route: str) -> None:
        if route not in RES_ROUTES:
            raise ValueError(f"unknown resolution-record route {route!r}")
        previous = self.routes.setdefault(block, route)
        if previous != route:
            raise RuntimeError(f"block {block} was measured on two routes in one evaluation")

    def note_coefficient(self, block: int, reference: str, value: float) -> None:
        self.coefficients[(block, reference)] = float(value)

    def accumulate(self, block: int, lse_text, lse_image, log_offset: float, token_slice, lse_refs=None) -> None:
        """Add one chunk: (B, H, c) LSEs of image queries ``token_slice`` of ``block``.

        ``lse_refs``: {reference kind: (B, H, c) LSE} of the evaluated text references.
        """
        st = self.stats[block]
        lt, li = lse_text.float(), lse_image.float()
        logit = lt - li
        mass = torch.sigmoid(logit)
        eff = logit + log_offset if log_offset else logit
        mass_eff = torch.sigmoid(eff) if log_offset else mass

        def put(target, index, value):
            # FP64 accumulation (per-chunk temporaries; the chunk bounds their size).
            target[:, index] += value.sum(dim=(0, 2), dtype=torch.float64)

        st[:, RES["count"]] += lt.shape[0] * lt.shape[2]
        for name, value in (("lse_image", li), ("lse_image_sq", li.square()), ("lse_text", lt),
                            ("lse_text_sq", lt.square()), ("logit", logit), ("logit_sq", logit.square()),
                            ("logit_eff", eff), ("mass", mass), ("mass_sq", mass.square()),
                            ("mass_eff", mass_eff)):
            put(st, RES[name], value)
        for kind, lse_ref in (lse_refs or {}).items():
            if kind not in self.references:
                raise RuntimeError(f"resolution record has no reference stream {kind!r}")
            rf = self.refs[block, :, self.references.index(kind)]
            lr = lse_ref.float()
            logit_ref = lr - li
            rf[:, REF["count"]] += lr.shape[0] * lr.shape[2]
            diff = text_mass_difference(lt, lr, li, log_offset)
            for name, value in (("lse_ref", lr), ("lse_ref_sq", lr.square()), ("logit_ref", logit_ref),
                                ("mass_ref", torch.sigmoid(logit_ref)),
                                ("mass_ref_eff", torch.sigmoid(logit_ref + log_offset) if log_offset
                                 else torch.sigmoid(logit_ref)),
                                ("diff_eff", diff), ("diff_eff_sq", diff.square())):
                put(rf, REF[name], value)
            del lr, logit_ref, diff
        self.hist[block] += _histogram(logit)
        if self.bins is not None:
            # Head- and batch-summed per-token values, reduced into the grid
            # cells by a one-hot product (no atomics).
            bins = self.bins[token_slice]
            cells = (bins.unsqueeze(-1) == torch.arange(RES_GRID * RES_GRID, device=bins.device)).to(torch.float64)
            per_token = torch.stack((
                torch.full((lt.shape[2],), float(lt.shape[0] * lt.shape[1]), dtype=torch.float64, device=lt.device),
                logit.sum(dim=(0, 1), dtype=torch.float64), lt.sum(dim=(0, 1), dtype=torch.float64),
                li.sum(dim=(0, 1), dtype=torch.float64)), dim=-1)
            self.spatial[block] += cells.transpose(0, 1) @ per_token
            del cells, per_token

    def correction_slot(self, block: int) -> torch.Tensor:
        """The DIAG_FIELDS accumulator of ``block`` (a view; pass to ``apply_correction``)."""
        return self.correction[block]

    def to_host(self) -> dict:
        """Host copy of the record: every tensor in one device-to-host transfer."""
        parts = [self.stats, self.refs, self.correction, self.hist, self.spatial]
        if self.grid_hw is not None:
            parts.append(self.grid_hw.to(torch.float64))
        flat = torch.cat([t.reshape(-1) for t in parts]).cpu()
        host, offset = [], 0
        for t in parts:
            host.append(flat[offset:offset + t.numel()].reshape(t.shape))
            offset += t.numel()
        meta = dict(self.meta)
        if self.grid_hw is not None:
            meta["grid_hw"] = tuple(int(v) for v in host[5].tolist())
        blocks = sorted(self.routes)
        meta["block_routes"] = {int(b): self.routes[b] for b in blocks}
        meta["measurement_only_blocks"] = [int(b) for b in blocks if self.routes[b] == "measurement_only"]
        # Blocks whose execution differs from the unmeasured evaluation: output parity needs none.
        meta["rerouted_blocks"] = [int(b) for b in blocks if self.routes[b] != "operator"]
        meta["coefficients"] = {f"{kind}:{block}": value for (block, kind), value in sorted(self.coefficients.items())}
        return {"version": RESOLUTION_RECORD_VERSION, "meta": meta, "fields": RES_FIELDS, "stats": host[0],
                "ref_fields": REF_FIELDS, "refs": host[1], "correction_fields": DIAG_FIELDS,
                "correction": host[2], "hist": host[3], "hist_range": RES_HIST_RANGE,
                "spatial_fields": RES_SPATIAL_FIELDS, "spatial": host[4], "grid": RES_GRID,
                "blocks_measured": blocks}


def summarize_resolution(host: dict) -> dict:
    """Scalar summary of one transferred record (means over their own populations)."""
    st = host["stats"]
    count = st[..., RES["count"]].clamp_min(1.0)
    meta = host["meta"]
    n_img, n_txt = meta["image_tokens"], meta["text_tokens"]

    def mean(name):
        return (st[..., RES[name]].sum() / st[..., RES["count"]].sum().clamp_min(1.0)).item()

    measured = st[..., RES["count"]].sum(-1) > 0
    per_block = (st[..., RES["logit"]].sum(-1) / count.sum(-1))[measured]
    lse_image, lse_text = mean("lse_image"), mean("lse_text")
    out = {
        "lse_image": lse_image, "lme_image": lse_image - math.log(n_img),
        "lse_text": lse_text, "lme_text": lse_text - math.log(n_txt),
        "logit": mean("logit"), "logit_eff": mean("logit_eff"),
        "mass": mean("mass"), "mass_eff": mean("mass_eff"),
        "logit_block_min": per_block.min().item() if per_block.numel() else float("nan"),
        "logit_block_max": per_block.max().item() if per_block.numel() else float("nan"),
        "measurement_only_blocks": len(meta.get("measurement_only_blocks", ())),
        "rerouted_blocks": len(meta.get("rerouted_blocks", ())),
    }
    head_means = (st[..., RES["logit"]] / count)[measured]
    out["logit_head_std"] = head_means.std().item() if head_means.numel() > 1 else 0.0
    references = {}
    refs = host["refs"]
    tokens = dict(meta.get("reference_streams") or ())
    for index, kind in enumerate(meta.get("references") or ()):
        rf = refs[..., index, :]
        population = rf[..., REF["count"]].sum()
        if population <= 0:
            continue

        def rmean(name):
            return (rf[..., REF[name]].sum() / population).item()

        n_ref = tokens.get(kind) or 0
        lse_ref = rmean("lse_ref")
        diff = rmean("diff_eff")
        entry = {"lse_ref": lse_ref, "lme_ref": lse_ref - math.log(n_ref) if n_ref else float("nan"),
                 "logit_ref": rmean("logit_ref"), "mass_ref": rmean("mass_ref"),
                 "mass_ref_eff": rmean("mass_ref_eff"), "diff_eff": diff,
                 "diff_eff_rms": math.sqrt(max(0.0, rmean("diff_eff_sq")))}
        # Competition-only positive-anchored references, before projection and bound:
        # B + correction = I + [p' + c (p' - q')] (T - I). Per block over its (token, head)
        # samples, then averaged over the blocks where the reference contributes.
        coefficients = [(int(key.split(":")[1]), value) for key, value in (meta.get("coefficients") or {}).items()
                        if key.split(":")[0] == kind]
        terms, mixtures = [], []
        for block, value in coefficients:
            cnt = rf[block, :, REF["count"]].sum()
            if cnt > 0:
                term = value * (rf[block, :, REF["diff_eff"]].sum() / cnt).item()
                # The reference partition covers the same (token, head) samples as the block's own.
                mass_eff = (st[block, :, RES["mass_eff"]].sum() / st[block, :, RES["count"]].sum()).item()
                terms.append(term)
                mixtures.append(mass_eff + term)
        if terms:
            entry["competition_term_mean"] = sum(terms) / len(terms)
            entry["mixture_coefficient_mean"] = sum(mixtures) / len(mixtures)
        references[kind] = entry
    if references:
        out["references"] = references
    c = host["correction"].sum(0)
    d = DIAG
    elements = c[d["elements"]].item()
    corrected = c[d["correction_elements"]].item()
    if elements > 0:
        out["base_rms"] = math.sqrt(c[d["base_sq"]].item() / elements)
    if corrected > 0:
        out["correction_pre_projection_rms"] = math.sqrt(c[d["pre_projection_sq"]].item() / corrected)
        out["correction_pre_bound_rms"] = math.sqrt(c[d["pre_bound_sq"]].item() / corrected)
        out["correction_bounded_rms"] = math.sqrt(c[d["bounded_sq"]].item() / corrected)
        out["correction_rms"] = math.sqrt(c[d["correction_sq"]].item() / corrected)
        out["displacement_residual_rms"] = math.sqrt(c[d["displacement_residual_sq"]].item() / corrected)
        tokens_c = c[d["correction_tokens"]].item()
        out["bound_active_fraction"] = c[d["clipped"]].item() / tokens_c if tokens_c else float("nan")
        out["bound_factor_mean"] = c[d["factor_sum"]].item() / tokens_c if tokens_c else float("nan")
    independent = c[d["independent_elements"]].item()
    if independent > 0:
        tokens_i = c[d["independent_tokens"]].item()
        entry = {"correction_rms": math.sqrt(c[d["independent_correction_sq"]].item() / independent),
                 "bounded_rms": math.sqrt(c[d["independent_bounded_sq"]].item() / independent),
                 "displacement_residual_rms":
                     math.sqrt(c[d["independent_displacement_residual_sq"]].item() / independent)}
        for kind in ("global", "concept"):
            entry[kind] = {
                "pre_projection_rms": math.sqrt(c[d[f"independent_{kind}_pre_projection_sq"]].item() / independent),
                "pre_bound_rms": math.sqrt(c[d[f"independent_{kind}_pre_bound_sq"]].item() / independent),
                "bounded_rms": math.sqrt(c[d[f"independent_{kind}_bounded_sq"]].item() / independent),
                "bound_active_fraction": c[d[f"independent_{kind}_clipped"]].item() / tokens_i,
                "bound_factor_mean": c[d[f"independent_{kind}_factor_sum"]].item() / tokens_i}
        out["independent_budget"] = entry
    hist = host["hist"].sum(0)
    total = hist.sum().item()
    if total > 0:
        lo, hi = host["hist_range"]
        width = (hi - lo) / hist.numel()
        cdf = hist.cumsum(0) / total
        for q in (0.1, 0.5, 0.9):
            index = int(torch.searchsorted(cdf, torch.tensor(q, dtype=cdf.dtype)).item())
            out[f"logit_q{int(q * 100)}"] = lo + (index + 0.5) * width
    return out
