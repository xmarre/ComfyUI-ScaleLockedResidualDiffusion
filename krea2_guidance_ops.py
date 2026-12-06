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
            if not math.isfinite(multiplier) or multiplier < 0.0:
                raise ValueError("block multipliers must be finite and >= 0")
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
    the smoothstep ``3u^2 - 2u^3``. A one-point window (start == end) has
    weight 1. The caller checks window membership.
    """
    if schedule == "constant":
        return 1.0
    if schedule not in SIGMA_SCHEDULES:
        raise ValueError(f"unknown sigma schedule {schedule!r}")
    span = start - end
    u = 1.0 if span <= 0.0 else min(1.0, max(0.0, (sigma - end) / span))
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


def _self_check(kernel: LSEKernel, device, dtype, head_dim: int) -> Optional[str]:
    """Verify output and LSE convention of a fused kernel on this device.

    Runs once per (kernel, device, dtype, head_dim) on a tiny problem against
    the FP64 definition, so an unexpected LSE convention (base-2, unscaled,
    padded) can never silently enter a production computation.
    """
    g = torch.Generator(device="cpu").manual_seed(1234)
    shapes = ((1, 2, 5, head_dim), (1, 2, 7, head_dim))
    q = torch.randn(*shapes[0], generator=g).to(device=device, dtype=dtype)
    k = torch.randn(*shapes[1], generator=g).to(device=device, dtype=dtype)
    v = torch.randn(*shapes[1], generator=g).to(device=device, dtype=dtype)
    scale = head_dim ** -0.5
    try:
        out, lse = kernel.function(q, k, v, scale)
    except Exception as exc:  # unsupported on this build/device
        return f"{type(exc).__name__}: {exc}"
    logits = torch.matmul(q.double(), k.double().transpose(-1, -2)) * scale
    ref_lse = torch.logsumexp(logits, dim=-1)
    ref_out = torch.matmul(torch.softmax(logits, dim=-1), v.double())
    tol = 1e-3 if dtype == torch.float32 else 3e-2
    if tuple(lse.shape) != tuple(ref_lse.shape):
        return f"unexpected LSE shape {tuple(lse.shape)}"
    if float((lse.double().cpu() - ref_lse.cpu()).abs().max()) > tol * 4:
        return "LSE convention mismatch"
    if float((out.double().cpu() - ref_out.cpu()).abs().max()) > tol * 4:
        return "attention output mismatch"
    return None


def lse_kernel(device: torch.device, dtype: torch.dtype, head_dim: int):
    """Return ``(kernel, failures)``: the first verified fused LSE kernel."""
    key = (device.type, device.index, dtype, head_dim)
    cached = _KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    failures = []
    found = None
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
    """Attention ``(output, lse)`` with a verified kernel; (B, H, L, D) layout."""
    if q.shape[1] != k.shape[1] or k.shape[1] != v.shape[1]:
        raise ValueError("partitioned attention expects expanded (non-grouped) heads")
    scale = q.shape[-1] ** -0.5 if scale is None else float(scale)
    out, lse = kernel.function(q, k, v, scale)
    if lse.dtype != torch.float32:
        lse = lse.float()
    return out, lse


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


# ---------------------------------------------------------------------------
# Per-token correction operators
# ---------------------------------------------------------------------------
NORMALIZATIONS = ("legacy_nag", "correction_l1", "correction_l2", "none")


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
    Projection (``project``) replaces ``C`` by
    ``orthogonal * C_perp + parallel * C_par`` relative to ``B`` before the
    bound, so the bound applies to the correction actually injected.
    """
    normalization: str = "correction_l1"
    limit: float = 1.0
    tau: float = 2.5
    alpha: float = 0.25
    project: bool = False
    orthogonal: float = 1.0
    parallel: float = 1.0

    def __post_init__(self):
        if self.normalization not in NORMALIZATIONS:
            raise ValueError(f"normalization must be one of {', '.join(NORMALIZATIONS)}")

    @property
    def projection_identity(self) -> bool:
        return not self.project or (self.orthogonal == 1.0 and self.parallel == 1.0)


# Diagnostic accumulator slots (one FP64 device vector per pass).
DIAG_FIELDS = (
    "tokens",              # image tokens processed (summed over corrected calls and batch rows)
    "elements",            # feature elements processed
    "base_sq",             # sum B^2
    "reference_sq",        # sum R_global^2 (global reference attention)
    "raw_sq",              # sum (B - R_global)^2 (global raw contrast)
    "correction_sq",       # sum (applied correction)^2 = sum (out - B)^2
    "clipped",             # tokens whose bound factor < 1
    "factor_sum",          # sum of bound factors
    "parallel_sq",         # sum (parallel part of the pre-bound correction)^2
    "orthogonal_sq",       # sum (orthogonal part of the pre-bound correction)^2
    "text_mass_native",    # sum over (token, head) of the native text mass
    "text_mass_adjusted",  # sum over (token, head) of the rebalanced text mass
    "mass_samples",        # (token, head) samples of text mass
    "rebalance_sq",        # sum (B_adjusted - B_native)^2
    "concept_sq",          # sum (B - R_concept)^2
)
DIAG = {name: i for i, name in enumerate(DIAG_FIELDS)}


def new_diagnostics(device) -> torch.Tensor:
    return torch.zeros(len(DIAG_FIELDS), dtype=torch.float64, device=device)


def _norm(x: torch.Tensor, order: int) -> torch.Tensor:
    return torch.linalg.vector_norm(x, ord=order, dim=-1, keepdim=True)


def apply_correction(base: torch.Tensor, correction: torch.Tensor, spec: CorrectionSpec,
                     diag: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Inject ``correction`` into ``base`` (both FP32 (..., tokens, features)).

    ``correction`` may be modified in place. Returns the FP32 result. Exact
    identities: a zero correction returns ``base`` exactly for every
    normalization; ``legacy_nag`` with ``alpha = 0`` returns ``base``.
    """
    if not spec.projection_identity:
        dot = (correction * base).sum(-1, keepdim=True)
        energy = (base * base).sum(-1, keepdim=True)
        # coefficient of the base direction; 0 when ||B|| == 0
        coef = torch.where(energy > 0, dot / energy.clamp_min(_TINY), torch.zeros_like(dot))
        parallel = base * coef
        del dot, energy, coef
        if diag is not None:
            diag[DIAG["parallel_sq"]] += parallel.double().square().sum()
            diag[DIAG["orthogonal_sq"]] += (correction - parallel).double().square().sum()
        # o * (C - P) + p * P == o * C + (p - o) * P
        if spec.orthogonal != 1.0:
            correction.mul_(spec.orthogonal)
        if spec.parallel != spec.orthogonal:
            correction.add_(parallel, alpha=spec.parallel - spec.orthogonal)
        del parallel
    elif diag is not None and spec.project:
        # identity projection: report the decomposition without changing C
        dot = (correction * base).sum(-1, keepdim=True)
        energy = (base * base).sum(-1, keepdim=True)
        coef = torch.where(energy > 0, dot / energy.clamp_min(_TINY), torch.zeros_like(dot))
        parallel = base * coef
        diag[DIAG["parallel_sq"]] += parallel.double().square().sum()
        diag[DIAG["orthogonal_sq"]] += (correction - parallel).double().square().sum()
        del dot, energy, coef, parallel

    norm = spec.normalization
    if norm == "legacy_nag":
        guided = correction.add_(base)
        base_n = _norm(base, 1).clamp_min_(torch.finfo(torch.float32).eps)
        guided_n = _norm(guided, 1).clamp_min_(torch.finfo(torch.float32).eps)
        factor = base_n.mul_(spec.tau).div_(guided_n).clamp_max_(1.0)
        del guided_n
        result = guided.mul_(factor).sub_(base).mul_(spec.alpha).add_(base)
    elif norm == "none":
        factor = None
        result = correction.add_(base)
    else:
        order = 1 if norm == "correction_l1" else 2
        limit = _norm(base, order).mul_(spec.limit)
        size = _norm(correction, order)
        # r = min(1, limit / ||C||). ||C|| == 0 gives r == 1 and an exact
        # identity; ||B|| == 0 with ||C|| > 0 gives r == 0 (nothing injected).
        factor = torch.where(size > 0, limit / size.clamp_min(_TINY), torch.ones_like(size)).clamp_max_(1.0)
        del limit, size
        result = correction.mul_(factor).add_(base)
    if diag is not None:
        tokens = base.numel() // max(1, base.shape[-1])
        diag[DIAG["tokens"]] += tokens
        diag[DIAG["elements"]] += base.numel()
        diag[DIAG["base_sq"]] += base.double().square().sum()
        diag[DIAG["correction_sq"]] += (result - base).double().square().sum()
        if factor is None:
            diag[DIAG["factor_sum"]] += tokens
        else:
            diag[DIAG["factor_sum"]] += factor.double().sum()
            diag[DIAG["clipped"]] += (factor < 1.0).sum()
    return result


def token_step(per_token_elements: int, chunk_elements: int = CHUNK_ELEMENTS) -> int:
    return max(1, chunk_elements // max(1, per_token_elements))
