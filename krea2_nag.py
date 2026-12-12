"""Normalized Attention Guidance (NAG) for ComfyUI's native Krea 2 DiT.

NAG (Chen et al., "Normalized Attention Guidance: Universal Negative Guidance
for Diffusion Models") extrapolates attention outputs away from a negative
text context, bounds the result with an L1 norm ratio and blends it with the
positive attention output:

    guided     = A_pos + phi * (A_pos - A_neg)      = (1 + phi) A_pos - phi A_neg
    ratio      = ||guided||_1 / ||A_pos||_1          (per token, over all heads)
    normalized = guided * min(1, tau / ratio)
    output     = (1 - alpha) * A_pos + alpha * normalized

``phi`` is the extrapolation amount. Implementations that expose the positive
coefficient directly (the official NAG pipelines and ComfyUI's
``NAGuidance`` node call it ``nag_scale``) use ``nag_scale = phi + 1``.

Krea 2 is a single-stream DiT: text and image tokens share every block. This
module keeps ONE image stream. Per block, positive and negative attention use
the same image queries, keys and values, differing only in their text keys and
values; both text streams evolve independently through the native blocks;
only the guided image attention output continues. Implementation:

* A ``post_input`` patch, which native Krea 2 runs after positive text fusion
  and before the block stack, encodes the negative conditioning with the same
  native ``txtfusion``/``txtmlp`` modules and appends the negative text rows
  after the image rows (``[positive text | image | negative text]``). Native
  output selection uses the precomputed positive text length and image token
  count, so it still returns exactly the image rows.
* For that call only, the patch installs an attention override. Every native
  block computes Q/K/V, QK-norm, RoPE, gate, output projection, modulation and
  MLP once for the whole sequence (image work is shared). The override splits
  the attention call into the positive context ``[positive text | image]`` and
  the negative context ``[negative text | image]``, evaluates both with the
  block's own attention backend, applies NAG to the image rows and returns
  ``[positive text | guided image | negative text]`` to the native sigmoid gate
  and output projection.

No transformer code is copied and no forward is replaced. Inactive calls (NAG
outside its sigma window) execute the unmodified native path.

The same owner, input patch and attention override also execute Adaptive
Semantic Attention Guidance (ASAG, ``krea2_asag``) when ``NAGSettings.asag``
is set. Without it every code path below is the legacy NAG implementation.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from types import FunctionType
import sys
import logging
import math
import os
from typing import Any, Optional

import torch


def _sibling(name):
    """Import a sibling module in package and standalone (test) loading."""
    package = __name__.rpartition(".")[0]
    if package:
        import importlib
        return importlib.import_module(f"{package}.{name}")
    from importlib import util
    from pathlib import Path
    module = sys.modules.get(name)
    if module is None:
        spec = util.spec_from_file_location(name, Path(__file__).with_name(name + ".py"))
        module = util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return module


ops = _sibling("krea2_guidance_ops")
asag_config = _sibling("krea2_asag")
semantic = _sibling("krea2_semantic")
spark = _sibling("krea2_spark_attention")

API_VERSION = 1
MODE_EXPLORER_NAG_API = 1
OPTIONS_KEY = "krea2_nag_v1"
STAGE_SCOPES = ("all", "planner_only", "refinement_only", "intermediate_only",
                "planner_and_intermediate", "final_only")
# Keep highres/native as the established owner/companion stage labels.
STAGES = ("planner", "highres", "native", "intermediate", "final")
_REFINEMENT_ROLES = ("highres", "intermediate", "final")
# Conditioning keys whose native Krea 2 meaning is preserved when the
# negative text conditioning is used as the NAG context. Krea 2 ignores the
# pooled output and the text attention mask (text fusion runs unmasked).
_BENIGN_COND_KEYS = frozenset({"pooled_output", "attention_mask"})
# FP32 elements per NAG temporary. A few such temporaries exist at once.
_CHUNK_ELEMENTS = 1 << 24

_LOGGER = logging.getLogger(__name__)

# Process-start opt-in; do not query the device, synchronize, or allocate tensors
# for annotations. Stage roles follow the same resolved role as ASAG.
_NVTX_STAGE = os.environ.get("SLRD_NVTX", "").strip().lower()


def profile_range(role, device, label):
    """Host NVTX range; Nsight correlates it with the launched CUDA work."""
    if _NVTX_STAGE not in ("all", role) or not _NVTX_STAGE or device.type != "cuda":
        return nullcontext()
    return torch.cuda.nvtx.range(f"SLRD/{role}/{label}")


# Evaluation-local snapshot of the denoiser sigmas: (sigmas tensor, per-row FP32 values), stored in
# the evaluation's own transformer_options. Every reader of one evaluation (window, schedule, token
# weights, Spectrum's regime query, diagnostics, provenance) shares one host transfer when it sees
# the same options dict and the same sigmas tensor; a new evaluation (new options copy or new sigmas
# tensor) never sees a previous evaluation's values.
_SIGMA_SNAPSHOT = "krea2_nag_sigma_snapshot"


def evaluation_sigmas(options: dict) -> tuple:
    """Per-row FP32 sigmas of one evaluation (at most one host transfer per options dict and tensor)."""
    sigmas = options.get("sigmas")
    if not torch.is_tensor(sigmas) or sigmas.numel() < 1:
        raise RuntimeError("Krea 2 NAG needs the denoiser sigma of each evaluation")
    cached = options.get(_SIGMA_SNAPSHOT)
    if cached is not None and cached[0] is sigmas:
        return cached[1]
    values = tuple(ops.sigma_values(sigmas))
    options[_SIGMA_SNAPSHOT] = (sigmas, values)
    return values


class Krea2NAGUnsupported(ValueError):
    """A configuration that this NAG implementation cannot execute correctly."""


# Roles an ASAG stage override can address ("refinement" in the node = intermediate + final).
STAGE_OVERRIDE_ROLES = ("intermediate", "final", "planner")
# ASAGConfig fields a stage override can replace with an absolute value (None inherits).
OVERRIDE_OPERATOR_FIELDS = ("strength", "concept_strength", "text_attention_gain", "sigma_schedule",
                            "resolution_compensation", "global_ramp", "concept_ramp", "gain_ramp",
                            "compensation_ramp", "ramp_domain")


@dataclass(frozen=True)
class StageOverride:
    """ASAG settings of one stage role that replace the shared ones.

    Every field other than ``role`` is optional; None inherits the shared
    (ASAG Settings) value, never another override. ``sigma_start`` and
    ``sigma_end`` replace that role's sigma window (both or neither);
    ``strength_scale`` replaces ``refinement_strength_scale``, the legacy
    multiplier of every refinement coefficient (refinement roles only).
    ``strength``, ``concept_strength``, ``text_attention_gain``,
    ``sigma_schedule``, ``resolution_compensation``, the ``*_ramp`` pairs and
    ``ramp_domain`` replace the shared ASAG field of the same name. The stage
    multiplier still applies on top of the replaced strengths and gain.
    """
    role: str
    sigma_start: Optional[float] = None
    sigma_end: Optional[float] = None
    strength_scale: Optional[float] = None
    resolution_compensation: Optional[float] = None
    strength: Optional[float] = None
    concept_strength: Optional[float] = None
    text_attention_gain: Optional[float] = None
    sigma_schedule: Optional[str] = None
    global_ramp: Optional[tuple] = None
    concept_ramp: Optional[tuple] = None
    gain_ramp: Optional[tuple] = None
    compensation_ramp: Optional[tuple] = None
    ramp_domain: Optional[str] = None

    def __post_init__(self):
        if self.role not in STAGE_OVERRIDE_ROLES:
            raise Krea2NAGUnsupported(f"ASAG stage override role must be one of {', '.join(STAGE_OVERRIDE_ROLES)}")
        if (self.sigma_start is None) != (self.sigma_end is None):
            raise Krea2NAGUnsupported(f"the {self.role} override replaces both sigma window edges or neither")
        if self.sigma_start is not None:
            start = _finite_number(self.sigma_start, "override sigma_start")
            end = _finite_number(self.sigma_end, "override sigma_end")
            if not 0.0 <= end < start <= 1.0:
                raise Krea2NAGUnsupported(
                    f"the {self.role} override sigma window needs 0 <= sigma_end < sigma_start <= 1")
            object.__setattr__(self, "sigma_start", start)
            object.__setattr__(self, "sigma_end", end)
        for name in ("strength_scale", "resolution_compensation", "strength", "concept_strength",
                     "text_attention_gain"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _finite_number(value, f"override {name}"))
        if self.role == "planner" and self.strength_scale is not None:
            raise Krea2NAGUnsupported(
                "the planner override cannot set strength_scale (the stage multiplier of refinement passes); "
                "set strength, concept_strength or text_attention_gain directly")
        for name in ("global_ramp", "concept_ramp", "gain_ramp", "compensation_ramp"):
            value = getattr(self, name)
            if value is not None:
                if not isinstance(value, (tuple, list)) or len(value) != 2:
                    raise Krea2NAGUnsupported(f"override {name} must be a (start, end) pair")
                object.__setattr__(self, name, tuple(_finite_number(v, f"override {name}") for v in value))
        for name in ("sigma_schedule", "ramp_domain"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, str):
                raise Krea2NAGUnsupported(f"override {name} must be a string")

    @property
    def replaces_window(self) -> bool:
        return self.sigma_start is not None

    def operator_changes(self) -> dict:
        """ASAGConfig field replacements of this override."""
        changes = {name: getattr(self, name) for name in OVERRIDE_OPERATOR_FIELDS if getattr(self, name) is not None}
        if self.strength_scale is not None:
            changes["refinement_strength_scale"] = self.strength_scale
        return changes

    def describe(self) -> str:
        window = (f"sigma_window=[{self.sigma_end:g}, {self.sigma_start:g}]" if self.replaces_window
                  else "sigma_window=inherit")
        parts = [f"{self.role}: {window}"]
        if self.strength_scale is not None:
            parts.append(f"strength_scale={self.strength_scale:g}")
        for name in OVERRIDE_OPERATOR_FIELDS:
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, tuple):
                parts.append(f"{name}={value[0]:g}->{value[1]:g}")
            elif isinstance(value, str):
                parts.append(f"{name}={value}")
            else:
                parts.append(f"{name}={value:g}")
        return " ".join(parts)


def _finite_number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise Krea2NAGUnsupported(f"{name} must be a finite number")
    return float(value)


@dataclass(frozen=True)
class NAGSettings:
    """Immutable public NAG configuration.

    ``scale`` is phi in ``guided = A_pos + phi * (A_pos - A_neg)``.
    ``tau >= 1`` makes ``scale == 0`` and ``alpha == 0`` exact identities.
    The sigma window is inclusive and uses the denoiser sigma of each model
    evaluation (the flow sigma in [0, 1] that ComfyUI passes to Krea 2).
    Boundaries are compared in FP32, the precision of the evaluated sigma
    (``krea2_guidance_ops.f32``).

    ``asag`` selects the ASAG operator (``krea2_asag.ASAGConfig``). When it is
    None the configuration is legacy NAG and ``scale``/``tau``/``alpha`` define
    the operator; with ASAG they are informational only.
    """
    scale: float = 3.0
    tau: float = 2.5
    alpha: float = 0.25
    stage_scope: str = "all"
    sigma_start: float = 1.0
    sigma_end: float = 0.0
    asag: Any = None
    # ASAG only: per-refinement-role replacements (StageOverride), at most one per role.
    stage_overrides: tuple = ()

    def __post_init__(self):
        scale = _finite_number(self.scale, "nag_scale")
        tau = _finite_number(self.tau, "nag_tau")
        alpha = _finite_number(self.alpha, "nag_alpha")
        start = _finite_number(self.sigma_start, "nag_sigma_start")
        end = _finite_number(self.sigma_end, "nag_sigma_end")
        if scale < 0.0:
            raise Krea2NAGUnsupported("nag_scale must be >= 0 (0 disables the extrapolation)")
        if tau < 1.0:
            raise Krea2NAGUnsupported(
                "nag_tau must be >= 1: a smaller bound would also shrink unguided attention outputs"
            )
        if not 0.0 <= alpha <= 1.0:
            raise Krea2NAGUnsupported("nag_alpha must be within [0, 1]")
        if self.stage_scope not in STAGE_SCOPES:
            raise Krea2NAGUnsupported(f"nag_stage_scope must be one of {', '.join(STAGE_SCOPES)}")
        if not 0.0 <= end < start <= 1.0:
            raise Krea2NAGUnsupported(
                "the NAG sigma window needs 0 <= nag_sigma_end < nag_sigma_start <= 1"
            )
        if self.asag is not None and type(self.asag) is not asag_config.ASAGConfig:
            raise Krea2NAGUnsupported("asag must be a krea2_asag.ASAGConfig")
        for name, value in (("scale", scale), ("tau", tau), ("alpha", alpha),
                            ("sigma_start", start), ("sigma_end", end)):
            object.__setattr__(self, name, value)
        # FP32 boundaries: the representation of every evaluated sigma.
        object.__setattr__(self, "_start32", ops.f32(start))
        object.__setattr__(self, "_end32", ops.f32(end))
        overrides = tuple(self.stage_overrides or ())
        if overrides and self.asag is None:
            raise Krea2NAGUnsupported("stage overrides need an ASAG configuration")
        roles = [o.role for o in overrides]
        if any(type(o) is not StageOverride for o in overrides) or len(set(roles)) != len(roles):
            raise Krea2NAGUnsupported("stage overrides must be StageOverride values, at most one per role")
        object.__setattr__(self, "stage_overrides", overrides)
        for role in roles:
            self.for_role(role)  # validates the effective configuration of every overridden role

    def override(self, role: str) -> Optional[StageOverride]:
        for item in self.stage_overrides:
            if item.role == role:
                return item
        return None

    def for_role(self, role: str) -> "NAGSettings":
        """The settings a pass of resolution ``role`` runs with (self when not overridden).

        Each overridden field is replaced on a copy; the shared configuration
        is never mutated. A role's settings carry no overrides.
        """
        item = self.override(role)
        if item is None:
            return replace(self, stage_overrides=()) if self.stage_overrides else self
        changes = item.operator_changes()
        try:
            asag = replace(self.asag, **changes) if changes else self.asag
            window = (dict(sigma_start=item.sigma_start, sigma_end=item.sigma_end) if item.replaces_window
                      else {})
            return replace(self, asag=asag, stage_overrides=(), **window)
        except Krea2NAGUnsupported:
            raise
        except ValueError as exc:
            raise Krea2NAGUnsupported(f"ASAG {role} override: {exc}") from None

    @property
    def identity(self) -> bool:
        """True when NAG cannot change any attention output."""
        if self.asag is not None:
            return self.asag.identity and all(self.for_role(o.role).asag.identity for o in self.stage_overrides)
        return self.scale == 0.0 or self.alpha == 0.0

    @property
    def full_window(self) -> bool:
        """Every flow sigma in [0, 1] is inside the window."""
        return self.sigma_start >= 1.0 and self.sigma_end <= 0.0

    def stage_enabled(self, stage: str) -> bool:
        """Whether a pass of ``stage`` installs anything: ASAG's scope or token guidance's own scope."""
        if self.asag_stage_enabled(stage):
            return True
        token = self.asag.token_guidance if self.asag is not None else None
        return token is not None and not token.identity and token.stage_enabled(stage, False)

    def asag_stage_enabled(self, stage: str) -> bool:
        """Whether ``stage_scope`` (or a stage override) selects ``stage`` for the ASAG/NAG operator."""
        if stage not in STAGES:
            raise Krea2NAGUnsupported(f"unknown Krea 2 sampling stage {stage!r}")
        if self.stage_scope == "all":
            return True
        if self.override(stage) is not None:
            # An override selects its role.
            return True
        if stage == "native":
            # Stock samplers have no planner/refinement passes.
            return False
        if self.stage_scope == "planner_only":
            return stage == "planner"
        if self.stage_scope == "refinement_only":
            return stage in _REFINEMENT_ROLES
        if self.stage_scope == "intermediate_only":
            return stage == "intermediate"
        if self.stage_scope == "planner_and_intermediate":
            return stage in ("planner", "intermediate")
        return stage == "final"  # final_only

    def contains(self, sigma: float) -> bool:
        """Inclusive window membership of a sigma, compared in FP32."""
        value = ops.f32(sigma)
        return self._end32 <= value <= self._start32

    def schedule_weight(self, sigma: float) -> float:
        """ASAG sigma-schedule weight of a sigma inside the window (1 for NAG)."""
        if self.asag is None:
            return 1.0
        return ops.sigma_weight(self.asag.sigma_schedule, ops.f32(sigma), self._start32, self._end32)

    @property
    def constant_operator(self) -> bool:
        """Whether the guided operator is the same at every sigma in the window."""
        if self.asag is not None and self.asag.ramped:
            return False
        if self.asag is not None and self.asag.token_guidance is not None and not self.asag.token_guidance.constant:
            return False
        return (self.asag is None or self.asag.sigma_schedule == "constant"
                or self._start32 == self._end32)

    def describe(self) -> str:
        window = (f"stage_scope={self.stage_scope} "
                  f"sigma_window=[{self.sigma_end:g}, {self.sigma_start:g}]")
        if self.stage_overrides:
            window += " overrides(" + "; ".join(o.describe() for o in self.stage_overrides) + ")"
        if self.asag is not None:
            return f"{self.asag.describe()} {window}"
        return (f"scale(phi)={self.scale:g} (positive coefficient {self.scale + 1.0:g}) "
                f"tau={self.tau:g} alpha={self.alpha:g} {window}")


def normalized_attention_guidance(positive: torch.Tensor, negative: torch.Tensor,
                                  scale: float, tau: float, alpha: float,
                                  out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """NAG of attention outputs ``(..., tokens, features)``.

    The L1 norms run over the last (feature = heads * head_dim) axis only, so
    every token of every batch row is normalized independently. Arithmetic is
    FP32 in bounded token chunks; the result has ``positive``'s dtype. A
    nonfinite input row produces a nonfinite output row and nothing else.
    """
    if positive.shape != negative.shape:
        raise ValueError(
            f"NAG attention shapes must match, got {tuple(positive.shape)} and {tuple(negative.shape)}"
        )
    if positive.ndim < 2:
        raise ValueError("NAG attention outputs need token and feature axes")
    if out is None:
        out = torch.empty_like(positive)
    elif out.shape != positive.shape:
        raise ValueError("NAG output buffer has the wrong shape")
    scale, tau, alpha = float(scale), float(tau), float(alpha)
    eps = torch.finfo(torch.float32).eps
    tokens = positive.shape[-2]
    per_token = max(1, positive.numel() // max(1, tokens))
    step = max(1, _CHUNK_ELEMENTS // per_token)
    for start in range(0, tokens, step):
        stop = min(tokens, start + step)
        z_pos = positive[..., start:stop, :].float()
        # guided = z_pos + phi * (z_pos - z_neg); exact when z_neg == z_pos.
        guided = z_pos - negative[..., start:stop, :].float()
        guided.mul_(scale).add_(z_pos)
        pos_norm = torch.linalg.vector_norm(z_pos, ord=1, dim=-1, keepdim=True).clamp_min_(eps)
        guided_norm = torch.linalg.vector_norm(guided, ord=1, dim=-1, keepdim=True).clamp_min_(eps)
        # min(ratio, tau) / ratio == min(1, tau / ratio), ratio = |g|_1 / |p|_1.
        factor = pos_norm.mul_(tau).div_(guided_norm).clamp_max_(1.0)
        del guided_norm
        # (1 - alpha) * z_pos + alpha * factor * guided, written so that an
        # unchanged guided term (or alpha = 0) returns z_pos exactly.
        result = guided.mul_(factor).sub_(z_pos).mul_(alpha).add_(z_pos)
        out[..., start:stop, :] = result.to(out.dtype)
        del z_pos, guided, factor, result
    return out


@dataclass
class NAGStats:
    """Invocation-local counters. Counting needs no device synchronization.

    ``requests`` counts denoiser predictions the sampler actually requested
    from this pass's guider (composition-locked predictions answered from the
    planner are not requests). ``forwards`` counts native Krea 2 forwards
    that reached the NAG input patch; Spectrum forecasts are requests without
    forwards.
    """
    requests: int = 0
    forwards: int = 0
    # Sol-Krea2 sparse attention calls per NAG context, read from Sol's own
    # runtime counter around each context call (no device synchronization).
    sol_positive_sparse: int = 0
    sol_negative_sparse: int = 0
    sol_unwitnessed: int = 0
    active_forwards: int = 0
    # ASAG in-window evaluations whose effective operator was zero (sigma-schedule weight, operator
    # ramp multipliers, or a zero compensation offset) and that ran natively; not guided, not a bypass.
    inert_forwards: int = 0
    guided_attention_calls: int = 0
    passthrough_attention_calls: int = 0
    active_sigma_min: Optional[float] = None
    active_sigma_max: Optional[float] = None
    # ASAG only (zero for legacy NAG). ``guided_attention_calls`` counts the
    # intercepted native block attention calls of guided evaluations.
    image_correction_calls: int = 0      # blocks whose image rows received a contrastive correction
    rebalanced_calls: int = 0            # blocks whose image rows were text-odds rebalanced
    text_residual_calls: int = 0         # blocks whose positive text rows were scaled
    reference_propagations: int = 0      # reference text streams advanced through a block
    reference_attention_calls: int = 0   # reference contexts evaluated for a correction
    backend_attention_calls: int = 0     # backend dispatches beyond the positive context
    partition_attention_calls: int = 0   # fused log-sum-exp partition kernel calls
    spark_partition_calls: int = 0
    spark_partition_expected_calls: int = 0
    spark_partition_evaluations: int = 0
    spark_partition_plan: tuple = ()
    spark_partition_realized: list = field(default_factory=list)
    spark_partition_runtime_fallbacks: int = 0
    spark_partition_fallbacks: dict = field(default_factory=dict)
    positive_text_backends: dict = field(default_factory=dict)
    quantized_partition_calls: int = 0   # of which INT8 image-key partitions (partitioned_int8)
    # Of reference_attention_calls with a text reference (anchored_fast_path):
    reference_lse_only_calls: int = 0    # image-query reference partitions evaluated as LSE only
    reference_full_output_calls: int = 0  # image-query reference partitions with their value output
    spark_batched_solves: int = 0
    spark_basis_fallbacks: int = 0
    fused_spans: int = 0
    fused_queries: int = 0
    shared_direction_terms: int = 0      # anchored competition terms formed from the baseline's T - I
    # Token guidance (krea2_semantic): guided blocks; logical group partitions (active groups per guided
    # block); executed partitions (equal-gain unions count once); query spans; attention invocations
    # computing them (also counted in partition_attention_calls); the largest partition-output span (bytes,
    # outputs and LSEs of every execution partition of one span; excludes kernel workspace).
    token_guided_calls: int = 0
    token_partition_calls: int = 0
    token_kernel_calls: int = 0
    token_execution_partitions: int = 0
    token_query_spans: int = 0
    token_span_bytes_max: int = 0
    # selective_log_odds evaluation per guided block: the subtraction rewrite (native text partition and
    # group partitions) or the log-space recombination (complement partition and group partitions;
    # token_complement_calls complement attention invocations, token_empty_complements blocks whose
    # guided groups cover every text key, so no complement exists and none is evaluated).
    token_rewrite_blocks: int = 0
    token_logsumexp_blocks: int = 0
    token_complement_calls: int = 0
    token_empty_complements: int = 0
    # Generation provenance (provenance != off): the pass's sampler sigmas and token counts, read once
    # at its first native forward; and (sigma, token schedule-slot weights) of every native forward.
    provenance: dict = field(default_factory=dict)
    provenance_evaluations: list = field(default_factory=list)
    # Token guidance diagnostics: {(evaluation index, block): FP64 device tensor (TOKEN_DIAG_FIELDS)}.
    token_diagnostics: dict = field(default_factory=dict)
    weight_min: Optional[float] = None
    weight_max: Optional[float] = None
    # Resolution compensation: (image tokens, text-key logit offset) of guided evaluations.
    compensations: tuple = ()
    # ASAG: one (sigma or None, schedule weight x stage multiplier, global, concept, gain,
    # compensation ramp multipliers, compensation offset) entry per armed evaluation,
    # in execution order. sigma is None where it is not read (full window, constant operator).
    evaluations: list = field(default_factory=list)
    executions: tuple = ()
    routes: tuple = ()
    # On-device FP64 accumulator (krea2_guidance_ops.DIAG_FIELDS) when ASAG diagnostics are on.
    diagnostics: Optional[torch.Tensor] = None
    # resolution_diagnostics: one krea2_guidance_ops.ResolutionRecord per measured evaluation.
    resolution_records: list = field(default_factory=list)

    def note_sigma(self, sigma: float) -> None:
        self.active_sigma_min = sigma if self.active_sigma_min is None else min(self.active_sigma_min, sigma)
        self.active_sigma_max = sigma if self.active_sigma_max is None else max(self.active_sigma_max, sigma)

    def note_weight(self, weight: float) -> None:
        self.weight_min = weight if self.weight_min is None else min(self.weight_min, weight)
        self.weight_max = weight if self.weight_max is None else max(self.weight_max, weight)

    def note_compensation(self, tokens: int, offset: float) -> None:
        entry = (tokens, offset)
        if entry not in self.compensations:
            self.compensations = self.compensations + (entry,)

    def note_execution(self, name: str) -> None:
        if name not in self.executions:
            self.executions = self.executions + (name,)


def _diffusion_model(model_patcher):
    from comfy.ldm.krea2.model import SingleStreamDiT
    get = getattr(model_patcher, "get_model_object", None)
    inner = get("diffusion_model") if callable(get) else None
    if not isinstance(inner, SingleStreamDiT) or not len(inner.blocks):
        raise Krea2NAGUnsupported("Krea 2 NAG requires the native ComfyUI Krea 2 SingleStreamDiT")
    return inner


def extract_negative_context(negative, inner) -> torch.Tensor:
    """The negative CONDITIONING tensor used as the NAG text context.

    Exactly one plain text entry is supported. Area, mask, timestep-range,
    hook, control and reference entries change which model evaluations a
    condition applies to and have no defined single-context NAG meaning.
    """
    if not isinstance(negative, (list, tuple)) or len(negative) != 1:
        raise Krea2NAGUnsupported(
            "Krea 2 NAG uses the negative CONDITIONING as its text context and needs exactly one "
            "conditioning entry; combine or encode a single negative prompt"
        )
    entry = negative[0]
    if not isinstance(entry, (list, tuple)) or len(entry) != 2 or not isinstance(entry[1], dict):
        raise Krea2NAGUnsupported("negative CONDITIONING entry is malformed")
    tensor, options = entry
    unknown = sorted(str(k) for k in options if k not in _BENIGN_COND_KEYS)
    if unknown:
        raise Krea2NAGUnsupported(
            "Krea 2 NAG cannot use a negative CONDITIONING with " + ", ".join(unknown) +
            "; connect a plain text-encoded negative prompt"
        )
    expected = inner.txtlayers * inner.txtdim
    if (not torch.is_tensor(tensor) or tensor.ndim != 3 or tensor.shape[1] < 1
            or tensor.shape[2] != expected or not tensor.is_floating_point()):
        raise Krea2NAGUnsupported(
            f"Krea 2 NAG needs negative conditioning of shape (batch, tokens, {expected}) from the "
            "Krea 2 text encoder (CLIPLoader type 'krea2')"
        )
    return tensor


def is_kj_loader_sage(override):
    """Recognize KJ diffusion loader and Sage patch node dispatchers."""
    if not isinstance(override, FunctionType):
        return False
    module = sys.modules.get(override.__module__)
    if (module is None or not module.__name__.endswith(".nodes.model_optimization_nodes")
            or override.__globals__ is not vars(module)):
        return False
    loads = (getattr(getattr(module, "DiffusionModelLoaderKJ", None), "patch_and_load", None),
             getattr(getattr(module, "PathchSageAttentionKJ", None), "patch", None))
    factory = getattr(module, "get_sage_func", None)
    if (not isinstance(factory, FunctionType)
            or not any(isinstance(load, FunctionType)
                       and any(code is override.__code__ for code in load.__code__.co_consts)
                       for load in loads)
            or override.__name__ != "attention_override_sage"
            or override.__code__.co_freevars != ("new_attention",)):
        return False
    try:
        attention = getattr(override.__closure__[0].cell_contents, "__wrapped__", None)
    except ValueError:  # empty closure cell
        return False
    return (isinstance(attention, FunctionType) and attention.__globals__ is vars(module)
            and any(code is attention.__code__ for code in factory.__code__.co_consts))


def is_core_attention_backend(override):
    """Recognize the built-in selector's dense PyTorch or Kitchen override."""
    if not isinstance(override, FunctionType):
        return False

    from comfy.ldm.modules import attention
    from comfy.model_patcher import ModelPatcher

    setter = getattr(ModelPatcher, "set_model_optimized_attention", None)
    if (not isinstance(setter, FunctionType) or override.__globals__ is not setter.__globals__
            or not any(code is override.__code__ for code in setter.__code__.co_consts)
            or override.__code__.co_freevars != ("optimized_attention",)):
        return False
    try:
        backend = override.__closure__[0].cell_contents
    except ValueError:  # empty closure cell
        return False
    if backend is not attention.attention_pytorch:
        kitchen = getattr(attention, "attention_comfy_kitchen_int8", None)
        if kitchen is None or backend is not kitchen:
            return False
    return getattr(override, "container_function", None) is getattr(backend, "container_function", None)


def _dense_override(override):
    return is_core_attention_backend(override) or is_kj_loader_sage(override)


def attention_override_supported(override):
    return (override is None or getattr(override, "_sol_krea2_owner", None) is not None
            or _dense_override(override) or spark.spark_owner(override, _dense_override) is not None)


def is_core_sparse_override(override) -> bool:
    """Unqualified core or standalone Model Sparse Attention dispatcher."""
    module = getattr(override, "__module__", None) or ""
    candidate = module.endswith("nodes_sparse_attention") or spark.sparse_provider(override) is not None
    return (candidate and getattr(override, "__name__", "") == "override"
            and spark.spark_owner(override, _dense_override) is None)


# ---------------------------------------------------------------------------
# Effective attention routes
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Route:
    """The attention implementation one native Krea 2 block call reaches.

    ComfyUI's ``wrap_attn`` dispatches in this order: an
    ``optimized_attention_override`` in the transformer options (which then
    receives the raw global function and never sees the block preference),
    else the block's ``comfy_attention`` preference, else the global
    ``optimized_attention_masked`` that the Krea 2 model module calls.

    Capabilities:
      rectangular      accepts query and key lengths that differ
      order_sensitive  the result depends on token order or grouping
                       (quantization blocks, sparse tiles); contexts keep the
                       native [text | image] layout
      exact_dense      dense softmax attention that partitioned PyTorch
                       kernels reproduce up to rounding (``auto`` may replace it)
      key_bias         accepts a query-broadcast additive FP32 key bias with
                       SDPA semantics without materializing a query x key mask
      sparse           approximate sparse attention
    """
    name: str
    source: str
    kind: str
    rectangular: bool
    order_sensitive: bool
    exact_dense: bool
    key_bias: bool
    sparse: bool
    function: Any = field(default=None, compare=False, repr=False)


# kind: (rectangular, order_sensitive, exact_dense, key_bias, sparse)
ROUTE_CAPABILITIES = {
    # PyTorch SDPA. Its memory-efficient CUDA kernel may pad a broadcast float
    # mask into a dense copy, so the key-bias route is not offered here.
    "pytorch": (True, False, True, False, False),
    # comfy_kitchen.int8_attention: unequal non-causal lengths supported; Q is
    # quantized in 128-row groups and K in key tiles (order-sensitive); float
    # masks are additive in the natural-log score domain, and query-broadcast
    # key masks use a compact prepared per-key layout.
    "kitchen_int8": (True, True, False, True, False),
    # comfy_kitchen.sol_attn (per-block checkpoint preference): equal Q/K/V
    # shapes only; a mask makes it fall back to dense PyTorch.
    "kitchen_sol": (False, True, False, False, True),
    # KJ Sage loader/patch override (SageAttention: quantized, cross-length).
    "kj_sage": (True, True, False, False, False),
    # Standalone Sol-Krea2 sparse override.
    "sol_krea2": (False, True, False, False, True),
    # Generic Spark is square-only and order-sensitive. Partitioned ASAG
    # can explicitly replace it on guided blocks; it has no LSE or key bias.
    "spark_attn": (False, True, False, False, True),
    # Global SageAttention.
    "sage": (True, True, False, False, False),
    # Other dense global functions (basic, split, sub-quadratic, xformers, flash):
    # ComfyUI also uses them for cross-attention, so they accept unequal lengths.
    "dense_other": (True, False, False, False, False),
    "unknown": (False, True, False, False, False),
}

_GLOBAL_KINDS = (
    ("attention_pytorch", "pytorch"), ("attention_comfy_kitchen_int8", "kitchen_int8"),
    ("attention_sage", "sage"), ("attention_basic", "dense_other"), ("attention_split", "dense_other"),
    ("attention_sub_quad", "dense_other"), ("attention_xformers", "dense_other"),
    ("attention_flash", "dense_other"),
)


def _route(name, source, kind, function=None) -> Route:
    return Route(name, source, kind, *ROUTE_CAPABILITIES[kind], function=function)


def _raw(fn):
    return getattr(fn, "__wrapped__", fn)


def global_route() -> Route:
    """The global function the native Krea 2 attention calls (no override, no preference)."""
    import comfy.ldm.krea2.model as krea2_model
    from comfy.ldm.modules import attention
    raw = _raw(getattr(krea2_model, "optimized_attention_masked", None))
    for name, kind in _GLOBAL_KINDS:
        candidate = getattr(attention, name, None)
        if candidate is not None and raw is _raw(candidate):
            return _route(f"global {name}", "global", kind, raw)
    label = getattr(raw, "__module__", "?") + "." + getattr(raw, "__qualname__", type(raw).__name__)
    return _route(f"global {label}", "global", "unknown", raw)


def override_route(override) -> Route:
    if is_core_attention_backend(override):
        from comfy.ldm.modules import attention
        backend = override.__closure__[0].cell_contents
        if backend is attention.attention_pytorch:
            return _route("model attention selector: PyTorch", "override", "pytorch")
        return _route("model attention selector: Comfy Kitchen INT8", "override", "kitchen_int8")
    if getattr(override, "_sol_krea2_owner", None) is not None:
        return _route("Sol-Krea2 sparse override", "override", "sol_krea2")
    if is_kj_loader_sage(override):
        return _route("KJ Sage override", "override", "kj_sage")
    if spark.spark_owner(override, _dense_override) is not None:
        return _route("Spark-Attn sparse override", "override", "spark_attn")
    return _route("unverified override " + getattr(override, "__qualname__", type(override).__name__),
                  "override", "unknown")


def block_routes(inner, override, global_fallback: Optional[Route] = None) -> tuple:
    """Per-block effective routes under ``override`` (None: no override)."""
    if override is not None:
        route = override_route(override)
        return (route,) * len(inner.blocks)
    fallback = global_fallback
    routes = []
    for block in inner.blocks:
        preference = getattr(getattr(block, "attn", None), "comfy_attention", None)
        if getattr(preference, "function", None) is not None:
            method = getattr(preference, "method", None)
            kind = {"comfy_kitchen_int8": "kitchen_int8", "comfy_kitchen_sol": "kitchen_sol"}.get(method, "unknown")
            routes.append(_route(f"per-block {method}", "per_block", kind))
            continue
        if fallback is None:
            fallback = global_route()
        routes.append(fallback)
    return tuple(routes)


def describe_routes(routes) -> str:
    names = []
    for route in routes:
        if route.name not in names:
            names.append(route.name)
    if len(names) == 1:
        return names[0]
    return "mixed: " + ", ".join(f"{n} (blocks {_ranges([i for i, r in enumerate(routes) if r.name == n])})"
                                 for n in names)


def _ranges(indices) -> str:
    out, start, prev = [], None, None
    for i in indices:
        if start is None:
            start = prev = i
        elif i == prev + 1:
            prev = i
        else:
            out.append(f"{start}" if start == prev else f"{start}-{prev}")
            start = prev = i
    if start is not None:
        out.append(f"{start}" if start == prev else f"{start}-{prev}")
    return ",".join(out)


def _verified_mode_explorer(model_options, registered=None):
    patches = model_options.get("transformer_options", {}).get("patches", {})
    hooks = patches.get("attn1_output_patch", ())
    if len(hooks) != 1:
        return False
    hook = hooks[0]
    module = sys.modules.get(getattr(hook, "__module__", None))
    return (module is not None and module.__name__.endswith("mode_explorer.runtime")
            and getattr(module, "NAG_COMPOSITION_API", None) == MODE_EXPLORER_NAG_API
            and hook is getattr(module, "attention_feature", None)
            and callable(getattr(module, "supports_nag_composition", None))
            and module.supports_nag_composition(model_options, registered))


def _check_patcher(model_patcher, model_options=None) -> None:
    """Patcher-level compositions that are known to be unsupported."""
    if model_patcher is None:
        return
    if model_options is None:
        model_options = getattr(model_patcher, "model_options", {}) or {}
    trans = model_options.get("transformer_options", {}) or {}
    if not spark.spark_callbacks_match(model_patcher, trans, _dense_override):
        raise Krea2NAGUnsupported(
            "Krea 2 NAG/ASAG cannot verify Model Sparse Attention (BlockSparseAttention) callback ownership. "
            "Apply one spark-attn patch after the dense backend selector; other sparse modes, stacked "
            "sparse overrides and mismatched prepare/cleanup callbacks are not qualified."
        )
    extra = getattr(model_patcher, "get_additional_models_with_key", None)
    if callable(extra):
        try:
            multigpu = extra("multigpu")
        except Exception:  # noqa: BLE001 - foreign patcher implementations
            multigpu = ()
        if multigpu:
            raise Krea2NAGUnsupported(
                "Krea 2 NAG/ASAG does not support multi-GPU work splitting: its guidance state is bound to one "
                "diffusion model instance and device"
            )


def _check_transformer_options(model_options: dict, registered=None, model_patcher=None) -> None:
    trans = model_options.get("transformer_options", {}) or {}
    if not isinstance(trans, dict):
        raise Krea2NAGUnsupported("malformed transformer options")
    if OPTIONS_KEY in trans:
        raise Krea2NAGUnsupported("Krea 2 NAG is already installed on this model branch")
    _check_patcher(model_patcher, model_options)
    _check_companions(model_options, registered)


def _check_companions(model_options: dict, registered=None, own_post_input=None) -> None:
    """Patches, wrappers and the attention override that may accompany NAG.

    ``own_post_input`` is the installed owner's hook (runtime re-check); it
    must be the only ``post_input`` patch.
    """
    trans = model_options.get("transformer_options", {}) or {}
    patches = trans.get("patches", {}) or {}
    blocked = sorted(k for k in ("attn1_patch", "attn1_output_patch") if patches.get(k))
    post_input = list(patches.get("post_input") or ())
    if own_post_input is not None:
        if sum(1 for hook in post_input if hook is own_post_input) != 1:
            raise Krea2NAGUnsupported(
                "Krea 2 NAG/ASAG: its input patch is missing or duplicated on the sampled model; another node "
                "replaced the model's patches after installation"
            )
        post_input = [hook for hook in post_input if hook is not own_post_input]
    if post_input:
        blocked = sorted(blocked + ["post_input"])
    if "attn1_output_patch" in blocked and _verified_mode_explorer(model_options, registered):
        blocked.remove("attn1_output_patch")
        _check_mode_explorer_sol_order(model_options, registered)
    if blocked:
        # These patches address [text | image] by position or append inputs;
        # the appended negative text rows would be treated as image tokens.
        raise Krea2NAGUnsupported(
            "Krea 2 NAG cannot be combined with attention or input patches (" + ", ".join(blocked) +
            "); production ModeExplorer requires its NAG composition update; other attention edits are not qualified"
        )
    if trans.get("patches_replace"):
        raise Krea2NAGUnsupported("Krea 2 NAG cannot be combined with block replacement patches")
    wrappers = trans.get("wrappers", {}) or {}
    if isinstance(wrappers, dict):
        for kind, owners in wrappers.items():
            if isinstance(owners, dict) and "diffaid_krea2_text_residual" in owners:
                raise Krea2NAGUnsupported("Krea 2 NAG cannot be combined with Diff-Aid text residual patches")
    override = trans.get("optimized_attention_override")
    if (spark.spark_owner(override, _dense_override) is not None
            and spark.spark_options_owner(trans, _dense_override) is None):
        raise Krea2NAGUnsupported("Krea 2 NAG/ASAG: Spark-Attn chunked override has a different owner")
    if is_core_sparse_override(override):
        raise Krea2NAGUnsupported(
            "Krea 2 NAG/ASAG cannot be combined with Model Sparse Attention (BlockSparseAttention): its "
            "override changes the attention dispatch per call and is not qualified for split contexts; "
            "bypass or remove that node"
        )
    if not attention_override_supported(override):
        raise Krea2NAGUnsupported(
            "Krea 2 NAG cannot verify attention override "
            + getattr(override, "__module__", type(override).__module__) + "."
            + getattr(override, "__qualname__", type(override).__qualname__)
            + "; supported overrides: ComfyUI PyTorch/Comfy Kitchen INT8, KJ Sage, Sol-Krea2 and Spark-Attn"
        )


def _check_mode_explorer_sol_order(model_options, registered) -> None:
    """ModeExplorer's own Sol-Krea2 ownership and ordering check, before sampling."""
    hooks = model_options.get("transformer_options", {}).get("patches", {}).get("attn1_output_patch", ())
    module = sys.modules.get(getattr(hooks[0], "__module__", None)) if hooks else None
    verify = getattr(module, "verified_sol", None)
    if not callable(verify):
        return
    try:
        verify(model_options, registered)
    except RuntimeError as exc:
        raise Krea2NAGUnsupported(f"ModeExplorer rejects this Sol-Krea2 composition: {exc}") from None


class Krea2NAG:
    """One immutable NAG (or ASAG) configuration bound to one Krea 2 model and stage.

    The negative conditioning is snapshotted into a private copy at
    installation, so later replacement or in-place modification of the source
    CONDITIONING cannot change this pass, and the device copies cached from
    the snapshot cannot become stale. Identity attributes cannot be
    reassigned. (Inference-mode tensors carry no version counter, so the
    snapshot's privacy, not a version check, provides the guarantee.)

    With ASAG, ``negative`` is the global text reference (zero or provided
    conditioning) when one is used, and ``references`` lists every appended
    reference text stream in sequence order. ``negative_tokens`` is the total
    number of appended text rows.
    """

    api = API_VERSION
    _FROZEN = ("settings", "negative", "inner", "stage", "stage_role", "blocks", "post_input",
               "asag", "references", "plan", "reference_tokens")

    def __init__(self, settings: NAGSettings, negative: torch.Tensor, inner, stage: str, *,
                 references=None, plan=None, stage_role=None, reference_tokens=None):
        if not isinstance(settings, NAGSettings):
            raise TypeError("settings must be NAGSettings")
        snapshot = negative.detach().clone()
        set_ = object.__setattr__
        set_(self, "settings", settings)
        set_(self, "negative", snapshot)
        set_(self, "inner", inner)
        set_(self, "stage", stage)
        set_(self, "stage_role", stage if stage_role is None else stage_role)
        set_(self, "blocks", len(inner.blocks))
        set_(self, "asag", settings.asag)
        set_(self, "_stats", NAGStats())
        # Innermost run or auxiliary scope of the current context (None: owner-level).
        set_(self, "_scope_stats", ContextVar("krea2_nag_scope_stats", default=None))
        set_(self, "post_input", _PostInput(self))
        set_(self, "_device_context", {})
        # Generation provenance mode of the invocation (set by install) and the model patch identity.
        set_(self, "_provenance", "off")
        set_(self, "_patch_identity", None)
        set_(self, "_ramp_knots", None)
        streams = ()
        if settings.asag is not None:
            # (kind, private snapshot or None for zeros of the positive length)
            streams = tuple((kind, None if tensor is None else
                             (snapshot if tensor is negative else tensor.detach().clone()))
                            for kind, tensor in (references or ()))
            cfg = settings.asag
            if plan is None:
                try:
                    plan = cfg.plan(len(inner.blocks), stage)
                except ValueError as exc:
                    raise Krea2NAGUnsupported(str(exc)) from None
            if plan.blocks != len(inner.blocks) or plan.stage != stage:
                raise Krea2NAGUnsupported("ASAG operator plan does not match the model or stage")
            # Ramps of operators that act in no block of this stage are dormant: neutral, so the
            # stage's operator (sigma reads, forecaster regime) is what a neutral ramp gives.
            effective = cfg.without_dormant_ramps(plan)
            if effective is not cfg:
                cfg = effective
                settings = replace(settings, asag=cfg)
                set_(self, "settings", settings)
                set_(self, "asag", cfg)
            set_(self, "_stage_scale", plan.stage_scale)
            set_(self, "_spec", cfg.correction_spec)
            token = cfg.token_guidance if plan.token_active else None
            set_(self, "_token", token)
            # (name, rows, canonical parameter): natural log gain, or the signed residual coefficient.
            set_(self, "_token_groups", () if token is None else tuple(
                (name, torch.tensor(rows, dtype=torch.long), token.parameter(value))
                for name, rows, value in token.active_groups))
        if plan is not None and plan.compensation and reference_tokens is None:
            raise Krea2NAGUnsupported("ASAG resolution compensation needs its reference image-token count")
        set_(self, "plan", plan)
        # The plan of an evaluation outside the token window (execution routing, Sol-Krea2 checks).
        set_(self, "plan_without_token", plan if plan is None or not plan.token_active
             else replace(plan, token=(), token_groups=()))
        # Execution partitions of token guidance per (slot weights, group block multipliers, device).
        set_(self, "_token_plans", {})
        set_(self, "references", streams)
        # N_ref of resolution compensation (None: compensation cannot act in this stage).
        set_(self, "reference_tokens", reference_tokens if plan is not None and plan.compensation else None)
        # Identity of this installation in resolution records (records of different installations
        # are never pooled as one population by the probe analysis).
        import uuid
        set_(self, "_run_id", uuid.uuid4().hex)

    def __setattr__(self, name, value):
        if name in self._FROZEN:
            raise AttributeError(f"Krea2NAG.{name} is fixed at installation")
        object.__setattr__(self, name, value)

    @property
    def stats(self) -> NAGStats:
        """Witnesses of the innermost active run or auxiliary scope, else the owner's."""
        scoped = self._scope_stats.get()
        return self._stats if scoped is None else scoped

    @contextmanager
    def run_scope(self):
        """Invocation-local witnesses for one sampling call that shares this owner.

        Nested and concurrent (per-context) invocations each get their own
        statistics, also inside an auxiliary scope; the enclosing scope is
        restored on exit, including on exceptions and interruption.
        """
        stats = NAGStats()
        token = self._scope_stats.set(stats)
        try:
            yield stats
        finally:
            self._scope_stats.reset(token)

    @contextmanager
    def auxiliary_scope(self):
        """Use the same guided operator, without advancing main-run witnesses.

        A run scope opened inside it is the innermost scope and gets its own
        witnesses; the auxiliary witnesses resume when it exits.
        """
        token = self._scope_stats.set(NAGStats())
        try:
            yield
            self.verify()
        finally:
            self._scope_stats.reset(token)

    def image_slice(self, options, total, count):
        """Exact generated-image rows for a verified post-attention consumer."""
        start, end = options["img_slice"]
        override = options.get("optimized_attention_override")
        if type(override) is _AttentionOverride:
            call = override._krea2_nag_call
            if (call.owner is self and call.total == total == end
                    and call.positive_tokens == start and call.image_tokens == count
                    and not options.get("reference_image_num_tokens")):
                return start, start + count
        elif (0 <= start < end == total and start + count == end
              and not options.get("reference_image_num_tokens")):
            return start, end
        raise RuntimeError("Krea 2 NAG could not verify the generated-image token slice")

    @property
    def negative_tokens(self) -> int:
        """Appended text rows (text fusion preserves the token count).

        Legacy NAG: the negative text length. ASAG: all appended reference
        streams; a zero reference without a snapshot contributes its runtime
        length, unknown before the first evaluation and counted as 0 here.
        """
        if self.asag is None:
            return int(self.negative.shape[1])
        return sum(int(t.shape[1]) for _, t in self.references if t is not None)

    # -- regime --------------------------------------------------------------
    def _window(self, options: dict):
        """(inside, sigma) for a partial window. One host transfer per evaluation."""
        sigmas = options.get("sigmas")
        if not torch.is_tensor(sigmas) or sigmas.numel() < 1:
            raise RuntimeError("Krea 2 NAG needs the denoiser sigma of each evaluation for its sigma window")
        values = evaluation_sigmas(options)
        inside = {self.settings.contains(v) for v in values}
        if len(inside) != 1:
            raise RuntimeError("Krea 2 NAG: batch rows straddle the sigma window in one evaluation")
        return inside.pop(), values[0]

    def _schedule(self, options: dict):
        """(inside, sigma or None, sigma-schedule weight) of one model evaluation."""
        settings = self.settings
        if settings.full_window and settings.constant_operator:
            return True, None, 1.0
        inside, sigma = self._window(options)
        if not inside:
            return False, sigma, 0.0
        if self.asag is None:
            return True, sigma, 1.0
        sigmas = options["sigmas"]
        rows = evaluation_sigmas(options) if sigmas.numel() > 1 else [sigma]
        weights = {settings.schedule_weight(v) for v in rows}
        if len(weights) != 1:
            raise RuntimeError(
                "Krea 2 ASAG: batch rows have different sigma-schedule weights in one evaluation; batched rows "
                "must share one sigma (use a constant schedule for mixed-sigma batches)"
            )
        if len(rows) > 1 and self.asag.ramped:
            multipliers = {self.asag.ramp_multipliers(self.progress(options, v)) for v in rows}
            if len(multipliers) != 1:
                raise RuntimeError(
                    "Krea 2 ASAG: batch rows have different operator ramp multipliers in one evaluation; "
                    "batched rows must share one sigma (use constant ramps for mixed-sigma batches)"
                )
        return True, sigma, weights.pop()

    def token_weights(self, options: dict, sigma: Optional[float]) -> tuple:
        """Token guidance sigma-schedule weight of each schedule slot at one evaluation (() without token guidance).

        Reads the denoiser sigma only when some slot has a partial window or a
        non-constant schedule; batch rows must share one weight per slot.
        """
        token = getattr(self, "_token", None)
        if token is None:
            return ()
        if token.constant:
            return (1.0,) * token.slots
        sigmas = options.get("sigmas")
        if sigma is not None and torch.is_tensor(sigmas) and sigmas.numel() == 1:
            return token.weights(sigma)
        if not torch.is_tensor(sigmas) or sigmas.numel() < 1:
            raise RuntimeError("Krea 2 token guidance needs the denoiser sigma of each evaluation for its window")
        weights = {token.weights(v) for v in evaluation_sigmas(options)}
        if len(weights) != 1:
            raise RuntimeError(
                "Krea 2 token guidance: batch rows have different token-schedule weights in one evaluation; "
                "batched rows must share one sigma")
        return weights.pop()

    def token_weight(self, options: dict, sigma: Optional[float]) -> float:
        """Largest slot weight of one evaluation (0 without token guidance): > 0 when some group can act."""
        weights = self.token_weights(options, sigma)
        return max(weights) if weights else 0.0

    def token_rows(self, device) -> tuple:
        """((row indices on ``device``, log gain), ...) of the active token groups (cached per device)."""
        key = ("token_rows", str(device))
        cached = self._device_context.get(key)
        if cached is None:
            cached = tuple((rows.to(device), log_gain) for _, rows, log_gain in self._token_groups)
            self._device_context[key] = cached
        return cached

    def token_partitions(self, weights: tuple, multipliers: tuple, device) -> tuple:
        """Execution partitions of one block: ``((rows on device, effective log gain, members), ...)``.

        The effective log gain of active group k is ``(w_slot(k) x m_k) x log g_k`` (schedule weight of
        its slot, its block multiplier); a group with weight 0 is neutral and gets no partition. With
        consolidation=exact_equal_gain, groups whose effective log gains are equal as floats share one
        partition over the union of their keys (rows sorted); otherwise each group is its own partition
        (the per-group execution). Overlapping groups instead use disjoint
        membership regions, composing the effective parameter on each row.
        Members identify region IDs in that case, group IDs otherwise.
        Cached per (weights, multipliers, device); row unions are also cached
        independently of the parameter values.
        """
        key = (weights, multipliers, str(device))
        plans = self._token_plans
        cached = plans.get(key)
        if cached is not None:
            return cached
        token = self._token
        if token.overlap_regions:
            # Region IDs, rather than original group IDs, identify disjoint
            # partitions in this branch. All row gathering stays host-planned.
            out = []
            for ids, parameter in token.overlap_partition_plan(weights, multipliers):
                rows_key = ("token_region_union", ids, str(device))
                union = self._device_context.get(rows_key)
                if union is None:
                    union = torch.tensor(sorted(r for i in ids for r in token.overlap_regions[i][1]),
                                         dtype=torch.long, device=device)
                    self._device_context[rows_key] = union
                out.append((union, parameter, ids))
            out = tuple(out)
            if len(plans) >= 512:
                plans.clear()
            plans[key] = out
            return out
        rows = self.token_rows(device)
        slot_of = token.slot_of
        effective = []
        for k, multiplier in enumerate(multipliers):
            w = weights[slot_of[k]] * multiplier
            if w > 0.0:
                effective.append((k, w * rows[k][1]))
        if token.consolidation == "off":
            classes = [((k,), log_gain) for k, log_gain in effective]
        else:
            members = {}
            for k, log_gain in effective:
                members.setdefault(log_gain, []).append(k)
            classes = [(tuple(ks), log_gain) for log_gain, ks in members.items()]
        out = []
        for ks, log_gain in classes:
            if len(ks) == 1:
                union = rows[ks[0]][0]
            else:
                union_key = ("token_union", ks, str(device))
                union = self._device_context.get(union_key)
                if union is None:
                    union = torch.sort(torch.cat([rows[k][0] for k in ks])).values
                    self._device_context[union_key] = union
            out.append((union, log_gain, ks))
        out = tuple(out)
        if len(plans) >= 512:
            plans.clear()
        plans[key] = out
        return out

    def token_complement(self, parts: tuple, text_rows: int, device):
        """Text rows outside the execution partitions ``parts`` (sorted, on ``device``); None when empty.

        Cached per partition membership: original group IDs for disjoint groups,
        region IDs for overlapping groups. Neutral composed regions belong to
        the complement, even if a group covering them is active.
        """
        members = tuple(sorted(k for _, _, ks in parts for k in ks))
        key = ("token_complement", members, text_rows, str(device))
        cached = self._device_context.get(key)
        if cached is None:
            guided = set()
            if self._token.overlap_regions:
                for k in members:
                    guided.update(self._token.overlap_regions[k][1])
            else:
                for k in members:
                    guided.update(int(r) for r in self._token_groups[k][1].tolist())
            rest = [r for r in range(text_rows) if r not in guided]
            cached = (torch.tensor(rest, dtype=torch.long, device=device),) if rest else (None,)
            self._device_context[key] = cached
        return cached[0]

    def _evaluation(self, options: dict):
        """(active, sigma or None, weight) of one model evaluation.

        ``weight`` is the ASAG sigma-schedule weight times the stage
        multiplier (1 for legacy NAG). A zero weight is inactive, so the
        evaluation runs the native path. Token guidance makes an evaluation
        active inside its own window (with ASAG weight 0 outside the ASAG one).
        """
        inside, sigma, schedule = self._schedule(options)
        if not inside:
            return self.token_weight(options, sigma) > 0.0, sigma, 0.0
        if self.asag is None:
            return True, sigma, 1.0
        weight = schedule * self._stage_scale
        # Resolution compensation and measurement act at every in-window
        # evaluation, independently of the correction's schedule weight.
        return (weight > 0.0 or self.plan.compensation or self.plan.measures
                or self.token_weight(options, sigma) > 0.0), sigma, weight

    def progress(self, options: dict, sigma: Optional[float]) -> Optional[float]:
        """Ramp progress u in [0, 1] of an evaluation (None when every ramp is constant).

        ``pass``: position of ``sigma`` between the first and the last
        evaluated knot of the pass's ``sample_sigmas`` (u = 1 at the first
        knot; a one-step pass is u = 1). ``window``: position in the guided
        sigma window (the ``sigma_schedule`` domain). Values are clamped, so
        solver sub-steps outside the knots use the nearest edge.
        """
        cfg = self.asag
        if cfg is None or not cfg.ramped:
            return None
        if sigma is None:
            raise RuntimeError("Krea 2 ASAG: an operator ramp needs the evaluation's sigma")
        if cfg.ramp_domain == "window":
            hi, lo = self.settings._start32, self.settings._end32
        else:
            knots = options.get("sample_sigmas")
            if not torch.is_tensor(knots) or knots.numel() < 2:
                raise RuntimeError(
                    "Krea 2 ASAG: ramp_domain=pass needs the sampler sigmas of the pass (transformer_options "
                    "sample_sigmas); use ramp_domain=window with this sampler")
            cached = self._ramp_knots
            if cached is None or cached[0] is not knots:
                values = ops.sigma_values(knots)
                cached = (knots, values[0], values[-2])
                object.__setattr__(self, "_ramp_knots", cached)
            hi, lo = cached[1], cached[2]
        span = hi - lo
        if span <= 0.0:
            return 1.0
        return min(1.0, max(0.0, (ops.f32(sigma) - lo) / span))

    def active(self, options: dict) -> bool:
        """Whether NAG modifies the model evaluation described by ``options``.

        A full window needs no sigma read; a partial window reads the per-row
        denoiser sigma once per model evaluation, never per block.
        """
        if self.settings.full_window and self.settings.constant_operator:
            return True
        inside, sigma, _ = self._evaluation(options)
        if inside:
            self.stats.note_sigma(sigma)
        return inside

    def regime(self, options: dict):
        """Guidance regime of an evaluation (no side effects): None if it never changes.

        Legacy NAG and constant ASAG schedules report window membership
        (True/False). A sigma-varying ASAG schedule reports ``("asag",
        weight)`` inside the window, so a forecaster never shares history
        between evaluations whose effective operator differs.
        """
        settings = self.settings
        if settings.full_window and settings.constant_operator:
            return None
        active, sigma, weight = self._evaluation(options)
        if not active:
            return False
        if settings.constant_operator:
            if self.asag is not None and self.plan.token_active:
                # A constant token operator can keep the evaluation active
                # outside a partial ASAG window. Track the ASAG arm separately.
                return ("asag", weight, settings.contains(sigma))
            return True
        token = () if getattr(self, "_token", None) is None else (("token",) + self.token_weights(options, sigma),)
        if self.asag.ramped:
            return ("asag", weight) + self.asag.ramp_multipliers(self.progress(options, sigma)) + token
        return ("asag", weight) + token

    def spark_partition_phase(self, options, image_tokens, device, dtype):
        """Predict the per-block Spark image-key plan for a partitioned evaluation."""
        if self.asag is None or self.asag.execution != "partitioned_spark" or not self.plan.changes_image_rows:
            return None
        inside, sigma, schedule = self._schedule(options)
        weights = self.token_weights(options, sigma) if self.plan.token_active else ()
        if not inside:
            schedule = 0.0
        plan_now = self.plan if max(weights, default=0.0) > 0.0 or not self.plan.token_active else self.plan_without_token
        if not plan_now.changes_image_rows:
            return None
        ramps = self.asag.ramp_multipliers(self.progress(options, sigma))
        compensation = 0.0
        if self.plan.compensation and inside:
            compensation = self.asag.compensation_offset(image_tokens, self.reference_tokens) * ramps[3]
        _, reasons = _spark_partitions(options, options.get("optimized_attention_override"),
                                       image_tokens, device, dtype, self.inner.blocks)
        return self._spark_block_plan(schedule, ramps, compensation, weights,
                                      self.plan.measures and inside, reasons)

    def _spark_block_plan(self, schedule, ramps, compensation, weights, measures, reasons):
        """Expected per-block execution, including blocks with no partition consumer."""
        cfg, plan = self.asag, self.plan
        result = []
        overlap_active = {}
        for block, reason in enumerate(reasons):
            w = schedule * plan.correction[block]
            corrects = ((plan.global_contrast[block] and cfg.strength * w * ramps[0] > 0.0)
                        or (plan.concept_contrast[block] and cfg.concept_strength * w * ramps[1] > 0.0))
            gain = (cfg.log_gain * w * ramps[2] if plan.rebalance[block] else 0.0) + compensation
            token = (bool(weights) and plan.token_active and plan.token[block] > 0.0
                     and any(weights[self._token.slot_of[k]] * multiplier > 0.0
                             for k, multiplier in enumerate(plan.token_groups[block])))
            if token and self._token.overlap_regions:
                multipliers = plan.token_groups[block]
                if multipliers not in overlap_active:
                    overlap_active[multipliers] = bool(self._token.overlap_partition_plan(weights, multipliers))
                token = overlap_active[multipliers]
            result.append(("dense" if reason is not None else "spark")
                          if corrects or gain or token or measures else "native")
        return tuple(result)

    def spark_partition_witness(self):
        """Host-side, invocation-local evidence read by a verified forecaster."""
        stats = self.stats
        return (stats.spark_partition_evaluations, stats.spark_partition_plan,
                stats.spark_partition_expected_calls, stats.spark_partition_calls,
                tuple(stats.spark_partition_realized))

    # -- execution -----------------------------------------------------------
    def _encode(self, key, tensor: torch.Tensor, batch: int, device, dtype, options: dict) -> torch.Tensor:
        cache_key = (key, device, dtype)
        context = self._device_context.get(cache_key)
        if context is None:
            # Same cast as BaseModel._apply_model applies to the positive context.
            import comfy.model_management
            context = comfy.model_management.cast_to_device(tensor, device, dtype)
            self._device_context[cache_key] = context
        import comfy.utils
        context = comfy.utils.repeat_to_batch_size(context, batch)
        inner = self.inner
        # Native unmasked text fusion with the active (patched) weights.
        text = inner.txtfusion(inner._unpack_context(context), mask=None, transformer_options=options)
        return inner.txtmlp(text)

    def negative_text(self, batch: int, device, dtype, options: dict) -> torch.Tensor:
        return self._encode("negative", self.negative, batch, device, dtype, options)

    def reference_texts(self, txt: torch.Tensor, options: dict, skip=()):
        """Fused text rows of every ASAG reference stream (except kinds in ``skip``), in sequence order."""
        batch, length = txt.shape[0], txt.shape[1]
        inner = self.inner
        out = []
        for kind, tensor in self.references:
            if kind in skip:
                continue
            if tensor is None:
                # ConditioningZeroOut of the positive prompt: zeros of its length.
                context = torch.zeros((batch, length, inner.txtlayers * inner.txtdim),
                                      device=txt.device, dtype=txt.dtype)
                text = inner.txtmlp(inner.txtfusion(inner._unpack_context(context), mask=None,
                                                    transformer_options=options))
            else:
                text = self._encode(kind, tensor, batch, txt.device, txt.dtype, options)
            out.append((kind, text))
        return out

    def measurement(self, data: dict, options: dict, text_tokens: int, call) -> "ops.ResolutionRecord":
        """Start the resolution-diagnostics record of one evaluation (on device).

        Reads the evaluation's per-row sigmas once (one small host transfer
        per evaluation, only with resolution diagnostics on) and rejects
        mixed-sigma batches; everything else stays on the device until
        ``resolution_report``.
        """
        values = evaluation_sigmas(options)
        if len(set(values)) != 1:
            raise RuntimeError(
                "Krea 2 ASAG resolution diagnostics: batch rows have different sigmas in one evaluation; a record "
                "describes one sigma (disable resolution_diagnostics for mixed-sigma batches)")
        sigma = values[0]
        img = data["img"]
        bins, grid_hw = ops.resolution_bins(data["img_ids"])
        cfg = self.asag
        meta = dict(stage_role=self.stage_role, sigma=float(sigma), image_tokens=int(img.shape[1]),
                    text_tokens=int(text_tokens), reference_streams=[(kind, int(n)) for kind, _, n in call.streams],
                    batch=int(img.shape[0]), compensation=float(call.compensation),
                    resolution_compensation=float(cfg.resolution_compensation),
                    resolution_reference=cfg.resolution_reference,
                    compensation_reference_tokens=self.reference_tokens,
                    schedule_weight=float(call.weight), stage_scale=float(self._stage_scale),
                    execution=call.execution, unmeasured_execution=call.unmeasured_execution,
                    ramp_multipliers=list(call.ramps),
                    experiment_id=self._run_id, image_kernel=("int8" if call.image_kernel is not None
                                                            and call.image_kernel is not call.kernel else "exact"),
                    routes=describe_routes(call.routes), operator=cfg.describe())
        heads = self.inner.blocks[0].attn.heads
        record = ops.ResolutionRecord(meta, self.blocks, heads, img.device, bins=bins, grid_hw=grid_hw,
                                      references=tuple(kind for kind, _, _ in call.streams))
        self.stats.resolution_records.append(record)
        return record

    def resolution_report(self, stats: Optional[NAGStats] = None) -> list:
        """Host copies of this pass's resolution-diagnostics records (one transfer each)."""
        stats = self.stats if stats is None else stats
        return [record.to_host() for record in stats.resolution_records]

    def describe_stats(self, stats: Optional[NAGStats] = None) -> str:
        s = self.stats if stats is None else stats
        window = ""
        if s.active_sigma_max is not None:
            window = f" guided_sigma_range=[{s.active_sigma_min:.4g}, {s.active_sigma_max:.4g}]"
        text = (f"native_forwards={s.forwards} nag_forwards={s.active_forwards} "
                f"unguided_forwards={s.forwards - s.active_forwards} "
                f"guided_attention_calls={s.guided_attention_calls}{window}")
        if self.asag is not None:
            weights = ""
            if s.weight_max is not None:
                weights = f" schedule_weight_range=[{s.weight_min:.4g}, {s.weight_max:.4g}]"
            if s.inert_forwards:
                # In-window evaluations whose effective operator was zero ran natively (counted in
                # unguided_forwards).
                text += f" zero_operator_in_window_forwards={s.inert_forwards}"
            text += (f" image_correction_calls={s.image_correction_calls}"
                     f" rebalanced_calls={s.rebalanced_calls}"
                     f" text_residual_calls={s.text_residual_calls}"
                     f" reference_propagations={s.reference_propagations}"
                     f" reference_attention_calls={s.reference_attention_calls}"
                     f" extra_backend_attention_calls={s.backend_attention_calls}"
                     f" partition_attention_calls={s.partition_attention_calls}"
                     f" quantized_partition_calls={s.quantized_partition_calls}"
                     f" spark_batched_solves={s.spark_batched_solves} spark_basis_fallbacks={s.spark_basis_fallbacks}"
                     f" fused_spans={s.fused_spans} fused_queries={s.fused_queries}"
                     f" spark_partition_calls={s.spark_partition_calls}"
                     f" spark_partition_fallbacks={s.spark_partition_fallbacks}"
                     f" positive_text_backends={s.positive_text_backends}"
                     + (f" reference_lse_only_calls={s.reference_lse_only_calls}"
                        f" reference_full_output_calls={s.reference_full_output_calls}"
                        f" shared_direction_terms={s.shared_direction_terms}"
                        if self.asag.anchored_fast_path != "off" else "")
                     + (" resolution_compensation=" + ",".join(
                         f"{n}tok:{o:+.4g}" for n, o in s.compensations) + f" reference_tokens={self.reference_tokens}"
                        if s.compensations else "")
                     + (f" token_guided_calls={s.token_guided_calls}"
                        f" token_partition_calls={s.token_partition_calls}"
                        f" token_execution_partitions={s.token_execution_partitions}"
                        f" token_query_spans={s.token_query_spans}"
                        f" token_kernel_calls={s.token_kernel_calls}"
                        f" token_span_bytes_max={s.token_span_bytes_max}"
                        f" token_rewrite_blocks={s.token_rewrite_blocks}"
                        f" token_logsumexp_blocks={s.token_logsumexp_blocks}"
                        f" token_complement_calls={s.token_complement_calls}"
                        f" token_empty_complements={s.token_empty_complements}"
                        if self.asag.token_guidance is not None else "")
                     + f" execution={'+'.join(s.executions) or 'none'}"
                     f" routes={' | '.join(s.routes) or 'none'}{weights}"
                     + f" evaluations={describe_evaluations(s.evaluations, self.asag.ramped)}")
        return text

    def describe_diagnostics(self, stats: Optional[NAGStats] = None) -> Optional[str]:
        """Compact ASAG diagnostics (one device-to-host transfer), or None.

        Every RMS is taken over its own population and names it:

        * ``baseline_rms``: all guided image rows (blocks that correct or
          rebalance); the baseline is the rebalanced attention where
          rebalancing acts, else the native attention.
        * ``global_*`` / ``concept_*``: blocks with that contrast, before
          weights. ``content``/``competition``: decomposed contrasts.
        * ``pooled_correction_rms``: the realized displacement ``out - B``
          (FP32, before the cast) of blocks that inject a correction,
          including the rounding of the addition. ``bounded_correction_rms``
          is the bounded correction tensor itself (before the addition) and
          ``realization_residual_rms`` the difference of the two. Rebalancing
          is not part of either.
        * ``delivered_attribution``: the bounded correction split by the
          realized per-token projection/bound map (bound factor held fixed)
          into global and concept parts; ``attribution_residual_rms`` is the
          FP32 residual of their sum against the bounded correction.
        * ``native_attention_rms`` / ``rebalance_displacement_rms``: rebalanced
          rows whose native baseline was measured (partitioned execution).
        * ``total_displacement_rms``: output minus native attention, over every
          guided row whose native baseline is known (correction-only blocks
          and measured rebalancing).

        ``backend_key_bias`` execution does not measure the native baseline or
        the text mass; those quantities are reported as unmeasured, never
        estimated.
        """
        stats = self.stats if stats is None else stats
        acc = stats.diagnostics
        if acc is None:
            return None
        d = dict(zip(ops.DIAG_FIELDS, acc.cpu().tolist()))
        if d["elements"] <= 0:
            return "no guided image tokens"

        def rms(key, count):
            return f"{math.sqrt(max(d[key], 0.0) / d[count]):.4g}"

        parts = [f"guided_tokens={d['tokens']:.0f}", f"baseline_rms={rms('base_sq', 'elements')}"]
        if d["global_elements"] > 0:
            parts.append(f"global_reference_rms={rms('reference_sq', 'global_elements')} "
                         f"global_raw_contrast_rms={rms('raw_sq', 'global_elements')}")
        if d["concept_elements"] > 0:
            parts.append(f"concept_raw_contrast_rms={rms('concept_sq', 'concept_elements')}")
        if d["decomposed_samples"] > 0:
            content, competition = d["content_sq"], d["competition_sq"]
            denom = math.sqrt(max(content, 0.0) * max(competition, 0.0))
            cosine = d["content_competition"] / denom if denom > 0 else 0.0
            parts.append(f"content_rms={rms('content_sq', 'decomposed_samples')} "
                         f"competition_rms={rms('competition_sq', 'decomposed_samples')} "
                         f"content_competition_cosine={cosine:.4g}")
        if d["correction_elements"] > 0:
            tokens = d["correction_tokens"]
            parts.append(f"pooled_correction_rms={rms('correction_sq', 'correction_elements')} "
                         f"bounded_correction_rms={rms('bounded_sq', 'correction_elements')} "
                         f"realization_residual_rms={rms('displacement_residual_sq', 'correction_elements')} "
                         f"clip_fraction={d['clipped'] / tokens:.4g} "
                         f"mean_bound_factor={d['factor_sum'] / tokens:.4g}")
            if d["parallel_sq"] > 0 or d["orthogonal_sq"] > 0:
                parts.append(f"pre_bound_parallel_rms={rms('parallel_sq', 'correction_elements')} "
                             f"(expansive {rms('expansive_sq', 'correction_elements')}, "
                             f"contractive {rms('contractive_sq', 'correction_elements')}) "
                             f"pre_bound_orthogonal_rms={rms('orthogonal_sq', 'correction_elements')}")
        if d["independent_elements"] > 0:
            tokens = d["independent_tokens"]
            terms = " ".join(
                f"{kind}(pre_projection_rms={rms(f'independent_{kind}_pre_projection_sq', 'independent_elements')} "
                f"pre_bound_rms={rms(f'independent_{kind}_pre_bound_sq', 'independent_elements')} "
                f"bounded_rms={rms(f'independent_{kind}_bounded_sq', 'independent_elements')} "
                f"clip_fraction={d[f'independent_{kind}_clipped'] / tokens:.4g} "
                f"mean_bound_factor={d[f'independent_{kind}_factor_sum'] / tokens:.4g})"
                for kind in ("global", "concept"))
            parts.append(f"independent_budget[tokens={tokens:.0f}]: "
                         f"correction_rms={rms('independent_correction_sq', 'independent_elements')} "
                         f"bounded_rms={rms('independent_bounded_sq', 'independent_elements')} "
                         f"realization_residual_rms="
                         f"{rms('independent_displacement_residual_sq', 'independent_elements')} {terms}")
        if d["rebalanced_elements"] > 0:
            parts.append(f"native_attention_rms={rms('native_sq', 'rebalanced_elements')} "
                         f"rebalance_displacement_rms={rms('rebalance_sq', 'rebalanced_elements')}")
        if d["mass_samples"] > 0:
            parts.append(f"text_mass_native={d['text_mass_native'] / d['mass_samples']:.4g} "
                         f"text_mass_adjusted={d['text_mass_adjusted'] / d['mass_samples']:.4g}")
        if d["total_elements"] > 0:
            parts.append(f"total_displacement_rms={rms('total_sq', 'total_elements')}")
        if d["unmeasured_native_elements"] > 0:
            share = d["unmeasured_native_elements"] / d["elements"]
            parts.append(f"unmeasured(backend_key_bias)=native_attention,text_mass,rebalance_displacement,"
                         f"total_displacement unmeasured_fraction={share:.4g}")
        for kind in ("global", "concept"):
            text = _reference_diagnostics(getattr(self, "asag", None), kind, d, rms)
            if text is not None:
                parts.append(text)
        if d["joint_elements"] > 0:
            g, c = d["joint_global_sq"], d["joint_concept_sq"]
            denom = math.sqrt(max(g, 0.0) * max(c, 0.0))
            cosine = f"{d['joint_dot'] / denom:.4g}" if denom > 0 else "undefined(zero_norm)"
            ratio = f"{math.sqrt(c / g):.4g}" if g > 0 else "undefined(zero_global)"
            parts.append(f"joint_references(pre_projection,pre_bound)[elements={d['joint_elements']:.0f}]: "
                         f"global_weighted_rms={rms('joint_global_sq', 'joint_elements')} "
                         f"concept_weighted_rms={rms('joint_concept_sq', 'joint_elements')} "
                         f"concept_to_global_rms_ratio={ratio} weighted_cosine={cosine}")
        if d["delivered_elements"] > 0:
            g, c, dot = d["delivered_global_sq"], d["delivered_concept_sq"], d["delivered_dot"]
            denom = math.sqrt(max(g, 0.0) * max(c, 0.0))
            cosine = f"{dot / denom:.4g}" if denom > 0 else "undefined(zero_norm)"
            total = g + c + 2.0 * dot
            share = f"{(c + dot) / total:.4g}" if total > 0 else "undefined(zero_delivered)"
            basis = ("realized_per_token_projection_and_bound" if d["independent_elements"] <= 0
                     else "separately_bounded_corrections" if d["correction_elements"] <= 0
                     else "realized_map(shared_rows)+separately_bounded(independent_rows)")
            parts.append(f"delivered_attribution({basis})"
                         f"[elements={d['delivered_elements']:.0f}]: "
                         f"global_rms={rms('delivered_global_sq', 'delivered_elements')} "
                         f"concept_rms={rms('delivered_concept_sq', 'delivered_elements')} "
                         f"cosine={cosine} concept_energy_share={share} "
                         f"attribution_residual_rms={rms('delivered_residual_sq', 'delivered_elements')}")
        elif d["joint_elements"] > 0 and getattr(self, "asag", None) is not None \
                and not ops.attribution_supported(self.asag.correction_spec):
            parts.append("delivered_attribution=unavailable(legacy_nag bound is affine in the correction)")
        return " ".join(parts)

    def verify(self) -> None:
        """Fail if a guided forward did not reach every native block."""
        s = self.stats
        if s.guided_attention_calls != s.active_forwards * self.blocks:
            raise RuntimeError(
                "Krea 2 NAG guided %d block attention calls for %d NAG evaluations of a %d-block model; "
                "an incompatible patch or wrapper bypassed native Krea 2 blocks"
                % (s.guided_attention_calls, s.active_forwards, self.blocks)
            )


def _note_provenance(owner: "Krea2NAG", data: dict, options: dict) -> None:
    """Opt-in generation provenance of one native forward: the evaluation's sigma snapshot (shared
    with every other reader of the evaluation) and its token schedule-slot weights; at the pass's
    first forward also its sampler sigma grid (one host transfer per pass) and token counts."""
    stats = owner.stats
    if not stats.provenance:
        knots = options.get("sample_sigmas")
        img, txt = data.get("img"), data.get("txt")
        stats.provenance = {
            "image_tokens": int(img.shape[1]) if torch.is_tensor(img) and img.ndim == 3 else None,
            "text_tokens": int(txt.shape[1]) if torch.is_tensor(txt) and txt.ndim == 3 else None,
            "batch": int(img.shape[0]) if torch.is_tensor(img) and img.ndim == 3 else None,
            "sample_sigmas": (ops.sigma_values(knots) if torch.is_tensor(knots)
                              else "unavailable(the sampler passed no sample_sigmas)")}
    sigmas = options.get("sigmas")
    if not torch.is_tensor(sigmas) or sigmas.numel() < 1:
        stats.provenance_evaluations.append((None, ()))
        return
    values = evaluation_sigmas(options)
    weights = ()
    if getattr(owner, "_token", None) is not None and len(set(values)) == 1:
        weights = owner._token.weights(values[0])
    stats.provenance_evaluations.append((values[0] if len(set(values)) == 1 else list(values), weights))


class _PostInput:
    """Native ``post_input`` patch; appends negative text and arms the override."""

    def __init__(self, owner: Krea2NAG):
        self.owner = owner

    def __call__(self, data: dict) -> dict:
        owner = self.owner
        options = data["transformer_options"]
        owner.stats.forwards += 1
        if owner._provenance != "off":
            _note_provenance(owner, data, options)
        if owner.asag is not None:
            return self._asag(data, options)
        if not owner.active(options):
            return data
        branches = options.get("cond_or_uncond")
        if branches is not None and any(b != 0 for b in branches):
            raise RuntimeError(
                "Krea 2 NAG requires CFG 1.0: an unconditional branch was evaluated together with NAG"
            )
        if options.get("reference_image_num_tokens"):
            raise RuntimeError(
                "Krea 2 NAG does not support reference latents (Krea 2 edit / reference conditioning); "
                "remove the references or disable NAG"
            )
        if "optimized_attention_override" in options and getattr(
                options["optimized_attention_override"], "_krea2_nag_call", None) is not None:
            raise RuntimeError("Krea 2 NAG was re-entered within one model evaluation")
        img, txt = data["img"], data["txt"]
        if img.ndim != 3 or txt.ndim != 3 or img.shape[0] != txt.shape[0]:
            raise RuntimeError("Krea 2 NAG received an unexpected native input layout")
        negative = owner.negative_text(txt.shape[0], txt.device, txt.dtype, options)
        if negative.shape[0] != txt.shape[0] or negative.shape[2] != img.shape[2]:
            raise RuntimeError("Krea 2 NAG negative text features do not match the image stream")
        previous = options.get("optimized_attention_override")
        if (not attention_override_supported(previous) or
                (spark.spark_owner(previous, _dense_override) is not None
                 and spark.spark_options_owner(options, _dense_override) is None)):
            raise Krea2NAGUnsupported("Krea 2 NAG attention override changed to an unverified dispatcher")
        routes = block_routes(owner.inner, previous)
        call = _Call(owner, txt.shape[1], img.shape[1], negative.shape[1], routes=routes)
        options["optimized_attention_override"] = _AttentionOverride(call, previous)
        out = dict(data)
        out["img"] = torch.cat((img, negative), dim=1)
        img_ids = data["img_ids"]
        out["img_ids"] = torch.cat((img_ids, img_ids.new_zeros(
            (img_ids.shape[0], negative.shape[1], img_ids.shape[2]))), dim=1)
        owner.stats.active_forwards += 1
        return out

    def _asag(self, data: dict, options: dict) -> dict:
        owner = self.owner
        inside, sigma, schedule = owner._schedule(options)
        plan = owner.plan
        # Token guidance has its own window: outside the ASAG window it can act alone
        # (every ASAG operator then has weight 0 at this evaluation).
        token_weights = owner.token_weights(options, sigma) if plan.token_active else ()
        token_weight = max(token_weights) if token_weights else 0.0
        if not inside and token_weight <= 0.0:
            return data
        if not inside:
            schedule = 0.0
        weight = schedule * owner._stage_scale
        ramps = owner.asag.ramp_multipliers(owner.progress(options, sigma))
        compensation = 0.0
        if plan.compensation and inside:
            # Known before any kernel is resolved: an evaluation at the
            # reference token count gets offset 0.
            compensation = owner.asag.compensation_offset(int(data["img"].shape[1]), owner.reference_tokens)
            if ramps[3] != 1.0:
                compensation *= ramps[3]
            _check_offsets(owner, schedule, compensation, int(data["img"].shape[1]), ramps[2])
        measures = plan.measures and inside
        if ((weight <= 0.0 or not _operates_now(plan, ramps)) and compensation == 0.0 and not measures
                and token_weight <= 0.0):
            # Nothing acts at this evaluation: native attention, no override armed. Counted as an
            # in-window evaluation whose effective operator is zero (schedule weight, ramp
            # multipliers, or a zero compensation offset), not as a bypass.
            owner.stats.inert_forwards += 1
            return data
        stats = owner.stats
        if sigma is not None:
            stats.note_sigma(sigma)
        stats.note_weight(weight)
        branches = options.get("cond_or_uncond")
        if branches is not None and any(b != 0 for b in branches):
            raise RuntimeError(
                "Krea 2 ASAG requires CFG 1.0: an unconditional branch was evaluated together with ASAG"
            )
        if options.get("reference_image_num_tokens"):
            raise RuntimeError(
                "Krea 2 ASAG does not support reference latents (Krea 2 edit / reference conditioning)"
            )
        if "optimized_attention_override" in options and getattr(
                options["optimized_attention_override"], "_krea2_nag_call", None) is not None:
            raise RuntimeError("Krea 2 ASAG was re-entered within one model evaluation")
        img, txt = data["img"], data["txt"]
        if img.ndim != 3 or txt.ndim != 3 or img.shape[0] != txt.shape[0]:
            raise RuntimeError("Krea 2 ASAG received an unexpected native input layout")
        previous = options.get("optimized_attention_override")
        if (not attention_override_supported(previous) or
                (spark.spark_owner(previous, _dense_override) is not None
                 and spark.spark_options_owner(options, _dense_override) is None)):
            raise Krea2NAGUnsupported("Krea 2 ASAG attention override changed to an unverified dispatcher")
        routes = block_routes(owner.inner, previous)
        # Execution follows the operators of this evaluation: outside the token window the plan
        # without token guidance decides (execution=auto then keeps the route ASAG alone would use).
        plan_now = plan if token_weight > 0.0 or not plan.token_active else owner.plan_without_token
        _check_sol_plan(owner.asag, plan_now, routes, owner.references)
        execution, kernel, image_kernel = _resolve_execution(owner, routes, txt.device, txt.dtype, plan_now)
        lse_only = _resolve_lse_only(owner, execution, kernel, txt.device, txt.dtype)
        stats.note_execution(execution)
        spark_kernel, spark_ineligible = (None, ())
        if execution == "partitioned_spark":
            spark_kernel, spark_ineligible = _spark_partitions(
                options, previous, img.shape[1], txt.device, txt.dtype, owner.inner.blocks)
            stats.spark_partition_evaluations += 1
            stats.spark_partition_plan = owner._spark_block_plan(
                schedule, ramps, compensation, token_weights, measures, spark_ineligible)
            stats.spark_partition_realized = [None] * owner.blocks
        if describe_routes(routes) not in stats.routes:
            stats.routes = stats.routes + (describe_routes(routes),)
        # A reference whose ramp multiplier is 0 at this evaluation contributes nothing in any block:
        # its stream is neither encoded nor propagated (streams are rebuilt at every evaluation).
        # (Sol-Krea2 serves its snapshotted reference context itself: its streams are kept.)
        skip = () if any(r.kind == "sol_krea2" for r in routes) else tuple(
            kind for kind, m in (("global", ramps[0]), ("concept", ramps[1])) if m == 0.0 or not inside)
        if plan.token_active and txt.shape[1] != owner._token.metadata.rows:
            raise RuntimeError(
                "Krea 2 token guidance: the positive text has %d tokens; its semantic targets were resolved for %d "
                "(stale semantic metadata or a different prompt)" % (txt.shape[1], owner._token.metadata.rows))
        streams = owner.reference_texts(txt, options, skip)
        rows, start = [], txt.shape[1] + img.shape[1]
        for kind, text in streams:
            if text.shape[0] != txt.shape[0] or text.shape[2] != img.shape[2]:
                raise RuntimeError("Krea 2 ASAG reference text features do not match the image stream")
            rows.append((kind, start, int(text.shape[1])))
            start += int(text.shape[1])
        call = _Call(owner, txt.shape[1], img.shape[1], sum(r[2] for r in rows),
                     streams=tuple(rows), weight=weight, schedule=schedule, execution=execution,
                     kernel=kernel, image_kernel=image_kernel, routes=routes, lse_only_kernel=lse_only,
                     spark_image_kernel=spark_kernel, spark_ineligible=spark_ineligible,
                     compensation=compensation, ramps=ramps,
                     unmeasured_execution=_unmeasured_execution(owner, routes, execution, plan_now),
                     token_weight=token_weight, token_weights=token_weights)
        if sigma is None and plan.token_active and owner._token.diagnostics:
            # Token diagnostics report each evaluation with its sigma (the evaluation's snapshot;
            # diagnostics only).
            sigmas = options.get("sigmas")
            if torch.is_tensor(sigmas) and sigmas.numel() >= 1:
                sigma = float(evaluation_sigmas(options)[0])
        stats.evaluations.append((sigma, float(weight)) + tuple(float(m) for m in ramps) + (float(compensation),))
        if plan.compensation:
            stats.note_compensation(int(img.shape[1]), compensation)
        if measures:
            call.measurement = owner.measurement(data, options, txt.shape[1], call)
        options["optimized_attention_override"] = _AttentionOverride(call, previous)
        out = dict(data)
        if streams:
            out["img"] = torch.cat((img,) + tuple(text for _, text in streams), dim=1)
            img_ids = data["img_ids"]
            out["img_ids"] = torch.cat((img_ids, img_ids.new_zeros(
                (img_ids.shape[0], call.negative_tokens, img_ids.shape[2]))), dim=1)
        stats.active_forwards += 1
        return out


def describe_evaluations(entries, ramped: bool) -> str:
    """Per-evaluation coefficients: sigma, schedule x stage weight, ramps (when ramped), compensation offset."""
    items = []
    for sigma, weight, g, c, gain, comp, offset in entries:
        text = ("sigma=unread" if sigma is None else f"sigma={sigma:.6g}") + f":w={weight:.4g}"
        if ramped:
            text += f":ramps(global={g:.4g},concept={c:.4g},gain={gain:.4g},compensation={comp:.4g})"
        if offset:
            text += f":compensation_offset={offset:+.4g}"
        items.append(text)
    return "[" + "; ".join(items) + "]"


def _operates_now(plan, ramps) -> bool:
    """Whether an operator other than compensation and measurement acts at this evaluation's ramp multipliers."""
    return ((any(plan.global_contrast) and ramps[0] > 0.0) or (any(plan.concept_contrast) and ramps[1] > 0.0)
            or (any(plan.rebalance) and ramps[2] > 0.0) or any(r > 0.0 for r in plan.residual))


def _check_offsets(owner: "Krea2NAG", schedule: float, compensation: float, image_tokens: int,
                   gain_ramp: float = 1.0) -> None:
    """Reject a composed text-key logit offset beyond the supported range, per block.

    The offset a block applies is its rebalancing offset (log gain x sigma
    schedule x block multiplier x gain ramp, where rebalancing acts) plus the
    (ramped) resolution compensation; offsets of opposite sign cancel.
    """
    cfg, plan = owner.asag, owner.plan
    for block, multiplier in enumerate(plan.correction):
        offset = (cfg.log_gain * schedule * multiplier * gain_ramp if plan.rebalance[block] else 0.0) + compensation
        if abs(offset) > asag_config.MAX_LOG_ODDS_OFFSET:
            raise Krea2NAGUnsupported(
                "Krea 2 ASAG block %d: text-key logit offset %.4g (resolution compensation %.4g: beta %g, %d image "
                "tokens, reference %d; plus the text_attention_gain offset) exceeds the supported log-odds offset %g"
                % (block, offset, compensation, cfg.resolution_compensation, image_tokens, owner.reference_tokens,
                   asag_config.MAX_LOG_ODDS_OFFSET))


def _check_sol_plan(cfg, plan, routes, references) -> None:
    """Sol-Krea2 serves exactly one snapshotted text reference context."""
    if not any(r.kind == "sol_krea2" for r in routes):
        return
    problems = []
    if plan.needs_image_only:
        problems.append("the image_only reference (direct_semantic, semantic_rebalance) has no text context")
    if plan.needs_concept:
        problems.append("concept guidance adds a second reference context")
    if plan.needs_partitions or any(plan.rebalance) or plan.compensation:
        problems.append("partitioned execution and text-odds rebalancing need dense partition statistics")
    if plan.needs_global_text and any(t is None for kind, t in references if kind == "global"):
        problems.append("the zero_conditioning reference has no snapshotted length (connect the positive "
                        "conditioning through the Scale-Locked sampler, or use provided_conditioning)")
    if problems:
        raise Krea2NAGUnsupported(
            "Krea 2 ASAG with the Sol-Krea2 sparse override supports one snapshotted text reference "
            "(zero_conditioning or provided_conditioning) with backend execution: " + "; ".join(problems)
        )


_DIAG_PREFIX = {"global": "global_ref_", "concept": "concept_ref_"}


def _reference_diagnostics(cfg, kind, d, rms) -> Optional[str]:
    """One reference's own populations, labelled with its resolved operator."""
    prefix = _DIAG_PREFIX[kind]

    def get(name):
        return d[prefix + name]

    if get("contributions") <= 0:
        return None
    basis = None
    if cfg is None:
        strength, label = float("nan"), "operator=unknown"
    elif kind == "global":
        strength = cfg.strength
        if cfg.reference_mode == "image_only":
            label = "image_only"
        else:
            operator = cfg.global_operator
            basis = operator.basis
            label = operator.describe() + (" (undecomposed)" if operator.neutral else "")
    else:
        strength = cfg.concept_strength
        operator = cfg.concept_operator
        basis = operator.basis
        label = (f"{cfg.concept_decomposition} " + operator.describe()
                 + (" (undecomposed)" if operator.neutral else ""))
    items = [f"{kind}_reference[{label} strength={strength:g}]:",
             f"contributions={get('contributions'):.0f}"]
    if get("tokens") > 0:
        items.append(f"mean_reference_tokens={get('tokens') / get('contributions'):.4g}")
    samples = get("mass_samples")
    if samples > 0:
        items.append(f"p_mean={get('p_sum') / samples:.4g} q_mean={get('q_sum') / samples:.4g} "
                     f"mass_difference_mean={get('diff_sum') / samples:.4g} "
                     f"mass_difference_rms={math.sqrt(max(get('diff_sq'), 0.0) / samples):.4g} "
                     f"positive_fraction={get('diff_positive') / samples:.4g} "
                     f"negative_fraction={get('diff_negative') / samples:.4g} "
                     f"zero_fraction={get('diff_zero') / samples:.4g}")
    if get("decomposed_elements") > 0:
        content, competition = get("content_sq"), get("competition_sq")
        alternate = get("alternate_competition_sq")
        denom = math.sqrt(max(competition, 0.0) * max(alternate, 0.0))
        cosine = f"{get('competition_alternate_dot') / denom:.4g}" if denom > 0 else "undefined(zero_norm)"
        other = "symmetric" if basis in ("positive_anchored", "continuous") else "positive_anchored"
        items.append(f"content_rms={rms(prefix + 'content_sq', prefix + 'decomposed_elements')} "
                     f"competition_rms={rms(prefix + 'competition_sq', prefix + 'decomposed_elements')} "
                     f"{other}_competition_rms={rms(prefix + 'alternate_competition_sq', prefix + 'decomposed_elements')} "
                     f"competition_{other}_cosine={cosine}")
        if basis == "continuous":
            anchored = get("anchored_competition_sq")
            denom = math.sqrt(max(competition, 0.0) * max(anchored, 0.0))
            cosine = f"{get('competition_anchored_dot') / denom:.4g}" if denom > 0 else "undefined(zero_norm)"
            items.append(f"positive_anchored_competition_rms="
                         f"{rms(prefix + 'anchored_competition_sq', prefix + 'decomposed_elements')} "
                         f"competition_positive_anchored_cosine={cosine}")
    if get("weighted_elements") > 0:
        items.append(f"weighted_correction_rms(pre_projection,pre_bound)="
                     f"{rms(prefix + 'weighted_sq', prefix + 'weighted_elements')}")
    if get("coefficient_samples") > 0 and basis == "continuous":
        items.append(f"mixture_coefficients(this_reference,fixed_input,pre_projection,pre_bound): "
                     f"image_range=[{get('image_coefficient_min'):.4g}, {get('image_coefficient_max'):.4g}] "
                     f"positive_range=[{get('coefficient_min'):.4g}, {get('coefficient_max'):.4g}] "
                     f"reference_range=[{get('reference_coefficient_min'):.4g}, "
                     f"{get('reference_coefficient_max'):.4g}] "
                     f"positive_outside_unit_interval_fraction="
                     f"{get('coefficient_outside') / get('coefficient_samples'):.4g}")
    elif get("coefficient_samples") > 0:
        items.append(f"extrapolated_coefficient(p+c(p-q),pre_projection,pre_bound)_range="
                     f"[{get('coefficient_min'):.4g}, {get('coefficient_max'):.4g}] "
                     f"outside_unit_interval_fraction="
                     f"{get('coefficient_outside') / get('coefficient_samples'):.4g}")
    return " ".join(items)


def _diag_contributions(diag, references, streams) -> None:
    """Count each contributing reference once per guided block (and its text tokens)."""
    tokens = {kind: n for kind, _, n in streams}
    for reference in references:
        kind = reference[0]
        prefix = _DIAG_PREFIX[kind]
        diag[ops.DIAG[prefix + "contributions"]] += 1
        # An image_only reference (no reference rows) has no text tokens.
        if reference[2] is not None:
            diag[ops.DIAG[prefix + "tokens"]] += tokens.get(kind, 0)


def _diag_weighted(diag, kind, term, previous) -> None:
    """Count one weighted correction; with ``previous`` = (kind, term) of the other reference, their joint statistics.

    Must run before ``term`` is added to ``previous``.
    """
    prefix = _DIAG_PREFIX[kind]
    diag[ops.DIAG[prefix + "weighted_elements"]] += term.numel()
    diag[ops.DIAG[prefix + "weighted_sq"]] += ops.sq_sum(term)
    if previous is not None:
        other_kind, other = previous
        g, c = (other, term) if other_kind == "global" else (term, other)
        diag[ops.DIAG["joint_elements"]] += term.numel()
        diag[ops.DIAG["joint_global_sq"]] += ops.sq_sum(g)
        diag[ops.DIAG["joint_concept_sq"]] += ops.sq_sum(c)
        diag[ops.DIAG["joint_dot"]] += (g * c).sum(-1).double().sum()


def _diag_contrast(diag, kind, raw, reference) -> None:
    """Count one unweighted reference contrast in its own (global or concept) population."""
    if kind == "global":
        diag[ops.DIAG["global_elements"]] += raw.numel()
        diag[ops.DIAG["raw_sq"]] += ops.sq_sum(raw)
        diag[ops.DIAG["reference_sq"]] += ops.sq_sum(reference.float())
    else:
        diag[ops.DIAG["concept_elements"]] += raw.numel()
        diag[ops.DIAG["concept_sq"]] += ops.sq_sum(raw)


def _resolve_execution(owner: Krea2NAG, routes, device, dtype, plan=None):
    """(execution, kernel, image_kernel) for an ASAG evaluation.

    Explicit partition modes return their name; other paths are backend or key_bias.
    ``kernel`` is the exact partition kernel; ``image_kernel`` computes the
    image-key partition (the same exact kernel, or Comfy Kitchen INT8 with
    LSE for ``partitioned_int8`` and the fallback for ``partitioned_spark``). ``auto`` keeps the effective routes
    (backend execution) unless the plan needs partition statistics, or every
    block's route is exact dense PyTorch attention, which partitioned kernels
    reproduce; it never selects the quantized partition. Mixed routes keep
    their backends. Every choice and every change of backend is logged once.
    ``plan`` is the plan of this evaluation (default: the stage plan).
    """
    cfg = owner.asag
    plan = owner.plan if plan is None else plan
    label = describe_routes(routes)
    if cfg.execution == "backend" or not plan.changes_image_rows:
        # No block of this stage changes image rows (e.g. text residual only):
        # nothing would consume partition statistics or a key bias.
        return "backend", None, None
    if cfg.execution == "backend_key_bias":
        unsupported = sorted({r.name for b, r in enumerate(routes)
                              if (plan.rebalance[b] or plan.compensation) and not (r.key_bias and r.rectangular)})
        if unsupported:
            raise Krea2NAGUnsupported(
                "execution=backend_key_bias needs a backend that accepts a compact additive text-key bias "
                "(Comfy Kitchen INT8) on every rebalanced block; this model uses " + ", ".join(unsupported)
            )
        _log_once(owner, ("key_bias", label),
                  "Krea 2 ASAG backend_key_bias execution: %s; rebalanced image queries add log(gain) to "
                  "text-key logits through that backend", label)
        return "key_bias", None, None
    need = plan.needs_partitions
    if cfg.execution == "auto" and not need and not all(r.exact_dense for r in routes):
        _log_once(owner, ("auto", label),
                  "Krea 2 ASAG execution=auto keeps the selected attention route (%s): backend execution", label)
        return "backend", None, None
    quantized = cfg.execution in ("partitioned_int8", "partitioned_spark")
    sparse = sorted({r.name for r in routes if r.kind == "sol_krea2"})
    if sparse:
        failures = ("the active attention override (Sol-Krea2) is a sparse approximation without "
                    "partition statistics",)
        kernel = None
    else:
        head_dim = owner.inner.blocks[0].attn.headdim
        kernel, failures = ops.lse_kernel(device, dtype, head_dim)
    image_kernel = kernel
    if kernel is not None and quantized:
        image_kernel, int8_failures = ops.int8_lse_kernel(device, dtype, head_dim, text_kernel=kernel)
        if image_kernel is None:
            raise Krea2NAGUnsupported(
                 "Krea 2 ASAG execution=%s is unavailable on %s %s (%s). It needs a Comfy Kitchen "
                "build whose int8_attention accepts return_lse=True on a supported CUDA GPU; use "
                "execution=partitioned for exact partitions" % (cfg.execution, device, dtype, "; ".join(int8_failures))
            )
        _log_once(owner, ("partitioned_int8", str(device), str(dtype)),
                  "Krea 2 ASAG %s execution: dense image-key kernel %s on %s %s (qualified "
                  "against FP64: LSE error <= %g nats, output relative RMS error <= %g); text-key partitions "
                  "and reference rows use %s", cfg.execution, image_kernel.name, device, dtype, ops.INT8_LSE_TOLERANCE,
                  ops.INT8_OUTPUT_NRMSE, kernel.name)

    if kernel is not None:
        execution = cfg.execution if quantized else "partitioned"
        square = sorted({r.name for r in routes if not r.rectangular})
        _log_once(owner, ("partitioned", kernel.name, str(device), str(dtype), label, quantized),
                  "Krea 2 ASAG %s execution (%s): guided blocks compute image-row attention from partitions "
                  "(log-sum-exp recombination); image-key partition: %s; text-key partitions: %s on %s %s; "
                  "selected route: %s; positive text rows: %s",
                  execution,
                  "required by the operator" if need else ("requested" if cfg.execution != "auto"
                                                           else "auto, dense PyTorch route"),
                  (f"Spark when eligible, otherwise {image_kernel.name}" if execution == "partitioned_spark"
                   else f"{image_kernel.name} (INT8, approximate)" if quantized else kernel.name),
                  kernel.name, device, dtype, label,
                  ("rectangular dense fallback (symmetric partitions with active references)" if any(r.kind == "spark_attn" for r in routes)
                   else "partition kernel (square-only route: " + ", ".join(square) + ")" if square
                   else "selected route"))
        return execution, kernel, image_kernel
    if cfg.execution in asag_config.PARTITION_EXECUTIONS or need:
        raise Krea2NAGUnsupported(
            "Krea 2 ASAG partitioned execution is unavailable on %s %s (%s); use execution=backend with "
            "text_attention_gain=1 and neutral content/competition weights"
            % (device, dtype, "; ".join(failures) or "no fused LSE kernel")
        )
    _log_once(owner, ("fallback", str(device), str(dtype)),
              "Krea 2 ASAG execution=auto: no qualified partition kernel on %s %s (%s); backend execution (%s)",
              device, dtype, "; ".join(failures), label)
    return "backend", None, None


def _spark_partitions(options, previous, image_tokens, device, dtype, blocks):
    """Resolve grouped Spark over the unpadded image partition once per evaluation."""
    patch = spark.spark_owner(previous, _dense_override)
    if patch is None:
        return None, ("no verified Spark selector",) * len(blocks)
    import comfy_kitchen as ck

    run = getattr(ck, "spark_attention_with_lse", None)
    available = getattr(ck, "spark_attention_lse_is_available", None)
    if not callable(run) or not callable(available):
        return None, ("Comfy Kitchen Spark LSE capability unavailable",) * len(blocks)
    if device.type != "cuda" or dtype not in (torch.float16, torch.bfloat16):
        return None, ("Spark LSE requires CUDA fp16/bf16",) * len(blocks)
    # Grouping calls torch.linalg.eigh, which is not CUDA-graph-safe.
    # Predict this condition before any per-block tensor inspection.
    if _spark_stream_capturing(device):
        return None, ("Spark key grouping requires an uncaptured CUDA stream",) * len(blocks)
    if image_tokens < patch.min_tokens:
        return None, (f"{image_tokens} image tokens below Spark minimum",) * len(blocks)
    sigma_options = options
    if options.get("sigmas") is not None:
        values = evaluation_sigmas(options)
        if any(not patch.sigma_end <= value <= patch.sigma_start for value in values):
            return None, ("outside Spark sigma window",) * len(blocks)
        sigma_options = {**options, "sigmas": values}
    available_widths = {width: available(device, width) for width in {b.attn.headdim for b in blocks}}
    reasons = tuple(
        patch.dense_reason(sigma_options, image_tokens, block)
        or (None if available_widths[model_block.attn.headdim] else "Spark LSE kernel unavailable for head width")
        for block, model_block in enumerate(blocks)
    )
    ratio = patch.topk_ratio  # Native Krea 2 has no video duration ramp.
    if not 0.0 < ratio < 1.0:
        return None, ("invalid Spark top-k ratio",) * len(blocks)

    def partition(q, k, v, scale):
        out, lse = run(*(x.transpose(1, 2) for x in (q, k, v)), topk_ratio=ratio, scale=scale)
        return out.transpose(1, 2), lse

    partition.basis_stats = getattr(ck, "spark_basis_stats", None)
    return ops.LSEKernel("comfy_kitchen_spark_lse", partition), reasons


def _spark_stream_capturing(device):
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    with torch.cuda.device(device):
        return torch.cuda.is_current_stream_capturing()


# Explicit local diagnostic only. A capture blocks the caller and stores
# prompt-derived tensors, so never enable this for latency measurements.
_CAPTURE = os.getenv("SLRD_SPARK_FIXTURE", "")


def _capture_partition(call, block, q, k, v, parts, scale, log_gain, strength):
    role, _, rest = _CAPTURE.partition(":")
    index, _, path = rest.partition(":")
    if (role != call.owner.stage_role or index != str(block) or not path or not parts
            or len(call.streams) != 1 or call.streams[0][0] != "global"
            or _spark_stream_capturing(q.device)):
        return
    p, i = call.positive_tokens, call.image_tokens
    _, start, n = call.streams[0]
    try:
        # Exclusive creation elects a single writer, also across processes.
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        return
    with os.fdopen(fd, "wb") as stream:
        data = {"groups": [(rows.tolist(), math.exp(g)) for rows, g, _ in parts],
                "strength": float(strength), "text_gain": math.exp(log_gain),
                "scale": float(scale) if scale is not None else q.shape[-1] ** -0.5,
                "stage": role, "block": int(block)}
        for name, x in zip(("q", "k", "v"), (q, k, v)):
            # One CPU copy per joint tensor. Save views sharing the original
            # pitches, including gaps between positive and reference tokens.
            joint = x.detach().cpu()
            data["text_" + name] = joint[:, :, :p]
            data[name] = joint[:, :, p:p+i]
            data["ref_" + name] = joint[:, :, start:start+n]
        torch.save(data, stream)
    _LOGGER.info("Captured Krea 2 %s block %d attention fixture", role, block)


# Explicit diagnostic only (krea2_spark_shadow.py). Each Spark block also runs
# its dense image-key kernel and synchronizes; never time a shadowed run.
_SHADOW = os.getenv("SLRD_SPARK_SHADOW", "")


def _shadow_partition(call, block, q, k, v, scale, spark_result, dense_kernel):
    """Record Spark against the image-key kernel the block uses without Spark."""
    with torch.no_grad():
        dense = ops.attention_lse(dense_kernel, q, k, v, scale)
    owner = call.owner
    _sibling("krea2_spark_shadow").record(
        _SHADOW, spark_result, dense, stage=owner.stage_role, tokens=int(call.image_tokens),
        evaluation=int(owner.stats.spark_partition_evaluations), block=int(block),
        spark=call.spark_image_kernel.name, dense=dense_kernel.name, dtype=str(q.dtype), heads=int(q.shape[1]))


def _spark_tensor_reason(q, k, v):
    if (q.shape != k.shape or q.shape != v.shape or q.device != k.device or q.device != v.device
            or q.dtype not in (torch.float16, torch.bfloat16) or q.dtype != k.dtype or q.dtype != v.dtype):
        return "unsupported Spark Q/K/V shapes, devices or dtypes"
    if _spark_stream_capturing(q.device):
        return "Spark key grouping requires an uncaptured CUDA stream"
    if any(x.stride(-1) != 1 or x.data_ptr() % 16
           or any(size > 1 and stride % 8 for size, stride in zip(x.shape[:-1], x.stride()[:-1]))
           for x in (q, k, v)):
        return "unaligned Spark Q/K/V layout"
    return None


def _unmeasured_execution(owner: Krea2NAG, routes, execution: str, plan=None) -> str:
    """The execution this evaluation would use with resolution diagnostics off.

    Measurement needs partition statistics, so it can turn ``auto`` (and an
    evaluation with no other partition consumer) into partitioned execution;
    this is the choice ``_resolve_execution`` makes for the same plan without
    the measurement. Kernel availability is unchanged by the measurement.
    """
    plan = owner.plan if plan is None else plan
    if not plan.measures:
        return execution
    cfg = owner.asag
    unmeasured = replace(plan, measures=False)
    if cfg.execution == "backend" or not unmeasured.changes_image_rows:
        return "backend"
    if (cfg.execution == "auto" and not unmeasured.needs_partitions
            and not all(r.exact_dense for r in routes)):
        return "backend"
    return execution


def _resolve_lse_only(owner: Krea2NAG, execution, text_kernel, device, dtype):
    """Value-free reference LSE kernel for anchored_fast_path, or None (full-output partitions).

    Requested by ``auto``, ``required`` and ``lse_only`` for partitioned
    executions with an eligible reference. The kernel is qualified together
    with ``text_kernel``, the full-output kernel of the positive text and
    reference text-row partitions. ``auto`` falls back to the full-output
    reference partition (logged); the strict modes raise. Only selection and
    qualification fall back: an error raised by a later production-shape
    launch propagates.
    """
    cfg = owner.asag
    if not cfg.lse_only_requested or execution not in asag_config.PARTITION_EXECUTIONS:
        return None
    plan = owner.plan
    if not any(plan.operator(kind) is not None and plan.operator(kind).value_free
               for kind in cfg.fast_path_references):
        return None
    head_dim = owner.inner.blocks[0].attn.headdim
    kernel, failures = ops.lse_only_kernel(device, dtype, head_dim, text_kernel=text_kernel)
    if kernel is None:
        if cfg.anchored_fast_path in ("required", "lse_only"):
            raise Krea2NAGUnsupported(
                "Krea 2 ASAG anchored_fast_path=%s: no qualified LSE-only reference kernel on %s %s (%s); use "
                "anchored_fast_path=auto to fall back to the full-output reference partition, or off"
                % (cfg.anchored_fast_path, device, dtype, "; ".join(failures) or "none available"))
        _log_once(owner, ("lse_only_fallback", str(device), str(dtype)),
                  "Krea 2 ASAG anchored_fast_path=auto: no qualified LSE-only reference kernel on %s %s (%s); "
                  "eligible references use the full-output reference partition", device, dtype,
                  "; ".join(failures) or "none available")
        return None
    _log_once(owner, ("lse_only", kernel.name, text_kernel.name, str(device), str(dtype)),
              "Krea 2 ASAG anchored_fast_path=%s: positive-anchored competition-only references compute their "
              "image-query reference partition as log-sum-exp only with %s on %s %s (qualified against FP64 within "
              "%g nats and against %s within %g nats on small probes; no value output); reference text rows are "
              "unchanged", cfg.anchored_fast_path, kernel.name, device, dtype, ops.LSE_ONLY_TOLERANCE,
              text_kernel.name, ops.LSE_PAIR_TOLERANCE)
    return kernel


def _log_once(owner, key, message, *args):
    seen = owner.__dict__.setdefault("_logged", set())
    if key not in seen:
        seen.add(key)
        _LOGGER.info(message, *args)


@dataclass
class _Call:
    owner: Krea2NAG
    positive_tokens: int
    image_tokens: int
    negative_tokens: int
    # ASAG: (kind, first row, tokens) of every appended reference text stream.
    streams: tuple = ()
    weight: float = 1.0       # sigma-schedule weight x stage multiplier
    schedule: float = 1.0     # sigma-schedule weight
    execution: Optional[str] = None
    kernel: Any = None
    image_kernel: Any = None  # dense image-key partition kernel
    spark_image_kernel: Any = None
    spark_ineligible: tuple = ()  # per-block reason, or None when eligible
    routes: tuple = ()
    lse_only_kernel: Any = None  # value-free reference LSE kernel (anchored_fast_path)
    compensation: float = 0.0  # resolution compensation: text-key logit offset of every guided block
    measurement: Any = None    # resolution diagnostics record of this evaluation
    unmeasured_execution: Optional[str] = None  # execution with resolution diagnostics off
    ramps: tuple = (1.0, 1.0, 1.0, 1.0)  # global, concept, gain, compensation ramp multipliers
    token_weight: float = 0.0  # largest token guidance slot weight of this evaluation
    token_weights: tuple = ()  # token guidance sigma-schedule weight of each schedule slot

    def token_parts(self, block: int, device) -> tuple:
        """Token guidance execution partitions of ``block`` at this evaluation (() when none acts)."""
        plan = self.owner.plan
        if self.token_weight <= 0.0 or not plan.token_active or plan.token[block] <= 0.0:
            return ()
        return self.owner.token_partitions(self.token_weights, plan.token_groups[block], device)

    @property
    def total(self) -> int:
        return self.positive_tokens + self.image_tokens + self.negative_tokens


def _backend(owner: Krea2NAG, block: int, func):
    """The attention function this block would use without an override.

    Current ComfyUI lets each Attention carry a ``comfy_attention`` preference
    (e.g. Comfy Kitchen INT8 or Sol attention). An override hides it from the
    call, so recover the block's own preference explicitly.
    """
    attn = getattr(owner.inner.blocks[block], "attn", None)
    preferred = getattr(getattr(attn, "comfy_attention", None), "function", None)
    return preferred if preferred is not None else func


def _heads_last(x: torch.Tensor) -> torch.Tensor:
    """(B, H, L, D) -> (B, L, H*D)."""
    b, h, l, d = x.shape
    return x.permute(0, 2, 1, 3).reshape(b, l, h * d)


def _heads_first(x: torch.Tensor, heads: int) -> torch.Tensor:
    """(B, L, H*D) -> (B, H, L, D) view."""
    b, l, f = x.shape
    return x.view(b, l, heads, f // heads).permute(0, 2, 1, 3)


class _AttentionOverride:
    """Per-evaluation dual-context attention with NAG on the image rows."""

    def __init__(self, call: _Call, previous):
        self._krea2_nag_call = call
        self.previous = previous
        self._sol_status = None
        if previous is not None and getattr(previous, "_sol_krea2_owner", None) is not None:
            import sys
            module = sys.modules.get(getattr(previous, "__module__", None))
            status = getattr(module, "spectrum_runtime_status", None)
            self._sol_status = status if callable(status) else None

    def _sol_sparse_calls(self):
        if self._sol_status is None:
            return None
        status = self._sol_status(self.previous)
        return None if status is None else status.get("sparse_calls")

    def _counted(self, context, *args, **kwargs):
        """Delegate one context call; attribute Sol sparse calls to the context."""
        before = self._sol_sparse_calls()
        out = self._delegate(*args, **kwargs)
        if self._sol_status is not None:
            after = self._sol_sparse_calls()
            stats = self._krea2_nag_call.owner.stats
            if before is None or after is None:
                stats.sol_unwitnessed += 1
            elif context == "positive":
                stats.sol_positive_sparse += after - before
            else:
                stats.sol_negative_sparse += after - before
        return out

    def _delegate(self, func, q, k, v, heads, options, **kwargs):
        if self.previous is not None:
            return self.previous(func, q, k, v, heads, transformer_options=options, **kwargs)
        block = options.get("block_index") if isinstance(options, dict) else None
        owner = self._krea2_nag_call.owner
        fn = _backend(owner, block, func) if type(block) is int and 0 <= block < owner.blocks else func
        return fn(q, k, v, heads, transformer_options=options, **kwargs)

    def __call__(self, func, q, k, v, heads, mask=None, attn_precision=None,
                 skip_reshape=False, skip_output_reshape=False, **kwargs):
        call = self._krea2_nag_call
        owner = call.owner
        options = kwargs.pop("transformer_options", None)
        block = options.get("block_index") if isinstance(options, dict) else None
        main = (isinstance(options, dict) and options.get("block_type") == "single"
                and options.get("total_blocks") == owner.blocks
                and type(block) is int and 0 <= block < owner.blocks
                and torch.is_tensor(q) and q.ndim == 4 and q.shape[2] == call.total)
        common = dict(mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape,
                      skip_output_reshape=skip_output_reshape, **kwargs)
        if not main:
            owner.stats.passthrough_attention_calls += 1
            return self._delegate(func, q, k, v, heads, options, **common)
        if (mask is not None or not skip_reshape or skip_output_reshape
                or k.shape[:3] != q.shape[:3] or v.shape[:3] != q.shape[:3]):
            raise RuntimeError(
                "Krea 2 NAG: unexpected attention format in block %d (mask or layout changed by "
                "another patch)" % block
            )
        if owner.asag is not None:
            return self._asag(func, q, k, v, heads, options, common, block)
        p, i, n = call.positive_tokens, call.image_tokens, call.negative_tokens
        positive_options = dict(options)
        positive_options["img_slice"] = [p, p + i]
        # The positive context [positive text | image] is a zero-copy prefix.
        positive = self._counted("positive", func, q[:, :, :p + i], k[:, :, :p + i], v[:, :, :p + i], heads,
                                 positive_options, **common)
        negative_options = dict(options)
        if self._zero_copy(call.routes[block]):
            # Native dispatch: [image | negative text] is the zero-copy suffix
            # of the joint sequence. RoPE is already applied, and attention is
            # equivariant to permuting query, key and value rows together, so
            # this is the same attention as [negative text | image] without
            # copying the image Q/K/V.
            negative_options["img_slice"] = [0, i]
            negative = self._delegate(func, q[:, :, p:], k[:, :, p:], v[:, :, p:], heads,
                                      negative_options, **common)
            negative_image, negative_text = slice(0, i), slice(i, i + n)
        else:
            # Preserve [text | image] ordering for explicit overrides and for
            # order-sensitive routes (quantization groups, sparse tiles).
            negative_options["img_slice"] = [n, n + i]
            qn = torch.cat((q[:, :, p + i:], q[:, :, p:p + i]), dim=2)
            kn = torch.cat((k[:, :, p + i:], k[:, :, p:p + i]), dim=2)
            vn = torch.cat((v[:, :, p + i:], v[:, :, p:p + i]), dim=2)
            negative = self._counted("negative", func, qn, kn, vn, heads, negative_options, **common)
            del qn, kn, vn
            negative_image, negative_text = slice(n, n + i), slice(0, n)
        if (positive.ndim != 3 or positive.shape[1] != p + i or negative.shape[1] != n + i
                or negative.shape[2] != positive.shape[2]):
            raise RuntimeError("Krea 2 NAG: attention backend returned an unexpected layout")
        # Guide in place (chunked FP32), keep only the small negative text rows,
        # and release the negative attention output before assembling.
        normalized_attention_guidance(positive[:, p:], negative[:, negative_image], owner.settings.scale,
                                      owner.settings.tau, owner.settings.alpha, out=positive[:, p:])
        negative = negative[:, negative_text].clone()
        out = torch.cat((positive, negative), dim=1)
        owner.stats.guided_attention_calls += 1
        return out

    # -- ASAG ------------------------------------------------------------------
    def _asag(self, func, q, k, v, heads, options, common, block):
        call = self._krea2_nag_call
        owner = call.owner
        cfg = owner.asag
        plan = owner.plan
        stats = owner.stats
        route = call.routes[block]
        if route.source == "global" and route.function is not None and func is not route.function:
            raise RuntimeError(
                "Krea 2 ASAG: the global attention function changed after its route was resolved "
                "(block %d); another patch replaced the dispatcher during the evaluation" % block
            )
        w = call.schedule * plan.correction[block]
        ramp_global, ramp_concept, ramp_gain, _ = call.ramps
        # A neutral ramp multiplies by exactly 1.0 (bitwise unchanged coefficients).
        global_coef = cfg.strength * w * ramp_global if plan.global_contrast[block] else 0.0
        concept_coef = cfg.concept_strength * w * ramp_concept if plan.concept_contrast[block] else 0.0
        log_gain = cfg.log_gain * w * ramp_gain if plan.rebalance[block] else 0.0
        # Resolution compensation shares the text-key offset of rebalancing:
        # the positive and every reference text partition get the same offset.
        log_gain += call.compensation
        corrects = global_coef > 0.0 or concept_coef > 0.0
        token_parts = call.token_parts(block, q.device)
        residual = call.schedule * plan.residual[block]
        if call.measurement is not None:
            # Whether this block runs the path it would run with diagnostics off:
            # without an operator it would run its native route; with one, the
            # partitioned path only if the unmeasured evaluation is partitioned.
            if not (corrects or log_gain or token_parts):
                measured_route = "measurement_only"
            elif call.unmeasured_execution in asag_config.PARTITION_EXECUTIONS:
                measured_route = "operator"
            else:
                measured_route = "rerouted_operator"
            call.measurement.note_route(block, measured_route)
        if call.execution in asag_config.PARTITION_EXECUTIONS and (corrects or log_gain or token_parts
                                                                      or call.measurement is not None):
            with profile_range(owner.stage_role, q.device, f"attention/block_{block:02d}"):
                out = self._asag_partitioned(func, q, k, v, heads, options, common, block, route,
                                             global_coef, concept_coef, log_gain, token_parts)
        else:
            if token_parts:
                raise RuntimeError("Krea 2 token guidance reached a non-partitioned execution")
            if log_gain and call.execution != "key_bias":
                raise RuntimeError("Krea 2 ASAG: text-odds rebalancing reached a backend without a key bias")
            out = self._asag_backend(func, q, k, v, heads, options, common, block, route,
                                     global_coef, concept_coef, log_gain)
            if call.execution == "partitioned_spark":
                self._note_spark_block(block, "native")
        if corrects:
            stats.image_correction_calls += 1
        if log_gain:
            stats.rebalanced_calls += 1
        if residual > 0.0:
            # Scale this block's attention residual update of the positive text
            # rows: wo has no bias and the sigmoid gate is elementwise, so
            # pregate * wo((s * a) * gate) == s * (pregate * wo(a * gate)).
            out[:, :call.positive_tokens].mul_(1.0 + residual)
            stats.text_residual_calls += 1
        stats.guided_attention_calls += 1
        return out

    def _zero_copy(self, route) -> bool:
        """Whether a reference context may use the permuted [image | text] rows.

        Only for native dispatch (no override) to an order-insensitive dense
        route; quantized and sparse routes keep the native [text | image]
        layout, so token grouping matches a native evaluation of the context.
        """
        return self.previous is None and not route.order_sensitive

    def _context_qkv(self, x, p, i, start, n, route):
        """Q/K/V rows of the reference context; (rows, image rows, text rows)."""
        if self._zero_copy(route):
            if start == p + i:
                return x[:, :, p:start + n], (0, i), (i, i + n)
            return torch.cat((x[:, :, p:p + i], x[:, :, start:start + n]), dim=2), (0, i), (i, i + n)
        return torch.cat((x[:, :, start:start + n], x[:, :, p:p + i]), dim=2), (n, n + i), (0, n)

    def _check_rows(self, out, rows, features):
        if out.ndim != 3 or out.shape[1] != rows or out.shape[2] != features:
            raise RuntimeError("Krea 2 ASAG: attention backend returned an unexpected layout")
        return out

    def _key_bias(self, keys: int, text: slice, log_gain: float, like: torch.Tensor) -> torch.Tensor:
        """Query-broadcast additive FP32 key bias (1, 1, 1, keys): log(gain) on ``text``."""
        bias = torch.zeros((1, 1, 1, keys), dtype=torch.float32, device=like.device)
        bias[..., text] = log_gain
        return bias

    def _propagate(self, func, q, k, v, heads, options, common, route, p, i, start, n, features):
        """Reference text rows of an unused context: queries over [reference text | image]."""
        call = self._krea2_nag_call
        stats = call.owner.stats
        if call.kernel is not None:
            rows = _heads_last(self._partition_rows(q, k, v, p, i, start, n, common))
            return rows.to(q.dtype)
        kc, image_rows, text_rows = self._context_qkv(k, p, i, start, n, route)
        vc, _, _ = self._context_qkv(v, p, i, start, n, route)
        ctx_options = dict(options)
        ctx_options["img_slice"] = list(image_rows)
        stats.backend_attention_calls += 1
        if route.rectangular:
            rows = self._counted("negative", func, q[:, :, start:start + n], kc, vc, heads, ctx_options, **common)
            del kc, vc
            return self._check_rows(rows, n, features)
        # Square-only route: evaluate the whole context and keep its text rows.
        qc, _, _ = self._context_qkv(q, p, i, start, n, route)
        result = self._counted("negative", func, qc, kc, vc, heads, ctx_options, **common)
        del qc, kc, vc
        self._check_rows(result, n + i, features)
        return result[:, text_rows[0]:text_rows[1]].clone()

    def _asag_backend(self, func, q, k, v, heads, options, common, block, route,
                      global_coef, concept_coef, log_gain):
        """Every context through the block's own attention route.

        With ``log_gain`` (key-bias execution) image queries attend with an
        additive log(gain) bias on the text keys of their context, and text
        queries attend unbiased, in separate calls.
        """
        call = self._krea2_nag_call
        owner = call.owner
        cfg = owner.asag
        stats = owner.stats
        p, i = call.positive_tokens, call.image_tokens
        positive_options = dict(options)
        positive_options["img_slice"] = [p, p + i]
        if log_gain:
            text_rows = self._counted("positive", func, q[:, :, :p], k[:, :, :p + i], v[:, :, :p + i], heads,
                                      positive_options, **common)
            features = text_rows.shape[-1]
            self._check_rows(text_rows, p, features)
            biased = dict(common, mask=self._key_bias(p + i, slice(0, p), log_gain, q))
            image_rows = self._counted("positive", func, q[:, :, p:p + i], k[:, :, :p + i], v[:, :, :p + i],
                                       heads, positive_options, **biased)
            self._check_rows(image_rows, i, features)
            positive = torch.cat((text_rows, image_rows), dim=1)
            del text_rows, image_rows
            stats.backend_attention_calls += 1
        else:
            positive = self._counted("positive", func, q[:, :, :p + i], k[:, :, :p + i], v[:, :, :p + i], heads,
                                     positive_options, **common)
            features = positive.shape[-1] if positive.ndim == 3 else -1
            self._check_rows(positive, p + i, features)
        references, texts = [], []
        for kind, start, n in call.streams:
            coef = global_coef if kind == "global" else concept_coef
            stats.reference_propagations += 1
            if coef <= 0.0:
                # The reference image rows are unused in this block; only the
                # reference text stream must advance (later blocks depend on it).
                texts.append(self._propagate(func, q, k, v, heads, options, common, route, p, i, start, n,
                                             features))
                continue
            stats.reference_attention_calls += 1
            stats.backend_attention_calls += 1
            if log_gain:
                kc, image_rows, text_rows = self._context_qkv(k, p, i, start, n, route)
                vc, _, _ = self._context_qkv(v, p, i, start, n, route)
                ctx_options = dict(options)
                ctx_options["img_slice"] = list(image_rows)
                text_part = slice(*text_rows)
                biased = dict(common, mask=self._key_bias(n + i, text_part, log_gain, q))
                image = self._counted("negative", func, q[:, :, p:p + i], kc, vc, heads, ctx_options, **biased)
                texts.append(self._check_rows(
                    self._counted("negative", func, q[:, :, start:start + n], kc, vc, heads, ctx_options,
                                  **common), n, features))
                stats.backend_attention_calls += 1
                del kc, vc
                references.append((kind, coef, self._check_rows(image, i, features)))
                continue
            qc, image_rows, text_rows = self._context_qkv(q, p, i, start, n, route)
            kc, _, _ = self._context_qkv(k, p, i, start, n, route)
            vc, _, _ = self._context_qkv(v, p, i, start, n, route)
            ctx_options = dict(options)
            ctx_options["img_slice"] = list(image_rows)
            result = self._counted("negative", func, qc, kc, vc, heads, ctx_options, **common)
            del qc, kc, vc
            self._check_rows(result, n + i, features)
            references.append((kind, coef, result[:, image_rows[0]:image_rows[1]]))
            texts.append(result[:, text_rows[0]:text_rows[1]].clone())
            del result
        if global_coef > 0.0 and not owner.plan.text_reference:
            image_options = dict(options)
            image_options["img_slice"] = [0, i]
            image = self._delegate(func, q[:, :, p:p + i], k[:, :, p:p + i], v[:, :, p:p + i], heads,
                                   image_options, **common)
            stats.reference_attention_calls += 1
            stats.backend_attention_calls += 1
            references.insert(0, ("global", global_coef, self._check_rows(image, i, features)))
        if references:
            self._correct_rows(positive[:, p:], references, owner, bool(log_gain))
        elif log_gain and cfg.diagnostics:
            # Rebalanced through the key bias only: the native baseline is not measured.
            diag = self._diagnostics(positive.device)
            ops.diag_baseline(diag, positive[:, p:].float())
            diag[ops.DIAG["unmeasured_native_elements"]] += positive[:, p:].numel()
        del references
        if not texts:
            return positive
        return torch.cat((positive,) + tuple(texts), dim=1)

    def _correct_rows(self, base_rows, references, owner, rebalanced=False):
        """In place: base_rows <- B + bound(sum coef * (B - R)), chunked FP32.

        ``rebalanced``: B is the key-bias rebalanced attention, whose native
        baseline is not measured (diagnostics report it as unmeasured).
        """
        spec = owner._spec
        diag = self._diagnostics(base_rows.device) if owner.asag.diagnostics else None
        if diag is not None:
            # Backend references carry their image rows; image_only has no text tokens.
            image_only = not owner.plan.text_reference
            _diag_contributions(diag, [(kind, coef, None if kind == "global" and image_only else ref)
                                       for kind, coef, ref in references], self._krea2_nag_call.streams)
        # Delivered global/concept attribution: both contrasts present, diagnostics on.
        attribute = diag is not None and {kind for kind, _, _ in references} == {"global", "concept"}
        tokens = base_rows.shape[1]
        step = ops.token_step(base_rows.shape[0] * base_rows.shape[2])
        for s in range(0, tokens, step):
            e = min(tokens, s + step)
            base = base_rows[:, s:e].float()
            if diag is not None:
                ops.diag_baseline(diag, base)
            correction = None
            previous = None
            parts = {} if attribute else None
            for kind, coef, ref in references:
                term = base - ref[:, s:e].float()
                if diag is not None:
                    _diag_contrast(diag, kind, term, ref[:, s:e])
                term.mul_(coef)
                if diag is not None:
                    _diag_weighted(diag, kind, term, previous)
                    previous = (kind, term)
                if parts is not None:
                    parts[kind] = term.clone()
                correction = term if correction is None else correction.add_(term)
            result = ops.apply_correction(base, correction, spec, diag,
                                          None if parts is None else (parts["global"], parts["concept"]))
            parts = None
            if diag is not None:
                if rebalanced:
                    diag[ops.DIAG["unmeasured_native_elements"]] += base.numel()
                else:
                    # B is the native attention: the total displacement is the correction.
                    diag[ops.DIAG["total_elements"]] += base.numel()
                    diag[ops.DIAG["total_sq"]] += ops.sq_sum(result - base)
            base_rows[:, s:e] = result.to(base_rows.dtype)
            del base, correction, result

    def _partition_rows(self, q, k, v, p, i, start, n, common):
        """Exact (B, H, n, D) rows of reference text queries over [reference text | image]."""
        call = self._krea2_nag_call
        kernel, scale = call.kernel, common.get("scale")
        qr = q[:, :, start:start + n]
        rows, _ = ops.combine_partitions((
            ops.attention_lse(kernel, qr, k[:, :, start:start + n], v[:, :, start:start + n], scale),
            ops.attention_lse(kernel, qr, k[:, :, p:p + i], v[:, :, p:p + i], scale)))
        call.owner.stats.partition_attention_calls += 2
        return rows

    def _diagnostics(self, device):
        stats = self._krea2_nag_call.owner.stats
        if stats.diagnostics is None:
            stats.diagnostics = ops.new_diagnostics(device)
        return stats.diagnostics

    def _note_spark_block(self, block, realized):
        routes = self._krea2_nag_call.owner.stats.spark_partition_realized
        routes[block] = realized if routes[block] is None else "duplicate"

    def _asag_partitioned(self, func, q, k, v, heads, options, common, block, route,
                          global_coef, concept_coef, log_gain, token_parts=()):
        """Image rows from composable key partitions with log-sum-exp statistics.

        One image-key attention (I, lse_I) per block replaces the native joint
        image-row attention and every reference context's image-key work;
        text-key partitions are small. All joint quantities are exact
        recombinations (``krea2_guidance_ops.combine_partitions``).
        """
        call = self._krea2_nag_call
        owner = call.owner
        cfg = owner.asag
        stats = owner.stats
        kernel = call.kernel
        scale = common.get("scale")
        p, i = call.positive_tokens, call.image_tokens
        qi, ki, vi = q[:, :, p:p + i], k[:, :, p:p + i], v[:, :, p:p + i]
        # The image-key partition is the only one quadratic in image tokens;
        # partitioned_int8 quantizes it; partitioned_spark can regroup it. Every
        # text-key partition below stays exact, so the competition coefficient
        # p - q keeps the sign of lse_T - lse_R and changes by at most a factor
        # exp(|e|) for an image-LSE error e. The image output I (and with it
        # the competition feature (T + R) / 2 - I) carries quantization error.
        image_kernel = call.image_kernel or kernel
        if call.execution == "partitioned_spark":
            planned_reason = call.spark_ineligible[block]
            if planned_reason is None:
                stats.spark_partition_expected_calls += 1
            reason = planned_reason or _spark_tensor_reason(qi, ki, vi)
            if reason is None:
                image_kernel = call.spark_image_kernel
            else:
                if planned_reason is None:
                    stats.spark_partition_runtime_fallbacks += 1
                stats.spark_partition_fallbacks[reason] = stats.spark_partition_fallbacks.get(reason, 0) + 1
                _log_once(owner, ("spark_partition_fallback", reason),
                          "Krea 2 ASAG Spark image-key partition uses %s: %s", image_kernel.name, reason)
        read_basis = (getattr(image_kernel.function, "basis_stats", None)
                      if image_kernel is call.spark_image_kernel else None)
        before_basis = read_basis() if callable(read_basis) else None
        with profile_range(owner.stage_role, q.device, f"image_key/{image_kernel.name}"):
            image, lse_image = ops.attention_lse(image_kernel, qi, ki, vi, scale)
        if _SHADOW and image_kernel is call.spark_image_kernel:
            _shadow_partition(call, block, qi, ki, vi, scale, (image, lse_image), call.image_kernel or kernel)
        if call.execution == "partitioned_spark":
            realized = "spark" if image_kernel is call.spark_image_kernel else "dense"
            if before_basis and before_basis.get("version") == 1:
                after_basis = read_basis()
                solved = after_basis["batched"] - before_basis["batched"]
                fallback = after_basis["fallback"] - before_basis["fallback"]
                stats.spark_batched_solves += solved
                stats.spark_basis_fallbacks += fallback
                # Provenance only. Both basis solvers produce the same route:
                # Spark grouping over an orthonormal basis of the same top
                # invariant subspace of the same Gram matrix, with the same
                # budget. Exact key sets are not reproducible across ulp-level
                # basis perturbations under either solver, so a solver change
                # is not a route change and must not invalidate forecasting.
            self._note_spark_block(block, realized)
        if image_kernel is call.spark_image_kernel:
            stats.spark_partition_calls += 1
            _log_once(owner, ("spark_partition_executed", i),
                      "Krea 2 ASAG used %s for %d image tokens; text-key and reference partitions use %s",
                      image_kernel.name, i, kernel.name)
        elif image_kernel is not kernel:
            stats.quantized_partition_calls += 1
        stats.partition_attention_calls += 1
        # Token guidance: one exact partition per execution partition (a group, or the union of groups
        # with equal effective log gain) over its text keys (image queries only). Partitions are computed
        # over spans of ``token_span`` queries, a multiple of the FP32 correction chunk sized by
        # partition_chunk_mb over the execution partitions, and consumed chunk by chunk below.
        # token_partition_calls counts logical group partitions (active groups per guided block),
        # token_execution_partitions the executed partitions, token_kernel_calls the attention invocations.
        token = owner._token if token_parts else None
        with profile_range(owner.stage_role, q.device, "positive_keys_and_token_setup"):
            token_keys = None
            if token is not None:
                kt, vt = k[:, :, :p], v[:, :, :p]
                token_keys = [(kt.index_select(2, rows), vt.index_select(2, rows), log_gain_u)
                              for rows, log_gain_u, _ in token_parts]
                del kt, vt
                if token.overlap_regions:
                    stats.token_partition_calls += sum(
                        call.token_weights[token.slot_of[k]] * m > 0.0
                        for k, m in enumerate(owner.plan.token_groups[block]))
                else:
                    stats.token_partition_calls += sum(len(members) for _, _, members in token_parts)
                stats.token_execution_partitions += len(token_parts)
                stats.token_guided_calls += 1
            selective = token is not None and token.mode == "selective_log_odds"
            policy = token.mass_policy if selective else "coupled"
            token_residual = token is not None and not selective
            # Native text partition: the positive text keys (T, L_T), or, for a selective block evaluated by
            # log-space recombination, the complement of the guided keys (H_O, L_O); T and L_T are then exact
            # recombinations per chunk (no subtraction). The route is a host decision from the block's effective
            # log gains (no device read).
            stable = selective and (token.selective_route == "logsumexp"
                                    or not semantic.rewrite_qualified(g for _, g, _ in token_parts))
            complement = text = lse_text = None
            if stable:
                stats.token_logsumexp_blocks += 1
                rows_o = owner.token_complement(token_parts, p, q.device)
                if rows_o is None:
                    stats.token_empty_complements += 1
                else:
                    complement = ops.attention_lse(kernel, qi, k[:, :, :p].index_select(2, rows_o),
                                                   v[:, :, :p].index_select(2, rows_o), scale)
                    stats.partition_attention_calls += 1
                    stats.token_complement_calls += 1
                del rows_o
            else:
                if selective:
                    stats.token_rewrite_blocks += 1
                text, lse_text = ops.attention_lse(kernel, qi, k[:, :, :p], v[:, :, :p], scale)
                stats.partition_attention_calls += 1
        token_diag = token_bound = None
        if token is not None and token.diagnostics:
            key = (len(stats.evaluations) - 1, block)
            entry = stats.token_diagnostics.get(key)
            if entry is None:
                names = [name for name, _, _ in owner._token_groups]
                if token.overlap_regions:
                    names = ["&".join(names[k] for k in membership)
                             for membership, _ in token.overlap_regions]
                labels = tuple("+".join(names[m] for m in members) for _, _, members in token_parts)
                count = len(token_parts) if token.overlap_regions else len(owner._token_groups)
                entry = (semantic.new_token_diagnostics(q.device, count),
                         ops.new_diagnostics(q.device), labels)
                stats.token_diagnostics[key] = entry
            token_diag, token_bound = entry[0], entry[1]
        b, h, _, d = image.shape
        with profile_range(owner.stage_role, q.device, "positive_text_rows"):
            if route.kind == "spark_attn":
                qt, kt, vt = q[:, :, :p], k[:, :, :p + i], v[:, :, :p + i]
                dense = spark.spark_dense_override(self.previous)
                dense_route = override_route(dense) if dense is not None else None
                # Active reference streams must use exactly the same partition
                # arithmetic, not merely the same precision class. Joining the
                # reference keys in text-first order would copy the full image K/V
                # twice per block, so retain the symmetric two-part path.
                if call.streams:
                    positive_text = _heads_last(self._partition_rows(q, k, v, p, i, 0, p, common))
                    text_backend = kernel.name
                elif dense_route is not None and dense_route.rectangular:
                    text_options = {**options, "img_slice": [p, p + i]}
                    positive_text = self._check_rows(
                        dense(func, qt, kt, vt, heads, transformer_options=text_options, **common), p, h * d)
                    text_backend = dense_route.name
                else:
                    positive_text = _heads_last(ops.attention_lse(kernel, qt, kt, vt, scale)[0])
                    stats.partition_attention_calls += 1
                    text_backend = kernel.name
                stats.positive_text_backends[text_backend] = stats.positive_text_backends.get(text_backend, 0) + 1
            elif route.rectangular:
                # Positive text rows keep the block's own route (text queries only).
                text_options = dict(options)
                text_options["img_slice"] = [p, p + i]
                positive_text = self._check_rows(
                    self._delegate(func, q[:, :, :p], k[:, :, :p + i], v[:, :, :p + i], heads, text_options,
                                   **common), p, h * d)
            else:
                # Square-only route: exact text rows from partitions of the same kernel.
                qt = q[:, :, :p]
                positive_text = _heads_last(ops.combine_partitions((
                    ops.attention_lse(kernel, qt, k[:, :, :p], v[:, :, :p], scale),
                    ops.attention_lse(kernel, qt, ki, vi, scale)))[0])
                stats.partition_attention_calls += 2
        out = torch.empty((b, call.total, h * d), dtype=positive_text.dtype, device=positive_text.device)
        out[:, :p] = positive_text
        del positive_text
        references = []
        if global_coef > 0.0 and not owner.plan.text_reference:
            references.append(("global", global_coef, None, None))
        # anchored_fast_path: references whose operator reads the reference only
        # through its log-sum-exp (positive-anchored competition only, no diagnostics).
        fast = cfg.fast_path_references if cfg.anchored_fast_path != "off" else ()
        lse_only = call.lse_only_kernel
        for kind, start, n in call.streams:
            kr, vr = k[:, :, start:start + n], v[:, :, start:start + n]
            # Reference text rows: queries over [reference text | image]. Always
            # with value outputs: they advance the reference stream.
            with profile_range(owner.stage_role, q.device, "reference_text_rows"):
                out[:, start:start + n] = _heads_last(self._partition_rows(q, k, v, p, i, start, n, common))
            stats.reference_propagations += 1
            coef = global_coef if kind == "global" else concept_coef
            if coef > 0.0:
                if lse_only is not None and kind in fast:
                    # Image-query reference partition as log-sum-exp only (no R).
                    with profile_range(owner.stage_role, q.device, "reference_image_queries/lse_only"):
                        ref, lse_ref = None, ops.reference_lse(lse_only, qi, kr, scale)
                    stats.reference_lse_only_calls += 1
                else:
                    with profile_range(owner.stage_role, q.device, "reference_image_queries/full"):
                        ref, lse_ref = ops.attention_lse(kernel, qi, kr, vr, scale)
                    if cfg.anchored_fast_path != "off":
                        stats.reference_full_output_calls += 1
                stats.partition_attention_calls += 1
                # Arithmetic-only still runs full attention. For a value-free
                # operator the output need not survive into the correction.
                if kind in fast and cfg.shared_direction_requested and not cfg.diagnostics:
                    ref = None
                references.append((kind, coef, ref, lse_ref))
        stats.reference_attention_calls += len(references)
        diag = self._diagnostics(out.device) if cfg.diagnostics else None
        # Shared T - I direction: the baseline's direction also forms each eligible
        # anchored competition term (bitwise the same values as recomputing it).
        shared = (fast if diag is None and cfg.shared_direction_requested else ())
        shared_refs = sum(1 for kind, _, _, lse_ref in references if lse_ref is not None and kind in shared)
        stats.shared_direction_terms += shared_refs
        # Without other consumers of the FP32 text partition, form the direction in its copy.
        lean = shared_refs > 0 and all(lse_ref is None or kind in shared for kind, _, _, lse_ref in references)
        if diag is not None:
            _diag_contributions(diag, references, call.streams)
        # Delivered global/concept attribution: both contrasts present, diagnostics on.
        attribute = diag is not None and {r[0] for r in references} == {"global", "concept"}
        spec = owner._spec
        token_bound_spec = None
        plan = owner.plan
        record = call.measurement
        # correction_budget=independent: the global and concept terms are bounded separately.
        independent = plan.independent_budget and {r[0] for r in references} == {"global", "concept"}
        slot = None
        if record is not None:
            slot = record.correction_slot(block)
            for kind, coef, _, lse_ref in references:
                operator = plan.operator(kind)
                if (lse_ref is not None and operator is not None and operator.basis == "positive_anchored"
                        and operator.content == 0.0 and operator.competition != 0.0):
                    # Competition-only positive-anchored: B + correction = I + [p' + c (p' - q')] (T - I)
                    # before projection and bound, c = this value.
                    record.note_coefficient(block, kind, coef * operator.competition)
        def bounded(base_c, correction_c, components_c):
            """apply_correction into the pass diagnostics and the measurement record's block slot."""
            if slot is None:
                return ops.apply_correction(base_c, correction_c, spec, diag, components_c)
            # The record's per-block accumulator collects the correction
            # statistics (sums only); the pass diagnostics get the same increments.
            before = slot.clone() if diag is not None else None
            result_c = ops.apply_correction(base_c, correction_c, spec, slot, components_c)
            if diag is not None:
                diag.add_(slot - before)
            return result_c

        def bounded_independent(base_c, global_c, concept_c):
            """correction_budget=independent: each contrast bounded relative to B on its own, then added."""
            if slot is None:
                return ops.apply_independent(base_c, global_c, concept_c, spec, diag)
            before = slot.clone() if diag is not None else None
            result_c = ops.apply_independent(base_c, global_c, concept_c, spec, slot)
            if diag is not None:
                diag.add_(slot - before)
            return result_c

        step = ops.token_step(b * h * d * 4)
        token_span = token_cache = None
        if token_keys is not None:
            per_query = len(token_keys) * b * h * (d * q.element_size() + 4)
            token_span = token.partition_queries(per_query, step, i)
        # Reuse the exact attention span (including budget rounding) as
        # the fused unit. No attention call is repeated on a dispatch miss.
        fusion = None
        if spec.effective_fusion == "full":
            if (shared_refs == len(references) == 1 and not token_residual
                    and diag is None and token_diag is None and record is None and not independent
                    and spec.projection_identity and policy in ("coupled", "preserve_text_mass")
                    and len(token_parts) <= 2):
                fusion = ops.fusion_backend(image, spec)
                if fusion is None:
                    _log_once(owner, ("fusion_backend_miss",),
                              "Krea 2 ASAG full fusion (%s): backend unavailable", owner.stage_role)
            else:
                key = (shared_refs, len(references), token_residual, diag is not None,
                       token_diag is not None, record is not None, independent,
                       spec.projection_identity, policy, len(token_parts))
                _log_once(owner, ("fusion_operator_miss", key),
                          "Krea 2 ASAG full fusion (%s): operator ineligible "
                          "shared_refs=%d references=%d token_residual=%s diagnostics=%s "
                          "token_diagnostics=%s measurement=%s independent=%s "
                          "projection_identity=%s policy=%s execution_partitions=%d "
                          "orthogonal=%r parallel=%r expansive=%r contractive=%r",
                          owner.stage_role, *key, spec.orthogonal, spec.parallel, spec.expansive, spec.contractive)
        if (_CAPTURE and fusion is not None and not stable and policy == "preserve_text_mass"
                and spec.normalization == "correction_l2" and spec.limit == 1.
                and plan.operator("global") is not None and plan.operator("global").competition == 1.):
            _capture_partition(call, block, q, k, v, token_parts, scale, log_gain, global_coef)
        s = 0
        while s < i:
            e = min(i, s + step)
            if token_keys is not None:
                if token_cache is None or e > token_cache[1]:
                    # Release the previous span's outputs before allocating the next (the chunk slices of the
                    # previous iteration were deleted at its end), so at most one span is held.
                    token_cache = None
                    span_end = min(i, s + token_span)
                    qc = qi[:, :, s:span_end]
                    with profile_range(owner.stage_role, q.device, "token_key_attention"):
                        token_cache = (s, span_end, [ops.attention_lse(kernel, qc, kh, vh, scale) + (g,)
                                                     for kh, vh, g in token_keys])
                    del qc
                    stats.partition_attention_calls += len(token_keys)
                    stats.token_kernel_calls += len(token_keys)
                    stats.token_query_spans += 1
                    stats.token_span_bytes_max = max(stats.token_span_bytes_max, (span_end - s) * per_query)
            if fusion is not None:
                stop = i if token_cache is None else token_cache[1]
                kind, coef, _, lr = references[0]
                with profile_range(owner.stage_role, q.device, "fused_asag"):
                    done = fusion.try_span(
                        image, lse_image, lr, text, lse_text, complement,
                        () if token_cache is None else token_cache[2], out[:, p + s:p + stop],
                        s, stop, stable, policy, log_gain, plan.operator(kind).competition,
                        coef, spec)
                if done:
                    _log_once(owner, ("fusion_span_success",),
                              "Krea 2 ASAG full fusion (%s): dispatched", owner.stage_role)
                    stats.fused_spans += 1
                    stats.fused_queries += stop - s
                    s = stop
                    continue
                _log_once(owner, ("fusion_span_miss",),
                          "Krea 2 ASAG full fusion (%s): span dispatch rejected; using eager composition",
                          owner.stage_role)
                fusion = None
            img_c = image[:, :, s:e].float()
            lse_i = lse_image[:, :, s:e]
            # Positive text partition of this chunk: native, or reweighted by the selective token gains.
            # text_nat / lse_nat: the native partition (T, L_T) of the chunk.
            chunk_parts = shift = text_nat = lse_nat = None
            if not stable:
                text_s, lse_s = text[:, :, s:e], lse_text[:, :, s:e]
                text_nat, lse_nat = text_s, lse_s
            if token_keys is not None:
                lo, hi = s - token_cache[0], e - token_cache[0]
                chunk_parts = [(o[:, :, lo:hi], l[:, :, lo:hi], g) for o, l, g in token_cache[2]]
                if stable:
                    comp = None if complement is None else (complement[0][:, :, s:e], complement[1][:, :, s:e])
                    with profile_range(owner.stage_role, q.device, "token_recombine/logsumexp"):
                        text_s, lse_s, shift, text_nat, lse_nat = semantic.selective_logsumexp(
                            chunk_parts, comp, policy, native=diag is not None or token_diag is not None)
                    del comp
                elif selective:
                    with profile_range(owner.stage_role, q.device, "token_recombine/rewrite"):
                        text_s, lse_s, shift = semantic.selective_partition(text_s, lse_s, chunk_parts, policy)
            with profile_range(owner.stage_role, q.device, "correction_construct"):
                mass = ops.text_mass(lse_s, lse_i, log_gain).unsqueeze(-1)
                if record is not None:
                    # Resolution records describe the native text partition (log_gain applied by the record);
                    # selective token gains are not part of them.
                    record.accumulate(block, lse_nat, lse_i, log_gain, slice(s, e),
                                      {kind: lse_ref[:, :, s:e] for kind, _, _, lse_ref in references
                                       if lse_ref is not None})
                direction = None
                if lean:
                    txt_c = None
                    direction = text_s.to(torch.float32, copy=True).sub_(img_c)
                    base = torch.addcmul(img_c, mass, direction)
                elif shared_refs:
                    txt_c = text_s.float()
                    direction = txt_c - img_c
                    base = torch.addcmul(img_c, mass, direction)
                else:
                    txt_c = text_s.float()
                    base = torch.addcmul(img_c, mass, txt_c - img_c)
                direction_users = shared_refs
                native_base = None
                if diag is not None or token_diag is not None:
                    # Native attention of these rows: original text partition, no text-key offset.
                    native = ops.text_mass(lse_nat, lse_i)
                    if diag is not None:
                        ops.diag_baseline(diag, base, b * (e - s))
                        diag[ops.DIAG["text_mass_native"]] += native.double().sum()
                        diag[ops.DIAG["text_mass_adjusted"]] += mass.double().sum()
                        diag[ops.DIAG["mass_samples"]] += native.numel()
                    if log_gain or selective or token_diag is not None:
                        native_base = torch.addcmul(img_c, native.unsqueeze(-1), text_nat.float() - img_c)
                        if diag is not None:
                            diag[ops.DIAG["rebalanced_elements"]] += native_base.numel()
                            diag[ops.DIAG["rebalance_sq"]] += ops.sq_sum(base - native_base)
                            diag[ops.DIAG["native_sq"]] += ops.sq_sum(native_base)
                    if token_diag is not None:
                        lse_sel = None if not selective else lse_nat + shift
                        semantic.diag_masses(token_diag, lse_nat, lse_sel, lse_i, log_gain, chunk_parts,
                                             native, policy)
                        semantic.diag_text_partition(token_diag, lse_nat, lse_s, lse_i, log_gain, native,
                                                     shift, text_nat, text_s)
                        del lse_sel
                    del native
                correction = None
                previous = None
                separate = {}
                parts = {} if attribute else None
                for kind, coef, ref, lse_ref in references:
                    if lse_ref is None:
                        # Image-only reference: B - I = p (T - I).
                        term = _heads_last(base - img_c)
                        if diag is not None:
                            _diag_contrast(diag, kind, term, img_c)
                    elif kind in shared:
                        # Positive-anchored competition only: (p - q)(T - I) x weight, from the
                        # baseline's direction (in place for its last user).
                        operator = plan.operator(kind)
                        difference = ops.text_mass_difference(
                            lse_s, lse_ref[:, :, s:e], lse_i, log_gain).unsqueeze(-1)
                        direction_users -= 1
                        feature = direction.mul_(difference) if direction_users == 0 else direction.mul(difference)
                        term = _heads_last(feature.mul_(operator.competition))
                        del feature, difference
                    else:
                        # This reference's resolved decomposition (None: undecomposed B - B_R).
                        operator = plan.operator(kind)
                        lse_r = lse_ref[:, :, s:e]
                        ref_mass = ops.text_mass(lse_r, lse_i, log_gain).unsqueeze(-1)
                        # Positive-anchored competition alone does not read the reference
                        # value output R: skip its FP32 copy (the kernel still returns it).
                        reads_reference = (operator is None or diag is not None or operator.content != 0.0
                                           or operator.basis != "positive_anchored")
                        if reads_reference and ref is None:
                            raise RuntimeError("Krea 2 ASAG: an LSE-only reference partition reached a consumer of "
                                               "the reference value output")
                        ref_c = ref[:, :, s:e].float() if reads_reference else None
                        difference = None
                        if diag is not None or (operator is not None and operator.competition != 0.0):
                            difference = ops.text_mass_difference(
                                lse_s, lse_r, lse_i, log_gain).unsqueeze(-1)
                        reference = None
                        if operator is None or diag is not None:
                            reference = torch.addcmul(img_c, ref_mass, ref_c - img_c)
                        if operator is not None:
                            raw = _heads_last(base - reference) if diag is not None else None
                            term = _heads_last(ops.decomposed_contrast(
                                img_c, txt_c, mass, ref_c, ref_mass, operator.content, operator.competition, diag,
                                mass_difference=difference, basis=operator.basis, anchor=operator.anchor,
                                diag_prefix=None if diag is None else _DIAG_PREFIX[kind]))
                        else:
                            raw = term = _heads_last(base - reference)
                        if diag is not None:
                            prefix = _DIAG_PREFIX[kind]
                            _diag_contrast(diag, kind, raw, reference)
                            ops.diag_masses(diag, prefix, mass, ref_mass, difference)
                            if (operator is not None and operator.basis == "positive_anchored"
                                    and operator.competition != 0.0):
                                ops.diag_coefficient(diag, prefix, mass, difference, coef * operator.competition)
                            elif operator is not None and operator.basis == "continuous":
                                ops.diag_mixture(diag, prefix, mass, ref_mass, difference, coef * operator.content,
                                                 coef * operator.competition, operator.anchor)
                        reference = raw = difference = None
                        del ref_c, ref_mass
                    term.mul_(coef)
                    if diag is not None:
                        _diag_weighted(diag, kind, term, previous)
                        previous = (kind, term)
                    if parts is not None:
                        parts[kind] = term.clone()
                    if independent:
                        separate[kind] = term
                        continue
                    correction = term if correction is None else correction.add_(term)
                components = None if parts is None else (parts["global"], parts["concept"])
                parts = None
                token_term = None
                if token_residual:
                    # C = sum_k (g_k - 1) m_Hk (H_k - I), m_Hk = r_k m (adjusted or native text mass m).
                    basis = mass if token.mass_basis == "adjusted" else ops.text_mass(lse_s, lse_i).unsqueeze(-1)
                    token_term = _heads_last(semantic.residual_term(img_c, basis, lse_s, chunk_parts, token_diag,
                                                                    linear=token.signed_coefficients or bool(token.overlap_regions)))
                    del basis
                    if token.budget == "shared_with_asag":
                        if token_diag is not None:
                            token_diag[semantic.TOKEN_DIAG["shared_requested_sq"]] += ops.sq_sum(token_term)
                        if independent:
                            raise RuntimeError("Krea 2 token guidance: budget=shared_with_asag cannot join a "
                                               "correction_budget=independent ASAG correction")
                        correction = token_term if correction is None else correction.add_(token_term)
                        components = None  # the global/concept parts no longer sum to the correction
                        token_term = None
                del img_c, txt_c, mass, direction
                base = _heads_last(base)
                if slot is not None:
                    slot[ops.DIAG["elements"]] += base.numel()
                    slot[ops.DIAG["base_sq"]] += ops.sq_sum(base)
            with profile_range(owner.stage_role, q.device, "correction_bound"):
                if independent:
                    # Each contrast bounded relative to B on its own; the bounded corrections are added.
                    result = bounded_independent(base, separate.pop("global"), separate.pop("concept"))
                elif correction is None:
                    result = base
                else:
                    result = bounded(base, correction, components)
            if diag is not None:
                diag[ops.DIAG["total_elements"]] += result.numel()
                diag[ops.DIAG["total_sq"]] += ops.sq_sum(
                    result - (base if native_base is None else _heads_last(native_base)))
            if token_diag is not None:
                token_diag[semantic.TOKEN_DIAG["elements"]] += result.numel()
                # With budget=shared_with_asag the token residual is inside this correction.
                shared_token = token_residual and token.budget == "shared_with_asag"
                token_diag[semantic.TOKEN_DIAG["shared_sq" if shared_token else "asag_sq"]] += \
                    ops.sq_sum(result - base)
            if token_term is not None:
                asag_result = result.clone() if token_diag is not None else None
                if token_bound_spec is None:
                    token_bound_spec = replace(token.correction_spec, fusion_policy=spec.fusion_policy)
                result = ops.apply_correction(result, token_term, token_bound_spec, token_bound)
                if token_diag is not None:
                    token_diag[semantic.TOKEN_DIAG["realized_sq"]] += ops.sq_sum(result - asag_result)
                del asag_result
            if token_diag is not None:
                token_diag[semantic.TOKEN_DIAG["total_sq"]] += ops.sq_sum(result - _heads_last(native_base))
            with profile_range(owner.stage_role, q.device, "image_output_write"):
                out[:, p + s:p + e] = result.to(out.dtype)
            del base, correction, result, native_base, components, token_term, text_s, lse_s, chunk_parts, shift
            del text_nat, lse_nat
            s = e
        return out


def install(model_options: dict, model_patcher, settings: NAGSettings, negative, stage: str,
            positive=None, reference_tokens: Optional[int] = None) -> Optional[Krea2NAG]:
    """Install NAG into ``model_options`` (mutated; pass a private clone).

    Returns the installed owner, or None when this stage is out of scope or its
    effective operator is an exact identity, in which case nothing is
    installed (no patch, no override, no appended rows). ``positive`` is used
    only by ASAG's zero_conditioning reference (its ConditioningZeroOut
    snapshot); without it the zero reference is built at the positive prompt's
    runtime length. ``reference_tokens`` is the planner's image-token count
    of this run (resolution compensation with ``resolution_reference=planner``).
    """
    if not isinstance(settings, NAGSettings):
        raise TypeError("settings must be NAGSettings")
    shared = settings
    settings = role_settings(settings, stage)
    if settings is None or settings.identity:
        return None
    # Resolution-role selection is separate from the existing highres owner
    # contract used by Spectrum/ModeExplorer and ASAG refinement weighting.
    stage_role = stage
    stage = "highres" if stage in _REFINEMENT_ROLES else stage
    inner = _diffusion_model(model_patcher)
    registered = getattr(model_patcher, "wrappers", None)
    if settings.asag is not None:
        cfg = settings.asag
        plan = _plan(cfg, inner, stage)
        if plan.identity:
            return None
        if plan.token_active and positive is not None:
            _verify_token_positive(cfg, positive)
        if cfg.matched_sources and positive is not None:
            verify_matched_sources(cfg, [entry[0] for entry in positive])
        references, snapshot = _asag_references(cfg, (plan,), inner, positive)
        _check_transformer_options(model_options, registered, model_patcher)
        _check_asag_model(plan, inner)
        _check_asag_routes(cfg, (plan,), block_routes(inner, _override(model_options)), references)
        owner = Krea2NAG(settings, snapshot, inner, stage, references=references, plan=plan,
                         stage_role=stage_role,
                         reference_tokens=_compensation_reference(cfg, plan, reference_tokens))
    else:
        context = extract_negative_context(negative, inner)
        _check_transformer_options(model_options, registered, model_patcher)
        owner = Krea2NAG(settings, context, inner, stage, stage_role=stage_role)
    mode = provenance_mode(shared)
    object.__setattr__(owner, "_provenance", mode)
    object.__setattr__(owner, "_patch_identity",
                       model_patch_identity(model_patcher, model_options) if mode != "off" else None)
    trans = model_options.setdefault("transformer_options", {})
    patches = dict(trans.get("patches", {}) or {})
    patches["post_input"] = [owner.post_input]
    trans["patches"] = patches
    trans[OPTIONS_KEY] = owner
    return owner


def report_resolution(owner: "Krea2NAG", label: str, stats: Optional[NAGStats] = None) -> list:
    """Log (and optionally save) one pass's resolution diagnostics; returns the host records.

    One device-to-host transfer per measured evaluation, after the pass.
    """
    if owner.asag is None or not owner.asag.resolution_diagnostics:
        return []
    records = owner.resolution_report(stats)
    for index, record in enumerate(records):
        meta, summary = record["meta"], ops.summarize_resolution(record)
        _LOGGER.info(
            "Krea 2 ASAG resolution diagnostics %s eval %d: role=%s sigma=%.4f grid=%s image_tokens=%d "
            "text_tokens=%d offset=%+.4g execution=%s/%s (unmeasured %s) rerouted_blocks=%d | lse_image=%.4g "
            "lme_image=%.4g lse_text=%.4g lme_text=%.4g logit_mean=%.4g logit_q10/50/90=%s/%s/%s mass_mean=%.4g "
            "effective_mass_mean=%.4g block_logit_range=[%.4g, %.4g] head_logit_std=%.4g%s%s",
            label, index, meta["stage_role"], meta["sigma"], meta.get("grid_hw"), meta["image_tokens"],
            meta["text_tokens"], meta["compensation"], meta["execution"], meta["image_kernel"],
            meta["unmeasured_execution"], summary["rerouted_blocks"],
            summary["lse_image"], summary["lme_image"], summary["lse_text"], summary["lme_text"], summary["logit"],
            *(f"{summary.get(k, float('nan')):.3g}" for k in ("logit_q10", "logit_q50", "logit_q90")),
            summary["mass"], summary["mass_eff"], summary["logit_block_min"], summary["logit_block_max"],
            summary["logit_head_std"],
            "".join(" | %s: lse_ref=%.4g lme_ref=%.4g logit_ref=%.4g effective_ref_mass=%.4g "
                    "effective_mass_difference=%.4g (rms %.4g)%s"
                    % (kind, r["lse_ref"], r["lme_ref"], r["logit_ref"], r["mass_ref_eff"], r["diff_eff"],
                       r["diff_eff_rms"], (" competition_term=%.4g mixture_coefficient=%.4g"
                                           % (r["competition_term_mean"], r["mixture_coefficient_mean"]))
                       if "mixture_coefficient_mean" in r else "")
                    for kind, r in summary.get("references", {}).items()),
            (" | base_rms=%.4g correction_rms pre_projection/pre_bound/bounded=%.4g/%.4g/%.4g "
             "realized_displacement_rms=%.4g (residual %.3g) bound_active=%.4g"
             % (summary["base_rms"], summary["correction_pre_projection_rms"],
                summary["correction_pre_bound_rms"], summary["correction_bounded_rms"],
                summary["correction_rms"], summary["displacement_residual_rms"],
                summary["bound_active_fraction"]))
            if "correction_rms" in summary else "")
    path = owner.asag.resolution_diagnostics_path
    if path and records:
        name = save_records(path, "asag_resolution_" + label,
                            {"version": ops.RESOLUTION_RECORD_VERSION,
                             "configuration": owner.settings.describe(), "records": records})
        _LOGGER.info("Krea 2 ASAG resolution diagnostics %s: saved %d records to %s", label, len(records), name)
    return records


def report_token_guidance(owner: "Krea2NAG", label: str, stats: Optional[NAGStats] = None) -> Optional[dict]:
    """Log (and return) one pass's token guidance diagnostics; None without them.

    One device-to-host transfer per (evaluation, block) entry, after the pass.
    """
    token = getattr(owner, "_token", None)
    if token is None or not token.diagnostics:
        return None
    s = owner.stats if stats is None else stats
    summary = semantic.summarize_token_diagnostics(s.token_diagnostics, token)
    if not summary:
        return None
    sigmas = {index: entry[0] for index, entry in enumerate(s.evaluations)}
    summary["per_evaluation"] = {f"{k}@sigma={sigmas.get(k)}": v for k, v in summary["per_evaluation"].items()}
    summary["targets"] = token.metadata.describe()
    summary["configuration"] = token.describe()
    summary["counts"] = {"token_guided_calls": s.token_guided_calls,
                         "token_partition_calls": s.token_partition_calls,
                         "token_execution_partitions": s.token_execution_partitions,
                         "token_query_spans": s.token_query_spans,
                         "token_kernel_calls": s.token_kernel_calls,
                         "token_span_bytes_max": s.token_span_bytes_max,
                         "fused_spans": s.fused_spans, "fused_queries": s.fused_queries,
                         "token_rewrite_blocks": s.token_rewrite_blocks,
                         "token_logsumexp_blocks": s.token_logsumexp_blocks,
                         "token_complement_calls": s.token_complement_calls,
                         "token_empty_complements": s.token_empty_complements}
    _LOGGER.info("Krea 2 token guidance diagnostics %s: %s; overall %s; per block %s", label, token.describe(),
                 summary["overall"], summary["per_block"])
    _LOGGER.debug("Krea 2 token guidance diagnostics %s per evaluation: %s", label, summary["per_evaluation"])
    return summary


_IDENTITY = None


def implementation_identity() -> dict:
    """Package version, git revision of the package checkout (when it is one) and a digest of the semantic
    guidance sources: identifies the implementation that produced a run, also without git."""
    global _IDENTITY
    if _IDENTITY is not None:
        return _IDENTITY
    import hashlib
    import os
    import re as _re
    root = os.path.dirname(os.path.abspath(__file__))
    version = None
    try:
        with open(os.path.join(root, "pyproject.toml"), encoding="utf-8") as handle:
            found = _re.search(r'^version\s*=\s*"([^"]+)"', handle.read(), _re.M)
            version = found.group(1) if found else None
    except OSError:
        pass
    revision = None
    try:
        git = os.path.join(root, ".git")
        if os.path.isfile(git):  # worktree / submodule: "gitdir: <path>"
            with open(git, encoding="utf-8") as handle:
                git = os.path.join(root, handle.read().split(":", 1)[1].strip())
        with open(os.path.join(git, "HEAD"), encoding="utf-8") as handle:
            head = handle.read().strip()
        if head.startswith("ref: "):
            ref = head[5:]
            candidates = [os.path.join(git, ref)]
            common = os.path.join(git, "commondir")
            if os.path.isfile(common):
                with open(common, encoding="utf-8") as handle:
                    candidates.append(os.path.join(git, handle.read().strip(), ref))
            for path in candidates:
                if os.path.isfile(path):
                    with open(path, encoding="utf-8") as handle:
                        revision = handle.read().strip()
                    break
            if revision is None:
                for base in [git] + ([os.path.dirname(candidates[-1][:-len(ref)])] if len(candidates) > 1 else []):
                    packed = os.path.join(base, "packed-refs")
                    if os.path.isfile(packed):
                        with open(packed, encoding="utf-8") as handle:
                            for line in handle:
                                if line.strip().endswith(" " + ref):
                                    revision = line.split()[0]
                        break
        else:
            revision = head
    except (OSError, IndexError):
        revision = None
    digest = hashlib.sha256()
    for name in ("krea2_semantic.py", "krea2_nag.py", "krea2_asag.py", "krea2_guidance_ops.py", "krea2_asag_triton.py", "semantic_nodes.py"):
        try:
            with open(os.path.join(root, name), "rb") as handle:
                digest.update(name.encode() + b"\0" + handle.read())
        except OSError:
            digest.update(name.encode() + b"\0missing")
    _IDENTITY = {"package_version": version, "git_revision": revision, "source_sha256": digest.hexdigest()}
    return _IDENTITY


def provenance_mode(settings) -> str:
    """Provenance mode requested by the (shared, pre-stage) settings of an invocation: off, log or log_and_file."""
    asag = getattr(settings, "asag", None)
    token = getattr(asag, "token_guidance", None) if asag is not None else None
    return "off" if token is None else token.provenance


def _callable_name(value) -> str:
    target = getattr(value, "__func__", value)
    cls = target if isinstance(target, type) else type(target)
    if callable(target) and hasattr(target, "__qualname__"):
        return f"{getattr(target, '__module__', '?')}.{target.__qualname__}"
    return f"{getattr(cls, '__module__', '?')}.{cls.__qualname__}"


def _patch_descriptor(value, depth: int = 0):
    """Shape-level description of one weight patch (no tensor contents are read)."""
    if torch.is_tensor(value):
        return ["tensor", list(value.shape), str(value.dtype)]
    if depth >= 3:
        return type(value).__name__
    weights = getattr(value, "weights", None)
    if weights is not None and not torch.is_tensor(value):
        return [type(value).__name__, _patch_descriptor(weights, depth + 1)]
    if isinstance(value, (list, tuple)):
        return [_patch_descriptor(v, depth + 1) for v in value]
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    return type(value).__name__


def model_patch_identity(model_patcher, model_options: dict) -> dict:
    """Identity of the model patches and wrappers active at installation (opt-in provenance).

    Weight patches (LoRA, DoRA and other adapters) are described by patched key, strengths and
    tensor shapes, digested with SHA-256; tensor contents are not hashed. Model wrappers and
    transformer patches (ModeExplorer, ReDiverse, Spectrum and others) are identified by the
    qualified names of their callables; their own configuration is not inferred.
    """
    import hashlib
    import json as _json
    out = {}
    patches = getattr(model_patcher, "patches", None)
    if isinstance(patches, dict):
        entries = []
        strengths = set()
        for key in sorted(patches, key=str):
            for item in patches[key]:
                fields = list(item) if isinstance(item, (list, tuple)) else [item]
                strength_patch = fields[0] if fields and isinstance(fields[0], (int, float)) else None
                strength_model = fields[2] if len(fields) > 2 and isinstance(fields[2], (int, float)) else None
                strengths.add((strength_patch, strength_model))
                entries.append([str(key), strength_patch, strength_model,
                                _patch_descriptor(fields[1] if len(fields) > 1 else None)])
        out["weight_patches"] = {
            "patched_keys": len(patches), "patch_entries": len(entries),
            "strengths": sorted([list(v) for v in strengths], key=str),
            "shape_sha256": hashlib.sha256(_json.dumps(entries, default=str).encode()).hexdigest(),
            "contents": "not_hashed"}
    else:
        out["weight_patches"] = "unavailable(model has no patch table)"
    uuid = getattr(model_patcher, "patches_uuid", None)
    out["patches_uuid"] = None if uuid is None else str(uuid)
    wrappers = getattr(model_patcher, "wrappers", None)
    if isinstance(wrappers, dict):
        out["model_wrappers"] = {str(kind): {str(key): [_callable_name(f) for f in funcs]
                                             for key, funcs in (by_key or {}).items()}
                                 for kind, by_key in wrappers.items() if by_key}
    callbacks = getattr(model_patcher, "callbacks", None)
    if isinstance(callbacks, dict):
        out["model_callbacks"] = {str(kind): {str(key): [_callable_name(f) for f in funcs]
                                              for key, funcs in (by_key or {}).items()}
                                  for kind, by_key in callbacks.items() if by_key}
    trans = (model_options or {}).get("transformer_options", {}) or {}
    out["transformer_patches"] = {str(name): [_callable_name(f) for f in funcs]
                                  for name, funcs in (trans.get("patches", {}) or {}).items()}
    out["transformer_patches_replace"] = {str(name): sorted(str(k) for k in (table or {}))
                                          for name, table in (trans.get("patches_replace", {}) or {}).items()}
    out["transformer_option_keys"] = sorted(str(k) for k in trans)
    for name in ("model_function_wrapper", "sampler_cfg_function", "sampler_post_cfg_function"):
        value = (model_options or {}).get(name)
        if value:
            out[name] = ([_callable_name(f) for f in value] if isinstance(value, (list, tuple))
                         else _callable_name(value))
    return out


def stage_provenance(owner: "Krea2NAG", stats: Optional[NAGStats] = None) -> dict:
    """The executed configuration of one installed pass (generation provenance)."""
    s = owner.stats if stats is None else stats
    token = getattr(owner, "_token", None)
    groups = []
    if token is not None:
        for (name, rows, gain), schedule in zip(token.active_groups, token.active_schedules):
            kind, requested = token.request_of(name)
            value = ({"coefficient": gain} if token.signed_coefficients
                     else {"gain": gain, "log_gain": math.log(gain), "strength": math.log2(gain)})
            groups.append({"name": name, **value, "requested": {"kind": kind, "value": requested},
                           "rows": list(rows), "stage_scope": schedule.stage_scope,
                           "sigma_start": schedule.sigma_start, "sigma_end": schedule.sigma_end,
                           "schedule": schedule.schedule, "blocks": schedule.blocks})
    slots = [] if token is None else [{"sigma_start": sc.sigma_start, "sigma_end": sc.sigma_end,
                                        "schedule": sc.schedule} for sc in token.slot_schedules]
    pass_info = dict(s.provenance)
    fusion_policy = getattr(getattr(owner, "_spec", None), "fusion_policy", "inherit")
    return {
        "stage_role": owner.stage_role, "plan_stage": owner.stage, "blocks": owner.blocks, "installed": True,
        "asag": owner.asag.describe() if owner.asag is not None else None,
        "asag_sigma_window": [owner.settings.sigma_end, owner.settings.sigma_start],
        "token_guidance": None if token is None else {
            "mode": token.mode, "mass_policy": token.mass_policy, "consolidation": token.consolidation,
            "selective_route": token.selective_route, "residual_parameterization": token.residual_parameterization,
            "active_groups": groups, "schedule_slots": slots,
            "group_of_slot": [list(n for (n, _, _), k in zip(token.active_groups, token.slot_of) if k == i)
                              for i in range(token.slots)]},
        "image_tokens": pass_info.get("image_tokens"), "text_tokens": pass_info.get("text_tokens"),
        "batch": pass_info.get("batch"),
        "sample_sigmas": pass_info.get("sample_sigmas", "unavailable(no model evaluation)"),
        # Every native forward of the pass: its sigma and the token schedule-slot weights in effect.
        "evaluations": [{"sigma": sigma, "token_slot_weights": list(weights)}
                        for sigma, weights in s.provenance_evaluations],
        "guided_evaluations": [{"sigma": e[0], "asag_weight": e[1]} for e in s.evaluations],
        "executions": list(s.executions), "attention_routes": list(s.routes),
        "model_patches": getattr(owner, "_patch_identity", None),
        "counts": {"requests": s.requests, "forwards": s.forwards,
                   # Requests answered without a native forward (a forecaster such as Spectrum).
                   "forecast_requests": max(0, s.requests - s.forwards),
                   "active_forwards": s.active_forwards, "inert_forwards": s.inert_forwards,
                   "spark_partition_calls": s.spark_partition_calls,
                   "spark_batched_solves": s.spark_batched_solves,
                   "spark_basis_fallbacks": s.spark_basis_fallbacks,
                   "asag_fusion_policy": fusion_policy,
                   "asag_fusion_requested": ops.resolve_fusion_policy(fusion_policy),
                   "spark_partition_fallbacks": dict(s.spark_partition_fallbacks),
                   "spark_runtime_fallbacks": s.spark_partition_runtime_fallbacks,
                   "quantized_partition_calls": s.quantized_partition_calls,
                   "positive_text_backends": dict(s.positive_text_backends),
                   "token_guided_calls": s.token_guided_calls, "token_partition_calls": s.token_partition_calls,
                   "token_execution_partitions": s.token_execution_partitions,
                   "token_query_spans": s.token_query_spans, "token_kernel_calls": s.token_kernel_calls,
                   "token_span_bytes_max": s.token_span_bytes_max,
                   "fused_spans": s.fused_spans, "fused_queries": s.fused_queries,
                   "token_rewrite_blocks": s.token_rewrite_blocks,
                   "token_logsumexp_blocks": s.token_logsumexp_blocks,
                   "token_complement_calls": s.token_complement_calls,
                   "token_empty_complements": s.token_empty_complements},
    }


def generation_provenance(request, context: Optional[dict] = None) -> Optional[dict]:
    """One generation's provenance manifest (None unless requested): shared configuration plus one
    record per pass, guided or not, under one run id."""
    settings = getattr(request, "settings", None)
    if settings is None or provenance_mode(settings) == "off":
        return None
    import uuid
    asag = settings.asag
    token = asag.token_guidance
    meta = token.metadata
    references = {}
    for name in ("reference", "concept"):
        tensor = getattr(asag, name, None)
        references[name] = None if tensor is None else semantic.fingerprint(tensor)
    # Passes in execution order: installed owners, with each uninstalled guider at its position.
    skipped = {}
    for position, stage in getattr(request, "skipped", ()):
        skipped.setdefault(position, []).append(stage)
    stages = []
    for index in range(len(request.owners) + 1):
        for stage in skipped.get(index, ()):
            stages.append({"stage_role": stage, "installed": False,
                           "reason": "outside every stage scope, or every operator is an identity in this pass",
                           "sample_sigmas": "unavailable(no guidance owner installed in this pass)"})
        if index < len(request.owners):
            stages.append(stage_provenance(request.owners[index]))
    return {
        "record": "krea2_generation_provenance", "version": 2, "run_id": uuid.uuid4().hex,
        "implementation": implementation_identity(),
        "context": dict(context or {}),
        "prompt": meta.prompt or None, "annotated_prompt": meta.annotated_prompt or None,
        "targets": meta.describe(),
        "requested": {"settings": settings.describe(), "token_guidance": token.describe(),
                      "asag": asag.describe()},
        "reference_fingerprints": references,
        "stages": stages,
    }


def report_generation_provenance(request, context: Optional[dict] = None) -> Optional[dict]:
    """Log (and with provenance=log_and_file write) the generation provenance manifest; None when off."""
    import json as _json
    record = generation_provenance(request, context)
    if record is None:
        return None
    text = _json.dumps(record, sort_keys=True, default=str)
    _LOGGER.info("Krea 2 generation provenance %s: %s", record["run_id"][:8], text)
    if provenance_mode(request.settings) == "log_and_file":
        import os
        import time
        try:
            import folder_paths
            base = folder_paths.get_output_directory()
        except Exception:  # noqa: BLE001 - outside ComfyUI
            base = os.getcwd()
        directory = os.path.join(base, "krea2_semantic_provenance")
        name = "%s-%s.json" % (time.strftime("%Y%m%d-%H%M%S"), record["run_id"][:12])
        path = os.path.join(directory, name)
        temporary = path + ".tmp"
        try:
            os.makedirs(directory, exist_ok=True)
            with open(temporary, "w", encoding="utf-8") as handle:
                handle.write(text)
            os.replace(temporary, path)
        except OSError as error:
            # The record is already in the log; a failed file write must not abort the generation.
            _LOGGER.error("Krea 2 generation provenance could not be written to %s: %s", path, error)
            try:
                os.remove(temporary)
            except OSError:
                pass
        else:
            record["path"] = path
            _LOGGER.info("Krea 2 generation provenance written to %s", path)
    return record


def check_token_positive(owner: "Krea2NAG", guider) -> None:
    """Native sampling: the guider's positive conditioning must be the one the token targets were resolved for."""
    token = getattr(owner, "_token", None)
    sources = getattr(owner.asag, "matched_sources", ()) if owner.asag is not None else ()
    if token is None and not sources:
        return
    conds = getattr(guider, "original_conds", None) or {}
    entries = conds.get("positive")
    if not entries:
        raise Krea2NAGUnsupported("Krea 2 token guidance / matched counterfactual: could not read the sampler's "
                                  "positive conditioning")
    tensors = [entry.get("cross_attn") if isinstance(entry, dict) else None for entry in entries]
    if token is not None:
        try:
            semantic.verify_tensors(tensors, token.metadata)
        except semantic.SemanticUnsupported as exc:
            raise Krea2NAGUnsupported(f"Krea 2 token guidance: {exc}") from None
    if sources:
        verify_matched_sources(owner.asag, tensors)


def save_records(directory: str, stem: str, payload, suffix: str = ".pt", text: Optional[str] = None) -> str:
    """Save ``payload`` (``torch.save``) or ``text`` under a unique name, published atomically.

    The name carries a timestamp and a random invocation id, so repeated or
    concurrent calls never overwrite each other; the file is written to a
    temporary name in the same directory and renamed into place.
    """
    import os
    import time
    import uuid
    os.makedirs(directory, exist_ok=True)
    safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in stem)
    name = os.path.join(directory, "%s_%s_%s%s" % (safe, time.strftime("%Y%m%d-%H%M%S"), uuid.uuid4().hex[:12],
                                                    suffix))
    temporary = name + ".partial"
    try:
        if text is not None:
            with open(temporary, "w", encoding="utf-8") as handle:
                handle.write(text)
        else:
            torch.save(payload, temporary)
        os.replace(temporary, name)
    except BaseException:
        try:
            os.remove(temporary)
        except OSError:
            pass
        raise
    return name


def _compensation_reference(cfg, plan, planner_tokens) -> Optional[int]:
    """N_ref of resolution compensation for ``plan`` (None when it cannot act)."""
    if not plan.compensation:
        return None
    if cfg.resolution_reference == "fixed_tokens":
        return cfg.resolution_reference_tokens
    if planner_tokens is None:
        raise Krea2NAGUnsupported(
            "Krea 2 ASAG resolution_reference=planner needs the planner resolution of the run (the Scale-Locked "
            "Krea 2 sampler provides it); use resolution_reference=fixed_tokens elsewhere")
    if isinstance(planner_tokens, bool) or not isinstance(planner_tokens, int) or planner_tokens <= 0:
        raise Krea2NAGUnsupported("the planner image-token count must be a positive integer")
    return planner_tokens


def image_tokens(inner, latent_hw) -> int:
    """Image tokens of a latent grid: Krea 2 pads each axis to the patch size."""
    patch = int(getattr(inner, "patch", 2))
    h, w = (int(v) for v in latent_hw)
    return -(-h // patch) * -(-w // patch)


def _override(model_options):
    return ((model_options or {}).get("transformer_options", {}) or {}).get("optimized_attention_override")


def role_settings(settings: NAGSettings, stage: str) -> Optional[NAGSettings]:
    """The settings a pass of resolution role ``stage`` installs, or None when it is out of every scope.

    ASAG/NAG act where ``stage_scope`` (or a stage override) selects the
    role; token guidance where its own ``stage_scope`` does (``inherit``:
    the ASAG scope). Outside the ASAG scope a pass carries token guidance
    with every ASAG operator neutral; outside the token scope, ASAG without
    token guidance.
    """
    if not settings.stage_enabled(stage):
        return None
    asag_on = settings.asag_stage_enabled(stage)
    role = settings.for_role(stage)
    cfg = role.asag
    if cfg is None or cfg.token_guidance is None:
        return role
    # Only the groups that act in this role (each group's stage scope; inherit: the ASAG scope).
    token = None if cfg.token_guidance.identity else cfg.token_guidance.for_stage(stage, asag_on)
    if token is not cfg.token_guidance:
        cfg = replace(cfg, token_guidance=token)
    if not asag_on:
        cfg = cfg.without_operators()
    return replace(role, asag=cfg)


def _verify_token_positive(cfg, positive) -> None:
    """Reject a positive conditioning other than the one the token targets were resolved for."""
    try:
        semantic.verify_conditioning(positive, cfg.token_guidance.metadata)
    except semantic.SemanticUnsupported as exc:
        raise Krea2NAGUnsupported(f"Krea 2 token guidance: {exc}") from None


def verify_matched_sources(cfg, positives) -> None:
    """Reject matched counterfactual references derived from another positive than ``positives`` (tensors)."""
    for name, fingerprints in getattr(cfg, "matched_sources", ()) or ():
        try:
            semantic.verify_counterfactual_source({"source_fingerprints": fingerprints}, positives, name)
        except semantic.SemanticUnsupported as exc:
            raise Krea2NAGUnsupported(f"Krea 2 ASAG: {exc}") from None


def _plan(cfg, inner, stage):
    try:
        return cfg.plan(len(inner.blocks), "highres" if stage in _REFINEMENT_ROLES else stage)
    except ValueError as exc:
        raise Krea2NAGUnsupported(str(exc)) from None


def _check_text_tensor(tensor, inner, name):
    expected = inner.txtlayers * inner.txtdim
    if (not torch.is_tensor(tensor) or tensor.ndim != 3 or tensor.shape[1] < 1
            or tensor.shape[2] != expected or not tensor.is_floating_point()):
        raise Krea2NAGUnsupported(
            f"Krea 2 ASAG needs {name} of shape (batch, tokens, {expected}) from the Krea 2 text encoder "
            "(CLIPLoader type 'krea2')"
        )
    return tensor


def _asag_references(cfg, plans, inner, positive):
    """((kind, tensor or None), ...) and the ``negative`` snapshot of an ASAG owner.

    Only reference streams that some block of ``plans`` uses are appended.
    """
    references = []
    snapshot = None
    if any(plan.needs_global_text for plan in plans):
        if cfg.reference_mode == "provided_conditioning":
            tensor = _check_text_tensor(cfg.reference, inner, "reference_conditioning")
        else:
            tensor = None
            if positive is not None:
                try:
                    tensor = torch.zeros_like(extract_negative_context(positive, inner))
                except Krea2NAGUnsupported:
                    tensor = None  # multi-entry positive: zeros at its runtime length
        references.append(("global", tensor))
        snapshot = tensor
    if any(plan.needs_concept for plan in plans):
        references.append(("concept", _check_text_tensor(cfg.concept, inner, "concept_conditioning")))
    if snapshot is None:
        # Spectrum and ModeExplorer read ``negative``; an empty text stream
        # states that no snapshotted global text reference exists.
        snapshot = torch.zeros((1, 0, inner.txtlayers * inner.txtdim))
    return references, snapshot


def _check_asag_model(plan, inner):
    for index, block in enumerate(inner.blocks):
        if plan.residual[index] > 0.0 and getattr(block.attn.wo, "bias", None) is not None:
            raise Krea2NAGUnsupported(
                f"ASAG text residual guidance needs bias-free attention output projections "
                f"(block {index} has a bias), so that scaling the attention output scales the residual update"
            )


def _check_asag_routes(cfg, plans, routes, references) -> None:
    """Route restrictions that are known before the first evaluation."""
    for plan in plans:
        _check_sol_plan(cfg, plan, routes, references)
        if cfg.execution == "backend_key_bias":
            unsupported = sorted({r.name for b, r in enumerate(routes)
                                  if (plan.rebalance[b] or plan.compensation) and not (r.key_bias and r.rectangular)})
            if unsupported:
                raise Krea2NAGUnsupported(
                    "execution=backend_key_bias needs a backend that accepts a compact additive text-key bias "
                    "(Comfy Kitchen INT8) on every rebalanced block; this model uses " + ", ".join(unsupported)
                )
    if (cfg.execution in asag_config.PARTITION_EXECUTIONS and any(p.changes_image_rows for p in plans)
            and any(r.kind == "sol_krea2" for r in routes)):
        raise Krea2NAGUnsupported(
            f"Krea 2 ASAG execution={cfg.execution} is unavailable with the Sol-Krea2 sparse attention override "
            "(no partition statistics); use execution=backend or auto"
        )


def scoped_stages(settings: NAGSettings, stages=None) -> tuple:
    """Select available resolution roles, retaining the legacy default for old scopes."""
    if stages is None:
        stages = (("planner", "highres") if settings.stage_scope in STAGE_SCOPES[:3]
                  else ("planner", "intermediate", "final"))
    return tuple(s for s in stages if settings.stage_enabled(s))


def active_stages(model_patcher, settings: NAGSettings, stages=None) -> tuple:
    """Scoped stages whose effective operator is not an exact identity."""
    if settings.identity:
        return ()
    scoped = scoped_stages(settings, stages)
    if settings.asag is None:
        return scoped
    inner = _diffusion_model(model_patcher)
    return tuple(s for s in scoped if not _plan(role_settings(settings, s).asag, inner, s).identity)


def installed(model_options: dict) -> Optional[Krea2NAG]:
    trans = (model_options or {}).get("transformer_options", {}) or {}
    owner = trans.get(OPTIONS_KEY)
    return owner if isinstance(owner, Krea2NAG) else None


def preflight(model_patcher, settings: NAGSettings, negative, positive=None, stages=None) -> tuple:
    """Reject an unsupported NAG configuration before any sampling work.

    Returns the stages (of ``stages``, default planner and highres) that will
    install a non-identity operator; an empty tuple means the configuration
    is neutral and nothing is installed or checked further.
    """
    inner = _diffusion_model(model_patcher)
    active = active_stages(model_patcher, settings, stages)
    if not active:
        return ()
    if settings.asag is None:
        extract_negative_context(negative, inner)
    else:
        options = getattr(model_patcher, "model_options", {}) or {}
        override = _override(options)
        for stage in active:
            cfg = role_settings(settings, stage).asag
            plans = (_plan(cfg, inner, stage),)
            if plans[0].token_active and positive is not None:
                _verify_token_positive(cfg, positive)
            if cfg.matched_sources and positive is not None:
                verify_matched_sources(cfg, [entry[0] for entry in positive])
            references, _ = _asag_references(cfg, plans, inner, positive)
            for plan in plans:
                _check_asag_model(plan, inner)
            if attention_override_supported(override) and not is_core_sparse_override(override):
                _check_asag_routes(cfg, plans, block_routes(inner, override), references)
    for entry in positive or ():
        if (isinstance(entry, (list, tuple)) and len(entry) == 2 and isinstance(entry[1], dict)
                and entry[1].get("reference_latents")):
            raise Krea2NAGUnsupported(
                "Krea 2 NAG does not support reference latents (Krea 2 edit / reference conditioning); "
                "remove the references from the positive conditioning or disable NAG"
            )
    _check_transformer_options(getattr(model_patcher, "model_options", {}) or {},
                               getattr(model_patcher, "wrappers", None), model_patcher)
    return active


def describe_backend(model_patcher) -> str:
    """The effective attention route of every native block (diagnostic only)."""
    inner = _diffusion_model(model_patcher)
    override = _override(getattr(model_patcher, "model_options", {}) or {})
    if override is not None and not attention_override_supported(override):
        return "unverified override " + getattr(override, "__qualname__", type(override).__name__)
    if is_core_sparse_override(override):
        return "core BlockSparseAttention override"
    return describe_routes(block_routes(inner, override))


def check_runtime_composition(model_patcher, model_options=None, owner: Optional["Krea2NAG"] = None) -> None:
    """Re-check, before sampling, compositions that can change after installation.

    ``model_options`` are the effective options of the run (the guider's,
    after hooks and wrappers are applied). With ``owner`` (native Apply), the
    run must carry exactly that installation: the same owner, its own
    ``post_input`` hook as the only input patch, the same diffusion model, and
    only qualified companions (verified ModeExplorer, supported attention
    overrides), whose routes must still satisfy the operator.
    """
    if model_options is None:
        model_options = getattr(model_patcher, "model_options", {}) or {}
    _check_patcher(model_patcher, model_options)
    override = _override(model_options)
    if is_core_sparse_override(override):
        raise Krea2NAGUnsupported(
            "Krea 2 NAG/ASAG cannot be combined with Model Sparse Attention (BlockSparseAttention); bypass or "
            "remove that node"
        )
    if not attention_override_supported(override):
        raise Krea2NAGUnsupported(
            "Krea 2 NAG/ASAG: the attention override changed to an unverified dispatcher after installation"
        )
    if owner is None:
        return
    trans = model_options.get("transformer_options", {}) or {}
    if not isinstance(trans, dict) or trans.get(OPTIONS_KEY) is not owner:
        raise Krea2NAGUnsupported(
            "Krea 2 NAG/ASAG: the sampled model does not carry this installation (another NAG/ASAG installation "
            "replaced it, or its options were rebuilt); apply it once, last"
        )
    if model_patcher is not None and _diffusion_model(model_patcher) is not owner.inner:
        raise Krea2NAGUnsupported("Krea 2 NAG/ASAG: the sampled diffusion model is not the one it was installed on")
    _check_companions(model_options, getattr(model_patcher, "wrappers", None), owner.post_input)
    if owner.asag is not None:
        _check_asag_routes(owner.asag, (owner.plan,), block_routes(owner.inner, override), owner.references)
