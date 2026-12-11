"""Adaptive Semantic Attention Guidance (ASAG) configuration for Krea 2.

ASAG generalizes the Scale-Locked Krea 2 NAG runtime (``krea2_nag``). The
runtime, its stage/sigma window, installation, ModeExplorer and Spectrum
contracts are shared; this module defines and validates the ASAG operator
configuration, its presets, and the effective per-block operator plan.
See ``docs/krea2-asag.md``.

Operator, per guided block and image token (features = all heads)::

    B_native = native positive attention
    B        = selected baseline: B_native, or its exact text-odds
               rebalancing when text_attention_gain != 1
    R_g      = global reference attention (zero / provided conditioning
               text, or image-only attention), same image Q/K/V
    R_c      = concept reference attention (optional conditioning)
    D_x      = B - R_x, or for a text-bearing reference with non-neutral
               content/competition weights of that reference's operator
               content_weight * content + competition_weight * competition
               in its basis (symmetric, positive_anchored or continuous; see
               krea2_guidance_ops.decomposed_contrast). The concept
               reference inherits the global operator or has its own.
    C        = w * (strength * D_g + concept_strength * D_c)
    C        = orthogonal * C_perp + parallel * s(k) * C_par    (optional)
    out      = B + bound(C)                                     (normalization)

``w`` is the product of the block multiplier, the sigma-schedule weight and
the stage multiplier. ASAG is a Krea 2-specific adaptation; see the
documentation for the published methods it draws on.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import dataclasses
import math
from typing import Optional

import torch

try:
    from . import krea2_guidance_ops as ops
except ImportError:  # loaded as a standalone module (tests)
    from importlib import util as _util
    from pathlib import Path as _Path
    import sys as _sys
    _name = __name__.rpartition(".")[0] + ".krea2_guidance_ops" if "." in __name__ else "krea2_guidance_ops"
    ops = _sys.modules.get(_name)
    if ops is None:
        _spec = _util.spec_from_file_location(_name, _Path(__file__).with_name("krea2_guidance_ops.py"))
        ops = _util.module_from_spec(_spec)
        _sys.modules[_name] = ops
        _spec.loader.exec_module(ops)
try:
    from . import krea2_semantic as semantic
except ImportError:  # standalone (tests)
    from importlib import util as _util2
    from pathlib import Path as _Path2
    import sys as _sys2
    _name2 = (__name__.rpartition(".")[0] + ".krea2_semantic") if "." in __name__ else "krea2_semantic"
    semantic = _sys2.modules.get(_name2)
    if semantic is None:
        _spec2 = _util2.spec_from_file_location(_name2, _Path2(__file__).with_name("krea2_semantic.py"))
        semantic = _util2.module_from_spec(_spec2)
        _sys2.modules[_name2] = semantic
        _spec2.loader.exec_module(semantic)

REFERENCE_MODES = ("zero_conditioning", "image_only", "provided_conditioning")
# backend_key_bias: rebalancing through the block's own attention backend with
# a compact additive text-key bias (qualified only for Comfy Kitchen INT8).
# partitioned_int8: partitioned execution whose image-key partition (the only
# partition quadratic in image tokens) uses Comfy Kitchen INT8 attention with
# log-sum-exp output; every text-key partition stays on the exact kernel.
PARTITION_EXECUTIONS = ("partitioned", "partitioned_int8", "partitioned_spark")
EXECUTIONS = ("auto", "backend", "partitioned", "backend_key_bias", "partitioned_int8", "partitioned_spark")
COMPETITION_BASES = ops.COMPETITION_BASES
CONCEPT_DECOMPOSITIONS = ("inherit", "independent")
# Execution of positive-anchored competition-only references (no effect on the
# operator): "off" runs the original path; "auto" uses the LSE-only reference
# partition where a qualified kernel exists (else the full-output partition,
# logged) and the shared T - I direction; "required" is "auto" that fails
# instead of falling back; "lse_only" and "arithmetic_only" are the isolated
# A/B arms (both strict).
ANCHORED_FAST_PATHS = ("off", "auto", "required", "lse_only", "arithmetic_only")
# Reference image-token count of resolution compensation: the planner's
# image-token count of the same run, or a fixed count.
RESOLUTION_REFERENCES = ("planner", "fixed_tokens")
PRESETS = ("legacy_nag", "direct_semantic", "semantic_rebalance", "projected_semantic", "matched_prompt",
           "advanced")

# Composed-coefficient bounds (see ASAGConfig.plan). Individual widgets have
# their own ranges; these bound products of valid widgets so that every
# intermediate of the correction stays far inside FP32 range for attention
# outputs of BF16/FP16 magnitude.
MAX_EFFECTIVE_STRENGTH = 1000.0   # strength (or concept) x its content/competition weight x block x stage
MAX_LOG_ODDS_OFFSET = 30.0        # |log g| x block x stage
MAX_TEXT_RESIDUAL = 10.0          # text_residual_strength x block x stage
# |signed token residual coefficient| x block multiplier (residual_parameterization=signed_coefficient).
MAX_TOKEN_RESIDUAL_COEFFICIENT = 32.0

# Runtime ranges of the scalar fields. They equal the node widget ranges and
# also apply to linked inputs and programmatic configurations: every value in
# range keeps all intermediates of the FP32 correction finite.
RANGES = {
    "strength": (0.0, 30.0), "correction_limit": (0.01, 10.0), "nag_tau": (1.0, 10.0),
    "nag_alpha": (0.0, 1.0), "text_attention_gain": (0.05, 20.0), "orthogonal_retention": (0.0, 4.0),
    "parallel_retention": (0.0, 4.0), "expansive_retention": (0.0, 4.0), "contractive_retention": (0.0, 4.0),
    "content_strength": (0.0, 4.0), "competition_strength": (0.0, 4.0), "concept_strength": (0.0, 30.0),
    "text_residual_strength": (0.0, 1.0), "refinement_strength_scale": (0.0, 4.0),
    "concept_content_strength": (0.0, 4.0), "concept_competition_strength": (0.0, 4.0),
    "competition_anchor": ops.ANCHOR_RANGE, "concept_competition_anchor": ops.ANCHOR_RANGE,
    "resolution_compensation": (0.0, 2.0),
}
RESOLUTION_REFERENCE_TOKENS = (1, 1 << 24)
# How the global and concept contrasts share the correction bound. shared: the
# sum C_g + C_c is projected and bounded once (the original operator).
# independent: each contrast is projected and bounded relative to B on its own
# and the two bounded corrections are added, so the concept contrast does not
# consume the global contrast's budget (the sum can reach twice the limit).
CORRECTION_BUDGETS = ("shared", "independent")

# Operator ramps: per-operator multipliers linear in a progress u in [0, 1],
# m(u) = end + (start - end) * u, applied on top of the sigma schedule, block
# and stage multipliers. (1, 1) is the exact identity (constant operator).
# Domains of u:
#   pass:   the sampler sigmas of the current pass (``sample_sigmas``):
#           u = (sigma - s_last) / (s_first - s_last), s_first the first and
#           s_last the last evaluated knot (the penultimate entry); the first
#           evaluation of a pass gets ``start`` and its last ``end``.
#   window: the guided sigma window, u = (sigma - sigma_end) / (sigma_start -
#           sigma_end), the domain of ``sigma_schedule``.
RAMP_OPERATORS = ("global", "concept", "gain", "compensation")
RAMP_DOMAINS = ("pass", "window")
RAMP_RANGE = (0.0, 4.0)
NEUTRAL_RAMP = (1.0, 1.0)

# Defaults of the reference-operator fields: the symmetric basis, and a
# concept contrast that inherits the global operator.
_DEFAULT_REFERENCE_OPERATORS = dict(competition_basis="symmetric", concept_decomposition="inherit",
                                    concept_competition_basis="symmetric", concept_content_strength=1.0,
                                    concept_competition_strength=1.0, competition_anchor=0.75,
                                    concept_competition_anchor=0.75, anchored_fast_path="off")
_NEUTRAL_DECOMPOSITION = dict(content_strength=1.0, competition_strength=1.0, **_DEFAULT_REFERENCE_OPERATORS)

# Fields each preset fixes. Every other field comes from the node widgets.
PRESET_FIELDS = {
    "legacy_nag": dict(reference_mode="zero_conditioning", normalization="legacy_nag",
                       text_attention_gain=1.0, execution="backend", projection_enabled=False,
                       concept_strength=0.0, text_residual_strength=0.0, sigma_schedule="constant",
                       block_selection="all", refinement_strength_scale=1.0, **_NEUTRAL_DECOMPOSITION),
    "direct_semantic": dict(reference_mode="image_only", normalization="correction_l1",
                            text_attention_gain=1.0, projection_enabled=False, concept_strength=0.0,
                            text_residual_strength=0.0, **_NEUTRAL_DECOMPOSITION),
    "semantic_rebalance": dict(reference_mode="image_only", normalization="correction_l1",
                               text_attention_gain=1.5, execution="partitioned", projection_enabled=False,
                               concept_strength=0.0, text_residual_strength=0.0, **_NEUTRAL_DECOMPOSITION),
    "projected_semantic": dict(normalization="correction_l1", text_attention_gain=1.0,
                               projection_enabled=True, concept_strength=0.0, text_residual_strength=0.0,
                               **_NEUTRAL_DECOMPOSITION),
    # Contrast against a full-context counterfactual prompt (reference_conditioning).
    # Its global content/competition weights and basis come from the widgets.
    "matched_prompt": dict(reference_mode="provided_conditioning", normalization="correction_l1",
                           text_attention_gain=1.0, projection_enabled=False, concept_strength=0.0,
                           text_residual_strength=0.0, concept_decomposition="inherit",
                           concept_competition_basis="symmetric", concept_content_strength=1.0,
                           concept_competition_strength=1.0, concept_competition_anchor=0.75),
    "advanced": {},
}


class ASAGUnsupported(ValueError):
    """A configuration ASAG cannot execute correctly."""


@dataclass(frozen=True)
class ReferenceOperator:
    """Decomposition of one text-reference contrast: basis and weights.

    Neutral weights (1, 1) are the undecomposed contrast ``B - B_R`` in
    every basis; it is evaluated without the decomposition. ``anchor`` is the
    continuous-basis coefficient a (None for the other bases); a continuous
    operator at a = 0.5 or 1 is resolved to the symmetric or
    positive-anchored basis (``resolve``), so it runs that basis's arithmetic.
    """
    basis: str
    content: float
    competition: float
    anchor: Optional[float] = None

    @classmethod
    def resolve(cls, basis: str, anchor: float, content: float, competition: float) -> "ReferenceOperator":
        try:
            basis, anchor = ops.resolve_basis(basis, anchor)
        except ValueError as exc:
            raise ASAGUnsupported(str(exc)) from None
        return cls(basis, content, competition, anchor)

    @property
    def neutral(self) -> bool:
        return self.content == 1.0 and self.competition == 1.0

    @property
    def zero(self) -> bool:
        return self.content <= 0.0 and self.competition <= 0.0

    @property
    def weight(self) -> float:
        """Largest weight a strength is multiplied by (1 when neutral)."""
        return 1.0 if self.neutral else max(self.content, self.competition)

    @property
    def reads_reference_value(self) -> bool:
        """Whether the decomposed contrast reads the reference value output R.

        Positive-anchored competition ``(p - q)(T - I)`` reads the reference
        only through ``q`` (its log-sum-exp); its content term ``q (T - R)``,
        every other basis, and the undecomposed contrast read ``R``.
        """
        return not (self.basis == "positive_anchored" and self.content == 0.0)

    @property
    def value_free(self) -> bool:
        """Positive-anchored, competition-only with a non-zero competition weight."""
        return not self.reads_reference_value and self.competition != 0.0

    def describe(self) -> str:
        anchor = "" if self.anchor is None else f" anchor={self.anchor:g}"
        return f"basis={self.basis}{anchor} content={self.content:g} competition={self.competition:g}"


def _finite(value, name, lo=None, hi=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ASAGUnsupported(f"{name} must be a finite number")
    value = float(value)
    if (lo is not None and value < lo) or (hi is not None and value > hi):
        raise ASAGUnsupported(f"{name} {value:g} is outside the supported range [{lo:g}, {hi:g}]")
    return value


@dataclass(frozen=True, eq=False)
class ASAGConfig:
    """Immutable ASAG operator configuration (window and scope live in NAGSettings)."""
    reference_mode: str = "image_only"
    strength: float = 0.5
    normalization: str = "correction_l1"
    correction_limit: float = 1.0
    nag_tau: float = 2.5
    nag_alpha: float = 0.25
    text_attention_gain: float = 1.0
    execution: str = "auto"
    projection_enabled: bool = False
    orthogonal_retention: float = 1.0
    parallel_retention: float = 1.0
    expansive_retention: float = 1.0
    contractive_retention: float = 1.0
    content_strength: float = 1.0
    competition_strength: float = 1.0
    competition_basis: str = "symmetric"
    concept_strength: float = 0.0
    concept_decomposition: str = "inherit"
    concept_competition_basis: str = "symmetric"
    concept_content_strength: float = 1.0
    concept_competition_strength: float = 1.0
    # Continuous-basis coefficients a (used only with basis "continuous").
    competition_anchor: float = 0.75
    concept_competition_anchor: float = 0.75
    # Execution of eligible positive-anchored competition-only references.
    anchored_fast_path: str = "off"
    text_residual_strength: float = 0.0
    text_residual_blocks: str = "all"
    sigma_schedule: str = "constant"
    refinement_strength_scale: float = 1.0
    block_selection: str = "all"
    diagnostics: bool = False
    # Resolution compensation (appended; 0 = off): every image-query/text-key
    # logit gets beta * log(N / N_ref), N the evaluation's image-token count.
    resolution_compensation: float = 0.0
    resolution_reference: str = "planner"
    resolution_reference_tokens: int = 4096
    # Per-(block, head) partition statistics of image queries (measures in
    # every in-window evaluation, also when no correction is configured).
    resolution_diagnostics: bool = False
    # Directory for the per-evaluation records ("" logs summaries only).
    resolution_diagnostics_path: str = ""
    # Operator ramps (appended; (1, 1) = constant): (start, end) multipliers of
    # the global contrast, concept contrast, text-attention log gain and
    # resolution-compensation offset, in ``ramp_domain`` progress.
    global_ramp: tuple = NEUTRAL_RAMP
    concept_ramp: tuple = NEUTRAL_RAMP
    gain_ramp: tuple = NEUTRAL_RAMP
    compensation_ramp: tuple = NEUTRAL_RAMP
    ramp_domain: str = "pass"
    preset: str = "advanced"
    # Private snapshots of the optional CONDITIONING tensors (installation copies them again).
    reference: Optional[torch.Tensor] = field(default=None, repr=False)
    concept: Optional[torch.Tensor] = field(default=None, repr=False)
    # Bound of the global and concept contrasts (CORRECTION_BUDGETS).
    correction_budget: str = "shared"
    # Selective token guidance (krea2_semantic.TokenGuidanceConfig) or None.
    token_guidance: Optional[object] = field(default=None, repr=False)
    # Matched counterfactual references: ((input name, positive fingerprints it was derived from), ...).
    matched_sources: tuple = field(default=(), repr=False)
    # Execution policy only; never changes the mathematical operator.
    fusion_policy: str = "inherit"

    def __post_init__(self):
        set_ = lambda n, v: object.__setattr__(self, n, v)  # noqa: E731
        if self.reference_mode not in REFERENCE_MODES:
            raise ASAGUnsupported(f"reference_mode must be one of {', '.join(REFERENCE_MODES)}")
        if self.normalization not in ops.NORMALIZATIONS:
            raise ASAGUnsupported(f"normalization must be one of {', '.join(ops.NORMALIZATIONS)}")
        if self.execution not in EXECUTIONS:
            raise ASAGUnsupported(f"execution must be one of {', '.join(EXECUTIONS)}")
        if self.fusion_policy not in ops.FUSION_POLICIES:
            raise ASAGUnsupported(f"fusion_policy must be one of {', '.join(ops.FUSION_POLICIES)}")
        if self.sigma_schedule not in ops.SIGMA_SCHEDULES:
            raise ASAGUnsupported(f"sigma_schedule must be one of {', '.join(ops.SIGMA_SCHEDULES)}")
        if self.preset not in PRESETS:
            raise ASAGUnsupported(f"preset must be one of {', '.join(PRESETS)}")
        for name in ("competition_basis", "concept_competition_basis"):
            if getattr(self, name) not in COMPETITION_BASES:
                raise ASAGUnsupported(f"{name} must be one of {', '.join(COMPETITION_BASES)}")
        if self.anchored_fast_path not in ANCHORED_FAST_PATHS:
            raise ASAGUnsupported(f"anchored_fast_path must be one of {', '.join(ANCHORED_FAST_PATHS)}")
        if self.concept_decomposition not in CONCEPT_DECOMPOSITIONS:
            raise ASAGUnsupported(f"concept_decomposition must be one of {', '.join(CONCEPT_DECOMPOSITIONS)}")
        if self.resolution_reference not in RESOLUTION_REFERENCES:
            raise ASAGUnsupported(f"resolution_reference must be one of {', '.join(RESOLUTION_REFERENCES)}")
        tokens = self.resolution_reference_tokens
        if (isinstance(tokens, bool) or not isinstance(tokens, int)
                or not RESOLUTION_REFERENCE_TOKENS[0] <= tokens <= RESOLUTION_REFERENCE_TOKENS[1]):
            raise ASAGUnsupported(
                f"resolution_reference_tokens must be an integer in [{RESOLUTION_REFERENCE_TOKENS[0]}, "
                f"{RESOLUTION_REFERENCE_TOKENS[1]}]")
        if not isinstance(self.resolution_diagnostics_path, str):
            raise ASAGUnsupported("resolution_diagnostics_path must be a string")
        for name in ("projection_enabled", "diagnostics", "resolution_diagnostics"):
            if type(getattr(self, name)) is not bool:
                raise ASAGUnsupported(f"{name} must be a boolean")
        for name, (lo, hi) in RANGES.items():
            set_(name, _finite(getattr(self, name), name, lo, hi))
        if not isinstance(self.matched_sources, tuple) or any(
                not (isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str)
                     and isinstance(item[1], tuple) and item[1]) for item in self.matched_sources):
            raise ASAGUnsupported("matched_sources must be ((input name, positive fingerprints), ...)")
        if self.correction_budget not in CORRECTION_BUDGETS:
            raise ASAGUnsupported(f"correction_budget must be one of {', '.join(CORRECTION_BUDGETS)}")
        token = self.token_guidance
        if token is not None and not isinstance(token, semantic.TokenGuidanceConfig):
            raise ASAGUnsupported("token_guidance must be a krea2_semantic.TokenGuidanceConfig")
        if token is not None and not token.identity and self.execution in ("backend", "backend_key_bias"):
            raise ASAGUnsupported(
                "token guidance needs partition statistics of the positive text keys: use execution=partitioned, "
                "partitioned_int8 or auto")
        if (token is not None and not token.identity and token.budget == "shared_with_asag"
                and self.independent_budget):
            raise ASAGUnsupported(
                "token guidance budget=shared_with_asag joins the ASAG correction before its bound, but "
                "correction_budget=independent bounds the global and concept contrasts separately: use token "
                "budget=independent or correction_budget=shared")
        if self.independent_budget and self.execution in ("backend", "backend_key_bias"):
            raise ASAGUnsupported(
                "correction_budget=independent bounds the global and concept contrasts separately in the "
                "partitioned path: use execution=partitioned, partitioned_int8 or auto")
        if self.ramp_domain not in RAMP_DOMAINS:
            raise ASAGUnsupported(f"ramp_domain must be one of {', '.join(RAMP_DOMAINS)}")
        for kind in RAMP_OPERATORS:
            name = f"{kind}_ramp"
            ramp = getattr(self, name)
            if not isinstance(ramp, (tuple, list)) or len(ramp) != 2:
                raise ASAGUnsupported(f"{name} must be a (start, end) pair")
            set_(name, tuple(_finite(v, f"{name} {edge}", *RAMP_RANGE) for v, edge in zip(ramp, ("start", "end"))))
        try:
            ops.parse_block_spec(self.block_selection)
            ops.parse_block_spec(self.text_residual_blocks)
        except ValueError as exc:
            raise ASAGUnsupported(str(exc)) from None
        if self.reference_mode == "provided_conditioning" and self.strength > 0.0 and self.reference is None:
            raise ASAGUnsupported(
                "reference_mode=provided_conditioning needs the reference_conditioning input "
                "(for example an encoded empty or concept-omitted prompt)"
            )
        if self.concept_strength > 0.0 and self.concept is None:
            raise ASAGUnsupported("concept_strength > 0 needs the concept_conditioning input")
        if self.execution == "backend" and self.compensates:
            raise ASAGUnsupported(
                "resolution_compensation > 0 needs execution=partitioned, partitioned_int8, backend_key_bias or "
                "auto (it is a text-key logit offset)")
        if self.resolution_diagnostics and self.execution in ("backend", "backend_key_bias"):
            raise ASAGUnsupported(
                "resolution_diagnostics needs partition statistics: use execution=partitioned, partitioned_int8 "
                "or auto")
        if self.execution == "backend" and self.rebalances:
            raise ASAGUnsupported(
                "text_attention_gain != 1 needs execution=partitioned, partitioned_int8, backend_key_bias or auto (exact "
                "rebalancing needs partition statistics or an additive text-key bias)"
            )
        # Global weights are rejected only where an enabled global contrast can
        # never consume them: image_only with strength > 0 and no concept
        # contrast that inherits them. With strength 0 the global contrast is
        # disabled and its weights are dormant (no stream, no partitions).
        if (self.decomposes and self.uses_image_only
                and not (self.uses_concept and self.concept_inherits)):
            raise ASAGUnsupported(
                "content_strength/competition_strength other than 1 decompose a text-bearing reference "
                "contrast; use zero_conditioning or provided_conditioning, concept_strength > 0 with "
                "concept_decomposition=inherit, or strength 0 to disable the global contrast (image_only has "
                "no reference text to decompose)"
            )
        if self.decomposition_active and self.execution in ("backend", "backend_key_bias"):
            names = ("content_strength/competition_strength" if self.global_decomposition_active else
                     "concept content/competition weights")
            raise ASAGUnsupported(
                f"{names} other than 1 need partition statistics: use execution=partitioned, "
                "partitioned_int8 or auto"
            )
        if self.anchored_fast_path in ("required", "lse_only", "arithmetic_only"):
            if self.diagnostics:
                raise ASAGUnsupported(
                    f"anchored_fast_path={self.anchored_fast_path} needs diagnostics off: diagnostics read the "
                    "reference value output (use auto, which keeps the full path with diagnostics, or off)")
            if not self.fast_path_references:
                raise ASAGUnsupported(
                    f"anchored_fast_path={self.anchored_fast_path} needs an active text reference whose operator "
                    "is positive-anchored competition only (content weight 0, competition weight > 0; "
                    "competition_basis positive_anchored, or continuous with anchor 1)")

    # -- derived -------------------------------------------------------------
    @property
    def log_gain(self) -> float:
        return math.log(self.text_attention_gain)

    @property
    def ramped(self) -> bool:
        """Some operator ramp is not constant (its multiplier varies with progress)."""
        return any(self.ramp(kind)[0] != self.ramp(kind)[1] for kind in RAMP_OPERATORS)

    def ramp(self, kind: str) -> tuple:
        return getattr(self, f"{kind}_ramp")

    def ramp_peak(self, kind: str) -> float:
        return max(self.ramp(kind))

    def without_dormant_ramps(self, plan: "OperatorPlan") -> "ASAGConfig":
        """This configuration with the ramps of operators inactive in ``plan`` made neutral.

        A ramp of an operator that acts in no block of the stage (global or
        concept contrast, rebalancing, compensation) changes nothing; it is
        replaced by the neutral ramp so that it does not make the stage's
        operator sigma-dependent. Returns ``self`` when nothing changes.
        """
        active = {"global": any(plan.global_contrast), "concept": any(plan.concept_contrast),
                  "gain": any(plan.rebalance), "compensation": plan.compensation}
        dormant = {f"{kind}_ramp": NEUTRAL_RAMP for kind in RAMP_OPERATORS
                   if not active[kind] and self.ramp(kind)[0] != self.ramp(kind)[1]}
        return dataclasses.replace(self, **dormant) if dormant else self

    def ramp_multipliers(self, progress: Optional[float]) -> tuple:
        """(global, concept, gain, compensation) multipliers at ``progress`` u.

        ``progress`` None (constant ramps only) gives the start values, which
        equal the end values. Exactly 1.0 for neutral ramps.
        """
        out = []
        for kind in RAMP_OPERATORS:
            start, end = self.ramp(kind)
            if start == end:
                out.append(start)
            else:
                if progress is None:
                    raise ValueError("a non-constant operator ramp needs the evaluation's progress")
                out.append(end + (start - end) * progress)
        return tuple(out)

    @property
    def uses_global_text_reference(self) -> bool:
        return self.strength > 0.0 and self.reference_mode != "image_only"

    @property
    def uses_image_only(self) -> bool:
        return self.strength > 0.0 and self.reference_mode == "image_only"

    @property
    def uses_concept(self) -> bool:
        return self.concept_strength > 0.0

    @property
    def rebalances(self) -> bool:
        return self.text_attention_gain != 1.0 and self.ramp_peak("gain") > 0.0

    @property
    def compensates(self) -> bool:
        """Resolution compensation is configured (it acts where N != N_ref)."""
        return self.resolution_compensation > 0.0 and self.ramp_peak("compensation") > 0.0

    def compensation_active(self, stage: str) -> bool:
        """Whether compensation can be non-zero in ``stage``.

        With the planner reference the planner's offset is log(1) = 0 by
        construction, so the planner pass is never changed or re-routed.
        """
        if not self.compensates:
            return False
        return not (stage == "planner" and self.resolution_reference == "planner")

    def compensation_offset(self, image_tokens: int, reference_tokens: int) -> float:
        """beta * log(N / N_ref), the text-key logit offset of one evaluation."""
        if image_tokens <= 0 or reference_tokens <= 0:
            raise ASAGUnsupported("resolution compensation needs positive image-token counts")
        return self.resolution_compensation * math.log(image_tokens / reference_tokens)

    @property
    def concept_inherits(self) -> bool:
        return self.concept_decomposition == "inherit"

    @property
    def global_operator(self) -> ReferenceOperator:
        """Decomposition of a text global reference (unused by image_only)."""
        return ReferenceOperator.resolve(self.competition_basis, self.competition_anchor, self.content_strength,
                                         self.competition_strength)

    @property
    def concept_operator(self) -> ReferenceOperator:
        if self.concept_inherits:
            return self.global_operator
        return ReferenceOperator.resolve(self.concept_competition_basis, self.concept_competition_anchor,
                                         self.concept_content_strength, self.concept_competition_strength)

    @property
    def decomposes(self) -> bool:
        """Non-neutral global content/competition weights."""
        return not self.global_operator.neutral

    @property
    def has_text_contrast(self) -> bool:
        return self.uses_global_text_reference or self.uses_concept

    @property
    def _correction_survives(self) -> bool:
        """Whether a non-zero contrast can survive the bound and the projection."""
        if self.normalization == "legacy_nag" and self.nag_alpha == 0.0:
            return False
        return not self.correction_spec.annihilates

    @property
    def global_contrast(self) -> bool:
        """Whether the global contrast can be non-zero."""
        if self.strength <= 0.0 or not self._correction_survives or self.ramp_peak("global") <= 0.0:
            return False
        if self.reference_mode == "image_only":
            return True
        return not self.global_operator.zero

    @property
    def concept_contrast(self) -> bool:
        if (self.concept_strength <= 0.0 or not self._correction_survives
                or self.ramp_peak("concept") <= 0.0):
            return False
        return not self.concept_operator.zero

    @property
    def fast_path_references(self) -> tuple:
        """Active text references eligible for the anchored fast path ("global", "concept")."""
        if self.diagnostics:
            return ()
        out = []
        if (self.global_contrast and self.reference_mode != "image_only"
                and self.global_operator.value_free):
            out.append("global")
        if self.concept_contrast and self.concept_operator.value_free:
            out.append("concept")
        return tuple(out)

    @property
    def lse_only_requested(self) -> bool:
        return self.anchored_fast_path in ("auto", "required", "lse_only")

    @property
    def shared_direction_requested(self) -> bool:
        return self.anchored_fast_path in ("auto", "required", "arithmetic_only")

    @property
    def corrects(self) -> bool:
        """Whether any contrastive correction can be non-zero."""
        return self.global_contrast or self.concept_contrast

    @property
    def token_active(self) -> bool:
        """Token guidance with some group gain other than 1."""
        return self.token_guidance is not None and not self.token_guidance.identity

    @property
    def independent_budget(self) -> bool:
        """Both contrasts can act and are bounded separately."""
        return self.correction_budget == "independent" and self.global_contrast and self.concept_contrast

    @property
    def identity(self) -> bool:
        """True when ASAG cannot change any model output (for any block plan)."""
        return (not self.corrects and not self.rebalances and self.text_residual_strength == 0.0
                and not self.compensates and not self.resolution_diagnostics and not self.token_active)

    def without_operators(self) -> "ASAGConfig":
        """This configuration with every ASAG operator neutral and token guidance kept.

        Used for a pass where token guidance acts outside the ASAG stage scope:
        no contrast, rebalancing, text residual, compensation or measurement.
        """
        return dataclasses.replace(
            self, strength=0.0, concept_strength=0.0, text_attention_gain=1.0, text_residual_strength=0.0,
            resolution_compensation=0.0, resolution_diagnostics=False, anchored_fast_path="off",
            reference=None, concept=None, refinement_strength_scale=1.0, correction_budget="shared",
            matched_sources=(),
            **{f"{kind}_ramp": NEUTRAL_RAMP for kind in RAMP_OPERATORS})

    @property
    def text_global_contrast(self) -> bool:
        return self.global_contrast and self.reference_mode != "image_only"

    @property
    def global_decomposition_active(self) -> bool:
        """A text global contrast with non-neutral weights."""
        return self.text_global_contrast and not self.global_operator.neutral

    @property
    def concept_decomposition_active(self) -> bool:
        """A concept contrast with non-neutral weights (its own or inherited)."""
        return self.concept_contrast and not self.concept_operator.neutral

    @property
    def decomposition_active(self) -> bool:
        """Some text-reference contrast consumes non-neutral decomposition weights."""
        return self.global_decomposition_active or self.concept_decomposition_active

    @property
    def rebalance_needs_partitions(self) -> bool:
        return self.rebalances and self.execution != "backend_key_bias"

    @property
    def needs_partitions(self) -> bool:
        """Whether some block of a full-strength plan needs partition statistics."""
        return (self.decomposition_active or self.rebalance_needs_partitions or self.token_active
                or self.independent_budget)

    @property
    def correction_spec(self) -> ops.CorrectionSpec:
        return ops.CorrectionSpec(
            normalization=self.normalization, limit=self.correction_limit, tau=self.nag_tau,
            alpha=self.nag_alpha, project=self.projection_enabled,
            orthogonal=self.orthogonal_retention, parallel=self.parallel_retention,
            expansive=self.expansive_retention, contractive=self.contractive_retention,
            fusion_policy=self.fusion_policy,
        )

    def plan(self, blocks: int, stage: str) -> "OperatorPlan":
        """The effective operator of every block in ``stage`` (validated).

        Raises ``ASAGUnsupported`` for composed coefficients outside the
        supported numerical domain, naming the block.
        """
        try:
            correction_blocks = ops.parse_block_spec(self.block_selection, blocks)
            residual_blocks = ops.parse_block_spec(self.text_residual_blocks, blocks)
        except ValueError as exc:
            raise ASAGUnsupported(str(exc)) from None
        scale = self.stage_scale(stage)
        correction = tuple(m * scale for m in correction_blocks)
        residual = tuple(self.text_residual_strength * m * scale for m in residual_blocks)
        # Each contrast is validated with the weights it is applied with: a
        # text reference with its own (or inherited) decomposition weights; an
        # image_only global contrast keeps its direct coefficient.
        global_decomposition = self.global_operator.weight if self.reference_mode != "image_only" else 1.0
        # Operator ramps multiply each coefficient by at most their peak.
        contrasts = (("strength", self.strength, global_decomposition, self.ramp_peak("global")),
                     ("concept_strength", self.concept_strength, self.concept_operator.weight,
                      self.ramp_peak("concept")))
        gain_peak = self.ramp_peak("gain")
        for index, (weight, res) in enumerate(zip(correction, residual)):
            composed = (weight, res, abs(self.log_gain) * weight * gain_peak,
                        *(value * factor * peak * weight for _, value, factor, peak in contrasts))
            if not all(math.isfinite(v) for v in composed):
                raise ASAGUnsupported(f"block {index}: a composed ASAG coefficient is not finite")
            for name, value, factor, peak in contrasts:
                if value * factor * peak * weight > MAX_EFFECTIVE_STRENGTH:
                    raise ASAGUnsupported(
                        f"{name} {value:g} x block {index} multiplier {correction_blocks[index]:g} x stage "
                        f"multiplier {scale:g}" + (f" x decomposition weight {factor:g}"
                                                    if factor != 1.0 else "")
                        + (f" x ramp peak {peak:g}" if peak != 1.0 else "")
                        + f" exceeds the supported effective strength {MAX_EFFECTIVE_STRENGTH:g}"
                    )
            if self.rebalances and abs(self.log_gain) * weight * gain_peak > MAX_LOG_ODDS_OFFSET:
                raise ASAGUnsupported(
                    f"text_attention_gain {self.text_attention_gain:g} x block {index} multiplier "
                    f"{correction_blocks[index]:g} x stage multiplier {scale:g} x gain ramp peak {gain_peak:g} "
                    f"gives a log-odds offset beyond "
                    f"+/-{MAX_LOG_ODDS_OFFSET:g}"
                )
            if res > MAX_TEXT_RESIDUAL:
                raise ASAGUnsupported(
                    f"text_residual_strength {self.text_residual_strength:g} x text_residual_blocks block {index} "
                    f"multiplier {residual_blocks[index]:g} x stage multiplier {scale:g} exceeds "
                    f"{MAX_TEXT_RESIDUAL:g}"
                )
        active = tuple(w > 0.0 for w in correction)
        token = token_groups = ()
        if self.token_active:
            tg = self.token_guidance
            token_groups = tg.group_block_multipliers(blocks)
            for index, multipliers in enumerate(token_groups):
                for (name, _, value), multiplier in zip(tg.active_groups, multipliers):
                    if tg.signed_coefficients:
                        if abs(value) * multiplier > MAX_TOKEN_RESIDUAL_COEFFICIENT:
                            raise ASAGUnsupported(
                                f"token group {name!r} residual coefficient {value:g} x block {index} multiplier "
                                f"{multiplier:g} exceeds +/-{MAX_TOKEN_RESIDUAL_COEFFICIENT:g}")
                    elif abs(math.log(value)) * multiplier > MAX_LOG_ODDS_OFFSET:
                        raise ASAGUnsupported(
                            f"token group {name!r} gain {value:g} x block {index} multiplier {multiplier:g} gives a "
                            f"log-odds offset beyond +/-{MAX_LOG_ODDS_OFFSET:g}")
                    # An effective selective gain below semantic.REWRITE_MIN_EFFECTIVE_GAIN is not rejected:
                    # the runtime evaluates that block by log-space recombination (exact, no cancellation).
                # Bound the composed parameter on every shared row for all
                # possible schedule weights in [0,1]. Linear parameters sharing
                # a slot are correlated; gain-form residuals use monotone
                # coefficient bounds, which are conservative for mixed signs.
                if tg.overlap_regions:
                    peaks = tuple(tg.parameter(value) * m
                                  for (_, _, value), m in zip(tg.active_groups, multipliers))
                    gain_residual = tg.mode == "independent_residual" and not tg.signed_coefficients
                    limit = (math.expm1(MAX_LOG_ODDS_OFFSET) if gain_residual else
                             MAX_TOKEN_RESIDUAL_COEFFICIENT if tg.signed_coefficients else MAX_LOG_ODDS_OFFSET)
                    for members, _ in tg.overlap_regions:
                        if len(members) < 2:
                            continue
                        if gain_residual:
                            values = [math.expm1(peaks[k]) for k in members]
                        else:
                            by_slot = {}
                            for k in members:
                                by_slot.setdefault(tg.slot_of[k], []).append(peaks[k])
                            values = [math.fsum(items) for items in by_slot.values()]
                        if (math.fsum(max(0.0, v) for v in values) > limit
                                or math.fsum(min(0.0, v) for v in values) < -limit):
                            names = ", ".join(tg.active_groups[k][0] for k in members)
                            raise ASAGUnsupported(
                                f"overlapping token groups {names} at block {index} exceed the supported "
                                f"composed {'residual coefficient' if gain_residual or tg.signed_coefficients else 'log-odds offset'} "
                                f"bound +/-{limit:g}")
            # Per block: the largest group multiplier (> 0 where some group can act).
            token = tuple(max(m) if m else 0.0 for m in token_groups)
            if not any(m > 0.0 for m in token):
                token = token_groups = ()
        if stage == "native" and self.compensates and self.resolution_reference == "planner":
            raise ASAGUnsupported(
                "resolution_reference=planner needs the Scale-Locked sampler (native sampling has no planner); "
                "use resolution_reference=fixed_tokens")
        return OperatorPlan(
            stage=stage, stage_scale=scale, correction=correction, residual=residual,
            global_contrast=tuple(a and self.global_contrast for a in active),
            concept_contrast=tuple(a and self.concept_contrast for a in active),
            rebalance=tuple(a and self.rebalances for a in active),
            text_reference=self.reference_mode != "image_only",
            global_operator=self.global_operator if self.global_decomposition_active else None,
            concept_operator=self.concept_operator if self.concept_decomposition_active else None,
            partition_rebalance=self.rebalance_needs_partitions,
            compensation=self.compensation_active(stage),
            measures=self.resolution_diagnostics,
            partition_compensation=self.execution != "backend_key_bias",
            token=token,
            token_groups=token_groups,
            independent_budget=self.independent_budget,
        )

    def stage_scale(self, stage: str) -> float:
        return self.refinement_strength_scale if stage == "highres" else 1.0

    def describe(self) -> str:
        parts = [f"preset={self.preset}", f"reference_mode={self.reference_mode}",
                 f"strength={self.strength:g}", f"normalization={self.normalization}"]
        if self.normalization in ("correction_l1", "correction_l2"):
            parts.append(f"correction_limit={self.correction_limit:g}")
        if self.normalization == "legacy_nag":
            parts.append(f"nag_tau={self.nag_tau:g} nag_alpha={self.nag_alpha:g}")
        parts.append(f"text_attention_gain={self.text_attention_gain:g}")
        if self.projection_enabled:
            parts.append(f"projection(orthogonal={self.orthogonal_retention!r}, parallel={self.parallel_retention!r}, "
                         f"expansive={self.expansive_retention!r}, contractive={self.contractive_retention!r})")
        if self.decomposes or self.competition_basis != "symmetric":
            parts.append(f"content_strength={self.content_strength:g} competition_strength={self.competition_strength:g}"
                         f" competition_basis={self.competition_basis}"
                         + (f" competition_anchor={self.competition_anchor:g}"
                            if self.competition_basis == "continuous" else ""))
        if self.concept_strength:
            parts.append(f"concept_strength={self.concept_strength:g}")
            if not self.concept_inherits:
                parts.append(f"concept_decomposition=independent "
                             f"concept_competition_basis={self.concept_competition_basis} "
                             + (f"concept_competition_anchor={self.concept_competition_anchor:g} "
                                if self.concept_competition_basis == "continuous" else "")
                             + f"concept_content_strength={self.concept_content_strength:g} "
                             f"concept_competition_strength={self.concept_competition_strength:g}")
        if self.text_residual_strength:
            parts.append(f"text_residual_strength={self.text_residual_strength:g} "
                         f"text_residual_blocks={self.text_residual_blocks}")
        parts.append(f"sigma_schedule={self.sigma_schedule} blocks={self.block_selection} "
                     f"refinement_strength_scale={self.refinement_strength_scale:g} execution={self.execution}")
        parts.append(f"fusion_policy={self.fusion_policy} "
                     f"fusion_requested={ops.resolve_fusion_policy(self.fusion_policy)}")
        if self.anchored_fast_path != "off":
            parts.append(f"anchored_fast_path={self.anchored_fast_path}")
        if self.compensates:
            reference = ("planner" if self.resolution_reference == "planner"
                         else f"fixed_tokens({self.resolution_reference_tokens})")
            parts.append(f"resolution_compensation={self.resolution_compensation:g} "
                         f"resolution_reference={reference}")
        if self.resolution_diagnostics:
            parts.append("resolution_diagnostics=on")
        if self.correction_budget != "shared":
            parts.append(f"correction_budget={self.correction_budget}")
        if self.token_guidance is not None:
            parts.append(self.token_guidance.describe())
        ramps = [f"{kind}={self.ramp(kind)[0]:g}->{self.ramp(kind)[1]:g}" for kind in RAMP_OPERATORS
                 if self.ramp(kind) != NEUTRAL_RAMP]
        if ramps:
            parts.append(f"ramps({self.ramp_domain}: " + " ".join(ramps) + ")")
        return "ASAG " + " ".join(parts)


@dataclass(frozen=True)
class OperatorPlan:
    """Resolved per-block operator of one stage.

    ``correction[b]`` is the block multiplier times the stage multiplier (the
    sigma-schedule weight is applied per evaluation); ``residual[b]`` the
    text-residual coefficient before the sigma weight. ``*_contrast[b]`` and
    ``rebalance[b]`` state whether block ``b`` can change the image rows.
    """
    stage: str
    stage_scale: float
    correction: tuple
    residual: tuple
    global_contrast: tuple
    concept_contrast: tuple
    rebalance: tuple
    text_reference: bool
    # Decomposition of each text-reference contrast, or None for the
    # undecomposed contrast (neutral weights, or no such text contrast).
    global_operator: Optional[ReferenceOperator]
    concept_operator: Optional[ReferenceOperator]
    partition_rebalance: bool    # rebalancing through partitions (not a backend key bias)
    # Resolution compensation can act in this stage (every guided block; its
    # offset is resolved per evaluation from the image-token count).
    compensation: bool = False
    # resolution_diagnostics: in-window evaluations run partitioned to measure.
    measures: bool = False
    partition_compensation: bool = True  # compensation through partitions (not a backend key bias)
    # Token guidance: per block the largest group block multiplier (empty: no token guidance in this stage)
    # and, per block, the multiplier of each active group (TokenGuidanceConfig.active_groups order).
    token: tuple = ()
    token_groups: tuple = ()
    # The global and concept contrasts are bounded separately (correction_budget=independent).
    independent_budget: bool = False

    @property
    def token_active(self) -> bool:
        return any(m > 0.0 for m in self.token)

    @property
    def blocks(self) -> int:
        return len(self.correction)

    @property
    def identity(self) -> bool:
        """No block of this stage can change any model output."""
        return not (self.operates or self.compensation or self.measures or self.token_active)

    @property
    def operates(self) -> bool:
        """Some block has an operator other than resolution compensation and measurement."""
        return (any(self.global_contrast) or any(self.concept_contrast) or any(self.rebalance)
                or any(r > 0.0 for r in self.residual))

    @property
    def needs_global_text(self) -> bool:
        return self.text_reference and any(self.global_contrast)

    @property
    def needs_image_only(self) -> bool:
        return not self.text_reference and any(self.global_contrast)

    @property
    def needs_concept(self) -> bool:
        return any(self.concept_contrast)

    @property
    def decomposition(self) -> bool:
        """Some text-reference contrast is decomposed."""
        return self.global_operator is not None or self.concept_operator is not None

    def operator(self, kind: str) -> Optional[ReferenceOperator]:
        """Decomposition of the ``"global"`` or ``"concept"`` contrast, or None (undecomposed)."""
        return self.global_operator if kind == "global" else self.concept_operator

    @property
    def needs_partitions(self) -> bool:
        """Some block of this stage consumes partition statistics.

        Only active consumers count: rebalanced blocks (unless rebalanced
        through a backend key bias), and blocks whose text-reference contrast
        is decomposed, per reference. Dormant settings never require
        partitions.
        """
        if self.partition_rebalance and any(self.rebalance):
            return True
        if self.measures or (self.compensation and self.partition_compensation) or self.token_active:
            return True
        if self.independent_budget and any(self.global_contrast) and any(self.concept_contrast):
            return True
        if self.global_operator is not None and self.text_reference and any(self.global_contrast):
            return True
        return self.concept_operator is not None and any(self.concept_contrast)

    @property
    def changes_image_rows(self) -> bool:
        """Some block of this stage corrects or rebalances image rows."""
        return (any(self.global_contrast) or any(self.concept_contrast) or any(self.rebalance)
                or self.compensation or self.measures or self.token_active)

    def corrects(self, block: int) -> bool:
        return self.global_contrast[block] or self.concept_contrast[block]


def conditioning_tensor(conditioning, name: str) -> Optional[torch.Tensor]:
    """The text tensor of a one-entry plain CONDITIONING, or None when absent."""
    if conditioning is None:
        return None
    if not isinstance(conditioning, (list, tuple)) or len(conditioning) != 1:
        raise ASAGUnsupported(f"{name} must be exactly one plain text-encoded conditioning entry")
    entry = conditioning[0]
    if not isinstance(entry, (list, tuple)) or len(entry) != 2 or not isinstance(entry[1], dict):
        raise ASAGUnsupported(f"{name} entry is malformed")
    tensor, options = entry
    # Semantic provenance of a Krea 2 Semantic Text Encode output is metadata only.
    unknown = sorted(str(k) for k in options if k not in ("pooled_output", "attention_mask",
                                                          semantic.METADATA_KEY, semantic.COUNTERFACTUAL_KEY))
    if unknown:
        raise ASAGUnsupported(f"{name} cannot carry {', '.join(unknown)}; connect a plain text-encoded prompt")
    if not torch.is_tensor(tensor) or tensor.ndim != 3 or tensor.shape[1] < 1 or not tensor.is_floating_point():
        raise ASAGUnsupported(f"{name} must be a (batch, tokens, features) Krea 2 text conditioning")
    return tensor.detach().clone()


def conditioning_sources(conditioning, name: str) -> Optional[tuple]:
    """(name, positive fingerprints) of a conditioning that advertises a matched counterfactual, else None.

    The advertised record is verified against the entry's own tensor; ordinary conditioning
    (no record) is accepted unchanged.
    """
    if conditioning is None:
        return None
    tensor, options = conditioning[0]
    try:
        provenance = semantic.counterfactual_provenance(options)
        if provenance is None:
            return None
        semantic.verify_counterfactual(tensor, provenance, name)
    except semantic.SemanticUnsupported as exc:
        raise ASAGUnsupported(f"{name}: {exc}") from None
    return (name, tuple(provenance["source_fingerprints"]))


def build_config(preset: str, **widgets) -> ASAGConfig:
    """Resolve a preset and widget values into an explicit configuration.

    The preset fixes the fields in ``PRESET_FIELDS[preset]``; all others come
    from ``widgets``. The resolved configuration is fully explicit and is
    logged by the sampler.
    """
    if preset not in PRESETS:
        raise ASAGUnsupported(f"preset must be one of {', '.join(PRESETS)}")
    values = dict(widgets)
    reference_in = values.pop("reference_conditioning", None)
    concept_in = values.pop("concept_conditioning", None)
    reference = conditioning_tensor(reference_in, "reference_conditioning")
    concept = conditioning_tensor(concept_in, "concept_conditioning")
    sources = tuple(item for item in (conditioning_sources(reference_in, "reference_conditioning"),
                                      conditioning_sources(concept_in, "concept_conditioning"))
                    if item is not None)
    if not values.pop("text_residual_enabled", True):
        values["text_residual_strength"] = 0.0
    values.update(PRESET_FIELDS[preset])
    if preset == "projected_semantic" and values.get("reference_mode") == "provided_conditioning":
        raise ASAGUnsupported("projected_semantic uses image_only or zero_conditioning references")
    if preset == "matched_prompt" and reference is None and values.get("strength", 0.5) > 0.0:
        raise ASAGUnsupported(
            "matched_prompt contrasts the positive prompt with the reference_conditioning input; connect an "
            "encoded prompt that keeps the context and removes or replaces the targeted attribute"
        )
    return ASAGConfig(preset=preset, reference=reference, concept=concept, matched_sources=sources, **values)


def with_window(config: ASAGConfig, **changes) -> ASAGConfig:
    return replace(config, **changes)
