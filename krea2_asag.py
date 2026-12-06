"""Adaptive Semantic Attention Guidance (ASAG) configuration for Krea 2.

ASAG generalizes the Scale-Locked Krea 2 NAG runtime (``krea2_nag``). The
runtime, its stage/sigma window, installation, ModeExplorer and Spectrum
contracts are shared; this module only defines and validates the ASAG
operator configuration and its presets. See ``docs/krea2-asag.md``.

Operator, per guided block and image token (features = all heads)::

    B      = baseline attention: native joint attention, or its exact
             text-odds rebalancing when text_attention_gain != 1
    R_g    = global reference attention (zero / provided conditioning text,
             or image-only attention), same image Q/K/V
    R_c    = concept reference attention (optional conditioning)
    C      = w * (strength * (B - R_g) + concept_strength * (B - R_c))
    C      = orthogonal * C_perp + parallel * C_par   (optional, relative to B)
    out    = B + bound(C)                              (normalization)

``w`` is the product of the block multiplier, the sigma-schedule weight and
the stage multiplier. ASAG is a Krea 2-specific adaptation; see the
documentation for the published methods it draws on.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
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

REFERENCE_MODES = ("zero_conditioning", "image_only", "provided_conditioning")
EXECUTIONS = ("auto", "backend", "partitioned")
PRESETS = ("legacy_nag", "direct_semantic", "semantic_rebalance", "projected_semantic", "advanced")

# Fields each preset fixes. Every other field comes from the node widgets.
PRESET_FIELDS = {
    "legacy_nag": dict(reference_mode="zero_conditioning", normalization="legacy_nag",
                       text_attention_gain=1.0, execution="backend", projection_enabled=False,
                       concept_strength=0.0, text_residual_strength=0.0, sigma_schedule="constant",
                       block_selection="all", refinement_strength_scale=1.0),
    "direct_semantic": dict(reference_mode="image_only", normalization="correction_l1",
                            text_attention_gain=1.0, projection_enabled=False, concept_strength=0.0,
                            text_residual_strength=0.0),
    "semantic_rebalance": dict(reference_mode="image_only", normalization="correction_l1",
                               text_attention_gain=1.5, execution="partitioned", projection_enabled=False,
                               concept_strength=0.0, text_residual_strength=0.0),
    "projected_semantic": dict(normalization="correction_l1", text_attention_gain=1.0,
                               projection_enabled=True, concept_strength=0.0, text_residual_strength=0.0),
    "advanced": {},
}


class ASAGUnsupported(ValueError):
    """A configuration ASAG cannot execute correctly."""


def _finite(value, name, lo=None, hi=None, lo_open=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ASAGUnsupported(f"{name} must be a finite number")
    value = float(value)
    if lo is not None and (value <= lo if lo_open else value < lo):
        raise ASAGUnsupported(f"{name} must be {'>' if lo_open else '>='} {lo:g}")
    if hi is not None and value > hi:
        raise ASAGUnsupported(f"{name} must be <= {hi:g}")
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
    concept_strength: float = 0.0
    text_residual_strength: float = 0.0
    text_residual_blocks: str = "all"
    sigma_schedule: str = "constant"
    refinement_strength_scale: float = 1.0
    block_selection: str = "all"
    diagnostics: bool = False
    preset: str = "advanced"
    # Private snapshots of the optional CONDITIONING tensors (installation copies them again).
    reference: Optional[torch.Tensor] = field(default=None, repr=False)
    concept: Optional[torch.Tensor] = field(default=None, repr=False)

    def __post_init__(self):
        set_ = lambda n, v: object.__setattr__(self, n, v)  # noqa: E731
        if self.reference_mode not in REFERENCE_MODES:
            raise ASAGUnsupported(f"reference_mode must be one of {', '.join(REFERENCE_MODES)}")
        if self.normalization not in ops.NORMALIZATIONS:
            raise ASAGUnsupported(f"normalization must be one of {', '.join(ops.NORMALIZATIONS)}")
        if self.execution not in EXECUTIONS:
            raise ASAGUnsupported(f"execution must be one of {', '.join(EXECUTIONS)}")
        if self.sigma_schedule not in ops.SIGMA_SCHEDULES:
            raise ASAGUnsupported(f"sigma_schedule must be one of {', '.join(ops.SIGMA_SCHEDULES)}")
        if self.preset not in PRESETS:
            raise ASAGUnsupported(f"preset must be one of {', '.join(PRESETS)}")
        for name in ("projection_enabled", "diagnostics"):
            if type(getattr(self, name)) is not bool:
                raise ASAGUnsupported(f"{name} must be a boolean")
        set_("strength", _finite(self.strength, "strength", 0.0))
        set_("correction_limit", _finite(self.correction_limit, "correction_limit", 0.0, lo_open=True))
        set_("nag_tau", _finite(self.nag_tau, "nag_tau", 1.0))
        set_("nag_alpha", _finite(self.nag_alpha, "nag_alpha", 0.0, 1.0))
        set_("text_attention_gain", _finite(self.text_attention_gain, "text_attention_gain", 0.0, lo_open=True))
        set_("orthogonal_retention", _finite(self.orthogonal_retention, "orthogonal_retention", 0.0))
        set_("parallel_retention", _finite(self.parallel_retention, "parallel_retention", 0.0))
        set_("concept_strength", _finite(self.concept_strength, "concept_strength", 0.0))
        set_("text_residual_strength", _finite(self.text_residual_strength, "text_residual_strength", 0.0, 1.0))
        set_("refinement_strength_scale", _finite(self.refinement_strength_scale, "refinement_strength_scale", 0.0))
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

    # -- derived -------------------------------------------------------------
    @property
    def log_gain(self) -> float:
        return math.log(self.text_attention_gain)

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
        return self.text_attention_gain != 1.0

    @property
    def corrects(self) -> bool:
        """Whether any contrastive correction can be non-zero."""
        if self.normalization == "legacy_nag" and self.nag_alpha == 0.0:
            return False
        return self.strength > 0.0 or self.concept_strength > 0.0

    @property
    def identity(self) -> bool:
        """True when ASAG cannot change any model output."""
        return not self.corrects and not self.rebalances and self.text_residual_strength == 0.0

    @property
    def needs_partitions(self) -> bool:
        return self.rebalances

    @property
    def correction_spec(self) -> ops.CorrectionSpec:
        return ops.CorrectionSpec(
            normalization=self.normalization, limit=self.correction_limit, tau=self.nag_tau,
            alpha=self.nag_alpha, project=self.projection_enabled,
            orthogonal=self.orthogonal_retention, parallel=self.parallel_retention,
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
            parts.append(f"projection(orthogonal={self.orthogonal_retention:g}, parallel={self.parallel_retention:g})")
        if self.concept_strength:
            parts.append(f"concept_strength={self.concept_strength:g}")
        if self.text_residual_strength:
            parts.append(f"text_residual_strength={self.text_residual_strength:g} "
                         f"text_residual_blocks={self.text_residual_blocks}")
        parts.append(f"sigma_schedule={self.sigma_schedule} blocks={self.block_selection} "
                     f"refinement_strength_scale={self.refinement_strength_scale:g} execution={self.execution}")
        return "ASAG " + " ".join(parts)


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
    unknown = sorted(str(k) for k in options if k not in ("pooled_output", "attention_mask"))
    if unknown:
        raise ASAGUnsupported(f"{name} cannot carry {', '.join(unknown)}; connect a plain text-encoded prompt")
    if not torch.is_tensor(tensor) or tensor.ndim != 3 or tensor.shape[1] < 1 or not tensor.is_floating_point():
        raise ASAGUnsupported(f"{name} must be a (batch, tokens, features) Krea 2 text conditioning")
    return tensor.detach().clone()


def build_config(preset: str, **widgets) -> ASAGConfig:
    """Resolve a preset and widget values into an explicit configuration.

    The preset fixes the fields in ``PRESET_FIELDS[preset]``; all others come
    from ``widgets``. The resolved configuration is fully explicit and is
    logged by the sampler.
    """
    if preset not in PRESETS:
        raise ASAGUnsupported(f"preset must be one of {', '.join(PRESETS)}")
    values = dict(widgets)
    reference = conditioning_tensor(values.pop("reference_conditioning", None), "reference_conditioning")
    concept = conditioning_tensor(values.pop("concept_conditioning", None), "concept_conditioning")
    if not values.pop("text_residual_enabled", True):
        values["text_residual_strength"] = 0.0
    values.update(PRESET_FIELDS[preset])
    if preset == "projected_semantic" and values.get("reference_mode") == "provided_conditioning":
        raise ASAGUnsupported("projected_semantic uses image_only or zero_conditioning references")
    return ASAGConfig(preset=preset, reference=reference, concept=concept, **values)


def with_window(config: ASAGConfig, **changes) -> ASAGConfig:
    return replace(config, **changes)
