"""ComfyUI nodes for Krea 2 Adaptive Semantic Attention Guidance (ASAG).

``Krea 2 ASAG Settings`` produces a ``KREA2_ASAG`` configuration. Connect it
to the optional ``asag`` input of ``Krea 2 Turbo Flow-Aligned Regenerate``
(stage-aware: planner and high-resolution passes) or to ``Krea 2 ASAG Apply
(Native Sampling)`` for stock samplers. Both use the same runtime as the
sampler's legacy NAG widgets (``krea2_nag``).
"""
from __future__ import annotations

from dataclasses import replace
import logging

import comfy.patcher_extension

from . import krea2_asag, krea2_nag, krea2_resolution_probe, krea2_response_probe, semantic_nodes
from . import krea2_guidance_ops as ops

logger = logging.getLogger(__name__)

ASAG_TYPE = "KREA2_ASAG"
_NATIVE_WRAPPER_KEY = "slrd_krea2_asag_native"


class Krea2ASAGSettings:
    """Explicit ASAG configuration; presets resolve to documented parameter values."""

    CATEGORY = "sampling/scale_locked"
    RETURN_TYPES = (ASAG_TYPE,)
    RETURN_NAMES = ("asag",)
    FUNCTION = "build"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "preset": (list(krea2_asag.PRESETS), {"default": "direct_semantic",
                    "tooltip": "Fixes the operator structure; every field a preset does not fix comes from the "
                               "widgets below. legacy_nag: zero_conditioning reference, legacy_nag normalization "
                               "(strength = NAG phi, nag_tau, nag_alpha), backend execution, constant schedule, all "
                               "blocks: identical to the sampler's NAG widgets with a ConditioningZeroOut negative. "
                               "direct_semantic: image_only reference, correction_l1, no rebalancing, projection, "
                               "concept or text residual. semantic_rebalance: direct_semantic plus "
                               "text_attention_gain 1.5 (partitioned execution). projected_semantic: correction_l1 "
                               "with projection on (reference_mode zero_conditioning or image_only, retentions from "
                               "the widgets). matched_prompt: provided_conditioning reference (connect a prompt that "
                               "keeps the context and removes or replaces the targeted attribute), correction_l1, no "
                               "rebalancing, projection, concept or text residual. advanced: every widget applies."}),
                "enabled": ("BOOLEAN", {"default": True,
                    "tooltip": "Off outputs a disabled configuration: the sampler runs without ASAG."}),
                "strength": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 30.0, "step": 0.05, "round": 0.01,
                    "tooltip": "Global contrast strength lambda: correction = lambda * (A - A_ref) before the "
                               "bound. With legacy_nag normalization this is NAG's phi."}),
                "reference_mode": (list(krea2_asag.REFERENCE_MODES), {"default": "image_only",
                    "tooltip": "Global reference attention. image_only: the same image queries attend to image "
                               "keys/values only, so A - A_ref is the text contribution p * (T - I). "
                               "zero_conditioning: an internally zeroed copy of the positive prompt (exactly "
                               "ConditioningZeroOut), processed as its own text stream through every block. "
                               "provided_conditioning: the reference_conditioning input (e.g. an encoded empty or "
                               "concept-omitted prompt)."}),
                "normalization": (list(ops.NORMALIZATIONS), {"default": "correction_l1",
                    "tooltip": "correction_l1 / correction_l2: out = A + r * C, r = min(1, correction_limit * "
                               "||A|| / ||C||) per image token over all heads; A keeps coefficient 1. legacy_nag: "
                               "NAG's bound of the whole guided vector (nag_tau, nag_alpha). none: unbounded "
                               "A + C (can be unstable at high strength)."}),
                "correction_limit": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 10.0, "step": 0.01, "round": 0.001,
                    "tooltip": "Maximum norm of the injected correction relative to the native attention norm of "
                               "the same token (correction_l1/l2 only). Independent of strength: strength sets the "
                               "correction, this clips it."}),
                "nag_tau": ("FLOAT", {"default": 2.5, "min": 1.0, "max": 10.0, "step": 0.05, "round": 0.01,
                    "tooltip": "legacy_nag normalization only: bound of ||A + C||_1 / ||A||_1."}),
                "nag_alpha": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.01, "round": 0.001,
                    "tooltip": "legacy_nag normalization only: blend toward the normalized guided attention."}),
                "text_attention_gain": ("FLOAT", {"default": 1.0, "min": 0.05, "max": 20.0, "step": 0.05, "round": 0.01,
                    "tooltip": "Multiplies the odds of an image query attending to text: adds log(gain) to every "
                               "image-to-text logit, p' = g p / (1 - p + g p). 1 is native. Needs partitioned "
                               "execution (exact, PyTorch kernels; or partitioned_int8) or backend_key_bias (Comfy Kitchen INT8). "
                               "Applies to the positive context and to text references."}),
                "execution": (list(krea2_asag.EXECUTIONS), {"default": "auto",
                    "tooltip": "backend: every attention context through each block's own attention route "
                               "(override, per-block preference or global function), as legacy NAG; image_only "
                               "costs one extra image attention per guided block. partitioned: image rows from "
                               "exact key partitions with log-sum-exp statistics (PyTorch fused kernels, qualified "
                               "at first use); needed for text_attention_gain and content/competition weights. "
                               "backend_key_bias: text_attention_gain through the block's route as an additive "
                               "text-key bias (Comfy Kitchen INT8 only; not bitwise equal to partitioned). auto: "
                               "keeps the selected route (backend) unless the operator needs partition statistics "
                               "or every block uses dense PyTorch attention; it never selects partitioned_int8. "
                               "partitioned_int8: partitioned, but the image-key partition (the only one whose "
                               "cost grows with the square of the image size) uses Comfy Kitchen INT8 attention "
                               "with log-sum-exp output; text-key partitions stay exact. Needs a Comfy Kitchen "
                               "build with int8_attention(return_lse=True) on a CUDA GPU, qualified at first use; "
                               "quantization error, not bitwise equal to partitioned. partitioned_spark (experimental): "
                               "with a Spark-Attn selector and a compatible Comfy Kitchen CUDA build, use grouped "
                               "Spark for eligible image-key partitions; otherwise use partitioned_int8."}),
                "projection_enabled": ("BOOLEAN", {"default": False,
                    "tooltip": "Split the correction into components parallel and orthogonal to the native "
                               "attention vector of each token before the bound."}),
                "orthogonal_retention": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.05, "round": 0.01,
                    "tooltip": "Multiplier of the orthogonal component (projection only)."}),
                "parallel_retention": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.05, "round": 0.01,
                    "tooltip": "Multiplier of the parallel component (projection only). All retentions 1: the "
                               "projection has no effect."}),
                "concept_strength": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 30.0, "step": 0.05, "round": 0.01,
                    "tooltip": "Strength of A - A_concept, where A_concept uses concept_conditioning (e.g. the "
                               "prompt with the emphasized attribute omitted). 0 costs nothing; > 0 needs "
                               "concept_conditioning connected (otherwise an error)."}),
                "text_residual_enabled": ("BOOLEAN", {"default": False,
                    "tooltip": "Scale each selected block's attention residual update of the positive text "
                               "tokens by (1 + text_residual_strength)."}),
                "text_residual_strength": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01, "round": 0.001,
                    "tooltip": "Text residual amplification (0 to 1); multiplied by the sigma and stage weights."}),
                "text_residual_blocks": ("STRING", {"default": "all",
                    "tooltip": "Blocks for text residual guidance (same syntax as block_selection)."}),
                "sigma_start": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "round": 0.001,
                    "tooltip": "Largest evaluated denoiser sigma that is guided (inclusive, compared in FP32)."}),
                "sigma_end": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01, "round": 0.001,
                    "tooltip": "Smallest evaluated denoiser sigma that is guided (inclusive, compared in FP32)."}),
                "sigma_schedule": (list(ops.SIGMA_SCHEDULES), {"default": "constant",
                    "tooltip": "Strength over the window, u = (sigma - sigma_end) / (sigma_start - sigma_end): "
                               "constant 1; linear_decay u; linear_rise 1 - u; smooth_* the smoothstep of u."}),
                "stage_scope": (list(krea2_nag.STAGE_SCOPES), {"default": "planner_only",
                    "tooltip": "Select all, planner only, all refinement, intermediate resolution only, "
                               "planner plus intermediate, or final output resolution only. "
                               "Latent-only enlargement and fully locked steps evaluate no model."}),
                "refinement_strength_scale": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.05, "round": 0.01,
                    "tooltip": "Multiplier of every ASAG strength (and log gain) in high-resolution passes."}),
                "block_selection": ("STRING", {"default": "all",
                    "tooltip": "Zero-based native blocks that receive the correction, with optional multipliers: "
                               "'all', 'early', 'middle', 'late' (depth thirds), 'N', 'N-M', e.g. "
                               "'early:1.5,19-27:0.5'. Unlisted blocks get no correction, but every reference "
                               "text stream still advances through them."}),
                "diagnostics": ("BOOLEAN", {"default": False,
                    "tooltip": "Accumulate compact on-device statistics and log them once per pass. Adds small "
                               "reductions; never adds model evaluations."}),
                "expansive_retention": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.05, "round": 0.01,
                    "tooltip": "Projection only: multiplier of the parallel component when it points along the "
                               "baseline (k = <C, B> / ||B||^2 > 0, lengthens the token's attention vector). "
                               "Composes with parallel_retention."}),
                "contractive_retention": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.05, "round": 0.01,
                    "tooltip": "Projection only: multiplier of the parallel component when it points against the "
                               "baseline (k < 0, shortens the token's attention vector). Composes with "
                               "parallel_retention."}),
                "content_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.05, "round": 0.01,
                    "tooltip": "Weight of the content part of the global text-reference contrast (what the image "
                               "reads from text at a fixed text mass; also the concept contrast with "
                               "concept_decomposition=inherit): m (T - R), m = (p + q) / 2, in the symmetric "
                               "basis; q (T - R) in the positive_anchored basis. Not 1: partitioned execution; "
                               "image_only references are not decomposed."}),
                "competition_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.05, "round": 0.01,
                    "tooltip": "Weight of the competition part of the global text-reference contrast (how much "
                               "more the image attends to text; also the concept contrast with "
                               "concept_decomposition=inherit): (p - q) ((T + R) / 2 - I) in the symmetric basis; "
                               "(p - q) (T - I) in the positive_anchored basis. Both 1: the undecomposed contrast, "
                               "exactly, in either basis."}),
            },
            "optional": {
                "reference_conditioning": ("CONDITIONING", {
                    "tooltip": "Reference prompt for reference_mode=provided_conditioning."}),
                "concept_conditioning": ("CONDITIONING", {
                    "tooltip": "Concept reference prompt for concept_strength (e.g. the prompt without the "
                               "attribute to emphasize). The positive prompt is unchanged."}),
                # Appended widgets: optional, so saved and API workflows without them keep the defaults
                # (symmetric basis, concept inherits the global operator).
                "competition_basis": (list(krea2_asag.COMPETITION_BASES), {"default": "symmetric",
                    "tooltip": "Exact decomposition of the global text-reference contrast B - B_R. symmetric: "
                               "content ((p + q) / 2) (T - R), competition (p - q) ((T + R) / 2 - I); competition "
                               "contains the reference value output R. positive_anchored (experimental): content "
                               "q (T - R), competition (p - q) (T - I); competition has no reference value term "
                               "(the reference still sets q and its text stream). continuous (experimental): "
                               "content ((1 - a) p + a q) (T - R), competition (p - q) (a T + (1 - a) R - I) with "
                               "a = competition_anchor; a = 0.5 is symmetric and a = 1 positive_anchored. Both "
                               "weights 1: identical undecomposed contrast."}),
                "concept_decomposition": (list(krea2_asag.CONCEPT_DECOMPOSITIONS), {"default": "inherit",
                    "tooltip": "inherit: the concept contrast uses competition_basis, content_strength and "
                               "competition_strength (previous behavior). independent: it uses the concept_* "
                               "basis and weights below."}),
                "concept_competition_basis": (list(krea2_asag.COMPETITION_BASES), {"default": "symmetric",
                    "tooltip": "concept_decomposition=independent only: decomposition basis of the concept "
                               "contrast (see competition_basis)."}),
                "concept_content_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.05, "round": 0.01,
                    "tooltip": "concept_decomposition=independent only: weight of the concept contrast's content "
                               "part, in concept_competition_basis. Concept weights other than (1, 1) need partitioned "
                               "execution."}),
                "concept_competition_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.05, "round": 0.01,
                    "tooltip": "concept_decomposition=independent only: weight of the concept contrast's "
                               "competition part. Both concept weights 1: the undecomposed concept contrast."}),
                "competition_anchor": ("FLOAT", {"default": 0.75, "min": 0.5, "max": 1.0, "step": 0.0001, "round": 0.00001,
                    "tooltip": "competition_basis=continuous only: the coefficient a of the competition feature "
                               "a T + (1 - a) R - I and of the content mass (1 - a) p + a q (an algebraic "
                               "coefficient, not a percentage of any visual effect). 0.5: symmetric; 1: "
                               "positive_anchored. Anchored strength u plus symmetric strength v on the same "
                               "reference equal strength u + v at a = (u + v / 2) / (u + v)."}),
                "concept_competition_anchor": ("FLOAT", {"default": 0.75, "min": 0.5, "max": 1.0, "step": 0.0001, "round": 0.00001,
                    "tooltip": "concept_decomposition=independent and concept_competition_basis=continuous only: "
                               "the concept contrast's continuous coefficient a (see competition_anchor)."}),
                "anchored_fast_path": (list(krea2_asag.ANCHORED_FAST_PATHS), {"default": "off",
                    "tooltip": "Execution of positive-anchored competition-only references (content 0, competition "
                               "> 0; competition_basis positive_anchored or continuous at anchor 1), diagnostics "
                               "off. The operator is unchanged. off: original path. auto: the image-query reference "
                               "partition is computed as log-sum-exp only (its value output is never read) where a "
                               "qualified kernel exists, else the full-output partition (logged), and the competition "
                               "term reuses the baseline's T - I. required: auto, but fail instead of falling back. "
                               "lse_only / arithmetic_only: each optimization alone (A/B testing)."}),
                "resolution_compensation": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.05, "round": 0.01,
                    "tooltip": "Exponent beta of image-token cardinality compensation: every image-query/text-key "
                               "logit (positive prompt and text references alike) gets beta * log(N / N_ref), N "
                               "the evaluation's image-token count. beta = 1 exactly cancels the log(N) growth of "
                               "the image-key partition sum; 0 is off. Acts in every block of every in-window "
                               "evaluation, independently of strength, block_selection, sigma_schedule and "
                               "refinement_strength_scale. Text queries are unchanged. Needs partitioned, "
                               "partitioned_int8, backend_key_bias or auto execution. Experimental: not "
                               "qualified for image quality."}),
                "resolution_reference": (list(krea2_asag.RESOLUTION_REFERENCES), {"default": "planner",
                    "tooltip": "N_ref of resolution_compensation. planner: the planner's image-token count of the "
                               "same run (the planner itself is unchanged; Scale-Locked sampler only). "
                               "fixed_tokens: resolution_reference_tokens."}),
                "resolution_reference_tokens": ("INT", {"default": 4096, "min": 1, "max": 1 << 24,
                    "tooltip": "N_ref for resolution_reference=fixed_tokens. Krea 2 has one token per 16x16 output "
                               "pixels (8x VAE, 2x2 patches): 4096 tokens = 1024x1024."}),
                "resolution_diagnostics": ("BOOLEAN", {"default": False,
                    "tooltip": "Measure per-(block, head) image-query partition statistics (log-sum-exps, "
                               "log-mean-exps, text log-odds and masses, histograms, a 4x4 spatial summary) at "
                               "every in-window evaluation, also when no correction is configured. Runs every "
                               "measured block partitioned: blocks without an operator then use the partition "
                               "recombination instead of their native kernel (slightly different output; the "
                               "record lists them). Keep off for image comparisons. Reductions stay on the "
                               "device; one transfer per evaluation after the pass."}),
                "resolution_diagnostics_path": ("STRING", {"default": "",
                    "tooltip": "Directory for the per-evaluation records (torch.save, one uniquely named file "
                               "per pass); empty logs summaries only."}),
                "correction_budget": (list(krea2_asag.CORRECTION_BUDGETS), {"default": "shared",
                    "tooltip": "With both a global and a concept contrast: shared projects and bounds their sum "
                               "once (the concept term consumes part of the global term's budget). independent "
                               "projects and bounds each relative to the baseline on its own and adds the bounded "
                               "corrections (their sum can reach twice correction_limit). Needs partitioned, "
                               "partitioned_int8 or auto execution. Experimental."}),
                "fusion_policy": (list(ops.FUSION_POLICIES), {"default": "inherit",
                    "tooltip": "Correction implementation only. inherit: startup default (legacy "
                               "SLRD_ASAG_FUSION, otherwise eager). eager: no Triton correction fusion. "
                               "bound: eligible fused correction bound. full: eligible full partition "
                               "correction fusion, then bound or eager fallback. auto: selects the "
                               "currently qualified full/bound/eager cascade. All runtime guards remain active."}),
            },
        }

    def build(self, preset, enabled, strength, reference_mode, normalization, correction_limit, nag_tau,
              nag_alpha, text_attention_gain, execution, projection_enabled, orthogonal_retention,
              parallel_retention, concept_strength, text_residual_enabled, text_residual_strength,
              text_residual_blocks, sigma_start, sigma_end, sigma_schedule, stage_scope,
              refinement_strength_scale, block_selection, diagnostics, expansive_retention=1.0,
              contractive_retention=1.0, content_strength=1.0, competition_strength=1.0,
              reference_conditioning=None, concept_conditioning=None, competition_basis="symmetric",
              concept_decomposition="inherit", concept_competition_basis="symmetric",
              concept_content_strength=1.0, concept_competition_strength=1.0, competition_anchor=0.75,
              concept_competition_anchor=0.75, anchored_fast_path="off", resolution_compensation=0.0,
              resolution_reference="planner", resolution_reference_tokens=4096, resolution_diagnostics=False,
              resolution_diagnostics_path="", correction_budget="shared", fusion_policy="inherit"):
        if type(enabled) is not bool:
            raise ValueError("enabled must be a boolean")
        if not enabled:
            return (None,)
        return (build_settings(
            preset, strength=strength, reference_mode=reference_mode, normalization=normalization,
            correction_limit=correction_limit, nag_tau=nag_tau, nag_alpha=nag_alpha,
            text_attention_gain=text_attention_gain, execution=execution,
            projection_enabled=projection_enabled, orthogonal_retention=orthogonal_retention,
            parallel_retention=parallel_retention, expansive_retention=expansive_retention,
            contractive_retention=contractive_retention, content_strength=content_strength,
            competition_strength=competition_strength, competition_basis=competition_basis,
            concept_strength=concept_strength, concept_decomposition=concept_decomposition,
            concept_competition_basis=concept_competition_basis,
            concept_content_strength=concept_content_strength,
            concept_competition_strength=concept_competition_strength,
            competition_anchor=competition_anchor, concept_competition_anchor=concept_competition_anchor,
            anchored_fast_path=anchored_fast_path, resolution_compensation=resolution_compensation,
            resolution_reference=resolution_reference, resolution_reference_tokens=resolution_reference_tokens,
            resolution_diagnostics=resolution_diagnostics, resolution_diagnostics_path=resolution_diagnostics_path,
            correction_budget=correction_budget, fusion_policy=fusion_policy,
            text_residual_enabled=text_residual_enabled, text_residual_strength=text_residual_strength,
            text_residual_blocks=text_residual_blocks, sigma_schedule=sigma_schedule,
            refinement_strength_scale=refinement_strength_scale, block_selection=block_selection,
            diagnostics=diagnostics, reference_conditioning=reference_conditioning,
            concept_conditioning=concept_conditioning, sigma_start=sigma_start, sigma_end=sigma_end,
            stage_scope=stage_scope),)


def build_settings(preset, *, sigma_start, sigma_end, stage_scope, **widgets) -> krea2_nag.NAGSettings:
    """``NAGSettings`` carrying a resolved ``ASAGConfig``."""
    try:
        config = krea2_asag.build_config(preset, **widgets)
    except krea2_asag.ASAGUnsupported as exc:
        raise ValueError(f"Krea 2 ASAG: {exc}") from None
    # scale/tau/alpha mirror the legacy_nag parameters for readers of NAGSettings.
    return krea2_nag.NAGSettings(scale=config.strength, tau=config.nag_tau, alpha=config.nag_alpha,
                                 stage_scope=stage_scope, sigma_start=sigma_start, sigma_end=sigma_end,
                                 asag=config)


class Krea2ASAGStageOverride:
    """Replace shared ASAG settings for one stage role (planner, intermediate, final or both refinements)."""

    CATEGORY = "sampling/scale_locked"
    RETURN_TYPES = (ASAG_TYPE,)
    RETURN_NAMES = ("asag",)
    FUNCTION = "apply"
    # "planner" is appended: saved workflows store the role by name.
    ROLES = ("intermediate", "final", "refinement", "planner")
    INHERIT_CHOICE = "inherit"

    @classmethod
    def INPUT_TYPES(cls):
        ramp = lambda name, edge: ("FLOAT", {"default": -1.0, "min": -1.0, "max": krea2_asag.RAMP_RANGE[1],  # noqa: E731
                                              "step": 0.05, "round": 0.01,
            "tooltip": f"Multiplier of the {name} at the {edge} of the ramp (see ramp_domain); -1 inherits. "
                       "Set both edges or neither. Equal edges give a constant multiplier. A ramp of an "
                       "operator that is off in the role's stage has no effect. Different ramp multipliers "
                       "across rows of one mixed-sigma batch are rejected."})
        return {"required": {
            "asag": (ASAG_TYPE, {"tooltip": "Output of Krea 2 ASAG Settings (or of another override)."}),
            "enabled": ("BOOLEAN", {"default": True, "tooltip": "Off passes the input through unchanged."}),
            "role": (list(cls.ROLES), {"default": "refinement",
                "tooltip": "Passes whose settings are replaced: intermediate-resolution passes, the output-"
                           "resolution pass, both (refinement), or the low-resolution planner. The role is "
                           "selected even if stage_scope excludes it. A later override node for the same role "
                           "replaces this node's override for that role entirely; fields it leaves at inherit "
                           "take the shared ASAG Settings value, never an earlier override's value."}),
            "sigma_start": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "round": 0.001,
                "tooltip": "Largest guided denoiser sigma of these passes (inclusive, FP32). Ignored with "
                           "sigma_window=inherit."}),
            "sigma_end": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01, "round": 0.001,
                "tooltip": "Smallest guided denoiser sigma of these passes (inclusive, FP32). Ignored with "
                           "sigma_window=inherit."}),
            "strength_scale": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 4.0, "step": 0.05, "round": 0.01,
                "tooltip": "Replaces refinement_strength_scale for these passes: the stage multiplier of the "
                           "global and concept strengths, the log of text_attention_gain and the text residual "
                           "(not of resolution compensation). -1 inherits it. Refinement roles only."}),
            "resolution_compensation": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 2.0, "step": 0.05, "round": 0.01,
                "tooltip": "Replaces resolution_compensation (beta) for these passes; -1 inherits it."}),
        }, "optional": {
            # Appended widgets: optional, so saved workflows without them keep the previous behavior.
            "sigma_window": (["replace", "inherit"], {"default": "replace",
                "tooltip": "replace (previous behavior): sigma_start/sigma_end replace the role's window. "
                           "inherit: the role keeps the shared window."}),
            "strength": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 30.0, "step": 0.05, "round": 0.01,
                "tooltip": "Absolute global contrast strength of these passes (replaces the shared strength; "
                           "strength_scale still multiplies it in refinement passes). -1 inherits; 0 disables "
                           "the global contrast in these passes."}),
            "concept_strength": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 30.0, "step": 0.05, "round": 0.01,
                "tooltip": "Absolute concept contrast strength of these passes; needs concept_conditioning on "
                           "the ASAG Settings node when > 0. -1 inherits; 0 disables the concept contrast here."}),
            "text_attention_gain": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 20.0, "step": 0.05, "round": 0.01,
                "tooltip": "Absolute text attention gain of these passes (>= 0.05; 1 is native). -1 inherits."}),
            "sigma_schedule": ([cls.INHERIT_CHOICE] + list(ops.SIGMA_SCHEDULES), {"default": cls.INHERIT_CHOICE,
                "tooltip": "Shared sigma schedule of these passes (all operators except resolution "
                           "compensation); inherit keeps the shared one."}),
            "global_ramp_start": ramp("global contrast", "start"),
            "global_ramp_end": ramp("global contrast", "end"),
            "concept_ramp_start": ramp("concept contrast", "start"),
            "concept_ramp_end": ramp("concept contrast", "end"),
            "gain_ramp_start": ramp("text-attention log gain (odds interpolate geometrically)", "start"),
            "gain_ramp_end": ramp("text-attention log gain (odds interpolate geometrically)", "end"),
            "compensation_ramp_start": ramp("resolution-compensation offset", "start"),
            "compensation_ramp_end": ramp("resolution-compensation offset", "end"),
            "ramp_domain": ([cls.INHERIT_CHOICE] + list(krea2_asag.RAMP_DOMAINS), {"default": cls.INHERIT_CHOICE,
                "tooltip": "Progress u of the ramps, m = end + (start - end) * u. pass (default): u is the "
                           "position of the evaluated sigma between the first and the last evaluated knot of "
                           "the pass's sampler sigmas, so the first evaluation of each pass gets start and its "
                           "last gets end (a one-step pass gets start, so a pass ramp starting at 0 guides "
                           "nothing in one-step passes). window: u is the position in the guided "
                           "sigma window, the domain of sigma_schedule. inherit keeps the shared domain."}),
        }}

    def apply(self, asag, enabled, role, sigma_start, sigma_end, strength_scale, resolution_compensation,
              sigma_window="replace", strength=-1.0, concept_strength=-1.0, text_attention_gain=-1.0,
              sigma_schedule="inherit", global_ramp_start=-1.0, global_ramp_end=-1.0,
              concept_ramp_start=-1.0, concept_ramp_end=-1.0, gain_ramp_start=-1.0, gain_ramp_end=-1.0,
              compensation_ramp_start=-1.0, compensation_ramp_end=-1.0, ramp_domain="inherit"):
        if asag is None or not enabled:
            return (asag,)
        if not isinstance(asag, krea2_nag.NAGSettings) or asag.asag is None:
            raise ValueError("Krea 2 ASAG Stage Override needs the output of Krea 2 ASAG Settings")
        roles = ("intermediate", "final") if role == "refinement" else (role,)
        try:
            if sigma_window not in ("replace", "inherit"):
                raise ValueError("sigma_window must be replace or inherit")
            window = (sigma_start, sigma_end) if sigma_window == "replace" else (None, None)
            fields = dict(
                strength_scale=_inherit(strength_scale, "strength_scale"),
                resolution_compensation=_inherit(resolution_compensation, "resolution_compensation"),
                strength=_inherit(strength, "strength"),
                concept_strength=_inherit(concept_strength, "concept_strength"),
                text_attention_gain=_inherit(text_attention_gain, "text_attention_gain"),
                sigma_schedule=_inherit_choice(sigma_schedule, "sigma_schedule"),
                ramp_domain=_inherit_choice(ramp_domain, "ramp_domain"),
                global_ramp=_inherit_pair(global_ramp_start, global_ramp_end, "global_ramp"),
                concept_ramp=_inherit_pair(concept_ramp_start, concept_ramp_end, "concept_ramp"),
                gain_ramp=_inherit_pair(gain_ramp_start, gain_ramp_end, "gain_ramp"),
                compensation_ramp=_inherit_pair(compensation_ramp_start, compensation_ramp_end,
                                                "compensation_ramp"),
            )
            items = tuple(krea2_nag.StageOverride(r, window[0], window[1], **fields) for r in roles)
            kept = tuple(o for o in asag.stage_overrides if o.role not in roles)
            return (replace(asag, stage_overrides=kept + items),)
        except ValueError as exc:
            raise ValueError(f"Krea 2 ASAG Stage Override: {exc}") from None


# Stage Override value that keeps the shared setting.
INHERIT = -1.0


def _inherit(value, name: str):
    """None for the inherit sentinel -1; the value itself when it is >= 0; otherwise an error."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value:
        raise ValueError(f"{name} must be a number")
    if abs(value - INHERIT) <= 1e-9:
        return None
    if value < 0.0:
        raise ValueError(f"{name} must be -1 (inherit) or a value >= 0, got {value:g}")
    return float(value)


def _inherit_choice(value, name: str):
    """None for the "inherit" choice; the choice itself otherwise."""
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    return None if value == Krea2ASAGStageOverride.INHERIT_CHOICE else value


def _inherit_pair(start, end, name: str):
    """None when both ramp edges inherit; the (start, end) pair when both are set."""
    start, end = _inherit(start, f"{name} start"), _inherit(end, f"{name} end")
    if (start is None) != (end is None):
        raise ValueError(f"{name}: set both edges (start and end) or leave both at -1 (inherit)")
    return None if start is None else (start, end)


class _NativeRun:
    """Outer-sample wrapper: per-run counters, verification and log line."""

    def __init__(self, owner):
        self.owner = owner

    def __call__(self, executor, *args, **kwargs):
        owner = self.owner
        guider = getattr(executor, "class_obj", None)
        patcher = getattr(guider, "model_patcher", None)
        if patcher is not None:
            # The run's effective options (after hooks and wrappers) must still
            # carry exactly this installation with qualified companions only;
            # anything added after Apply is rejected before any evaluation.
            krea2_nag.check_runtime_composition(patcher, getattr(guider, "model_options", None), owner)
            krea2_nag.check_token_positive(owner, guider)
        with owner.run_scope() as stats:
            result = executor(*args, **kwargs)
            owner.verify()
            logger.info("Krea 2 ASAG (native sampling): %s", owner.describe_stats(stats))
            diagnostics = owner.describe_diagnostics(stats)
            if diagnostics is not None:
                logger.info("Krea 2 ASAG diagnostics (native sampling): %s", diagnostics)
            krea2_nag.report_resolution(owner, "native", stats)
            krea2_nag.report_token_guidance(owner, "native", stats)
        return result


class Krea2ASAGApply:
    """Install ASAG on a MODEL clone for stock samplers (no stage concept)."""

    CATEGORY = "sampling/scale_locked"
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "Native ComfyUI Krea 2 model."}),
            "asag": (ASAG_TYPE, {"tooltip": "Krea 2 ASAG Settings. stage_scope and refinement_strength_scale "
                                            "do not apply: every evaluation in the sigma window is guided."}),
        }}

    def apply(self, model, asag):
        if asag is None:
            return (model,)
        if not isinstance(asag, krea2_nag.NAGSettings) or asag.asag is None:
            raise ValueError("Krea 2 ASAG Apply needs the output of Krea 2 ASAG Settings")
        if asag.stage_overrides:
            raise ValueError("Krea 2 ASAG Apply: stage overrides need the Scale-Locked sampler (native sampling "
                             "has no refinement passes); remove the Stage Override node")
        settings = replace(asag, stage_scope="all", asag=replace(asag.asag, refinement_strength_scale=1.0))
        if not krea2_nag.preflight(model, settings, None, stages=("native",)):
            # Neutral operator: nothing to install, the model is returned unchanged.
            logger.info("Krea 2 ASAG Apply: the configured operator is an identity; model unchanged")
            return (model,)
        patched = model.clone()
        owner = krea2_nag.install(patched.model_options, patched, settings, None, "native")
        if owner is None:
            raise RuntimeError("Krea 2 ASAG Apply: preflight and installation disagree about the operator")
        patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, _NATIVE_WRAPPER_KEY,
                                     _NativeRun(owner))
        logger.info("Krea 2 ASAG installed for native sampling: %s; attention dispatch: %s",
                    settings.describe(), krea2_nag.describe_backend(model))
        return (patched,)


NODE_CLASS_MAPPINGS = {
    "Krea2ASAGSettings": Krea2ASAGSettings,
    "Krea2ASAGApply": Krea2ASAGApply,
    "Krea2ASAGStageOverride": Krea2ASAGStageOverride,
    **krea2_resolution_probe.NODE_CLASS_MAPPINGS,
    **semantic_nodes.NODE_CLASS_MAPPINGS,
    **krea2_response_probe.NODE_CLASS_MAPPINGS,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Krea2ASAGSettings": "Krea 2 ASAG Settings (Scale-Locked)",
    "Krea2ASAGApply": "Krea 2 ASAG Apply (Native Sampling)",
    "Krea2ASAGStageOverride": "Krea 2 ASAG Stage Override (Scale-Locked)",
    **krea2_resolution_probe.NODE_DISPLAY_NAME_MAPPINGS,
    **semantic_nodes.NODE_DISPLAY_NAME_MAPPINGS,
    **krea2_response_probe.NODE_DISPLAY_NAME_MAPPINGS,
}
