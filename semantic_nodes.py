"""ComfyUI nodes for Krea 2 semantic targets and selective token guidance.

``Krea 2 Semantic Text Encode`` encodes a prompt exactly as ``CLIPTextEncode``
does (``clip.tokenize`` then ``clip.encode_from_tokens_scheduled``) and
attaches the conditioning rows of named target phrases, resolved from the
same token sequence. ``Krea 2 Token Guidance`` adds per-group token gains to
a ``KREA2_ASAG`` configuration. See ``docs/krea2-semantic-guidance.md``.
"""
from __future__ import annotations

from dataclasses import replace
import json
import logging

from . import krea2_asag, krea2_nag
from . import krea2_semantic as semantic
from . import krea2_guidance_ops as ops

logger = logging.getLogger(__name__)
ASAG_TYPE = "KREA2_ASAG"


class Krea2SemanticTextEncode:
    """CLIPTextEncode for Krea 2 with tokenizer-aligned semantic targets."""

    CATEGORY = "conditioning/scale_locked"
    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "STRING")
    RETURN_NAMES = ("conditioning", "counterfactual", "targets_json")
    FUNCTION = "encode"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "clip": ("CLIP", {"tooltip": "Krea 2 text encoder (CLIPLoader type krea2), with the same LoRAs as the "
                                         "production prompt: the conditioning is identical to CLIPTextEncode's."}),
            "text": ("STRING", {"multiline": True, "dynamicPrompts": True}),
            "targets": ("STRING", {"multiline": True, "default": "",
                "tooltip": "One target group per line: 'name: phrase | phrase'. A line without a name prefix is "
                           "named group1, group2, ... Phrases are matched in the prompt (whole words by default); "
                           "every subword token of every occurrence is selected. Groups must not share tokens. "
                           "Empty: plain encoding without targets."}),
            "case_sensitive": ("BOOLEAN", {"default": True}),
            "whole_word": ("BOOLEAN", {"default": True,
                "tooltip": "Match phrases only at word boundaries."}),
            "occurrences": (list(semantic.OCCURRENCES), {"default": "all",
                "tooltip": "all: every occurrence of each phrase; first: the first only."}),
            "counterfactual": (list(semantic.COUNTERFACTUAL_POLICIES), {"default": "none",
                "tooltip": "Also encode a matched counterfactual prompt (same text and encoder) with every "
                           "target occurrence removed or replaced, for ASAG reference_conditioning or "
                           "concept_conditioning. none: the counterfactual output is None."}),
            "replacement": ("STRING", {"default": "",
                "tooltip": "Replacement text for counterfactual=replace."}),
        }, "optional": {
            "counterfactual_groups": ("STRING", {"default": "",
                "tooltip": "Comma-separated group names edited in the counterfactual; empty: every group."}),
        }}

    def encode(self, clip, text, targets, case_sensitive, whole_word, occurrences, counterfactual, replacement,
               counterfactual_groups=""):
        if clip is None:
            raise RuntimeError("Krea 2 Semantic Text Encode: the CLIP input is invalid (no text encoder loaded)")
        tokens = clip.tokenize(text)
        conditioning = clip.encode_from_tokens_scheduled(tokens)
        groups = semantic.parse_targets(targets)
        if not groups:
            if counterfactual != "none":
                raise ValueError("Krea 2 Semantic Text Encode: counterfactual editing needs targets")
            return (conditioning, None, json.dumps({"targets": []}))
        try:
            metadata = semantic.resolve(clip.tokenizer, tokens, text, groups, case_sensitive=case_sensitive,
                                        whole_word=whole_word, occurrences=occurrences)
            conditioning, metadata = semantic.attach(conditioning, metadata)
        except semantic.SemanticUnsupported as exc:
            raise ValueError(f"Krea 2 Semantic Text Encode: {exc}") from None
        report = metadata.describe()
        other = None
        if counterfactual != "none":
            try:
                names = [n.strip() for n in str(counterfactual_groups).split(",") if n.strip()]
                for name in names:
                    metadata.group(name)
                edited, edits = semantic.counterfactual_text(text, metadata, counterfactual, replacement,
                                                             groups=names or None)
            except semantic.SemanticUnsupported as exc:
                raise ValueError(f"Krea 2 Semantic Text Encode: {exc}") from None
            other_tokens = clip.tokenize(edited)
            other = clip.encode_from_tokens_scheduled(other_tokens)
            other_ids = [int(t[0]) for t in other_tokens[semantic.TOKENIZER_KEY][0]]
            provenance = {"source_prompt_sha256": metadata.prompt_sha256, "policy": counterfactual,
                          "edits": edits, "text": edited,
                          "ids": other_ids[semantic.template_end(other_ids):],
                          # Bound to the positive's encoded tensors and to this encoding's own tensors.
                          "source_fingerprints": list(metadata.fingerprints),
                          "fingerprints": [semantic.fingerprint(t) for t, _ in other]}
            other = [[t, {**o, semantic.COUNTERFACTUAL_KEY: json.dumps(provenance, sort_keys=True)}]
                     for t, o in other]
            report["counterfactual"] = provenance
        for group in metadata.groups:
            logger.info("Krea 2 semantic target %s: %d token(s) %s at conditioning rows %s (%d occurrence(s))",
                        group.name, len(group.rows), list(group.pieces), list(group.rows), len(group.occurrences))
        return (conditioning, other, json.dumps(report, indent=1))


def _parse_gains(text: str) -> dict:
    out = {}
    for line in (l.strip() for l in str(text).replace(",", "\n").splitlines()):
        if not line:
            continue
        name, sep, value = line.partition("=")
        if not sep:
            raise ValueError(f"group_gains entry {line!r} must be name=gain")
        try:
            out[name.strip()] = float(value)
        except ValueError:
            raise ValueError(f"group_gains entry {line!r}: {value!r} is not a number") from None
    return out


def build_token_guidance(metadata, *, mode, gain, group_gains="", groups="", **fields):
    """TokenGuidanceConfig for the groups of ``metadata`` (all, or the comma-separated ``groups``)."""
    names = [g.strip() for g in str(groups).split(",") if g.strip()] or [g.name for g in metadata.groups]
    overrides = _parse_gains(group_gains)
    unknown = sorted(set(overrides) - set(names))
    if unknown:
        raise ValueError(f"group_gains names groups that are not selected: {', '.join(unknown)}")
    selected = tuple((name, metadata.group(name).rows, overrides.get(name, gain)) for name in names)
    return semantic.TokenGuidanceConfig(mode=mode, groups=selected, metadata=metadata, **fields)


class Krea2TokenGuidance:
    """Selective per-group token gains on top of (or without) ASAG."""

    CATEGORY = "sampling/scale_locked"
    RETURN_TYPES = (ASAG_TYPE,)
    RETURN_NAMES = ("asag",)
    FUNCTION = "apply"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "semantic_conditioning": ("CONDITIONING", {
                    "tooltip": "Output of Krea 2 Semantic Text Encode. Connect the same output to the sampler's "
                               "positive input: a different positive is rejected before sampling."}),
                "enabled": ("BOOLEAN", {"default": True,
                    "tooltip": "Off passes the asag input through unchanged."}),
                "mode": (list(semantic.MODES), {"default": "independent_residual",
                    "tooltip": "selective_log_odds: adds log(gain) to the attention logits of the target keys "
                               "(image queries) before ASAG; the reweighted text partition then goes through "
                               "text_attention_gain, compensation and every ASAG contrast. independent_residual: "
                               "ASAG output unchanged, plus (gain - 1) m_H (H - I), bounded on its own."}),
                "gain": ("FLOAT", {"default": 1.0, "min": semantic.GAIN_RANGE[0], "max": semantic.GAIN_RANGE[1],
                                   "step": 0.01,
                    "tooltip": "Gain of every selected group (1 = neutral: the exact previous path)."}),
                "group_gains": ("STRING", {"default": "",
                    "tooltip": "Per-group gains replacing gain: 'name=1.15, other=1.05'."}),
                "groups": ("STRING", {"default": "",
                    "tooltip": "Comma-separated group names to guide; empty: every resolved group."}),
                "sigma_start": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.001}),
                "sigma_end": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.001}),
                "schedule": (list(ops.SIGMA_SCHEDULES), {"default": "constant",
                    "tooltip": "Sigma schedule of the token gain inside its window: log(gain) is multiplied "
                               "by the schedule weight and the block multiplier."}),
                "stage_scope": (list(semantic.TOKEN_STAGE_SCOPES), {"default": "inherit",
                    "tooltip": "Resolution roles where token guidance acts. inherit: those of ASAG's stage_scope. "
                               "Outside ASAG's scope a pass runs token guidance with every ASAG operator neutral."}),
                "blocks": ("STRING", {"default": "all",
                    "tooltip": "Block selection (same syntax as ASAG block_selection)."}),
                "normalization": (["correction_l2", "correction_l1", "none"], {"default": "correction_l2",
                    "tooltip": "independent_residual with budget=independent: bound of the token residual "
                               "relative to the ASAG output (||C|| <= limit ||A_ASAG|| per token)."}),
                "correction_limit": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 10.0, "step": 0.01}),
                "budget": (list(semantic.BUDGETS), {"default": "independent",
                    "tooltip": "independent: own bound, after the ASAG correction. shared_with_asag: added to "
                               "the ASAG correction before its projection and bound."}),
                "mass_basis": (list(semantic.MASS_BASES), {"default": "adjusted",
                    "tooltip": "Group mass m_H of the residual: after text_attention_gain and compensation "
                               "(adjusted) or of native attention."}),
                "diagnostics": ("BOOLEAN", {"default": False,
                    "tooltip": "Per-(evaluation, block) target masses and residual magnitudes, read once after "
                               "each pass (one transfer per entry)."}),
                "execution": (["partitioned_int8", "partitioned", "auto"], {"default": "partitioned_int8",
                    "tooltip": "Used only without an asag input (token guidance alone). With an asag input the "
                               "ASAG configuration's execution applies."}),
                "projection": ("BOOLEAN", {"default": False,
                    "tooltip": "independent_residual with budget=independent: project the token residual per "
                               "token relative to the ASAG output before its bound (parallel / orthogonal parts)."}),
                "orthogonal_retention": ("FLOAT", {"default": 1.0, "min": semantic.RETENTION_RANGE[0],
                                                   "max": semantic.RETENTION_RANGE[1], "step": 0.05}),
                "parallel_retention": ("FLOAT", {"default": 1.0, "min": semantic.RETENTION_RANGE[0],
                                                 "max": semantic.RETENTION_RANGE[1], "step": 0.05}),
                "expansive_retention": ("FLOAT", {"default": 1.0, "min": semantic.RETENTION_RANGE[0],
                                                  "max": semantic.RETENTION_RANGE[1], "step": 0.05,
                    "tooltip": "Parallel part pointing along the ASAG output (magnitude increase)."}),
                "contractive_retention": ("FLOAT", {"default": 1.0, "min": semantic.RETENTION_RANGE[0],
                                                    "max": semantic.RETENTION_RANGE[1], "step": 0.05,
                    "tooltip": "Parallel part pointing against the ASAG output (magnitude decrease)."}),
                "partition_chunk_mb": ("INT", {"default": semantic.PARTITION_CHUNK_MB,
                                               "min": semantic.PARTITION_CHUNK_RANGE[0],
                                               "max": semantic.PARTITION_CHUNK_RANGE[1], "step": 64,
                    "tooltip": "Memory (MiB, all groups) of one group-partition computation. Larger values need "
                               "fewer attention launches per block; 0 computes every image query of a block in "
                               "one call per group."}),
            },
            "optional": {
                "asag": (ASAG_TYPE, {"tooltip": "Krea 2 ASAG Settings (optionally with Stage Overrides). "
                                                "Without it token guidance runs alone (stage_scope inherit = all)."}),
            },
        }

    def apply(self, semantic_conditioning, enabled, mode, gain, group_gains, groups, sigma_start, sigma_end,
              schedule, stage_scope, blocks, normalization, correction_limit, budget, mass_basis, diagnostics,
              execution, projection=False, orthogonal_retention=1.0, parallel_retention=1.0,
              expansive_retention=1.0, contractive_retention=1.0,
              partition_chunk_mb=semantic.PARTITION_CHUNK_MB, asag=None):
        if not enabled:
            return (asag,)
        if asag is not None and (not isinstance(asag, krea2_nag.NAGSettings) or asag.asag is None):
            raise ValueError("Krea 2 Token Guidance: the asag input must come from Krea 2 ASAG Settings")
        metadata = semantic.metadata_of(semantic_conditioning)
        if metadata is None:
            raise ValueError("Krea 2 Token Guidance: semantic_conditioning carries no targets; connect the "
                             "conditioning output of Krea 2 Semantic Text Encode with at least one target group")
        try:
            token = build_token_guidance(
                metadata, mode=mode, gain=gain, group_gains=group_gains, groups=groups, sigma_start=sigma_start,
                sigma_end=sigma_end, schedule=schedule, stage_scope=stage_scope, blocks=blocks,
                normalization=normalization, correction_limit=correction_limit, budget=budget,
                mass_basis=mass_basis, diagnostics=diagnostics, projection=projection,
                orthogonal_retention=orthogonal_retention, parallel_retention=parallel_retention,
                expansive_retention=expansive_retention, contractive_retention=contractive_retention,
                partition_chunk_mb=int(partition_chunk_mb))
            if asag is None:
                cfg = krea2_asag.ASAGConfig(strength=0.0, execution=execution, token_guidance=token)
                settings = krea2_nag.NAGSettings(scale=0.0, stage_scope="all", asag=cfg)
            else:
                settings = replace(asag, asag=replace(asag.asag, token_guidance=token))
        except (semantic.SemanticUnsupported, krea2_asag.ASAGUnsupported) as exc:
            raise ValueError(f"Krea 2 Token Guidance: {exc}") from None
        logger.info("Krea 2 token guidance configured: %s", token.describe())
        return (settings,)


NODE_CLASS_MAPPINGS = {
    "Krea2SemanticTextEncode": Krea2SemanticTextEncode,
    "Krea2TokenGuidance": Krea2TokenGuidance,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "Krea2SemanticTextEncode": "Krea 2 Semantic Text Encode (Scale-Locked)",
    "Krea2TokenGuidance": "Krea 2 Token Guidance (Scale-Locked)",
}
