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
            "inline_weights": ("BOOLEAN", {"default": False,
                "tooltip": "Parse inline attention weights '(phrase:gain)' / '(phrase:gain@group)' from the text, "
                           "remove the syntax before encoding and resolve each annotation to its own tokens "
                           "(see Krea 2 Weighted Prompt Encode). Literal parentheses must then be written \\( "
                           "and \\). Off: the text is encoded as written."}),
        }}

    def encode(self, clip, text, targets, case_sensitive, whole_word, occurrences, counterfactual, replacement,
               counterfactual_groups="", inline_weights=False):
        return encode_semantic(clip, text, targets, case_sensitive=case_sensitive, whole_word=whole_word,
                               occurrences=occurrences, counterfactual=counterfactual, replacement=replacement,
                               counterfactual_groups=counterfactual_groups, inline_weights=inline_weights,
                               label="Krea 2 Semantic Text Encode")[:3]


def encode_semantic(clip, text, targets="", *, case_sensitive=True, whole_word=True, occurrences="all",
                    counterfactual="none", replacement="", counterfactual_groups="", inline_weights=False,
                    label="Krea 2 Semantic Text Encode", neutral_metadata=False):
    """``(conditioning, counterfactual or None, targets_json, clean prompt)`` of one prompt.

    The single implementation behind both encode nodes. With ``inline_weights`` the inline annotations
    are parsed from the received text, removed, and the clean prompt is encoded exactly as
    ``CLIPTextEncode`` encodes it; annotations resolve to their own character spans and explicit
    ``targets`` are matched in the clean prompt. Without targets or annotations the conditioning is
    the plain encoding of the (clean) prompt; with ``neutral_metadata`` it then carries group-less
    metadata (the weighted encoder's marker of an intentionally unweighted prompt).
    """
    if clip is None:
        raise RuntimeError(f"{label}: the CLIP input is invalid (no text encoder loaded)")
    inline = None
    annotated = ""
    try:
        groups = semantic.parse_targets(targets)
        if inline_weights:
            inline = semantic.parse_inline(text, reserved=[g.name for g in groups])
            text, annotated = inline.clean, inline.annotated
            if not inline.annotations:
                inline = None
    except semantic.SemanticUnsupported as exc:
        raise ValueError(f"{label}: {exc}") from None
    tokens = clip.tokenize(text)
    conditioning = clip.encode_from_tokens_scheduled(tokens)
    if not groups and inline is None:
        if counterfactual != "none":
            raise ValueError(f"{label}: counterfactual editing needs targets")
        if neutral_metadata:
            try:
                conditioning, _ = semantic.attach(
                    conditioning, semantic.empty_metadata(clip.tokenizer, tokens, text, annotated))
            except semantic.SemanticUnsupported as exc:
                raise ValueError(f"{label}: {exc}") from None
            logger.info("%s: the prompt has no weighted phrase; weighting is neutral", label)
        return (conditioning, None, json.dumps({"targets": [], "prompt": text}), text)
    try:
        metadata = semantic.resolve(clip.tokenizer, tokens, text, groups, case_sensitive=case_sensitive,
                                    whole_word=whole_word, occurrences=occurrences, inline=inline)
        conditioning, metadata = semantic.attach(conditioning, metadata)
    except semantic.SemanticUnsupported as exc:
        raise ValueError(f"{label}: {exc}") from None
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
            raise ValueError(f"{label}: {exc}") from None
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
        logger.info("Krea 2 semantic target %s (%s%s): %d token(s) %s at conditioning rows %s (%d occurrence(s))",
                    group.name, group.source, "" if group.gain is None else f", gain {group.gain:g}",
                    len(group.rows), list(group.pieces), list(group.rows), len(group.occurrences))
    return (conditioning, other, json.dumps(report, indent=1), text)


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


def build_token_guidance(metadata, *, mode, gain, group_gains="", groups="", group_overrides="", **fields):
    """TokenGuidanceConfig for the groups of ``metadata`` (all, or the comma-separated ``groups``).

    Gain precedence per group (one source each, conflicts rejected):
    ``group_gains`` or a ``gain=`` in ``group_overrides`` (explicit group controls; a group may not
    appear in both) > the group's inline annotation gain > ``gain``.
    """
    names = [g.strip() for g in str(groups).split(",") if g.strip()] or [g.name for g in metadata.groups]
    for name in names:
        metadata.group(name)
    explicit = _parse_gains(group_gains)
    override_gains, overrides = semantic.parse_group_overrides(str(group_overrides))
    both = sorted(set(explicit) & set(override_gains))
    if both:
        raise ValueError(f"group gains are given in both group_gains and group_overrides: {', '.join(both)}")
    explicit.update(override_gains)
    unknown = sorted((set(explicit) | {o.name for o in overrides}) - set(names))
    if unknown:
        raise ValueError(f"group_gains / group_overrides name groups that are not selected: {', '.join(unknown)}")

    def gain_of(name):
        if name in explicit:
            return explicit[name]
        inline = metadata.group(name).gain
        return gain if inline is None else inline

    selected = tuple((name, metadata.group(name).rows, gain_of(name)) for name in names)
    return semantic.TokenGuidanceConfig(mode=mode, groups=selected, metadata=metadata, group_overrides=overrides,
                                        **fields)


_GROUP_OVERRIDES_TOOLTIP = (
    "Optional per-group settings, one line per group: 'name: key=value ...'. Keys: gain, stage (a stage "
    "scope), sigma_start, sigma_end, schedule, blocks (block selection without spaces). Unlisted keys inherit "
    "the shared settings. Example: 'skin: stage=refinement_only' or 'framing: sigma_start=1 sigma_end=0.6'.")


def _make_settings(token, asag, execution):
    if asag is None:
        cfg = krea2_asag.ASAGConfig(strength=0.0, execution=execution, token_guidance=token)
        return krea2_nag.NAGSettings(scale=0.0, stage_scope="all", asag=cfg)
    return replace(asag, asag=replace(asag.asag, token_guidance=token))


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
                "execution": (["partitioned_int8", "partitioned", "auto", "partitioned_spark"], {"default": "partitioned_int8",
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
                    "tooltip": "Memory (MiB, all executed partitions) of one group-partition computation. Larger "
                               "values need fewer attention launches per block; 0 computes every image query of a "
                               "block in one call per partition."}),
                "group_overrides": ("STRING", {"multiline": True, "default": "", "tooltip": _GROUP_OVERRIDES_TOOLTIP}),
                "mass_policy": (list(semantic.MASS_POLICIES), {"default": "coupled",
                    "tooltip": "selective_log_odds only. coupled: the reweighted mixture T' and text log-mass "
                               "L'_T both replace the native text partition (the selective rewrite). "
                               "preserve_text_mass: T' with the native L_T. mass_only: native T with L'_T "
                               "(control: the text-mass change alone)."}),
                "consolidation": (list(semantic.CONSOLIDATIONS), {"default": "off",
                    "tooltip": "exact_equal_gain: groups whose effective gain is equal at a block share one "
                               "attention partition over the union of their keys (the same operator, fewer "
                               "launches; equal up to kernel rounding). off: one partition per group."}),
                "provenance": (list(semantic.PROVENANCE_MODES), {"default": "off",
                    "tooltip": "Experimental provenance of every guided pass (prompts, resolved rows, effective "
                               "configuration, stage, resolution, sigmas, attention route, implementation "
                               "digest): log, or log and a JSON file under the output folder."}),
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
              partition_chunk_mb=semantic.PARTITION_CHUNK_MB, group_overrides="", mass_policy="coupled",
              consolidation="off", provenance="off", asag=None):
        if not enabled:
            return (asag,)
        if asag is not None and (not isinstance(asag, krea2_nag.NAGSettings) or asag.asag is None):
            raise ValueError("Krea 2 Token Guidance: the asag input must come from Krea 2 ASAG Settings")
        # Stored preferences of controls the selected operator cannot use are kept on the node but are
        # inactive: they do not reach the configuration (and apply again when the mode uses them).
        inactive = []
        if projection and not (mode == "independent_residual" and budget == "independent"):
            inactive.append("projection=true (needs mode=independent_residual and budget=independent)")
            projection = False
        if mass_policy != "coupled" and mode != "selective_log_odds":
            inactive.append(f"mass_policy={mass_policy} (needs mode=selective_log_odds)")
            mass_policy = "coupled"
        if inactive:
            logger.info("Krea 2 token guidance: inactive for mode=%s: %s", mode, "; ".join(inactive))
        metadata = semantic.metadata_of(semantic_conditioning)
        if metadata is None or not metadata.groups:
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
                partition_chunk_mb=int(partition_chunk_mb), group_overrides=group_overrides,
                mass_policy=mass_policy, consolidation=consolidation, provenance=provenance)
            settings = _make_settings(token, asag, execution)
        except (semantic.SemanticUnsupported, krea2_asag.ASAGUnsupported) as exc:
            raise ValueError(f"Krea 2 Token Guidance: {exc}") from None
        logger.info("Krea 2 token guidance configured: %s", token.describe())
        return (settings,)


class Krea2WeightedPromptEncode:
    """CLIPTextEncode for Krea 2 with inline attention weights '(phrase:gain)'."""

    CATEGORY = "conditioning/scale_locked"
    RETURN_TYPES = ("CONDITIONING", "STRING", "STRING")
    RETURN_NAMES = ("conditioning", "clean_prompt", "targets_json")
    FUNCTION = "encode"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "clip": ("CLIP", {"tooltip": "Krea 2 text encoder (CLIPLoader type krea2), with the same LoRAs as the "
                                         "production prompt."}),
            "text": ("STRING", {"multiline": True, "dynamicPrompts": True,
                "tooltip": "Prompt with inline attention weights: '(phrase:gain)' weights that occurrence; "
                           "'(phrase:gain@name)' adds it to group 'name'. Gains are attention-odds multipliers in "
                           "[0.5, 4] (1 = neutral), applied by Krea 2 Prompt Weighting / Token Guidance. Write "
                           "literal parentheses as \\( and \\). The syntax is removed before encoding: the "
                           "conditioning is CLIPTextEncode's for the clean prompt."}),
        }, "optional": {
            "targets": ("STRING", {"multiline": True, "default": "",
                "tooltip": "Optional explicit target groups ('name: phrase | phrase'), matched in the clean "
                           "prompt (every whole-word occurrence); they must not share tokens with annotations."}),
        }}

    def encode(self, clip, text, targets=""):
        conditioning, _, report, clean = encode_semantic(clip, text, targets, inline_weights=True,
                                                         label="Krea 2 Weighted Prompt Encode",
                                                         neutral_metadata=True)
        return (conditioning, clean, report)


class Krea2PromptWeighting:
    """Selective log-odds weighting of the inline-weighted (or explicit) groups of a semantic conditioning."""

    CATEGORY = "sampling/scale_locked"
    RETURN_TYPES = (ASAG_TYPE,)
    RETURN_NAMES = ("asag",)
    FUNCTION = "apply"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "semantic_conditioning": ("CONDITIONING", {
                    "tooltip": "Output of Krea 2 Weighted Prompt Encode (or Semantic Text Encode). Connect the "
                               "same output to the sampler's positive input."}),
                "enabled": ("BOOLEAN", {"default": True, "tooltip": "Off passes the asag input through unchanged."}),
                "stage_scope": (list(semantic.TOKEN_STAGE_SCOPES), {"default": "inherit",
                    "tooltip": "Resolution roles where the weights act (inherit: ASAG's stage_scope). A group "
                               "override 'stage=' replaces it for that group."}),
                "group_overrides": ("STRING", {"multiline": True, "default": "", "tooltip": _GROUP_OVERRIDES_TOOLTIP}),
                "mass_policy": (list(semantic.MASS_POLICIES), {"default": "coupled",
                    "tooltip": "coupled: the selective log-odds rewrite. preserve_text_mass / mass_only: research "
                               "controls separating the mixture and the text log-mass."}),
                "diagnostics": ("BOOLEAN", {"default": False,
                    "tooltip": "Target masses and text-partition shifts per (evaluation, block); costs device "
                               "reductions and one sigma read per evaluation."}),
                "provenance": (list(semantic.PROVENANCE_MODES), {"default": "off",
                    "tooltip": "Experimental provenance of every guided pass: log, or log and a JSON file."}),
            },
            "optional": {
                "asag": (ASAG_TYPE, {"tooltip": "Krea 2 ASAG Settings. Without it the weights run alone "
                                                "(partitioned_int8 execution)."}),
                "consolidation": (list(semantic.CONSOLIDATIONS), {"default": "exact_equal_gain", "advanced": True,
                    "tooltip": "exact_equal_gain: groups with exactly equal effective gains share one attention "
                               "partition (same operator, fewer launches; equal to off up to rounding). off: one "
                               "partition per group (the earlier execution, and per-group diagnostics)."}),
            },
        }

    def apply(self, semantic_conditioning, enabled, stage_scope, group_overrides, mass_policy, diagnostics,
              provenance, asag=None, consolidation="exact_equal_gain"):
        if not enabled:
            return (asag,)
        if asag is not None and (not isinstance(asag, krea2_nag.NAGSettings) or asag.asag is None):
            raise ValueError("Krea 2 Prompt Weighting: the asag input must come from Krea 2 ASAG Settings")
        try:
            metadata = semantic.metadata_of(semantic_conditioning)
        except semantic.SemanticUnsupported as exc:
            raise ValueError(f"Krea 2 Prompt Weighting: {exc}") from None
        if metadata is None:
            raise ValueError("Krea 2 Prompt Weighting: semantic_conditioning does not come from Krea 2 Weighted "
                             "Prompt Encode (or Semantic Text Encode with targets or inline weights); connect its "
                             "conditioning output")
        if not metadata.groups:
            # The weighted encoder's output for a prompt without weighted phrases: neutral. Overrides
            # cannot name any group, so non-empty ones are a configuration error.
            try:
                gains, overrides = semantic.parse_group_overrides(str(group_overrides))
            except semantic.SemanticUnsupported as exc:
                raise ValueError(f"Krea 2 Prompt Weighting: {exc}") from None
            if gains or overrides:
                raise ValueError("Krea 2 Prompt Weighting: group_overrides name groups, but the prompt has no "
                                 "weighted phrase")
            logger.info("Krea 2 prompt weighting: the prompt has no weighted phrase; the asag input is used "
                        "unchanged")
            return (asag,)
        try:
            token = build_token_guidance(metadata, mode="selective_log_odds", gain=1.0,
                                         group_overrides=group_overrides, stage_scope=stage_scope,
                                         mass_policy=mass_policy, diagnostics=diagnostics, provenance=provenance,
                                         consolidation=consolidation)
            if token.identity:
                logger.info("Krea 2 prompt weighting: every weighted group has gain 1; the asag input is used "
                            "unchanged")
                return (asag,)
            settings = _make_settings(token, asag, "partitioned_int8")
        except (semantic.SemanticUnsupported, krea2_asag.ASAGUnsupported) as exc:
            raise ValueError(f"Krea 2 Prompt Weighting: {exc}") from None
        logger.info("Krea 2 prompt weighting configured: %s", token.describe())
        return (settings,)


NODE_CLASS_MAPPINGS = {
    "Krea2SemanticTextEncode": Krea2SemanticTextEncode,
    "Krea2TokenGuidance": Krea2TokenGuidance,
    "Krea2WeightedPromptEncode": Krea2WeightedPromptEncode,
    "Krea2PromptWeighting": Krea2PromptWeighting,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "Krea2SemanticTextEncode": "Krea 2 Semantic Text Encode (Scale-Locked)",
    "Krea2TokenGuidance": "Krea 2 Token Guidance (Scale-Locked)",
    "Krea2WeightedPromptEncode": "Krea 2 Weighted Prompt Encode (Scale-Locked)",
    "Krea2PromptWeighting": "Krea 2 Prompt Weighting (Scale-Locked)",
}
