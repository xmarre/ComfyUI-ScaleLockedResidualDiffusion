"""ComfyUI nodes for Krea 2 semantic targets and selective token guidance.

``Krea 2 Semantic Text Encode`` encodes a prompt exactly as ``CLIPTextEncode``
does (``clip.tokenize`` then ``clip.encode_from_tokens_scheduled``) and
attaches the conditioning rows of named target phrases, resolved from the
same token sequence. ``Krea 2 Token Guidance`` adds per-group token gains to
a ``KREA2_ASAG`` configuration. See ``docs/krea2-semantic-guidance.md``.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import logging

import torch

from . import krea2_asag, krea2_nag
from . import krea2_semantic as semantic
from . import krea2_semantic_expand as _semantic_expand
from . import semantic_prompt
from . import semantic_lm
from . import semantic_server
from . import krea2_guidance_ops as ops

logger = logging.getLogger(__name__)
ASAG_TYPE = "KREA2_ASAG"
WILDCARD_PROVENANCE_TYPE = "WILDCARD_PROVENANCE"
_PROVENANCE_TOOLTIP = (
    "Optional: the wildcard_provenance output of the wildcard processor (for example Impact Wildcard Processor) "
    "whose processed text reaches text directly or through supported core routing nodes. Needed for wildcard "
    "targets ('action: __positions__'): each "
    "selects the tokens of that wildcard's expansions in this prompt, from the processor's own record of the "
    "expansion (never by searching for the text). A record of another text is rejected.")


def _control(value, kind):
    data = json.loads(value) if isinstance(value, str) else value
    if not isinstance(data, dict) or data.get("version") != 1 or data.get("kind") != kind:
        raise ValueError(f"Expected semantic {kind} v1. Update both extensions and reconnect the Text Box.")
    return data


# Versioned structured controls must not inherit future manual-widget defaults.
_SELECTION_V1_DEFAULTS = dict(case_sensitive=True, whole_word=True, occurrences="all",
                              counterfactual="none", replacement="", counterfactual_groups="", inline_weights=False)
_POLICY_V1_DEFAULTS = dict(enabled=True, mode="independent_residual", gain=1.0,
                           sigma_start=1.0, sigma_end=0.0, schedule="constant", stage_scope="inherit",
                           blocks="all", normalization="correction_l2", correction_limit=1.0,
                           budget="independent", mass_basis="adjusted", diagnostics=False,
                           execution="partitioned_int8", projection=False, orthogonal_retention=1.0,
                           parallel_retention=1.0, expansive_retention=1.0, contractive_retention=1.0,
                           partition_chunk_mb=256, mass_policy="coupled", consolidation="off",
                           provenance="off", strength=0.0, selective_route="auto",
                           residual_parameterization="gain", residual_coefficient=0.0)


def _validated_options(node, supplied, excluded, defaults):
    schema = node.INPUT_TYPES()
    fields = {**schema["required"], **schema["optional"]}
    if not isinstance(supplied, dict):
        raise ValueError("Semantic options must be an object")
    result = dict(defaults)
    for key, value in supplied.items():
        if key in excluded or key not in result or key not in fields:
            raise ValueError(f"Unsupported semantic v1 setting {key}; migrate the document explicitly")
        kind, *opts = fields[key]
        options = opts[0] if opts else {}
        if isinstance(kind, (tuple, list)):
            valid = value in kind
        elif kind in ("INT", "FLOAT"):
            valid = (type(value) in ((int,) if kind == "INT" else (float, int))
                     and options.get("min", -1e30) <= value <= options.get("max", 1e30))
        else:
            valid = type(value) is {"BOOLEAN": bool, "STRING": str}.get(kind)
        if not valid:
            raise ValueError(f"Invalid semantic setting {key}={value!r}")
    return {**result, **supplied}


def _selection_key(selection):
    return hashlib.sha256(json.dumps(selection, sort_keys=True).encode()).hexdigest()


def controlled_policy(node, conditioning, policy):
    data = _control(policy, "policy")
    selection = _control(data["selection"], "selection")
    opts = _validated_options(node, data["options"], {
        "semantic_conditioning", "asag", "semantic_policy", "groups", "group_gains", "group_strengths",
        "group_coefficients", "group_overrides"}, _POLICY_V1_DEFAULTS)
    by_name = {g["name"]: g for g in data["groups"]}
    names = {g["name"] for g in selection["groups"]}
    if (len(by_name) != len(data["groups"]) or len(names) != len(selection["groups"])
            or set(by_name) != names):
        raise ValueError("Semantic policy group mismatch")
    if type(data.get("include_inline", True)) is not bool:
        raise ValueError("Invalid inline selection flag")
    for item in by_name.values():
        if type(item["enabled"]) is not bool:
            raise ValueError("Invalid group enable flag")
        if not isinstance(item["overrides"], dict):
            raise ValueError("Semantic group overrides must be an object")
    metadata = semantic.metadata_of(conditioning)
    if metadata is None:
        if names or not conditioning:
            raise ValueError("Semantic policy expects annotated conditioning")
        return {"enabled": False}
    if metadata.selection_key != _selection_key(selection):
        raise ValueError("Semantic policy and conditioning belong to different selections")
    if names != {g.name for g in metadata.groups if g.source == "explicit"}:
        raise ValueError("Semantic policy names do not match resolved explicit groups")
    selected, lines = [], []
    signed = opts.get("mode") == "independent_residual" and opts.get("residual_parameterization") == "signed_coefficient"
    for resolved in metadata.groups:
        name = resolved.name
        item = by_name.get(name)
        if item is None:
            if data.get("include_inline", True):
                selected.append(name)
            continue
        if not item["enabled"]:
            continue
        selected.append(name)
        values = []
        for key, value in item["overrides"].items():
            if key not in semantic.GROUP_OVERRIDE_KEYS or not str(value) or any(c.isspace() for c in str(value)):
                raise ValueError(f"Invalid override {key}")
            if (signed and key in ("gain", "strength")) or (not signed and key == "coefficient"):
                continue
            values.append(f"{key}={value}")
        if values:
            lines.append(f"{name}: " + " ".join(values))
    return dict(opts, enabled=bool(selected) and opts.get("enabled", True), groups=",".join(selected),
                group_gains="", group_strengths="", group_coefficients="", group_overrides="\n".join(lines))


class Krea2SemanticTextEncode:
    """CLIPTextEncode for Krea 2 with tokenizer-aligned semantic targets."""

    CATEGORY = "conditioning/scale_locked"
    HAS_INTERMEDIATE_OUTPUT = True  # ComfyUI resends the displayed names when the node result is cached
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
                           "every subword token of every occurrence is selected. Shared rows compose the groups' effective parameters. "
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
                "tooltip": "Parse inline attention weights '(phrase:gain)' / '(phrase:+strength)' / "
                           "'(phrase:value@group)' from the text, remove the syntax before encoding and resolve "
                           "each annotation to its own tokens (see Krea 2 Weighted Prompt Encode). Literal "
                           "parentheses must then be written \\( and \\). Off: the text is encoded as written."}),
            "wildcard_provenance": (WILDCARD_PROVENANCE_TYPE, {"forceInput": True, "tooltip": _PROVENANCE_TOOLTIP}),
            "semantic_selection": ("SEMANTIC_SELECTION_V1", {"forceInput": True}),
            "semantic_expand": ("BOOLEAN", {"default": False,
                "tooltip": "Opt-in marked-phrase semantic expansion for Krea 2 Turbo. Wrap any number of phrases in "
                           "[[phrase]] (escape literal brackets as \\[[ and \\]]). Off: identical to existing "
                           "Krea 2 Semantic Text Encode with zero extra computation."}),
            "semantic_seed": ("INT", {"default": 0, "min": 0, "max": _semantic_expand.MAX_WIDGET_SEED,
                "control_after_generate": "fixed",
                "tooltip": "Seed of the choice for [[phrase]] markers, independent of the diffusion seed. A changed "
                           "seed encodes and samples again, also when semantic_expand is off, so the control "
                           "starts as fixed; increment takes the entries of the pool in turn."}),
            "expand_pool_mode": (list(_semantic_expand.POOL_MODES), {"default": "fixed_8", "advanced": True,
                "tooltip": "fixed_8: the seed selects from one pool of eight for each marker; two markers reach all 64 "
                           "pairs with seeds 0 to 63. anchored: seeds 0 to 7 as fixed_8, every other seed draws one new "
                           "answer behind the first pool; for random seeds. independent_blocks: every eight "
                           "seeds form a new pool, up to eight answers for a random seed. direct: draw once per "
                           "marker before retries, skipping pool construction. Names can recur across seeds."}),
            "expand_reject_duplicates": ("BOOLEAN", {"default": False, "advanced": True,
                "tooltip": "Retry up to twice when an answer repeats an earlier one of its pool. If no retry helps, "
                           "the repeated name is kept with a warning. Unusable answers are always replaced, also "
                           "when this is off. Off: the tested reference behavior."}),
            "expand_member_check": ("BOOLEAN", {"default": False, "advanced": True,
                "tooltip": "Ask the encoder yes/no whether each candidate belongs to the phrase and retry up to "
                           "three times when P(yes) < P(no), keeping the highest-scoring usable answer if none passes. "
                           "Adds ~48 ms per checked candidate (+~194 ms average cold across 22 pools; ~0.6-0.9 ms warm cache) and warns when exhausted. Off: the tested reference behavior."}),
        }, "hidden": _GRAPH_HIDDEN}

    def encode(self, clip, text, targets, case_sensitive, whole_word, occurrences, counterfactual, replacement,
               counterfactual_groups="", inline_weights=False, wildcard_provenance=None, prompt=None,
               unique_id=None, semantic_selection=None, semantic_expand=False, semantic_seed=0,
               expand_pool_mode="fixed_8", expand_reject_duplicates=False, expand_member_check=False):
        if semantic_selection is not None:
            selection = _control(semantic_selection, "selection")
            options = _validated_options(self, selection["options"], {
                "text", "targets", "clip", "wildcard_provenance", "semantic_selection",
                "semantic_expand", "semantic_seed", "expand_pool_mode", "expand_reject_duplicates",
                "expand_member_check"},
                _SELECTION_V1_DEFAULTS)
            result = encode_semantic(clip, text, selection=selection, wildcard_provenance=wildcard_provenance,
                                     graph=(prompt, unique_id), semantic_expand=semantic_expand,
                                     semantic_seed=semantic_seed, expand_pool_mode=expand_pool_mode,
                                     expand_reject_duplicates=expand_reject_duplicates,
                                     expand_member_check=expand_member_check, **options)
            shown = self._shown(result[2], semantic_expand)
            return {"result": result[:3], "ui": {"semantic_report": [result[2]], "semantic_expansion": shown.get("semantic_expansion", [])}}
        result = encode_semantic(clip, text, targets, case_sensitive=case_sensitive, whole_word=whole_word,
                                 occurrences=occurrences, counterfactual=counterfactual, replacement=replacement,
                                 counterfactual_groups=counterfactual_groups, inline_weights=inline_weights,
                                 wildcard_provenance=wildcard_provenance, label="Krea 2 Semantic Text Encode",
                                 graph=(prompt, unique_id), semantic_expand=semantic_expand,
                                 semantic_seed=semantic_seed, expand_pool_mode=expand_pool_mode,
                                 expand_reject_duplicates=expand_reject_duplicates,
                                 expand_member_check=expand_member_check)
        shown = self._shown(result[2], semantic_expand)
        return {"result": result[:3], "ui": shown} if shown else result[:3]

    @staticmethod
    def _shown(report, semantic_expand):
        """The expansion lines that the node displays."""
        return {"semantic_expansion": json.loads(report)["semantic_expansion"]["summary"]} if semantic_expand else {}


# The executed workflow graph and this node's id: the producer binding of a wildcard expansion record.
_GRAPH_HIDDEN = {"prompt": "PROMPT", "unique_id": "UNIQUE_ID"}


def _is_link(value) -> bool:
    return isinstance(value, (list, tuple)) and len(value) == 2 and isinstance(value[0], (str, int)) \
        and type(value[1]) is int


def wildcard_route(graph, label: str):
    """Prove the selected text route from the provenance producer.

    Returns (producer, literal prefix, literal suffix). Only audited core string
    operations are interpreted. A switch selector must be a boolean literal or
    a core PrimitiveBoolean chain; guessing from identical text or traversing
    an inactive branch cannot establish origin. No node is executed here.
    """
    prompt, unique_id = graph if graph else (None, None)
    if not isinstance(prompt, dict) or unique_id is None:
        return (), "", ""
    node = prompt.get(str(unique_id))
    if not isinstance(node, dict):
        return (), "", ""
    inputs = node.get("inputs", {})
    source, text = inputs.get("wildcard_provenance"), inputs.get("text")
    if not _is_link(source):
        return (), "", ""
    if not _is_link(text):
        raise ValueError(f"{label}: wildcard_provenance is connected but text is not linked; connect the processed "
                         "text output of the same wildcard processor to text")
    producer_id = str(source[0])
    producer_type = prompt.get(producer_id, {}).get("class_type", "")

    def visit(value, seen):
        if not _is_link(value):
            if isinstance(value, str) or type(value) is bool:
                return value
            raise ValueError("missing or unsupported literal input")
        nid, slot = str(value[0]), value[1]
        if nid in seen or len(seen) >= 128:
            raise ValueError("cyclic or excessively deep text route")
        if nid == producer_id:
            if slot == source[1] or (producer_type == "ImpactWildcardProcessor" and (slot, source[1]) != (0, 1)):
                raise ValueError("incorrect wildcard processor output slots")
            return ("", "")
        if slot != 0:
            raise ValueError(f"unsupported output slot {slot} of node {nid}")
        entry = prompt.get(nid, {})
        kind, args = entry.get("class_type"), entry.get("inputs", {})
        seen = seen | {nid}
        if kind in ("PrimitiveString", "PrimitiveStringMultiline", "PrimitiveBoolean"):
            result = visit(args.get("value"), seen)
            if kind == "PrimitiveBoolean":
                if type(result) is not bool:
                    raise ValueError("PrimitiveBoolean selector is not a statically known boolean")
            elif not isinstance(result, (str, tuple)):
                raise ValueError("string primitive input is not a string")
            return result
        if kind == "PreviewAny":
            result = visit(args.get("source"), seen)
            if not isinstance(result, (str, tuple)):
                raise ValueError("PreviewAny is only supported for unchanged string inputs")
            return result
        if kind == "ComfySwitchNode":
            selected = visit(args.get("switch"), seen)
            if type(selected) is not bool:
                raise ValueError(f"switch {nid} selector is not a statically known boolean")
            return visit(args.get("on_true" if selected else "on_false"), seen)
        if kind == "StringConcatenate":
            a = visit(args.get("string_a"), seen)
            b = visit(args.get("string_b"), seen)
            delimiter = visit(args.get("delimiter", ""), seen)
            if not isinstance(delimiter, str):
                raise ValueError("concatenation delimiter is not a known literal string")
            if isinstance(a, str) and isinstance(b, str):
                return a + delimiter + b
            if isinstance(a, tuple) and isinstance(b, str):
                return a[0], a[1] + delimiter + b
            if isinstance(a, str) and isinstance(b, tuple):
                return a + delimiter + b[0], b[1]
            raise ValueError("concatenation must contain the producer exactly once and only known literal additions")
        raise ValueError(f"unsupported or foreign node {nid} ({kind or '?'}) on the selected text route")

    try:
        result = visit(text, frozenset())
        if not isinstance(result, tuple):
            raise ValueError("selected text route does not originate from the provenance producer")
    except ValueError as exc:
        text_type = prompt.get(str(text[0]), {}).get("class_type", "?")
        raise ValueError(
            f"{label}: text comes from node {text[0]} ({text_type}) but wildcard_provenance from node "
            f"{source[0]} ({producer_type or '?'}); cannot prove the same producer execution: {exc}. "
            "Use the same processor's text through supported routing nodes; arbitrary text rewrites "
            "require new provenance") from None
    return (producer_id, str(producer_type)), result[0], result[1]


def wildcard_producer(graph, label: str):
    """Return the verified producer identity (without the text-route additions)."""
    return wildcard_route(graph, label)[0]


def routed_wildcard_provenance(record, text, graph, label):
    producer, prefix, suffix = wildcard_route(graph, label)
    if not isinstance(text, str):
        raise semantic.SemanticUnsupported("wildcard provenance requires a string text input")
    if len(text) < len(prefix) + len(suffix) or not text.startswith(prefix) or not text.endswith(suffix):
        raise semantic.SemanticUnsupported("received text does not match the verified wildcard routing additions")
    end = len(text) - len(suffix)
    original = text[len(prefix):end]
    verified = replace(semantic.parse_wildcard_provenance(record, original), producer=producer)
    if prefix or suffix:
        verified = replace(verified, expansions=tuple(
            replace(e, start=e.start + len(prefix), end=e.end + len(prefix)) for e in verified.expansions),
            routed_text_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
            routed_offset=len(prefix))
    return verified


def encode_semantic(clip, text, targets="", *, case_sensitive=True, whole_word=True, occurrences="all",
                    counterfactual="none", replacement="", counterfactual_groups="", inline_weights=False,
                    label="Krea 2 Semantic Text Encode", neutral_metadata=False, wildcard_provenance=None,
                    graph=None, selection=None, semantic_expand_cfg=None, semantic_expand=False,
                    semantic_seed=0, expand_pool_mode="fixed_8", expand_reject_duplicates=False,
                    expand_member_check=False):
    """``(conditioning, counterfactual or None, targets_json, clean prompt)`` of one prompt.

    The single implementation behind both encode nodes. With ``inline_weights`` the inline annotations
    are parsed from the received text, removed, and the clean prompt is encoded exactly as
    ``CLIPTextEncode`` encodes it; annotations resolve to their own character spans and explicit
    ``targets`` are matched in the clean prompt. Without targets or annotations the conditioning is
    the plain encoding of the (clean) prompt; with ``neutral_metadata`` it then carries group-less
    metadata (the weighted encoder's marker of an intentionally unweighted prompt).

    ``wildcard_provenance`` is the expansion record of the original wildcard processor. The executed
    ``graph`` (``(prompt, unique_id)`` from hidden inputs) proves the selected route from that
    processor; any known literal additions are checked against the received text and original
    expansion spans are mapped into it before token alignment.
    """
    if clip is None:
        raise RuntimeError(f"{label}: the CLIP input is invalid (no text encoder loaded)")
    original_prompt = text
    inline = None
    annotated = ""
    wildcards = mapping = None
    expand_report = None
    inline_text = False  # ``text`` is the clean prompt of a parsed inline grammar
    generated = ()  # tokenized-text spans of the inserted names
    expand_cfg = semantic_expand_cfg
    if expand_cfg is None and semantic_expand:
        expand_cfg = _semantic_expand.ExpandConfig(
            enabled=True,
            semantic_seed=semantic_seed,
            pool_mode=expand_pool_mode,
            reject_duplicates=expand_reject_duplicates,
            member_check=expand_member_check,
        )
    try:
        groups = semantic.parse_targets(targets)
        if wildcard_provenance is not None:
            wildcards = routed_wildcard_provenance(wildcard_provenance, text, graph, label)
            if not wildcards.producer:
                logger.info("%s: the wildcard record's producer node could not be identified in the executed "
                            "graph; it is verified against the text only", label)
        bounds = ()
        if selection is not None:
            groups, bounds = semantic.authored_groups(selection, text, wildcards, wildcard_provenance)
        if inline_weights or wildcards is not None or bounds:
            inline, mapping = semantic.wildcard_mapping(text, wildcards, inline_weights,
                                                        reserved=[g.name for g in groups], extra_bounds=bounds)
        if inline is not None:
            text, annotated, inline_text = inline.clean, inline.annotated, True
            if not inline.annotations:
                inline = None
    except semantic.SemanticUnsupported as exc:
        raise ValueError(f"{label}: {exc}") from None
    if expand_cfg is not None and expand_cfg.enabled:
        # Before this point ``mapping`` leads to tokenized text. Without inline weights ``text`` is still the
        # received prompt, so its own positions are used and converted once, after the insertion.
        source_map = mapping if inline_text else (lambda k: k)
        protected_wild = () if wildcards is None else tuple(
            (a, b) for a, b in ((source_map(e.start), source_map(e.end)) for e in wildcards.expansions)
            if a is not None and b is not None)
        try:
            tokens, text, expand_report = _semantic_expand.resolve_and_tokenize(
                clip, text, expand_cfg, protected_spans=protected_wild,
            )
        except ValueError as exc:
            raise ValueError(f"{label}: {exc}") from None
        if expand_report.boundary_map:
            bmap, ins = expand_report.boundary_map, expand_report.insertions

            def moved(start, end, expand):
                return _semantic_expand.remap_spans([(bmap[start], bmap[end])], ins, expand_containing=expand)[0]

            if inline is not None:
                annotations = []
                for a in inline.annotations:
                    start, end = moved(a.start, a.end, True)
                    annotations.append(replace(a, start=start, end=end, phrase=text[start:end]))
                inline = replace(inline, clean=text, annotations=tuple(annotations), boundaries=tuple(
                    None if b is None else moved(b, b, False)[0] for b in inline.boundaries))
            try:
                to_tokenized = semantic.tokenized_map(text)
                if mapping is not None:
                    # A wildcard text or selection directly behind a marker starts after the added name.
                    chosen = [tuple(map(source_map, s[2])) for g in groups for s in g.selectors if s[2] is not None]
                    chosen = [*protected_wild, *(s for s in chosen if None not in s)]
                    starts = {a for a, b in chosen if a < b} - {b for _, b in chosen}

                    def mapping(k, _source=source_map):
                        at = _source(k)
                        return None if at is None else to_tokenized(moved(at, at + (at in starts), False)[0])
                generated = tuple(tuple(map(to_tokenized, e.candidate_span))
                                  for e in expand_report.entries if not e.falls_back)
            except semantic.SemanticUnsupported as exc:
                raise ValueError(f"{label}: {exc}") from None
        for w in expand_report.warnings:
            logger.warning("%s: %s", label, w)
    else:
        if not neutral_metadata and _semantic_expand.has_markers(text):
            logger.warning("%s: the prompt contains [[...]] but semantic_expand is off; the brackets are encoded "
                           "as text. Remove them for a comparison without expansion", label)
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
        plain_report = {"targets": [], "prompt": text}
        if expand_report is not None:
            plain_report["original_prompt"] = original_prompt
            plain_report["semantic_expansion"] = expand_report.to_dict()
        return (conditioning, None, json.dumps(plain_report, indent=1 if expand_report is not None else None), text)
    try:
        metadata = semantic.resolve(clip.tokenizer, tokens, text, groups, case_sensitive=case_sensitive,
                                    whole_word=whole_word, occurrences=occurrences, inline=inline,
                                    wildcards=wildcards, mapping=mapping, generated=generated)
        if selection is not None:
            metadata = replace(metadata, selection_key=_selection_key(selection))
        conditioning, metadata = semantic.attach(conditioning, metadata)
    except semantic.SemanticUnsupported as exc:
        split = (". A name was added behind each marked phrase, so a target cannot reach across the end of a marker"
                 if generated and "does not occur in the prompt" in str(exc) else "")
        raise ValueError(f"{label}: {exc}{split}") from None
    report = metadata.describe()
    if selection is not None:
        report["aligned_prompt"] = semantic._nfc(semantic._escape_roundtrip(text))
    if expand_report is not None:
        report["original_prompt"] = original_prompt
        report["semantic_expansion"] = expand_report.to_dict()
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
        # The counterfactual keeps the inserted token ids, so that only the edit separates the two prompts.
        other_tokens = (clip.tokenize(edited) if expand_report is None else
                        _semantic_expand.tokenize_edited(clip, edited, edits, expand_report))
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
        value = "" if group.gain is None else ", " + semantic.describe_request(group.request or ("gain", group.gain))
        expansions = [o for o in group.occurrences if o.wildcard is not None]
        logger.info("Krea 2 semantic target %s (%s%s): %d token(s) %s at conditioning rows %s (%d occurrence(s)%s)",
                    group.name, group.source, value, len(group.rows), list(group.pieces), list(group.rows),
                    len(group.occurrences),
                    "" if not expansions else "; wildcard expansions " + ", ".join(
                        f"{o.wildcard[0]}#{o.wildcard[1]}={o.phrase!r}" for o in expansions))
    return (conditioning, other, json.dumps(report, indent=1), text)


def _parse_values(text: str, field: str, kind: str) -> dict:
    """``{name: (kind, value)}`` from ``name=value`` entries separated by commas or lines."""
    out = {}
    for line in (l.strip() for l in str(text).replace(",", "\n").splitlines()):
        if not line:
            continue
        name, sep, value = line.partition("=")
        if not sep:
            raise ValueError(f"{field} entry {line!r} must be name={kind}")
        try:
            number = float(value)
        except ValueError:
            raise ValueError(f"{field} entry {line!r}: {value!r} is not a number") from None
        if name.strip() in out:
            raise ValueError(f"{field}: group {name.strip()!r} is listed twice")
        out[name.strip()] = (kind, number)
    return out


def _parse_gains(text: str) -> dict:
    """``{name: gain}`` of ``group_gains`` (attention-odds gains, as always)."""
    return {name: value for name, (_, value) in _parse_values(text, "group_gains", "gain").items()}


def build_token_guidance(metadata, *, mode, gain, group_gains="", groups="", group_overrides="", strength=0.0,
                         group_strengths="", residual_parameterization="gain", residual_coefficient=0.0,
                         group_coefficients="", **fields):
    """TokenGuidanceConfig for the groups of ``metadata`` (all, or the comma-separated ``groups``).

    Attention-odds parameterization (selective_log_odds, and independent_residual with
    residual_parameterization=gain), per group, one source each (conflicts rejected): an explicit group
    value (``group_gains``, ``group_strengths``, or ``gain=`` / ``strength=`` in ``group_overrides``; a
    group may appear in only one of them) > the group's inline annotation > the node default (``gain``,
    or ``strength`` when it is not 0; a gain other than 1 together with a strength other than 0 is
    rejected). A strength s is the gain 2 ** s.

    residual_parameterization=signed_coefficient: each group's residual coefficient from
    ``group_coefficients`` or ``coefficient=`` in ``group_overrides`` > ``residual_coefficient``; gains and
    strengths are rejected (inline annotation values do not apply and are reported as inactive).
    """
    names = [g.strip() for g in str(groups).split(",") if g.strip()] or [g.name for g in metadata.groups]
    for name in names:
        metadata.group(name)
    sources = (("group_gains", _parse_values(group_gains, "group_gains", "gain")),
               ("group_strengths", _parse_values(group_strengths, "group_strengths", "strength")),
               ("group_coefficients", _parse_values(group_coefficients, "group_coefficients", "coefficient")))
    try:
        override_values, overrides = semantic.parse_group_values(str(group_overrides))
    except semantic.SemanticUnsupported as exc:
        raise ValueError(str(exc)) from None
    explicit, origin = {}, {}
    for label, values in sources + (("group_overrides", override_values),):
        for name, value in values.items():
            if name in explicit:
                raise ValueError(f"group {name!r} has a value in both {origin[name]} and {label}")
            explicit[name], origin[name] = value, label
    unknown = sorted((set(explicit) | {o.name for o in overrides}) - set(names))
    if unknown:
        raise ValueError("group_gains / group_strengths / group_coefficients / group_overrides name groups that "
                         f"are not selected: {', '.join(unknown)}")
    coefficients = residual_parameterization == "signed_coefficient"
    try:
        if coefficients:
            given = sorted(n for n, (kind, _) in explicit.items() if kind != "coefficient")
            if given or gain != 1.0 or strength != 0.0:
                raise ValueError(
                    "residual_parameterization=signed_coefficient takes residual coefficients (residual_coefficient, "
                    "group_coefficients, coefficient=): gains and strengths do not apply"
                    + (f" (given for {', '.join(given)})" if given else " (set gain 1 and strength 0)"))
            default = ("coefficient", float(residual_coefficient))
        else:
            given = sorted(n for n, (kind, _) in explicit.items() if kind == "coefficient")
            if given or residual_coefficient != 0.0:
                raise ValueError(
                    "residual coefficients apply with mode=independent_residual and "
                    "residual_parameterization=signed_coefficient"
                    + (f" (given for {', '.join(given)})" if given else " (set residual_coefficient 0)"))
            if strength != 0.0 and gain != 1.0:
                raise ValueError(f"give the default as a gain or as a strength, not both (gain {gain:g}, "
                                 f"strength {strength:g})")
            default = ("strength", float(strength)) if strength != 0.0 else ("gain", float(gain))
    except semantic.SemanticUnsupported as exc:
        raise ValueError(str(exc)) from None

    inactive = []

    def value_of(name):
        if name in explicit:
            return explicit[name]
        group = metadata.group(name)
        if group.gain is not None:
            if not coefficients:
                return group.request or ("gain", group.gain)
            if group.gain != 1.0:
                inactive.append(name)
        return default

    def resolved(request):
        kind, value = request
        if kind == "strength":
            return semantic.gain_of_strength(value, "strength")
        if kind == "gain":
            return semantic.check_gain(value, "gain")
        return value

    selected, requests = [], []
    try:
        for name in names:
            request = value_of(name)
            selected.append((name, metadata.group(name).rows, resolved(request)))
            requests.append((name,) + tuple(request))
    except semantic.SemanticUnsupported as exc:
        raise ValueError(f"group {name!r}: {exc}") from None
    if inactive:
        logger.info("Krea 2 token guidance: inline values of %s are inactive with "
                    "residual_parameterization=signed_coefficient (coefficients apply)", ", ".join(inactive))
    return semantic.TokenGuidanceConfig(mode=mode, groups=tuple(selected), metadata=metadata,
                                        group_overrides=overrides, requests=tuple(requests),
                                        residual_parameterization=residual_parameterization, **fields)


_GROUP_OVERRIDES_TOOLTIP = (
    "Optional per-group settings, one line per group: 'name: key=value ...'. Keys: gain (attention-odds gain, "
    "1 = neutral), strength (signed strength s = log2(gain), 0 = neutral), coefficient (signed residual "
    "coefficient), stage (a stage scope), sigma_start, sigma_end, schedule, blocks (block selection without "
    "spaces). Unlisted keys inherit the shared settings. Examples: 'skin: stage=refinement_only', "
    "'framing: sigma_start=1 sigma_end=0.6', 'background: strength=-3'.")
_ROUTE_TOOLTIP = (
    "selective_log_odds evaluation. auto: the subtraction rewrite where every effective gain is >= 0.5 (the "
    "earlier evaluation, unchanged output), log-space recombination of the complement and group partitions "
    "where some effective gain is lower (exact for strong attenuation). logsumexp: the recombination for every "
    "guided block. Both are exact; they differ only in floating-point rounding.")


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
                    "tooltip": "Attention-odds gain of every selected group (1 = neutral: the exact previous path; "
                               "> 1 amplifies, < 1 attenuates). For a signed log2 control use strength."}),
                "group_gains": ("STRING", {"default": "",
                    "tooltip": "Per-group attention-odds gains replacing gain: 'name=1.15, other=0.5'. For signed "
                               "strengths use group_strengths."}),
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
                               "launches; equal up to kernel rounding). off: one partition per group or disjoint overlap region."}),
                "provenance": (list(semantic.PROVENANCE_MODES), {"default": "off",
                    "tooltip": "Experimental provenance of every guided pass (prompts, resolved rows, effective "
                               "configuration, stage, resolution, sigmas, attention route, implementation "
                               "digest): log, or log and a JSON file under the output folder."}),
            },
            "optional": {
                "asag": (ASAG_TYPE, {"tooltip": "Krea 2 ASAG Settings (optionally with Stage Overrides). "
                                                "Without it token guidance runs alone (stage_scope inherit = all)."}),
                "strength": ("FLOAT", {"default": 0.0, "min": semantic.STRENGTH_RANGE[0],
                                       "max": semantic.STRENGTH_RANGE[1], "step": 0.25,
                    "tooltip": "Signed strength of every selected group in place of gain: gain = 2 ** strength "
                               "(0 = neutral, +1 doubles the attention odds, -2 quarters them). Use with gain 1."}),
                "group_strengths": ("STRING", {"default": "",
                    "tooltip": "Per-group signed strengths: 'subject=+2, background=-3' (gain 2 ** strength). A "
                               "group may have a value in only one of group_gains, group_strengths and "
                               "group_overrides."}),
                "selective_route": (list(semantic.SELECTIVE_ROUTES), {"default": "auto", "advanced": True,
                    "tooltip": _ROUTE_TOOLTIP}),
                "residual_parameterization": (list(semantic.RESIDUAL_PARAMETERIZATIONS), {"default": "gain",
                    "advanced": True,
                    "tooltip": "independent_residual coefficient of each group. gain: g - 1 (> -1 for every gain, "
                               "so attenuation cannot reverse the residual). signed_coefficient: the residual "
                               "sum_k c_k m_k (H_k - I) with signed coefficients c_k from residual_coefficient / "
                               "group_coefficients (0 = neutral; negative subtracts the group's feature "
                               "direction)."}),
                "residual_coefficient": ("FLOAT", {"default": 0.0, "min": semantic.RESIDUAL_COEFFICIENT_RANGE[0],
                                                   "max": semantic.RESIDUAL_COEFFICIENT_RANGE[1], "step": 0.05,
                                                   "advanced": True,
                    "tooltip": "residual_parameterization=signed_coefficient: coefficient of every selected group "
                               "(0 = neutral)."}),
                "group_coefficients": ("STRING", {"default": "", "advanced": True,
                    "tooltip": "residual_parameterization=signed_coefficient: per-group coefficients "
                               "'subject=0.5, background=-1'."}),
                "semantic_policy": ("SEMANTIC_POLICY_V1", {"forceInput": True}),
            },
        }

    def apply(self, semantic_conditioning, enabled, mode, gain, group_gains, groups, sigma_start, sigma_end,
              schedule, stage_scope, blocks, normalization, correction_limit, budget, mass_basis, diagnostics,
              execution, projection=False, orthogonal_retention=1.0, parallel_retention=1.0,
              expansive_retention=1.0, contractive_retention=1.0,
              partition_chunk_mb=semantic.PARTITION_CHUNK_MB, group_overrides="", mass_policy="coupled",
              consolidation="off", provenance="off", asag=None, strength=0.0, group_strengths="",
              selective_route="auto", residual_parameterization="gain", residual_coefficient=0.0,
              group_coefficients="", semantic_policy=None):
        if semantic_policy is not None:
            values = locals().copy()
            for key in ("self", "semantic_policy"):
                del values[key]
            values.update(controlled_policy(self, semantic_conditioning, semantic_policy))
            result = self.apply(**values)
            info = {"enabled": values["enabled"], "selected": values["groups"] if values["enabled"] else ""}
            if values["enabled"]:
                settings = result[0]
                token = settings.asag.token_guidance
                info["effective"] = token.describe()
                info["eligible"] = {
                    role: [name for (name, _, _), schedule in zip(token.active_groups, token.active_schedules)
                           if semantic._stage_enabled(schedule.stage_scope, role, settings.asag_stage_enabled(role))]
                    for role in krea2_nag.STAGES}
                info["execution"] = settings.asag.execution
                if token.mode == "selective_log_odds":
                    info["composition"] = "Shared rows multiply odds only for simultaneous, fully active gains."
            return {"result": result, "ui": {"semantic_settings": [json.dumps(info, indent=2)]}}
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
        if selective_route != "auto" and mode != "selective_log_odds":
            inactive.append(f"selective_route={selective_route} (needs mode=selective_log_odds)")
            selective_route = "auto"
        if residual_parameterization != "gain" and mode != "independent_residual":
            inactive.append(f"residual_parameterization={residual_parameterization} (needs "
                            "mode=independent_residual)")
            residual_parameterization = "gain"
        if residual_parameterization == "gain":
            if residual_coefficient != 0.0 or str(group_coefficients).strip():
                inactive.append("residual_coefficient / group_coefficients (need mode=independent_residual and "
                                "residual_parameterization=signed_coefficient)")
                residual_coefficient, group_coefficients = 0.0, ""
        elif gain != 1.0 or strength != 0.0 or str(group_gains).strip() or str(group_strengths).strip():
            inactive.append("gain / strength / group_gains / group_strengths (residual_parameterization="
                            "signed_coefficient takes residual coefficients)")
            gain, strength, group_gains, group_strengths = 1.0, 0.0, "", ""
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
                mass_policy=mass_policy, consolidation=consolidation, provenance=provenance,
                strength=float(strength), group_strengths=group_strengths, selective_route=selective_route,
                residual_parameterization=residual_parameterization,
                residual_coefficient=float(residual_coefficient), group_coefficients=group_coefficients)
            settings = _make_settings(token, asag, execution)
        except (ValueError, semantic.SemanticUnsupported, krea2_asag.ASAGUnsupported) as exc:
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
                           "'(phrase:+strength)' / '(phrase:-strength)' gives a signed strength (gain 2 ** "
                           "strength); '(phrase:value@name)' adds it to group 'name'. Gains are attention-odds "
                           f"multipliers in [{semantic.GAIN_RANGE[0]:g}, {semantic.GAIN_RANGE[1]:g}] (1 = neutral), "
                           "strengths in [-8, +8] (0 = neutral), applied by Krea 2 Prompt Weighting / Token "
                           "Guidance. Write literal parentheses as \\( and \\). The syntax is removed before "
                           "encoding: the conditioning is CLIPTextEncode's for the clean prompt."}),
        }, "optional": {
            "targets": ("STRING", {"multiline": True, "default": "",
                "tooltip": "Optional explicit target groups ('name: phrase | __wildcard__'), matched in the clean "
                           "prompt (every whole-word occurrence; a wildcard reference selects its expansions); "
                           "shared rows compose the groups' effective parameters."}),
            "wildcard_provenance": (WILDCARD_PROVENANCE_TYPE, {"forceInput": True, "tooltip": _PROVENANCE_TOOLTIP}),
        }, "hidden": _GRAPH_HIDDEN}

    def encode(self, clip, text, targets="", wildcard_provenance=None, prompt=None, unique_id=None):
        conditioning, _, report, clean = encode_semantic(clip, text, targets, inline_weights=True,
                                                         label="Krea 2 Weighted Prompt Encode",
                                                         neutral_metadata=True,
                                                         wildcard_provenance=wildcard_provenance,
                                                         graph=(prompt, unique_id))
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
                               "partition per group or disjoint overlap region (per-partition diagnostics)."}),
                "selective_route": (list(semantic.SELECTIVE_ROUTES), {"default": "auto", "advanced": True,
                    "tooltip": _ROUTE_TOOLTIP}),
            },
        }

    def apply(self, semantic_conditioning, enabled, stage_scope, group_overrides, mass_policy, diagnostics,
              provenance, asag=None, consolidation="exact_equal_gain", selective_route="auto"):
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
                gains, overrides = semantic.parse_group_values(str(group_overrides))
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
                                         consolidation=consolidation, selective_route=selective_route)
            if token.identity:
                logger.info("Krea 2 prompt weighting: every weighted group has gain 1; the asag input is used "
                            "unchanged")
                return (asag,)
            settings = _make_settings(token, asag, "partitioned_int8")
        except (ValueError, semantic.SemanticUnsupported, krea2_asag.ASAGUnsupported) as exc:
            raise ValueError(f"Krea 2 Prompt Weighting: {exc}") from None
        logger.info("Krea 2 prompt weighting configured: %s", token.describe())
        return (settings,)


class Krea2SemanticPrompt:
    """Resolve markers with a language model and leave downstream tokenization to the consumer."""

    CATEGORY = "conditioning/scale_locked"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("expanded_text", "resolver_report_json")
    FUNCTION = "expand"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "text": ("STRING", {"forceInput": True}),
            "resolver_clip": (f"CLIP,{semantic_server.SOCKET_TYPE}", {"lazy": True, "tooltip":
                "The language model: a Resolver Server, or a CLIP whose text encoder is a complete autoregressive language model: token embeddings, all layers, final "
                "norm and output projection. The type of the CLIP loader does not matter as long as it loads the model."}),
            "semantic_expand": ("BOOLEAN", {"default": True, "tooltip": "Off passes the input through verbatim."}),
            "semantic_seed": ("INT", {"default": 0, "min": 0, "max": _semantic_expand.MAX_WIDGET_SEED,
                                      "control_after_generate": True}),
            "expand_pool_mode": (list(_semantic_expand.POOL_MODES), {"default": "direct",
                                        "tooltip": "Direct draws once per marker before recovery. Other modes select category pools and script seed slots."}),
            "expand_reject_duplicates": ("BOOLEAN", {"default": False,
                "tooltip": "Retry duplicate names in a category pool. Repeated categories enable this automatically."}),
            "expand_member_check": ("BOOLEAN", {"default": False,
                "tooltip": "Check category membership with the resolver. Applies to category names only."}),
        }, "optional": {
            "system_prompt": ("STRING", {"default": "", "multiline": True, "dynamicPrompts": False, "tooltip":
                "Your instructions for the language model, for example style, setting or tone. They come before the built-in "
                "instructions, which keep the answer format. Empty uses only the built-in instructions."}),
        }}

    def check_lazy_status(self, text, semantic_expand, resolver_clip=None, **kwargs):
        if semantic_expand and resolver_clip is None and semantic_prompt.prepare(text)[1].markers:
            return ["resolver_clip"]
        return []

    def expand(self, text, semantic_expand, semantic_seed, expand_pool_mode,
               expand_reject_duplicates=False, expand_member_check=False, resolver_clip=None,
               system_prompt=""):
        cfg = _semantic_expand.ExpandConfig(
            enabled=semantic_expand, semantic_seed=semantic_seed, pool_mode=expand_pool_mode,
            reject_duplicates=expand_reject_duplicates, member_check=expand_member_check,
        )
        return semantic_prompt.resolve(resolver_clip, text, cfg, system_prompt)


class SemanticResolverLoader:
    """Load a language model whose text encoder file was saved without its output projection."""

    CATEGORY = "loaders/scale_locked"
    RETURN_TYPES = ("CLIP",)
    RETURN_NAMES = ("resolver_clip",)
    FUNCTION = "load"
    DESCRIPTION = ("Adds lm_head.weight of another file to a text encoder, for models that do not share it with the input "
                   "embedding. Use the projection of the same model or of the model it was derived from.")

    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths

        files = folder_paths.get_filename_list("text_encoders")
        return {"required": {
            "clip_name": (files, {"tooltip": "Text encoder file with the embeddings and layers of the language model."}),
            "projection_name": (files, {"tooltip": "File with lm_head.weight. Only this tensor and its quantization data are used."}),
        }, "optional": {"device": (["default", "cpu"], {"advanced": True})}}

    def load(self, clip_name, projection_name, device="default"):
        import folder_paths

        options = {}
        if device == "cpu":
            options["load_device"] = options["offload_device"] = torch.device("cpu")
        paths = [folder_paths.get_full_path_or_raise("text_encoders", name) for name in (clip_name, projection_name)]
        return (semantic_lm.load_with_projection(*paths, embedding_directory=folder_paths.get_folder_paths("embeddings"),
                                                 model_options=options),)


class SemanticResolverServer:
    """Use a running language model server for the semantic prompt."""

    CATEGORY = "loaders/scale_locked"
    RETURN_TYPES = (semantic_server.SOCKET_TYPE,)
    RETURN_NAMES = ("resolver_server",)
    FUNCTION = "connect"
    DESCRIPTION = ("Connects 'Semantic Prompt (Language Model Resolver)' to an OpenAI-compatible chat server such as Basalt, "
                   "llama.cpp or LM Studio. The server keeps its model loaded; ComfyUI does not manage that memory.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "base_url": ("STRING", {"default": "http://127.0.0.1:8081/v1", "tooltip":
                "API address of the server. Only this computer and private network addresses are allowed."}),
            "model": ("STRING", {"default": "", "tooltip":
                "Model name for the server. Empty uses the model that the server reports, if there is only one."}),
            "reasoning": (list(semantic_server.REASONING), {"default": "off", "tooltip":
                "Off asks the server for direct answers (enable_thinking: false). Short inserts do not need reasoning, and it "
                "multiplies the time of every marker."}),
            "max_tokens": ("INT", {"default": 2048, "min": 64, "max": 32768, "step": 64, "tooltip":
                "Limit of one answer, reasoning included. Raise it if the model reasons."}),
        }}

    def connect(self, base_url, model, reasoning, max_tokens):
        return (semantic_server.Server(semantic_server.normalize_url(base_url), model.strip(), reasoning, max_tokens),)


NODE_CLASS_MAPPINGS = {
    "Krea2SemanticPrompt": Krea2SemanticPrompt,
    "SemanticResolverServer": SemanticResolverServer,
    "SemanticResolverLoader": SemanticResolverLoader,
    "Krea2SemanticTextEncode": Krea2SemanticTextEncode,
    "Krea2TokenGuidance": Krea2TokenGuidance,
    "Krea2WeightedPromptEncode": Krea2WeightedPromptEncode,
    "Krea2PromptWeighting": Krea2PromptWeighting,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "Krea2SemanticPrompt": "Semantic Prompt (Language Model Resolver)",
    "SemanticResolverServer": "Resolver Server (OpenAI API)",
    "SemanticResolverLoader": "Load Resolver CLIP (Output Projection)",
    "Krea2SemanticTextEncode": "Krea 2 Semantic Text Encode (Scale-Locked)",
    "Krea2TokenGuidance": "Krea 2 Token Guidance (Scale-Locked)",
    "Krea2WeightedPromptEncode": "Krea 2 Weighted Prompt Encode (Scale-Locked)",
    "Krea2PromptWeighting": "Krea 2 Prompt Weighting (Scale-Locked)",
}
