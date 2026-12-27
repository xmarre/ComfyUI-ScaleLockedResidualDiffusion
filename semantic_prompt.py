"""String transport for video prompts. Only the consumer creates conditioning."""
import hashlib
import json
import logging
import re

from . import krea2_semantic_expand as exp


# Reserve single brackets for timeline headers and production tags. Accept
# familiar action placeholders only when the entire label is an instruction.
_SHORT = re.compile(
    r"(?<![\\\[])\[((?:[\w'-]+ +){0,6}(?:action|gesture|reaction|dialogue|response|camera movement)"
    r"(?: (?:of|for|to|in) [^\[\]\n]+)?)\](?!\])", re.I)


def prepare(text):
    source = _SHORT.sub(r"[[\1]]", text)
    try:
        return source, exp.parse_markers(source, on_malformed="error")
    except ValueError as exc:
        raise ValueError(f"Semantic marker parse failed: {str(exc).split(';')[0]}. Use [[phrase]].") from exc


def receipt(text, result, status, cfg, details):
    def digest(value):
        return hashlib.sha256(value.encode("utf-8")).hexdigest()

    meta = dict(status=status, semantic_seed=cfg.semantic_seed, pool_mode=cfg.pool_mode,
                input_sha256=digest(text), output_sha256=digest(result), **details)
    logging.info("Semantic Prompt status=%s seed=%s input=%s output=%s", status,
                 cfg.semantic_seed, meta["input_sha256"], meta["output_sha256"])
    return result, json.dumps(meta, indent=2, ensure_ascii=False)


def resolve(clip, text, cfg):
    if not cfg.enabled:
        return receipt(text, text, "disabled", cfg, dict(enabled=False, bypassed_reason="disabled"))
    source, parsed = prepare(text)
    if not parsed.markers:
        return receipt(text, parsed.clean_text, "no_markers", cfg,
                       dict(enabled=True, bypassed_reason="no_markers"))
    if getattr(getattr(clip, "tokenizer", None), "clip", None) != exp.TOKENIZER_KEY:
        raise ValueError("Semantic prompt requires a Krea 2 Qwen3-VL-4B resolver CLIP.")
    _, expanded, report = exp.resolve_and_tokenize(clip, source, cfg)
    if report.bypassed_reason:
        raise ValueError(f"Semantic resolution blocked: {report.bypassed_reason}")
    if len(report.entries) != len(parsed.markers) or any(e.falls_back for e in report.entries):
        raise ValueError("Semantic candidate generation failed after recovery. No prompt sent.")
    return receipt(text, expanded, "expanded", cfg, dict(enabled=True, markers=len(report.entries),
                   summary=report.summary(), cache_hits=report.cache_hits, resolver=report.to_dict()))
