"""Opt-in marked-phrase semantic expansion for Krea 2 Turbo inside ``Krea2SemanticTextEncode``.

Implements the validated training-free reference from SemanticExpansion (``krea2-phrase-fresh``
and ``krea2-phrase-isolation``):
- Frozen Qwen3-VL-4B autoregressive candidate selection behind cached instruction-prefix KV rows.
- Exact validated defaults (temperature ``2.0``, probability gate ``0.01``, ``top_k=1024``,
  ``answer_tokens=8``, ``pool_size=8``, ``draw_seed=20251249``, ``seeds=16``).
- Exact CPU ``float32`` Gumbel noise matching ``enumeration.noise`` with per-phrase
  SHA-256 offset (``every_token.shift``) and per-step shift ``7919 * step``.
- Exact direct token-ID splicing (matching ``phrase_images.expanded()`` bit-for-bit, avoiding
  BPE boundary merges introduced by text re-tokenization).
- Thread-safe bounded LRU caches for prefix KV states (isolated across ``CLIP.clone()`` LoRA
  patch stacks) and candidate pools (disk-safe content digest, never keyed on session ``uuid4``).

Distinct from vocabulary-independent latent selection: this practical mechanism performs
discrete vocabulary-dependent selection inside the frozen Krea 2 text encoder.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
import contextlib
from dataclasses import dataclass
import functools
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import struct
import tempfile
import threading
import time
from typing import Any
import weakref

import numpy as np
import torch

logger = logging.getLogger(__name__)

ALGO_VERSION = "krea2-expand-1.0"
TOKENIZER_KEY = "qwen3vl_4b"
SPECIAL_ID_MIN = 151643
POOL_MODES = ("fixed_8", "independent_blocks")
UNFINISHED = "<unfinished>"
ENDS = ("<|im_end|>", "<|endoftext|>", "\n")
STOP_PUNCT = (",", ".", ";", ":", "!", "?")
OPEN_MARK = "[["
CLOSE_MARK = "]]"
ESC_OPEN = r"\[["
ESC_CLOSE = r"\]]"
MARK_RE = re.compile(r"^\s*(?:\(?\d+\s*[.):]|[-*\u2022])\s*")

# Validated reference constants (SemanticExpansion stored-rows.json / phrase-isolation.json).
DEFAULT_WISH = "Think of 16 different specific kinds of the subject and choose one of them."
DEFAULT_EXCLUSION = "It is not {}."
DEFAULT_REQUEST = "Picture: {picture} Subject: {phrase}.{out} Which specific kind is it? Answer with the name only."
DEFAULT_DRAW_SEED = 20251249
DEFAULT_SEEDS = 16
DEFAULT_HEAT = 2.0
DEFAULT_GATE = 0.01
DEFAULT_CANDIDATES = 1024
DEFAULT_ANSWER_TOKENS = 8
DEFAULT_POOL_SIZE = 8
DEFAULT_MAX_MARKED_PHRASES = 4
DEFAULT_MAX_RETRIES = 2


def _sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _norm_words(text: str) -> str:
    return " ".join("".join(ch if ch.isalnum() else " " for ch in text.lower()).split())


def _named(line: str) -> str:
    return MARK_RE.sub("", line).strip().strip("*").strip()


def _format_without(names: Sequence[str], exclusion: str) -> str:
    """Exact ``phrase_control.without`` wording: ``It is not A, B or C.``"""
    if not names:
        return ""
    if len(names) == 1:
        return exclusion.format(names[0])
    return exclusion.format(", ".join(names[:-1]) + " or " + names[-1])


def _prompt_shift(phrase: str, vocab_size: int) -> int:
    """Exact ``every_token.shift``: per-phrase deterministic offset into the Gumbel table."""
    return int.from_bytes(hashlib.sha256(phrase.encode("utf-8")).digest()[:8], "big") % vocab_size


def block_draw_seed(base_draw_seed: int, block_id: int) -> int:
    """Derive a deterministic 64-bit draw seed for ``block_id`` (identity for ``block_id == 0``)."""
    if block_id == 0:
        return int(base_draw_seed) & 0xFFFFFFFFFFFFFFFF
    digest = hashlib.blake2b(
        struct.pack("<QQ", int(base_draw_seed) & 0xFFFFFFFFFFFFFFFF, int(block_id) & 0xFFFFFFFFFFFFFFFF),
        digest_size=8,
    ).digest()
    return struct.unpack("<Q", digest)[0]


def block_address(semantic_seed: int, pool_mode: str, pool_size: int) -> tuple[int, int]:
    """Return ``(block_id, slot_in_block)`` in ``O(1)`` time for any 64-bit ``semantic_seed``."""
    if pool_mode not in POOL_MODES:
        raise ValueError(f"unsupported expand_pool_mode={pool_mode!r}; expected one of {POOL_MODES}")
    if pool_size < 1:
        raise ValueError("pool_size must be >= 1")
    seed = int(semantic_seed)
    if seed < 0:
        seed &= 0xFFFFFFFFFFFFFFFF
    if pool_mode == "fixed_8":
        return 0, seed % pool_size
    return seed // pool_size, seed % pool_size


def gumbel_table(draw_seed: int, seeds: int, vocab_size: int) -> torch.Tensor:
    """Exact ``enumeration.noise`` CPU Gumbel table (device- and batch-independent)."""
    rows = []
    for s in range(seeds):
        seed_i = (int(draw_seed) * 1000 + s) & 0x7FFFFFFFFFFFFFFF
        g = torch.Generator().manual_seed(seed_i)
        rows.append(torch.rand(vocab_size, generator=g, dtype=torch.float32))
    return torch.stack(rows).clamp_(1e-7, 1 - 1e-7).log_().neg_().log_().neg_()


@dataclass(frozen=True)
class ExpandConfig:
    enabled: bool = False
    semantic_seed: int = 0
    pool_mode: str = "fixed_8"
    pool_size: int = DEFAULT_POOL_SIZE
    draw_seed: int = DEFAULT_DRAW_SEED
    seeds: int = DEFAULT_SEEDS
    heat: float = DEFAULT_HEAT
    gate: float = DEFAULT_GATE
    candidates: int = DEFAULT_CANDIDATES
    answer_tokens: int = DEFAULT_ANSWER_TOKENS
    wish: str = DEFAULT_WISH
    request_template: str = DEFAULT_REQUEST
    exclusion_template: str = DEFAULT_EXCLUSION
    max_marked_phrases: int = DEFAULT_MAX_MARKED_PHRASES
    on_malformed: str = "warn_passthrough"
    # Kept False in strict research-parity config; opt-in bounded duplicate/unfinished retry.
    reject_duplicates: bool = False
    max_retries: int = DEFAULT_MAX_RETRIES


@dataclass(frozen=True)
class MarkerSpan:
    index: int
    phrase: str
    start: int  # offset in MarkerParseResult.clean_text
    end: int    # exclusive offset in MarkerParseResult.clean_text


@dataclass(frozen=True)
class MarkerParseResult:
    clean_text: str
    markers: tuple[MarkerSpan, ...]
    warnings: tuple[str, ...]
    boundary_map: tuple[int, ...]


def _inside_protected(pos: int, protected: Sequence[tuple[int, int]]) -> bool:
    return any(s <= pos < e for s, e in protected)


def _overlaps_protected(start: int, end: int, protected: Sequence[tuple[int, int]]) -> bool:
    return any(start < pe and end > ps for ps, pe in protected)


def parse_markers(
    text: str,
    *,
    protected: Sequence[tuple[int, int]] = (),
    max_marked_phrases: int = DEFAULT_MAX_MARKED_PHRASES,
    on_malformed: str = "warn_passthrough",
) -> MarkerParseResult:
    """Parse ``[[phrase]]`` markers and ``\\[[`` / ``\\]]`` escapes without altering unmarked text."""
    if on_malformed not in ("warn_passthrough", "error"):
        raise ValueError(f"unsupported on_malformed={on_malformed!r}")
    if OPEN_MARK not in text and CLOSE_MARK not in text:
        return MarkerParseResult(
            clean_text=text,
            markers=(),
            warnings=(),
            boundary_map=tuple(range(len(text) + 1)),
        )

    out: list[str] = []
    markers: list[MarkerSpan] = []
    warnings: list[str] = []
    bmap = [0] * (len(text) + 1)
    i = 0
    out_len = 0
    n = len(text)

    def emit(ch: str, src_start: int, src_end: int) -> None:
        nonlocal out_len
        if len(ch) == src_end - src_start:
            for offset, k in enumerate(range(src_start, src_end)):
                bmap[k] = out_len + offset
        else:
            for k in range(src_start, src_end):
                bmap[k] = out_len
        out.append(ch)
        out_len += len(ch)
        bmap[src_end] = out_len

    def malformed(msg: str) -> None:
        if on_malformed == "error":
            raise ValueError(msg)
        warnings.append(msg)

    while i < n:
        bmap[i] = out_len
        if not _inside_protected(i, protected):
            if text.startswith(ESC_OPEN, i):
                emit(OPEN_MARK, i, i + len(ESC_OPEN))
                i += len(ESC_OPEN)
                continue
            if text.startswith(ESC_CLOSE, i):
                emit(CLOSE_MARK, i, i + len(ESC_CLOSE))
                i += len(ESC_CLOSE)
                continue
            if text.startswith(OPEN_MARK, i):
                close_pos = text.find(CLOSE_MARK, i + 2)
                nested_pos = text.find(OPEN_MARK, i + 2)
                if close_pos == -1:
                    malformed(f"unbalanced '{OPEN_MARK}' at offset {i}; passed through")
                    emit(OPEN_MARK, i, i + 2)
                    i += 2
                    continue
                if nested_pos != -1 and nested_pos < close_pos:
                    # Pass through the entire balanced nested region so inner brackets are not partially expanded.
                    depth = 1
                    j = i + 2
                    while j < n and depth > 0:
                        if text.startswith(OPEN_MARK, j):
                            depth += 1
                            j += 2
                        elif text.startswith(CLOSE_MARK, j):
                            depth -= 1
                            j += 2
                        else:
                            j += 1
                    region_end = j if depth == 0 else close_pos + 2
                    malformed(f"nested '{OPEN_MARK}' at offset {nested_pos}; passed through")
                    emit(text[i:region_end], i, region_end)
                    i = region_end
                    continue
                inner = text[i + 2 : close_pos]
                if _overlaps_protected(i, close_pos + 2, protected):
                    malformed(f"marker at offset {i} overlaps protected wildcard span; passed through")
                    emit(text[i : close_pos + 2], i, close_pos + 2)
                    i = close_pos + 2
                    continue
                if not inner.strip():
                    malformed(f"empty marker '{OPEN_MARK}{inner}{CLOSE_MARK}' at offset {i}; passed through")
                    emit(text[i : close_pos + 2], i, close_pos + 2)
                    i = close_pos + 2
                    continue
                if len(markers) >= max_marked_phrases:
                    malformed(f"exceeded max_marked_phrases={max_marked_phrases} at offset {i}; passed through")
                    bmap[i] = out_len
                    bmap[i + 1] = out_len
                    emit(inner, i + 2, close_pos)
                    bmap[close_pos] = out_len
                    bmap[close_pos + 1] = out_len
                    bmap[close_pos + 2] = out_len
                    i = close_pos + 2
                    continue
                m_start = out_len
                bmap[i] = out_len
                bmap[i + 1] = out_len
                emit(inner, i + 2, close_pos)
                m_end = out_len
                bmap[close_pos] = out_len
                bmap[close_pos + 1] = out_len
                bmap[close_pos + 2] = out_len
                markers.append(MarkerSpan(index=len(markers), phrase=inner, start=m_start, end=m_end))
                i = close_pos + 2
                continue
            if text.startswith(CLOSE_MARK, i):
                malformed(f"unmatched '{CLOSE_MARK}' at offset {i}; passed through")
                emit(CLOSE_MARK, i, i + 2)
                i += 2
                continue
        emit(text[i], i, i + 1)
        i += 1
    bmap[n] = out_len
    return MarkerParseResult(
        clean_text="".join(out),
        markers=tuple(markers),
        warnings=tuple(warnings),
        boundary_map=tuple(bmap),
    )


def remap_spans(
    spans: Sequence[tuple[int, int]],
    insertions: Sequence[tuple[int, int]],
    *,
    expand_containing: bool = True,
) -> list[tuple[int, int]]:
    """Shift ``(start, end)`` spans across sorted left-to-right ``(insert_at, length)`` edits."""
    out: list[tuple[int, int]] = []
    for s, e in spans:
        ns, ne = s, e
        for pos, length in insertions:
            if pos < s:
                ns += length
                ne += length
            elif pos == s:
                if expand_containing and s < e:
                    ne += length
                elif s < e:
                    ns += length
                    ne += length
            elif s < pos < e:
                ne += length
            elif pos == e and expand_containing:
                ne += length
        out.append((ns, ne))
    return out


# ---------------------------------------------------------------------------
# Lifetime-safe model identity, zero-copy patch state, and bounded caches
# ---------------------------------------------------------------------------

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_INSTANCE_LOCK = threading.RLock()
_INSTANCE_SEQ = 0
_INSTANCE_IDS: dict[int, str] = {}
_INSTANCE_FINALIZERS: dict[int, weakref.finalize] = {}
_PATCH_DIGEST_LOCK = threading.RLock()
_PATCH_DIGEST_CACHE: OrderedDict[tuple[int, str, Any], tuple[str, bool]] = OrderedDict()
_PATCH_DIGEST_FINALIZERS: dict[int, weakref.finalize] = {}


def _evict_instance_id(obj_id: int) -> None:
    with _INSTANCE_LOCK:
        _INSTANCE_IDS.pop(obj_id, None)
        _INSTANCE_FINALIZERS.pop(obj_id, None)


def _evict_patch_digests(patcher_id: int) -> None:
    with _PATCH_DIGEST_LOCK:
        for k in [k for k in _PATCH_DIGEST_CACHE if k[0] == patcher_id]:
            _PATCH_DIGEST_CACHE.pop(k, None)
        _PATCH_DIGEST_FINALIZERS.pop(patcher_id, None)


def _object_scope_token(obj: object | None, prefix: str) -> tuple[str | None, bool]:
    """Return a lifetime-safe instance token without hashing multi-gigabyte weights."""
    global _INSTANCE_SEQ
    if obj is None:
        return f"{prefix}:none", False
    obj_id = id(obj)
    with _INSTANCE_LOCK:
        tok = _INSTANCE_IDS.get(obj_id)
        if tok is not None:
            return tok, True
        try:
            fin = weakref.finalize(obj, _evict_instance_id, obj_id)
        except TypeError:
            return None, False
        _INSTANCE_SEQ += 1
        tok = f"{prefix}:{_INSTANCE_SEQ}"
        _INSTANCE_IDS[obj_id] = tok
        _INSTANCE_FINALIZERS[obj_id] = fin
        return tok, True


def _verified_checkpoint_digest(clip) -> str:
    """Return a verified 64-hex checkpoint SHA-256 only when explicitly attached to ``clip``."""
    candidates = []
    patcher = getattr(clip, "patcher", None)
    model_opts = getattr(patcher, "model_options", None) if patcher is not None else None
    if isinstance(model_opts, Mapping):
        candidates.append(model_opts.get("semantic_expand_checkpoint_sha256"))
    tok_meta = getattr(clip, "tokenizer_metadata", None)
    if isinstance(tok_meta, Mapping):
        candidates.append(tok_meta.get("checkpoint_sha256"))
    for raw in candidates:
        if isinstance(raw, str):
            norm = raw.strip().lower()
            if _SHA256_HEX_RE.match(norm):
                return norm
    return ""


def _is_weight_adapter(value: Any) -> bool:
    return (
        hasattr(value, "weights")
        and isinstance(getattr(value, "weights", None), (tuple, list))
        and (hasattr(value, "loaded_keys") or type(value).__module__.startswith("comfy.weight_adapter"))
    )


def _structural_sig_of(value: Any, *, _depth: int = 0, _seen: set[int] | None = None) -> tuple[Any, bool]:
    """Cheap zero-copy structural signature catching UUID-less object patches and in-place tensor edits."""
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return ("V", type(value).__name__, value), True
    if _depth > 12:
        return ("DEPTH", type(value).__qualname__, id(value)), False
    seen = set() if _seen is None else _seen
    vid = id(value)
    if vid in seen:
        return ("CYCLE", vid), False
    if torch.is_tensor(value):
        # Monotonic weakref-backed token avoids id()-reuse collisions when a patch tensor is replaced.
        tok, tok_ok = _object_scope_token(value, "t")
        # Inference tensors created under ComfyUI's torch.inference_mode() do not track _version.
        ver = -1 if value.is_inference() else int(value._version)
        return (
            "T",
            tok if tok is not None else f"id:{vid}",
            ver,
            tuple(value.shape),
            str(value.dtype),
        ), tok_ok
    if _is_weight_adapter(value):
        seen.add(vid)
        try:
            tok, tok_ok = _object_scope_token(value, "wa")
            w_sig, w_ok = _structural_sig_of(value.weights, _depth=_depth + 1, _seen=seen)
            lk = getattr(value, "loaded_keys", ())
            lk_sig = tuple(sorted(str(k) for k in lk)) if isinstance(lk, (set, frozenset, list, tuple)) else ()
            mult = getattr(value, "multiplier", 1.0)
            return ("WA", type(value).__module__, type(value).__qualname__, tok if tok is not None else f"id:{vid}", lk_sig, mult, w_sig), (tok_ok and w_ok)
        finally:
            seen.discard(vid)
    if isinstance(value, (tuple, list)):
        seen.add(vid)
        try:
            parts = []
            ok = True
            for item in value:
                s, i_ok = _structural_sig_of(item, _depth=_depth + 1, _seen=seen)
                parts.append(s)
                ok = ok and i_ok
            return ("L", type(value).__name__, tuple(parts)), ok
        finally:
            seen.discard(vid)
    if isinstance(value, Mapping):
        seen.add(vid)
        try:
            parts = []
            ok = True
            for k in sorted(value, key=str):
                s, i_ok = _structural_sig_of(value[k], _depth=_depth + 1, _seen=seen)
                parts.append((str(k), s))
                ok = ok and i_ok
            return ("M", tuple(parts)), ok
        finally:
            seen.discard(vid)
    if isinstance(value, functools.partial):
        seen.add(vid)
        try:
            f_sig, f_ok = _structural_sig_of(value.func, _depth=_depth + 1, _seen=seen)
            a_sig, a_ok = _structural_sig_of(value.args, _depth=_depth + 1, _seen=seen)
            k_sig, k_ok = _structural_sig_of(value.keywords, _depth=_depth + 1, _seen=seen)
            return ("FP", f_sig, a_sig, k_sig), (f_ok and a_ok and k_ok)
        finally:
            seen.discard(vid)
    if isinstance(value, torch.nn.Module):
        return ("NN", type(value).__module__, type(value).__qualname__, vid), False
    if callable(value):
        return ("C", getattr(value, "__module__", ""), getattr(value, "__qualname__", ""), vid), False
    return ("O", type(value).__module__, type(value).__qualname__, vid), False


def _patch_structural_signature(patcher: object | None) -> tuple[Any, bool]:
    if patcher is None:
        return (), True
    parts = []
    ok = True
    for attr, tag in (("patches", "P"), ("object_patches", "O"), ("weight_wrapper_patches", "W")):
        table = getattr(patcher, attr, None)
        if isinstance(table, Mapping) and table:
            items = []
            for key in sorted(table, key=str):
                sig, i_ok = _structural_sig_of(table[key])
                items.append((key, sig))
                ok = ok and i_ok
            parts.append((tag, tuple(items)))
    model_opts = getattr(patcher, "model_options", None)
    to_opts = model_opts.get("transformer_options") if isinstance(model_opts, Mapping) else None
    if isinstance(to_opts, Mapping) and to_opts:
        sig, i_ok = _structural_sig_of(to_opts)
        parts.append(("TO", sig))
        ok = ok and i_ok
    hook_patches = getattr(patcher, "hook_patches", None)
    if isinstance(hook_patches, Mapping) and hook_patches:
        h_tok, h_ok = _object_scope_token(hook_patches, "hp")
        parts.append(("HP", h_tok if h_tok is not None else f"id:{id(hook_patches)}", tuple(sorted(str(k) for k in hook_patches))))
        ok = False  # hook_patches require fail-closed handling for persistent disk caching
    current_hooks = getattr(patcher, "current_hooks", None)
    if current_hooks is not None:
        ch_tok, _ = _object_scope_token(current_hooks, "ch")
        parts.append(("CH", ch_tok if ch_tok is not None else f"id:{id(current_hooks)}"))
        ok = False
    return tuple(parts), ok


def _hash_value(h: "hashlib._Hash", value: Any, reliable: list[bool] | None = None, *, _depth: int = 0, _seen: set[int] | None = None) -> None:
    if _depth > 16:
        if reliable is not None:
            reliable[0] = False
        h.update(f"DEPTH:{type(value).__qualname__}".encode("utf-8"))
        return
    if torch.is_tensor(value):
        data = value.detach()
        h.update(f"T:{tuple(data.shape)}:{data.dtype}:".encode("utf-8"))
        cpu = data.to("cpu").contiguous()
        h.update(cpu.reshape(-1).view(torch.uint8).numpy().tobytes())
    elif _is_weight_adapter(value):
        seen = set() if _seen is None else _seen
        vid = id(value)
        if vid in seen:
            if reliable is not None:
                reliable[0] = False
            h.update(b"CYCLE")
            return
        seen.add(vid)
        try:
            h.update(f"WA:{type(value).__module__}.{type(value).__qualname__}:".encode("utf-8"))
            lk = getattr(value, "loaded_keys", ())
            if isinstance(lk, (set, frozenset, list, tuple)):
                _hash_value(h, sorted(str(k) for k in lk), reliable, _depth=_depth + 1, _seen=seen)
            _hash_value(h, getattr(value, "multiplier", 1.0), reliable, _depth=_depth + 1, _seen=seen)
            _hash_value(h, getattr(value, "shape", None), reliable, _depth=_depth + 1, _seen=seen)
            _hash_value(h, value.weights, reliable, _depth=_depth + 1, _seen=seen)
        finally:
            seen.discard(vid)
    elif isinstance(value, torch.nn.Module):
        h.update(f"NN:{type(value).__module__}.{type(value).__qualname__}:".encode("utf-8"))
        for name, tensor in sorted(value.state_dict().items()):
            h.update(f"S:{name}:".encode("utf-8"))
            _hash_value(h, tensor, reliable, _depth=_depth + 1, _seen=_seen)
    elif isinstance(value, (tuple, list)):
        seen = set() if _seen is None else _seen
        vid = id(value)
        if vid in seen:
            if reliable is not None:
                reliable[0] = False
            h.update(b"CYCLE")
            return
        seen.add(vid)
        try:
            h.update(f"L:{len(value)}:".encode("utf-8"))
            for item in value:
                _hash_value(h, item, reliable, _depth=_depth + 1, _seen=seen)
        finally:
            seen.discard(vid)
    elif isinstance(value, Mapping):
        seen = set() if _seen is None else _seen
        vid = id(value)
        if vid in seen:
            if reliable is not None:
                reliable[0] = False
            h.update(b"CYCLE")
            return
        seen.add(vid)
        try:
            h.update(f"M:{len(value)}:".encode("utf-8"))
            for k in sorted(value, key=str):
                h.update(f"{k}:".encode("utf-8"))
                _hash_value(h, value[k], reliable, _depth=_depth + 1, _seen=seen)
        finally:
            seen.discard(vid)
    elif isinstance(value, functools.partial):
        h.update(b"FP:")
        _hash_value(h, value.func, reliable, _depth=_depth + 1, _seen=_seen)
        _hash_value(h, value.args, reliable, _depth=_depth + 1, _seen=_seen)
        _hash_value(h, value.keywords, reliable, _depth=_depth + 1, _seen=_seen)
    elif callable(value):
        if reliable is not None:
            if getattr(value, "__closure__", None) or "<locals>" in getattr(value, "__qualname__", ""):
                reliable[0] = False
        h.update(f"C:{getattr(value, '__module__', '')}.{getattr(value, '__qualname__', '')}".encode("utf-8"))
    elif isinstance(value, (str, int, float, bool, bytes, type(None))):
        h.update(f"V:{type(value).__name__}:{value!r}".encode("utf-8"))
    else:
        # Unknown opaque payload: do not trust type-only hashing for persistent cross-session reuse.
        if reliable is not None:
            reliable[0] = False
        h.update(f"O:{type(value).__module__}.{type(value).__qualname__}".encode("utf-8"))


def patch_stack_digest_with_status(patcher: object | None) -> tuple[str, bool]:
    """Return ``(digest, reliable)`` caching unchanged patch stacks by UUID + structural signature."""
    if patcher is None:
        return _sha256_json([]), True
    uuid_str = str(getattr(patcher, "patches_uuid", "") or "")
    struct_sig, struct_ok = _patch_structural_signature(patcher)
    if not struct_sig:
        return _sha256_json([]), True
    p_id = id(patcher)
    ck = (p_id, uuid_str, struct_sig)
    with _PATCH_DIGEST_LOCK:
        hit = _PATCH_DIGEST_CACHE.get(ck)
        if hit is not None:
            _PATCH_DIGEST_CACHE.move_to_end(ck)
            return hit
    h = hashlib.blake2b(digest_size=32)
    reliable = [True]
    for attr, tag in (("patches", "P"), ("object_patches", "O"), ("weight_wrapper_patches", "W")):
        table = getattr(patcher, attr, None)
        if isinstance(table, Mapping) and table:
            for key in sorted(table, key=str):
                h.update(f"{tag}:{key}:".encode("utf-8"))
                _hash_value(h, table[key], reliable)
    model_opts = getattr(patcher, "model_options", None)
    to_opts = model_opts.get("transformer_options") if isinstance(model_opts, Mapping) else None
    if isinstance(to_opts, Mapping) and to_opts:
        h.update(b"TO:")
        _hash_value(h, to_opts, reliable)
    result = (h.hexdigest(), bool(reliable[0] and struct_ok))
    with _PATCH_DIGEST_LOCK:
        while len(_PATCH_DIGEST_CACHE) >= 32:
            _PATCH_DIGEST_CACHE.popitem(last=False)
        _PATCH_DIGEST_CACHE[ck] = result
        if p_id not in _PATCH_DIGEST_FINALIZERS:
            try:
                _PATCH_DIGEST_FINALIZERS[p_id] = weakref.finalize(patcher, _evict_patch_digests, p_id)
            except TypeError:
                pass
    return result


def patch_stack_digest(patcher: object | None) -> str:
    """Deterministic digest of a ComfyUI ``ModelPatcher``'s active TE patch stack.

    Never uses ``patches_uuid`` (which is a per-session random ``uuid4``).
    """
    return patch_stack_digest_with_status(patcher)[0]


@dataclass(frozen=True)
class ModelIdentity:
    """Lifetime-safe identity for a Krea 2 text-encoder state.

    In-memory caches key on ``model_scope`` + ``patch_in_memory_key`` (zero tensor copies).
    Persistent cross-session disk caching is permitted ONLY when ``persistent_cacheable`` is
    ``True`` (verified checkpoint SHA-256 present and patch stack deterministically hashable).
    """

    te_class: str
    te_precision: str
    execution_dtype: str
    tokenizer_metadata: Mapping[str, Any]
    tokenizer_options: Mapping[str, Any]
    template: str
    layer_idx: Any = None
    model_scope: str | None = None
    patch_in_memory_key: str = ""
    patch_digest: str = ""
    persistent_model_digest: str = ""
    persistent_cacheable: bool = False
    in_memory_cacheable: bool = True
    session_patches_uuid: str = ""
    te_weight_digest: str = ""

    def memory_fields(self) -> dict[str, Any]:
        return {
            "te_class": self.te_class,
            "te_precision": self.te_precision,
            "execution_dtype": self.execution_dtype,
            "tokenizer_metadata": dict(self.tokenizer_metadata),
            "tokenizer_options": dict(self.tokenizer_options),
            "template": self.template,
            "layer_idx": self.layer_idx,
            "model_scope": self.model_scope,
            "patch_in_memory_key": self.patch_in_memory_key,
        }

    def disk_fields(self) -> dict[str, Any]:
        return {
            "te_class": self.te_class,
            "te_precision": self.te_precision,
            "execution_dtype": self.execution_dtype,
            "tokenizer_metadata": dict(self.tokenizer_metadata),
            "tokenizer_options": dict(self.tokenizer_options),
            "template": self.template,
            "layer_idx": self.layer_idx,
            "patch_digest": self.patch_digest,
            "persistent_model_digest": self.persistent_model_digest,
        }


def prefix_cache_key(
    cond_stage_model: object,
    identity: ModelIdentity,
    prefix_ids: Sequence[int],
) -> tuple[str, str, str, str, str, str]:
    """In-memory prefix KV cache key isolating distinct checkpoints and ``CLIP.clone()`` LoRA stacks."""
    ids_hash = hashlib.sha256(json.dumps(list(prefix_ids)).encode("ascii")).hexdigest()
    scope = identity.model_scope or f"id:{id(cond_stage_model)}"
    patch_tag = identity.patch_in_memory_key or f"{identity.session_patches_uuid}:{identity.patch_digest}"
    return (
        scope,
        patch_tag,
        str(identity.layer_idx),
        identity.execution_dtype,
        _sha256_json(dict(identity.tokenizer_options)),
        ids_hash,
    )


def _pool_cache_payload(
    *,
    cfg: ExpandConfig,
    block_id: int,
    draw_seed: int,
    prompt_text: str,
    marker_span: tuple[int, int],
    phrase: str,
    model_fields: Mapping[str, Any],
) -> str:
    return _sha256_json(
        {
            "algo_version": ALGO_VERSION,
            "pool_mode": cfg.pool_mode,
            "pool_size": cfg.pool_size,
            "block_id": block_id,
            "draw_seed": draw_seed,
            "seeds": cfg.seeds,
            "heat": cfg.heat,
            "gate": cfg.gate,
            "candidates": cfg.candidates,
            "answer_tokens": cfg.answer_tokens,
            "wish": cfg.wish,
            "request_template": cfg.request_template,
            "exclusion_template": cfg.exclusion_template,
            "reject_duplicates": cfg.reject_duplicates,
            "max_retries": cfg.max_retries,
            "prompt_text": prompt_text,
            "marker_span": list(marker_span),
            "phrase": phrase,
            "model": dict(model_fields),
        }
    )


def pool_cache_key(
    *,
    cfg: ExpandConfig,
    block_id: int,
    draw_seed: int,
    prompt_text: str,
    marker_span: tuple[int, int],
    phrase: str,
    identity: ModelIdentity,
) -> str:
    """Persistent SHA-256 key when ``persistent_cacheable`` else lifetime-safe in-memory key."""
    fields = identity.disk_fields() if identity.persistent_cacheable else identity.memory_fields()
    return _pool_cache_payload(
        cfg=cfg,
        block_id=block_id,
        draw_seed=draw_seed,
        prompt_text=prompt_text,
        marker_span=marker_span,
        phrase=phrase,
        model_fields=fields,
    )


class PrefixKVCache:
    """Thread-safe bounded LRU cache for immutable prefix ``(k, v, seq_len)`` tuples."""

    def __init__(self, max_entries: int = 8):
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self.max_entries = max_entries
        self._lock = threading.RLock()
        self._items: OrderedDict[tuple, Any] = OrderedDict()
        self._finalizers: dict[str, weakref.finalize] = {}

    def _evict_scope(self, scope: str) -> None:
        with self._lock:
            for k in [k for k in self._items if k[0] == scope]:
                self._items.pop(k, None)
            self._finalizers.pop(scope, None)

    def get(self, key: tuple) -> Any | None:
        with self._lock:
            if key not in self._items:
                return None
            self._items.move_to_end(key)
            return self._items[key]

    def put(self, key: tuple, value: Any, cond_stage_model: object | None = None) -> None:
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                self._items[key] = value
                return
            while len(self._items) >= self.max_entries:
                self._items.popitem(last=False)
            self._items[key] = value
            if cond_stage_model is not None:
                scope = key[0]
                if scope not in self._finalizers:
                    try:
                        self._finalizers[scope] = weakref.finalize(
                            cond_stage_model, self._evict_scope, scope
                        )
                    except TypeError:
                        pass

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._finalizers.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


class PoolCache:
    """Thread-safe bounded LRU candidate-pool cache with optional atomic JSON disk store."""

    DISK_SCHEMA_VERSION = "1.0"

    def __init__(self, max_entries: int = 256, disk_dir: Path | None = None):
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self.max_entries = max_entries
        self.disk_dir = Path(disk_dir) if disk_dir is not None else None
        self._lock = threading.RLock()
        self._items: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
        self._scopes: dict[str, str] = {}
        self._scope_finalizers: dict[str, weakref.finalize] = {}

    def _evict_scope(self, scope: str) -> None:
        with self._lock:
            for k in [k for k, sc in self._scopes.items() if sc == scope]:
                self._items.pop(k, None)
                self._scopes.pop(k, None)
            self._scope_finalizers.pop(scope, None)

    def _path(self, key: str) -> Path:
        assert self.disk_dir is not None
        return self.disk_dir / f"{key}.json"

    def get(self, key: str, *, allow_disk: bool = True) -> list[dict[str, Any]] | None:
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                return [dict(e) for e in self._items[key]]
            if self.disk_dir is None or not allow_disk:
                return None
            path = self._path(key)
            if not path.is_file():
                return None
            try:
                payload = json.loads(path.read_text("utf-8"))
            except (OSError, json.JSONDecodeError):
                return None
            if payload.get("schema_version") != self.DISK_SCHEMA_VERSION or payload.get("key") != key:
                return None
            entries = payload.get("entries")
            if not isinstance(entries, list):
                return None
            self._remember_locked(key, entries)
            return [dict(e) for e in entries]

    def _remember_locked(self, key: str, entries: Sequence[Mapping[str, Any]], scope: str | None = None, owner: object | None = None) -> None:
        copied = [dict(e) for e in entries]
        if key in self._items:
            self._items.move_to_end(key)
            self._items[key] = copied
        else:
            while len(self._items) >= self.max_entries:
                evicted_k, _ = self._items.popitem(last=False)
                self._scopes.pop(evicted_k, None)
            self._items[key] = copied
        if scope is not None:
            self._scopes[key] = scope
            if owner is not None and scope not in self._scope_finalizers:
                try:
                    self._scope_finalizers[scope] = weakref.finalize(owner, self._evict_scope, scope)
                except TypeError:
                    pass

    def put(
        self,
        key: str,
        entries: Sequence[Mapping[str, Any]],
        *,
        cacheable: bool = True,
        persist: bool = True,
        scope: str | None = None,
        owner: object | None = None,
    ) -> None:
        if not cacheable:
            return
        with self._lock:
            self._remember_locked(key, entries, scope=scope, owner=owner)
            if self.disk_dir is None or not persist:
                return
            self.disk_dir.mkdir(parents=True, exist_ok=True)
            target = self._path(key)
            data = json.dumps(
                {"schema_version": self.DISK_SCHEMA_VERSION, "key": key, "entries": [dict(e) for e in entries]},
                ensure_ascii=False,
                indent=1,
            )
            fd, tmp_name = tempfile.mkstemp(prefix=".pool_", suffix=".tmp", dir=str(self.disk_dir))
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(data)
                os.replace(tmp_name, target)
            finally:
                if os.path.exists(tmp_name):
                    try:
                        os.unlink(tmp_name)
                    except OSError:
                        pass

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._scopes.clear()
            self._scope_finalizers.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


_DEFAULT_PREFIX_CACHE = PrefixKVCache(max_entries=8)
_DEFAULT_POOL_CACHE = PoolCache(max_entries=256)
_DEFAULT_GUMBEL_CACHE: OrderedDict[tuple[int, int, int], torch.Tensor] = OrderedDict()
_GUMBEL_LOCK = threading.RLock()


def clear_caches() -> None:
    """Release all cached prefix KV states, candidate pools, vocab masks, and CPU Gumbel tables."""
    _DEFAULT_PREFIX_CACHE.clear()
    _DEFAULT_POOL_CACHE.clear()
    with _GUMBEL_LOCK:
        _DEFAULT_GUMBEL_CACHE.clear()
    with _VOCAB_LOCK:
        _VOCAB_MASK_CACHE.clear()
        _VOCAB_FINALIZERS.clear()
    with _PATCH_DIGEST_LOCK:
        _PATCH_DIGEST_CACHE.clear()
        _PATCH_DIGEST_FINALIZERS.clear()


def _cached_gumbel(draw_seed: int, seeds: int, vocab_size: int) -> torch.Tensor:
    key = (int(draw_seed) & 0xFFFFFFFFFFFFFFFF, int(seeds), int(vocab_size))
    with _GUMBEL_LOCK:
        table = _DEFAULT_GUMBEL_CACHE.get(key)
        if table is not None:
            _DEFAULT_GUMBEL_CACHE.move_to_end(key)
            return table
    table = gumbel_table(key[0], key[1], key[2])
    with _GUMBEL_LOCK:
        while len(_DEFAULT_GUMBEL_CACHE) >= 8:
            _DEFAULT_GUMBEL_CACHE.popitem(last=False)
        _DEFAULT_GUMBEL_CACHE[key] = table
    return table


# ---------------------------------------------------------------------------
# Template & tokenizer helpers (direct token-ID splicing parity)
# ---------------------------------------------------------------------------

def _qwen_wrapper(tokenizer):
    inner = getattr(tokenizer, TOKENIZER_KEY, None)
    hf_tok = getattr(inner, "tokenizer", None)
    if getattr(tokenizer, "clip", None) != TOKENIZER_KEY or hf_tok is None:
        return None
    return hf_tok


def effective_template(tokenizer, tokenizer_options: Mapping[str, Any] | None = None) -> tuple[str, str]:
    """Return ``(prefix, suffix)`` matching ``Qwen3VLTokenizer.tokenize_with_weights``."""
    opts = tokenizer_options or {}
    tpl = opts.get("llama_template") or getattr(tokenizer, "llama_template", None)
    if not isinstance(tpl, str) or tpl.count("{}") != 1:
        raise ValueError("unsupported Krea 2 tokenizer template for semantic expansion")
    prefix, suffix = tpl.split("{}")
    system_prompt = opts.get("system_prompt") or ""
    if system_prompt and "<|im_start|>user" in prefix:
        prefix = "<|im_start|>system\n" + system_prompt + "<|im_end|>\n" + prefix[prefix.index("<|im_start|>user"):]
    return prefix, suffix


def _escape_roundtrip(text: str) -> str:
    """Match ComfyUI ``SDTokenizer`` parenthesis unescaping."""
    try:
        from comfy.sd1_clip import escape_important, unescape_important
    except ImportError:
        return text.replace("\\)", ")").replace("\\(", "(")
    return unescape_important(escape_important(text))


def _bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + list(range(ord("\xae"), ord("\xff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


_BYTE_DECODER = {c: b for b, c in _bytes_to_unicode().items()}
_VOCAB_MASK_CACHE: OrderedDict[tuple[int, int, int, int, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor, set[int], set[int]]] = OrderedDict()
_VOCAB_FINALIZERS: dict[int, weakref.finalize] = {}
_VOCAB_LOCK = threading.RLock()


def _evict_vocab_masks(tok_id: int) -> None:
    with _VOCAB_LOCK:
        for k in [k for k in _VOCAB_MASK_CACHE if k[0] == tok_id]:
            _VOCAB_MASK_CACHE.pop(k, None)
        _VOCAB_FINALIZERS.pop(tok_id, None)


def _token_bytes_native(tokenizer, hf_tok, ids: Sequence[int]) -> list[bytes]:
    """Recover exact per-token UTF-8 bytes without decoding split multi-byte characters."""
    added_raw = getattr(hf_tok, "added_tokens_decoder", None)
    added = added_raw if isinstance(added_raw, Mapping) else {}
    pairs = [(int(t), 1.0) for t in ids]
    if tokenizer is not None and callable(getattr(tokenizer, "untokenize", None)):
        entries = tokenizer.untokenize(pairs)
        out: list[bytes] = []
        for (tid, _), entry in zip(pairs, entries):
            piece = entry[1] if isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[1], str) else ""
            if tid in added:
                out.append(piece.encode("utf-8"))
            else:
                try:
                    out.append(bytes(_BYTE_DECODER[c] for c in piece))
                except KeyError:
                    out.append(piece.encode("utf-8"))
        return out
    if hasattr(hf_tok, "convert_ids_to_tokens"):
        pieces = hf_tok.convert_ids_to_tokens(list(ids))
        out = []
        for tid, piece in zip(ids, pieces):
            piece_s = piece or ""
            if tid in added:
                out.append(getattr(added[tid], "content", piece_s).encode("utf-8"))
            else:
                try:
                    out.append(bytes(_BYTE_DECODER[c] for c in piece_s))
                except KeyError:
                    out.append(piece_s.encode("utf-8"))
        return out
    return [hf_tok.decode([int(t)]).encode("utf-8") for t in ids]


def _raw_encode_ids(hf_tok, text: str) -> list[int]:
    out = hf_tok(text, add_special_tokens=False)
    ids = out["input_ids"] if isinstance(out, Mapping) else out.input_ids
    return [int(t) for t in ids]


def _raw_decode(hf_tok, ids: Sequence[int]) -> str:
    return hf_tok.decode(list(ids))


def build_vocab_masks(
    hf_tok,
    vocab_size: int,
    device: torch.device,
    tokenizer=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Match ``enumeration.Writer`` ``(use, ends, breaks)`` masks using native ``inv_vocab`` when present."""
    use, ends, breaks, _, _ = _cached_vocab_masks(hf_tok, vocab_size, device, tokenizer=tokenizer)
    return use, ends, breaks


def _cached_vocab_masks(
    hf_tok,
    vocab_size: int,
    device: torch.device,
    tokenizer=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, set[int], set[int]]:
    inner = getattr(tokenizer, TOKENIZER_KEY, None) if tokenizer is not None else None
    inv = getattr(inner, "inv_vocab", None)
    if isinstance(inv, Mapping) and inv:
        known = min(max(int(k) for k in inv.keys()) + 1, vocab_size)
    else:
        known = min(len(hf_tok) if hasattr(hf_tok, "__len__") else vocab_size, vocab_size)
    cache_key = (id(hf_tok), id(inv) if inv is not None else 0, known, vocab_size, str(device))
    with _VOCAB_LOCK:
        hit = _VOCAB_MASK_CACHE.get(cache_key)
        if hit is not None:
            _VOCAB_MASK_CACHE.move_to_end(cache_key)
            return hit

    end_ids = sorted({_raw_encode_ids(hf_tok, e)[0] for e in ENDS})
    ends = torch.tensor(end_ids, device=device, dtype=torch.long)
    use = torch.ones(vocab_size, dtype=torch.bool, device=device)
    use[known:] = False
    use[ends] = False

    added_raw = getattr(hf_tok, "added_tokens_decoder", None)
    added = added_raw if isinstance(added_raw, Mapping) else {}
    cut = [False] * vocab_size
    if isinstance(inv, Mapping) and inv:
        for tid, tok_str in inv.items():
            idx = int(tid)
            if 0 <= idx < known and isinstance(tok_str, str):
                if (idx in added and "\n" in tok_str) or ("\u010a" in tok_str):
                    cut[idx] = True
    elif hasattr(hf_tok, "convert_ids_to_tokens"):
        for idx, tok_str in enumerate(hf_tok.convert_ids_to_tokens(list(range(known)))):
            if isinstance(tok_str, str) and ("\u010a" in tok_str or (idx in added and "\n" in tok_str)):
                cut[idx] = True
    else:
        for idx in range(known):
            if "\n" in hf_tok.decode([idx]):
                cut[idx] = True

    breaks = torch.tensor(cut, device=device, dtype=torch.bool)
    stop_set = set(end_ids)
    break_set = {idx for idx, flag in enumerate(cut) if flag}
    entry = (use, ends, breaks, stop_set, break_set)
    with _VOCAB_LOCK:
        while len(_VOCAB_MASK_CACHE) >= 4:
            _VOCAB_MASK_CACHE.popitem(last=False)
        _VOCAB_MASK_CACHE[cache_key] = entry
        tok_id = id(hf_tok)
        if tok_id not in _VOCAB_FINALIZERS:
            try:
                _VOCAB_FINALIZERS[tok_id] = weakref.finalize(hf_tok, _evict_vocab_masks, tok_id)
            except TypeError:
                pass
    return entry


def longest_common_prefix(seqs: Sequence[Sequence[int]], max_len: int) -> list[int]:
    cut = min(max_len, *(len(s) for s in seqs))
    while cut > 0 and len({tuple(s[:cut]) for s in seqs}) > 1:
        cut -= 1
    return list(seqs[0][:cut])


def _extract_single_line(
    hf_tok,
    tokens: Sequence[int],
    logs: Sequence[float],
    tops: Sequence[float],
    done: bool,
    stop: set[int],
    breaks: set[int],
) -> dict[str, Any]:
    """Match ``stored_rows.Rows.lines`` + ``enumeration.Writer.lines`` and keep IDs aligned to line 1."""
    clean = [int(t) for t in tokens if t >= 0]
    found = []
    start = 0
    for k, t in enumerate(clean):
        if t in stop or t in breaks:
            raw_slice = clean[start : k + (t not in stop)]
            raw_text = _raw_decode(hf_tok, raw_slice)
            text = _named(raw_text)
            if text:
                if raw_text == text:
                    line_ids = [tid for tid in raw_slice if tid not in stop]
                    line_raw = raw_text
                elif t in breaks and _raw_decode(hf_tok, clean[start:k]) == text:
                    line_ids = [tid for tid in clean[start:k] if tid not in stop]
                    line_raw = _raw_decode(hf_tok, line_ids)
                else:
                    # Prefix marker (e.g. "1. ") or trailing newline text was stripped: re-encode exact line.
                    line_ids = _raw_encode_ids(hf_tok, text)
                    line_raw = _raw_decode(hf_tok, line_ids)
                found.append(
                    {
                        "text": text,
                        "tokens": k - start,
                        "log_chance": round(sum(logs[start : k + 1]), 3),
                        "token_log_probs": [round(float(x), 4) for x in logs[start : k + 1]],
                        "content_token_log_probs": [round(float(x), 4) for x in (logs[start:k] if t in stop else logs[start : k + 1])],
                        "strongest_first_token": round(float(np.exp(tops[start])), 4),
                        "ids": line_ids,
                        "raw_text": line_raw,
                    }
                )
            start = k + 1
    if not found:
        ids = [t for t in clean if t not in stop and t not in breaks]
        return {
            "text": UNFINISHED,
            "tokens": 0,
            "log_chance": 0.0,
            "token_log_probs": [],
            "content_token_log_probs": [],
            "strongest_first_token": 0.0,
            "ids": ids,
            "raw_text": _raw_decode(hf_tok, ids) if ids else "",
            "ended": done,
        }
    return {
        **found[0],
        "ended": done,
    }


def _model_identity(
    clip,
    template_prefix: str,
    template_suffix: str,
    execution_dtype: str,
    te_precision: str,
    *,
    need_persistent_digest: bool = False,
) -> ModelIdentity:
    """Build a lifetime-safe identity without copying/hashing patch tensors on in-memory paths."""
    patcher = getattr(clip, "patcher", None)
    te_model = getattr(clip, "cond_stage_model", None)
    inner = getattr(patcher, "model", None) if patcher is not None else None
    tok_meta = getattr(clip, "tokenizer_metadata", None) or {}
    tok_opts = getattr(clip, "tokenizer_options", None) or {}
    layer_idx = getattr(clip, "layer_idx", None)

    te_scope, te_ok = _object_scope_token(te_model, "te")
    inner_scope, inner_ok = _object_scope_token(inner, "pm") if inner is not None else ("pm:none", True)
    in_mem_ok = bool(te_ok and inner_ok)
    model_scope = f"{te_scope}|{inner_scope}" if in_mem_ok else None

    uuid_str = str(getattr(patcher, "patches_uuid", "") or "")
    struct_sig, struct_ok = _patch_structural_signature(patcher)
    # Pure Python metadata key: zero CPU tensor transfers, zero NumPy conversions, catches object patches & _version edits.
    patch_in_mem_key = _sha256_json((uuid_str, struct_sig)) if struct_sig else _sha256_json(())

    ckpt_sha = _verified_checkpoint_digest(clip)
    patch_digest = ""
    persistent_ok = False
    if need_persistent_digest and ckpt_sha:
        patch_digest, digest_ok = patch_stack_digest_with_status(patcher)
        persistent_ok = bool(digest_ok and struct_ok)

    return ModelIdentity(
        te_class=type(te_model).__name__ if te_model is not None else "",
        te_precision=te_precision,
        execution_dtype=execution_dtype,
        tokenizer_metadata={str(k): v for k, v in dict(tok_meta).items()},
        tokenizer_options={str(k): v for k, v in dict(tok_opts).items()},
        template=f"{template_prefix}{{}}{template_suffix}",
        layer_idx=layer_idx,
        model_scope=model_scope,
        patch_in_memory_key=patch_in_mem_key,
        patch_digest=patch_digest,
        persistent_model_digest=ckpt_sha,
        persistent_cacheable=persistent_ok,
        in_memory_cacheable=in_mem_ok,
        session_patches_uuid=uuid_str,
        te_weight_digest=ckpt_sha,
    )


def _has_multimodal_marker(text: str, tokenizer_options: Mapping[str, Any]) -> bool:
    if "<|image_pad|>" in text or "<|vision_start|>" in text:
        return True
    if tokenizer_options.get("images") or tokenizer_options.get("image") is not None:
        return True
    return False


def _has_scheduled_hooks(clip) -> bool:
    patcher = getattr(clip, "patcher", None)
    return bool(getattr(patcher, "forced_hooks", None) is not None and getattr(clip, "use_clip_schedule", False))


# ---------------------------------------------------------------------------
# ComfyUI Qwen3-VL-4B autoregressive backend (reuses loaded model in place)
# ---------------------------------------------------------------------------

def _empty_tuple_kv(llama_model, device: torch.device, dtype: torch.dtype) -> list[tuple[torch.Tensor, torch.Tensor, int]]:
    cfg = llama_model.config
    return [
        (
            torch.empty((1, cfg.num_key_value_heads, 0, cfg.head_dim), device=device, dtype=dtype),
            torch.empty((1, cfg.num_key_value_heads, 0, cfg.head_dim), device=device, dtype=dtype),
            0,
        )
        for _ in range(cfg.num_hidden_layers)
    ]


def _quantized_ctx(te_model, device: torch.device):
    try:
        import comfy.ops
        return comfy.ops.use_quantized_matmul(te_model, device)
    except Exception:
        return contextlib.nullcontext()


def _device_ctx(device: torch.device):
    try:
        import comfy.model_management
        return comfy.model_management.cuda_device_context(device)
    except Exception:
        return contextlib.nullcontext()


def _activation_dtype(candidate: Any) -> torch.dtype:
    if candidate in (torch.float16, torch.bfloat16, torch.float32):
        return candidate
    return torch.bfloat16


def _probe_model_dtypes(clip) -> tuple[str, str] | None:
    te = getattr(clip, "cond_stage_model", None)
    clip_model = getattr(te, TOKENIZER_KEY, None) if te is not None else None
    transformer = getattr(clip_model, "transformer", None) if clip_model is not None else None
    llama = getattr(transformer, "model", None) if transformer is not None else None
    if llama is None or not hasattr(llama, "embed_tokens"):
        return None
    dtype = _activation_dtype(getattr(clip_model, "dtype", None) or getattr(transformer, "dtype", torch.bfloat16))
    te_precision = str(getattr(llama.embed_tokens.weight, "dtype", dtype))
    return str(dtype), te_precision


class ComfyQwen3VLBackend:
    """Thin adapter around ComfyUI's loaded ``Krea2Qwen3VLClipModel.transformer``."""

    def __init__(self, clip, hf_tok):
        te = clip.cond_stage_model
        clip_model = getattr(te, TOKENIZER_KEY, None)
        transformer = getattr(clip_model, "transformer", None)
        if clip_model is None or transformer is None or not hasattr(transformer, "model") or not hasattr(transformer, "logits"):
            raise ValueError("CLIP object does not expose the Krea 2 Qwen3-VL transformer")
        self.clip = clip
        self.te = te
        self.clip_model = clip_model
        self.transformer = transformer
        self.llama = transformer.model
        self.hf_tok = hf_tok
        self.device = clip.patcher.load_device
        raw_dtype = getattr(clip_model, "dtype", None) or getattr(transformer, "dtype", torch.bfloat16)
        self.dtype = _activation_dtype(raw_dtype)
        self.vocab_size = int(self.llama.config.vocab_size)
        self.use, self.ends, self.breaks, self._stop_set, self._break_set = _cached_vocab_masks(
            hf_tok, self.vocab_size, self.device, tokenizer=clip.tokenizer
        )
        self.te_precision = str(getattr(self.llama.embed_tokens.weight, "dtype", self.dtype))

    def execution_dtype(self) -> str:
        return str(self.dtype)

    @torch.inference_mode()
    def build_prefix(self, head_ids: Sequence[int]) -> tuple[tuple[torch.Tensor, torch.Tensor, int], ...]:
        x = torch.tensor([list(head_ids)], device=self.device, dtype=torch.long)
        kv = _empty_tuple_kv(self.llama, self.device, self.dtype)
        with _device_ctx(self.device), _quantized_ctx(self.te, self.device):
            _, _, next_kv = self.llama(x, attention_mask=None, past_key_values=kv, final_layer_norm_intermediate=True)
        return tuple((k.detach(), v.detach(), int(idx)) for k, v, idx in next_kv)

    @torch.inference_mode()
    def forward_tail_with_kv(
        self,
        token_ids: torch.Tensor,
        prefix_kv: Sequence[tuple[torch.Tensor, torch.Tensor, int]],
    ) -> tuple[torch.Tensor, Any, list[tuple[torch.Tensor, torch.Tensor, int]]]:
        """Run a multi-token tail behind immutable tuple ``prefix_kv`` with exact causal masking.

        ComfyUI's ``Llama2_.forward`` allocates a ``(past_len + seq_len, past_len + seq_len)`` mask
        when ``past_len > 0`` and ``seq_len > 1`` on tuple KV caches; calling the layers directly
        supplies the required ``(1, 1, seq_len, past_len + seq_len)`` mask without modifying core.
        """
        seq_len = int(token_ids.shape[1])
        past_len = int(prefix_kv[0][2]) if prefix_kv else 0
        if seq_len <= 1 or past_len == 0:
            kv_arg = list(prefix_kv) if prefix_kv else _empty_tuple_kv(self.llama, token_ids.device, self.dtype)
            return self.llama(token_ids, attention_mask=None, past_key_values=kv_arg, final_layer_norm_intermediate=True)
        x = self.llama.embed_tokens(token_ids, out_dtype=self.dtype)
        position_ids = torch.arange(past_len, past_len + seq_len, device=x.device).unsqueeze(0)
        freqs_cis = self.llama.compute_freqs_cis(position_ids, x.device)
        mask = torch.zeros((1, 1, seq_len, past_len + seq_len), dtype=x.dtype, device=x.device)
        upper = torch.ones((seq_len, past_len + seq_len), dtype=torch.bool, device=x.device).triu_(diagonal=past_len + 1)
        mask.masked_fill_(upper, torch.finfo(x.dtype).min / 4)
        from comfy.ldm.modules.attention import optimized_attention_for_device
        opt_attn = optimized_attention_for_device(x.device, mask=True, small_input=True)
        next_kv = list(prefix_kv)
        for i, layer in enumerate(self.llama.layers):
            x, cur_kv = layer(
                x=x,
                attention_mask=mask,
                freqs_cis=freqs_cis,
                optimized_attention=opt_attn,
                past_key_value=next_kv[i],
            )
            next_kv[i] = cur_kv
        if self.llama.norm is not None:
            x = self.llama.norm(x)
        return x, None, next_kv

    @torch.inference_mode()
    def generate(
        self,
        prefix_kv: Sequence[tuple[torch.Tensor, torch.Tensor, int]],
        tail_ids: Sequence[int],
        phrase: str,
        slot_idx: int,
        draw_seed: int,
        cfg: ExpandConfig,
    ) -> dict[str, Any]:
        t0 = torch.cuda.Event(enable_timing=True) if self.device.type == "cuda" else None
        t1 = torch.cuda.Event(enable_timing=True) if self.device.type == "cuda" else None
        if t0 is not None:
            t0.record()
        wall0 = time.perf_counter()

        gumbel = _cached_gumbel(draw_seed, cfg.seeds, self.vocab_size).to(self.device)
        moved = _prompt_shift(phrase, self.vocab_size)
        steps = cfg.answer_tokens + 1
        x = torch.tensor([list(tail_ids)], device=self.device, dtype=torch.long)
        kv = list(prefix_kv)
        tokens_out: list[int] = []
        logs_out: list[float] = []
        tops_out: list[float] = []
        done = False
        empty = True
        lines = 0

        with _device_ctx(self.device), _quantized_ctx(self.te, self.device):
            hidden, _, kv = self.forward_tail_with_kv(x, kv)
            for k in range(steps):
                logits = self.transformer.logits(hidden)[:, -1].float()
                allowed = self.use if k == 0 else self.use.index_fill(0, self.ends, True)
                logits = logits.masked_fill(~allowed, -torch.inf)
                log_probs = logits.log_softmax(-1)
                top_k = min(cfg.candidates, self.vocab_size)
                values, which = log_probs.topk(top_k, -1)
                if cfg.heat:
                    g_idx = (which + moved + 7919 * k) % self.vocab_size
                    g = gumbel[slot_idx, g_idx]
                    scores = values / cfg.heat + g
                    scores = scores.masked_fill(values < values[:, :1] + float(np.log(cfg.gate)), -torch.inf)
                    best_i = int(scores.argmax(-1).item())
                else:
                    best_i = 0
                picked = int(which[0, best_i].item())
                tokens_out.append(picked)
                logs_out.append(float(values[0, best_i].item()))
                tops_out.append(float(values[0, 0].item()))

                is_end = picked in self._stop_set
                is_break = picked in self._break_set
                if is_break and not empty:
                    lines += 1
                empty = is_break
                if is_end or lines >= 1:
                    done = True
                    break
                if k + 1 == steps:
                    break
                nxt = torch.tensor([[picked]], device=self.device, dtype=torch.long)
                hidden, _, kv = self.llama(nxt, attention_mask=None, past_key_values=kv, final_layer_norm_intermediate=True)

        del kv
        if t1 is not None:
            t1.record()
            t1.synchronize()
            elapsed = float(t0.elapsed_time(t1)) / 1000.0
        else:
            elapsed = time.perf_counter() - wall0

        parsed = _extract_single_line(self.hf_tok, tokens_out, logs_out, tops_out, done, self._stop_set, self._break_set)
        parsed["seconds"] = round(elapsed, 4)
        return parsed


# ---------------------------------------------------------------------------
# Public resolution & direct token-ID splice API
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ExpansionEntry:
    index: int
    phrase: str
    block_id: int
    slot: int
    answer: str
    raw_answer: str
    answer_ids: tuple[int, ...]
    falls_back: bool
    duplicate_rejected: bool
    attempts: int
    cache_hit: bool
    seconds: float
    phrase_span: tuple[int, int]
    candidate_span: tuple[int, int]
    phrase_rows: tuple[int, ...] = ()
    candidate_rows: tuple[int, ...] = ()
    duplicate_status: str = "not_checked"
    duplicate_rejection_attempted: bool = False
    duplicate_rejection_succeeded: bool = False
    unfinished_retry_attempted: bool = False
    retries_exhausted: bool = False


@dataclass(frozen=True)
class ExpansionReport:
    enabled: bool
    bypassed_reason: str | None
    original_prompt: str
    expanded_text: str
    token_spliced: bool
    entries: tuple[ExpansionEntry, ...]
    warnings: tuple[str, ...]
    cache_hits: int
    total_candidate_seconds: float
    insertions: tuple[tuple[int, int], ...] = ()
    boundary_map: tuple[int, ...] = ()
    pool_mode: str = "fixed_8"
    semantic_seed: int = 0
    reject_duplicates: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "algo_version": ALGO_VERSION,
            "enabled": self.enabled,
            "bypassed_reason": self.bypassed_reason,
            "pool_mode": self.pool_mode,
            "semantic_seed": self.semantic_seed,
            "reject_duplicates": self.reject_duplicates,
            "token_spliced": self.token_spliced,
            "cache_hits": self.cache_hits,
            "total_candidate_seconds": round(self.total_candidate_seconds, 4),
            "warnings": list(self.warnings),
            "entries": [
                {
                    "index": e.index,
                    "phrase": e.phrase,
                    "block_id": e.block_id,
                    "slot": e.slot,
                    "answer": e.answer,
                    "raw_answer": e.raw_answer,
                    "answer_ids": list(e.answer_ids),
                    "falls_back": e.falls_back,
                    "duplicate_rejected": e.duplicate_rejected,
                    "duplicate_status": e.duplicate_status,
                    "duplicate_rejection_attempted": e.duplicate_rejection_attempted,
                    "duplicate_rejection_succeeded": e.duplicate_rejection_succeeded,
                    "unfinished_retry_attempted": e.unfinished_retry_attempted,
                    "retries_exhausted": e.retries_exhausted,
                    "attempts": e.attempts,
                    "cache_hit": e.cache_hit,
                    "seconds": round(e.seconds, 4),
                    "phrase_span": list(e.phrase_span),
                    "candidate_span": list(e.candidate_span),
                    "phrase_rows": list(e.phrase_rows),
                    "candidate_rows": list(e.candidate_rows),
                }
                for e in self.entries
            ],
        }


def _template_end_of(ids: Sequence[int]) -> int:
    count = 0
    end = -1
    for i, tid in enumerate(ids):
        if tid == 151644 and count < 2:
            end = i
            count += 1
    if end >= 0 and len(ids) > end + 3 and ids[end + 1] == 872 and ids[end + 2] == 198:
        end += 3
    return end


def _rows_for_user_span(
    hf_tok,
    ids: Sequence[int],
    prefix: str,
    user_text: str,
    span: tuple[int, int],
    *,
    tokenizer=None,
) -> tuple[int, ...]:
    """Exact byte-offset conditioning row indices matching ``krea2_semantic._Alignment.rows``."""
    t_end = _template_end_of(ids)
    if t_end < 0 or span[0] >= span[1]:
        return ()
    norm_prefix = _escape_roundtrip(prefix)
    norm_before = _escape_roundtrip(user_text[: span[0]])
    norm_span = _escape_roundtrip(user_text[span[0] : span[1]])
    b0 = len(norm_prefix.encode("utf-8")) + len(norm_before.encode("utf-8"))
    b1 = b0 + len(norm_span.encode("utf-8"))
    pieces = _token_bytes_native(tokenizer, hf_tok, ids)
    rows: list[int] = []
    pos = 0
    for idx, (tid, piece) in enumerate(zip(ids, pieces)):
        lo, hi = pos, pos + len(piece)
        pos = hi
        if hi <= b0 or lo >= b1 or idx < t_end or tid >= SPECIAL_ID_MIN:
            continue
        rows.append(idx - t_end)
    return tuple(rows)


def _splice_tokens_direct(
    hf_tok,
    prefix: str,
    suffix: str,
    clean_text: str,
    markers: Sequence[MarkerSpan],
    chosen: Sequence[tuple[str, tuple[int, ...]] | None],
) -> tuple[list[int], str, tuple[tuple[int, int], ...], tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]:
    """Direct token-ID splice matching ``phrase_images.expanded()`` across 1+ markers.

    Tokenizes each static segment with ``add_special_tokens=False`` and inserts raw ``answer_ids``
    between ``", "`` and ``comma_tail`` — guaranteeing exact token-ID parity with the research
    implementation (no BPE merge across ``", "`` + candidate or candidate + ``","``).
    """
    ids: list[int] = []
    user_parts: list[str] = []
    insertions: list[tuple[int, int]] = []
    phrase_spans: list[tuple[int, int]] = []
    cand_spans: list[tuple[int, int]] = []

    cursor = 0
    user_len = 0
    seg_prefix = prefix
    for m, pick in zip(markers, chosen):
        between = clean_text[cursor : m.start]
        if pick is None:
            seg_prefix += between + m.phrase
            p_start = user_len + len(between)
            p_end = p_start + len(m.phrase)
            user_parts.append(between + m.phrase)
            user_len = p_end
            phrase_spans.append((p_start, p_end))
            cand_spans.append((p_end, p_end))
            cursor = m.end
            continue

        raw_answer, ans_ids = pick
        after_head = clean_text[m.end : m.end + 1]
        trailing = "" if after_head in STOP_PUNCT else ","
        head_str = seg_prefix + _escape_roundtrip(between + m.phrase) + ", "
        ids.extend(_raw_encode_ids(hf_tok, head_str))
        ids.extend(ans_ids)

        p_start = user_len + len(between)
        p_end = p_start + len(m.phrase)
        inserted = f", {raw_answer}{trailing}"
        c_start = p_end + 2
        c_end = c_start + len(raw_answer)
        user_parts.append(between + m.phrase + inserted)
        user_len = p_end + len(inserted)
        insertions.append((m.end, len(inserted)))
        phrase_spans.append((p_start, p_end))
        cand_spans.append((c_start, c_end))
        seg_prefix = trailing
        cursor = m.end

    ids.extend(_raw_encode_ids(hf_tok, seg_prefix + _escape_roundtrip(clean_text[cursor:]) + suffix))
    user_parts.append(clean_text[cursor:])
    return ids, "".join(user_parts), tuple(insertions), tuple(phrase_spans), tuple(cand_spans)


def _escape_safe_for_alignment(text: str) -> bool:
    """True when ``text`` contains no ComfyUI escape sequences or chat-template specials."""
    return "\\(" not in text and "\\)" not in text and "<|" not in text


def resolve_and_tokenize(
    clip,
    text: str,
    cfg: ExpandConfig,
    *,
    protected_spans: Sequence[tuple[int, int]] = (),
    prefix_cache: PrefixKVCache | None = None,
    pool_cache: PoolCache | None = None,
    backend_factory: Callable[[Any, Any], Any] | None = None,
) -> tuple[dict[str, list[list[tuple[int, float]]]], str, ExpansionReport]:
    """Expand ``[[phrase]]`` markers and return directly spliced ComfyUI ``tokens`` + report.

    When ``cfg.enabled`` is ``False``, callers skip this function completely for zero overhead.
    """
    original_text = text
    tok_opts = dict(getattr(clip, "tokenizer_options", None) or {})
    if not cfg.enabled:
        tokens = clip.tokenize(text)
        return tokens, text, ExpansionReport(
            enabled=False, bypassed_reason="disabled", original_prompt=original_text,
            expanded_text=text, token_spliced=False, entries=(), warnings=(),
            cache_hits=0, total_candidate_seconds=0.0, pool_mode=cfg.pool_mode,
            semantic_seed=cfg.semantic_seed, reject_duplicates=cfg.reject_duplicates,
        )
    if _has_multimodal_marker(text, tok_opts):
        tokens = clip.tokenize(text)
        return tokens, text, ExpansionReport(
            enabled=True, bypassed_reason="multimodal_inputs_active", original_prompt=original_text,
            expanded_text=text, token_spliced=False, entries=(),
            warnings=("semantic expansion bypassed: multimodal image inputs are not supported",),
            cache_hits=0, total_candidate_seconds=0.0, pool_mode=cfg.pool_mode,
            semantic_seed=cfg.semantic_seed, reject_duplicates=cfg.reject_duplicates,
        )
    if _has_scheduled_hooks(clip):
        tokens = clip.tokenize(text)
        return tokens, text, ExpansionReport(
            enabled=True, bypassed_reason="scheduled_clip_hooks_active", original_prompt=original_text,
            expanded_text=text, token_spliced=False, entries=(),
            warnings=("semantic expansion bypassed: scheduled CLIP hooks produce time-varying encoder states",),
            cache_hits=0, total_candidate_seconds=0.0, pool_mode=cfg.pool_mode,
            semantic_seed=cfg.semantic_seed, reject_duplicates=cfg.reject_duplicates,
        )

    parsed = parse_markers(
        text,
        protected=protected_spans,
        max_marked_phrases=cfg.max_marked_phrases,
        on_malformed=cfg.on_malformed,
    )
    if not parsed.markers:
        tokens = clip.tokenize(parsed.clean_text)
        return tokens, parsed.clean_text, ExpansionReport(
            enabled=True, bypassed_reason="no_markers", original_prompt=original_text,
            expanded_text=parsed.clean_text, token_spliced=False, entries=(),
            warnings=parsed.warnings, cache_hits=0, total_candidate_seconds=0.0,
            boundary_map=parsed.boundary_map, pool_mode=cfg.pool_mode,
            semantic_seed=cfg.semantic_seed, reject_duplicates=cfg.reject_duplicates,
        )

    hf_tok = _qwen_wrapper(clip.tokenizer)
    if hf_tok is None:
        tokens = clip.tokenize(parsed.clean_text)
        return tokens, parsed.clean_text, ExpansionReport(
            enabled=True, bypassed_reason="unsupported_tokenizer", original_prompt=original_text,
            expanded_text=parsed.clean_text, token_spliced=False, entries=(),
            warnings=(*parsed.warnings, "semantic expansion bypassed: CLIP does not expose Krea 2 Qwen3-VL tokenizer"),
            cache_hits=0, total_candidate_seconds=0.0, boundary_map=parsed.boundary_map,
            pool_mode=cfg.pool_mode, semantic_seed=cfg.semantic_seed, reject_duplicates=cfg.reject_duplicates,
        )

    prefix, suffix = effective_template(clip.tokenizer, tok_opts)
    p_cache = _DEFAULT_PREFIX_CACHE if prefix_cache is None else prefix_cache
    c_cache = _DEFAULT_POOL_CACHE if pool_cache is None else pool_cache

    probe_tokens = None
    probed = _probe_model_dtypes(clip) if backend_factory is None else None
    backend = None
    prefix_kv = None
    head_ids = None
    start_str = prefix + cfg.wish

    def _ensure_probe_tokens():
        nonlocal probe_tokens
        if probe_tokens is None:
            probe_tokens = clip.tokenize(parsed.clean_text)
        return probe_tokens

    if probed is not None:
        exec_dtype, te_prec = probed
    else:
        if backend_factory is None and hasattr(clip, "load_model"):
            clip.load_model(_ensure_probe_tokens())
        backend = (backend_factory or ComfyQwen3VLBackend)(clip, hf_tok)
        exec_dtype, te_prec = backend.execution_dtype(), backend.te_precision

    need_disk = c_cache.disk_dir is not None
    identity = _model_identity(clip, prefix, suffix, exec_dtype, te_prec, need_persistent_digest=need_disk)
    block_id, slot = block_address(cfg.semantic_seed, cfg.pool_mode, cfg.pool_size)
    b_draw_seed = block_draw_seed(cfg.draw_seed, block_id)

    def ensure_backend_and_prefix():
        nonlocal backend, prefix_kv, head_ids
        if backend is None:
            if backend_factory is None and hasattr(clip, "load_model"):
                clip.load_model(_ensure_probe_tokens())
            backend = (backend_factory or ComfyQwen3VLBackend)(clip, hf_tok)
        if prefix_kv is None:
            sample_texts = [
                _raw_encode_ids(hf_tok, start_str + " " + cfg.request_template.format(picture=m.phrase, phrase=m.phrase, out=out) + suffix)
                for m in parsed.markers
                for out in ("", " It is not x.")
            ]
            head_ids = longest_common_prefix(sample_texts, len(_raw_encode_ids(hf_tok, start_str)))
            pk_key = prefix_cache_key(getattr(clip, "cond_stage_model", None), identity, head_ids)
            prefix_kv = p_cache.get(pk_key) if identity.in_memory_cacheable else None
            if prefix_kv is None:
                prefix_kv = backend.build_prefix(head_ids)
                if identity.in_memory_cacheable:
                    p_cache.put(pk_key, prefix_kv, cond_stage_model=getattr(clip, "cond_stage_model", None))
        return backend, prefix_kv, head_ids

    def request_tail_ids(picture: str, phrase: str, excluded: Sequence[str]) -> list[int]:
        _, _, h_ids = ensure_backend_and_prefix()
        out = _format_without(excluded, cfg.exclusion_template)
        req = cfg.request_template.format(picture=picture, phrase=phrase, out=(" " + out) if out else "") + suffix
        full = _raw_encode_ids(hf_tok, start_str + " " + req)
        if full[: len(h_ids)] != h_ids:
            raise ValueError("stored instruction-prefix rows do not match this request")
        return full[len(h_ids) :]

    current_text = parsed.clean_text
    shift = 0
    chosen_for_splice: list[tuple[str, tuple[int, ...]] | None] = []
    meta_rows: list[dict[str, Any]] = []
    warnings = list(parsed.warnings)
    cache_hits = 0
    total_sec = 0.0

    for m in parsed.markers:
        span_in_current = (m.start + shift, m.end + shift)
        ck = pool_cache_key(
            cfg=cfg,
            block_id=block_id,
            draw_seed=b_draw_seed,
            prompt_text=current_text,
            marker_span=span_in_current,
            phrase=m.phrase,
            identity=identity,
        )
        can_mem = identity.in_memory_cacheable or identity.persistent_cacheable
        cached = (
            c_cache.get(ck, allow_disk=identity.persistent_cacheable)
            if can_mem
            else None
        )
        if cached is not None and len(cached) > slot:
            entries = cached
            hit = True
            cache_hits += 1
        else:
            entries = list(cached) if cached is not None else []
            hit = False
            has_unfinished = any(bool(e.get("unfinished")) for e in entries)
            while len(entries) <= slot:
                idx = len(entries)
                earlier: dict[str, str] = {}
                for e in entries:
                    if not e.get("unfinished") and e.get("answer") != UNFINISHED:
                        norm = _norm_words(str(e["answer"]))
                        if norm and norm not in earlier:
                            earlier[norm] = str(e["answer"])
                excluded = list(earlier.values())
                excluded_norms = set(earlier.keys())
                tail_ids = request_tail_ids(current_text, m.phrase, excluded)

                attempts = 0
                dup_attempted = False
                unfin_attempted = False
                retries_exhausted = False
                final_unfin = False
                final_is_dup = False
                final_unsafe = False
                ans = UNFINISHED
                ids_out: list[int] = []
                raw_ans = ""
                got: dict[str, Any] = {}
                max_attempts = 1 + (cfg.max_retries if cfg.reject_duplicates else 0)
                for attempt in range(max_attempts):
                    attempts = attempt + 1
                    attempt_seed = b_draw_seed if attempt == 0 else block_draw_seed(b_draw_seed, attempt)
                    active_backend, active_kv, _ = ensure_backend_and_prefix()
                    got = active_backend.generate(active_kv, tail_ids, m.phrase, idx, attempt_seed, cfg)
                    ans = str(got.get("text", UNFINISHED))
                    ids_out = [int(t) for t in got.get("ids", ()) if int(t) < SPECIAL_ID_MIN]
                    raw_ans = str(got.get("raw_text", _raw_decode(hf_tok, ids_out) if ids_out else ""))
                    is_unsafe = bool(ans != UNFINISHED and ids_out and not _escape_safe_for_alignment(raw_ans))
                    is_unfin = (ans == UNFINISHED) or (not ids_out) or is_unsafe
                    is_dup = (not is_unfin) and (_norm_words(ans) in excluded_norms)
                    if not cfg.reject_duplicates:
                        final_unfin = is_unfin
                        final_is_dup = is_dup
                        final_unsafe = is_unsafe
                        break
                    if not is_unfin and not is_dup:
                        final_unfin = False
                        final_is_dup = False
                        final_unsafe = False
                        break
                    if attempt + 1 < max_attempts:
                        if is_unfin:
                            unfin_attempted = True
                        else:
                            dup_attempted = True
                    else:
                        retries_exhausted = True
                        final_unfin = is_unfin
                        final_is_dup = is_dup
                        final_unsafe = is_unsafe

                total_sec += float(got.get("seconds", 0.0))
                dup_succeeded = bool(cfg.reject_duplicates and dup_attempted and not final_unfin and not final_is_dup)
                if final_unfin:
                    dup_status = "fallback_unfinished"
                    has_unfinished = True
                    if final_unsafe:
                        warnings.append(
                            f"marker {m.index} ({m.phrase!r}) candidate {ans!r} contains escape/template text; fell back"
                        )
                elif not cfg.reject_duplicates:
                    dup_status = "not_checked"
                elif final_is_dup:
                    dup_status = "exhausted_kept_duplicate"
                    warnings.append(
                        f"marker {m.index} ({m.phrase!r}) slot {idx} exhausted {cfg.max_retries} retry/retries; kept duplicate {ans!r}"
                    )
                elif dup_attempted:
                    dup_status = "replaced_duplicate"
                elif unfin_attempted:
                    dup_status = "recovered_from_unfinished"
                else:
                    dup_status = "unique"

                entries.append(
                    {
                        "position": idx,
                        "answer": ans,
                        "raw_answer": raw_ans,
                        "ids": ids_out,
                        "unfinished": final_unfin,
                        "duplicate_rejected": dup_succeeded,
                        "duplicate_status": dup_status,
                        "duplicate_rejection_attempted": dup_attempted,
                        "duplicate_rejection_succeeded": dup_succeeded,
                        "unfinished_retry_attempted": unfin_attempted,
                        "retries_exhausted": retries_exhausted,
                        "attempts": attempts,
                        "seconds": float(got.get("seconds", 0.0)),
                    }
                )
            c_cache.put(
                ck,
                entries,
                cacheable=bool(not has_unfinished and can_mem),
                persist=identity.persistent_cacheable,
                scope=identity.model_scope if not identity.persistent_cacheable else None,
                owner=getattr(clip, "cond_stage_model", None) if not identity.persistent_cacheable else None,
            )

        pick = entries[slot]
        falls_back = bool(pick.get("unfinished") or not pick.get("ids"))
        if falls_back:
            chosen_for_splice.append(None)
        else:
            raw_ans = str(pick.get("raw_answer", _raw_decode(hf_tok, pick["ids"])))
            ans_ids = tuple(int(t) for t in pick["ids"])
            chosen_for_splice.append((raw_ans, ans_ids))
            after_head = current_text[span_in_current[1] : span_in_current[1] + 1]
            trailing = "" if after_head in STOP_PUNCT else ","
            inserted = f", {raw_ans}{trailing}"
            current_text = current_text[: span_in_current[1]] + inserted + current_text[span_in_current[1] :]
            shift += len(inserted)
        meta_rows.append({"marker": m, "pick": pick, "hit": hit, "falls_back": falls_back})

    spliced_ids, expanded_text, insertions, phrase_spans, cand_spans = _splice_tokens_direct(
        hf_tok, prefix, suffix, parsed.clean_text, parsed.markers, chosen_for_splice
    )
    any_spliced = any(c is not None for c in chosen_for_splice)
    if not any_spliced:
        final_tokens = _ensure_probe_tokens()
        final_text = parsed.clean_text
    else:
        final_tokens = {TOKENIZER_KEY: [[(int(tid), 1.0) for tid in spliced_ids]]}
        final_text = expanded_text

    final_ids = [int(t[0]) for t in final_tokens[TOKENIZER_KEY][0]]
    report_entries = []
    for row, p_sp, c_sp in zip(meta_rows, phrase_spans, cand_spans):
        pick = row["pick"]
        fb = row["falls_back"]
        p_rows = () if fb else _rows_for_user_span(hf_tok, final_ids, prefix, final_text, p_sp, tokenizer=clip.tokenizer)
        c_rows = () if fb else _rows_for_user_span(hf_tok, final_ids, prefix, final_text, c_sp, tokenizer=clip.tokenizer)
        report_entries.append(
            ExpansionEntry(
                index=row["marker"].index,
                phrase=row["marker"].phrase,
                block_id=block_id,
                slot=slot,
                answer="" if fb else str(pick["answer"]),
                raw_answer="" if fb else str(pick.get("raw_answer", "")),
                answer_ids=() if fb else tuple(int(t) for t in pick["ids"]),
                falls_back=fb,
                duplicate_rejected=bool(pick.get("duplicate_rejected", False)),
                attempts=int(pick.get("attempts", 1)),
                cache_hit=bool(row["hit"]),
                seconds=float(pick.get("seconds", 0.0)),
                phrase_span=p_sp,
                candidate_span=c_sp,
                phrase_rows=p_rows,
                candidate_rows=c_rows,
                duplicate_status=str(pick.get("duplicate_status", "not_checked")),
                duplicate_rejection_attempted=bool(pick.get("duplicate_rejection_attempted", False)),
                duplicate_rejection_succeeded=bool(pick.get("duplicate_rejection_succeeded", False)),
                unfinished_retry_attempted=bool(pick.get("unfinished_retry_attempted", False)),
                retries_exhausted=bool(pick.get("retries_exhausted", False)),
            )
        )

    for e in report_entries:
        logger.info(
            "Krea 2 semantic expand [%d] %r -> %r (mode=%s, block=%d, slot=%d, hit=%s, fb=%s, dup_status=%s, %.3fs)",
            e.index, e.phrase, e.answer if not e.falls_back else "<fallback>",
            cfg.pool_mode, e.block_id, e.slot, e.cache_hit, e.falls_back, e.duplicate_status, e.seconds,
        )

    report = ExpansionReport(
        enabled=True,
        bypassed_reason=None,
        original_prompt=original_text,
        expanded_text=final_text,
        token_spliced=any_spliced,
        entries=tuple(report_entries),
        warnings=tuple(warnings),
        cache_hits=cache_hits,
        total_candidate_seconds=total_sec,
        insertions=insertions,
        boundary_map=parsed.boundary_map,
        pool_mode=cfg.pool_mode,
        semantic_seed=cfg.semantic_seed,
        reject_duplicates=cfg.reject_duplicates,
    )
    return final_tokens, final_text, report
