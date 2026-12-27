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

import bisect
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
import contextlib
from dataclasses import dataclass, replace
import functools
import hashlib
import itertools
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
import unicodedata
import weakref

import numpy as np
import torch

logger = logging.getLogger(__name__)

ALGO_VERSION = "krea2-expand-1.3"
TOKENIZER_KEY = "qwen3vl_4b"
SPECIAL_ID_MIN = 151643
POOL_MODES = ("fixed_8", "independent_blocks", "anchored", "direct")
UNFINISHED = "<unfinished>"
ENDS = ("<|im_end|>", "<|endoftext|>", "\n")
STOP_PUNCT = (",", ".", ";", ":", "!", "?")
# ComfyUI's frontend changes seeds only up to 2**50, which JavaScript numbers hold exactly.
MAX_WIDGET_SEED = 1 << 50
OPEN_MARK = "[["
CLOSE_MARK = "]]"
ESC_OPEN = r"\[["
ESC_CLOSE = r"\]]"
MARK_RE = re.compile(r"^\s*(?:\(?\d+\s*[.):]|[-*\u2022])\s*")

# Validated reference constants (SemanticExpansion stored-rows.json / phrase-isolation.json).
DEFAULT_WISH = "Think of 16 different specific kinds of the subject and choose one of them."
DEFAULT_EXCLUSION = "It is not {}."
DEFAULT_REQUEST = "Picture: {picture} Subject: {phrase}.{out} Which specific kind is it? Answer with the name only."
# Second request of the standalone resolver when a model answers with the subject itself.
ECHO_REQUEST = ("Picture: {picture} Subject: {phrase}.{out} Name one specific kind, more specific than the subject itself. "
                "Answer with the name only.")
DEFAULT_DRAW_SEED = 20251249
DEFAULT_SEEDS = 16
DEFAULT_HEAT = 2.0
DEFAULT_GATE = 0.01
DEFAULT_CANDIDATES = 1024
DEFAULT_ANSWER_TOKENS = 8
DEFAULT_POOL_SIZE = 8
DEFAULT_MEMBER_CHECK_RETRIES = 3
MEMBER_CHECK_TEMPLATE = (
    "<|im_start|>user\nSubject: {subject}. Proposed answer: {answer}. "
    "Does the answer belong to the subject and fit every condition in it? Answer yes or no."
    "<|im_end|>\n<|im_start|>assistant\n"
)
DEFAULT_MAX_RETRIES = 2
# An answer that does not end within DEFAULT_ANSWER_TOKENS may go on for so many tokens. Most of these answers are
# names that lack one to eight tokens. Nearly all others are sentences or lists, which do not end soon.
DEFAULT_CONTINUE_TOKENS = 8
# New draws for an answer that cannot be used, before the most likely answer is taken instead.
DEFAULT_RECOVERY_DRAWS = 3
# Prompts with up to SINGLE_ROW_MARKERS markers compute one answer at a time, so their names stay what they were
# before larger prompts were possible. Larger prompts compute ROW_WIDTH phrases together. The rows of a group are
# fixed by the prompt alone, because the numbers of one row can depend on the shape of its group.
SINGLE_ROW_MARKERS = 4
ROW_WIDTH = 16
ROW_LENGTH_STEP = 32
# Krea's reference pipeline gives the image model 512 text rows and cuts longer prompts. ComfyUI does not cut.
REFERENCE_TEXT_ROWS = 512


def _sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _norm_words(text: str) -> str:
    """Comparison key of a name: case, punctuation, spaces, English articles and a simple plural do not count."""
    text = re.sub("['\u2019]", "", unicodedata.normalize("NFC", text).casefold())
    words = "".join(ch if ch.isalnum() or unicodedata.category(ch)[0] == "M" else " " for ch in text).split()
    kept = [w for w in words if w not in ("a", "an", "the")] or words
    return "".join(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in kept)


# Answers that state that there is no name. They come when a model runs out of names for a phrase.
_NO_ANSWERS = {_norm_words(t) for t in (
    "None", "None of the above", "None of these", "None of them", "None of those", "All of the above", "Not applicable",
    "N/A", "Not specified", "Unspecified", "Unknown", "No answer", "Nothing", "I don't know")}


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


def retry_draw_seed(draw_seed: int, attempt: int) -> int:
    """Draw seed of retry ``attempt`` (``0``: the seed itself), in its own domain apart from the block seeds."""
    if attempt == 0:
        return int(draw_seed) & 0xFFFFFFFFFFFFFFFF
    digest = hashlib.blake2b(struct.pack("<QQ", int(draw_seed) & 0xFFFFFFFFFFFFFFFF, attempt),
                             digest_size=8, person=b"expand-retry").digest()
    return struct.unpack("<Q", digest)[0]


def single_draw_seed(base_draw_seed: int, semantic_seed: int) -> int:
    """Derive a deterministic draw seed from the semantic seed or a direct marker index."""
    digest = hashlib.blake2b(struct.pack("<QQ", int(base_draw_seed) & 0xFFFFFFFFFFFFFFFF,
                                         int(semantic_seed) & 0xFFFFFFFFFFFFFFFF),
                             digest_size=8, person=b"expand-anchored").digest()
    return struct.unpack("<Q", digest)[0]


def marker_slot(semantic_seed: int, pool_mode: str, pool_size: int, index: int, count: int = 1) -> int:
    """Pool slot of marker ``index`` in a prompt with ``count`` markers.

    Every marker uses ``seed mod pool_size`` for the first ``pool_size`` seeds and visits every entry once in each
    later block of ``pool_size`` seeds. Up to ``SINGLE_ROW_MARKERS`` markers, higher digits of the seed move the later
    markers against the first one, so that ``pool_size ** n`` seeds in a row reach every combination of ``n`` markers.
    That needs one digit for each marker, and a 50-bit seed has 17 digits. Larger prompts therefore move every marker by
    its own hash of the block, for any index and any 64-bit seed. In ``independent_blocks`` a block has new pools, so
    all markers can use the same slot.
    """
    _, slot = block_address(semantic_seed, pool_mode, pool_size)
    seed = int(semantic_seed) & 0xFFFFFFFFFFFFFFFF
    if pool_mode == "independent_blocks" or seed < pool_size:
        return slot
    if count <= SINGLE_ROW_MARKERS:
        return slot if index == 0 else (seed + seed // pool_size ** index) % pool_size
    digest = hashlib.blake2b(struct.pack("<QQ", seed // pool_size, index), digest_size=8, person=b"expand-slot").digest()
    return (seed + struct.unpack("<Q", digest)[0]) % pool_size


def block_address(semantic_seed: int, pool_mode: str, pool_size: int) -> tuple[int, int]:
    """Return ``(block_id, slot_in_block)`` in ``O(1)`` time for any 64-bit ``semantic_seed``."""
    if pool_mode not in POOL_MODES:
        raise ValueError(f"unsupported expand_pool_mode={pool_mode!r}; expected one of {POOL_MODES}")
    if pool_size < 1:
        raise ValueError("pool_size must be >= 1")
    seed = int(semantic_seed)
    if seed < 0:
        seed &= 0xFFFFFFFFFFFFFFFF
    if pool_mode in ("fixed_8", "anchored", "direct"):
        return 0, seed % pool_size
    return seed // pool_size, seed % pool_size


def gumbel_row(draw_seed: int, slot: int, vocab_size: int) -> torch.Tensor:
    """Row ``slot`` of the ``enumeration.noise`` CPU Gumbel table (device- and batch-independent)."""
    seed_i = (int(draw_seed) * 1000 + int(slot)) & 0x7FFFFFFFFFFFFFFF
    row = torch.rand(vocab_size, generator=torch.Generator().manual_seed(seed_i), dtype=torch.float32)
    return row.clamp_(1e-7, 1 - 1e-7).log_().neg_().log_().neg_()


def gumbel_table(draw_seed: int, seeds: int, vocab_size: int) -> torch.Tensor:
    """The first ``seeds`` rows of the noise table."""
    return torch.stack([gumbel_row(draw_seed, s, vocab_size) for s in range(seeds)])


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
    # ``(heat, gate)`` of the first tokens in ``generate_rows``, where they differ from ``heat`` and ``gate``.
    opening: tuple[tuple[float, float], ...] = ()
    candidates: int = DEFAULT_CANDIDATES
    answer_tokens: int = DEFAULT_ANSWER_TOKENS
    wish: str = DEFAULT_WISH
    request_template: str = DEFAULT_REQUEST
    exclusion_template: str = DEFAULT_EXCLUSION
    on_malformed: str = "warn_passthrough"
    # Kept False in strict research-parity config; opt-in bounded duplicate/unfinished retry.
    reject_duplicates: bool = False
    max_retries: int = DEFAULT_MAX_RETRIES
    # Opt-in yes/no category-membership retry (exact full-string tokenization, score >= 0.0).
    member_check: bool = False
    member_check_retries: int = DEFAULT_MEMBER_CHECK_RETRIES
    continue_tokens: int = DEFAULT_CONTINUE_TOKENS
    recovery_draws: int = DEFAULT_RECOVERY_DRAWS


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


def _cuts_protected(start: int, end: int, protected: Sequence[tuple[int, int]]) -> bool:
    """True when a marker with brackets at ``start`` and before ``end`` takes a bracket or only a part of a span."""
    return any(start < pe and end > ps and not (start + 2 <= ps and pe <= end - 2) for ps, pe in protected)


def parse_markers(
    text: str,
    *,
    protected: Sequence[tuple[int, int]] = (),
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
                if _cuts_protected(i, close_pos + 2, protected):
                    malformed(f"marker at offset {i} overlaps protected wildcard span; passed through")
                    emit(text[i : close_pos + 2], i, close_pos + 2)
                    i = close_pos + 2
                    continue
                if not inner.strip():
                    malformed(f"empty marker '{OPEN_MARK}{inner}{CLOSE_MARK}' at offset {i}; passed through")
                    emit(text[i : close_pos + 2], i, close_pos + 2)
                    i = close_pos + 2
                    continue
                # Whitespace just inside the brackets stays in the prompt but is not part of the phrase.
                m_start = out_len + len(inner) - len(inner.lstrip())
                bmap[i] = out_len
                bmap[i + 1] = out_len
                emit(inner, i + 2, close_pos)
                m_end = m_start + len(inner.strip())
                bmap[close_pos] = out_len
                bmap[close_pos + 1] = out_len
                bmap[close_pos + 2] = out_len
                markers.append(MarkerSpan(index=len(markers), phrase=inner.strip(), start=m_start, end=m_end))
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


def has_markers(text: str) -> bool:
    """True when ``text`` contains at least one well-formed ``[[phrase]]``."""
    return OPEN_MARK in text and bool(parse_markers(text).markers)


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
            elif pos == s < e:
                # The insertion belongs to the text that ends here, not to the span that starts here.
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
    if isinstance(value, (torch.dtype, torch.device)):
        return ("V", type(value).__name__, str(value)), True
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
    # Opaque payloads are keyed by a token that dies with the object: id() alone returns for a later object.
    # The third element of a "?" signature marks a payload that cannot be tracked at all.
    tok, _ = _object_scope_token(value, "o")
    kind = "C" if callable(value) else "O"
    name = getattr(value, "__qualname__", type(value).__qualname__)
    return ((kind, str(name), tok) if tok is not None else ("?", str(name), vid)), False


def _untrackable(sig: Any) -> bool:
    """True when a structural signature holds a payload without a lifetime-safe identity."""
    if not isinstance(sig, tuple):
        return False
    return (len(sig) == 3 and sig[0] == "?") or any(_untrackable(part) for part in sig)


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
    forced_hooks = getattr(patcher, "forced_hooks", None)
    if forced_hooks is not None:
        # Applied at load even without a CLIP schedule, and not covered by patches_uuid.
        hooks = getattr(forced_hooks, "hooks", None)
        items = [(h, getattr(h, "strength", None)) for h in hooks] if isinstance(hooks, (list, tuple)) else [forced_hooks]
        parts.append(("FH", _structural_sig_of(items)[0]))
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
    device: str = "",
) -> tuple[str, ...]:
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
        device,
    )


def _pool_cache_payload(
    *,
    cfg: ExpandConfig,
    block_id: int,
    draw_seed: int,
    prompt_text: str,
    phrase: str,
    single: Mapping[str, Any] | None,
    model_fields: Mapping[str, Any],
    echo_request: str = "",
) -> str:
    return _sha256_json(
        {
            "algo_version": ALGO_VERSION,
            "single": dict(single) if single else None,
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
            "recovery": [cfg.continue_tokens, cfg.recovery_draws],
            **({"member_check": True, "member_check_retries": cfg.member_check_retries,
                "member_report_version": 2} if cfg.member_check else {}),
            **({"echo_request": echo_request} if echo_request else {}),
            "prompt_text": prompt_text,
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
    phrase: str,
    identity: ModelIdentity,
    single: Mapping[str, Any] | None = None,
    echo_request: str = "",
) -> str:
    """Persistent SHA-256 key when ``persistent_cacheable`` else lifetime-safe in-memory key."""
    fields = identity.disk_fields() if identity.persistent_cacheable else identity.memory_fields()
    return _pool_cache_payload(
        cfg=cfg,
        block_id=block_id,
        draw_seed=draw_seed,
        prompt_text=prompt_text,
        phrase=phrase,
        single=single,
        model_fields=fields,
        echo_request=echo_request,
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

    DISK_SCHEMA_VERSION = "1.2"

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
            except (OSError, ValueError):
                return None
            if not isinstance(payload, dict) or payload.get("schema_version") != self.DISK_SCHEMA_VERSION or payload.get("key") != key:
                return None
            entries = payload.get("entries")
            if not isinstance(entries, list) or not all(
                isinstance(e, dict) and isinstance(e.get("answer"), str) and isinstance(e.get("ids"), list) for e in entries
            ):
                return None
            self._remember_locked(key, entries)
            return [dict(e) for e in entries]

    def _remember_locked(self, key: str, entries: Sequence[Mapping[str, Any]], scope: str | None = None, owner: object | None = None) -> None:
        copied = [dict(e) for e in entries]
        if key in self._items and len(self._items[key]) > len(copied):
            return  # another thread already stored a longer pool of the same deterministic answers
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
_DEFAULT_POOL_CACHE = PoolCache(max_entries=2048)
_CLEAR_HOOKS: list[Callable[[], None]] = []


def clear_caches() -> None:
    """Release all cached prefix KV states, candidate pools, and vocab masks."""
    _DEFAULT_PREFIX_CACHE.clear()
    _DEFAULT_POOL_CACHE.clear()
    with _VOCAB_LOCK:
        _VOCAB_MASK_CACHE.clear()
        _VOCAB_FINALIZERS.clear()
    with _PATCH_DIGEST_LOCK:
        _PATCH_DIGEST_CACHE.clear()
        _PATCH_DIGEST_FINALIZERS.clear()
    for hook in list(_CLEAR_HOOKS):
        hook()


# ---------------------------------------------------------------------------
# Template & tokenizer helpers (direct token-ID splicing parity)
# ---------------------------------------------------------------------------

def _qwen_wrapper(tokenizer):
    inner = getattr(tokenizer, TOKENIZER_KEY, None)
    hf_tok = getattr(inner, "tokenizer", None)
    if getattr(tokenizer, "clip", None) != TOKENIZER_KEY or hf_tok is None:
        return None
    return hf_tok


def effective_template(tokenizer) -> tuple[str, str]:
    """``(prefix, suffix)`` around the user text in ``Qwen3VLTokenizer.tokenize_with_weights``.

    ``CLIP.tokenizer_options`` do not reach the template in ComfyUI; ``resolve_and_tokenize`` compares the
    result with ``clip.tokenize`` before it is used.
    """
    tpl = getattr(tokenizer, "llama_template", None)
    if not isinstance(tpl, str) or tpl.count("{}") != 1:
        raise ValueError("unsupported Krea 2 tokenizer template for semantic expansion")
    prefix, suffix = tpl.split("{}")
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
_VOCAB_MASK_CACHE: OrderedDict[tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor, set[int], set[int]]] = OrderedDict()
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
    *,
    inner=None,
    end_ids: Sequence[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, set[int], set[int]]:
    """``inner`` and ``end_ids`` replace the Krea 2 tokenizer wrapper and its end tokens for other models."""
    if inner is None and tokenizer is not None:
        inner = getattr(tokenizer, TOKENIZER_KEY, None)
    inv = getattr(inner, "inv_vocab", None)
    if isinstance(inv, Mapping) and inv:
        known = min(max(int(k) for k in inv.keys()) + 1, vocab_size)
    else:
        known = min(len(hf_tok) if hasattr(hf_tok, "__len__") else vocab_size, vocab_size)
    end_ids = sorted({_raw_encode_ids(hf_tok, e)[0] for e in ENDS} if end_ids is None else set(end_ids))
    cache_key = (id(hf_tok), id(inv) if inv is not None else 0, known, vocab_size, str(device), tuple(end_ids))
    with _VOCAB_LOCK:
        hit = _VOCAB_MASK_CACHE.get(cache_key)
        if hit is not None:
            _VOCAB_MASK_CACHE.move_to_end(cache_key)
            return hit

    ends = torch.tensor(end_ids, device=device, dtype=torch.long)
    use = torch.ones(vocab_size, dtype=torch.bool, device=device)
    use[known:] = False
    use[ends] = False

    added_raw = getattr(hf_tok, "added_tokens_decoder", None)
    added = added_raw if isinstance(added_raw, Mapping) else {}
    cut = [False] * vocab_size
    if isinstance(inv, Mapping) and inv:
        # Byte-level vocabularies write a line break as U+010A. In the others that is a letter.
        byte_level = any(s == "\u0120the" for s in inv.values())
        for tid, tok_str in inv.items():
            idx = int(tid)
            if 0 <= idx < known and isinstance(tok_str, str):
                if "\u010a" in tok_str if byte_level and idx not in added else "\n" in tok_str or tok_str == "<0x0A>":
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
    in_mem_ok = in_mem_ok and not _untrackable(struct_sig)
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
# Autoregressive backend for ComfyUI's Llama2_ decoders (reuses the loaded model in place)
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
    """Thin adapter around ComfyUI's loaded ``Krea2Qwen3VLClipModel.transformer``.

    Only the constructor and :meth:`member_prompt` are specific to Krea 2. ``semantic_lm`` derives the backends for
    other language models from this class.
    """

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
        self._yes_no_ids: tuple[torch.Tensor, torch.Tensor] | None = None

    def member_prompt(self, subject: str, answer: str) -> str:
        return MEMBER_CHECK_TEMPLATE.format(subject=subject, answer=answer)

    def _get_yes_no_tensors(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._yes_no_ids is None:
            yes_ids = sorted({tid for s in ("Yes", "yes", " Yes", " yes") for tid in _raw_encode_ids(self.hf_tok, s)[:1]})
            no_ids = sorted({tid for s in ("No", "no", " No", " no") for tid in _raw_encode_ids(self.hf_tok, s)[:1]})
            if not yes_ids or not no_ids:
                raise ValueError("tokenizer did not yield yes/no token IDs for member_check")
            self._yes_no_ids = (
                torch.tensor(yes_ids, device=self.device, dtype=torch.long),
                torch.tensor(no_ids, device=self.device, dtype=torch.long),
            )
        return self._yes_no_ids

    @torch.inference_mode()
    def member_score(self, phrase: str, answer: str) -> tuple[float, float]:
        """Return ``(logsumexp(yes) - logsumexp(no), seconds)`` using exact full-string tokenization."""
        yes_t, no_t = self._get_yes_no_tensors()
        # Tokenize the complete prompt in one call so BPE merges the space before ``answer``.
        q_ids = _raw_encode_ids(
            self.hf_tok,
            self.member_prompt(_escape_roundtrip(phrase), answer),
        )
        if self.device.type == "cuda":
            t0 = torch.cuda.Event(enable_timing=True)
            t1 = torch.cuda.Event(enable_timing=True)
            t0.record()
        else:
            t0 = t1 = None
            wall0 = time.perf_counter()
        with _device_ctx(self.device), _quantized_ctx(self.te, self.device):
            x = torch.tensor([q_ids], device=self.device, dtype=torch.long)
            kv = _empty_tuple_kv(self.llama, self.device, self.dtype)
            h, _, kv = self.llama(x, attention_mask=None, past_key_values=kv, final_layer_norm_intermediate=True)
            logits = self.transformer.logits(h[:, -1:, :])[0, 0].float()
            score = float(torch.logsumexp(logits.index_select(0, yes_t), 0).item()
                          - torch.logsumexp(logits.index_select(0, no_t), 0).item())
        del kv
        if t1 is not None:
            t1.record()
            t1.synchronize()
            elapsed = float(t0.elapsed_time(t1)) / 1000.0
        else:
            elapsed = time.perf_counter() - wall0
        return score, round(elapsed, 4)

    def execution_dtype(self) -> str:
        return str(self.dtype)

    @torch.inference_mode()
    def build_prefix(self, head_ids: Sequence[int]) -> tuple[tuple[torch.Tensor, torch.Tensor, int], ...]:
        x = torch.tensor([list(head_ids)], device=self.device, dtype=torch.long)
        kv = _empty_tuple_kv(self.llama, self.device, self.dtype)
        with _device_ctx(self.device), _quantized_ctx(self.te, self.device):
            _, _, next_kv = self.llama(x, attention_mask=None, past_key_values=kv, final_layer_norm_intermediate=True)
        return tuple((k.detach(), v.detach(), int(idx)) for k, v, idx in next_kv)

    def extend_prefix(self, prefix_kv: Sequence[tuple[torch.Tensor, torch.Tensor, int]],
                      ids: Sequence[int]) -> tuple[tuple[torch.Tensor, torch.Tensor, int], ...]:
        """``prefix_kv`` with the rows of ``ids`` behind it."""
        x = torch.tensor([list(ids)], device=self.device, dtype=torch.long)
        with torch.inference_mode(), _device_ctx(self.device), _quantized_ctx(self.te, self.device):
            return tuple(self.forward_tail_with_kv(x, prefix_kv)[2])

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

        gumbel = gumbel_row(draw_seed, slot_idx, self.vocab_size).to(self.device)
        moved = _prompt_shift(phrase, self.vocab_size)
        steps = cfg.answer_tokens + 1 + cfg.continue_tokens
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
                    g = gumbel[g_idx]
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
        parsed["passes"] = len(tokens_out)
        parsed["continued"] = max(0, len(tokens_out) - cfg.answer_tokens - 1)
        return parsed

    def _rows_prefill(self, prefix_kv: Sequence[tuple[torch.Tensor, torch.Tensor, int]], rows: Sequence[Sequence[int]],
                      steps: int) -> tuple[torch.Tensor, Callable[..., torch.Tensor]]:
        """Hidden state at the last token of every row behind the shared prefix, and a function that feeds one more
        token to each row. The function also receives which rows are complete.

        Rows are padded on the left to a multiple of ``ROW_LENGTH_STEP``. Padded positions are masked, and every
        token keeps the position that it has in a row of its own.
        """
        count = len(rows)
        past = int(prefix_kv[0][2]) if prefix_kv else 0
        length = -(-max(len(r) for r in rows) // ROW_LENGTH_STEP) * ROW_LENGTH_STEP
        total = past + length + steps
        pads = torch.tensor([length - len(r) for r in rows], device=self.device)
        ids = torch.tensor([[0] * (length - len(r)) + list(r) for r in rows], device=self.device, dtype=torch.long)
        table = self.llama.compute_freqs_cis(torch.arange(total, device=self.device).unsqueeze(0), self.device)

        def freqs(at: torch.Tensor, part=table):
            # Models with several rotary bases return one entry for each base.
            return tuple(t[0, 0][at].unsqueeze(1) if torch.is_tensor(t) else freqs(at, t) for t in part)

        cfg = self.llama.config
        shape = (count, cfg.num_key_value_heads, total, cfg.head_dim)
        kv: list[Any] = []
        for i in range(cfg.num_hidden_layers):
            k, v = (torch.empty(shape, device=self.device, dtype=self.dtype) for _ in range(2))
            if past:
                k[:, :, :past], v[:, :, :past] = prefix_kv[i][0][:, :, :past], prefix_kv[i][1][:, :, :past]
            kv.append((k, v, past))
        columns = torch.arange(total, device=self.device)
        hidden = (columns >= past) & (columns < past + pads[:, None])
        low = torch.finfo(self.dtype).min / 4
        from comfy.ldm.modules.attention import optimized_attention_for_device
        attention = optimized_attention_for_device(self.device, mask=True, small_input=True)

        def run(token_ids: torch.Tensor, start: int, places: torch.Tensor, closed: torch.Tensor) -> torch.Tensor:
            mask = torch.zeros(closed.shape, dtype=self.dtype, device=self.device).masked_fill_(closed, low).unsqueeze(1)
            x = self.llama.embed_tokens(token_ids, out_dtype=self.dtype)
            f = freqs(places)
            for i, layer in enumerate(self.llama.layers):
                x, kv[i] = layer(x=x, attention_mask=mask, freqs_cis=f, optimized_attention=attention, past_key_value=kv[i])
            x = x[:, -1:]
            return x if self.llama.norm is None else self.llama.norm(x)

        width = past + length
        own = torch.arange(length, device=self.device)
        closed = hidden[:, None, :width] | (columns[:width] > past + own[:, None])
        # A padded position sees itself, so that no attention row is empty.
        closed = closed & (columns[:width] != past + own[:, None])
        last = run(ids, past, past + (own - pads[:, None]).clamp_min(0), closed)
        fed = 0

        def feed(tokens: torch.Tensor, _done: Sequence[bool] = ()) -> torch.Tensor:
            nonlocal fed
            end = width + fed
            fed += 1
            return run(tokens.view(count, 1), end, (end - pads).unsqueeze(1), hidden[:, None, : end + 1])

        return last, feed

    @torch.inference_mode()
    def generate_rows(self, prefix_kv: Sequence[tuple[torch.Tensor, torch.Tensor, int]],
                      rows: Sequence[tuple[Sequence[int], str, int, int]], cfg: ExpandConfig) -> list[dict[str, Any]]:
        """:meth:`generate` for several ``(tail_ids, phrase, slot_idx, draw_seed)`` rows in one group."""
        wall0 = time.perf_counter()
        vocab, steps, count = self.vocab_size, cfg.answer_tokens + 1 + cfg.continue_tokens, len(rows)
        noise = torch.stack([gumbel_row(seed, slot, vocab) for _, _, slot, seed in rows]).to(self.device) if cfg.heat else None
        moved = torch.tensor([[_prompt_shift(phrase, vocab)] for _, phrase, _, _ in rows], device=self.device)
        out: list[tuple[list[int], list[float], list[float]]] = [([], [], []) for _ in rows]
        done, empty = [False] * count, [True] * count
        passes = 0
        with _device_ctx(self.device), _quantized_ctx(self.te, self.device):
            hidden, feed = self._rows_prefill(prefix_kv, [r[0] for r in rows], steps)
            for k in range(steps):
                passes += 1
                logits = self.transformer.logits(hidden)[:, -1].float()
                allowed = self.use if k == 0 else self.use.index_fill(0, self.ends, True)
                values, which = logits.masked_fill_(~allowed, -torch.inf).log_softmax(-1).topk(min(cfg.candidates, vocab), -1)
                if noise is None:
                    best = torch.zeros((count, 1), dtype=torch.long, device=self.device)
                else:
                    heat, gate = cfg.opening[k] if k < len(cfg.opening) else (cfg.heat, cfg.gate)
                    scores = values / heat + noise.gather(1, (which + moved + 7919 * k) % vocab)
                    best = scores.masked_fill_(values < values[:, :1] + float(np.log(gate)), -torch.inf).argmax(-1, keepdim=True)
                picked = which.gather(1, best)
                numbers = torch.cat((picked.double(), values.gather(1, best).double(), values[:, :1].double()), 1).tolist()
                for r, (token, log, top) in enumerate(numbers):
                    if done[r]:
                        continue
                    token = int(token)
                    for column, value in zip(out[r], (token, log, top)):
                        column.append(value)
                    is_break = token in self._break_set
                    done[r] = token in self._stop_set or (is_break and not empty[r])
                    empty[r] = is_break
                if all(done) or k + 1 == steps:
                    break
                hidden = feed(picked, done)
        # Every step above ends with a host read, so the wall time covers the device work.
        seconds = round((time.perf_counter() - wall0) / count, 4)
        return [{**_extract_single_line(self.hf_tok, *o, d, self._stop_set, self._break_set), "seconds": seconds, "passes": passes,
                 "continued": max(0, len(o[0]) - cfg.answer_tokens - 1)} for o, d in zip(out, done)]

    @torch.inference_mode()
    def member_score_rows(self, pairs: Sequence[tuple[str, str]]) -> list[tuple[float, float]]:
        """:meth:`member_score` for several ``(phrase, answer)`` pairs in one group."""
        wall0 = time.perf_counter()
        yes_t, no_t = self._get_yes_no_tensors()
        rows = [_raw_encode_ids(self.hf_tok, self.member_prompt(_escape_roundtrip(p), a)) for p, a in pairs]
        with _device_ctx(self.device), _quantized_ctx(self.te, self.device):
            hidden, _ = self._rows_prefill((), rows, 0)
            logits = self.transformer.logits(hidden)[:, -1].float()
            scores = (logits.index_select(1, yes_t).logsumexp(1) - logits.index_select(1, no_t).logsumexp(1)).tolist()
        seconds = round((time.perf_counter() - wall0) / len(pairs), 4)
        return [(float(x), seconds) for x in scores]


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
    member_check_score: float | None = None
    member_rejected: int = 0
    member_check_exhausted: bool = False
    initial_failure: str = ""
    recovery_method: str = ""
    recovery_attempts: int = 0
    attempt_log: tuple[Mapping[str, Any], ...] = ()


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
    member_check: bool = False
    encoder_passes: int = 0
    text_rows: tuple[int, int] = (0, 0)  # conditioning rows without and with the added names

    def summary(self) -> list[str]:
        """One readable line per marker (or the bypass reason), then the warnings."""
        lines = [f"{e.phrase} \u2192 {'(unchanged)' if e.falls_back else e.answer}" for e in self.entries]
        if self.bypassed_reason:
            lines.append(f"not expanded: {self.bypassed_reason.replace('_', ' ')}")
        return [*lines, *(f"warning: {w}" for w in self.warnings)]

    def to_dict(self) -> dict[str, Any]:
        return {
            "algo_version": ALGO_VERSION,
            "enabled": self.enabled,
            "bypassed_reason": self.bypassed_reason,
            "pool_mode": self.pool_mode,
            "semantic_seed": self.semantic_seed,
            "reject_duplicates": self.reject_duplicates,
            "member_check": self.member_check,
            "token_spliced": self.token_spliced,
            "cache_hits": self.cache_hits,
            "total_candidate_seconds": round(self.total_candidate_seconds, 4),
            "encoder_passes": self.encoder_passes,
            "text_rows": list(self.text_rows),
            "markers": len(self.entries),
            "initially_unusable": sum(bool(e.initial_failure) for e in self.entries),
            "recovered": sum(bool(e.recovery_method) for e in self.entries),
            "unexpanded": sum(e.falls_back for e in self.entries),
            "summary": self.summary(),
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
                    "member_check_score": e.member_check_score,
                    "member_rejected": e.member_rejected,
                    "member_check_exhausted": e.member_check_exhausted,
                    "initial_failure": e.initial_failure,
                    "recovery_method": e.recovery_method,
                    "recovery_attempts": e.recovery_attempts,
                    "attempts": e.attempts,
                    "attempt_log": [dict(x) for x in e.attempt_log],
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


def _row_finder(hf_tok, ids: Sequence[int], prefix: str, user_text: str, *, tokenizer=None):
    """Function from a character span of ``user_text`` to its conditioning rows (as ``krea2_semantic._Alignment.rows``)."""
    t_end = _template_end_of(ids)
    ends = list(itertools.accumulate(len(p) for p in _token_bytes_native(tokenizer, hf_tok, ids)))
    head = len(_escape_roundtrip(prefix).encode("utf-8"))

    def rows(span: tuple[int, int]) -> tuple[int, ...]:
        if t_end < 0 or span[0] >= span[1]:
            return ()
        # The tokenizer reads composed Unicode.
        low = head + len(unicodedata.normalize("NFC", _escape_roundtrip(user_text[: span[0]])).encode("utf-8"))
        high = low + len(unicodedata.normalize("NFC", _escape_roundtrip(user_text[span[0]: span[1]])).encode("utf-8"))
        first = bisect.bisect_right(ends, low)
        last = bisect.bisect_left(ends, high)
        return tuple(k - t_end for k in range(max(first, t_end), min(last + 1, len(ids))) if ids[k] < SPECIAL_ID_MIN)

    return rows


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
            seg_prefix += _escape_roundtrip(between + m.phrase)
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


def splice_candidates(hf_tok, prefix: str, suffix: str, text: str,
                      candidates: Sequence[tuple[int, int, Sequence[int]]]) -> list[int]:
    """Token ids of templated ``text`` whose ``(start, end, ids)`` candidate spans keep their own token ids."""
    ids: list[int] = []
    head, cursor = prefix, 0
    for start, end, cand_ids in sorted(candidates):
        ids.extend(_raw_encode_ids(hf_tok, head + _escape_roundtrip(text[cursor:start])))
        ids.extend(int(t) for t in cand_ids)
        head, cursor = "", end
    ids.extend(_raw_encode_ids(hf_tok, head + _escape_roundtrip(text[cursor:]) + suffix))
    return ids


def tokenize_edited(clip, text: str, edits: Sequence[Mapping[str, Any]], report: "ExpansionReport"):
    """Tokens of an edited copy of ``report.expanded_text`` that keep the inserted candidate ids.

    ``edits`` are ``{"start", "end", "inserted"}`` in coordinates of the expanded text. A candidate that an
    edit touches is tokenized as ordinary text.
    """
    kept = []
    for e in report.entries:
        a, b = e.candidate_span
        if e.falls_back or any(x["start"] < b and x["end"] > a for x in edits):
            continue
        shift = sum(len(x["inserted"]) - (x["end"] - x["start"]) for x in edits if x["end"] <= a)
        kept.append((a + shift, b + shift, e.answer_ids))
    if not kept:
        return clip.tokenize(text)
    prefix, suffix = effective_template(clip.tokenizer)
    ids = splice_candidates(_qwen_wrapper(clip.tokenizer), prefix, suffix, text, kept)
    return {TOKENIZER_KEY: [[(t, 1.0) for t in ids]]}


def _usable_text(text: str) -> bool:
    """True when an answer can enter the prompt as a name: no escapes, template text, underscores or cut characters,
    NFC, and no sentence such as "Oak is excluded."."""
    if re.search(r"\b(is|are|was|were)\b", text, re.IGNORECASE):
        return False
    return ("_" not in text and "\\(" not in text and "\\)" not in text and "<|" not in text and "\ufffd" not in text
            and unicodedata.normalize("NFC", text) == text)


# Marks of a list, a remark or a complete sentence. They end the use of an answer that needed more tokens than usual.
_CLAUSE_RE = re.compile(r"[,;:()\u2014]|\.\s*$")


def _check_interrupt() -> None:
    try:
        import comfy.model_management
    except ImportError:
        return
    comfy.model_management.throw_exception_if_processing_interrupted()


def _single_batch_ids(tokens: Any) -> list[int] | None:
    """Token ids of a plain one-batch, unweighted Krea 2 token dict, else ``None``."""
    batches = tokens.get(TOKENIZER_KEY) if isinstance(tokens, Mapping) else None
    if not batches or len(batches) != 1 or len(tokens) != 1:
        return None
    if any(isinstance(p[0], bool) or not isinstance(p[0], int) or p[1] != 1.0 for p in batches[0]):
        return None
    return [int(p[0]) for p in batches[0]]


def resolve_and_tokenize(
    clip,
    text: str,
    cfg: ExpandConfig,
    *,
    protected_spans: Sequence[tuple[int, int]] = (),
    prefix_cache: PrefixKVCache | None = None,
    pool_cache: PoolCache | None = None,
    backend_factory: Callable[[Any, Any], Any] | None = None,
    resolver: Any | None = None,
) -> tuple[dict[str, list[list[tuple[int, float]]]], str, ExpansionReport]:
    """Expand ``[[phrase]]`` markers and return directly spliced ComfyUI ``tokens`` + report.

    When ``cfg.enabled`` is ``False``, callers skip this function completely for zero overhead.

    With a ``semantic_lm.Resolver``, any language model writes the names and only the text is expanded: the returned
    tokens are empty and the report has no conditioning rows. Without one, ``clip`` must be the Krea 2 text encoder.
    """
    def plain(reason: str, clean: str, *, enabled: bool = True, warnings: Sequence[str] = (),
              boundary_map: tuple[int, ...] = (), tokens=None):
        if tokens is None:
            tokens = clip.tokenize(clean) if resolver is None else {}
        return tokens, clean, ExpansionReport(
            enabled=enabled, bypassed_reason=reason, original_prompt=text, expanded_text=clean,
            token_spliced=False, entries=(), warnings=tuple(warnings), cache_hits=0, total_candidate_seconds=0.0,
            boundary_map=boundary_map, pool_mode=cfg.pool_mode, semantic_seed=cfg.semantic_seed,
            reject_duplicates=cfg.reject_duplicates,
        )

    if not cfg.enabled:
        return plain("disabled", text, enabled=False)
    tok_opts = dict(getattr(clip, "tokenizer_options", None) or {})
    parsed = parse_markers(
        text,
        protected=protected_spans,
        on_malformed=cfg.on_malformed,
    )

    def bypass(reason: str, why: str = "", tokens=None):
        # The marker syntax is always removed, so that brackets never reach the image model.
        extra = (f"semantic expansion bypassed: {why}",) if why and parsed.markers else ()
        return plain(reason, parsed.clean_text, warnings=(*parsed.warnings, *extra),
                     boundary_map=parsed.boundary_map, tokens=tokens)

    if not parsed.markers:
        return bypass("no_markers")
    if _has_multimodal_marker(text, tok_opts):
        return bypass("multimodal_inputs_active", "multimodal image inputs are not supported")
    if _has_scheduled_hooks(clip):
        return bypass("scheduled_clip_hooks_active", "scheduled CLIP hooks produce time-varying encoder states")
    if resolver is None:
        hf_tok = _qwen_wrapper(clip.tokenizer)
        if hf_tok is None:
            return bypass("unsupported_tokenizer", "CLIP does not expose Krea 2 Qwen3-VL tokenizer")

        prefix, suffix = effective_template(clip.tokenizer)
        plain_tokens = clip.tokenize(parsed.clean_text)
        if _single_batch_ids(plain_tokens) != _raw_encode_ids(hf_tok, prefix + _escape_roundtrip(parsed.clean_text) + suffix):
            return bypass("unsupported_tokenization",
                          "this prompt or CLIP uses its own chat template, embeddings, padding or token weights",
                          tokens=plain_tokens)
    else:
        hf_tok, plain_tokens = resolver.tok, {}
        prefix, suffix = resolver.name_frame()

    p_cache = _DEFAULT_PREFIX_CACHE if prefix_cache is None else prefix_cache
    c_cache = _DEFAULT_POOL_CACHE if pool_cache is None else pool_cache
    te_model = getattr(clip, "cond_stage_model", None)
    if resolver is not None:
        probed = resolver.precision
    else:
        probed = _probe_model_dtypes(clip) if backend_factory is None else None
    width = 1 if len(parsed.markers) <= SINGLE_ROW_MARKERS else ROW_WIDTH
    backend = None
    prefix_kv = None
    head_ids: list[int] = []
    start_str = prefix + cfg.wish

    def make_backend():
        if resolver is not None:
            return resolver.backend(parsed.clean_text)
        if backend_factory is None and hasattr(clip, "load_model"):
            clip.load_model(plain_tokens)
        return (backend_factory or ComfyQwen3VLBackend)(clip, hf_tok)

    if probed is not None:
        exec_dtype, te_prec = probed
    else:
        backend = make_backend()
        exec_dtype, te_prec = backend.execution_dtype(), backend.te_precision

    identity = _model_identity(clip, prefix, suffix, exec_dtype, te_prec,
                               need_persistent_digest=c_cache.disk_dir is not None)
    can_cache = identity.in_memory_cacheable or identity.persistent_cacheable
    # The request shows the prompt as the encoder receives it, without ComfyUI escapes.
    picture = _escape_roundtrip(parsed.clean_text)

    def ensure_backend_and_prefix():
        nonlocal backend, prefix_kv, head_ids
        if backend is None:
            backend = make_backend()
        if prefix_kv is None:
            sample_texts = [
                _raw_encode_ids(hf_tok, start_str + " " + cfg.request_template.format(picture=m.phrase, phrase=m.phrase, out=out) + suffix)
                for m in parsed.markers
                for out in ("", " It is not x.")
            ]
            head_ids = longest_common_prefix(sample_texts, len(_raw_encode_ids(hf_tok, start_str)))
            pk_key = prefix_cache_key(te_model, identity, head_ids,
                                      str(getattr(backend, "cache_tag", getattr(backend, "device", ""))))
            prefix_kv = p_cache.get(pk_key) if identity.in_memory_cacheable else None
            if prefix_kv is None:
                prefix_kv = backend.build_prefix(head_ids)
                if identity.in_memory_cacheable:
                    p_cache.put(pk_key, prefix_kv, cond_stage_model=te_model)
            if width > 1 and hasattr(backend, "extend_prefix"):
                # The groups of a large prompt share its text too. These rows live only as long as this run, because
                # they grow with the prompt. The last two tokens stay out, since the phrase could merge with them.
                shared = _raw_encode_ids(hf_tok, start_str + " " + cfg.request_template.split("{phrase}")[0].format(picture=picture))[:-2]
                if shared[: len(head_ids)] == head_ids and len(shared) > len(head_ids):
                    try:
                        prefix_kv, head_ids = backend.extend_prefix(prefix_kv, shared[len(head_ids):]), shared
                    except torch.OutOfMemoryError:
                        memory_ended()
        return backend, prefix_kv

    # Prompts above SINGLE_ROW_MARKERS compute groups of phrases. A group is computed and stored as a whole, and its
    # rows follow from the prompt, so no answer depends on the seeds or the cache of earlier runs.
    markers = parsed.markers
    started = time.perf_counter()
    draws = 0
    checks = cfg.reject_duplicates or cfg.member_check
    budget = max(cfg.max_retries if cfg.reject_duplicates else 0, cfg.member_check_retries if cfg.member_check else 0)
    # With the optional checks, small prompts replaced an unfinished answer by a new draw before answers could go on.
    continue_tokens = 0 if checks and width == 1 else cfg.continue_tokens
    generated_seconds = 0.0
    passes = 0
    out_of_memory = False
    warnings = list(parsed.warnings)

    def memory_ended() -> None:
        # Answers of single rows can differ from those of the group, so this run is not stored.
        nonlocal out_of_memory
        out_of_memory = True
        warnings.append("not enough device memory to compute the names in groups; they were computed one by one, "
                        "which takes longer and can change single names")

    def in_group(rows_call: str, arguments: tuple, single_call: Callable[[Any], Any], rows: Sequence[Any]) -> list:
        """Run a group in one batch, or row by row when the backend has no batch or the device memory ends."""
        _check_interrupt()
        call = getattr(backend, rows_call, None) if width > 1 and not out_of_memory else None
        if call is not None:
            try:
                return call(*arguments)
            except torch.OutOfMemoryError:
                memory_ended()
        if out_of_memory and backend.device.type == "cuda":
            torch.cuda.empty_cache()
        got = []
        for row in rows:
            _check_interrupt()
            got.append(single_call(row))
        return got

    def ask(rows: list[tuple[list[int], str, int, int]], plain_answer: bool) -> list[dict[str, Any]]:
        nonlocal generated_seconds, passes, draws
        draws += len(rows)
        ask_cfg = replace(cfg, heat=0.0 if plain_answer else cfg.heat, continue_tokens=continue_tokens)
        got = in_group("generate_rows", (prefix_kv, rows, ask_cfg), lambda row: backend.generate(prefix_kv, *row, ask_cfg), rows)
        generated_seconds += sum(float(g.get("seconds", 0.0)) for g in got)
        counts = [int(g.get("passes", 0)) for g in got]
        passes += max(counts) if width > 1 and not out_of_memory else sum(counts)
        return got

    def scored(pairs: list[tuple[str, str]]) -> list[tuple[float, float]]:
        nonlocal generated_seconds, passes
        if not callable(getattr(backend, "member_score", None)):
            raise ValueError("active CLIP backend does not support member_check")
        got = in_group("member_score_rows", (pairs,), lambda pair: backend.member_score(*pair), pairs)
        generated_seconds += sum(float(sec) for _, sec in got)
        passes += 1 if width > 1 and not out_of_memory else len(pairs)
        return got

    def judged(got: Mapping[str, Any]) -> dict[str, Any]:
        """The answer, and the reason when it cannot enter the prompt."""
        answer = str(got.get("text", UNFINISHED))
        ids = [int(t) for t in got.get("ids", ())]
        raw = str(got.get("raw_text", _raw_decode(hf_tok, ids) if ids else ""))
        # Control tokens such as <think> decode to text that the encoder would not read back.
        continued = int(got.get("continued", 0))
        if answer == UNFINISHED or not ids or (continued and _CLAUSE_RE.search(raw)):
            reason = "unfinished"
        elif any(t >= SPECIAL_ID_MIN if resolver is None else t in resolver.control_ids for t in ids) or not _usable_text(raw):
            reason = "unsafe"
        elif resolver is not None and _norm_words(answer) in _NO_ANSWERS:
            reason = "no_answer"
        else:
            reason = "" if _norm_words(answer) else "empty"
        return {"answer": answer, "raw_answer": raw, "ids": [] if reason else ids, "unfinished": bool(reason), "reason": reason,
                "continued": continued}

    def request_tail(template: str, phrase: str, out: str) -> list[int]:
        full = _raw_encode_ids(hf_tok, start_str + " " + template.format(
            picture=picture, phrase=_escape_roundtrip(phrase), out=out) + suffix)
        if full[: len(head_ids)] != head_ids:
            raise ValueError("stored instruction-prefix rows do not match this request")
        return full[len(head_ids):]

    def draw(requests: Sequence[tuple[str, int, int, Sequence[Mapping[str, Any]]]]) -> list[dict[str, Any]]:
        """One entry for each ``(phrase, slot, draw_seed, earlier entries)``, computed as one group.

        An unusable answer is always replaced: first by new draws with their own noise, then by the most likely
        answer. The optional checks have a budget of their own, so neither uses up the attempts of the other.
        """
        ensure_backend_and_prefix()
        rows = []
        for phrase, slot, draw_seed, earlier in requests:
            asked: dict[str, str] = {}
            for e in earlier:
                if e["listed"]:
                    asked.setdefault(_norm_words(str(e["answer"])), str(e["answer"]))
            out = _format_without(list(asked.values()), cfg.exclusion_template)
            rows.append({"phrase": phrase, "slot": slot, "seed": draw_seed, "out": (" " + out) if out else "",
                         "tail": request_tail(cfg.request_template, phrase, (" " + out) if out else ""), "echoes": 0,
                         "last_echo": None,
                         "known": {_norm_words(str(e["answer"])) for e in earlier if not e["unfinished"]},
                         "log": [], "seconds": 0.0, "failed_checks": 0, "unusable": 0, "plain": False, "scores": {},
                         "best_duplicate": None, "best_member": None, "saw_duplicate": False, "member_rejected": 0})

        pending = rows
        while pending:
            for plain_answer in (False, True):
                group = [r for r in pending if r["plain"] == plain_answer]
                if not group:
                    continue
                got = ask([(r["tail"], r["phrase"], r["slot"], retry_draw_seed(r["seed"], len(r["log"]))) for r in group],
                          plain_answer)
                for r, g in zip(group, got):
                    r["seconds"] += float(g.get("seconds", 0.0))
                    r["this"], r["score"] = judged(g), None
                    r["duplicate"] = not r["this"]["unfinished"] and _norm_words(r["this"]["answer"]) in r["known"]
                    # A name that repeats its phrase adds nothing. The last one stays when the model gives no other.
                    r["echo"] = (resolver is not None and r["echoes"] < cfg.recovery_draws and not r["this"]["unfinished"]
                                 and _norm_words(r["this"]["answer"]) == _norm_words(r["phrase"]))
            if cfg.member_check:
                to_score = [r for r in pending if not r["this"]["unfinished"] and not r["echo"]
                            and not (cfg.reject_duplicates and r["duplicate"])]
                fresh_scores = [r for r in to_score if r["this"]["answer"] not in r["scores"]]
                if fresh_scores:
                    for r, (score, sec) in zip(fresh_scores, scored([(r["phrase"], r["this"]["answer"]) for r in fresh_scores])):
                        r["scores"][r["this"]["answer"]] = float(score)
                        r["seconds"] += float(sec)
                for r in to_score:
                    r["score"] = r["scores"][r["this"]["answer"]]
            again = []
            for r in pending:
                this, unusable = r["this"], r["this"]["unfinished"]
                if r["echo"]:
                    this["attempt"], r["last_echo"] = len(r["log"]), this
                    r["log"].append({"method": "most_likely" if r["plain"] else "draw", "result": "echo",
                                     "answer": this["raw_answer"], "continued_tokens": this["continued"]})
                    r["echoes"] += 1
                    r["tail"] = request_tail(ECHO_REQUEST, r["phrase"], r["out"])
                    again.append(r)
                    continue
                duplicate = cfg.reject_duplicates and r["duplicate"]
                misfit = r["score"] is not None and r["score"] < 0.0
                if duplicate:
                    r["best_duplicate"] = this
                if r["score"] is not None and (r["best_member"] is None or r["score"] > r["best_member"][0]):
                    r["best_member"] = (r["score"], this)
                r["member_rejected"] += misfit
                this["attempt"] = len(r["log"])
                r["log"].append({"method": "most_likely" if r["plain"] else "draw",
                                 "result": this["reason"] or ("duplicate" if duplicate else "misfit" if misfit else "used"),
                                 "answer": this["raw_answer"], "continued_tokens": this["continued"]})
                r["settled"] = not (unusable or duplicate or misfit)
                if r["settled"] or r["plain"]:
                    continue
                if unusable:
                    r["unusable"] += 1
                    if r["unusable"] > cfg.recovery_draws:
                        if r["best_duplicate"] or r["best_member"]:
                            continue
                        r["plain"] = True
                else:
                    r["failed_checks"] += 1
                    if r["failed_checks"] > budget:
                        continue
                    r["saw_duplicate"] |= duplicate
                again.append(r)
            pending = again
        return [entry(r) for r in rows]

    def entry(r: dict[str, Any]) -> dict[str, Any]:
        """The stored record of a finished row of :func:`draw`."""
        this, score = r["this"], r["score"]
        if this["unfinished"] and r["last_echo"]:
            this = r["last_echo"]
        kept_member = kept_duplicate = False
        if not r["settled"] and cfg.member_check and r["best_member"] is not None:
            (score, this), kept_member = r["best_member"], True
        elif not r["settled"] and r["best_duplicate"] is not None:
            this, score, kept_duplicate = r["best_duplicate"], None, True
        failures = [x for x in r["log"] if x["result"] in ("unfinished", "unsafe", "empty", "no_answer")]
        if kept_member or kept_duplicate:
            r["log"][this["attempt"]]["kept"] = True
        before = [x for x in failures if x in r["log"][: this["attempt"]]]
        recovered = (bool(before) or this["continued"] > 0) and not this["unfinished"]
        if this["unfinished"]:
            status = "fallback_unfinished"
        elif kept_member and cfg.reject_duplicates:
            status = "exhausted_kept_best_member"
        elif not cfg.reject_duplicates:
            status = "not_checked"
        elif kept_duplicate:
            status = "exhausted_kept_duplicate"
        else:
            status = "replaced_duplicate" if r["saw_duplicate"] else "recovered_from_unfinished" if recovered else "unique"
        first = r["log"][0]
        return {
            "position": r["slot"],
            **this,
            # Later requests of a small prompt do not name a recovered answer, so they stay as they were without it.
            "listed": not this["unfinished"] and (not recovered or checks or width > 1),
            "duplicate_rejected": status == "replaced_duplicate",
            "duplicate_status": status,
            "duplicate_rejection_attempted": r["saw_duplicate"],
            "duplicate_rejection_succeeded": status == "replaced_duplicate",
            "unfinished_retry_attempted": bool(failures) and len(r["log"]) > 1,
            "retries_exhausted": checks and not r["settled"],
            "member_check_score": None if score is None else round(float(score), 3),
            "member_rejected": r["member_rejected"],
            "member_check_exhausted": kept_member,
            "initial_failure": "unfinished" if first["continued_tokens"] else first["result"] if first in failures else "",
            "recovery_method": "" if not recovered else "most_likely" if r["plain"] else "new_draw" if before else "continued",
            "recovery_attempts": len(r["log"]) - 1 if failures else 0,
            "attempts": len(r["log"]),
            "attempt_log": r["log"],
            "seconds": r["seconds"],
        }

    this_run: dict[str, list[dict[str, Any]]] = {}  # answers of this run, also when nothing can be stored
    computed: set[tuple[str, int]] = set()

    def stored(names: Sequence[str], block_id: int, draw_seed: int, layers: int,
               make: Callable[[int, list[dict[str, Any]]], list[dict[str, Any]]],
               single: Mapping[str, Any] | None = None) -> tuple[list[dict[str, Any]], bool]:
        """``layers`` answers for each of ``names``, layer after layer, extended by ``make(layer, entries)``."""
        key = pool_cache_key(cfg=cfg, block_id=block_id, draw_seed=draw_seed, prompt_text=parsed.clean_text,
                             phrase=names[0] if width == 1 else json.dumps(list(names)), identity=identity,
                             single=single, echo_request="" if resolver is None else ECHO_REQUEST)
        entries = this_run.get(key)
        if entries is None:
            entries = (c_cache.get(key, allow_disk=identity.persistent_cacheable) if can_cache else None) or []
            this_run[key] = entries
        while len(entries) < layers * len(names):
            layer = len(entries) // len(names)
            entries.extend(make(layer, entries))
            computed.add((key, layer))
            # Answers are a function of the key, unusable ones included, so every completed layer is kept.
            c_cache.put(
                key,
                entries,
                cacheable=can_cache and not out_of_memory,
                persist=identity.persistent_cacheable and not any(e["unfinished"] for e in entries),
                scope=identity.model_scope if not identity.persistent_cacheable else None,
                owner=te_model if not identity.persistent_cacheable else None,
            )
        return entries, (key, layers - 1) not in computed

    # Markers with the same phrase take different names. ``turn`` counts the markers of one phrase before this one.
    same: dict[str, list[MarkerSpan]] = {}
    for m in markers:
        same.setdefault(_norm_words(m.phrase), []).append(m)
    turn = {m.index: k for group in same.values() for k, m in enumerate(group)}

    def long_pool(phrase: str) -> int:
        """Entries that a phrase needs when it is marked so often that its pool would run out of names, else 0."""
        count = 2 * len(same[_norm_words(phrase)])
        return count if count > cfg.pool_size else 0

    phrases = list(dict.fromkeys(m.phrase for m in markers))
    usual = [p for p in phrases if not long_pool(p)]
    groups = [usual[i: i + width] for i in range(0, len(usual), width)] + [[p] for p in phrases if long_pool(p)]
    place = {phrase: (group, row) for group in groups for row, phrase in enumerate(group)}

    def pool(phrase: str, block_id: int, size: int) -> tuple[list[dict[str, Any]], bool]:
        """The first ``size`` entries of the pool of ``phrase``."""
        if not size:
            return [], True
        group, row = place[phrase]
        seed = block_draw_seed(cfg.draw_seed, block_id)
        entries, hit = stored(group, block_id, seed, size, lambda layer, have: draw(
            [(p, layer, seed, have[k:: len(group)]) for k, p in enumerate(group)]))
        return entries[row: size * len(group): len(group)], hit

    block_id, _ = block_address(cfg.semantic_seed, cfg.pool_mode, cfg.pool_size)
    beyond_first_block = cfg.pool_mode == "anchored" and int(cfg.semantic_seed) not in range(cfg.pool_size)
    used: dict[str, list[tuple[int, dict[str, Any]]]] = {key: [] for key in same}
    picked: dict[int, tuple[int, dict[str, Any], bool]] = {}

    def open_slots(m: MarkerSpan) -> list[int]:
        """Slots for ``m`` in order of preference, without those of earlier markers of the phrase."""
        key = _norm_words(m.phrase)
        slot = marker_slot(cfg.semantic_seed, cfg.pool_mode, cfg.pool_size, m.index, len(markers))
        order = [(slot + k) % cfg.pool_size for k in range(cfg.pool_size)]
        order += range(cfg.pool_size, long_pool(m.phrase))
        taken = {s for s, _ in used[key]}
        return [k for k in order if k not in taken] or order

    direct = cfg.pool_mode == "direct"
    if direct or beyond_first_block:
        seed = single_draw_seed(cfg.draw_seed, cfg.semantic_seed)
        for k in range(max(map(len, same.values()))):
            members = [m for m in markers if turn[m.index] == k]
            for part in (members[i: i + width] for i in range(0, len(members), width)):
                slots = [open_slots(m)[0] for m in part]
                before = [[{**e, "listed": not e["unfinished"]} for _, e in used[_norm_words(m.phrase)]] for m in part]
                names = [[str(e["answer"]) for e in b if not e["unfinished"]] for b in before]

                # The pools are read inside ``make_single``, so a stored answer never computes an evicted pool again.
                def make_single(_layer, _have, _part=part, _slots=slots, _before=before):
                    if direct:
                        # Give each occurrence its own noise even when several markers share a slot.
                        return draw([(m.phrase, slot, single_draw_seed(seed, m.index), b)
                                     for m, slot, b in zip(_part, _slots, _before)])
                    return draw([(m.phrase, slot, seed, pool(m.phrase, 0, slot)[0] + b)
                                 for m, slot, b in zip(_part, _slots, _before)])

                single = {"slots": slots, "used": names}
                if direct:
                    single["direct_indices"] = [m.index for m in part]
                entries, hit = stored([m.phrase for m in part], 0, seed, 1, make_single, single=single)
                for m, slot, pick, known in zip(part, slots, entries, names):
                    if (known and not pick["unfinished"] and pick["duplicate_status"] != "exhausted_kept_duplicate"
                            and _norm_words(str(pick["answer"])) in {_norm_words(n) for n in known}):
                        warnings.append(f"marker {m.index} ({m.phrase!r}) slot {slot} repeated earlier marker name "
                                        f"{pick['answer']!r} despite text exclusion")
                    used[_norm_words(m.phrase)].append((slot, pick))
                    picked[m.index] = (slot, pick, hit)
    else:
        for m in markers:
            taken = used[_norm_words(m.phrase)]
            known = {_norm_words(str(e["answer"])) for _, e in taken if not e["unfinished"]}
            order, hit = open_slots(m), True
            for slot in order:
                entries, found = pool(m.phrase, block_id, slot + 1)
                pick, hit = entries[slot], hit and found
                if not known or not (pick["unfinished"] or _norm_words(str(pick["answer"])) in known):
                    break
            else:
                if not pick["unfinished"]:
                    warnings.append(f"marker {m.index} ({m.phrase!r}) could not find a distinct name across "
                                    f"{len(order)} pool entries; repeated {pick['answer']!r}")
            taken.append((slot, pick))
            picked[m.index] = (slot, pick, hit)

    chosen: list[tuple[str, tuple[int, ...]] | None] = []
    picks: list[tuple[MarkerSpan, int, dict[str, Any], bool]] = []
    for m in markers:
        slot, pick, hit = picked[m.index]
        if pick["unfinished"]:
            chosen.append(None)
            warnings.append(f"marker {m.index} ({m.phrase!r}) slot {slot}: the encoder gave no usable name in "
                            f"{pick['attempts']} attempts ({pick['reason']}); the phrase stays unexpanded")
        else:
            chosen.append((str(pick["raw_answer"]), tuple(int(t) for t in pick["ids"])))
            if pick["duplicate_status"] == "exhausted_kept_duplicate":
                warnings.append(f"marker {m.index} ({m.phrase!r}) slot {slot} exhausted {pick['attempts'] - 1} "
                                f"retry/retries; kept duplicate {pick['answer']!r}")
            elif pick["member_check_exhausted"]:
                warnings.append(
                    f"marker {m.index} ({m.phrase!r}) slot {slot} exhausted {pick['attempts'] - 1} "
                    f"member-check retry/retries; kept highest-scoring usable answer {pick['answer']!r} "
                    f"(score={pick['member_check_score']})"
                )
        picks.append((m, slot, pick, hit))

    spliced_ids, expanded_text, insertions, phrase_spans, cand_spans = _splice_tokens_direct(
        hf_tok, prefix, suffix, parsed.clean_text, parsed.markers, chosen
    )
    any_spliced = resolver is None and any(c is not None for c in chosen)
    final_tokens = {TOKENIZER_KEY: [[(int(tid), 1.0) for tid in spliced_ids]]} if any_spliced else plain_tokens
    if resolver is None:
        final_ids = [int(t[0]) for t in final_tokens[TOKENIZER_KEY][0]]
        text_rows = [len(ids) - max(_template_end_of(ids), 0) for ids in (_single_batch_ids(plain_tokens), final_ids)]
        rows_of = _row_finder(hf_tok, final_ids, prefix, expanded_text, tokenizer=clip.tokenizer)
    else:
        text_rows = [0, 0]

        def rows_of(_span):
            return ()
    if text_rows[1] > REFERENCE_TEXT_ROWS:
        warnings.append(f"the prompt has {text_rows[1]} text rows with the added names and {text_rows[0]} without; Krea 2 "
                        f"was published for up to {REFERENCE_TEXT_ROWS}. Nothing is cut, but the picture may follow "
                        "parts of the prompt less well")
    report_entries = []
    for (m, slot, pick, hit), p_sp, c_sp in zip(picks, phrase_spans, cand_spans):
        fb = bool(pick["unfinished"])
        report_entries.append(
            ExpansionEntry(
                index=m.index,
                phrase=m.phrase,
                block_id=block_id,
                slot=slot,
                answer="" if fb else str(pick["answer"]),
                raw_answer="" if fb else str(pick["raw_answer"]),
                answer_ids=() if fb else tuple(int(t) for t in pick["ids"]),
                falls_back=fb,
                duplicate_rejected=pick["duplicate_rejected"],
                attempts=pick["attempts"],
                cache_hit=hit,
                seconds=pick["seconds"],
                phrase_span=p_sp,
                candidate_span=c_sp,
                phrase_rows=() if fb else rows_of(p_sp),
                candidate_rows=() if fb else rows_of(c_sp),
                duplicate_status=pick["duplicate_status"],
                duplicate_rejection_attempted=pick["duplicate_rejection_attempted"],
                duplicate_rejection_succeeded=pick["duplicate_rejection_succeeded"],
                unfinished_retry_attempted=pick["unfinished_retry_attempted"],
                retries_exhausted=pick["retries_exhausted"],
                member_check_score=pick.get("member_check_score"),
                member_rejected=int(pick.get("member_rejected", 0)),
                member_check_exhausted=bool(pick.get("member_check_exhausted", False)),
                initial_failure=pick["initial_failure"],
                recovery_method=pick["recovery_method"],
                recovery_attempts=pick["recovery_attempts"],
                attempt_log=tuple(pick["attempt_log"]),
            )
        )

    report = ExpansionReport(
        enabled=True,
        bypassed_reason=None,
        original_prompt=text,
        expanded_text=expanded_text,
        token_spliced=any_spliced,
        entries=tuple(report_entries),
        warnings=tuple(warnings),
        cache_hits=sum(hit for *_, hit in picks),
        total_candidate_seconds=generated_seconds,
        insertions=insertions,
        boundary_map=parsed.boundary_map,
        pool_mode=cfg.pool_mode,
        semantic_seed=cfg.semantic_seed,
        reject_duplicates=cfg.reject_duplicates,
        member_check=cfg.member_check,
        encoder_passes=passes,
        text_rows=tuple(text_rows),
    )
    logger.info("Semantic expansion (%s) markers=%d draws=%d encoder_passes=%d cache_hits=%d wall_seconds=%.3f",
                cfg.pool_mode, len(markers), draws, passes, report.cache_hits, time.perf_counter() - started)
    for line in report.summary():
        logger.info("Semantic expand (%s, seed %d): %s", cfg.pool_mode, cfg.semantic_seed, line)
    return final_tokens, expanded_text, report
