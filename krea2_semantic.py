"""Semantic token targets and selective token guidance for Krea 2.

Krea 2 conditions on Qwen3-VL hidden states of the templated prompt (system
turn, user turn, assistant opening). ComfyUI tokenizes the whole templated
text in one call with prompt weighting disabled (``disable_weights=True``):
``(word:1.3)`` syntax is not interpreted and has no effect on Krea 2. The
text encoder strips the template prefix (``template_end``), so conditioning
row ``j`` is token ``template_end + j``. Inside the DiT the text stream keeps
its length through ``txtfusion`` and ``txtmlp`` and is concatenated before the
image tokens, so joint-sequence text row ``j`` is conditioning row ``j``.

This module resolves named groups of target phrases to the exact conditioning
rows of their subword tokens, records the provenance needed to reject stale
metadata, and defines the token guidance configuration consumed by the ASAG
runtime (``krea2_nag``).

Operators (image queries, one guided block; T, H_k, I are attention outputs
over the positive text keys, the keys of group k, and the image keys; L_* the
corresponding log-sum-exps; r_k = exp(L_Hk - L_T) the share of group k in the
text partition; g_k the group gain after the schedule and block weights):

* ``selective_log_odds``: add ``log g_k`` to the logits of group-k keys::

      L'_T = L_T + log(1 + sum_k (g_k - 1) r_k)
           = logsumexp(L_Hk + log g_k ..., L_O)          (O: other text keys)
      T'   = (T + sum_k (g_k - 1) r_k H_k) / (1 + sum_k (g_k - 1) r_k)

  T', L'_T replace T, L_T before ASAG: the global text gain, resolution
  compensation and every ASAG contrast then act on the reweighted text
  partition (each applied once).

* ``independent_residual``: the ASAG output is computed unchanged, then::

      C   = sum_k (g_k - 1) m_Hk (H_k - I),   m_Hk = r_k * m
      out = A_ASAG + bound(C)

  with m the text mass after the global gain and compensation
  (``mass_basis=adjusted``) or the native text mass (``native``). C has its
  own normalization and limit relative to A_ASAG (``budget=independent``) or
  joins the ASAG correction before its bound (``budget=shared_with_asag``).

A uniform text gain (``text_attention_gain``) multiplies every text key's
weight by the same factor and leaves the relative weights within the text
partition unchanged; only a per-group gain changes them.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import re
import unicodedata
from typing import Optional

import torch

try:
    from . import krea2_guidance_ops as ops
except ImportError:  # standalone (tests)
    import krea2_guidance_ops as ops  # type: ignore

METADATA_KEY = "krea2_semantic"
COUNTERFACTUAL_KEY = "krea2_semantic_counterfactual"
METADATA_VERSION = 2
TOKENIZER_KEY = "qwen3vl_4b"
# Qwen2 vocabulary: ids >= 151643 are special / added tokens (<|endoftext|>, <|im_start|>, ...).
SPECIAL_ID_MIN = 151643
IM_START, USER, NEWLINE = 151644, 872, 198

MODES = ("selective_log_odds", "independent_residual")
BUDGETS = ("independent", "shared_with_asag")
MASS_BASES = ("adjusted", "native")
OCCURRENCES = ("all", "first")
TOKEN_STAGE_SCOPES = ("inherit", "all", "planner_only", "refinement_only", "intermediate_only", "final_only",
                      "planner_and_intermediate")
# Gain range. Selective gains below 1 subtract a group's share from the text
# partition; the subtraction loses relative precision as (1 - g) / g for a
# group that holds nearly all text mass, so gains stay >= 0.5.
GAIN_RANGE = (0.5, 4.0)
# Smallest composed gain g ** (schedule weight x block multiplier) of an attenuating selective_log_odds
# group: the rewrite's denominator 1 + (g - 1) r is then >= 0.5 for every text share r.
MIN_SELECTIVE_EFFECTIVE_GAIN = 0.5
RETENTION_RANGE = (0.0, 4.0)
PARTITION_CHUNK_MB = 256
PARTITION_CHUNK_RANGE = (0, 65536)
COUNTERFACTUAL_POLICIES = ("none", "remove", "replace")
# selective_log_odds: which parts of the reweighted text partition (T', L'_T) replace (T, L_T) before ASAG.
#   coupled             T', L'_T  (the selective log-odds rewrite)
#   preserve_text_mass  T', L_T   (semantic mixture only; native text log-mass)
#   mass_only           T,  L'_T  (text log-mass change only; native mixture)
MASS_POLICIES = ("coupled", "preserve_text_mass", "mass_only")
# Execution of the group partitions: one partition per group with an effective gain other than 1 (off), or one
# partition per distinct effective log gain over the union of its groups' keys (exact_equal_gain).
CONSOLIDATIONS = ("exact_equal_gain", "off")
PROVENANCE_MODES = ("off", "log", "log_and_file")
GROUP_OVERRIDE_KEYS = ("gain", "stage", "sigma_start", "sigma_end", "schedule", "blocks")
_NAME = re.compile(r"^[A-Za-z0-9_\-]+$")


class SemanticUnsupported(ValueError):
    """A semantic target or token guidance request that cannot be executed correctly."""


# ---------------------------------------------------------------------------
# Target syntax
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TargetGroup:
    name: str
    phrases: tuple


def parse_targets(text: str) -> tuple:
    """Groups from ``targets``: one group per line, ``name: phrase | phrase``.

    A line without a ``name:`` prefix is named ``group<N>`` (its line
    number among non-empty lines). A prefix is a name only when it consists
    of letters, digits, ``_`` and ``-``; otherwise the whole line is phrases.
    Phrases are separated by ``|`` and stripped; empty phrases are rejected.
    """
    if not isinstance(text, str):
        raise SemanticUnsupported("targets must be a string")
    groups, names = [], set()
    for line in (l.strip() for l in text.splitlines()):
        if not line or line.startswith("#"):
            continue
        name, body = None, line
        head, sep, tail = line.partition(":")
        if sep and _NAME.match(head.strip()):
            name, body = head.strip(), tail
        if name is None:
            name = f"group{len(groups) + 1}"
        phrases = tuple(p.strip() for p in body.split("|"))
        if not phrases or any(not p for p in phrases):
            raise SemanticUnsupported(f"target group {name!r} has an empty phrase")
        if name in names:
            raise SemanticUnsupported(f"target group name {name!r} is used twice")
        names.add(name)
        groups.append(TargetGroup(name, tuple(dict.fromkeys(phrases))))
    return tuple(groups)


# ---------------------------------------------------------------------------
# Inline weighting syntax
# ---------------------------------------------------------------------------
_GAIN = re.compile(r"^(?:\d+(?:\.\d*)?|\.\d+)$")
_INLINE_ESCAPES = {"(": "(", ")": ")", ":": ":"}


@dataclass(frozen=True)
class Annotation:
    """One inline-weighted span: ``phrase`` at ``[start, end)`` of the clean prompt."""
    phrase: str
    start: int
    end: int
    gain: float
    name: str               # group name: explicit (``@name``) or derived from the phrase
    explicit_name: bool


@dataclass(frozen=True)
class InlinePrompt:
    """A prompt with inline attention weights, split into its clean text and its annotations."""
    annotated: str          # the received text (NFC)
    clean: str              # the text the tokenizer receives
    annotations: tuple

    def groups(self) -> tuple:
        """``(name, phrases, [(phrase, start, end), ...], gain)`` per group, in first-annotation order.

        Annotations naming the same group (``@name``) join it; they must agree on the gain.
        """
        order, members = [], {}
        for a in self.annotations:
            if a.name not in members:
                order.append(a.name)
                members[a.name] = []
            members[a.name].append(a)
        out = []
        for name in order:
            items = members[name]
            gains = {a.gain for a in items}
            if len(gains) != 1:
                raise SemanticUnsupported(
                    f"inline group {name!r} is annotated with different gains ({', '.join(f'{g:g}' for g in sorted(gains))}); "
                    "a group has one gain: use different group names")
            phrases = tuple(dict.fromkeys(a.phrase for a in items))
            out.append((name, phrases, [(a.phrase, a.start, a.end) for a in items], items[0].gain))
        return tuple(out)


def _slug(phrase: str) -> str:
    """Group name of an unnamed annotation: the phrase in ASCII letters and digits joined by '_'."""
    ascii_text = unicodedata.normalize("NFKD", phrase).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^A-Za-z0-9]+", "_", ascii_text).strip("_").lower()[:40].strip("_")


def parse_inline(text: str, reserved=()) -> InlinePrompt:
    """Parse inline attention weights.

    Grammar (the text is first normalized to Unicode NFC)::

        prompt     := ( literal | escape | annotation )*
        escape     := "\\(" | "\\)" | "\\:"          -> the literal character
        annotation := "(" body ":" gain [ "@" name ] ")"
        gain       := digits [ "." digits ] | "." digits
        name       := [A-Za-z0-9_-]+

    ``body`` is any text without unescaped parentheses; it may contain ``:``
    (the gain is the text after the last unescaped ``:``). Leading and
    trailing whitespace of the body stays in the clean prompt but is not
    part of the weighted span. Nested annotations, parenthesized text without
    a gain, unbalanced parentheses, empty bodies and malformed gains are
    rejected. Every annotation weights only its own occurrence; annotations
    without ``@name`` get a group of their own, named from the phrase
    (``_2``, ``_3`` ... for repeats); annotations with the same ``@name`` form
    one group and must share its gain. A generated name is unique among
    explicit ``@name``s, the ``reserved`` names (explicit target groups) and
    every other generated name.
    """
    if not isinstance(text, str):
        raise SemanticUnsupported("the prompt must be a string")
    text = _nfc(text)
    clean = []          # clean prompt characters
    spans = []          # (phrase, start, end, gain, name or None)
    body = None         # characters of the open annotation: [(char, escaped), ...]
    opened = 0          # text index of the open '('
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == "\\" and i + 1 < n and text[i + 1] in _INLINE_ESCAPES:
            char, escaped, i = text[i + 1], True, i + 2
        elif c == "(":
            if body is not None:
                raise SemanticUnsupported(
                    f"nested parentheses at character {i}: inline weights cannot be nested; write literal "
                    "parentheses as \\( and \\)")
            body, opened, i = [], i, i + 1
            continue
        elif c == ")":
            if body is None:
                raise SemanticUnsupported(f"unbalanced ')' at character {i}; write a literal parenthesis as \\)")
            source = text[opened:i + 1]
            # The gain follows the last unescaped ':'.
            split = max((k for k, (ch, esc) in enumerate(body) if ch == ":" and not esc), default=None)
            tail = "".join(ch for ch, _ in body[split + 1:]) if split is not None else ""
            gain_text, at, name = tail.partition("@")
            if split is None or not _GAIN.match(gain_text.strip()) or (at and not _NAME.match(name)):
                raise SemanticUnsupported(
                    f"parenthesized text {source!r} is not an inline weight '(text:gain)' or "
                    "'(text:gain@name)'; write literal parentheses as \\( and \\)")
            gain = float(gain_text)
            if not GAIN_RANGE[0] <= gain <= GAIN_RANGE[1]:
                raise SemanticUnsupported(
                    f"inline weight {source!r}: gain {gain:g} is outside [{GAIN_RANGE[0]:g}, {GAIN_RANGE[1]:g}]")
            phrase_text = "".join(ch for ch, _ in body[:split])
            stripped = phrase_text.strip()
            if not stripped:
                raise SemanticUnsupported(f"inline weight {source!r} has an empty phrase")
            start = len(clean) + len(phrase_text) - len(phrase_text.lstrip())
            clean.extend(phrase_text)
            spans.append((stripped, start, start + len(stripped), gain, name if at else None))
            body, i = None, i + 1
            continue
        else:
            char, escaped, i = c, False, i + 1
        if body is not None:
            body.append((char, escaped))
        else:
            clean.append(char)
    if body is not None:
        raise SemanticUnsupported(f"unbalanced '(' at character {opened}; write a literal parenthesis as \\(")
    out = "".join(clean)
    annotations, used = [], {}
    # Every name in use: explicit @names, reserved names (explicit target groups) and every name
    # generated so far. A generated name never equals any of them; the per-base counters only find
    # the next free suffix.
    taken = {s[4] for s in spans if s[4] is not None} | set(reserved)
    for phrase, start, end, gain, name in spans:
        if name is not None:
            annotations.append(Annotation(phrase, start, end, gain, name, True))
            continue
        base = _slug(phrase) or "weight"
        count = used.get(base, 0)
        while True:
            count += 1
            name = base if count == 1 else f"{base}_{count}"
            if name not in taken:
                break
        used[base] = count
        taken.add(name)
        annotations.append(Annotation(phrase, start, end, gain, name, False))
    if _nfc(out) != out:
        raise SemanticUnsupported(
            "removing the inline weights joins a combining character to a neighboring character (NFC changes "
            "the clean prompt); move the annotation boundary")
    return InlinePrompt(text, out, tuple(annotations))


# ---------------------------------------------------------------------------
# Tokenizer alignment
# ---------------------------------------------------------------------------
def _bytes_to_unicode() -> dict:
    """GPT-2 / Qwen2 byte-level alphabet: byte -> printable character."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


_BYTE_DECODER = {c: b for b, c in _bytes_to_unicode().items()}


def token_bytes(hf_tokenizer, ids) -> list:
    """Exact UTF-8 bytes each token id contributes to the tokenized text."""
    added = {}
    decoder = getattr(hf_tokenizer, "added_tokens_decoder", None)
    if isinstance(decoder, dict):
        added = {int(k): getattr(v, "content", str(v)) for k, v in decoder.items()}
    pieces = hf_tokenizer.convert_ids_to_tokens(list(ids))
    out = []
    for token_id, piece in zip(ids, pieces):
        if token_id in added:
            out.append(added[token_id].encode("utf-8"))
            continue
        if piece is None:
            raise SemanticUnsupported(f"token id {token_id} has no vocabulary entry")
        try:
            out.append(bytes(_BYTE_DECODER[c] for c in piece))
        except KeyError:
            raise SemanticUnsupported(f"token {piece!r} is not a byte-level piece; unsupported tokenizer") from None
    return out


def template_end(ids) -> int:
    """The prefix length Krea2TEModel.encode_token_weights strips (same algorithm)."""
    end, count = -1, 0
    for i, value in enumerate(ids):
        if value == IM_START and count < 2:
            end = i
            count += 1
    if len(ids) > end + 3 and ids[end + 1] == USER and ids[end + 2] == NEWLINE:
        end += 3
    return end


def _escape_roundtrip(text: str) -> str:
    """The text ComfyUI's SDTokenizer actually tokenizes (escape_important / unescape_important)."""
    try:
        from comfy.sd1_clip import escape_important, unescape_important
    except ImportError:  # standalone tests: the same two replacements
        def escape_important(t):
            return t.replace("\\)", "\0\1").replace("\\(", "\0\2")

        def unescape_important(t):
            return t.replace("\0\1", ")").replace("\0\2", "(")
    return unescape_important(escape_important(text))


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


@dataclass(frozen=True)
class Occurrence:
    phrase: str
    start: int            # character offsets in the tokenized prompt text (NFC, after escape handling)
    end: int
    rows: tuple           # conditioning rows of the tokens covering it


@dataclass(frozen=True)
class ResolvedGroup:
    name: str
    phrases: tuple
    rows: tuple           # sorted, unique conditioning rows
    token_ids: tuple
    pieces: tuple         # decoded text of each selected token
    occurrences: tuple
    # Default gain of an inline-weighted group (None: explicit target group without a gain of its own).
    gain: Optional[float] = None
    source: str = "explicit"   # "explicit" (targets) or "inline" (annotation in the prompt)

    def describe(self) -> dict:
        out = {"name": self.name, "source": self.source, "phrases": list(self.phrases), "rows": list(self.rows),
               "token_ids": list(self.token_ids), "pieces": list(self.pieces),
               "occurrences": [{"phrase": o.phrase, "start": o.start, "end": o.end, "rows": list(o.rows)}
                               for o in self.occurrences]}
        if self.gain is not None:
            out["gain"] = self.gain
        return out


@dataclass(frozen=True)
class SemanticMetadata:
    """Resolved targets of one encoded prompt, with provenance.

    ``fingerprints`` are SHA-256 digests of the conditioning tensors this
    metadata was produced with (one per conditioning entry); a consumer
    rejects a conditioning whose tensor is not one of them.
    """
    version: int
    prompt_sha256: str
    ids_sha256: str
    template_end: int
    token_count: int
    rows: int
    groups: tuple
    options: tuple
    fingerprints: tuple = ()
    tokenizer: str = ""
    # Token ids of the conditioning rows (the sequence after template_end).
    ids: tuple = ()
    # The prompt text that was tokenized (after inline-annotation removal) and, for an inline-weighted
    # prompt, the annotated text it was parsed from.
    prompt: str = ""
    annotated_prompt: str = ""

    def group(self, name: str) -> ResolvedGroup:
        for g in self.groups:
            if g.name == name:
                return g
        raise SemanticUnsupported(
            f"target group {name!r} is not resolved in the semantic conditioning "
            f"(available: {', '.join(g.name for g in self.groups) or 'none'})")

    def describe(self) -> dict:
        return {"version": self.version, "prompt_sha256": self.prompt_sha256, "ids_sha256": self.ids_sha256,
                "template_end": self.template_end, "token_count": self.token_count,
                "conditioning_rows": self.rows, "options": dict(self.options),
                "fingerprints": list(self.fingerprints), "tokenizer": self.tokenizer,
                "prompt": self.prompt, "annotated_prompt": self.annotated_prompt or None,
                "groups": [g.describe() for g in self.groups]}

    def default_gain(self, name: str) -> Optional[float]:
        """Inline gain of a group (None for an explicit target group)."""
        return self.group(name).gain


def _token_ids(tokens: dict) -> list:
    if not isinstance(tokens, dict) or TOKENIZER_KEY not in tokens:
        raise SemanticUnsupported(
            "the CLIP input is not a Krea 2 (Qwen3-VL 4B) text encoder: semantic targets need its tokenizer")
    batches = tokens[TOKENIZER_KEY]
    if len(batches) != 1:
        raise SemanticUnsupported("the Krea 2 tokenizer returned more than one token batch")
    ids = []
    for pair in batches[0]:
        value = pair[0]
        if torch.is_tensor(value) or isinstance(value, dict) or isinstance(value, bool) \
                or not isinstance(value, int):
            raise SemanticUnsupported(
                "the prompt contains embeddings or images (embedding:/image tokens); semantic targets need a "
                "plain text prompt")
        ids.append(int(value))
    return ids


def _hf_tokenizer(tokenizer):
    inner = getattr(tokenizer, TOKENIZER_KEY, None)
    hf = getattr(inner, "tokenizer", None)
    if hf is None or not hasattr(hf, "convert_ids_to_tokens"):
        raise SemanticUnsupported("the CLIP tokenizer does not expose the Krea 2 Qwen tokenizer")
    return hf


def _template_parts(tokenizer, text: str):
    """(prefix, user, suffix) of the templated text exactly as Qwen3VLTokenizer builds it."""
    if text.startswith("<|im_start|>"):
        return "", text, ""
    template = getattr(tokenizer, "llama_template", None)
    if not isinstance(template, str) or template.count("{}") != 1:
        raise SemanticUnsupported("unsupported Krea 2 tokenizer template")
    prefix, suffix = template.split("{}")
    return prefix, text, suffix


class _Alignment:
    """Byte-level alignment of a token sequence with the templated prompt it was produced from."""

    def __init__(self, tokenizer, tokens: dict, text: str):
        ids = _token_ids(tokens)
        hf = _hf_tokenizer(tokenizer)
        pieces = token_bytes(hf, ids)
        prefix, user, suffix = (_nfc(_escape_roundtrip(p)) for p in _template_parts(tokenizer, text))
        expected = (prefix + user + suffix).encode("utf-8")
        if b"".join(pieces) != expected:
            raise SemanticUnsupported(
                "the token sequence does not reconstruct the templated prompt (tokenizer or template mismatch); "
                "semantic targets cannot be aligned")
        end = template_end(ids)
        if end < 0:
            raise SemanticUnsupported("the prompt has no chat template prefix; conditioning rows are undefined")
        starts, position = [], 0
        for piece in pieces:
            starts.append(position)
            position += len(piece)
        self.ids, self.hf, self.pieces, self.starts, self.end = ids, hf, pieces, starts, end
        self.user = user
        self.user_lo = len(prefix.encode("utf-8"))
        self.user_hi = self.user_lo + len(user.encode("utf-8"))

    def byte_offset(self, char_index: int) -> int:
        return self.user_lo + len(self.user[:char_index].encode("utf-8"))

    def rows(self, label: str, start: int, stop: int) -> tuple:
        """Conditioning rows of the tokens covering user-text characters ``[start, stop)``.

        Every covering token must lie in the user turn, be an ordinary
        (non-special) token, and contribute only whitespace outside the span;
        otherwise the span is not representable by whole tokens and is rejected.
        """
        b0, b1 = self.byte_offset(start), self.byte_offset(stop)
        selected = []
        for index, (lo, piece) in enumerate(zip(self.starts, self.pieces)):
            hi = lo + len(piece)
            if hi <= b0 or lo >= b1:
                continue
            if self.ids[index] >= SPECIAL_ID_MIN:
                raise SemanticUnsupported(f"target {label!r} covers a special token")
            if lo < self.user_lo or hi > self.user_hi:
                raise SemanticUnsupported(f"target {label!r} shares a token with the chat template")
            outside = piece[:max(0, b0 - lo)] + piece[max(0, b1 - lo):]
            try:
                outside_text = outside.decode("utf-8")
            except UnicodeDecodeError:
                outside_text = "\0"
            if outside_text.strip():
                raise SemanticUnsupported(
                    f"target {label!r} shares the token {piece.decode('utf-8', 'replace')!r} with "
                    "neighboring text; extend the phrase to whole tokens")
            row = index - self.end
            if row < 0:
                raise SemanticUnsupported(f"target {label!r} lies in the stripped template prefix")
            selected.append(row)
        if not selected:
            raise SemanticUnsupported(f"target {label!r} maps to no token")
        return tuple(selected)

    def piece(self, row: int) -> str:
        return self.pieces[row + self.end].decode("utf-8", "replace")


def _phrase_spans(user: str, group, *, case_sensitive: bool, whole_word: bool, occurrences: str) -> list:
    """(phrase, start, end) of every selected occurrence of the phrases of an explicit target group."""
    flags = 0 if case_sensitive else re.IGNORECASE
    spans = []
    for phrase in group.phrases:
        target = _nfc(_escape_roundtrip(phrase))
        pattern = re.escape(target)
        if whole_word:
            if re.match(r"\w", target[0]):
                pattern = r"(?<!\w)" + pattern
            if re.match(r"\w", target[-1]):
                pattern = pattern + r"(?!\w)"
        matches = list(re.finditer(pattern, user, flags))
        if not matches:
            raise SemanticUnsupported(f"target {phrase!r} (group {group.name!r}) does not occur in the prompt"
                                      + ("" if case_sensitive else " (case-insensitive)")
                                      + (" as a whole word" if whole_word else ""))
        if occurrences == "first":
            matches = matches[:1]
        spans.extend((phrase, m.start(), m.end()) for m in matches)
    return spans


def resolve(tokenizer, tokens: dict, text: str, groups, *, case_sensitive: bool = True,
            whole_word: bool = True, occurrences: str = "all", inline: Optional["InlinePrompt"] = None
            ) -> SemanticMetadata:
    """Resolve target groups of ``text`` to conditioning rows of ``tokens``.

    ``tokens`` is the output of ``clip.tokenize(text)``, the token sequence
    the conditioning is encoded from. The tokenized text is reconstructed from
    the token ids at the byte level and must equal the templated prompt (after
    ComfyUI's escape handling and the tokenizer's NFC normalization); targets
    are matched in the user turn only, and every selected token must lie in
    it. ``groups`` are explicit phrase groups (matched by text, with the
    occurrence options); ``inline`` is a parsed inline-weighted prompt whose
    clean text is ``text`` and whose annotations select their own character
    spans. Explicit and inline groups share one disjointness check. Raises
    ``SemanticUnsupported`` on any inconsistency.
    """
    if occurrences not in OCCURRENCES:
        raise SemanticUnsupported(f"occurrences must be one of {', '.join(OCCURRENCES)}")
    inline_groups = () if inline is None else inline.groups()
    if not groups and not inline_groups:
        raise SemanticUnsupported("no target groups")
    if inline is not None and inline.clean != text:
        raise SemanticUnsupported("the inline annotations were parsed from another prompt than the encoded one")
    align = _Alignment(tokenizer, tokens, text)
    if inline is not None and align.user != text:
        raise SemanticUnsupported(
            "inline weighting needs a prompt that the tokenizer receives unchanged (no \\( \\) sequences left "
            "after parsing, NFC text, no chat-template text of its own)")
    # (name, phrases, [(label, start, end)], gain or None, source)
    plans = [(g.name, g.phrases, _phrase_spans(align.user, g, case_sensitive=case_sensitive,
                                                whole_word=whole_word, occurrences=occurrences), None, "explicit")
             for g in groups]
    names = {g.name for g in groups}
    for name, phrases, spans, gain in inline_groups:
        if name in names:
            raise SemanticUnsupported(f"inline group name {name!r} is also an explicit target group")
        names.add(name)
        plans.append((name, phrases, spans, gain, "inline"))
    resolved, owner = [], {}
    for name, phrases, spans, gain, source in plans:
        rows, found = set(), []
        for label, start, stop in spans:
            selected = align.rows(label, start, stop)
            found.append(Occurrence(label, start, stop, selected))
            rows.update(selected)
        for row in rows:
            if row in owner:
                raise SemanticUnsupported(
                    f"target groups {owner[row]!r} and {name!r} share the token at conditioning row {row} "
                    f"({align.piece(row)!r}); groups must be disjoint")
            owner[row] = name
        ordered = tuple(sorted(rows))
        resolved.append(ResolvedGroup(
            name, tuple(phrases), ordered, tuple(align.ids[r + align.end] for r in ordered),
            tuple(align.piece(r) for r in ordered),
            tuple(sorted(found, key=lambda o: (o.start, o.end))), gain=gain, source=source))
    ids = align.ids
    end = align.end
    ids_digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    options = [("case_sensitive", bool(case_sensitive)), ("whole_word", bool(whole_word)),
               ("occurrences", occurrences)]
    if inline is not None:
        options.append(("inline", True))
    return SemanticMetadata(
        version=METADATA_VERSION, prompt_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        ids_sha256=ids_digest, template_end=end, token_count=len(ids), rows=len(ids) - end,
        groups=tuple(resolved), options=tuple(options), tokenizer=type(align.hf).__name__, ids=tuple(ids[end:]),
        prompt=text, annotated_prompt="" if inline is None else inline.annotated)


def empty_metadata(tokenizer, tokens: dict, text: str, annotated: str = "") -> SemanticMetadata:
    """Metadata of a weighted prompt with no weighted groups (the intentional neutral case).

    It carries the prompt and token provenance of the encoding but no group, so a weighting node
    can tell an unweighted output of the weighted encoder (neutral: nothing to apply) from
    conditioning that never came from it (rejected).
    """
    ids = _token_ids(tokens)
    end = template_end(ids)
    if end < 0:
        raise SemanticUnsupported("the prompt has no chat template prefix; conditioning rows are undefined")
    return SemanticMetadata(
        version=METADATA_VERSION, prompt_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(), template_end=end,
        token_count=len(ids), rows=len(ids) - end, groups=(), options=(("inline", True),),
        tokenizer=type(_hf_tokenizer(tokenizer)).__name__, ids=tuple(ids[end:]), prompt=text,
        annotated_prompt=annotated)


# ---------------------------------------------------------------------------
# Conditioning provenance
# ---------------------------------------------------------------------------
def fingerprint(tensor: torch.Tensor) -> str:
    """SHA-256 of a tensor's shape, dtype and bytes (host copy)."""
    if not torch.is_tensor(tensor):
        raise SemanticUnsupported("conditioning entry has no tensor")
    data = tensor.detach().to("cpu").contiguous()
    digest = hashlib.sha256()
    digest.update(repr((tuple(data.shape), str(data.dtype))).encode())
    digest.update(data.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def attach(conditioning, metadata: SemanticMetadata, key: str = METADATA_KEY):
    """A copy of ``conditioning`` whose entries carry ``metadata`` (with their fingerprints)."""
    out = []
    prints = []
    for tensor, options in conditioning:
        if tensor.ndim != 3 or tensor.shape[1] != metadata.rows:
            raise SemanticUnsupported(
                f"encoded conditioning has {tensor.shape[1] if tensor.ndim == 3 else '?'} rows; the token "
                f"sequence gives {metadata.rows}")
        prints.append(fingerprint(tensor))
    from dataclasses import replace
    stamped = replace(metadata, fingerprints=tuple(dict.fromkeys(prints)))
    for tensor, options in conditioning:
        entry = dict(options)
        entry[key] = stamped
        out.append([tensor, entry])
    return out, stamped


def metadata_of(conditioning) -> Optional[SemanticMetadata]:
    """Semantic metadata carried by every entry of a CONDITIONING (None when absent)."""
    if conditioning is None:
        return None
    found = None
    for entry in conditioning:
        meta = entry[1].get(METADATA_KEY) if isinstance(entry, (list, tuple)) and len(entry) == 2 else None
        if meta is None:
            return None
        if found is not None and meta is not found and meta != found:
            raise SemanticUnsupported("conditioning entries carry different semantic metadata")
        found = meta
    return found


def verify_tensors(tensors, metadata: SemanticMetadata, name: str = "positive") -> None:
    """Reject conditioning tensors that are not the ones ``metadata`` was resolved for."""
    allowed = set(metadata.fingerprints)
    if not allowed:
        raise SemanticUnsupported("semantic metadata carries no conditioning fingerprint")
    for tensor in tensors:
        if not torch.is_tensor(tensor) or tensor.ndim != 3 or tensor.shape[1] != metadata.rows:
            raise SemanticUnsupported(
                f"the {name} conditioning has {tensor.shape[1] if torch.is_tensor(tensor) and tensor.ndim == 3 else '?'}"
                f" rows; the semantic targets were resolved for {metadata.rows} rows (stale or different prompt)")
        if fingerprint(tensor) not in allowed:
            raise SemanticUnsupported(
                f"the {name} conditioning is not the one the semantic targets were resolved for (its tensor "
                "changed after Krea 2 Semantic Text Encode, or another prompt is connected); connect the "
                "same encoded conditioning to the sampler and to the token guidance node")


def verify_conditioning(conditioning, metadata: SemanticMetadata, name: str = "positive") -> None:
    if conditioning is None:
        raise SemanticUnsupported(f"token guidance needs the {name} conditioning to verify its targets")
    verify_tensors([entry[0] for entry in conditioning], metadata, name)


def counterfactual_provenance(options) -> Optional[dict]:
    """The matched-counterfactual provenance a conditioning entry advertises, or None."""
    raw = options.get(COUNTERFACTUAL_KEY) if isinstance(options, dict) else None
    if raw is None:
        return None
    try:
        provenance = json.loads(raw)
    except (TypeError, ValueError):
        raise SemanticUnsupported("the counterfactual provenance record is malformed") from None
    if (not isinstance(provenance, dict) or not provenance.get("fingerprints")
            or not provenance.get("source_fingerprints")):
        raise SemanticUnsupported("the counterfactual provenance record carries no tensor fingerprints "
                                  "(re-run Krea 2 Semantic Text Encode)")
    return provenance


def verify_counterfactual(tensor: torch.Tensor, provenance: dict, name: str = "counterfactual") -> None:
    """Reject a counterfactual tensor that is not the one Krea 2 Semantic Text Encode produced."""
    if fingerprint(tensor) not in set(provenance["fingerprints"]):
        raise SemanticUnsupported(
            f"the {name} conditioning advertises a matched counterfactual, but its tensor is not the one "
            "Krea 2 Semantic Text Encode encoded (modified or re-encoded after the encoder)")


def verify_counterfactual_source(provenance: dict, positives, name: str = "counterfactual") -> None:
    """Reject a matched counterfactual that was not derived from the sampler's positive conditioning."""
    allowed = set(provenance["source_fingerprints"])
    for tensor in positives:
        if not torch.is_tensor(tensor) or fingerprint(tensor) not in allowed:
            raise SemanticUnsupported(
                f"the {name} conditioning is a matched counterfactual of a different positive conditioning "
                "(another prompt or text encoder); connect the conditioning output of the same Krea 2 Semantic "
                "Text Encode to the sampler")


# ---------------------------------------------------------------------------
# Counterfactual prompt
# ---------------------------------------------------------------------------
def counterfactual_text(text: str, metadata: SemanticMetadata, policy: str, replacement: str = "",
                        groups=None) -> tuple:
    """(edited prompt, edits) with every resolved occurrence removed or replaced.

    Offsets are those of the tokenized prompt text (escape handling and NFC
    applied), which equals ``text`` for prompts without ``\\(``, ``\\)`` or
    non-NFC characters; other prompts are rejected. Removal also drops one
    adjacent space so that no double space is left.
    """
    if policy not in ("remove", "replace"):
        raise SemanticUnsupported(f"counterfactual policy must be remove or replace, not {policy!r}")
    if _nfc(_escape_roundtrip(text)) != text:
        raise SemanticUnsupported("counterfactual editing needs a prompt without \\( \\) escapes and in NFC form")
    if policy == "replace" and not replacement.strip():
        raise SemanticUnsupported("counterfactual=replace needs a non-empty replacement")
    selected = [g for g in metadata.groups if groups is None or g.name in groups]
    spans = sorted({(o.start, o.end) for g in selected for o in g.occurrences})
    merged = []
    for s, e in spans:
        if merged and s < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(e, merged[-1][1]))
        else:
            merged.append((s, e))
    out, edits, cursor = [], [], 0
    for s, e in merged:
        new = replacement if policy == "replace" else ""
        if policy == "remove":
            if e < len(text) and text[e] == " " and (s == 0 or text[s - 1] in " \n"):
                e += 1
            elif s > 0 and text[s - 1] == " " and (e == len(text) or not text[e].isalnum()):
                s -= 1
        out.append(text[cursor:s])
        out.append(new)
        edits.append({"start": s, "end": e, "removed": text[s:e], "inserted": new})
        cursor = e
    out.append(text[cursor:])
    edited = "".join(out)
    if not edited.strip():
        raise SemanticUnsupported("the counterfactual prompt is empty")
    return edited, edits


# ---------------------------------------------------------------------------
# Per-group overrides
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GroupOverride:
    """Schedule overrides of one group; None inherits the shared token-guidance value."""
    name: str
    stage_scope: Optional[str] = None
    sigma_start: Optional[float] = None
    sigma_end: Optional[float] = None
    schedule: Optional[str] = None
    blocks: Optional[str] = None

    def describe(self) -> str:
        items = [f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}"
                 for k, v in (("stage", self.stage_scope), ("sigma_start", self.sigma_start),
                              ("sigma_end", self.sigma_end), ("schedule", self.schedule), ("blocks", self.blocks))
                 if v is not None]
        return f"{self.name}({' '.join(items)})"


def parse_group_overrides(text: str) -> tuple:
    """``(gains {name: gain}, (GroupOverride, ...))`` from one line per group: ``name: key=value ...``.

    Keys: ``gain``, ``stage`` (a token stage scope), ``sigma_start``,
    ``sigma_end``, ``schedule``, ``blocks`` (block selection syntax, no
    spaces). Unknown keys, repeated keys or groups, and malformed values are
    rejected.
    """
    if not isinstance(text, str):
        raise SemanticUnsupported("group_overrides must be a string")
    gains, overrides, seen = {}, [], set()
    for number, line in enumerate((l.strip() for l in text.splitlines()), 1):
        if not line or line.startswith("#"):
            continue
        head, sep, body = line.partition(":")
        name = head.strip()
        if not sep or not _NAME.match(name):
            raise SemanticUnsupported(f"group_overrides line {number}: expected 'name: key=value ...'")
        if name in seen:
            raise SemanticUnsupported(f"group_overrides: group {name!r} is listed twice")
        seen.add(name)
        values = {}
        for item in body.split():
            key, eq, value = item.partition("=")
            if not eq or key not in GROUP_OVERRIDE_KEYS:
                raise SemanticUnsupported(
                    f"group_overrides {name!r}: {item!r} is not one of {', '.join(k + '=' for k in GROUP_OVERRIDE_KEYS)}")
            if key in values:
                raise SemanticUnsupported(f"group_overrides {name!r}: {key} is given twice")
            values[key] = value
        if not values:
            raise SemanticUnsupported(f"group_overrides {name!r}: no setting")
        try:
            for key in ("gain", "sigma_start", "sigma_end"):
                if key in values:
                    values[key] = float(values[key])
        except ValueError:
            raise SemanticUnsupported(f"group_overrides {name!r}: {key} must be a number") from None
        if "gain" in values:
            gains[name] = values.pop("gain")
        if values:
            overrides.append(GroupOverride(name, stage_scope=values.get("stage"), sigma_start=values.get("sigma_start"),
                                           sigma_end=values.get("sigma_end"), schedule=values.get("schedule"),
                                           blocks=values.get("blocks")))
    return gains, tuple(overrides)


@dataclass(frozen=True)
class GroupSchedule:
    """A group's resolved schedule: stage scope, sigma window, schedule shape and block selection."""
    stage_scope: str
    sigma_start: float
    sigma_end: float
    schedule: str
    blocks: str

    @property
    def window(self) -> tuple:
        return (self.sigma_start, self.sigma_end, self.schedule)

    @property
    def constant(self) -> bool:
        return self.sigma_start >= 1.0 and self.sigma_end <= 0.0 and self.schedule == "constant"

    def weight(self, sigma: float) -> float:
        if self.constant:
            return 1.0
        value = ops.f32(sigma)
        start, end = ops.f32(self.sigma_start), ops.f32(self.sigma_end)
        if not end <= value <= start:
            return 0.0
        return ops.sigma_weight(self.schedule, value, start, end)


def _stage_enabled(scope: str, role: str, inherited: bool) -> bool:
    if scope == "inherit":
        return inherited
    if scope == "all":
        return True
    if role == "native":
        return False
    if scope == "planner_only":
        return role == "planner"
    if scope == "refinement_only":
        return role in ("intermediate", "final", "highres")
    if scope == "intermediate_only":
        return role == "intermediate"
    if scope == "planner_and_intermediate":
        return role in ("planner", "intermediate")
    return role in ("final", "highres")  # final_only


# ---------------------------------------------------------------------------
# Token guidance configuration
# ---------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class TokenGuidanceConfig:
    """Selective token guidance resolved against one semantic conditioning.

    ``groups`` is a tuple of ``(name, rows, gain)``; ``rows`` are conditioning
    rows (= joint text rows). The per-evaluation gain of a block is
    ``exp(w * log gain)`` with ``w`` = sigma-schedule weight x block
    multiplier, so a zero weight is the exact identity.
    """
    mode: str
    groups: tuple
    metadata: SemanticMetadata
    sigma_start: float = 1.0
    sigma_end: float = 0.0
    schedule: str = "constant"
    stage_scope: str = "inherit"
    blocks: str = "all"
    normalization: str = "correction_l2"
    correction_limit: float = 1.0
    budget: str = "independent"
    mass_basis: str = "adjusted"
    diagnostics: bool = False
    # Projection of the independent residual relative to A_ASAG, per token, before its bound
    # (ops.CorrectionSpec semantics; neutral by default).
    projection: bool = False
    orthogonal_retention: float = 1.0
    parallel_retention: float = 1.0
    expansive_retention: float = 1.0
    contractive_retention: float = 1.0
    # Memory of the group partition outputs per computation (MiB, all groups): larger values need fewer
    # attention launches; 0 computes each group over every image query of a block in one call.
    partition_chunk_mb: int = PARTITION_CHUNK_MB
    # Per-group schedule overrides (GroupOverride); groups without one use the shared fields above.
    group_overrides: tuple = ()
    # selective_log_odds: which of T' and L'_T replace the native text partition (MASS_POLICIES).
    mass_policy: str = "coupled"
    # Group-partition execution (CONSOLIDATIONS): exact unions of groups with equal effective log gain.
    consolidation: str = "off"
    # Experimental provenance record of each guided pass (PROVENANCE_MODES).
    provenance: str = "off"

    def __post_init__(self):
        set_ = lambda n, v: object.__setattr__(self, n, v)  # noqa: E731
        if self.mode not in MODES:
            raise SemanticUnsupported(f"token guidance mode must be one of {', '.join(MODES)}")
        if self.budget not in BUDGETS:
            raise SemanticUnsupported(f"budget must be one of {', '.join(BUDGETS)}")
        if self.mass_basis not in MASS_BASES:
            raise SemanticUnsupported(f"mass_basis must be one of {', '.join(MASS_BASES)}")
        if self.stage_scope not in TOKEN_STAGE_SCOPES:
            raise SemanticUnsupported(f"token stage_scope must be one of {', '.join(TOKEN_STAGE_SCOPES)}")
        if self.schedule not in ops.SIGMA_SCHEDULES:
            raise SemanticUnsupported(f"token schedule must be one of {', '.join(ops.SIGMA_SCHEDULES)}")
        if self.normalization not in ("correction_l1", "correction_l2", "none"):
            raise SemanticUnsupported("token normalization must be correction_l1, correction_l2 or none")
        if type(self.diagnostics) is not bool:
            raise SemanticUnsupported("diagnostics must be a boolean")
        if type(self.projection) is not bool:
            raise SemanticUnsupported("projection must be a boolean")
        for name in ("orthogonal_retention", "parallel_retention", "expansive_retention",
                     "contractive_retention"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                    or not RETENTION_RANGE[0] <= value <= RETENTION_RANGE[1]):
                raise SemanticUnsupported(
                    f"token {name} must be in [{RETENTION_RANGE[0]:g}, {RETENTION_RANGE[1]:g}]")
            set_(name, float(value))
        if self.projection and (self.mode != "independent_residual" or self.budget != "independent"):
            raise SemanticUnsupported(
                "token projection shapes the independently bounded residual: it needs mode=independent_residual "
                "and budget=independent (a shared residual is projected by the ASAG correction's own projection)")
        chunk = self.partition_chunk_mb
        if (isinstance(chunk, bool) or not isinstance(chunk, int)
                or not PARTITION_CHUNK_RANGE[0] <= chunk <= PARTITION_CHUNK_RANGE[1]):
            raise SemanticUnsupported(
                f"partition_chunk_mb must be an integer in [{PARTITION_CHUNK_RANGE[0]}, {PARTITION_CHUNK_RANGE[1]}]")
        if not isinstance(self.metadata, SemanticMetadata):
            raise SemanticUnsupported("token guidance needs semantic metadata")
        for name in ("sigma_start", "sigma_end", "correction_limit"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise SemanticUnsupported(f"{name} must be a finite number")
            set_(name, float(value))
        if not 0.0 <= self.sigma_end < self.sigma_start <= 1.0:
            raise SemanticUnsupported("the token guidance sigma window needs 0 <= sigma_end < sigma_start <= 1")
        if not 0.01 <= self.correction_limit <= 10.0:
            raise SemanticUnsupported("token correction_limit must be in [0.01, 10]")
        try:
            ops.parse_block_spec(self.blocks)
        except ValueError as exc:
            raise SemanticUnsupported(str(exc)) from None
        seen, names, groups = set(), set(), []
        for name, rows, gain in self.groups:
            if isinstance(gain, bool) or not isinstance(gain, (int, float)) or not math.isfinite(gain) \
                    or not GAIN_RANGE[0] <= gain <= GAIN_RANGE[1]:
                raise SemanticUnsupported(
                    f"gain of group {name!r} must be in [{GAIN_RANGE[0]:g}, {GAIN_RANGE[1]:g}]")
            rows = tuple(int(r) for r in rows)
            if not rows or any(r < 0 or r >= self.metadata.rows for r in rows) or len(set(rows)) != len(rows):
                raise SemanticUnsupported(f"group {name!r} has invalid conditioning rows")
            if seen & set(rows):
                raise SemanticUnsupported(f"group {name!r} overlaps another group")
            if name in names:
                raise SemanticUnsupported(f"group {name!r} is listed twice")
            seen |= set(rows)
            names.add(name)
            groups.append((name, tuple(sorted(rows)), float(gain)))
        set_("groups", tuple(groups))
        set_("_start32", ops.f32(self.sigma_start))
        set_("_end32", ops.f32(self.sigma_end))
        if self.mass_policy not in MASS_POLICIES:
            raise SemanticUnsupported(f"mass_policy must be one of {', '.join(MASS_POLICIES)}")
        if self.mass_policy != "coupled" and self.mode != "selective_log_odds":
            raise SemanticUnsupported(
                "mass_policy separates the selective rewrite's mixture and text log-mass: it needs "
                "mode=selective_log_odds (independent_residual leaves the text partition unchanged)")
        if self.consolidation not in CONSOLIDATIONS:
            raise SemanticUnsupported(f"consolidation must be one of {', '.join(CONSOLIDATIONS)}")
        if self.provenance not in PROVENANCE_MODES:
            raise SemanticUnsupported(f"provenance must be one of {', '.join(PROVENANCE_MODES)}")
        # Per-group schedules: overrides validated and merged with the shared fields.
        overrides = {}
        for item in self.group_overrides:
            if not isinstance(item, GroupOverride):
                raise SemanticUnsupported("group_overrides must hold GroupOverride entries")
            if item.name not in names:
                raise SemanticUnsupported(f"group override names group {item.name!r}, which is not guided "
                                          f"(guided: {', '.join(n for n, _, _ in groups)})")
            if item.name in overrides:
                raise SemanticUnsupported(f"group {item.name!r} has two overrides")
            overrides[item.name] = item
        schedules = []
        for name, _, _ in groups:
            item = overrides.get(name)
            get = lambda field: (getattr(item, field) if item is not None  # noqa: E731
                                 and getattr(item, field) is not None else None)
            scope = get("stage_scope") or self.stage_scope
            start = self.sigma_start if get("sigma_start") is None else get("sigma_start")
            end = self.sigma_end if get("sigma_end") is None else get("sigma_end")
            shape = get("schedule") or self.schedule
            blocks = get("blocks") or self.blocks
            if scope not in TOKEN_STAGE_SCOPES:
                raise SemanticUnsupported(f"group {name!r}: stage must be one of {', '.join(TOKEN_STAGE_SCOPES)}")
            if shape not in ops.SIGMA_SCHEDULES:
                raise SemanticUnsupported(f"group {name!r}: schedule must be one of {', '.join(ops.SIGMA_SCHEDULES)}")
            for label, value in (("sigma_start", start), ("sigma_end", end)):
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise SemanticUnsupported(f"group {name!r}: {label} must be a finite number")
            if not 0.0 <= end < start <= 1.0:
                raise SemanticUnsupported(f"group {name!r}: the sigma window needs 0 <= sigma_end < sigma_start <= 1")
            try:
                ops.parse_block_spec(blocks)
            except ValueError as exc:
                raise SemanticUnsupported(f"group {name!r}: {exc}") from None
            schedules.append(GroupSchedule(scope, float(start), float(end), shape, blocks))
        set_("_schedules", tuple(schedules))
        set_("_overrides", overrides)
        # Distinct sigma windows of the active groups ("slots"): one weight per slot and evaluation.
        slots, slot_of = [], []
        for (name, _, gain), sched in zip(groups, schedules):
            if gain == 1.0:
                continue
            if sched.window not in slots:
                slots.append(sched.window)
            slot_of.append(slots.index(sched.window))
        active_schedules = [sc for (_, _, g), sc in zip(groups, schedules) if g != 1.0]
        set_("_slot_schedules", tuple(next(sc for sc in active_schedules if sc.window == w) for w in slots))
        set_("_slot_of", tuple(slot_of))

    # -- derived -------------------------------------------------------------
    @property
    def active_groups(self) -> tuple:
        return tuple(g for g in self.groups if g[2] != 1.0)

    @property
    def active_schedules(self) -> tuple:
        """GroupSchedule of each active group (same order as ``active_groups``)."""
        return tuple(sc for g, sc in zip(self.groups, self._schedules) if g[2] != 1.0)

    def schedule_of(self, name: str) -> GroupSchedule:
        for g, sc in zip(self.groups, self._schedules):
            if g[0] == name:
                return sc
        raise SemanticUnsupported(f"group {name!r} is not guided")

    @property
    def identity(self) -> bool:
        return not self.active_groups

    @property
    def overridden(self) -> bool:
        """Some group has a schedule other than the shared one."""
        return bool(self.group_overrides)

    @property
    def full_window(self) -> bool:
        return all(sc.sigma_start >= 1.0 and sc.sigma_end <= 0.0 for sc in self.active_schedules) \
            if self.active_groups else (self.sigma_start >= 1.0 and self.sigma_end <= 0.0)

    @property
    def constant(self) -> bool:
        """Every active group has the full window and a constant schedule (no sigma read)."""
        if not self.active_groups:
            return self.sigma_start >= 1.0 and self.sigma_end <= 0.0 and self.schedule == "constant"
        return all(sc.constant for sc in self._slot_schedules)

    @property
    def slot_schedules(self) -> tuple:
        """The distinct (window, schedule) of the active groups, one per schedule slot."""
        return self._slot_schedules

    @property
    def slots(self) -> int:
        """Distinct sigma windows (window, schedule) among the active groups."""
        return len(self._slot_schedules)

    @property
    def slot_of(self) -> tuple:
        """Slot index of each active group."""
        return self._slot_of

    def weights(self, sigma: Optional[float]) -> tuple:
        """Sigma-schedule weight of each slot at one evaluation (0 outside a slot's window)."""
        if self.constant:
            return (1.0,) * self.slots
        if sigma is None:
            raise RuntimeError("Krea 2 token guidance needs the evaluation's sigma for its window")
        return tuple(sc.weight(sigma) for sc in self._slot_schedules)

    def weight(self, sigma: Optional[float]) -> float:
        """Sigma-schedule weight of the shared schedule (one-slot configurations)."""
        if self.slots > 1:
            raise RuntimeError("Krea 2 token guidance groups have different schedules; use weights()")
        values = self.weights(sigma)
        return values[0] if values else 0.0

    def block_multipliers(self, blocks: int) -> tuple:
        """Per-block multiplier of the shared block selection."""
        try:
            return tuple(ops.parse_block_spec(self.blocks, blocks))
        except ValueError as exc:
            raise SemanticUnsupported(str(exc)) from None

    def group_block_multipliers(self, blocks: int) -> tuple:
        """Per block, the block multiplier of each active group (its own or the shared selection)."""
        cache = {}
        per_group = []
        for sc in self.active_schedules:
            if sc.blocks not in cache:
                try:
                    cache[sc.blocks] = tuple(ops.parse_block_spec(sc.blocks, blocks))
                except ValueError as exc:
                    raise SemanticUnsupported(str(exc)) from None
            per_group.append(cache[sc.blocks])
        return tuple(tuple(m[b] for m in per_group) for b in range(blocks))

    def stage_enabled(self, role: str, inherited: bool) -> bool:
        """Whether some active group acts in a pass of resolution ``role``."""
        if not self.active_groups:
            return _stage_enabled(self.stage_scope, role, inherited)
        return any(_stage_enabled(sc.stage_scope, role, inherited) for sc in self.active_schedules)

    def for_stage(self, role: str, inherited: bool) -> Optional["TokenGuidanceConfig"]:
        """This configuration restricted to the active groups that act in ``role`` (None: none acts).

        A new configuration; ``self`` is unchanged. Neutral groups are dropped.
        """
        keep = [g for g, sc in zip(self.groups, self._schedules)
                if g[2] != 1.0 and _stage_enabled(sc.stage_scope, role, inherited)]
        if not keep:
            return None
        if len(keep) == len(self.groups):
            return self
        names = {g[0] for g in keep}
        from dataclasses import replace as _replace
        return _replace(self, groups=tuple(keep),
                        group_overrides=tuple(o for o in self.group_overrides if o.name in names))

    @property
    def correction_spec(self) -> ops.CorrectionSpec:
        return ops.CorrectionSpec(normalization=self.normalization, limit=self.correction_limit,
                                  project=self.projection, orthogonal=self.orthogonal_retention,
                                  parallel=self.parallel_retention, expansive=self.expansive_retention,
                                  contractive=self.contractive_retention)

    def partition_queries(self, bytes_per_query: int, step: int, total: int) -> int:
        """Image queries per group-partition computation: a multiple of ``step`` within the memory budget."""
        if self.partition_chunk_mb == 0:
            return total
        fit = (self.partition_chunk_mb << 20) // max(1, bytes_per_query)
        return min(total, max(step, fit // step * step))

    def describe(self) -> str:
        groups = " ".join(f"{name}(rows={len(rows)},gain={gain:g})" for name, rows, gain in self.groups)
        parts = [f"token_guidance mode={self.mode} groups=[{groups}]",
                 f"window=[{self.sigma_end:g}, {self.sigma_start:g}] schedule={self.schedule}",
                 f"stage_scope={self.stage_scope} blocks={self.blocks}"]
        if self.mode == "independent_residual":
            parts.append(f"mass_basis={self.mass_basis} budget={self.budget}")
            if self.budget == "independent":
                parts.append(f"normalization={self.normalization} correction_limit={self.correction_limit:g}")
                if self.projection:
                    parts.append(f"projection=(orthogonal={self.orthogonal_retention:g} "
                                 f"parallel={self.parallel_retention:g} expansive={self.expansive_retention:g} "
                                 f"contractive={self.contractive_retention:g})")
        if self.group_overrides:
            parts.append("overrides=[" + " ".join(o.describe() for o in self.group_overrides) + "]")
        if self.mode == "selective_log_odds" and self.mass_policy != "coupled":
            parts.append(f"mass_policy={self.mass_policy}")
        parts.append(f"partition_chunk_mb={self.partition_chunk_mb} consolidation={self.consolidation}")
        if self.provenance != "off":
            parts.append(f"provenance={self.provenance}")
        if self.diagnostics:
            parts.append("diagnostics=on")
        return " ".join(parts)


# ---------------------------------------------------------------------------
# Partition arithmetic (chunked FP32; used by the ASAG runtime and tests)
# ---------------------------------------------------------------------------
def selective_partition(text: torch.Tensor, lse_text: torch.Tensor, parts, policy: str = "coupled") -> tuple:
    """``(text_out, lse_out, log_shift)`` for partitions ``parts = [(H_u, L_Hu, log g_u), ...]`` (one query chunk).

    ``text`` (B, H, L, D) any float dtype; ``lse_text`` (B, H, L) FP32. With
    ``S = 1 + sum_u (g_u - 1) r_u`` and ``log_shift = log S``:

    * ``coupled``: ``(T', L_T + log S)``, ``T' = (T + sum_u (g_u - 1) r_u H_u) / S`` (FP32);
    * ``preserve_text_mass``: ``(T', L_T)``;
    * ``mass_only``: ``(T, L_T + log S)`` (``text`` itself; the group outputs are not read).

    Exact rewrite of ``logsumexp(L_Hu + log g_u ..., L_O)`` without the complement partition O.
    """
    if policy not in MASS_POLICIES:
        raise SemanticUnsupported(f"mass_policy must be one of {', '.join(MASS_POLICIES)}")
    acc = None if policy == "mass_only" else text.to(torch.float32, copy=True)
    scale = None
    for out, lse, log_gain in parts:
        weight = (lse - lse_text).exp_().mul_(math.expm1(log_gain))   # (g - 1) r
        if acc is not None:
            acc.addcmul_(out.float(), weight.unsqueeze(-1))
        scale = weight if scale is None else scale.add_(weight)
    shift = torch.log1p(scale)
    if acc is None:
        return text, lse_text + shift, shift
    acc.div_(scale.add(1.0).unsqueeze(-1))
    if policy == "preserve_text_mass":
        return acc, lse_text, shift
    return acc, lse_text + shift, shift


def selective_text(text: torch.Tensor, lse_text: torch.Tensor, parts) -> tuple:
    """``(T', L'_T)`` of the coupled selective rewrite (``selective_partition`` with ``policy="coupled"``)."""
    out, lse, _ = selective_partition(text, lse_text, parts, "coupled")
    return out, lse


def residual_term(image: torch.Tensor, mass: torch.Tensor, lse_text: torch.Tensor, parts,
                  diag: Optional[torch.Tensor] = None) -> torch.Tensor:
    """``sum_k (g_k - 1) r_k m (H_k - I)`` in FP32 (heads-first layout, one query chunk).

    ``mass`` (B, H, L, 1) is the text mass the group masses are taken from;
    ``image`` FP32 (B, H, L, D). With ``diag`` (token diagnostics) each group's
    requested term ``||(g_k - 1) m_Hk (H_k - I)||^2`` is accumulated.
    """
    term = None
    for k, (out, lse, log_gain) in enumerate(parts):
        weight = (lse - lse_text).exp_().mul_(math.expm1(log_gain)).unsqueeze(-1).mul_(mass)
        piece = out.float().sub(image).mul_(weight)
        if diag is not None:
            diag[token_group_index(k, "requested_sq")] += ops.sq_sum(piece)
        term = piece if term is None else term.add_(piece)
    return term


def group_masses(lse_text: torch.Tensor, parts, mass: torch.Tensor) -> list:
    """Per-group joint masses ``r_k * m`` (B, H, L) for diagnostics."""
    return [(lse - lse_text).exp_().mul_(mass.squeeze(-1)) for _, lse, _ in parts]


# ---------------------------------------------------------------------------
# Diagnostics (FP64 sums on the device; read once after the pass)
# ---------------------------------------------------------------------------
TOKEN_DIAG_FIELDS = (
    "mass_samples",       # (batch row, head, image token) samples of the group masses
    "mass_native",        # sum of the targets' joint mass, native attention
    "mass_adjusted",      # ... after text_attention_gain and resolution compensation
    "mass_effective",     # ... after the selective gains (selective_log_odds; = adjusted otherwise)
    "elements",           # image-row elements of guided blocks
    "asag_sq",            # ||A_ASAG - B||^2: ASAG correction alone (not with budget=shared_with_asag)
    "shared_sq",          # ||out - B||^2: ASAG and token correction bounded together (shared_with_asag)
    "shared_requested_sq",  # ||C||^2 of a token residual joining the ASAG correction (shared_with_asag)
    "realized_sq",        # ||out - A_ASAG||^2: realized token residual (budget=independent)
    "total_sq",           # ||out - A_native||^2: total displacement from native attention
    # Text partition of guided blocks (sums over the mass samples; selective_log_odds only):
    "log_mass_shift",     # log S = L'_T - L_T of the selective rewrite (requested, before the mass policy)
    "text_mass_native",   # native text mass m (no text-key offset)
    "text_mass_adjusted",  # after text_attention_gain and resolution compensation
    "text_mass_applied",  # after the mass policy: the text mass ASAG receives
    "mixture_sq",         # ||T_out - T||^2: mixture displacement delivered to ASAG (FP32 sums)
    "mixture_elements",   # elements of mixture_sq
)
TOKEN_DIAG = {name: i for i, name in enumerate(TOKEN_DIAG_FIELDS)}
# Per group k (appended after the fields above, in group order).
TOKEN_GROUP_FIELDS = ("mass_native", "mass_adjusted", "mass_effective", "requested_sq")


def token_group_index(group: int, name: str) -> int:
    return len(TOKEN_DIAG_FIELDS) + group * len(TOKEN_GROUP_FIELDS) + TOKEN_GROUP_FIELDS.index(name)


def new_token_diagnostics(device, groups: int = 1) -> torch.Tensor:
    return torch.zeros(len(TOKEN_DIAG_FIELDS) + groups * len(TOKEN_GROUP_FIELDS), dtype=torch.float64,
                       device=device)


def diag_masses(diag: torch.Tensor, lse_text: torch.Tensor, lse_selective: Optional[torch.Tensor],
                lse_image: torch.Tensor, log_gain: float, parts, native: torch.Tensor,
                policy: str = "coupled") -> None:
    """Accumulate the targets' joint masses (native, adjusted, effective) of one chunk, overall and per partition.

    ``lse_text`` is the native text partition's LSE; ``lse_selective`` the reweighted one
    (``L_T + log S``, selective_log_odds) or None. ``parts`` are the execution partitions of the block
    (slot k of the per-partition fields is ``parts[k]``). The effective mass is the partition's share of
    the text mixture ASAG receives times the text mass ASAG receives, per ``policy``.
    """
    adjusted = ops.text_mass(lse_text, lse_image, log_gain) if log_gain else native
    applied = None
    if lse_selective is not None:
        applied = (adjusted if policy == "preserve_text_mass"
                   else ops.text_mass(lse_selective, lse_image, log_gain))
    diag[TOKEN_DIAG["mass_samples"]] += native.numel()
    for k, (_, lse, log_g) in enumerate(parts):
        r = (lse - lse_text).exp_()
        values = {"mass_native": (r * native).double().sum(), "mass_adjusted": (r * adjusted).double().sum()}
        if applied is None:
            values["mass_effective"] = values["mass_adjusted"]
        elif policy == "mass_only":
            values["mass_effective"] = (r * applied).double().sum()
        else:
            values["mass_effective"] = ((lse + log_g - lse_selective).exp_().mul_(applied)).double().sum()
        for name, value in values.items():
            diag[TOKEN_DIAG[name]] += value
            diag[token_group_index(k, name)] += value


def diag_text_partition(diag: torch.Tensor, lse_text: torch.Tensor, lse_used: torch.Tensor,
                        lse_image: torch.Tensor, log_gain: float, native: torch.Tensor,
                        shift: Optional[torch.Tensor], text_native: torch.Tensor,
                        text_used: torch.Tensor) -> None:
    """Accumulate the text-partition decomposition of one chunk (native -> adjusted -> applied, mixture shift)."""
    diag[TOKEN_DIAG["text_mass_native"]] += native.double().sum()
    adjusted = ops.text_mass(lse_text, lse_image, log_gain) if log_gain else native
    diag[TOKEN_DIAG["text_mass_adjusted"]] += adjusted.double().sum()
    applied = adjusted if lse_used is lse_text else ops.text_mass(lse_used, lse_image, log_gain)
    diag[TOKEN_DIAG["text_mass_applied"]] += applied.double().sum()
    if shift is not None:
        diag[TOKEN_DIAG["log_mass_shift"]] += shift.double().sum()
    if text_used is not text_native:
        diag[TOKEN_DIAG["mixture_sq"]] += ops.sq_sum(text_used.float() - text_native.float())
    diag[TOKEN_DIAG["mixture_elements"]] += text_native.numel()


def summarize_token_diagnostics(entries: dict, config: Optional["TokenGuidanceConfig"] = None) -> dict:
    """Host summary of ``{(evaluation, block): (token vector, bound vector[, partition labels])}``.

    One transfer per entry. Per-partition values are reported under their
    partition label: the group name, or ``a+b`` for an exact equal-gain
    partition of several groups (consolidation=exact_equal_gain), whose
    masses cannot be split by group. Quantities an operator does not produce
    are reported as ``"not_applicable(...)"`` and quantities it produces but
    cannot separate as ``"unavailable(...)"``, never as 0.
    """
    if not entries:
        return {}
    keys = sorted(entries)
    host = {key: (entries[key][0].cpu().tolist(), entries[key][1].cpu().tolist()) for key in keys}
    width = len(next(iter(host.values()))[0])
    groups = (width - len(TOKEN_DIAG_FIELDS)) // len(TOKEN_GROUP_FIELDS)
    names = ([g[0] for g in config.active_groups] if config is not None
             else [f"group{k + 1}" for k in range(groups)])
    default_labels = tuple(names[k] if k < len(names) else f"group{k + 1}" for k in range(groups))
    labels = {key: (tuple(entries[key][2]) if len(entries[key]) > 2 else default_labels) for key in keys}
    selective = config is not None and config.mode == "selective_log_odds"
    shared = config is not None and not selective and config.budget == "shared_with_asag"
    policy = config.mass_policy if config is not None else "coupled"

    def summary(selected):
        t = [sum(host[k][0][i] for k in selected) for i in range(width)]
        b = [sum(host[k][1][i] for k in selected) for i in range(len(ops.DIAG_FIELDS))]
        samples, elements = t[TOKEN_DIAG["mass_samples"]], t[TOKEN_DIAG["elements"]]
        out = {"blocks": len(selected)}

        def rms(value, count=elements):
            return math.sqrt(max(0.0, value) / count) if count else float("nan")

        if samples:
            out.update(mass_native=t[TOKEN_DIAG["mass_native"]] / samples,
                       mass_adjusted=t[TOKEN_DIAG["mass_adjusted"]] / samples,
                       mass_effective=t[TOKEN_DIAG["mass_effective"]] / samples,
                       text_mass_native=t[TOKEN_DIAG["text_mass_native"]] / samples,
                       text_mass_adjusted=t[TOKEN_DIAG["text_mass_adjusted"]] / samples,
                       text_mass_applied=t[TOKEN_DIAG["text_mass_applied"]] / samples)
            if selective:
                out["log_mass_shift_requested"] = t[TOKEN_DIAG["log_mass_shift"]] / samples
                out["log_mass_shift_applied"] = (
                    0.0 if policy == "preserve_text_mass" else out["log_mass_shift_requested"])
                mixture = t[TOKEN_DIAG["mixture_elements"]]
                out["mixture_shift_rms"] = (
                    0.0 if policy == "mass_only" else rms(t[TOKEN_DIAG["mixture_sq"]], mixture))
            else:
                for name in ("log_mass_shift_requested", "log_mass_shift_applied", "mixture_shift_rms"):
                    out[name] = "not_applicable(independent_residual leaves the text partition unchanged)"
        if elements:
            out["total_rms"] = rms(t[TOKEN_DIAG["total_sq"]])
            if shared:
                out["asag_rms"] = "unavailable(budget=shared_with_asag: one bound for ASAG and token)"
                out["shared_correction_rms"] = rms(t[TOKEN_DIAG["shared_sq"]])
                out["requested_rms"] = rms(t[TOKEN_DIAG["shared_requested_sq"]])
                for name in ("projected_rms", "bounded_rms", "realized_rms", "bound_factor_mean",
                             "bound_active_fraction"):
                    out[name] = "unavailable(budget=shared_with_asag: bounded jointly with the ASAG correction)"
            else:
                out["asag_rms"] = rms(t[TOKEN_DIAG["asag_sq"]])
                if selective:
                    for name in ("requested_rms", "projected_rms", "bounded_rms", "realized_rms",
                                 "bound_factor_mean", "bound_active_fraction"):
                        out[name] = "not_applicable(selective_log_odds acts before ASAG; no token residual)"
                else:
                    corrected = b[ops.DIAG["correction_elements"]]
                    tokens = b[ops.DIAG["correction_tokens"]]
                    out["requested_rms"] = rms(b[ops.DIAG["pre_projection_sq"]], corrected)
                    out["projected_rms"] = rms(b[ops.DIAG["pre_bound_sq"]], corrected)
                    out["bounded_rms"] = rms(b[ops.DIAG["bounded_sq"]], corrected)
                    out["realized_rms"] = rms(t[TOKEN_DIAG["realized_sq"]])
                    if tokens:
                        out["bound_factor_mean"] = b[ops.DIAG["factor_sum"]] / tokens
                        out["bound_active_fraction"] = b[ops.DIAG["clipped"]] / tokens
        # Per partition label (group, or equal-gain union of groups), over the selected entries.
        per_label, order = {}, []
        for key in selected:
            for k, label in enumerate(labels[key]):
                if label not in per_label:
                    per_label[label] = [0.0] * len(TOKEN_GROUP_FIELDS)
                    order.append(label)
                acc = per_label[label]
                for f, name in enumerate(TOKEN_GROUP_FIELDS):
                    acc[f] += host[key][0][token_group_index(k, name)]
        partitions = {}
        for label in order:
            acc = dict(zip(TOKEN_GROUP_FIELDS, per_label[label]))
            entry = {}
            if samples:
                for name in ("mass_native", "mass_adjusted", "mass_effective"):
                    entry[name] = acc[name] / samples
            if elements and not selective:
                entry["requested_rms"] = rms(acc["requested_sq"])
            partitions[label] = entry
        out["groups"] = partitions
        return out

    evaluations = sorted({k[0] for k in keys})
    blocks = sorted({k[1] for k in keys})
    return {"overall": summary(keys),
            "per_evaluation": {e: summary([k for k in keys if k[0] == e]) for e in evaluations},
            "per_block": {b: summary([k for k in keys if k[1] == b]) for b in blocks}}
