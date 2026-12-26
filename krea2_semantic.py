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
           = exp(L_O - L'_T) H_O + sum_k exp(L_Hk + log g_k - L'_T) H_k

  T', L'_T replace T, L_T before ASAG: the global text gain, resolution
  compensation and every ASAG contrast then act on the reweighted text
  partition (each applied once). Two exact evaluations (``selective_route``):
  the rewrite of the first lines (``rewrite``: the native text partition and
  the group partitions; it subtracts a group's share for g_k < 1 and loses
  relative precision as (1 - g) / g when the group holds most of the text
  mass) and the log-space recombination of the last line (``logsumexp``: the
  complement partition O and the group partitions, every term non-negative).
  ``auto`` evaluates a block with the rewrite while every effective gain is
  at least ``REWRITE_MIN_EFFECTIVE_GAIN`` and with the recombination
  otherwise.

* ``independent_residual``: the ASAG output is computed unchanged, then::

      C   = sum_k c_k m_Hk (H_k - I),   m_Hk = r_k * m
      out = A_ASAG + bound(C)

  with c_k = g_k - 1 (``residual_parameterization=gain``; c_k > -1) or a
  signed coefficient c_k (``signed_coefficient``; neutral 0, either sign)

  with m the text mass after the global gain and compensation
  (``mass_basis=adjusted``) or the native text mass (``native``). C has its
  own normalization and limit relative to A_ASAG (``budget=independent``) or
  joins the ASAG correction before its bound (``budget=shared_with_asag``).

When groups share keys, the runtime partitions the rows by group membership
before either operator. Selective log gains sum on shared keys; independent
residual coefficients sum on shared keys. Each key occurs in one execution
partition or its complement, never in two. Disjoint groups keep the original
evaluation path.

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
# Wildcard expansion provenance consumed by wildcard target references (format of the producer's record).
WILDCARD_PROVENANCE_FORMAT = "wildcard_provenance"
WILDCARD_PROVENANCE_VERSION = 1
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
# Attention-odds gain g (1 = neutral) and its signed strength s = log2(g) (0 = neutral). Both
# selective evaluations are exact for every positive gain; the range bounds the requested value
# (2 ** -8 reduces a group's attention odds 256-fold, 2 ** 8 raises them 256-fold). The composed
# offset |log g| x block multiplier is bounded separately (krea2_asag.MAX_LOG_ODDS_OFFSET).
STRENGTH_RANGE = (-8.0, 8.0)
GAIN_RANGE = (2.0 ** STRENGTH_RANGE[0], 2.0 ** STRENGTH_RANGE[1])
# Smallest effective gain g ** (schedule weight x block multiplier) that selective_route=auto evaluates
# with the subtraction rewrite: its denominator 1 + (g - 1) r is then >= 0.5 for every text share r
# (the configurations accepted before the log-space recombination existed keep their exact output).
REWRITE_MIN_EFFECTIVE_GAIN = 0.5
MIN_SELECTIVE_EFFECTIVE_GAIN = REWRITE_MIN_EFFECTIVE_GAIN  # former name
SELECTIVE_ROUTES = ("auto", "logsumexp")
# independent_residual coefficient of each group: g - 1 (gain) or a signed coefficient (neutral 0).
RESIDUAL_PARAMETERIZATIONS = ("gain", "signed_coefficient")
RESIDUAL_COEFFICIENT_RANGE = (-8.0, 8.0)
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
GROUP_OVERRIDE_KEYS = ("gain", "strength", "coefficient", "stage", "sigma_start", "sigma_end", "schedule", "blocks")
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
    selectors: tuple = ()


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
# A signed value (explicit + or -) is a signed strength s, gain 2 ** s. Gains never carry a sign
# in the inline grammar, so the two forms cannot be confused.
_STRENGTH = re.compile(r"^[+-](?:\d+(?:\.\d*)?|\.\d+)$")
_INLINE_ESCAPES = {"(": "(", ")": ")", ":": ":"}


def gain_of_strength(strength: float, label: str = "strength") -> float:
    """Attention-odds gain ``2 ** strength`` of a signed strength (validated)."""
    if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not math.isfinite(strength):
        raise SemanticUnsupported(f"{label} must be a finite number")
    if not STRENGTH_RANGE[0] <= strength <= STRENGTH_RANGE[1]:
        raise SemanticUnsupported(
            f"{label} {strength:g} is outside [{STRENGTH_RANGE[0]:g}, {STRENGTH_RANGE[1]:g}] "
            f"(gain 2 ** strength in [{GAIN_RANGE[0]:g}, {GAIN_RANGE[1]:g}])")
    return 2.0 ** float(strength)


def check_gain(gain: float, label: str = "gain") -> float:
    """A validated attention-odds gain (positive, within GAIN_RANGE)."""
    if isinstance(gain, bool) or not isinstance(gain, (int, float)) or not math.isfinite(gain):
        raise SemanticUnsupported(f"{label} must be a finite number")
    if not GAIN_RANGE[0] <= gain <= GAIN_RANGE[1]:
        raise SemanticUnsupported(
            f"{label} {gain:g} is outside [{GAIN_RANGE[0]:g}, {GAIN_RANGE[1]:g}] (1 = neutral; for a signed "
            f"strength use strength values in [{STRENGTH_RANGE[0]:g}, {STRENGTH_RANGE[1]:g}])")
    return float(gain)


def describe_request(request) -> str:
    """``gain 1.5`` / ``strength -2 (gain 0.25)`` / ``coefficient -0.5`` of a ``(kind, value)`` request."""
    kind, value = request
    if kind == "strength":
        return f"strength {value:+g} (gain {2.0 ** value:g})"
    return f"{kind} {value:g}"


@dataclass(frozen=True)
class Annotation:
    """One inline-weighted span: ``phrase`` at ``[start, end)`` of the clean prompt."""
    phrase: str
    start: int
    end: int
    gain: float
    name: str               # group name: explicit (``@name``) or derived from the phrase
    explicit_name: bool
    strength: Optional[float] = None   # the signed strength the gain was written as (None: written as a gain)


@dataclass(frozen=True)
class InlinePrompt:
    """A prompt with inline attention weights, split into its clean text and its annotations."""
    annotated: str          # the received text (NFC)
    clean: str              # the text the tokenizer receives
    annotations: tuple
    # Clean-text position of every annotated-text boundary 0..len(annotated) (maps character spans).
    boundaries: tuple = ()

    def requests(self) -> dict:
        """``{group: ("gain", g) or ("strength", s)}``: each inline group's value as written."""
        out = {}
        for a in self.annotations:
            out.setdefault(a.name, ("gain", a.gain) if a.strength is None else ("strength", a.strength))
        return out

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
                    "a group has one gain (a signed strength s is gain 2 ** s): use different group names")
            phrases = tuple(dict.fromkeys(a.phrase for a in items))
            out.append((name, phrases, [(a.phrase, a.start, a.end) for a in items], items[0].gain))
        return tuple(out)


def _slug(phrase: str) -> str:
    """Group name of an unnamed annotation: the phrase in ASCII letters and digits joined by '_'."""
    ascii_text = unicodedata.normalize("NFKD", phrase).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^A-Za-z0-9]+", "_", ascii_text).strip("_").lower()[:40].strip("_")


def parse_inline(text: str, reserved=(), protected=()) -> InlinePrompt:
    """Parse inline attention weights.

    Grammar (the text is first normalized to Unicode NFC)::

        prompt     := ( literal | escape | annotation )*
        escape     := "\\(" | "\\)" | "\\:"          -> the literal character
        annotation := "(" body ":" value [ "@" name ] ")"
        value      := gain | strength
        gain       := number                          attention-odds gain (1 = neutral)
        strength   := ("+" | "-") number              signed strength s: gain 2 ** s (0 = neutral)
        number     := digits [ "." digits ] | "." digits
        name       := [A-Za-z0-9_-]+

    ``protected`` character spans ``[start, end)`` of ``text`` (after NFC) are
    data: their characters are literal text even where they would be syntax
    (wildcard expansions; a ``(`` or ``:`` they contain neither opens an
    annotation nor separates a value).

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
    spans = []          # (phrase, start, end, gain, name or None, strength or None)
    body = None         # characters of the open annotation: [(char, escaped), ...]
    opened = 0          # text index of the open '('
    data = [False] * len(text)
    for a, b in protected:
        if not 0 <= a <= b <= len(text):
            raise SemanticUnsupported("a protected span lies outside the prompt")
        for k in range(a, b):
            data[k] = True
    # boundary[k]: clean position of text boundary k; body characters are placed when their
    # annotation closes, so their boundaries are recorded relative to the body and fixed up then.
    boundary = [None] * (len(text) + 1)
    mid_escape = set()  # boundaries between an escape's backslash and its character (no clean position)
    pending = []        # (text index, offset within the body) of the open annotation's characters
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if data[i]:
            char, escaped, i = c, True, i + 1
            if body is not None:
                pending.append((i - 1, len(body)))
                body.append((char, escaped, True))
            else:
                boundary[i - 1] = len(clean)
                clean.append(char)
            continue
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
            # The value follows the last unescaped ':'.
            split = max((k for k, (ch, esc, _) in enumerate(body) if ch == ":" and not esc), default=None)
            tail = "".join(ch for ch, _, _ in body[split + 1:]) if split is not None else ""
            if split is not None and any(data_char for _, _, data_char in body[split + 1:]):
                # Expansion content is data: it never supplies an annotation's value or group name.
                raise SemanticUnsupported(
                    f"inline weight {text[opened:i + 1]!r}: its value or group name comes from a wildcard "
                    "expansion; write the value and @name literally in the template (expansion text is data, "
                    "never weighting syntax)")
            value_text, at, name = tail.partition("@")
            value_text = value_text.strip()
            signed = bool(_STRENGTH.match(value_text))
            if split is None or not (signed or _GAIN.match(value_text)) or (at and not _NAME.match(name)):
                raise SemanticUnsupported(
                    f"parenthesized text {source!r} is not an inline weight '(text:gain)', '(text:+strength)' "
                    "or '(text:value@name)'; write literal parentheses as \\( and \\)")
            try:
                if signed:
                    strength = float(value_text)
                    gain = gain_of_strength(strength, "strength")
                else:
                    strength = None
                    gain = check_gain(float(value_text), "gain")
            except SemanticUnsupported as exc:
                raise SemanticUnsupported(f"inline weight {source!r}: {exc}") from None
            phrase_text = "".join(ch for ch, _, _ in body[:split])
            stripped = phrase_text.strip()
            if not stripped:
                raise SemanticUnsupported(f"inline weight {source!r} has an empty phrase")
            base = len(clean)
            for index, offset in pending:
                if offset <= split:
                    boundary[index] = base + offset
            for k in range(opened, i + 1):
                if boundary[k] is None and k not in mid_escape:
                    boundary[k] = base + (len(phrase_text) if k > opened else 0)
            pending = []
            start = base + len(phrase_text) - len(phrase_text.lstrip())
            clean.extend(phrase_text)
            spans.append((stripped, start, start + len(stripped), gain, name if at else None, strength))
            body, i = None, i + 1
            boundary[i] = len(clean)
            continue
        else:
            char, escaped, i = c, False, i + 1
        first = i - (2 if escaped else 1)
        if escaped:
            mid_escape.add(first + 1)
        if body is not None:
            pending.append((first, len(body)))
            body.append((char, escaped, False))
        else:
            boundary[first] = len(clean)
            clean.append(char)
    if body is not None:
        raise SemanticUnsupported(f"unbalanced '(' at character {opened}; write a literal parenthesis as \\(")
    out = "".join(clean)
    boundary[n] = len(out)
    annotations, used = [], {}
    # Every name in use: explicit @names, reserved names (explicit target groups) and every name
    # generated so far. A generated name never equals any of them; the per-base counters only find
    # the next free suffix.
    taken = {s[4] for s in spans if s[4] is not None} | set(reserved)
    for phrase, start, end, gain, name, strength in spans:
        if name is not None:
            annotations.append(Annotation(phrase, start, end, gain, name, True, strength))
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
        annotations.append(Annotation(phrase, start, end, gain, name, False, strength))
    if _nfc(out) != out:
        raise SemanticUnsupported(
            "removing the inline weights joins a combining character to a neighboring character (NFC changes "
            "the clean prompt); move the annotation boundary")
    return InlinePrompt(text, out, tuple(annotations), tuple(boundary))


# ---------------------------------------------------------------------------
# Wildcard expansion provenance
# ---------------------------------------------------------------------------
# A target phrase that is exactly one wildcard reference ``__name__`` selects the tokens of that
# wildcard's expansions in the prompt, located by the expansion record of the processor that produced
# the prompt (format WILDCARD_PROVENANCE_FORMAT, version 1: for every expanded reference the character
# span of its final expansion in the processed text, bound to that text by its SHA-256). Expansions are
# never searched for by their text, and a wildcard is never expanded here.
_WILDCARD = re.compile(r"^__([\w.\-+/*\\]+?)__$")


def wildcard_key(phrase: str) -> Optional[str]:
    """The normalized wildcard name of a phrase that is one reference ``__name__`` (None otherwise).

    Normalized as wildcard processors look names up: lower case, ``\\`` as ``/``.
    """
    match = _WILDCARD.match(phrase.strip()) if isinstance(phrase, str) else None
    if match is None:
        return None
    return match.group(1).lower().replace("\\", "/")


@dataclass(frozen=True)
class Expansion:
    """One recorded wildcard expansion: span ``[start, end)`` of the processed prompt."""
    id: int
    parent: Optional[int]
    token: str            # the reference as written
    key: str              # normalized name of the written reference (wildcard_key)
    start: int
    end: int
    text: str

    def describe(self) -> dict:
        return {"id": self.id, "parent": self.parent, "token": self.token, "start": self.start,
                "end": self.end, "text": self.text}


@dataclass(frozen=True)
class WildcardProvenance:
    """A verified expansion record of the exact prompt text it was checked against."""
    sha256: str           # SHA-256 of the record (its JSON text as received)
    text_sha256: str
    provider: str
    expansions: tuple     # Expansion, by start
    untraceable: tuple    # (key, token, reason)
    # The workflow node that produced both the text and the record, when the consumer verified that
    # binding in the executed graph: (node id, class type); () when not verified.
    producer: tuple = ()
    # Original text_sha256 remains the producer record's identity. Routed spans
    # refer to the received text, with the original region starting at routed_offset.
    routed_text_sha256: str = ""
    routed_offset: int = 0

    def of(self, key: str) -> tuple:
        return tuple(e for e in self.expansions if e.key == key)

    def describe(self) -> dict:
        out = {"record_sha256": self.sha256, "text_sha256": self.text_sha256, "provider": self.provider,
               "expansions": [e.describe() for e in self.expansions],
               "untraceable": [{"token": t, "reason": r} for _, t, r in self.untraceable]}
        out["producer"] = ({"node": self.producer[0], "class_type": self.producer[1]} if self.producer
                           else "unverified")
        if self.routed_text_sha256:
            out["routed_text_sha256"] = self.routed_text_sha256
            out["routed_offset"] = self.routed_offset
        return out


def parse_wildcard_provenance(record, text: str) -> WildcardProvenance:
    """Verify an expansion record against the prompt ``text`` it must describe.

    Rejects a record of another text (stale or foreign provenance: a different expansion, a text
    edited after the processor, another processor's output), a malformed record, and a record whose
    spans do not hold their recorded expansions.
    """
    if not isinstance(record, str) or not record.strip():
        raise SemanticUnsupported("wildcard_provenance is empty")
    try:
        data = json.loads(record)
    except ValueError:
        raise SemanticUnsupported("wildcard_provenance is not a JSON expansion record") from None
    if not isinstance(data, dict) or data.get("format") != WILDCARD_PROVENANCE_FORMAT:
        raise SemanticUnsupported("wildcard_provenance is not a wildcard expansion record "
                                  f"(format {WILDCARD_PROVENANCE_FORMAT!r})")
    if data.get("version") != WILDCARD_PROVENANCE_VERSION:
        raise SemanticUnsupported(f"wildcard_provenance version {data.get('version')!r} is not supported "
                                  f"(supported: {WILDCARD_PROVENANCE_VERSION})")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if data.get("text_sha256") != digest or data.get("text_length") != len(text):
        raise SemanticUnsupported(
            "wildcard_provenance describes another text than the prompt this encoder received (stale or "
            "foreign record, or the processed text was changed between the wildcard processor and this "
            "encoder); connect the processed text and the wildcard_provenance output of the same wildcard "
            "processor through a supported text route")
    expansions, untraceable = [], []
    try:
        for item in data.get("expansions", ()):
            start, end = int(item["start"]), int(item["end"])
            token = str(item["token"])
            if not 0 <= start <= end <= len(text) or text[start:end] != item["text"]:
                raise SemanticUnsupported(f"wildcard_provenance: the span of {token} does not hold its "
                                          "recorded expansion (corrupt record)")
            key = wildcard_key(token)
            if key is None:
                raise SemanticUnsupported(f"wildcard_provenance: {token!r} is not a wildcard reference")
            parent = item.get("parent")
            expansions.append(Expansion(int(item["id"]), None if parent is None else int(parent), token, key,
                                        start, end, str(item["text"])))
        for item in data.get("untraceable", ()):
            token = str(item["token"])
            untraceable.append((wildcard_key(token) or token, token, str(item.get("reason", "untraceable"))))
    except SemanticUnsupported:
        raise
    except (KeyError, TypeError, ValueError, AttributeError):
        raise SemanticUnsupported("wildcard_provenance: malformed expansion entry") from None
    ids = [e.id for e in expansions]
    if len(set(ids)) != len(ids):
        raise SemanticUnsupported("wildcard_provenance: duplicate expansion ids")
    by_id = {e.id: e for e in expansions}
    for e in expansions:
        p = by_id.get(e.parent)
        if p is not None and not (p.start <= e.start and e.end <= p.end):
            raise SemanticUnsupported(f"wildcard_provenance: {e.token} lies outside its parent expansion")
    return WildcardProvenance(hashlib.sha256(record.encode("utf-8")).hexdigest(), digest,
                              str(data.get("provider", "")), tuple(sorted(expansions, key=lambda e: (e.start, -e.end))),
                              tuple(untraceable))


def _escape_boundaries(raw: str) -> tuple:
    """``(tokenized text, map)``: ComfyUI's escape round trip of ``raw`` and the position of each raw boundary.

    ``map[k]`` is None for the boundary between an escape's backslash and its parenthesis.
    """
    out, mapping, i = [], [], 0
    while i < len(raw):
        mapping.append(len(out))
        if raw[i] == "\\" and i + 1 < len(raw) and raw[i + 1] in "()":
            mapping.append(None)
            out.append(raw[i + 1])
            i += 2
            continue
        out.append(raw[i])
        i += 1
    mapping.append(len(out))
    text = "".join(out)
    if text != _escape_roundtrip(raw):
        raise SemanticUnsupported("the prompt's escape sequences cannot be mapped to the tokenized text")
    return text, mapping


def _nfc_boundaries(text: str, positions) -> dict:
    """NFC position of each of ``positions`` (boundaries of ``text``); rejects a boundary NFC moves."""
    cuts = sorted(set(positions) | {0, len(text)})
    pieces = [_nfc(text[a:b]) for a, b in zip(cuts, cuts[1:])]
    if "".join(pieces) != _nfc(text):
        raise SemanticUnsupported(
            "a wildcard expansion boundary splits a character sequence that Unicode NFC normalization "
            "combines; its tokens cannot be selected")
    out, position = {0: 0}, 0
    for b, piece in zip(cuts[1:], pieces):
        position += len(piece)
        out[b] = position
    return out


def _expansion_spans(user: str, provenance: WildcardProvenance, mapping, group, phrase: str, key: str,
                     occurrences: str) -> list:
    """(label, start, end, expansion) of the selected expansions of ``__key__`` in tokenized-text coordinates."""
    found = provenance.of(key)
    # Any untraceable occurrence of the reference rejects the target, whether or not other occurrences
    # are traceable: an untraceable occurrence has no span, so neither "all" (it would be left
    # unguided) nor "first" (its position among the occurrences is unknown) can be honored.
    lost = [r for k, _, r in provenance.untraceable if k == key]
    if lost:
        raise SemanticUnsupported(
            f"wildcard target {phrase} (group {group!r}): {len(lost)} of its {len(lost) + len(found)} expansion(s) "
            f"cannot be located in the processed prompt ({lost[0]}); guiding only the others would be partial. "
            "Move the reference out of the enclosing syntax")
    if not found:
        raise SemanticUnsupported(
            f"wildcard target {phrase} (group {group!r}) has no expansion in the processed prompt: the template "
            "does not reference it, or the processor received text that was already expanded without the record of "
            "that expansion (for example Impact Wildcard Processor in fixed or reproduce mode when the stored record "
            "does not describe populated_text: populated_text was edited, or the record was never stored)")
    if occurrences == "first":
        found = found[:1]
    spans = []
    for e in found:
        a, b = mapping(e.start), mapping(e.end)
        if a is None or b is None:
            raise SemanticUnsupported(f"wildcard target {phrase} (group {group!r}): the expansion of {e.token} "
                                      "starts or ends inside inline-weight syntax or an escape sequence")
        piece = user[a:b]
        lead = len(piece) - len(piece.lstrip())
        stripped = piece.strip()
        if not stripped:
            raise SemanticUnsupported(f"wildcard target {phrase} (group {group!r}): the selected expansion of "
                                      f"{e.token} is empty")
        spans.append((f"{phrase} -> {stripped!r}", a + lead, a + lead + len(stripped), e))
    return spans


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
    # The wildcard expansion this occurrence is (None: literal text): (token, expansion id, parent id,
    # start, end) with the span in the processed prompt received by the encoder.
    wildcard: Optional[tuple] = None
    # Indivisible punctuation-only boundary tokens not claimed by this occurrence.
    omitted_shared_punctuation_rows: tuple = ()

    def describe(self) -> dict:
        out = {"phrase": self.phrase, "start": self.start, "end": self.end, "rows": list(self.rows)}
        if self.wildcard is not None:
            token, ident, parent, start, end = self.wildcard
            out["wildcard"] = {"token": token, "expansion_id": ident, "parent_id": parent,
                               "processed_start": start, "processed_end": end}
        if self.omitted_shared_punctuation_rows:
            out["omitted_shared_punctuation_rows"] = list(self.omitted_shared_punctuation_rows)
        return out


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
    # The inline value as written: ("gain", g) or ("strength", s) (None: explicit target group).
    request: Optional[tuple] = None

    def describe(self) -> dict:
        out = {"name": self.name, "source": self.source, "phrases": list(self.phrases), "rows": list(self.rows),
               "token_ids": list(self.token_ids), "pieces": list(self.pieces),
               "occurrences": [o.describe() for o in self.occurrences]}
        if self.gain is not None:
            out["gain"] = self.gain
        if self.request is not None and self.request[0] == "strength":
            out["strength"] = self.request[1]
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
    # Verified wildcard expansion record of the processed prompt (None: no record connected).
    wildcards: Optional[WildcardProvenance] = None
    selection_key: str = ""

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
                "wildcard_provenance": None if self.wildcards is None else self.wildcards.describe(),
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

    def rows(self, label: str, start: int, stop: int, *, omitted=None) -> tuple:
        """Conditioning rows of the tokens covering user-text characters ``[start, stop)``.

        Every selected token must lie in the user turn and be ordinary (non-special).
        Whitespace outside the span is allowed. A shared, entirely punctuation/space
        token is not assigned to this occurrence, since neither side can independently
        weight its part. Any overlap involving other characters remains an error.
        ``omitted``, when supplied, receives the omitted conditioning row indices.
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
            row = index - self.end
            if row < 0:
                raise SemanticUnsupported(f"target {label!r} lies in the stripped template prefix")
            if outside_text.strip():
                # Do not broaden an occurrence to include a neighboring delimiter,
                # or silently assign a token containing a word, symbol or partial
                # UTF-8 character. Only an entirely punctuation/space token can
                # be left unweighted at a shared boundary. Connector punctuation
                # (e.g. underscores in identifiers) retains the strict rule.
                try:
                    decoded = piece.decode("utf-8")
                except UnicodeDecodeError:
                    decoded = ""
                if decoded and all(c.isspace() or unicodedata.category(c) in
                                   ("Pd", "Ps", "Pe", "Pi", "Pf", "Po") for c in decoded):
                    if omitted is not None:
                        omitted.append(row)
                    continue
                raise SemanticUnsupported(
                    f"target {label!r} shares the token {piece.decode('utf-8', 'replace')!r} with "
                    "neighboring text; extend the phrase to whole tokens")
            selected.append(row)
        if not selected:
            raise SemanticUnsupported(f"target {label!r} maps to no independently selectable token "
                                      "(shared punctuation cannot be weighted separately)")
        return tuple(selected)

    def piece(self, row: int) -> str:
        return self.pieces[row + self.end].decode("utf-8", "replace")


def wildcard_mapping(processed: str, provenance: Optional[WildcardProvenance], inline_weights: bool,
                     reserved=(), extra_bounds=()):
    """``(inline prompt or None, map)`` for a processed prompt with a verified expansion record.

    ``map(position)`` gives the tokenized-text position of a processed-text boundary (None inside
    syntax). With ``inline_weights`` the inline annotations are parsed with every expansion protected
    as data, so an expansion's ``(``, ``)`` or ``:`` is literal text.
    """
    bounds = set(extra_bounds)
    if provenance is not None:
        for e in provenance.expansions:
            bounds.update((e.start, e.end))
    if inline_weights:
        if provenance is not None and provenance.untraceable:
            # Unknown expansion boundaries cannot be protected from the inline grammar.
            # Even an unrelated, unselected wildcard may have produced annotation syntax.
            _, token, reason = provenance.untraceable[0]
            raise SemanticUnsupported(
                f"inline weighting cannot safely parse this prompt: wildcard expansion {token} has "
                f"unknown output boundaries ({reason}); expansion text must remain data. "
                "Move the reference out of the untraceable syntax or use Semantic Text Encode "
                "with inline_weights disabled")
        nfc_map = _nfc_boundaries(processed, bounds)
        protected = [(nfc_map[e.start], nfc_map[e.end]) for e in provenance.expansions] if provenance else ()
        inline = parse_inline(processed, reserved=reserved, protected=protected)
        return inline, lambda k: inline.boundaries[nfc_map[k]]
    escaped, esc_map = _escape_boundaries(processed)
    nfc_map = _nfc_boundaries(escaped, {esc_map[b] for b in bounds if esc_map[b] is not None})
    return None, lambda k: None if esc_map[k] is None else nfc_map[esc_map[k]]


def authored_groups(selection, processed, provenance, record):
    """Project code point ranges through verified top-level substitutions only."""
    template = selection["template"]
    if not isinstance(template, str):
        raise SemanticUnsupported("expected a plain semantic template")
    if provenance is not None:
        # Even dynamic first/all selectors belong to the author's template.
        # They may resolve after transformations that prevent reconstruction,
        # but must not accept another template's known source identity.
        source = json.loads(record).get("source_sha256")
        if source is not None and source != hashlib.sha256(template.encode("utf-8")).hexdigest():
            raise SemanticUnsupported("structured selection requires traceable expansions from its own template; "
                                      "the wildcard record describes another source template")
    groups, names, bounds = [], set(), set()
    offsets = None
    for item in selection["groups"]:
        name = item["name"]
        if not _NAME.fullmatch(name) or name in names:
            raise SemanticUnsupported(f"invalid or duplicate semantic group {name!r}")
        names.add(name)
        selectors = []
        for target in item["targets"]:
            mode = target["mode"]
            if mode not in ("selected", "first", "all"):
                raise SemanticUnsupported("unknown occurrence mode")
            if "phrase" in target:
                if mode == "selected":
                    raise SemanticUnsupported("selected occurrence requires an anchor")
                phrase = target["phrase"]
            else:
                a, b = target["start"], target["end"]
                if type(a) is not int or type(b) is not int or not 0 <= a < b <= len(template):
                    raise SemanticUnsupported("invalid semantic range")
                phrase = template[a:b]
            if not isinstance(phrase, str) or not phrase.strip():
                raise SemanticUnsupported("empty semantic target")
            if mode != "selected":
                selectors.append((phrase, mode, None))
                continue
            if offsets is None:
                offsets = _source_offsets(template, processed, provenance, record)
            if a not in offsets or b not in offsets:
                raise SemanticUnsupported("select the entire wildcard reference")
            start, end = offsets[a], offsets[b]
            bounds.update((start, end))
            selectors.append((phrase, mode, (start, end)))
        if selectors:
            groups.append(TargetGroup(name, tuple(t[0] for t in selectors), tuple(selectors)))
    return tuple(groups), bounds


def _source_offsets(template, processed, provenance, record):
    if provenance is None:
        if template != processed:
            raise SemanticUnsupported("template changed without verified expansion provenance")
        return {k: k for k in range(len(template) + 1)}
    data = json.loads(record)
    if (not provenance.producer or provenance.untraceable or
            data.get("source_sha256") != hashlib.sha256(template.encode()).hexdigest()):
        raise SemanticUnsupported("exact selection requires traceable expansions from this template and producer")
    src, dst = 0, provenance.routed_offset
    offsets = {}
    for e in sorted((e for e in provenance.expansions if e.parent is None), key=lambda e: e.start):
        stop = src + e.start - dst
        if (stop < src or template[src:stop] != processed[dst:e.start] or
                not template.startswith(e.token, stop)):
            raise SemanticUnsupported("cannot prove wildcard source position after transformation")
        offsets.update((k, dst + k - src) for k in range(src, stop + 1))
        src, dst = stop + len(e.token), e.end
    if dst + len(template) - src != provenance.routed_offset + data["text_length"] or not processed.startswith(template[src:], dst):
        raise SemanticUnsupported("the template does not reconstruct the verified wildcard output")
    offsets.update((k, dst + k - src) for k in range(src, len(template) + 1))
    return offsets


def tokenized_map(text: str):
    """``map(position)``: tokenized-text position of a boundary of ``text`` (None inside an escape sequence)."""
    escaped, esc_map = _escape_boundaries(text)

    def position(k):
        at = None if k is None else esc_map[k]
        return None if at is None else _nfc_boundaries(escaped, (at,))[at]
    return position


def _authored_spans(user, group, case_sensitive, whole_word, wildcards, mapping, generated=()):
    spans = []
    for phrase, mode, span in group.selectors:
        if span is None:
            spans.extend(_phrase_spans(user, TargetGroup(group.name, (phrase,)), case_sensitive=case_sensitive,
                                       whole_word=whole_word, occurrences=mode, wildcards=wildcards, mapping=mapping,
                                       generated=generated))
            continue
        a, b = map(mapping, span)
        if a is None or b is None or not user[a:b].strip():
            raise SemanticUnsupported(f"{group.name}: selection inside syntax or empty after processing")
        key = wildcard_key(phrase)
        if key is not None:
            if wildcards is None:
                raise SemanticUnsupported("connect wildcard_provenance for wildcard targets")
            matches = [s for s in _expansion_spans(user, wildcards, mapping, group.name, phrase, key, "all")
                       if s[3].parent is None and (s[3].start, s[3].end) == span]
            if len(matches) != 1:
                raise SemanticUnsupported("no unique expansion at selected reference")
            spans.extend(matches)
        else:
            spans.append((phrase, a, b, None))
    return spans


def _phrase_spans(user: str, group, *, case_sensitive: bool, whole_word: bool, occurrences: str,
                  wildcards=None, mapping=None, generated=()) -> list:
    """(label, start, end, expansion or None) of every selected occurrence of an explicit target group.

    A phrase that is one wildcard reference selects that wildcard's recorded expansions (``wildcards``,
    ``mapping``: the verified record and its position map); other phrases are matched as text. Matches that touch a ``generated`` span
    (text that semantic expansion inserted, not the author's) do not count.
    """
    if group.selectors:
        return _authored_spans(user, group, case_sensitive, whole_word, wildcards, mapping, generated)
    flags = 0 if case_sensitive else re.IGNORECASE
    spans = []
    for phrase in group.phrases:
        key = wildcard_key(phrase)
        if key is not None:
            if wildcards is None:
                raise SemanticUnsupported(
                    f"target {phrase} (group {group.name!r}) is a wildcard reference: connect the "
                    "wildcard_provenance output of the wildcard processor that produced the prompt (for example "
                    "Impact Wildcard Processor), together with its processed text")
            spans.extend(_expansion_spans(user, wildcards, mapping, group.name, phrase.strip(), key, occurrences))
            continue
        target = _nfc(_escape_roundtrip(phrase))
        pattern = re.escape(target)
        if whole_word:
            if re.match(r"\w", target[0]):
                pattern = r"(?<!\w)" + pattern
            if re.match(r"\w", target[-1]):
                pattern = pattern + r"(?!\w)"
        matches = [m for m in re.finditer(pattern, user, flags)
                   if not any(m.start() < b and m.end() > a for a, b in generated)]
        if not matches:
            raise SemanticUnsupported(f"target {phrase!r} (group {group.name!r}) does not occur in the prompt"
                                      + ("" if case_sensitive else " (case-insensitive)")
                                      + (" as a whole word" if whole_word else ""))
        if occurrences == "first":
            matches = matches[:1]
        spans.extend((phrase, m.start(), m.end(), None) for m in matches)
    return spans


def resolve(tokenizer, tokens: dict, text: str, groups, *, case_sensitive: bool = True,
            whole_word: bool = True, occurrences: str = "all", inline: Optional["InlinePrompt"] = None,
            wildcards: Optional[WildcardProvenance] = None, mapping=None, generated=()) -> SemanticMetadata:
    """Resolve target groups of ``text`` to conditioning rows of ``tokens``.

    ``tokens`` is the output of ``clip.tokenize(text)``, the token sequence
    the conditioning is encoded from. The tokenized text is reconstructed from
    the token ids at the byte level and must equal the templated prompt (after
    ComfyUI's escape handling and the tokenizer's NFC normalization); targets
    are matched in the user turn only, and every selected token must lie in
    it. ``groups`` are explicit phrase groups (matched by text, with the
    occurrence options; a wildcard reference phrase selects its recorded
    expansions from ``wildcards`` through ``mapping``, see ``wildcard_mapping``);
    ``inline`` is a parsed inline-weighted prompt whose clean text is ``text``
    and whose annotations select their own character spans. Explicit and inline
    groups may share whole conditioning rows; their memberships are composed
    by the runtime partition planner. Raises ``SemanticUnsupported`` on any
    alignment inconsistency.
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
    # Tokenized-text span of every recorded expansion (stripped): marks occurrences that are expansions.
    expansion_at = {}
    if wildcards is not None:
        if mapping is None:
            raise SemanticUnsupported("a wildcard expansion record needs its position map")
        for e in wildcards.expansions:
            a, b = mapping(e.start), mapping(e.end)
            if a is None or b is None:
                continue
            piece = align.user[a:b]
            lead = len(piece) - len(piece.lstrip())
            expansion_at.setdefault((a + lead, a + lead + len(piece.strip())), e)
    # (name, phrases, [(label, start, end, expansion or None)], gain or None, source, request)
    plans = [(g.name, g.phrases, _phrase_spans(align.user, g, case_sensitive=case_sensitive,
                                                whole_word=whole_word, occurrences=occurrences,
                                                wildcards=wildcards, mapping=mapping, generated=generated),
              None, "explicit", None)
             for g in groups]
    names = {g.name for g in groups}
    requests = {} if inline is None else inline.requests()
    for name, phrases, spans, gain in inline_groups:
        if name in names:
            raise SemanticUnsupported(f"inline group name {name!r} is also an explicit target group")
        names.add(name)
        plans.append((name, phrases, [(label, a, b, None) for label, a, b in spans], gain, "inline",
                      requests.get(name)))
    resolved = []
    for name, phrases, spans, gain, source, request in plans:
        rows, found = set(), []
        for label, start, stop, expansion in spans:
            omitted = []
            selected = align.rows(label, start, stop, omitted=omitted)
            origin = expansion if expansion is not None else expansion_at.get((start, stop))
            found.append(Occurrence(label, start, stop, selected, None if origin is None else (
                origin.token, origin.id, origin.parent, origin.start, origin.end), tuple(omitted)))
            rows.update(selected)
        ordered = tuple(sorted(rows))
        resolved.append(ResolvedGroup(
            name, tuple(phrases), ordered, tuple(align.ids[r + align.end] for r in ordered),
            tuple(align.piece(r) for r in ordered),
            tuple(sorted(found, key=lambda o: (o.start, o.end))), gain=gain, source=source, request=request))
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
        prompt=text, annotated_prompt="" if inline is None else inline.annotated, wildcards=wildcards)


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
    """``(gains {name: gain}, (GroupOverride, ...))``: ``parse_group_values`` with each gain or strength as a gain.

    Coefficient values (``coefficient=``) are not gains and are not listed.
    """
    values, overrides = parse_group_values(text)
    gains = {name: (value if kind == "gain" else 2.0 ** value)
             for name, (kind, value) in values.items() if kind in ("gain", "strength")}
    return gains, overrides


def parse_group_values(text: str) -> tuple:
    """``(values {name: (kind, value)}, (GroupOverride, ...))`` from one line per group: ``name: key=value ...``.

    Keys: ``gain`` (attention-odds gain, 1 neutral), ``strength`` (signed
    strength s, gain 2 ** s, 0 neutral), ``coefficient`` (signed residual
    coefficient, 0 neutral; independent_residual with
    residual_parameterization=signed_coefficient), ``stage`` (a token stage
    scope), ``sigma_start``, ``sigma_end``, ``schedule``, ``blocks`` (block
    selection syntax, no spaces). A group has at most one of gain, strength and
    coefficient. Unknown keys, repeated keys or groups, and malformed values are
    rejected.
    """
    if not isinstance(text, str):
        raise SemanticUnsupported("group_overrides must be a string")
    gains, overrides, seen = {}, [], set()   # gains: {name: (kind, value)}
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
            for key in ("gain", "strength", "coefficient", "sigma_start", "sigma_end"):
                if key in values:
                    values[key] = float(values[key])
                    if not math.isfinite(values[key]):
                        raise ValueError
        except ValueError:
            raise SemanticUnsupported(f"group_overrides {name!r}: {key} must be a finite number") from None
        kinds = [k for k in ("gain", "strength", "coefficient") if k in values]
        if len(kinds) > 1:
            raise SemanticUnsupported(f"group_overrides {name!r}: give one of gain, strength and coefficient "
                                      f"(given: {', '.join(kinds)})")
        if kinds:
            gains[name] = (kinds[0], values.pop(kinds[0]))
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
    multiplier, so a zero weight is the exact identity. Overlapping rows
    are composed over disjoint membership regions after schedule evaluation.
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
    # selective_log_odds evaluation (SELECTIVE_ROUTES): auto = the subtraction rewrite where every effective
    # gain is >= REWRITE_MIN_EFFECTIVE_GAIN, the log-space recombination otherwise; logsumexp = always the latter.
    selective_route: str = "auto"
    # independent_residual coefficient per group: "gain" (c = g - 1; ``groups`` hold gains) or
    # "signed_coefficient" (``groups`` hold signed coefficients c, neutral 0).
    residual_parameterization: str = "gain"
    # Each group's value as requested: ((name, kind, value), ...) with kind gain, strength or coefficient
    # (diagnostics and provenance; groups without an entry were requested as their gain).
    requests: tuple = ()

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
        if self.selective_route not in SELECTIVE_ROUTES:
            raise SemanticUnsupported(f"selective_route must be one of {', '.join(SELECTIVE_ROUTES)}")
        if self.residual_parameterization not in RESIDUAL_PARAMETERIZATIONS:
            raise SemanticUnsupported(
                f"residual_parameterization must be one of {', '.join(RESIDUAL_PARAMETERIZATIONS)}")
        coefficients = self.residual_parameterization == "signed_coefficient"
        if coefficients and self.mode != "independent_residual":
            raise SemanticUnsupported(
                "residual_parameterization=signed_coefficient sets the coefficient of the token residual: it needs "
                "mode=independent_residual (selective_log_odds is parameterized by attention-odds gains)")
        set_("_neutral", 0.0 if coefficients else 1.0)
        names, groups = set(), []
        for name, rows, gain in self.groups:
            if coefficients:
                if isinstance(gain, bool) or not isinstance(gain, (int, float)) or not math.isfinite(gain) \
                        or not RESIDUAL_COEFFICIENT_RANGE[0] <= gain <= RESIDUAL_COEFFICIENT_RANGE[1]:
                    raise SemanticUnsupported(
                        f"residual coefficient of group {name!r} must be in [{RESIDUAL_COEFFICIENT_RANGE[0]:g}, "
                        f"{RESIDUAL_COEFFICIENT_RANGE[1]:g}] (0 = neutral)")
            elif isinstance(gain, bool) or not isinstance(gain, (int, float)) or not math.isfinite(gain) \
                    or not GAIN_RANGE[0] <= gain <= GAIN_RANGE[1]:
                raise SemanticUnsupported(
                    f"gain of group {name!r} must be in [{GAIN_RANGE[0]:g}, {GAIN_RANGE[1]:g}] (1 = neutral; "
                    f"signed strength s = log2(gain) in [{STRENGTH_RANGE[0]:g}, {STRENGTH_RANGE[1]:g}])")
            rows = tuple(int(r) for r in rows)
            if not rows or any(r < 0 or r >= self.metadata.rows for r in rows) or len(set(rows)) != len(rows):
                raise SemanticUnsupported(f"group {name!r} has invalid conditioning rows")
            if name in names:
                raise SemanticUnsupported(f"group {name!r} is listed twice")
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
        neutral = self._neutral
        for (name, _, gain), sched in zip(groups, schedules):
            if gain == neutral:
                continue
            if sched.window not in slots:
                slots.append(sched.window)
            slot_of.append(slots.index(sched.window))
        active_schedules = [sc for (_, _, g), sc in zip(groups, schedules) if g != neutral]
        requested = {}
        for item in self.requests:
            if (not isinstance(item, tuple) or len(item) != 3 or item[0] not in names
                    or item[1] not in ("gain", "strength", "coefficient")):
                raise SemanticUnsupported("requests must hold (group, gain|strength|coefficient, value) entries")
            requested[item[0]] = (item[1], float(item[2]))
        set_("_requests", requested)
        set_("_slot_schedules", tuple(next(sc for sc in active_schedules if sc.window == w) for w in slots))
        set_("_slot_of", tuple(slot_of))

        # Build disjoint row-membership regions once, in active-group index
        # order. A region identifies the exact groups covering every one of
        # its rows. Neutral groups cannot affect its membership or execution.
        by_row = {}
        for k, (_, rows, _) in enumerate(self.active_groups):
            for row in rows:
                by_row.setdefault(row, []).append(k)
        overlapping = any(len(members) > 1 for members in by_row.values())
        regions = {}
        if overlapping:
            for row, members in sorted(by_row.items()):
                regions.setdefault(tuple(members), []).append(row)
        set_("_overlap_regions", tuple((members, tuple(rows)) for members, rows in regions.items()))

    @property
    def overlap_regions(self) -> tuple:
        """Static disjoint (group indices, rows) regions, empty for disjoint groups."""
        return self._overlap_regions

    def overlap_partition_plan(self, weights: tuple, multipliers: tuple) -> tuple:
        """Host plan of non-neutral regions: (region IDs, effective parameter).

        Selective logits add on a shared row (odds gains multiply). Residuals
        are linear in their coefficients: add expm1(effective log gain) or the
        effective signed coefficient. Equal memberships after disabling groups
        merge automatically; optional exact-equal-gain consolidation can also
        merge different memberships with the same resulting parameter.
        """
        effective = {}
        residual = self.mode == "independent_residual"
        for k, ((_, _, value), multiplier) in enumerate(zip(self.active_groups, multipliers)):
            w = weights[self.slot_of[k]] * multiplier
            if w > 0.0:
                p = w * self.parameter(value)
                if residual and not self.signed_coefficients:
                    p = math.expm1(p)
                if p != 0.0:
                    effective[k] = p
        classes = {}
        for index, (membership, _) in enumerate(self.overlap_regions):
            active = tuple(k for k in membership if k in effective)
            if not active:
                continue
            parameter = math.fsum(effective[k] for k in active)
            if parameter == 0.0:
                continue
            key = parameter if self.consolidation == "exact_equal_gain" else active
            if key not in classes:
                classes[key] = ([], parameter)
            classes[key][0].append(index)
        return tuple((tuple(ids), p) for ids, p in classes.values())

    # -- derived -------------------------------------------------------------
    @property
    def active_groups(self) -> tuple:
        """Groups whose value is not neutral (gain 1, or coefficient 0 with signed coefficients)."""
        return tuple(g for g in self.groups if g[2] != self._neutral)

    @property
    def active_schedules(self) -> tuple:
        """GroupSchedule of each active group (same order as ``active_groups``)."""
        return tuple(sc for g, sc in zip(self.groups, self._schedules) if g[2] != self._neutral)

    @property
    def signed_coefficients(self) -> bool:
        """The token residual's group coefficients are signed coefficients (not g - 1)."""
        return self.residual_parameterization == "signed_coefficient"

    def parameter(self, value: float) -> float:
        """Canonical per-group parameter composed with schedule weight x block multiplier.

        The natural log gain ``log g`` (gains), or the coefficient itself (signed coefficients); 0 is
        neutral in both, and the effective parameter of a block is ``w x parameter``.
        """
        return value if self.signed_coefficients else math.log(value)

    def request_of(self, name: str) -> tuple:
        """The group's value as requested: (kind, value)."""
        for g in self.groups:
            if g[0] == name:
                return self._requests.get(name, ("coefficient" if self.signed_coefficients else "gain", g[2]))
        raise SemanticUnsupported(f"group {name!r} is not guided")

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
                if g[2] != self._neutral and _stage_enabled(sc.stage_scope, role, inherited)]
        if not keep:
            return None
        if len(keep) == len(self.groups):
            return self
        names = {g[0] for g in keep}
        from dataclasses import replace as _replace
        return _replace(self, groups=tuple(keep),
                        group_overrides=tuple(o for o in self.group_overrides if o.name in names),
                        requests=tuple(r for r in self.requests if r[0] in names))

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
        def value(name, gain):
            kind, requested = self.request_of(name)
            if kind == "strength":
                return f"strength={requested:+g}(gain={gain:g})"
            return f"{kind}={gain:g}"

        groups = " ".join(f"{name}(rows={len(rows)},{value(name, gain)})" for name, rows, gain in self.groups)
        parts = [f"token_guidance mode={self.mode} groups=[{groups}]",
                 f"window=[{self.sigma_end:g}, {self.sigma_start:g}] schedule={self.schedule}",
                 f"stage_scope={self.stage_scope} blocks={self.blocks}"]
        if self.mode == "independent_residual":
            parts.append(f"mass_basis={self.mass_basis} budget={self.budget}")
            if self.signed_coefficients:
                parts.append("residual_parameterization=signed_coefficient")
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
        if self.mode == "selective_log_odds" and self.selective_route != "auto":
            parts.append(f"selective_route={self.selective_route}")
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


def rewrite_qualified(log_gains) -> bool:
    """Whether every effective log gain is in the subtraction rewrite's qualified range (selective_route=auto)."""
    floor = math.log(REWRITE_MIN_EFFECTIVE_GAIN) - 1e-12
    return all(value >= floor for value in log_gains)


def selective_logsumexp(parts, complement=None, policy: str = "coupled", native: bool = False) -> tuple:
    """``(text_out, lse_out, log_shift, text_native, lse_native)`` by log-space recombination (one query chunk).

    ``parts = [(H_u, L_u, log g_u), ...]`` are the guided partitions and ``complement = (H_O, L_O)`` the
    other text keys (None: every text key is guided; no complement exists). With every term non-negative::

        L_T  = logsumexp(L_O, L_u ...)                 L'_T = logsumexp(L_O, L_u + log g_u ...)
        T'   = exp(L_O - L'_T) H_O + sum_u exp(L_u + log g_u - L'_T) H_u

    Policies as ``selective_partition``. ``text_native`` (T, FP32) is formed when ``native`` is set or the
    policy needs it (mass_only), else None. Exact for every positive gain: no cancellation.
    """
    if policy not in MASS_POLICIES:
        raise SemanticUnsupported(f"mass_policy must be one of {', '.join(MASS_POLICIES)}")
    entries = ([] if complement is None else [(complement[0], complement[1], 0.0)]) + list(parts)
    if not entries:
        raise SemanticUnsupported("the selective recombination needs at least one partition")
    native_lse = torch.logsumexp(torch.stack([l for _, l, _ in entries]), 0) if len(entries) > 1 \
        else entries[0][1].clone()
    shifted = [l + g if g else l for _, l, g in entries]
    new_lse = torch.logsumexp(torch.stack(shifted), 0) if len(entries) > 1 else shifted[0].clone()

    def mixture(logits, total):
        acc = None
        for (out, _, _), logit in zip(entries, logits):
            weight = (logit - total).exp_().unsqueeze(-1)
            acc = out.float() * weight if acc is None else acc.addcmul_(out.float(), weight)
        return acc

    shift = new_lse - native_lse
    text_native = mixture([l for _, l, _ in entries], native_lse) if (native or policy == "mass_only") else None
    if policy == "mass_only":
        return text_native, new_lse, shift, text_native, native_lse
    text_new = mixture(shifted, new_lse)
    if policy == "preserve_text_mass":
        return text_new, native_lse, shift, text_native, native_lse
    return text_new, new_lse, shift, text_native, native_lse


def selective_text(text: torch.Tensor, lse_text: torch.Tensor, parts) -> tuple:
    """``(T', L'_T)`` of the coupled selective rewrite (``selective_partition`` with ``policy="coupled"``)."""
    out, lse, _ = selective_partition(text, lse_text, parts, "coupled")
    return out, lse


def residual_term(image: torch.Tensor, mass: torch.Tensor, lse_text: torch.Tensor, parts,
                  diag: Optional[torch.Tensor] = None, linear: bool = False) -> torch.Tensor:
    """``sum_k c_k r_k m (H_k - I)`` in FP32 (heads-first layout, one query chunk).

    ``parts = [(H_k, L_k, p_k), ...]`` with the effective parameter p_k: a log gain (c_k = g_k - 1 =
    expm1(p_k)) or, with ``linear``, the signed coefficient itself (c_k = p_k). ``mass`` (B, H, L, 1)
    is the text mass the group masses are taken from; ``image`` FP32 (B, H, L, D). With ``diag``
    (token diagnostics) each group's requested term ``||c_k m_Hk (H_k - I)||^2`` is accumulated.
    """
    term = None
    for k, (out, lse, parameter) in enumerate(parts):
        coefficient = parameter if linear else math.expm1(parameter)
        weight = (lse - lse_text).exp_().mul_(coefficient).unsqueeze(-1).mul_(mass)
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
    masses cannot be split by group. For overlapping groups, ``a&b``
    identifies a disjoint region of shared rows; ``+`` joins disjoint regions.
    Labels identify static membership, not individual active contributions.
    Quantities an operator does not produce
    are reported as ``"not_applicable(...)"`` and quantities it produces but
    cannot separate as ``"unavailable(...)"``, never as 0.
    """
    if not entries:
        return {}
    keys = sorted(entries)
    host = {key: (entries[key][0].cpu().tolist(), entries[key][1].cpu().tolist()) for key in keys}
    # Each block can execute a different number of disjoint regions. Only the
    # fixed prefix is summed globally; partition tails are joined by label.
    width = len(TOKEN_DIAG_FIELDS)
    names = [g[0] for g in config.active_groups] if config is not None else []
    labels = {}
    for key in keys:
        groups = (len(host[key][0]) - width) // len(TOKEN_GROUP_FIELDS)
        default = tuple(names[k] if k < len(names) else f"group{k + 1}" for k in range(groups))
        labels[key] = tuple(entries[key][2]) if len(entries[key]) > 2 else default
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
