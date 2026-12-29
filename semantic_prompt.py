"""String transport for video prompts. Only the consumer creates conditioning."""
from collections import OrderedDict
from dataclasses import replace
import hashlib
import json
import logging
import re
import threading
import unicodedata
import weakref

from . import krea2_semantic_expand as exp
from . import semantic_lm
from . import semantic_server


SCRIPT_CACHE_VERSION = "script-v5"
_SCRIPT_ANSWER_TOKENS = 31
_SCRIPT_CONTINUE_TOKENS = 0
_SCRIPT_HEAT = 0.8
_SCRIPT_GATE = 0.03
# The first words decide most of an insert, so they are drawn from a wider choice.
_SCRIPT_OPENING = ((2.0, 0.003), (2.0, 0.003))
_SCRIPT_ATTEMPTS = 3


class ScriptCache:
    """In-memory bounded LRU cache for contextual video script generations."""

    def __init__(self, max_entries: int = 512):
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self.max_entries = max_entries
        self._lock = threading.RLock()
        self._items: OrderedDict[str, list[dict]] = OrderedDict()
        self._scopes: dict[str, str] = {}
        self._finalizers: dict[str, weakref.finalize] = {}

    def _evict_scope(self, scope: str) -> None:
        with self._lock:
            for key in [k for k, sc in self._scopes.items() if sc == scope]:
                self._items.pop(key, None)
                self._scopes.pop(key, None)
            self._finalizers.pop(scope, None)

    def get(self, key: str):
        with self._lock:
            if key not in self._items:
                return None
            self._items.move_to_end(key)
            return [dict(item) for item in self._items[key]]

    def put(self, key: str, entries, *, cacheable: bool = True, scope: str | None = None, owner=None) -> None:
        if not cacheable:
            return
        copied = [dict(item) for item in entries]
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                self._items[key] = copied
            else:
                while len(self._items) >= self.max_entries:
                    evicted, _ = self._items.popitem(last=False)
                    self._scopes.pop(evicted, None)
                self._items[key] = copied
            if scope is not None:
                self._scopes[key] = scope
                if owner is not None and scope not in self._finalizers:
                    try:
                        self._finalizers[scope] = weakref.finalize(owner, self._evict_scope, scope)
                    except TypeError:
                        pass

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._scopes.clear()
            self._finalizers.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


_DEFAULT_SCRIPT_CACHE = ScriptCache(max_entries=512)
exp._CLEAR_HOOKS.append(_DEFAULT_SCRIPT_CACHE.clear)
_LAST_SCRIPT_META = threading.local()


# Single-bracket recognition uses structural exclusion rather than a keyword
# allowlist: legitimate H3 headers, indexed tags, positional <d>[Language] tags,
# escapes and non-lexical brackets stay untouched; every other single-line
# bracketed phrase containing letters is recognized as an expansion marker.
_TIME_TOKEN = r"\d+(?::\d{2}){0,2}(?:\.\d+)?(?:\s*(?:s|sec|secs|second|seconds))?"
_TIME_INTERVAL = re.compile(rf"{_TIME_TOKEN}\s*(?:[-–—]|\bto\b)\s*{_TIME_TOKEN}", re.I)
_TIMESTAMP = re.compile(
    r"(?:\d+(?::\d{2}){1,2}(?:\.\d+)?|\d+(?:\.\d+)?\s*(?:s|sec|secs|second|seconds))",
    re.I,
)
_TIMELINE_LINE_HEADER = re.compile(
    rf"(?:(?:chunk|clip)\s+\d+(?:\b|$)|{_TIME_TOKEN}\s*(?:[-–—]|\bto\b)\s*\d+)",
    re.I,
)
_INDEXED_HEADER = re.compile(r"(?:chunk|clip|shot|cut|scene|part|take|cam|camera)\s*#?\d+", re.I)
_REF_OR_SPEAKER_TAG = re.compile(
    r"(?:s|speaker|picture|pic|image|img|ref|reference|video|vid|audio|subject|sub|voice|char|character)\s*#?\d+",
    re.I,
)
_OPEN_D_TAG = re.compile(r"<d(?:\s+[^>]*)?>\s*$", re.I)
_CLOSE_D_TAG = re.compile(r"</d>", re.I)
_MARKDOWN_LINK_TARGET = re.compile(
    r"\((?:https?://|mailto:|#|/|\.{1,2}/|[^\s()]+\.(?:md|html?|png|jpe?g|webp|mp4)\b)",
    re.I,
)


def _json_string_list(text):
    """Return parsed items when ``text`` is a JSON array of strings (matching Continuum List mode)."""
    if not isinstance(text, str) or not text.lstrip().startswith("["):
        return None
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        return None
    return value


def _classify_single_bracket(inner, before, after):
    """Classify a single-line ``[inner]`` span as ``(decision, reason)`` using structural rules."""
    stripped = inner.strip()
    if not stripped:
        return "preserved", "empty_bracket"
    if _MARKDOWN_LINK_TARGET.match(after):
        return "preserved", "markdown_link"
    if _TIME_INTERVAL.fullmatch(stripped):
        return "preserved", "timeline_interval"
    if _TIMESTAMP.fullmatch(stripped):
        return "preserved", "timestamp"
    line_before = before.rsplit("\n", 1)[-1]
    if not line_before.strip() and _TIMELINE_LINE_HEADER.match(stripped):
        return "preserved", "timeline_header"
    if _INDEXED_HEADER.fullmatch(stripped):
        return "preserved", "indexed_header"
    if _REF_OR_SPEAKER_TAG.fullmatch(stripped):
        return "preserved", "reference_or_speaker_tag"
    if _OPEN_D_TAG.search(before):
        close_d = _CLOSE_D_TAG.search(after)
        tail = after[:close_d.start()] if close_d is not None else after.split("\n", 1)[0]
        if tail.strip():
            return "preserved", "language_tag"
    if not any(ch.isalpha() for ch in stripped):
        return "preserved", "non_lexical"
    return "recognized", "single_bracket"


def _scan_single_brackets(text):
    """Scan one prompt string, promoting semantic single brackets and recording every bracket span."""
    if "[" not in text:
        try:
            parsed = exp.parse_markers(text, on_malformed="error")
        except ValueError as exc:
            raise ValueError(f"Semantic marker parse failed: {str(exc).split(';')[0]}. Use [[phrase]].") from exc
        return text, parsed, []

    out = []
    brackets = []
    i = 0
    n = len(text)
    while i < n:
        if text.startswith(exp.ESC_OPEN, i):
            out.append(exp.ESC_OPEN)
            brackets.append({"raw": exp.ESC_OPEN, "start": i, "end": i + len(exp.ESC_OPEN),
                             "decision": "preserved", "reason": "escaped_double_bracket"})
            i += len(exp.ESC_OPEN)
            continue
        if text.startswith(exp.ESC_CLOSE, i):
            out.append(exp.ESC_CLOSE)
            brackets.append({"raw": exp.ESC_CLOSE, "start": i, "end": i + len(exp.ESC_CLOSE),
                             "decision": "preserved", "reason": "escaped_double_bracket"})
            i += len(exp.ESC_CLOSE)
            continue
        if text.startswith(exp.OPEN_MARK, i):
            depth = 1
            j = i + 2
            has_inner_open = False
            while j < n and depth > 0:
                if text.startswith(exp.OPEN_MARK, j):
                    has_inner_open = True
                    depth += 1
                    j += 2
                elif text.startswith(exp.CLOSE_MARK, j):
                    depth -= 1
                    j += 2
                else:
                    j += 1
            region_end = j if depth == 0 else n
            raw = text[i:region_end]
            if depth == 0 and not has_inner_open and raw[2:-2].strip():
                brackets.append({"raw": raw, "start": i, "end": region_end,
                                 "decision": "recognized", "reason": "double_bracket"})
            else:
                reason = "malformed_double_bracket"
                brackets.append({"raw": raw, "start": i, "end": region_end,
                                 "decision": "preserved", "reason": reason})
            out.append(raw)
            i = region_end
            continue
        if text.startswith(r"\[", i):
            j = i + 2
            end_esc = -1
            while j < n and text[j] != "\n":
                if text.startswith(r"\]", j):
                    end_esc = j + 2
                    break
                j += 1
            if end_esc != -1:
                raw = text[i:end_esc]
                out.append(raw)
                brackets.append({"raw": raw, "start": i, "end": end_esc,
                                 "decision": "preserved", "reason": "escaped_bracket"})
                i = end_esc
            else:
                out.append(r"\[")
                brackets.append({"raw": r"\[", "start": i, "end": i + 2,
                                 "decision": "preserved", "reason": "escaped_bracket"})
                i += 2
            continue
        if text[i] == "[":
            close_pos = text.find("]", i + 1)
            nl_pos = text.find("\n", i + 1)
            next_open = text.find("[", i + 1)
            if close_pos == -1 or (nl_pos != -1 and nl_pos < close_pos):
                out.append("[")
                brackets.append({"raw": "[", "start": i, "end": i + 1,
                                 "decision": "preserved", "reason": "unclosed_bracket"})
                i += 1
                continue
            if next_open != -1 and next_open < close_pos:
                depth = 1
                j = i + 1
                stop_for_double = False
                while j < n and text[j] != "\n" and depth > 0:
                    if text.startswith(exp.OPEN_MARK, j) or text.startswith(exp.ESC_OPEN, j):
                        stop_for_double = True
                        break
                    if text[j] == "[":
                        depth += 1
                    elif text[j] == "]":
                        depth -= 1
                    j += 1
                if not stop_for_double and depth == 0:
                    raw = text[i:j]
                    out.append(re.sub(r"(?<!\\)\]\]", r"\\]]", raw))
                    brackets.append({"raw": raw, "start": i, "end": j,
                                     "decision": "preserved", "reason": "nested_single_bracket"})
                    i = j
                    continue
                out.append("[")
                brackets.append({"raw": "[", "start": i, "end": i + 1,
                                 "decision": "preserved", "reason": "nested_single_bracket"})
                i += 1
                continue
            inner = text[i + 1:close_pos]
            raw = text[i:close_pos + 1]
            decision, reason = _classify_single_bracket(inner, text[:i], text[close_pos + 1:])
            brackets.append({"raw": raw, "start": i, "end": close_pos + 1,
                             "decision": decision, "reason": reason})
            if decision == "recognized":
                out.append(f"{exp.OPEN_MARK}{inner}{exp.CLOSE_MARK}")
            else:
                out.append(raw)
            i = close_pos + 1
            continue
        out.append(text[i])
        i += 1
    source = "".join(out)
    try:
        parsed = exp.parse_markers(source, on_malformed="error")
    except ValueError as exc:
        raise ValueError(f"Semantic marker parse failed: {str(exc).split(';')[0]}. Use [[phrase]].") from exc
    return source, parsed, brackets


def _raw_marker_spans(source):
    """Return ``(start, end, inner)`` spans in ``source`` matching ``exp.parse_markers`` exactly."""
    spans = []
    i = 0
    n = len(source)
    while i < n:
        if source.startswith(exp.ESC_OPEN, i):
            i += len(exp.ESC_OPEN)
            continue
        if source.startswith(exp.ESC_CLOSE, i):
            i += len(exp.ESC_CLOSE)
            continue
        if source.startswith(exp.OPEN_MARK, i):
            close_pos = source.find(exp.CLOSE_MARK, i + 2)
            nested_pos = source.find(exp.OPEN_MARK, i + 2)
            if close_pos == -1 or (nested_pos != -1 and nested_pos < close_pos):
                raise ValueError("Semantic marker parse failed: malformed marker. Use [[phrase]].")
            inner = source[i + 2:close_pos]
            if not inner.strip():
                raise ValueError("Semantic marker parse failed: empty marker. Use [[phrase]].")
            spans.append((i, close_pos + 2, inner))
            i = close_pos + 2
            continue
        i += 1
    return spans


def _prepare_single(text):
    source, parsed, _ = _scan_single_brackets(text)
    return source, parsed


def scan_brackets(text):
    """Single source of truth for marker recognition and bracket diagnostics."""
    items = _json_string_list(text)
    if items is not None:
        markers = []
        clean_parts = []
        warnings = []
        all_brackets = []
        for idx, item in enumerate(items):
            _, parsed, item_brackets = _scan_single_brackets(item)
            clean_parts.append(parsed.clean_text)
            warnings.extend(parsed.warnings)
            for b in item_brackets:
                all_brackets.append({"item_index": idx, **b})
            for m in parsed.markers:
                markers.append(replace(m, index=len(markers)))
        combined = exp.MarkerParseResult(
            clean_text=json.dumps(clean_parts, ensure_ascii=False),
            markers=tuple(markers),
            warnings=tuple(warnings),
            boundary_map=(),
        )
        return text, combined, all_brackets
    return _scan_single_brackets(text)


def prepare(text):
    source, parsed, _ = scan_brackets(text)
    return source, parsed


def receipt(text, result, status, cfg, details):
    def digest(value):
        return hashlib.sha256(value.encode("utf-8")).hexdigest()

    meta = dict(status=status, semantic_seed=cfg.semantic_seed, pool_mode=cfg.pool_mode,
                input_sha256=digest(text), output_sha256=digest(result), **details)
    preserved = sum(1 for b in meta.get("brackets", ()) if b.get("decision") == "preserved")
    logging.info("Semantic Prompt status=%s seed=%s input=%s output=%s preserved_brackets=%d", status,
                 cfg.semantic_seed, meta["input_sha256"], meta["output_sha256"], preserved)
    return result, json.dumps(meta, indent=2, ensure_ascii=False)


def _resolve_single(clip, text, cfg, system_prompt=""):
    source, parsed, brackets = _scan_single_brackets(text)
    if not parsed.markers:
        return parsed.clean_text, "no_markers", dict(
            enabled=True, bypassed_reason="no_markers", brackets=brackets
        )
    scene = parsed.clean_text
    if isinstance(clip, semantic_server.Server):
        resolver = semantic_server.ServerResolver(clip)
    else:
        resolver = semantic_lm.open_resolver(clip)
    resolver.system_prompt = system_prompt.strip()
    resolver.refuse_control_text(scene)
    resolver.refuse_control_text(resolver.system_prompt)
    kinds = [intent(m.phrase, scene[:m.start]) for m in parsed.markers]
    categories = [m for m, k in zip(parsed.markers, kinds) if k == "category"]
    jobs = [(m, k) for m, k in zip(parsed.markers, kinds) if k != "category"]
    details = dict(enabled=True, markers=len(kinds), cache_hits=0, summary=[], kinds=kinds, brackets=brackets)
    summary_items = []
    changes = []
    problems = []

    def warn(message):
        problems.append(message)
        logging.warning("Semantic Prompt: %s", message)

    if categories and isinstance(clip, semantic_server.Server):
        report = resolver.resolve_names(scene, categories, cfg)
    elif categories:
        # Keep the original marker grammar for the name resolver. Hide only script delimiters.
        name_source = source
        if jobs:
            raw_spans = _raw_marker_spans(source)
            if len(raw_spans) != len(kinds):
                raise ValueError("Semantic marker span mismatch while isolating script markers.")
            parts = []
            cursor = 0
            for (raw_start, raw_end, inner), kind in zip(raw_spans, kinds, strict=True):
                if kind != "category":
                    parts.append(source[cursor:raw_start])
                    parts.append(inner)
                    cursor = raw_end
            parts.append(source[cursor:])
            name_source = "".join(parts)
        repeat = len({exp._norm_words(m.phrase) for m in categories}) != len(categories)
        _, _, report = exp.resolve_and_tokenize(clip, name_source,
                                                replace(cfg, reject_duplicates=cfg.reject_duplicates or repeat),
                                                resolver=resolver)
        if report.bypassed_reason:
            raise ValueError(f"Semantic resolution blocked: {report.bypassed_reason}")
    if categories:
        # A phrase for which the model has no name stays as written. Other failures stop the run.
        nameless = [e.falls_back and any(x["result"] == "no_answer" for x in e.attempt_log) for e in report.entries]
        if len(report.entries) != len(categories) or any(
                e.falls_back and not skip for e, skip in zip(report.entries, nameless)):
            raise ValueError("Semantic candidate generation failed after recovery. No prompt sent.")
        used = {}
        for m, e, skip in zip(categories, report.entries, nameless):
            if skip:
                warn(f"marker {m.index} ('{m.phrase}'): the resolver has no name for it; the phrase stays as written")
                summary_items.append((m.index, f"{m.phrase} → (unchanged)"))
                continue
            names = used.setdefault(exp._norm_words(m.phrase), set())
            key = exp._norm_words(e.answer)
            if not key or re.search(r'[\[\]<>\r\n]', e.answer):
                raise ValueError(f"Semantic candidate failed syntax checks at marker {m.index}.")
            if key in names:
                warn(f"marker {m.index} ('{m.phrase}'): no other name after all retries; '{e.answer}' repeats")
            names.add(key)
            tail = "" if scene[m.end:m.end + 1] in exp.STOP_PUNCT else ","
            changes.append((m.end, m.end, ", " + e.answer + tail))
            summary_items.append((m.index, f"{m.phrase} → {e.answer}"))
        details.update(cache_hits=report.cache_hits, resolver=report.to_dict())
    if jobs:
        _LAST_SCRIPT_META.info = None
        entries, hit = generate(resolver, scene, jobs, cfg)
        details.update(script=entries, script_cache_hit=hit)
        meta_info = getattr(_LAST_SCRIPT_META, "info", None)
        if meta_info is not None:
            details.update(script_cache_version=meta_info[0], script_cache_key=meta_info[1])
        details["cache_hits"] += len(jobs) if hit else 0
        for (m, _), e in zip(jobs, entries, strict=True):
            if e.get("repeated"):
                warn(f"marker {m.index} ('{m.phrase}'): no other insert after all retries; '{e['answer']}' repeats")
            changes.append((m.start, m.end, e["answer"]))
            summary_items.append((m.index, f'{m.phrase} → {e["answer"]}'))
    details["resolver_model"] = resolver.describe(scene)
    if resolver.system_prompt:
        details["system_prompt"] = resolver.system_prompt
    details["warnings"] = problems
    details["summary"] = [line for _, line in sorted(summary_items)]
    expanded = scene
    for start, end, value in sorted(changes, reverse=True):
        expanded = expanded[:start] + value + expanded[end:]
    return expanded, "expanded", details


def resolve(clip, text, cfg, system_prompt=""):
    if not cfg.enabled:
        return receipt(text, text, "disabled", cfg, dict(enabled=False, bypassed_reason="disabled"))
    items = _json_string_list(text)
    if items is not None:
        resolved_items = []
        item_details = []
        all_kinds = []
        all_summary = []
        all_brackets = []
        total_markers = 0
        total_hits = 0
        any_expanded = False
        any_changed = False
        for idx, item in enumerate(items):
            out_item, status_i, det_i = _resolve_single(clip, item, cfg, system_prompt)
            resolved_items.append(out_item)
            any_expanded |= status_i == "expanded"
            any_changed |= out_item != item
            total_markers += int(det_i.get("markers", 0))
            total_hits += int(det_i.get("cache_hits", 0))
            all_kinds.extend(det_i.get("kinds", ()))
            all_summary.extend(det_i.get("summary", ()))
            for b in det_i.get("brackets", ()):
                all_brackets.append({"item_index": idx, **b})
            item_details.append(dict(index=idx, status=status_i, **det_i))
        result = json.dumps(resolved_items, ensure_ascii=False) if any_changed else text
        status = "expanded" if any_expanded else "no_markers"
        details = dict(
            enabled=True,
            format="json_list",
            items=item_details,
            markers=total_markers,
            cache_hits=total_hits,
            kinds=all_kinds,
            summary=all_summary,
            brackets=all_brackets,
            **({} if any_expanded else {"bypassed_reason": "no_markers"}),
        )
        return receipt(text, result, status, cfg, details)
    expanded, status, details = _resolve_single(clip, text, cfg, system_prompt)
    return receipt(text, expanded, status, cfg, details)


_SYSTEM = ("You write short, concrete video script inserts. Answer with only the missing "
           "words, one line, in the scene language. No labels, brackets, timestamps or explanations.")
_TASK = {
    "dialogue": "Write only the actual spoken words, one short sentence of 5 to 10 words. No speaker label.",
    "yoga": "Name one yoga pose in English only, e.g. Mountain Pose. Use a different pose each time. No Sanskrit.",
    "camera": "Describe one smooth camera move in 4 to 8 words. Do not add locations or objects.",
    "action": "Write one concrete visible movement or expression in 4 to 10 words. Match the grammar.",
}


_DIALOGUE_TAG = re.compile(r"<d>(?:\s*\[[^\[\]\n]+\])?\s*$", re.I)


def intent(phrase, left):
    p = phrase.casefold()
    if re.search(r"\b(dialogues?|spoken lines?|reply|replies|responses?|what .+ says)\b", p):
        return "dialogue"
    if _DIALOGUE_TAG.search(left.rstrip('"\u201c')):
        return "dialogue"
    if re.search(r"\byoga (action|move|movement|pose|posture)s?\b", p):
        return "yoga"
    if re.search(r"\bcamera (movement|move|motion|pan)s?\b", p):
        return "camera"
    if re.search(r"\b(actions?(?! (?:figure|camera|movie|film|hero))|gestures?|reactions?|expressions?|movements?|poses|postures|body language|descriptions?)\b", p):
        return "action"
    if re.search(r"\b(says|asks|replies|whispers|shouts)[:,]?\s*[\"“]?$", left, re.I):
        return "dialogue"
    return "category"


def _plain(value):
    return "".join(c for c in unicodedata.normalize("NFKD", value.casefold())
                   if not unicodedata.combining(c))


def _meaning(kind, text):
    if kind == "yoga":
        text = re.sub(r"\b(?:yoga|pose|posture|facing)\b", "", _plain(text))
        text = re.sub(r"\b(?:down|up)ward\b", lambda m: m[0][:-4], text)
        text = re.sub(r"\b(i{1,3}|one|two|three)\b",
                      lambda m: {"one": "1", "two": "2", "three": "3"}.get(m[0], str(len(m[0]))), text)
    return exp._norm_words(text)


def clean_answer(kind, raw, left, right):
    value = raw.strip()
    # The model can copy the subject and verb before the blank.
    lead = re.split(r"[.?!\n\]]", left)[-1].strip()
    if lead and value.casefold().startswith(lead.casefold() + " "):
        value = value[len(lead):].strip()
    value = value.replace("*", "").strip().strip('"“”').strip()  # "*": Markdown emphasis
    if (not value or raw == exp.UNFINISHED or re.search(r'[\r\n<>\[\]{}|\ufffd]', value)
            or not any(c.isalpha() for c in value) or value.endswith((':', ','))):
        return None
    if kind == "dialogue":
        if ':' in value or '"' in value or (value.isascii() and len(value.split()) < 2):
            return None
        open_q = left.endswith(('"', '“'))
        close_q = right.startswith(('"', '”'))
        if open_q and close_q:
            return value
        if not open_q and not close_q and _DIALOGUE_TAG.search(left):
            return value
        if right.startswith(('.', '?', '!')):
            value = value.rstrip('.?!')
        if open_q:
            return value + ('”' if left.endswith('“') else '"')
        if close_q:
            return ('“' if right.startswith('”') else '"') + value
        return '"' + value + '"'
    if kind == "yoga" and not _meaning(kind, value):
        return None
    if kind == "yoga" and re.search(r"asana\b|[()/]|\bor\b", _plain(value)):
        return None
    return value.rstrip(".") if right.startswith((".", ",", ";")) or kind == "yoga" else value


def request(scene, marker, kind, history, rejected, focus=None):
    """The user turn that asks for one insert."""
    left, right = scene[:marker.start], scene[marker.end:]
    if focus is not None:
        previous, movement = focus
        left = scene[:previous.start] + movement + scene[previous.end:marker.start]
    context = left[-320:] + "___" + right[:160]
    prior = ""
    if history:
        prior = ("\nPrevious lines in order. Continue the conversation: " if kind == "dialogue" else
                 "\nPrevious movements in order. Continue from the last position. Avoid repeats or aliases: ")
        prior += " / ".join(history[-8:])
    if focus is not None:
        prior += "\nFrame the immediately preceding movement. Keep the same subject."
    if rejected:
        prior += "\nDo not repeat: " + " / ".join(rejected)
    return (f"Scene: {context}\nFill ___ with {marker.phrase}. " + _TASK[kind] + prior)


# First letters that leave the model enough natural words. Confident models give nearly the same insert for every seed
# at any useful sampling heat. A first letter from the seed changes the insert without a say in its content.
_LETTERS = {"dialogue": "abcdfghiklmnoprstwy", "yoga": "bcdefghlmprstw", "camera": "cdfgmprstz", "action": "bcfghklmnprstw"}
_OTHER_SCRIPTS = re.compile(
    r"<d>\s*\[\s*(?:chinese|mandarin|cantonese|japanese|korean|russian|ukrainian|bulgarian|serbian|greek|arabic|persian|farsi|"
    r"urdu|hebrew|hindi|bengali|marathi|tamil|telugu|thai|armenian|georgian)\b[^\]]*\]\s*[\"“]?$", re.I)


def _latin(text):
    letters = [c for c in text if c.isalpha()]
    return sum("LATIN" in unicodedata.name(c, "") for c in letters) * 2 >= len(letters)


def first_letter(kind, left, seed, position):
    """The first letter that the seed gives to insert ``position``, or ``""`` where the insert has no Latin letters.

    The positions of one prompt walk through a shuffled alphabet, so that neighbours differ.
    """
    if kind != "yoga" and not _latin(left[-320:]) or kind == "dialogue" and _OTHER_SCRIPTS.search(left):
        return ""
    letters = sorted(_LETTERS[kind], key=lambda c: hashlib.sha256(f"{seed}|{c}".encode()).digest())
    return letters[position % len(letters)]


def generate(resolver, scene, jobs, cfg):
    """Batch independent requests. Keep dependencies local to a conversation or movement."""
    head, tail = resolver.frame(_SYSTEM)
    identity = resolver.identity(head, tail)
    device = str(resolver.device)
    group = [(m.index, m.start, m.end, kind) for m, kind in jobs]
    slots = [exp.marker_slot(cfg.semantic_seed, cfg.pool_mode, cfg.pool_size, m.index, len(jobs))
             for m, _ in jobs]
    seed = cfg.semantic_seed
    if cfg.pool_mode == "fixed_8" or (cfg.pool_mode == "anchored" and seed < cfg.pool_size):
        seed = 0
    elif cfg.pool_mode == "independent_blocks":
        seed //= cfg.pool_size
    key = exp._sha256_json((
        SCRIPT_CACHE_VERSION,
        exp.ALGO_VERSION,
        identity.memory_fields(),
        device,
        scene,
        group,
        seed,
        slots,
        cfg.pool_size,
        cfg.draw_seed,
        cfg.pool_mode,
        _TASK,
        _SCRIPT_ANSWER_TOKENS,
        _SCRIPT_CONTINUE_TOKENS,
        _SCRIPT_HEAT,
        _SCRIPT_GATE,
        _SCRIPT_OPENING,
        _LETTERS,
    ))
    _LAST_SCRIPT_META.info = (SCRIPT_CACHE_VERSION, key[:16])
    cache = _DEFAULT_SCRIPT_CACHE
    if identity.in_memory_cacheable:
        cached = cache.get(key)
        if cached is not None:
            return cached, True
    write = resolver.script_writer(head, tail, identity, scene)
    chains, levels, focus = {}, {}, {}
    for i, (m, kind) in enumerate(jobs):
        label = (kind, "" if kind in ("dialogue", "yoga") else exp._norm_words(m.phrase))
        earlier = chains.setdefault(label, [])
        level = levels[earlier[-1]] + 1 if earlier else 0
        # A camera cue immediately after an action should frame that actual motion.
        if i and kind == "camera" and jobs[i - 1][1] in ("action", "yoga"):
            gap = scene[jobs[i - 1][0].end:m.start]
            if not gap.strip(" .,!?:;\t\n"):
                focus[i] = i - 1
                level = max(level, levels[i - 1] + 1)
        levels[i] = level
        earlier.append(i)
    done = {}
    for wave in range(max(levels.values()) + 1):
        ready = {i: [done[j]["answer"] for j in chain if j < i]
                 for chain in chains.values() for i in chain if levels[i] == wave}
        rejected = {i: [] for i in ready}
        repeats = {}
        for attempt in range(_SCRIPT_ATTEMPTS):
            pending = [i for i in ready if i not in done]
            if not pending:
                break
            for offset in range(0, len(pending), exp.ROW_WIDTH):
                exp._check_interrupt()
                part = pending[offset:offset + exp.ROW_WIDTH]
                rows = []
                for i in part:
                    m, kind = jobs[i]
                    motion = None
                    if i in focus:
                        j = focus[i]
                        motion = jobs[j][0], done[j]["answer"]
                    q = request(scene, m, kind, ready[i], rejected[i], motion)
                    # The last attempt is free, for scenes in which no word with such a letter fits.
                    letter = "" if attempt + 1 == _SCRIPT_ATTEMPTS else first_letter(
                        kind, scene[:m.start], (cfg.draw_seed, seed, tuple(slots)), i + attempt * len(jobs))
                    if letter:
                        q += f"\nStart with a word that begins with the letter {letter.upper() if kind in ('dialogue', 'yoga') else letter}."
                    sample = exp.single_draw_seed(exp.single_draw_seed(cfg.draw_seed, seed), m.index)
                    rows.append((q, m.phrase, slots[i],
                                 exp.retry_draw_seed(sample, attempt) if attempt else sample))
                settings = replace(
                    cfg,
                    answer_tokens=_SCRIPT_ANSWER_TOKENS,
                    continue_tokens=_SCRIPT_CONTINUE_TOKENS,
                    heat=_SCRIPT_HEAT,
                    gate=_SCRIPT_GATE,
                    opening=_SCRIPT_OPENING,
                )
                answers = write(rows, settings)
                for i, item in zip(part, answers, strict=True):
                    m, kind = jobs[i]
                    value = clean_answer(kind, item["text"], scene[:m.start], scene[m.end:])
                    if not value or _meaning(kind, value) in {_meaning(kind, s) for s in ready[i] + [m.phrase]}:
                        if value:
                            rejected[i].append(value)
                            if _meaning(kind, value) != _meaning(kind, m.phrase):
                                repeats[i] = value
                        elif kind == "yoga" and re.fullmatch(r"[\w -]{1,60}", item["text"]):
                            rejected[i].append(item["text"])
                        continue
                    done[i] = dict(index=m.index, kind=kind, phrase=m.phrase, answer=value, attempts=attempt + 1)
        for i, value in repeats.items():
            # A valid insert that repeats an earlier one is better than a stopped run.
            if i not in done:
                m, kind = jobs[i]
                done[i] = dict(index=m.index, kind=kind, phrase=m.phrase, answer=value, attempts=3, repeated=True)
        if any(i not in done for i in ready):
            raise ValueError(f"Semantic candidate generation failed for markers "
                             f"{[jobs[i][0].index for i in ready if i not in done]} after three attempts.")
    result = [done[i] for i in range(len(jobs))]
    cache.put(key, result, cacheable=identity.in_memory_cacheable,
              scope=identity.model_scope, owner=getattr(resolver.clip, "cond_stage_model", None))
    return result, False
