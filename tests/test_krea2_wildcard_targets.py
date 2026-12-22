"""Wildcard target groups: occurrence-exact resolution from a wildcard expansion record (no ComfyUI).

The expansion record (format ``wildcard_provenance`` v1) is produced by the wildcard processor that
produced the prompt; these tests build records directly (the provider-neutral contract) and, when the
Impact Pack checkout is available (``IMPACT_PACK_DIR`` or a sibling ``ComfyUI-Impact-Pack``), with the
real Impact wildcard engine.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import re
import sys
import types

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _krea2_fake_tokenizer import FakeKrea2Tokenizer  # noqa: E402

ROOT = HERE.parent
_spec = importlib.util.spec_from_file_location("slrd_krea2_semantic_nag", ROOT / "krea2_nag.py")
if _spec.name in sys.modules:
    sem = sys.modules[_spec.name].semantic
else:
    _nag = importlib.util.module_from_spec(_spec)
    sys.modules[_spec.name] = _nag
    _spec.loader.exec_module(_nag)
    sem = _nag.semantic

TOK = FakeKrea2Tokenizer()


@pytest.mark.parametrize("fault", ["wrong_route", "missing", "unknown", "short", "reordered", "stale"])
def test_invalid_qwen_lookup_fails_closed(fault):
    tok = FakeKrea2Tokenizer()
    text = "red hair"
    tokens = tok.tokenize_with_weights(text)
    lookup = tok.untokenize
    if fault == "wrong_route":
        tok.clip = "qwen3vl_8b"
    elif fault == "missing":
        tok.untokenize = None
    elif fault == "unknown":
        del tok.qwen3vl_4b.tokenizer.pieces[872]
    elif fault == "short":
        tok.untokenize = lambda pairs: lookup(pairs)[:-1]
    elif fault == "reordered":
        tok.untokenize = lambda pairs: lookup(pairs)[::-1]
    else:
        tok.qwen3vl_4b.tokenizer.pieces[872] = "other"
    with pytest.raises(sem.SemanticUnsupported):
        sem.resolve(tok, tokens, text, sem.parse_targets("hair: red hair"))
    if fault in ("wrong_route", "missing"):
        with pytest.raises(sem.SemanticUnsupported):
            sem.empty_metadata(tok, tokens, text)


def record(text, expansions, untraceable=(), source="template", seed=7):
    """A v1 expansion record of ``text``: expansions = [(token, start, end, parent id or None), ...]."""
    return json.dumps({
        "format": "wildcard_provenance", "version": 1, "provider": "test",
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "text_length": len(text),
        "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(), "seed": seed,
        "expansions": [{"id": k, "parent": p, "token": t, "key": t.strip("_"), "start": a, "end": b,
                        "text": text[a:b]} for k, (t, a, b, p) in enumerate(expansions)],
        "untraceable": [{"token": t, "reason": r} for t, r in untraceable]})


def span(text, piece, nth=0):
    start = -1
    for _ in range(nth + 1):
        start = text.index(piece, start + 1)
    return start, start + len(piece)


def encode(text, targets, provenance, inline=False, **kw):
    """The resolution path of encode_semantic (parse, verify, map, resolve)."""
    groups = sem.parse_targets(targets)
    wildcards = None if provenance is None else sem.parse_wildcard_provenance(provenance, text)
    parsed, mapping = (None, None)
    if inline or wildcards is not None:
        parsed, mapping = sem.wildcard_mapping(text, wildcards, inline, reserved=[g.name for g in groups])
    if parsed is not None:
        text = parsed.clean
        if not parsed.annotations:
            parsed = None
    return sem.resolve(TOK, TOK.tokenize_with_weights(text), text, groups, inline=parsed,
                       wildcards=wildcards, mapping=mapping, **kw)


def spans_of(meta, name):
    return [(o.start, o.end) for o in meta.group(name).occurrences]


# ---------------------------------------------------------------------------
# Occurrence-exact selection
# ---------------------------------------------------------------------------
def test_expansion_selects_its_own_occurrence_not_identical_literal_text():
    # The literal "standing" (written by the user) equals the expansion's text; only the expansion is selected.
    text = "standing guard, a woman standing, soft light"
    rec = record(text, [("__positions__", *span(text, "standing", 1), None)])
    meta = encode(text, "action: __positions__", rec)
    assert spans_of(meta, "action") == [span(text, "standing", 1)]
    assert meta.group("action").occurrences[0].wildcard[0] == "__positions__"
    assert meta.wildcards is not None and meta.describe()["wildcard_provenance"]["expansions"][0]["text"] == "standing"


def test_repeated_references_and_occurrence_policy():
    text = "sitting on a bench, then kneeling, later sitting again"
    rec = record(text, [("__positions__", *span(text, "sitting on a bench"), None),
                        ("__positions__", *span(text, "kneeling"), None),
                        ("__Positions__", *span(text, "sitting again"), None)])
    assert spans_of(encode(text, "action: __positions__", rec), "action") == [
        span(text, "sitting on a bench"), span(text, "kneeling"), span(text, "sitting again")]
    assert spans_of(encode(text, "action: __positions__", rec, occurrences="first"), "action") == [
        span(text, "sitting on a bench")]


def test_multiple_groups_and_mixed_literal_and_wildcard_phrases():
    text = "relaxed posture, waving, sitting sideways, warm light"
    rec = record(text, [("__gestures__", *span(text, "waving"), None),
                        ("__positions__", *span(text, "sitting sideways"), None)])
    meta = encode(text, "action: __positions__ | __gestures__ | relaxed posture\nlight: warm light", rec)
    assert spans_of(meta, "action") == [span(text, "relaxed posture"), span(text, "waving"),
                                        span(text, "sitting sideways")]
    assert [o.wildcard is None for o in meta.group("action").occurrences] == [True, False, False]
    assert spans_of(meta, "light") == [span(text, "warm light")]
    # A literal phrase that equals an expansion's span is reported with that expansion.
    meta = encode(text, "action: waving", rec)
    assert meta.group("action").occurrences[0].wildcard[0] == "__gestures__"


@pytest.mark.parametrize("value", [
    "kneeling, one knee: down | head up",       # commas, colons, pipes
    "posing \\(one knee\\) — café",              # escaped parentheses, Unicode
    "坐着 en el café",                           # non-Latin scripts
    "sitting (cross-legged)",                   # literal parentheses (weights are disabled for Krea 2)
])
def test_expansion_text_is_data(value):
    text = f"a woman {value}, film grain"
    rec = record(text, [("__positions__", *span(text, value), None)])
    meta = encode(text, "action: __positions__\ngrain: film grain", rec)
    tokenized = sem._nfc(sem._escape_roundtrip(text))
    (start, end), = spans_of(meta, "action")
    assert tokenized[start:end] == sem._nfc(sem._escape_roundtrip(value))
    assert "".join(meta.group("action").pieces).strip() == tokenized[start:end]


def test_nested_expansions_preserve_shared_group_memberships():
    text = "a woman wearing black boots while sitting, park"
    outer = span(text, "wearing black boots while sitting")
    rec = record(text, [("__outer__", *outer, None), ("__colors__", *span(text, "black"), 0),
                        ("__positions__", *span(text, "sitting"), 0)])
    assert spans_of(encode(text, "c: __colors__", rec), "c") == [span(text, "black")]
    assert spans_of(encode(text, "o: __outer__", rec), "o") == [outer]
    # Parent and child retain their independent occurrence sets, including shared rows.
    both = encode(text, "o: __outer__\nc: __colors__", rec)
    assert set(both.group("c").rows) < set(both.group("o").rows)
    assert spans_of(both, "o") == [outer]
    assert spans_of(both, "c") == [span(text, "black")]
    literal = encode(text, "o: __outer__\nc: black", rec)
    assert literal.group("c").rows == both.group("c").rows
    edited, edits = sem.counterfactual_text(text, both, "replace", "outdoors")
    assert edited == "a woman outdoors, park" and len(edits) == 1
    # Siblings inside one parent are disjoint.
    meta = encode(text, "c: __colors__\np: __positions__", rec)
    assert spans_of(meta, "p") == [span(text, "sitting")]


def test_namespaced_references_normalize_like_the_processor():
    text = "a rainy street, dusk"
    rec = record(text, [("__scene/outdoor__", *span(text, "a rainy street"), None)])
    assert spans_of(encode(text, "s: __Scene\\Outdoor__", rec), "s") == [span(text, "a rainy street")]
    assert sem.wildcard_key("__my wildcard__") is None          # not a reference (no spaces in names)
    assert sem.wildcard_key("__a__ __b__") is None and sem.wildcard_key("a __b__") is None


def test_whitespace_around_an_expansion_is_not_selected():
    text = "a woman  sitting , soft"
    rec = record(text, [("__positions__", text.index("  sitting ") + 1, text.index(" ,") + 1, None)])
    (start, end), = spans_of(encode(text, "a: __positions__", rec), "a")
    assert text[start:end] == "sitting"


# ---------------------------------------------------------------------------
# Inline weights on wildcard references
# ---------------------------------------------------------------------------
def test_inline_weight_on_an_expansion_and_its_syntax_characters():
    # (__positions__:3@action) in the template; the processor wrote the expansion in its place.
    value = "kneeling (one knee): head up"
    text = f"portrait, ({value}:3@action), (soft light:-1)"
    rec = record(text, [("__positions__", *span(text, value), None)])
    meta = encode(text, "", rec, inline=True)
    clean = f"portrait, {value}, soft light"
    assert meta.prompt == clean
    group = meta.group("action")
    assert group.gain == 3.0 and spans_of(meta, "action") == [span(clean, value)]
    assert group.occurrences[0].wildcard[0] == "__positions__"
    assert meta.group("soft_light").gain == 0.5 and meta.group("soft_light").request == ("strength", -1.0)
    # Without the record the expansion's own parenthesis is syntax: the prompt is rejected, not misparsed.
    with pytest.raises(sem.SemanticUnsupported, match="nested parentheses"):
        encode(text, "", None, inline=True)


def test_explicit_wildcard_target_with_inline_weights_on():
    text = "(red hair:2), sitting: on the floor"
    rec = record(text, [("__positions__", *span(text, "sitting: on the floor"), None)])
    meta = encode(text, "action: __positions__", rec, inline=True)
    clean = "red hair, sitting: on the floor"
    assert meta.prompt == clean and spans_of(meta, "action") == [span(clean, "sitting: on the floor")]


def test_inline_syntax_inside_an_expansion_is_literal_text():
    # The expansion itself reads "(sitting:2)": data, never an annotation.
    text = "(sitting:2) now, (red hair:2)"
    rec = record(text, [("__positions__", *span(text, "(sitting:2)"), None)])
    meta = encode(text, "a: __positions__", rec, inline=True)
    assert meta.prompt == "(sitting:2) now, red hair"
    assert spans_of(meta, "a") == [span(meta.prompt, "(sitting:2)")] and meta.group("red_hair").gain == 2.0


def test_expansion_boundary_inside_an_escape_is_rejected():
    text = "x \\(y\\) z"
    rec = record(text, [("__w__", 0, text.index("("), None)])    # ends between the backslash and "("
    with pytest.raises(sem.SemanticUnsupported, match="escape"):
        encode(text, "a: __w__", rec)


# ---------------------------------------------------------------------------
# Provenance verification
# ---------------------------------------------------------------------------
def test_wildcard_reference_without_provenance_is_an_actionable_error():
    with pytest.raises(sem.SemanticUnsupported, match="connect the wildcard_provenance output"):
        encode("a woman sitting", "action: __positions__", None)


def test_stale_foreign_and_corrupt_records_are_rejected():
    text = "a woman sitting, red hair"
    rec = record(text, [("__positions__", *span(text, "sitting"), None)])
    # Another expansion of the same template (stale record of the previous queue item).
    with pytest.raises(sem.SemanticUnsupported, match="another text"):
        encode("a woman kneeling, red hair", "a: __positions__", rec)
    # The processed text edited between processor and encoder.
    with pytest.raises(sem.SemanticUnsupported, match="another text"):
        encode(text + " ", "a: __positions__", rec)
    data = json.loads(rec)
    for change, match in ((("format", "x"), "expansion record"), (("version", 2), "version"),
                          (("text_length", 3), "another text")):
        bad = dict(data, **{change[0]: change[1]})
        with pytest.raises(sem.SemanticUnsupported, match=match):
            encode(text, "a: __positions__", json.dumps(bad))
    bad = json.loads(rec)
    bad["expansions"][0]["end"] += 1
    with pytest.raises(sem.SemanticUnsupported, match="does not hold"):
        encode(text, "a: __positions__", json.dumps(bad))
    bad = json.loads(rec)
    bad["expansions"].append(dict(bad["expansions"][0]))
    with pytest.raises(sem.SemanticUnsupported, match="duplicate"):
        encode(text, "a: __positions__", json.dumps(bad))
    for junk in ("", "not json", "[]"):
        with pytest.raises(sem.SemanticUnsupported):
            encode(text, "a: __positions__", junk)


def test_missing_and_untraceable_expansions():
    text = "a woman sitting"
    rec = record(text, [("__positions__", *span(text, "sitting"), None)])
    with pytest.raises(sem.SemanticUnsupported, match="has no expansion"):
        encode(text, "g: __gestures__", rec)
    lost = record(text, [], untraceable=[("__gestures__", "inside a removed comment")])
    with pytest.raises(sem.SemanticUnsupported, match="cannot be located"):
        encode(text, "g: __gestures__", lost)


def test_expansion_sharing_a_token_with_neighboring_text_is_rejected():
    text = "a woman sittingly"
    rec = record(text, [("__positions__", *span(text, "sitting"), None)])
    with pytest.raises(sem.SemanticUnsupported, match="shares the token"):
        encode(text, "a: __positions__", rec)


@pytest.fixture
def merged_punctuation(monkeypatch):
    # Force exactly the punctuation merge observed in byte-level BPE. Do not
    # modify the common fake tokenizer for unrelated tests.
    import _krea2_fake_tokenizer as fake
    monkeypatch.setattr(fake, "_PIECE", re.compile(
        r"\.,|,\.|。！|\._|\.€|" + fake._PIECE.pattern))


@pytest.mark.parametrize("value, text", [
    ("quiet garden.", "quiet garden., morning light"),
    (",quiet garden", ".,quiet garden"),
    ("quiet garden。", "quiet garden。！ morning light"),
])
def test_shared_punctuation_is_omitted_without_changing_text(merged_punctuation, value, text):
    meta = encode(text, "scene: __scene__", record(text, [("__scene__", *span(text, value), None)]))
    group = meta.group("scene")
    occurrence, = group.occurrences
    assert meta.prompt == text
    assert spans_of(meta, "scene") == [span(text, value)]
    assert "".join(group.pieces).strip() == "quiet garden"
    omitted, = occurrence.omitted_shared_punctuation_rows
    assert omitted not in group.rows
    assert occurrence.describe()["omitted_shared_punctuation_rows"] == [omitted]


def test_shared_punctuation_between_groups_has_no_owner(merged_punctuation):
    text = "quiet garden.,morning light"
    rec = record(text, [("__scene__", *span(text, "quiet garden."), None),
                        ("__light__", *span(text, ",morning light"), None)])
    meta = encode(text, "scene: __scene__\nlight: __light__", rec)
    scene, light = meta.group("scene"), meta.group("light")
    assert set(scene.rows).isdisjoint(light.rows)
    assert scene.occurrences[0].omitted_shared_punctuation_rows == light.occurrences[0].omitted_shared_punctuation_rows
    assert set(scene.occurrences[0].omitted_shared_punctuation_rows).isdisjoint(scene.rows + light.rows)


def test_fully_owned_punctuation_still_guided(merged_punctuation):
    text = "quiet garden., morning light"
    value = "quiet garden.,"
    meta = encode(text, "scene: __scene__", record(text, [("__scene__", *span(text, value), None)]))
    group = meta.group("scene")
    assert "".join(group.pieces).strip() == value
    assert not group.occurrences[0].omitted_shared_punctuation_rows


def test_inline_and_literal_boundary_policy(merged_punctuation):
    text = "(quiet garden.:2@scene), morning light"
    value = "quiet garden."
    rec = record(text, [("__scene__", *span(text, value), None)])
    weighted = encode(text, "", rec, inline=True)
    literal = encode(weighted.prompt, "scene: quiet garden.", None)
    assert weighted.group("scene").rows == literal.group("scene").rows
    assert weighted.group("scene").occurrences[0].omitted_shared_punctuation_rows
    assert weighted.prompt == "quiet garden., morning light"


@pytest.mark.parametrize("text", ["quiet garden._", "quiet garden.€"])
def test_shared_connector_or_symbol_is_not_omitted(merged_punctuation, text):
    with pytest.raises(sem.SemanticUnsupported, match="shares the token"):
        encode(text, "scene: __scene__", record(text, [("__scene__", *span(text, "quiet garden."), None)]))


def test_punctuation_only_partial_target_cannot_be_silently_empty(merged_punctuation):
    text = "quiet garden., morning light"
    with pytest.raises(sem.SemanticUnsupported, match="no independently selectable token"):
        encode(text, "scene: __scene__", record(text, [("__scene__", *span(text, "."), None)]))


def test_resolution_is_a_pure_function_of_text_and_record():
    # Two queue items, same template, different expansions: each record resolves only its own prompt.
    a, b = "a woman sitting, park", "a woman kneeling down, park"
    rec_a = record(a, [("__positions__", *span(a, "sitting"), None)])
    rec_b = record(b, [("__positions__", *span(b, "kneeling down"), None)])
    first = encode(a, "x: __positions__", rec_a)
    assert spans_of(encode(b, "x: __positions__", rec_b), "x") == [span(b, "kneeling down")]
    again = encode(a, "x: __positions__", rec_a)
    assert again.group("x").rows == first.group("x").rows and again.prompt_sha256 == first.prompt_sha256


def test_counterfactual_edits_the_expansion_occurrence_only():
    text = "standing guard, a woman standing, soft light"
    meta = encode(text, "action: __positions__", record(text, [("__positions__", *span(text, "standing", 1), None)]))
    edited, edits = sem.counterfactual_text(text, meta, "remove")
    assert edited.startswith("standing guard") and "woman standing" not in edited


# ---------------------------------------------------------------------------
# Real Impact Pack engine (optional)
# ---------------------------------------------------------------------------
def _impact_root():
    env = os.environ.get("IMPACT_PACK_DIR")
    candidates = [Path(env)] if env else [ROOT.parent / "ComfyUI-Impact-Pack"]
    for path in candidates:
        if (path / "modules" / "impact" / "wildcards.py").is_file():
            return path
    return None


@pytest.fixture
def impact():
    root = _impact_root()
    if root is None:
        pytest.skip("Impact Pack checkout not available (IMPACT_PACK_DIR)")
    saved = {k: sys.modules.get(k) for k in ("folder_paths", "nodes", "impact", "impact.config", "impact.utils")}
    try:
        for name in ("folder_paths", "nodes"):
            sys.modules.setdefault(name, types.ModuleType(name))
        pkg = types.ModuleType("impact")
        pkg.__path__ = []
        for sub in ("config", "utils"):
            module = types.ModuleType(f"impact.{sub}")
            setattr(pkg, sub, module)
            sys.modules[f"impact.{sub}"] = module
        sys.modules["impact"] = pkg
        spec = importlib.util.spec_from_file_location("_impact_wildcards_for_krea2",
                                                      root / "modules" / "impact" / "wildcards.py")
        module = importlib.util.module_from_spec(spec)
        pkg.config.pack_root = str(root)
        from unittest.mock import patch
        graph_utils = types.ModuleType("comfy_execution.graph_utils")
        graph_utils.is_link = lambda v: (isinstance(v, list) and len(v) == 2 and isinstance(v[0], str)
                                         and isinstance(v[1], (int, float)))
        with patch.dict(sys.modules, {"comfy_execution.graph_utils": graph_utils}):
            spec.loader.exec_module(module)
        if not hasattr(module, "process_with_provenance"):
            pytest.skip("this Impact Pack does not record wildcard provenance")
        module.wildcard_dict.clear()
        module.wildcard_dict.update({
            "positions": ["sitting sideways on a bench", "standing, arms crossed", "kneeling (one knee) | head up",
                          "lying: on her back", "crouching — café floor", "standing"],
            "outer": ["wearing __colors__ boots while __positions__"],
            "colors": ["black", "white"],
        })
        yield module
    finally:
        for name, value in saved.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value


def test_impact_expansion_is_consumed_not_reexpanded(impact):
    template = "standing, a woman __positions__, then __outer__, {soft|hard} light"
    divergent = 0
    for seed in range(40):
        text, rec = impact.process_with_provenance(template, seed)
        meta = encode(text, "action: __positions__\nshoes: __colors__", rec)
        data = json.loads(rec)
        expected = sorted((e["start"], e["end"]) for e in data["expansions"] if e["token"] == "__positions__")
        tokenized = sem._nfc(sem._escape_roundtrip(text))
        got = [(o.start, o.end) for o in meta.group("action").occurrences]
        assert [tokenized[a:b] for a, b in got] == [text[a:b].strip() for a, b in expected]
        # The leading literal "standing" is never selected, even when an expansion is also "standing".
        assert all(a > 0 for a, _ in got)
        # Re-expanding the template under another RNG state (another queue item, a different
        # dictionary state, a processor in fixed mode) yields another prompt; the record of the
        # prompt actually received is the only source of its targets.
        random.seed(seed + 1000)
        other, _ = impact.process_with_provenance(template, seed + 1000)
        if other != text:
            divergent += 1
            with pytest.raises(sem.SemanticUnsupported, match="another text"):
                encode(other, "action: __positions__", rec)
    assert divergent > 0


def test_impact_inline_weight_on_reference(impact):
    template = "portrait, (__positions__:3@action), (__colors__ boots:-1@shoes)"
    for seed in range(20):
        text, rec = impact.process_with_provenance(template, seed)
        meta = encode(text, "", rec, inline=True)
        assert "(" not in meta.prompt.replace("(one knee)", "") and "@" not in meta.prompt
        (start, end), = spans_of(meta, "action")
        expansion = [e for e in json.loads(rec)["expansions"] if e["token"] == "__positions__"][0]["text"]
        assert meta.prompt[start:end] == expansion.strip()
        assert meta.group("action").occurrences[0].wildcard[0] == "__positions__"
        assert meta.group("shoes").gain == 0.5


# ---------------------------------------------------------------------------
# Partially untraceable references and expansion data in annotation syntax
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("occurrences", ["all", "first"])
def test_reference_with_traceable_and_untraceable_occurrences_is_rejected(occurrences):
    # "{2$$__colors__} boots, __colors__ jacket": the option-selected values have no span, the plain
    # reference does. Guiding only the traceable one would be partial ("all") or of unknown order ("first").
    text = "black white boots, red jacket"
    rec = record(text, [("__colors__", *span(text, "red"), None)],
                 untraceable=[("__colors__", "selected by option syntax")])
    with pytest.raises(sem.SemanticUnsupported, match="1 of its 2 expansion"):
        encode(text, "color: __colors__", rec, occurrences=occurrences)
    # Another wildcard's untraceable occurrence does not affect this target.
    other = record(text, [("__colors__", *span(text, "red"), None)],
                   untraceable=[("__gestures__", "selected by option syntax")])
    assert spans_of(encode(text, "color: __colors__", other, occurrences=occurrences), "color") == [span(text, "red")]


@pytest.mark.parametrize("template_text, expansion", [
    ("(portrait:2)", "2"),                    # value from an expansion: (portrait:__number__)
    ("(portrait:+1)", "+1"),
    ("(portrait:2@face)", "face"),            # @name from an expansion: (portrait:2@__group__)
    ("(portrait:2@face)", "2@face"),
])
def test_expansion_never_supplies_an_annotation_value_or_name(template_text, expansion):
    start = template_text.rindex(expansion)
    rec = record(template_text, [("__w__", start, start + len(expansion), None)])
    with pytest.raises(sem.SemanticUnsupported, match="comes from a wildcard expansion"):
        encode(template_text, "", rec, inline=True)
    # The same text written literally is an annotation.
    assert encode(template_text, "", None, inline=True).groups


def test_expansion_inside_the_phrase_before_a_literal_value_is_accepted():
    text = "(red: hair:2)"
    rec = record(text, [("__hair__", 1, 10, None)])                # "red: hair" (its ':' is data)
    meta = encode(text, "", rec, inline=True)
    assert meta.prompt == "red: hair" and meta.groups[0].gain == 2.0


def test_impact_partially_untraceable_reference_is_rejected(impact):
    for seed in range(10):
        text, rec = impact.process_with_provenance("{2$$__colors__} boots, __colors__ jacket", seed)
        data = json.loads(rec)
        assert [e["token"] for e in data["expansions"]] == ["__colors__"] and len(data["untraceable"]) == 1
        with pytest.raises(sem.SemanticUnsupported, match="1 of its 2 expansion"):
            encode(text, "color: __colors__", rec)


@pytest.mark.parametrize("text", [
    "(portrait:4), soft light",
    "portrait, soft light",
    "(portrait:2@subject), soft light",
])
def test_untraceable_expansions_fail_closed_before_inline_parsing(text):
    # The untraceable region could contain an entire annotation, a value, a group name, or
    # ordinary text. No substring heuristic can distinguish these cases reliably.
    rec = record(text, [], untraceable=[("__descriptions__", "selected by option syntax")])
    with pytest.raises(sem.SemanticUnsupported, match="unknown output boundaries"):
        encode(text, "lighting: soft light", rec, inline=True)
    # Plain semantic encoding does not interpret expansion characters as inline syntax.
    assert spans_of(encode(text, "lighting: soft light", rec), "lighting") == [span(text, "soft light")]


def test_impact_multiselect_expansion_cannot_inject_inline_weight(impact):
    impact.wildcard_dict["descriptions"] = ["(portrait:4)"]
    text, rec = impact.process_with_provenance("{1$$__descriptions__}, soft light", 17)
    assert text == "(portrait:4), soft light"
    assert json.loads(rec)["untraceable"][0]["token"] == "__descriptions__"
    with pytest.raises(sem.SemanticUnsupported, match="unknown output boundaries"):
        encode(text, "", rec, inline=True)
