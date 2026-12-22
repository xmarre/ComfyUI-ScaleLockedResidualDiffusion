"""Semantic targets and token guidance with real ComfyUI (real Qwen tokenizer, tiny random Krea 2, CPU).

Checks: target resolution on the real Krea 2 tokenizer (subword spans, underscores, repeats, case,
escapes, template and special tokens, overlaps, neighbor tokens), that the Semantic Text Encode
node encodes exactly as CLIPTextEncode does, end-to-end equality of selective token guidance with a
dense FP64 attention whose target-key logits carry log(gain), neutral parity, the token window, call
counts, the independent residual and its bound, stale-metadata rejection, token stage scope through
the Scale-Locked sampler (trajectory_auto, auto_two_passes), the independent correction budget and
the forecaster regime. These are execution and numerical checks; they establish nothing about image
quality, GPU backends or speed.
"""
import argparse
import importlib.util
import hashlib
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def _shared():
    spec = importlib.util.spec_from_file_location("smoke_krea2_nag_shared_semantic", HERE / "smoke_krea2_nag.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeKrea2Clip:
    """The real Krea 2 tokenizer with a deterministic stand-in encoder of the tiny model's text width.

    Rows are a function of the token ids (like a text encoder), so equal prompts give equal tensors.
    """

    def __init__(self, torch, features):
        from comfy.text_encoders.krea2 import Krea2Tokenizer
        self.torch = torch
        self.tokenizer = Krea2Tokenizer()
        self.features = features
        self.calls = []

    def tokenize(self, text):
        return self.tokenizer.tokenize_with_weights(text)

    def encode_from_tokens_scheduled(self, tokens):
        torch = self.torch
        sem = sys.modules[self.package + ".krea2_semantic"]
        ids = [int(t[0]) for t in tokens["qwen3vl_4b"][0]]
        end = sem.template_end(ids)
        self.calls.append(ids)
        rows = []
        for token in ids[end:]:
            g = torch.Generator().manual_seed(token)
            rows.append(torch.randn(self.features, generator=g))
        return [[torch.stack(rows).unsqueeze(0), {"pooled_output": None}]]


def native_encoder_checks(torch, package_name):
    """Use native CLIP, all 36 Qwen layers and 12 taps with reduced widths and random CPU weights."""
    from types import SimpleNamespace
    from unittest.mock import patch

    import comfy.sd
    from comfy.text_encoders import krea2, qwen3vl

    sem = sys.modules[package_name + ".krea2_semantic"]
    encode = sys.modules[package_name + ".semantic_nodes"].encode_semantic

    class TinyQwen(qwen3vl.Qwen3VL_4BConfig):
        head_dim = 16
        rope_dims = [2, 3, 3]

        def __init__(self):
            super().__init__(hidden_size=32, intermediate_size=64, num_attention_heads=2, num_key_value_heads=1)

    vision = dict(hidden_size=32, intermediate_size=64, depth=1, deepstack_visual_indexes=[])
    target = SimpleNamespace(params={}, clip=krea2.te(), tokenizer=krea2.Krea2Tokenizer)
    with patch.dict(qwen3vl.QWEN3VL_CONFIGS, qwen3vl_4b=TinyQwen), \
            patch.dict(qwen3vl.QWEN3VL_VISION, qwen3vl_4b=vision):
        clip = comfy.sd.CLIP(target, model_options={"dtype": torch.float32}, disable_dynamic=True)
    with torch.no_grad():
        for param in clip.cond_stage_model.parameters():
            if param.ndim == 1:
                param.fill_(1)
            else:
                param.normal_(std=0.05)

    def check(active, text, neutral=False):
        tokens = active.tokenize(text)
        ids = [pair[0] for pair in tokens[sem.TOKENIZER_KEY][0]]
        native, options = active.encode_from_tokens_scheduled(tokens)[0]
        result = encode(active, text, "" if neutral else "hair: red hair", neutral_metadata=neutral)[0]
        actual, annotated = result[0]
        meta = sem.metadata_of(result)
        assert meta.tokenizer == type(active.tokenizer.qwen3vl_4b.tokenizer).__name__
        assert meta.ids == tuple(ids[meta.template_end:])
        assert actual.shape == (1, meta.rows, 12 * 32)
        assert actual.device == native.device and actual.dtype == native.dtype
        assert torch.isfinite(actual).all() and torch.equal(actual, native)
        assert annotated.keys() == options.keys() | {sem.METADATA_KEY}
        assert ("attention_mask" in options) == ("<|endoftext|>" in text)
        for key, value in options.items():
            torch.testing.assert_close(annotated[key], value, atol=0, rtol=0)
        if neutral:
            assert not meta.groups
        else:
            assert meta.group("hair").rows == (7, 8)
            assert meta.group("hair").token_ids == (2518, 6869)
        return actual

    text = "portrait of Café 🍓, red hair"
    clone = clip.clone()
    assert clone.tokenizer is clip.tokenizer
    baseline = check(clip, text)
    assert torch.equal(check(clone, text, neutral=True), baseline)
    check(clone, text + "<|endoftext|>")
    key = "text_encoders.qwen3vl_4b.transformer.model.layers.0.self_attn.q_proj"
    weights = {key + ".lora_up.weight": torch.randn(32, 2), key + ".lora_down.weight": torch.randn(2, 32)}
    _, patched = comfy.sd.load_lora_for_models(None, clone, weights, 0, 1)
    assert patched.tokenizer is clip.tokenizer
    assert not torch.equal(check(patched, text), baseline)
    assert torch.equal(check(clip, text), baseline)
    return list(baseline.shape)


def tokenizer_checks(torch, package_name):
    sem = sys.modules[package_name + ".krea2_semantic"]
    from comfy.text_encoders.krea2 import Krea2Tokenizer
    tok = Krea2Tokenizer()

    def resolve(text, targets, **kw):
        return sem.resolve(tok, tok.tokenize_with_weights(text), text, sem.parse_targets(targets), **kw)

    def rejects(text, targets, match, **kw):
        try:
            resolve(text, targets, **kw)
        except sem.SemanticUnsupported as exc:
            assert match in str(exc), str(exc)
        else:
            raise AssertionError(f"accepted {targets!r} in {text!r}")

    out = {}
    text = "portrait of ohwx_person woman, long red hair; ohwx_person smiles. Café \\(soft light\\)"
    meta = resolve(text, "id: ohwx_person\nhair: red hair\nlight: soft light")
    ids = [int(t[0]) for t in tok.tokenize_with_weights(text)["qwen3vl_4b"][0]]
    hf = tok.qwen3vl_4b.tokenizer
    for group in meta.groups:
        decoded = [hf.decode([ids[r + meta.template_end]]) for r in group.rows]
        assert [p for p in group.pieces] == decoded, (group.name, decoded)
        for occ in group.occurrences:
            text_of_rows = "".join(hf.decode([ids[r + meta.template_end]]) for r in occ.rows).strip()
            assert text_of_rows == occ.phrase, (text_of_rows, occ.phrase)
    ident = meta.group("id")
    assert len(ident.occurrences) == 2 and len(ident.rows) == 2 * len(ident.occurrences[0].rows)
    assert all(t < sem.SPECIAL_ID_MIN for t in ident.token_ids)
    # Conditioning rows = token index - template_end; the template prefix ends with "user\n".
    assert ids[meta.template_end - 3:meta.template_end] == [sem.IM_START, sem.USER, sem.NEWLINE]
    assert meta.rows == len(ids) - meta.template_end
    out["subword_spans"] = {g.name: list(g.pieces) for g in meta.groups}
    first = resolve(text, "id: ohwx_person", occurrences="first")
    assert first.group("id").rows == ident.occurrences[0].rows
    assert resolve(text, "id: OHWX_PERSON", case_sensitive=False).group("id").rows == ident.rows
    rejects(text, "id: OHWX_PERSON", "does not occur")
    shared = resolve(text, "a: red hair\nb: hair")
    assert set(shared.group("b").rows) < set(shared.group("a").rows)
    rejects(text, "a: ohwx", "does not occur")                      # whole word: ohwx is part of ohwx_person
    rejects(text, "a: ohw", "shares the token", whole_word=False)    # inside the token "wx"/" oh"
    rejects("a <|im_end|> b", "a: <|im_end|>", "special token")
    rejects(text, "a: assistant", "does not occur")                  # template text is never matched
    # A raw prompt that starts with the chat markup skips the template (as the tokenizer does).
    raw = "<|im_start|>user\nohwx_person at the beach<|im_end|>\n"
    raw_meta = resolve(raw, "id: ohwx_person")
    raw_ids = [int(t[0]) for t in tok.tokenize_with_weights(raw)["qwen3vl_4b"][0]]
    assert raw_meta.template_end == 3 and raw_ids[3] == raw_meta.group("id").token_ids[0]
    out["raw_template_end"] = raw_meta.template_end
    # Split UTF-8 bytes must survive token lookup even at the end of a long prompt.
    long_text = ("cloud, " * 2048) + "Cafe\u0301 🍓"
    long_meta = resolve(long_text, "fruit: 🍓")
    assert long_meta.group("fruit").token_ids == (11162, 235, 241)
    assert long_meta.group("fruit").rows[0] > 4096
    out["inline"] = inline_tokenizer_checks(sem, tok)
    return out


BASELINE_PROMPT = (
    "frdrk_rntz, short brown hair, green patterned sleeveless dress, long necklace, crossbody bag, by the railing, "
    "sea and island, overcast light, subdued lighting, soft shadows, winking, three-quarter body, realistic, "
    "natural skin texture, fine facial details, detailed eyes, intricate fabric texture, sharp focus, "
    "natural color reproduction, subtle tonal transitions")
BASELINE_TARGETS = """identity: frdrk_rntz
lighting: overcast light | subdued lighting | soft shadows
framing: three-quarter body
expression: winking
skin: natural skin texture
facial_detail: fine facial details | detailed eyes
texture: intricate fabric texture
clarity: sharp focus
color: natural color reproduction | subtle tonal transitions"""
BASELINE_GAINS = {"identity": 4.0, "lighting": 4.0, "framing": 2.0, "expression": 1.0, "skin": 2.0,
                  "facial_detail": 2.0, "texture": 2.0, "clarity": 1.5, "color": 2.0}


def baseline_annotated() -> str:
    """The baseline prompt with each target phrase annotated '(phrase:gain@group)'."""
    text = BASELINE_PROMPT
    for line in BASELINE_TARGETS.splitlines():
        name, _, body = line.partition(":")
        for phrase in (p.strip() for p in body.split("|")):
            gain = BASELINE_GAINS[name.strip()]
            assert text.count(phrase) == 1, phrase
            text = text.replace(phrase, f"({phrase}:{gain:g}@{name.strip()})")
    return text


def inline_tokenizer_checks(sem, tok):
    """Inline weights against the real Krea 2 tokenizer: clean-prompt equivalence and occurrence spans."""
    out = {}

    def ids_of(text):
        return [int(t[0]) for t in tok.tokenize_with_weights(text)["qwen3vl_4b"][0]]

    def inline(text, targets=""):
        parsed = sem.parse_inline(text)
        meta = sem.resolve(tok, tok.tokenize_with_weights(parsed.clean), parsed.clean, sem.parse_targets(targets),
                           inline=parsed)
        return parsed, meta

    # Frozen baseline: the annotated prompt's clean text is the plain prompt, and every group resolves to the
    # rows the explicit targets resolve to, with the baseline gains as inline defaults.
    parsed, meta = inline(baseline_annotated())
    assert parsed.clean == BASELINE_PROMPT
    explicit = sem.resolve(tok, tok.tokenize_with_weights(BASELINE_PROMPT), BASELINE_PROMPT,
                           sem.parse_targets(BASELINE_TARGETS))
    assert meta.ids == explicit.ids and meta.ids_sha256 == explicit.ids_sha256
    for group in explicit.groups:
        mine = meta.group(group.name)
        assert mine.rows == group.rows and mine.gain == BASELINE_GAINS[group.name], group.name
        assert mine.source == "inline" and group.source == "explicit"
    out["baseline_rows"] = {g.name: len(g.rows) for g in meta.groups}
    # Same rows per gain class as the configuration's documented totals.
    per_gain = {}
    for g in meta.groups:
        per_gain[g.gain] = per_gain.get(g.gain, 0) + len(g.rows)
    out["baseline_rows_per_gain"] = per_gain
    # Repeated phrases: each annotation weights its own occurrence only, with its own gain.
    parsed, meta = inline("(red hair:2), a woman with red hair and (red hair:0.5)")
    first, second = meta.group("red_hair"), meta.group("red_hair_2")
    assert first.gain == 2.0 and second.gain == 0.5 and not set(first.rows) & set(second.rows)
    plain = sem.resolve(tok, tok.tokenize_with_weights(parsed.clean), parsed.clean,
                        sem.parse_targets("all: red hair"))
    assert len(plain.group("all").occurrences) == 3
    middle = plain.group("all").occurrences[1].rows
    assert not set(middle) & (set(first.rows) | set(second.rows))
    assert first.rows == plain.group("all").occurrences[0].rows and second.rows == plain.group("all").occurrences[2].rows
    # Unicode (NFC) and escapes: literal parentheses stay in the clean prompt.
    parsed, meta = inline("(Café au lait:1.5) tones, \\(film\\) grain, ratio (16\\:9 frame:2)")
    assert parsed.clean == "Café au lait tones, (film) grain, ratio 16:9 frame"
    assert ids_of(parsed.clean) == list(ids_of("Café au lait tones, \\(film\\) grain, ratio 16:9 frame"))
    assert meta.group("cafe_au_lait").pieces and meta.group("16_9_frame").gain == 2.0
    decomposed = "(Cafe\u0301:2) au lait"   # NFD input is normalized to NFC before parsing
    assert inline(decomposed)[0].clean == "Café au lait"
    # Inline and explicit groups coexist, including shared whole-token rows.
    _, meta = inline("(ohwx_person:3) with red hair", "hair: red hair")
    assert meta.group("ohwx_person").gain == 3.0 and meta.group("hair").gain is None
    _, overlap = inline("(red hair:3)", "detail: hair")
    assert set(overlap.group("detail").rows) < set(overlap.group("red_hair").rows)
    for text, targets, match in (("(ohw:2)x_person on a beach", "", "shares the token"),
                                 ("a (cat) on a mat", "", "not an inline weight"),
                                 ("((cat:2):3)", "", "nested"),
                                 ("(cat:2@g) and (dog:3@g)", "", "different gains"),
                                 ("(Cafe:2)\u0301 au lait", "", "combining character")):
        try:
            inline(text, targets)
        except sem.SemanticUnsupported as exc:
            assert match in str(exc), (text, str(exc))
        else:
            raise AssertionError(f"accepted {text!r}")
    out["inline_rejections"] = "ok"
    return out


def checks(torch, model, package, package_name):
    sem = sys.modules[package_name + ".krea2_semantic"]
    nag = sys.modules[package_name + ".krea2_nag"]
    asag = sys.modules[package_name + ".krea2_asag"]
    import comfy.samplers
    inner = model.get_model_object("diffusion_model")
    features = inner.txtlayers * inner.txtdim
    clip = FakeKrea2Clip(torch, features)
    clip.package = package_name
    encode = package.NODE_CLASS_MAPPINGS["Krea2SemanticTextEncode"]()
    token_node = package.NODE_CLASS_MAPPINGS["Krea2TokenGuidance"]()
    settings_node = package.NODE_CLASS_MAPPINGS["Krea2ASAGSettings"]()
    defaults = {name: spec[1]["default"] for name, spec in settings_node.INPUT_TYPES()["required"].items()}
    token_defaults = {name: spec[1].get("default") for name, spec in token_node.INPUT_TYPES()["required"].items()
                      if name != "semantic_conditioning"}
    summary = {}

    text = "photo of ohwx_person woman with red hair, ohwx_person"
    conditioning, counterfactual, report = encode.encode(clip, text, "id: ohwx_person\nhair: red hair", True, True,
                                                         "all", "remove", "", counterfactual_groups="id")
    plain = clip.encode_from_tokens_scheduled(clip.tokenize(text))
    assert torch.equal(conditioning[0][0], plain[0][0]), "the semantic encode must equal CLIPTextEncode"
    meta = sem.metadata_of(conditioning)
    assert meta is not None and meta.fingerprints and json.loads(report)["groups"][0]["name"] == "id"
    assert json.loads(counterfactual[0][1][sem.COUNTERFACTUAL_KEY])["text"] == "photo of woman with red hair,"
    # The counterfactual is a plain conditioning for ASAG reference/concept inputs.
    assert asag.conditioning_tensor(counterfactual, "reference_conditioning").shape[1] < meta.rows
    summary["targets"] = {g.name: list(g.rows) for g in meta.groups}

    def token_settings(asag_settings=None, **changes):
        return token_node.apply(conditioning, **dict(token_defaults, **changes), asag=asag_settings)[0]

    def asag_settings(**changes):
        return settings_node.build(**dict(defaults, **dict(dict(stage_scope="all"), **changes)))[0]

    def run(settings, sigma=0.6, positive=None, seed=5, override=None, stage="native"):
        positive = conditioning if positive is None else positive
        patched = model.clone()
        owner = None
        if settings is not None:
            owner = nag.install(patched.model_options, patched, settings, None, stage, positive=positive)
            assert owner is not None
        if override is not None:
            trans = patched.model_options.setdefault("transformer_options", {})
            trans["optimized_attention_override"] = override
        guider = comfy.samplers.CFGGuider(patched)
        guider.set_conds(positive, positive)
        guider.set_cfg(1.0)
        latent = torch.zeros(1, 16, 1, 8, 8)
        noise = torch.randn(latent.shape, generator=torch.Generator().manual_seed(seed))
        with torch.inference_mode():
            if owner is None:
                x = guider.sample(noise, latent, comfy.samplers.sampler_object("euler"), torch.tensor([sigma, 0.0]),
                                  seed=seed)
                return x, None
            with owner.run_scope() as stats:
                x = guider.sample(noise, latent, comfy.samplers.sampler_object("euler"),
                                  torch.tensor([sigma, 0.0]), seed=seed)
                owner.verify()
        return x, (owner, stats)

    # -- Selective token guidance == dense attention with log(gain) on the target keys ----------------
    groups = {"id": 1.3, "hair": 0.7}
    rows = {name: torch.tensor(meta.group(name).rows) for name in groups}

    def dense_override(func, q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False,
                       skip_output_reshape=False, transformer_options=None, **kwargs):
        options = transformer_options or {}
        p = meta.rows
        main = (options.get("block_type") == "single" and skip_reshape and q.ndim == 4 and mask is None
                and q.shape[2] > p)
        if not main:
            return func(q, k, v, heads, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape,
                        skip_output_reshape=skip_output_reshape, transformer_options=transformer_options, **kwargs)
        scale = kwargs.get("scale") or q.shape[-1] ** -0.5
        logits = (q.double() @ k.double().transpose(-1, -2)) * scale
        for name, gain in groups.items():
            logits[:, :, p:, rows[name]] += math.log(gain)  # image queries only
        out = torch.softmax(logits, -1) @ v.double()
        b, h, l, d = out.shape
        return out.permute(0, 2, 1, 3).reshape(b, l, h * d).to(q.dtype)

    selective = token_settings(mode="selective_log_odds", gain=1.0, group_gains="id=1.3, hair=0.7",
                               execution="partitioned")
    got, (owner, stats) = run(selective)
    ref, _ = run(None, override=dense_override)
    native, _ = run(None)
    error = float((got - ref).abs().max())
    effect = float((ref - native).abs().max())
    assert effect > 1e-3 and error < 1e-4 * max(1.0, float(ref.abs().max())), (error, effect)
    assert stats.token_guided_calls == inner.blocks.__len__() * stats.active_forwards
    assert stats.token_partition_calls == 2 * stats.token_guided_calls
    summary["selective_vs_dense"] = {"max_error": error, "effect": effect,
                                     "token_partition_calls": stats.token_partition_calls}


    # A neutral landscape prompt: compare the full native sampler path with
    # a manually constructed disjoint configuration for each operator.
    from dataclasses import replace
    overlap_cond, _, _ = encode.encode(clip, "red stone wall, soft light",
                                        "scene: red stone wall\nsurface: stone wall",
                                        True, True, "all", "none", "")
    overlap_meta = sem.metadata_of(overlap_cond)
    scene_rows = set(overlap_meta.group("scene").rows)
    surface_rows = set(overlap_meta.group("surface").rows)
    assert surface_rows < scene_rows
    only = tuple(sorted(scene_rows - surface_rows))
    shared = tuple(sorted(surface_rows))
    for mode, signed, values, reference_values in (
        ("selective_log_odds", False, (2., .125), (2., .25)),
        ("independent_residual", False, (2., .5), (2., 1.5)),
        ("independent_residual", True, (2., -.5), (2., 1.5)),
    ):
        cfg = sem.TokenGuidanceConfig(mode=mode, groups=(
            ("scene", tuple(sorted(scene_rows)), values[0]), ("surface", shared, values[1])),
            metadata=overlap_meta, diagnostics=True,
            residual_parameterization="signed_coefficient" if signed else "gain")
        reference = replace(cfg, groups=(("scene_only", only, reference_values[0]),
                                        ("shared", shared, reference_values[1])))
        assert cfg.overlap_regions and not reference.overlap_regions
        settings = _with_token(selective, cfg)
        a, (a_owner, a_stats) = run(settings, positive=overlap_cond)
        b, _ = run(_with_token(selective, reference), positive=overlap_cond)
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
        assert a_stats.token_execution_partitions == 2 * a_stats.token_guided_calls
        d = nag.report_token_guidance(a_owner, "overlap", a_stats)["overall"]
        assert set(d["groups"]) == {"scene", "scene&surface"}
        assert 0.0 <= d["mass_native"] <= 1.0
        if mode == "selective_log_odds":
            assert a_stats.token_logsumexp_blocks == a_stats.token_guided_calls > 0
    summary["overlapping_runtime"] = "ok"

    # -- Extended range: strong attenuation by log-space recombination; routes and counters -----------
    assert stats.token_rewrite_blocks == stats.token_guided_calls and stats.token_logsumexp_blocks == 0
    extended = {}
    for label, gains, changes in (
            ("strength", {"id": 2.0 ** -6, "hair": 2.0 ** 3},
             dict(group_strengths="id=-6, hair=+3")),
            ("bound", {"id": 2.0 ** -30, "hair": 1.0},                # 3.75 x (-8): log offset -20.8
             dict(group_strengths="id=-8", blocks="all:3.75")),
            ("forced", {"id": 1.3, "hair": 0.7},
             dict(group_gains="id=1.3, hair=0.7", selective_route="logsumexp"))):
        groups.clear()
        groups.update(gains)
        settings = token_settings(mode="selective_log_odds", gain=1.0, execution="partitioned",
                                  **dict(dict(group_gains=""), **changes))
        got_x, (_, x_stats) = run(settings)
        ref_x, _ = run(None, override=dense_override)
        error_x = float((got_x - ref_x).abs().max())
        assert torch.isfinite(got_x).all() and error_x < 1e-4 * max(1.0, float(ref_x.abs().max())), (label, error_x)
        assert x_stats.token_logsumexp_blocks == x_stats.token_guided_calls > 0 and x_stats.token_rewrite_blocks == 0
        # The guided keys plus their complement are every text key: one complement call per block.
        assert x_stats.token_complement_calls == x_stats.token_guided_calls
        extended[label] = {"max_error": error_x, "effect": float((ref_x - native).abs().max()),
                           "logsumexp_blocks": x_stats.token_logsumexp_blocks}
    # Forced log-space at rewrite-qualified gains reproduces the rewrite's output (FP32 rounding only).
    forced_x, _ = run(token_settings(mode="selective_log_odds", gain=1.0, execution="partitioned",
                                     group_gains="id=1.3, hair=0.7", selective_route="logsumexp"))
    assert float((forced_x - got).abs().max()) < 1e-4 * max(1.0, float(got.abs().max()))
    # A gain and a signed strength name the same operator: 2 ** -1 == 0.5.
    by_gain, _ = run(token_settings(mode="selective_log_odds", gain=0.5, execution="partitioned"))
    by_strength, _ = run(token_settings(mode="selective_log_odds", gain=1.0, strength=-1.0, execution="partitioned"))
    assert torch.equal(by_gain, by_strength)
    groups.clear()
    groups.update({"id": 1.3, "hair": 0.7})
    summary["extended_range"] = extended

    # -- Wildcard target: the recorded expansion, not the identical literal text --------------------
    wild_text = "red hair, a woman with red hair"
    start = wild_text.rindex("red hair")
    record = json.dumps({"format": "wildcard_provenance", "version": 1, "provider": "smoke",
                         "text_sha256": hashlib.sha256(wild_text.encode()).hexdigest(), "text_length": len(wild_text),
                         "expansions": [{"id": 0, "parent": None, "token": "__hair__", "key": "hair",
                                         "start": start, "end": start + 8, "text": "red hair"}], "untraceable": []})
    wild_cond, _, wild_report = encode.encode(clip, wild_text, "hair: __hair__", True, True, "all", "none", "",
                                              wildcard_provenance=record)
    wild_meta = sem.metadata_of(wild_cond)
    literal = sem.resolve(clip.tokenizer, clip.tokenize(wild_text), wild_text, sem.parse_targets("hair: red hair"))
    assert len(wild_meta.group("hair").rows) == 2 and set(wild_meta.group("hair").rows) < set(literal.group("hair").rows)
    assert min(wild_meta.group("hair").rows) > max(literal.group("hair").rows[:2])
    assert json.loads(wild_report)["wildcard_provenance"]["expansions"][0]["token"] == "__hair__"
    try:
        encode.encode(clip, wild_text + ".", "hair: __hair__", True, True, "all", "none", "", wildcard_provenance=record)
        raise AssertionError("a record of another text must be rejected")
    except ValueError as exc:
        assert "another text" in str(exc)
    summary["wildcard_target_rows"] = list(wild_meta.group("hair").rows)

    # Real Qwen tokenizer: a trailing expansion period merges with a literal
    # comma into one token. Leave that row unguided, preserving the original
    # prompt, exact occurrence span and all independently selectable words.
    sentence = "quiet garden."
    punct_text = sentence + ", morning light"
    punct_record = json.dumps({"format": "wildcard_provenance", "version": 1, "provider": "smoke",
        "text_sha256": hashlib.sha256(punct_text.encode()).hexdigest(), "text_length": len(punct_text),
        "expansions": [{"id": 0, "parent": None, "token": "__scene__", "start": 0,
                        "end": len(sentence), "text": sentence}], "untraceable": []})
    punct_cond, _, punct_report = encode.encode(clip, punct_text, "scene: __scene__\nlight: morning light",
                                                 True, True, "all", "none", "", wildcard_provenance=punct_record)
    punct_meta = sem.metadata_of(punct_cond)
    scene = punct_meta.group("scene")
    occurrence, = scene.occurrences
    omitted, = occurrence.omitted_shared_punctuation_rows
    alignment = sem._Alignment(clip.tokenizer, clip.tokenize(punct_text), punct_text)
    assert alignment.piece(omitted) == ".,"
    assert punct_meta.prompt == punct_text and punct_text[occurrence.start:occurrence.end] == sentence
    assert "".join(scene.pieces).strip() == "quiet garden"
    assert omitted not in scene.rows + punct_meta.group("light").rows
    assert torch.equal(punct_cond[0][0], clip.encode_from_tokens_scheduled(clip.tokenize(punct_text))[0][0])
    assert json.loads(punct_report)["groups"][0]["occurrences"][0]["omitted_shared_punctuation_rows"] == [omitted]
    summary["shared_punctuation_row"] = omitted

    # -- Neutral parity: gain 1 installs nothing beyond ASAG; out-of-window token gain is ASAG alone ----
    base_asag = asag_settings(preset="advanced", strength=1.5, reference_mode="zero_conditioning",
                              execution="partitioned", text_attention_gain=1.25)
    asag_only, _ = run(base_asag)
    neutral, (n_owner, _) = run(token_settings(base_asag, gain=1.0))
    assert torch.equal(neutral, asag_only) and n_owner._token is None
    windowed = token_settings(base_asag, gain=1.2, sigma_start=0.9, sigma_end=0.7)
    outside, (w_owner, w_stats) = run(windowed, sigma=0.6)
    assert torch.equal(outside, asag_only) and w_stats.token_guided_calls == 0
    inside, (_, i_stats) = run(windowed, sigma=0.8)
    assert i_stats.token_guided_calls > 0
    assert w_owner.regime({"sigmas": torch.tensor([0.8])})[-1] == ("token", 1.0)
    assert w_owner.regime({"sigmas": torch.tensor([0.6])})[-1] == ("token", 0.0)
    # Token window beyond the ASAG window: token guidance alone, ASAG weight 0.
    narrow_asag = asag_settings(preset="advanced", strength=1.5, reference_mode="zero_conditioning",
                                execution="partitioned", sigma_start=0.5, sigma_end=0.0)
    alone = token_settings(narrow_asag, gain=1.2)
    _, (_, a_stats) = run(alone, sigma=0.6)
    assert a_stats.token_guided_calls > 0 and a_stats.image_correction_calls == 0
    assert a_stats.reference_propagations == 0
    summary["neutral_parity"] = "bitwise"

    # -- Independent residual: ASAG unchanged at gain 1, own bound, diagnostics -----------------------
    # Per-group execution (consolidation=off): one partition and one diagnostics entry per group.
    residual = token_settings(base_asag, mode="independent_residual", gain=1.5, correction_limit=0.05,
                              diagnostics=True, consolidation="off")
    res_out, (r_owner, r_stats) = run(residual)
    assert not torch.equal(res_out, asag_only)
    # Signed residual coefficient: c = g - 1 is the gain form's operator; negative c and c = 0 are valid.
    by_coefficient, _ = run(token_settings(base_asag, mode="independent_residual", gain=1.0, correction_limit=0.05,
                                           consolidation="off", residual_parameterization="signed_coefficient",
                                           residual_coefficient=0.5))
    by_gain_form, _ = run(token_settings(base_asag, mode="independent_residual", gain=1.5, correction_limit=0.05,
                                         consolidation="off"))
    assert float((by_coefficient - by_gain_form).abs().max()) < 1e-5 * max(1.0, float(by_gain_form.abs().max()))
    negative, (_, neg_stats) = run(token_settings(base_asag, mode="independent_residual", gain=1.0,
                                                  correction_limit=0.05, residual_parameterization="signed_coefficient",
                                                  group_coefficients="id=-0.75, hair=0.25"))
    assert torch.isfinite(negative).all() and not torch.equal(negative, asag_only) and neg_stats.token_guided_calls > 0
    zero, (z_owner, _) = run(token_settings(base_asag, mode="independent_residual", gain=1.0,
                                            residual_parameterization="signed_coefficient", residual_coefficient=0.0))
    assert torch.equal(zero, asag_only) and z_owner._token is None
    diag = nag.report_token_guidance(r_owner, "smoke", r_stats)["overall"]
    assert diag["realized_rms"] <= diag["requested_rms"] + 1e-12 and diag["bound_active_fraction"] > 0.0
    assert diag["mass_adjusted"] > diag["mass_native"] > 0.0  # text_attention_gain 1.25 raises target mass
    assert diag["mass_effective"] == diag["mass_adjusted"]
    big = token_settings(base_asag, mode="independent_residual", gain=1.5, correction_limit=10.0, diagnostics=True)
    small_blocks = nag.report_token_guidance(r_owner, "smoke", r_stats)["per_block"]
    _, (b_owner, b_stats) = run(big)
    big_report = nag.report_token_guidance(b_owner, "smoke", b_stats)
    big_diag = big_report["overall"]
    assert big_diag["realized_rms"] > diag["realized_rms"]
    # The ASAG correction of the first block is computed before any token residual (later blocks see
    # hidden states the residual of earlier blocks changed).
    assert big_report["per_block"][0]["asag_rms"] == small_blocks[0]["asag_rms"]
    sel_diag = token_settings(base_asag, mode="selective_log_odds", gain=1.5, diagnostics=True)
    _, (s_owner, s_stats) = run(sel_diag)
    sd = nag.report_token_guidance(s_owner, "smoke", s_stats)["overall"]
    assert sd["mass_effective"] > sd["mass_adjusted"] > sd["mass_native"]
    shared = token_settings(base_asag, mode="independent_residual", gain=1.5, budget="shared_with_asag",
                            diagnostics=True)
    shared_out, (sh_owner, sh_stats) = run(shared)
    assert not torch.equal(shared_out, res_out)
    shd = nag.report_token_guidance(sh_owner, "smoke", sh_stats)["overall"]
    assert shd["requested_rms"] > 0.0 and shd["shared_correction_rms"] > 0.0
    assert str(shd["realized_rms"]).startswith("unavailable") and str(shd["asag_rms"]).startswith("unavailable")
    # Per-group requests and masses; the groups' masses add up to the overall target mass.
    groups_ = diag["groups"]
    assert set(groups_) == {"id", "hair"} and all(g["requested_rms"] > 0.0 for g in groups_.values())
    assert math.isclose(sum(g["mass_native"] for g in groups_.values()), diag["mass_native"], rel_tol=1e-9)
    # Evaluations carry their sigma with token diagnostics on (constant window).
    assert all(e[0] is not None for e in r_stats.evaluations)

    # -- Group partitions streamed over spans: same result, counted launches -----------------------------
    ops_ = sys.modules[package_name + ".krea2_guidance_ops"]
    original_step, original_span = ops_.token_step, sem.TokenGuidanceConfig.partition_queries
    try:
        ops_.token_step = lambda *_: 4
        whole = token_settings(base_asag, mode="independent_residual", gain=1.5, correction_limit=0.05,
                               partition_chunk_mb=0, consolidation="exact_equal_gain")
        whole_out, (_, whole_stats) = run(whole)
        sem.TokenGuidanceConfig.partition_queries = lambda self, per_query, step, total: step
        streamed_out, (_, streamed_stats) = run(whole)
    finally:
        ops_.token_step = original_step
        sem.TokenGuidanceConfig.partition_queries = original_span
    image_rows = 16
    assert whole_stats.token_partition_calls == streamed_stats.token_partition_calls
    # id and hair share gain 1.5: one executed partition per guided block (exact_equal_gain).
    assert whole_stats.token_execution_partitions * 2 == whole_stats.token_partition_calls
    assert whole_stats.token_kernel_calls == whole_stats.token_execution_partitions
    assert streamed_stats.token_kernel_calls == whole_stats.token_execution_partitions * (image_rows // 4)
    assert streamed_stats.token_query_spans == whole_stats.token_guided_calls * (image_rows // 4)
    assert torch.allclose(whole_out, streamed_out, atol=1e-5, rtol=0), float((whole_out - streamed_out).abs().max())
    assert torch.allclose(whole_out, res_out, atol=1e-5, rtol=0)
    summary["residual"] = {"bounded": diag, "unbounded": big_diag, "selective_masses": sd}
    summary["weighting"] = weighting_checks(torch, package, nag, sem, clip, token_settings, run, base_asag)

    # -- ASAG competition disabled: token guidance alone (no asag input) -------------------------------
    solo = token_settings(None, gain=1.2, execution="partitioned")
    solo_out, (solo_owner, solo_stats) = run(solo)
    assert solo_stats.image_correction_calls == 0 and solo_stats.token_guided_calls > 0
    assert not torch.equal(solo_out, native)

    # -- Stale metadata -------------------------------------------------------------------------------
    other_text = "photo of ohwx_person woman with blue hair, ohwx_person"
    other, _, _ = encode.encode(clip, other_text, "id: ohwx_person", True, True, "all", "none", "")
    for positive, label in ((other, "different prompt"),
                            ([[conditioning[0][0] * 1.01, dict(conditioning[0][1])]], "modified tensor"),
                            ([[conditioning[0][0][:, :-1], dict(conditioning[0][1])]], "shorter")):
        try:
            run(selective, positive=positive)
        except nag.Krea2NAGUnsupported as exc:
            assert "token guidance" in str(exc), str(exc)
        else:
            raise AssertionError(f"stale semantic metadata accepted ({label})")
    # Native ASAG Apply verifies the sampler's positive before the first evaluation.
    apply_node = package.NODE_CLASS_MAPPINGS["Krea2ASAGApply"]()
    (applied,) = apply_node.apply(model, selective)
    guider = comfy.samplers.CFGGuider(applied)
    guider.set_conds(other, other)
    guider.set_cfg(1.0)
    try:
        with torch.inference_mode():
            guider.sample(torch.randn(1, 16, 1, 8, 8), torch.zeros(1, 16, 1, 8, 8),
                          comfy.samplers.sampler_object("euler"), torch.tensor([0.6, 0.0]), seed=1)
    except nag.Krea2NAGUnsupported as exc:
        assert "token guidance" in str(exc)
    else:
        raise AssertionError("native apply accepted another positive")
    summary["stale_rejection"] = "ok"

    # -- Independent correction budget ----------------------------------------------------------------
    concept = [[conditioning[0][0][:, :4].clone(), {}]]
    shared_budget = asag_settings(preset="advanced", strength=2.0, reference_mode="zero_conditioning",
                                  concept_strength=2.0, concept_conditioning=concept, execution="partitioned",
                                  correction_limit=0.05)
    independent_budget = asag_settings(preset="advanced", strength=2.0, reference_mode="zero_conditioning",
                                       concept_strength=2.0, concept_conditioning=concept, execution="partitioned",
                                       correction_limit=0.05, correction_budget="independent")
    sb, _ = run(shared_budget)
    ib, _ = run(independent_budget)
    assert not torch.equal(sb, ib)
    summary["independent_budget_difference"] = float((sb - ib).abs().max())
    # Diagnostics of separately bounded contrasts: their own population, not the pooled one; the output
    # is unchanged by diagnostics.
    measured = asag_settings(preset="advanced", strength=2.0, reference_mode="zero_conditioning",
                             concept_strength=2.0, concept_conditioning=concept, execution="partitioned",
                             correction_limit=0.05, correction_budget="independent", diagnostics=True)
    md, (m_owner, m_stats) = run(measured)
    assert torch.equal(md, ib)
    text_ = m_owner.describe_diagnostics(m_stats)
    assert "independent_budget[" in text_ and "pooled_correction_rms" not in text_, text_
    assert "delivered_attribution(separately_bounded_corrections)" in text_, text_
    summary["independent_budget_diagnostics"] = text_[text_.index("independent_budget["):][:300]

    # -- Matched counterfactual as concept_conditioning: bound to its positive ---------------------------
    matched = asag_settings(preset="advanced", strength=1.0, reference_mode="zero_conditioning",
                            concept_strength=0.5, concept_conditioning=counterfactual, concept_decomposition="independent",
                            concept_content_strength=1.0, concept_competition_strength=0.0, execution="partitioned")
    assert matched.asag.matched_sources and run(matched)[1] is not None
    try:
        run(matched, positive=other)
    except nag.Krea2NAGUnsupported as exc:
        assert "different positive" in str(exc), str(exc)
    else:
        raise AssertionError("a matched counterfactual of another positive was accepted")
    try:
        asag_settings(preset="advanced", strength=1.0, concept_strength=0.5, execution="partitioned",
                      concept_conditioning=[[counterfactual[0][0] * 1.01, dict(counterfactual[0][1])]])
    except ValueError as exc:
        assert "re-encoded" in str(exc), str(exc)
    else:
        raise AssertionError("a modified matched counterfactual was accepted")

    # -- LoRA response probe (a weight patch stands in for the LoRA) -----------------------------------
    lora = model.clone()
    key = "diffusion_model.blocks.1.attn.wo.weight"
    weight = inner.blocks[1].attn.wo.weight
    lora.add_patches({key: (torch.randn(weight.shape, generator=torch.Generator().manual_seed(3)) * 0.05,)}, 1.0)
    probe = package.NODE_CLASS_MAPPINGS["Krea2LoRAResponseProbe"]()
    source = {"samples": torch.randn(1, 16, 1, 8, 8, generator=torch.Generator().manual_seed(4))}
    report = json.loads(probe.probe(lora, model, conditioning, source, base_asag, "planner", "0.8,0.5", 2, 7, "",
                                    guidance_b=residual)["result"][0])
    for arm in ("A", "B"):
        stats_ = report["summary"][arm]
        assert all(math.isfinite(stats_[k]["mean"]) for k in ("R", "P", "cosine", "interaction_ratio")), stats_
    assert report["model_evaluations"] == 4 * (2 + 4)
    assert all(r["B"]["token_guided_calls"] > 0 and r["A"]["token_guided_calls"] == 0 for r in report["states"])
    # A no-op LoRA has no response: no ratio is reported.
    empty = json.loads(probe.probe(model, model, conditioning, source, base_asag, "planner", "0.5", 1, 7,
                                   "")["result"][0])
    assert "R" not in empty["states"][0]["A"] and empty["states"][0]["A"]["rms_native"] == 0.0
    summary["lora_response"] = {arm: {k: v["mean"] for k, v in report["summary"][arm].items()} for arm in ("A", "B")}
    # The probe installs the guidance for the selected role: refinement_strength_scale applies to
    # refinement roles exactly as in the Scale-Locked sampler.
    scaled = asag_settings(preset="advanced", strength=1.5, reference_mode="zero_conditioning",
                           execution="partitioned", refinement_strength_scale=0.25)
    roles = {}
    for role in ("planner", "final"):
        r = json.loads(probe.probe(lora, model, conditioning, source, scaled, role, "0.5", 1, 7, "")["result"][0])
        roles[role] = r["states"][0]["A"]["guidance_rms_without_lora"]
    assert roles["final"] < roles["planner"], roles
    plain_final = asag_settings(preset="advanced", strength=1.5, reference_mode="zero_conditioning",
                                execution="partitioned")
    r = json.loads(probe.probe(lora, model, conditioning, source, plain_final, "final", "0.5", 1, 7, "")["result"][0])
    assert math.isclose(r["states"][0]["A"]["guidance_rms_without_lora"], roles["planner"], rel_tol=1e-6)

    # -- Contextual localization probe ---------------------------------------------------------------
    localization = package.NODE_CLASS_MAPPINGS["Krea2ContextualLocalizationProbe"]()
    loc = json.loads(localization.probe(model, conditioning, counterfactual)["result"][0])
    align = loc["alignment"]
    id_rows = meta.group("id").rows
    # The trigger occurs twice: the unchanged text between the two edits stays aligned.
    assert align["before_first_edit_rows"] == id_rows[0] and align["edited_rows"] == len(id_rows)
    assert align["between_edits_rows"] > 0, align
    assert any(r["region"] == "between_edits" and r["encoder_rel_diff"] is not None for r in loc["rows"])
    # A counterfactual tensor changed after the encoder, or bound to another positive, is rejected.
    tampered = [[counterfactual[0][0] * 1.01, dict(counterfactual[0][1])]]
    for label, bad_model, bad_cond, bad_cf in (("modified counterfactual", model, conditioning, tampered),):
        try:
            localization.probe(bad_model, bad_cond, bad_cf)
        except ValueError as exc:
            assert "re-encoded" in str(exc), str(exc)
        else:
            raise AssertionError(f"localization probe accepted a {label}")
    # The stand-in encoder is per token: aligned rows are identical before the adapter.
    assert all(r["encoder_rel_diff"] == 0.0 for r in loc["rows"] if r["encoder_rel_diff"] is not None)
    assert any((r["adapter_rel_diff"] or 0.0) > 0.0 for r in loc["rows"]), "txtfusion is bidirectional"
    summary["localization"] = loc["summary"]
    return summary


def sampler_checks(torch, model, package, package_name, spectrum=None):
    """Token stage scope through the Scale-Locked sampler (trajectory_auto, auto_two_passes)."""
    node = package.NODE_CLASS_MAPPINGS["Krea2TurboFlowAlignedRegenerate"]()
    token_node = package.NODE_CLASS_MAPPINGS["Krea2TokenGuidance"]()
    encode = package.NODE_CLASS_MAPPINGS["Krea2SemanticTextEncode"]()
    nodes_module = sys.modules[package_name + ".nodes"]
    inner = model.get_model_object("diffusion_model")
    clip = FakeKrea2Clip(torch, inner.txtlayers * inner.txtdim)
    clip.package = package_name
    conditioning, _, _ = encode.encode(clip, "photo of ohwx_person woman, red hair", "id: ohwx_person", True, True,
                                       "all", "none", "")
    negative = [[torch.zeros_like(conditioning[0][0]), {}]]
    token_defaults = {name: spec[1].get("default") for name, spec in token_node.INPUT_TYPES()["required"].items()
                      if name != "semantic_conditioning"}
    requests = []
    original = nodes_module._report_krea2_nag

    def capture(request, context=None):
        requests.append(request)
        return original(request, context)

    nodes_module._report_krea2_nag = capture
    out = {}
    try:
        for scope in ("planner_only", "refinement_only", "all"):
            settings = token_node.apply(conditioning, **dict(token_defaults, gain=1.2, stage_scope=scope, execution="partitioned"))[0]
            requests.clear()
            with torch.inference_mode():
                node.sample(model, conditioning, negative, {"samples": torch.zeros(1, 4, 24, 28)}, 42, .01, 0.0,
                            0.0, steps=6, regeneration_mode="trajectory_auto", stage_planning="auto_two_passes",
                            composition_lock_sigma=0.4, asag=settings)
            roles = {o.stage_role: o.stats.token_guided_calls for o in requests[-1].owners}
            if scope == "planner_only":
                assert set(roles) == {"planner"} and roles["planner"] > 0, roles
            elif scope == "refinement_only":
                assert "planner" not in roles and roles and all(v > 0 or r == "intermediate" for r, v in roles.items()), roles
            else:
                assert "planner" in roles and len(roles) >= 2, roles
            out[scope] = roles
        out["prompt_weighting"] = weighting_sampler_checks(torch, model, package, nodes_module, clip, requests,
                                                           spectrum)
        # A different positive is rejected before sampling.
        other, _, _ = encode.encode(clip, "photo of ohwx_person woman, blue hair", "id: ohwx_person", True, True,
                                    "all", "none", "")
        settings = token_node.apply(conditioning, **dict(token_defaults, gain=1.2, execution="partitioned"))[0]
        try:
            with torch.inference_mode():
                node.sample(model, other, negative, {"samples": torch.zeros(1, 4, 24, 28)}, 42, .01, 0.0, 0.0,
                            steps=6, regeneration_mode="trajectory_auto", stage_planning="auto_two_passes",
                            asag=settings)
        except Exception as exc:  # noqa: BLE001 - the sampler wraps configuration errors
            assert "token guidance" in str(exc), str(exc)
        else:
            raise AssertionError("the sampler accepted a positive other than the semantic conditioning")
    finally:
        nodes_module._report_krea2_nag = original
    return out


def spectrum_checks(spectrum, model, sample, weighting, cond, asag_in):
    """Multi-slot token regimes through Spectrum forecasting (planner-only weighting)."""
    selected = spectrum.apply().apply(model, preset="turbo")[0]

    def planner_report(overrides):
        settings = weighting.apply(cond, True, "planner_only", overrides, "coupled", False, "off", asag=asag_in)[0]
        reports = []
        token = spectrum.reports.set(reports)
        try:
            sample(settings, selected=selected, steps=12)
        finally:
            spectrum.reports.reset(token)
        planner = reports[0]
        assert planner["fallback"] is None and planner["nag"]["qualified"], planner
        return planner["nag"]

    out = {}
    # Every group over the full window with a constant schedule: one regime, forecasts are allowed.
    out["constant"] = constant = planner_report("")
    assert constant["nag_forecast"] > 0, constant
    # Two windows (hair from sigma 0.8): piecewise-constant regimes ("token", 1, 0) then ("token", 1, 1).
    out["two_windows"] = two = planner_report("hair: sigma_start=0.8 sigma_end=0")
    # The forecaster resets its history where hair's slot weight changes (no forecast crosses it).
    assert two["regime_resets"] > constant["regime_resets"], (two, constant)
    # One slot with a sigma-varying schedule: the regime changes at every evaluation, so nothing is forecast.
    out["varying_slot"] = varying = planner_report("hair: schedule=linear_decay")
    assert varying["nag_forecast"] == 0, varying
    return out


def weighting_sampler_checks(torch, model, package, nodes_module, clip, requests, spectrum=None):
    """Prompt Weighting through the Scale-Locked sampler: several independent group windows with the planner
    as the only guided stage (token-only and with ASAG restricted to the planner), the neutral paths, and the
    generation provenance manifest."""
    nag = nodes_module.krea2_nag
    weighted = package.NODE_CLASS_MAPPINGS["Krea2WeightedPromptEncode"]()
    weighting = package.NODE_CLASS_MAPPINGS["Krea2PromptWeighting"]()
    settings_node = package.NODE_CLASS_MAPPINGS["Krea2ASAGSettings"]()
    defaults = {name: spec[1]["default"] for name, spec in settings_node.INPUT_TYPES()["required"].items()}
    planner_asag = settings_node.build(**dict(defaults, preset="advanced", strength=1.5,
                                              reference_mode="zero_conditioning", execution="partitioned",
                                              stage_scope="planner_only"))[0]
    # Token-only: an identity ASAG input (strength 0) with exact partitions (partitioned_int8, the default
    # without an asag input, needs CUDA). The preflight then sees token guidance as the only operator.
    token_only = settings_node.build(**dict(defaults, preset="advanced", strength=0.0,
                                            reference_mode="zero_conditioning", execution="partitioned",
                                            stage_scope="all"))[0]
    assert token_only.asag.identity
    cond, _, _ = weighted.encode(clip, "photo of (ohwx_person:2@id) woman, (red hair:1.5@hair)")
    negative = [[torch.zeros_like(cond[0][0]), {}]]
    # Two schedule slots: id over the full window, hair over [0, 0.8].
    overrides = "hair: sigma_start=0.8 sigma_end=0"

    def sample(settings, positive=cond, selected=model, steps=6):
        requests.clear()
        with torch.inference_mode():
            return nodes_module.Krea2TurboFlowAlignedRegenerate().sample(
                selected, positive, negative, {"samples": torch.zeros(1, 4, 24, 28)}, 42, .01, 0.0, 0.0, steps=steps,
                regeneration_mode="trajectory_auto", stage_planning="auto_two_passes", composition_lock_sigma=0.4,
                asag=settings)[0]["samples"]

    records = []
    original_report = nag.report_generation_provenance

    def capture_manifest(request, context=None):
        record = original_report(request, context)
        records.append(record)
        return record

    nag.report_generation_provenance = capture_manifest
    out = {}
    try:
        for label, asag_in in (("token_only", token_only), ("planner_asag", planner_asag)):
            settings = weighting.apply(cond, True, "planner_only", overrides, "coupled", False, "log", asag=asag_in)[0]
            assert settings.asag.token_guidance.slots == 2
            records.clear()
            sample(settings)
            roles = {o.stage_role: o.stats.token_guided_calls for o in requests[-1].owners}
            assert roles.get("planner", 0) > 0 and set(roles) == {"planner"}, roles
            # Generation manifest: every pass, guided or not, under one run id.
            (manifest,) = records
            stages = manifest["stages"]
            assert [st["installed"] for st in stages][0] is True and stages[0]["stage_role"] == "planner"
            assert any(not st["installed"] for st in stages), stages      # refinement passes ran unguided
            planner = stages[0]
            weights = {tuple(e["token_slot_weights"]) for e in planner["evaluations"]}
            assert (1.0, 0.0) in weights and (1.0, 1.0) in weights, weights   # hair starts below sigma 0.8
            assert planner["token_guidance"]["group_of_slot"] == [["id"], ["hair"]]
            assert isinstance(planner["sample_sigmas"], list) and planner["counts"]["forwards"] > 0
            assert manifest["context"]["samplers"]["planner"] and manifest["context"]["seed"] == 42
            assert manifest["reference_fingerprints"] == {"reference": None, "concept": None}
            assert "weight_patches" in planner["model_patches"]
            out[label] = {"roles": roles, "stages": [(st["stage_role"], st["installed"]) for st in stages]}
        # Neutral paths: no weighted phrase, or every gain 1 -> the asag input unchanged (bitwise).
        plain, _, _ = weighted.encode(clip, "photo of ohwx_person woman, red hair")
        assert weighting.apply(plain, True, "planner_only", "", "coupled", False, "off")[0] is None
        assert weighting.apply(plain, True, "planner_only", "", "coupled", False, "off",
                               asag=planner_asag)[0] is planner_asag
        ones, _, _ = weighted.encode(clip, "photo of (ohwx_person:1) woman, (red hair:1)")
        assert weighting.apply(ones, True, "planner_only", "", "coupled", False, "off",
                               asag=planner_asag)[0] is planner_asag
        reference = sample(planner_asag, positive=plain)
        neutral = weighting.apply(plain, True, "planner_only", "", "coupled", False, "off", asag=planner_asag)[0]
        assert torch.equal(sample(neutral, positive=plain), reference)
        for bad in ((plain, "hair: gain=2"), (clip.encode_from_tokens_scheduled(clip.tokenize("photo")), "")):
            try:
                weighting.apply(bad[0], True, "planner_only", bad[1], "coupled", False, "off")
            except ValueError:
                pass
            else:
                raise AssertionError("Prompt Weighting accepted %r" % (bad[1] or "plain conditioning"))
        # The research node keeps its stricter contract: an unweighted prompt is rejected there.
        token_node = package.NODE_CLASS_MAPPINGS["Krea2TokenGuidance"]()
        try:
            token_node.apply(plain, **dict(_token_defaults(package), gain=1.2))
        except ValueError:
            pass
        else:
            raise AssertionError("Token Guidance accepted conditioning without target groups")
        out["neutral"] = "ok"
        if spectrum is not None:
            out["spectrum"] = spectrum_checks(spectrum, model, sample, weighting, cond, token_only)
        # Stored preferences of controls the mode cannot use are inactive (kept on the node, not rejected).
        tg_cond, _, _ = package.NODE_CLASS_MAPPINGS["Krea2SemanticTextEncode"]().encode(
            clip, "photo of ohwx_person woman, red hair", "id: ohwx_person", True, True, "all", "none", "")
        kept = token_node.apply(tg_cond, **dict(_token_defaults(package), mode="selective_log_odds", gain=1.2,
                                                projection=True, execution="partitioned"))[0].asag.token_guidance
        assert kept.projection is False and kept.mode == "selective_log_odds"
        kept = token_node.apply(tg_cond, **dict(_token_defaults(package), mode="independent_residual", gain=1.2,
                                                mass_policy="preserve_text_mass", execution="partitioned"))[0]
        assert kept.asag.token_guidance.mass_policy == "coupled"
        kept = token_node.apply(tg_cond, **dict(_token_defaults(package), mode="independent_residual", gain=1.2,
                                                selective_route="logsumexp", residual_coefficient=-0.5,
                                                execution="partitioned"))[0].asag.token_guidance
        assert kept.selective_route == "auto" and not kept.signed_coefficients
        assert kept.active_groups[0][2] == 1.2
        kept = token_node.apply(tg_cond, **dict(_token_defaults(package), mode="independent_residual", gain=1.2,
                                                strength=-1.0, residual_parameterization="signed_coefficient",
                                                residual_coefficient=-0.5, execution="partitioned"))[0]
        assert kept.asag.token_guidance.signed_coefficients and kept.asag.token_guidance.active_groups[0][2] == -0.5
        kept = token_node.apply(tg_cond, **dict(_token_defaults(package), mode="selective_log_odds", gain=1.2,
                                                residual_parameterization="signed_coefficient",
                                                execution="partitioned"))[0].asag.token_guidance
        assert kept.residual_parameterization == "gain" and kept.active_groups[0][2] == 1.2
        out["inactive_preferences"] = "ok"
    finally:
        nag.report_generation_provenance = original_report
    return out


def weighting_checks(torch, package, nag, sem, clip, token_settings, run, base_asag):
    """Inline weights, equal-gain consolidation, mass policies and per-group schedules on the native runtime."""
    out = {}
    weighted = package.NODE_CLASS_MAPPINGS["Krea2WeightedPromptEncode"]()
    weighting = package.NODE_CLASS_MAPPINGS["Krea2PromptWeighting"]()
    text = "photo of (ohwx_person:4@id) woman with (red hair:2@hair), (blue eyes:2@eyes), ohwx_person"
    cond, clean, report = weighted.encode(clip, text)
    assert clean == "photo of ohwx_person woman with red hair, blue eyes, ohwx_person"
    plain = clip.encode_from_tokens_scheduled(clip.tokenize(clean))
    assert torch.equal(cond[0][0], plain[0][0]), "inline weighting must encode the clean prompt natively"
    meta = sem.metadata_of(cond)
    assert meta.annotated_prompt == sem.parse_inline(text).annotated and meta.prompt == clean
    assert [(g.name, g.gain) for g in meta.groups] == [("id", 4.0), ("hair", 2.0), ("eyes", 2.0)]
    assert len(meta.group("id").occurrences) == 1     # the unannotated second occurrence is not weighted
    weights_cfg = lambda **kw: weighting.apply(cond, True, "inherit", kw.pop("group_overrides", ""),  # noqa: E731
                                               kw.pop("mass_policy", "coupled"), kw.pop("diagnostics", False),
                                               "off", asag=base_asag)[0]

    def go(settings, **kw):
        return run(settings, positive=cond, **kw)

    # Inline defaults == explicit group controls (same rows and gains): bitwise equal.
    inline_out, (_, inline_stats) = go(weights_cfg())
    explicit = package.NODE_CLASS_MAPPINGS["Krea2TokenGuidance"]().apply(
        cond, **dict(_token_defaults(package), mode="selective_log_odds", gain=1.0,
                     group_gains="id=4, hair=2, eyes=2", consolidation="exact_equal_gain"), asag=base_asag)[0]
    explicit_out, _ = go(explicit)
    assert torch.equal(inline_out, explicit_out)
    # Equal-gain consolidation: hair and eyes (gain 2) share one partition; same operator up to rounding.
    blocks = inline_stats.token_guided_calls
    assert inline_stats.token_partition_calls == 3 * blocks and inline_stats.token_execution_partitions == 2 * blocks
    assert inline_stats.token_kernel_calls == 2 * blocks
    off = sem.TokenGuidanceConfig(**{**_fields(weights_cfg().asag.token_guidance), "consolidation": "off"})
    off_settings = _with_token(weights_cfg(), off)
    off_out, (_, off_stats) = go(off_settings)
    assert off_stats.token_execution_partitions == 3 * blocks and off_stats.token_kernel_calls == 3 * blocks
    diff = float((off_out - inline_out).abs().max())
    assert diff <= 1e-5, diff
    out["consolidation"] = {"logical": inline_stats.token_partition_calls,
                            "executed": inline_stats.token_execution_partitions,
                            "kernel_calls": inline_stats.token_kernel_calls,
                            "per_group_kernel_calls": off_stats.token_kernel_calls, "max_difference": diff}
    # Diagnostics never change the executed operator.
    diag_out, (d_owner, d_stats) = go(weights_cfg(diagnostics=True))
    assert torch.equal(diag_out, inline_out)
    d = nag.report_token_guidance(d_owner, "smoke", d_stats)["overall"]
    assert set(d["groups"]) == {"id", "hair+eyes"} and d["mass_effective"] > d["mass_adjusted"]
    assert d["log_mass_shift_requested"] > 0.0 and d["log_mass_shift_applied"] == d["log_mass_shift_requested"]
    assert d["text_mass_applied"] > d["text_mass_adjusted"] > d["text_mass_native"]   # gain 1.25 x selective
    assert d["mixture_shift_rms"] > 0.0
    # Mass policies: the two controls differ from the coupled rewrite and from each other.
    policies = {}
    for policy in ("preserve_text_mass", "mass_only"):
        p_out, (p_owner, p_stats) = go(weights_cfg(mass_policy=policy, diagnostics=True))
        assert not torch.equal(p_out, inline_out)
        policies[policy] = (p_out, nag.report_token_guidance(p_owner, "smoke", p_stats)["overall"])
    preserve, mass_only = policies["preserve_text_mass"][1], policies["mass_only"][1]
    assert not torch.equal(policies["preserve_text_mass"][0], policies["mass_only"][0])
    assert preserve["log_mass_shift_applied"] == 0.0 and preserve["mixture_shift_rms"] > 0.0
    assert math.isclose(preserve["text_mass_applied"], preserve["text_mass_adjusted"], rel_tol=1e-12)
    assert mass_only["mixture_shift_rms"] == 0.0 and mass_only["text_mass_applied"] > mass_only["text_mass_adjusted"]
    out["mass_policies"] = {k: {n: v[1][n] for n in ("text_mass_adjusted", "text_mass_applied", "mixture_shift_rms",
                                                    "log_mass_shift_applied")} for k, v in policies.items()}
    # Per-group sigma windows: hair acts below sigma 0.5 only (sigma 0.6 here): id and eyes act, separately
    # (gains 4 and 2); the forecaster regime carries one weight per window.
    windowed = weights_cfg(group_overrides="hair: sigma_start=0.5 sigma_end=0")
    w_out, (w_owner, w_stats) = go(windowed)
    blocks = w_stats.token_guided_calls
    assert w_stats.token_partition_calls == 2 * blocks and w_stats.token_execution_partitions == 2 * blocks
    assert w_owner.regime({"sigmas": torch.tensor([0.6])})[-1] == ("token", 1.0, 0.0)
    assert w_owner.regime({"sigmas": torch.tensor([0.4])})[-1] == ("token", 1.0, 1.0)
    low_out, (_, low_stats) = go(windowed, sigma=0.4)
    # Below 0.5 every group acts: hair and eyes have equal effective gains again and share a partition.
    assert low_stats.token_partition_calls == 3 * low_stats.token_guided_calls
    assert low_stats.token_execution_partitions == 2 * low_stats.token_guided_calls
    low_ref, _ = go(weights_cfg(), sigma=0.4)
    assert torch.equal(low_out, low_ref)
    # Per-group stages: eyes in refinement only, the others in the planner (resolved per role, no mutation).
    staged = weights_cfg(group_overrides="eyes: stage=refinement_only\nid: stage=planner_only\nhair: stage=planner_only")
    token = staged.asag.token_guidance
    planner, final = nag.role_settings(staged, "planner"), nag.role_settings(staged, "final")
    assert [g[0] for g in planner.asag.token_guidance.groups] == ["id", "hair"]
    assert [g[0] for g in final.asag.token_guidance.groups] == ["eyes"]
    assert [g[0] for g in staged.asag.token_guidance.groups] == ["id", "hair", "eyes"] and token is staged.asag.token_guidance
    # ASAG's own stage scope is all here; outside the token scopes the pass runs ASAG without token guidance.
    assert nag.role_settings(staged, "native").asag.token_guidance is None
    p_out, (_, p_stats) = go(staged, stage="planner")
    assert p_stats.token_partition_calls == 2 * p_stats.token_guided_calls
    out["schedules"] = "ok"
    # Provenance: one generation manifest, logged and (log_and_file) written atomically.
    prov = weighting.apply(cond, True, "inherit", "hair: sigma_start=0.5 sigma_end=0", "coupled", False,
                           "log_and_file", asag=base_asag)[0]
    pv_out, (pv_owner, pv_stats) = go(prov)
    assert torch.equal(pv_out, w_out)   # provenance never changes the operator
    object.__setattr__(pv_owner, "_stats", pv_stats)   # the run's scoped witnesses as the owner's own
    from types import SimpleNamespace
    request = SimpleNamespace(settings=prov, owners=[pv_owner], skipped=[(1, "final")])
    record = nag.report_generation_provenance(request, {"seed": 5})
    import os
    try:
        on_disk = json.loads(open(record["path"], encoding="utf-8").read())
    finally:
        os.remove(record["path"])
    assert on_disk["prompt"] == clean and on_disk["annotated_prompt"] == meta.annotated_prompt
    assert on_disk["context"] == {"seed": 5}, on_disk["context"]
    stage = on_disk["stages"][0]
    assert math.isclose(stage["sample_sigmas"][0], 0.6, rel_tol=1e-6), stage
    assert [g["name"] for g in stage["token_guidance"]["active_groups"]] == ["id", "hair", "eyes"]
    assert stage["token_guidance"]["active_groups"][1]["sigma_start"] == 0.5
    assert [tuple(e["token_slot_weights"]) for e in stage["evaluations"]] == [(1.0, 0.0)]
    assert on_disk["stages"][1] == {"stage_role": "final", "installed": False,
                                    "reason": on_disk["stages"][1]["reason"],
                                    "sample_sigmas": "unavailable(no guidance owner installed in this pass)"}
    assert len(on_disk["implementation"]["source_sha256"]) == 64
    assert nag.report_generation_provenance(SimpleNamespace(settings=windowed, owners=[w_owner], skipped=[])) is None
    out["provenance_keys"] = sorted(on_disk)

    # -- Frozen baseline fixture: the nine-group configuration, inline vs explicit, consolidated vs per group ----
    b_cond, b_clean, _ = weighted.encode(clip, baseline_annotated())
    assert b_clean == BASELINE_PROMPT
    explicit_cond, _, _ = package.NODE_CLASS_MAPPINGS["Krea2SemanticTextEncode"]().encode(
        clip, BASELINE_PROMPT, BASELINE_TARGETS, True, True, "all", "none", "")
    assert torch.equal(b_cond[0][0], explicit_cond[0][0])
    gains = ", ".join(f"{k}={v:g}" for k, v in BASELINE_GAINS.items())
    explicit_settings = package.NODE_CLASS_MAPPINGS["Krea2TokenGuidance"]().apply(
        explicit_cond, **dict(_token_defaults(package), mode="selective_log_odds", gain=1.0, group_gains=gains,
                              stage_scope="planner_only", consolidation="exact_equal_gain"), asag=base_asag)[0]
    inline_settings = weighting.apply(b_cond, True, "planner_only", "", "coupled", False, "off", asag=base_asag)[0]
    e_out, (_, e_stats) = run(explicit_settings, positive=explicit_cond, stage="planner")
    i_out, (_, i_stats) = run(inline_settings, positive=b_cond, stage="planner")
    assert torch.equal(e_out, i_out)
    blocks = i_stats.token_guided_calls
    # Eight active groups (expression has gain 1) in three gain classes (4, 2, 1.5).
    assert i_stats.token_partition_calls == 8 * blocks and i_stats.token_execution_partitions == 3 * blocks
    per_group = _with_token(inline_settings, sem.TokenGuidanceConfig(
        **{**_fields(inline_settings.asag.token_guidance), "consolidation": "off"}))
    g_out, (_, g_stats) = run(per_group, positive=b_cond, stage="planner")
    assert g_stats.token_execution_partitions == 8 * blocks
    baseline_diff = float((g_out - i_out).abs().max())
    assert baseline_diff <= 1e-4 * max(1.0, float(g_out.abs().max())), baseline_diff
    out["baseline"] = {"logical": i_stats.token_partition_calls, "executed": i_stats.token_execution_partitions,
                       "per_group_executed": g_stats.token_execution_partitions, "max_difference": baseline_diff}
    return out


def _token_defaults(package):
    node = package.NODE_CLASS_MAPPINGS["Krea2TokenGuidance"]
    return {name: spec[1].get("default") for name, spec in node.INPUT_TYPES()["required"].items()
            if name != "semantic_conditioning"}


def _fields(token):
    import dataclasses
    return {f.name: getattr(token, f.name) for f in dataclasses.fields(token)}


def _with_token(settings, token):
    import dataclasses
    return dataclasses.replace(settings, asag=dataclasses.replace(settings.asag, token_guidance=token))


def workflow_checks(package):
    """The example workflow's inputs of this package's nodes match their schemas exactly."""
    checked = []
    for path, key, node in ((path, key, node)
                            for path in ("krea2-semantic-guidance.api.json", "krea2-prompt-weighting.api.json",
                                         "krea2-wildcard-targets.api.json")
                            for key, node in json.loads((ROOT / "workflows" / path).read_text()).items()):
        cls = package.NODE_CLASS_MAPPINGS.get(node["class_type"])
        if cls is None:
            continue
        schema = cls.INPUT_TYPES()
        required, optional = schema["required"], schema.get("optional", {})
        inputs = node["inputs"]
        missing = [n for n in required if n not in inputs]
        unknown = [n for n in inputs if n not in required and n not in optional]
        assert not missing and not unknown, (key, node["class_type"], missing, unknown)
        for name, value in inputs.items():
            spec = (required.get(name) or optional.get(name))
            if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str):
                continue                                   # link
            kind, opts = spec[0], (spec[1] if len(spec) > 1 else {})
            if isinstance(kind, (list, tuple)):
                assert value in kind, (key, name, value)
            elif kind in ("FLOAT", "INT"):
                assert opts.get("min", -1e30) <= value <= opts.get("max", 1e30), (key, name, value)
            elif kind == "BOOLEAN":
                assert isinstance(value, bool), (key, name, value)
        checked.append(node["class_type"])
    assert {"Krea2SemanticTextEncode", "Krea2TokenGuidance", "Krea2ASAGSettings",
            "Krea2TurboFlowAlignedRegenerate", "Krea2ContextualLocalizationProbe",
            "Krea2WeightedPromptEncode", "Krea2PromptWeighting"} <= set(checked), checked
    return sorted(set(checked))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy-root", type=Path, required=True)
    parser.add_argument("--spectrum-root", type=Path)
    args = parser.parse_args()
    torch, comfy, base, model, package, package_name, spectrum = _shared().setup(args)
    result = {"tokenizer": tokenizer_checks(torch, package_name),
              "runtime": checks(torch, model, package, package_name),
              "sampler": sampler_checks(torch, model, package, package_name, spectrum),
              "workflow": workflow_checks(package)}
    result["native_encoder_shape"] = native_encoder_checks(torch, package_name)
    print(json.dumps({"case": "semantic", "summary": result}, default=str))
    print("krea2 semantic token guidance smoke: ok")


if __name__ == "__main__":
    main()
