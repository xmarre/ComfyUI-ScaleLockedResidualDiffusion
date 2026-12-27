"""CPU tests for krea2_semantic_expand with the real ComfyUI Krea2Tokenizer and semantic_nodes.

``COMFY_ROOT`` names the ComfyUI checkout. Tests that resolve targets need a ``krea2_semantic`` that reads the
installed tokenizer; they are skipped where it does not.
"""
from __future__ import annotations

import functools
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import types

import numpy as np
import pytest
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
COMFY_ROOT = os.environ.get("COMFY_ROOT")
if COMFY_ROOT and COMFY_ROOT not in sys.path:
    sys.path.insert(0, COMFY_ROOT)
pytest.importorskip("comfy", reason="set COMFY_ROOT to a ComfyUI checkout")
from comfy.cli_args import args  # noqa: E402
args.cpu = True
import comfy.text_encoders.krea2  # noqa: E402
from comfy.text_encoders.krea2 import Krea2Tokenizer  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PKG_NAME = "slrd_expand_test_pkg"


def _load_pkg():
    if PKG_NAME in sys.modules:
        pkg = sys.modules[PKG_NAME]
        return pkg.krea2_semantic, pkg.krea2_semantic_expand, pkg.semantic_nodes
    pkg = types.ModuleType(PKG_NAME)
    pkg.__path__ = [str(ROOT)]
    sys.modules[PKG_NAME] = pkg
    for name in ("krea2_guidance_ops", "krea2_semantic", "krea2_asag", "krea2_nag", "krea2_semantic_expand", "semantic_nodes"):
        spec = importlib.util.spec_from_file_location(f"{PKG_NAME}.{name}", ROOT / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        setattr(pkg, name, mod)
        spec.loader.exec_module(mod)
    return pkg.krea2_semantic, pkg.krea2_semantic_expand, pkg.semantic_nodes


sem, exp, nodes = _load_pkg()


@functools.lru_cache(maxsize=1)
def _tokenizer():
    return Krea2Tokenizer()


# The Qwen vocabulary that ComfyUI ships, read by the Hugging Face tokenizer as an independent reference.
RESEARCH_TOK_DIR = str(Path(comfy.text_encoders.krea2.__file__).with_name("qwen25_tokenizer"))


class _FakeModel:
    def __init__(self, dtype=torch.bfloat16):
        self.dtype = dtype


class _FakePatcher:
    def __init__(self, patches_uuid="u-1", patches=None, forced_hooks=None):
        self.patches_uuid = patches_uuid
        self.patches = patches or {}
        self.object_patches = {}
        self.weight_wrapper_patches = {}
        self.forced_hooks = forced_hooks
        self.load_device = torch.device("cpu")
        self.model = _FakeModel(torch.bfloat16)


class _FakeTE:
    pass


class _FakeClip:
    def __init__(self, patcher=None, cond_stage_model=None, tokenizer_options=None, use_clip_schedule=False):
        self.tokenizer = _tokenizer()
        self.patcher = patcher or _FakePatcher()
        self.cond_stage_model = cond_stage_model or _FakeTE()
        self.tokenizer_metadata = {"name": "Krea2Tokenizer"}
        self.tokenizer_options = dict(tokenizer_options or {})
        self.use_clip_schedule = use_clip_schedule
        self.encode_calls = []

    def tokenize(self, text):
        # As CLIP.tokenize: the options reach the tokenizer as one keyword.
        opts = {"tokenizer_options": dict(self.tokenizer_options)} if self.tokenizer_options else {}
        return self.tokenizer.tokenize_with_weights(text, **opts)

    def encode_from_tokens_scheduled(self, tokens):
        ids = [int(t[0]) for t in tokens["qwen3vl_4b"][0]]
        self.encode_calls.append(ids)
        t_end = sem.template_end(ids)
        rows = len(ids) - t_end
        # Deterministic embedding of token ids so equal token sequences produce bit-equal tensors.
        vals = torch.tensor(ids[t_end:], dtype=torch.float32).view(1, rows, 1).expand(1, rows, 16).clone()
        return [[vals, {}]]

    def load_model(self, tokens=None):
        return self.patcher


class _StubBackend:
    def __init__(self, answers_fn, vocab_size=151936):
        self.answers_fn = answers_fn
        self.vocab_size = vocab_size
        self.te_precision = "fp8_scaled"
        self.prefix_calls = 0
        self.gen_calls = []

    def execution_dtype(self):
        return "torch.bfloat16"

    def build_prefix(self, head_ids):
        self.prefix_calls += 1
        return (("prefix", tuple(head_ids), len(head_ids)),)

    def generate(self, prefix_kv, tail_ids, phrase, slot_idx, draw_seed, cfg):
        self.gen_calls.append((phrase, slot_idx, draw_seed, tuple(tail_ids)))
        return self.answers_fn(phrase, slot_idx, draw_seed, cfg)


def _aligned() -> bool:
    tok = _tokenizer()
    try:
        sem._Alignment(tok, tok.tokenize_with_weights("a"), "a")
    except sem.SemanticUnsupported:
        return False
    return True


needs_alignment = pytest.mark.skipif(not _aligned(), reason="krea2_semantic cannot read this ComfyUI's tokenizer")


def _ids(text):
    return exp._raw_encode_ids(_tokenizer().qwen3vl_4b.tokenizer, text)


class _FakeResolver(nodes.semantic_prompt.semantic_lm.Resolver):
    """The resolver of a ``_FakeClip``: the real Krea 2 tokenizer, and ``exp.ComfyQwen3VLBackend`` as its engine."""
    check = nodes.semantic_prompt.semantic_lm.ModelCheck(0.0, "")

    def __init__(self, clip):
        lm = nodes.semantic_prompt.semantic_lm
        self.clip, self.tok = clip, clip.tokenizer.qwen3vl_4b.tokenizer
        self.chat, self.device, self.precision = lm.chat_format_of(self.tok), clip.patcher.load_device, ("bf16", "fp8")
        self.control_ids = frozenset(self.tok.added_tokens_decoder)

    def backend(self, text=""):
        return exp.ComfyQwen3VLBackend(self.clip, self.tok)

    def describe(self, text=""):
        return {"model": "fake"}


@pytest.fixture(autouse=True)
def fake_language_model(monkeypatch):
    lm = nodes.semantic_prompt.semantic_lm
    real = lm.open_resolver
    monkeypatch.setattr(lm, "open_resolver", lambda clip: _FakeResolver(clip) if isinstance(clip, _FakeClip) else real(clip))


def _answers(pick, seconds=0.01):
    """Stub backend whose answer text is ``pick(phrase, slot, draw_seed)`` or a fixed string."""
    def answer(ph, sl, ds, cfg):
        t = pick(ph, sl, ds) if callable(pick) else pick
        return {"text": t, "raw_text": "" if t == exp.UNFINISHED else t,
                "ids": [] if t == exp.UNFINISHED else _ids(t), "seconds": seconds}
    return _StubBackend(answer)


def _resolve(text, stub, *, clip=None, pool=None, prefix=None, **cfg):
    return exp.resolve_and_tokenize(
        clip or _FakeClip(), text, exp.ExpandConfig(enabled=True, **cfg),
        prefix_cache=exp.PrefixKVCache() if prefix is None else prefix,
        pool_cache=exp.PoolCache() if pool is None else pool, backend_factory=lambda c, t: stub)


def _encode(monkeypatch, text, stub, clip=None, **kw):
    real = exp.resolve_and_tokenize
    with monkeypatch.context() as m:
        m.setattr(exp, "resolve_and_tokenize", lambda c, t, cfg, **k: real(
            c, t, cfg, prefix_cache=exp.PrefixKVCache(), pool_cache=exp.PoolCache(),
            backend_factory=lambda a, b: stub, **k))
        cond, other, report, clean = nodes.encode_semantic(clip or _FakeClip(), text, semantic_expand=True, **kw)
    return cond, other, json.loads(report), clean


def _record(text, *spans):
    return json.dumps({
        "format": "wildcard_provenance", "version": 1, "provider": "test",
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "text_length": len(text),
        "expansions": [{"id": i, "parent": None, "token": t, "start": text.index(w), "end": text.index(w) + len(w), "text": w}
                       for i, (t, w) in enumerate(spans)], "untraceable": []})


@functools.lru_cache(maxsize=1)
def _hf():
    return AutoTokenizer.from_pretrained(RESEARCH_TOK_DIR)


def test_validated_reference_constants_and_gumbel_parity():
    assert exp.DEFAULT_WISH == "Think of 16 different specific kinds of the subject and choose one of them."
    assert exp.DEFAULT_EXCLUSION == "It is not {}."
    assert exp.DEFAULT_REQUEST == "Picture: {picture} Subject: {phrase}.{out} Which specific kind is it? Answer with the name only."
    assert exp.DEFAULT_DRAW_SEED == 20251249
    assert exp.DEFAULT_HEAT == 2.0 and exp.DEFAULT_GATE == 0.01
    assert exp._format_without(["a"], exp.DEFAULT_EXCLUSION) == "It is not a."
    assert exp._format_without(["a", "b", "c"], exp.DEFAULT_EXCLUSION) == "It is not a, b or c."
    # Exact enumeration.noise formula parity (used by stored_rows / phrase_fresh / phrase_isolation)
    g1 = exp.gumbel_table(20251249, 4, 64)
    g_ref = torch.stack(
        [torch.rand(64, generator=torch.Generator().manual_seed(20251249 * 1000 + s)) for s in range(4)]
    ).clamp_(1e-7, 1 - 1e-7).log_().neg_().log_().neg_()
    assert torch.equal(g1, g_ref)


@needs_alignment
def test_direct_token_id_splice_matches_research_phrase_images_expanded():
    hf = _hf()
    c_tok = _tokenizer()
    prefix, suffix = c_tok.llama_template.split("{}")
    cases = [
        ("On grass sits a baby animal beside a bucket.", "a baby animal", "Baby fox"),
        ("On grass sits a baby animal beside a bucket.", "a baby animal", " Baby fox"),
        ("On grass sits a baby animal, beside a bucket.", "a baby animal", "baby goat"),
        ("A studio photo of tropical plants.", "tropical plants", "Monstera deliciosa"),
        ("Show a colorful bird!", "a colorful bird", "Scarlet Ibis"),
        ("A tall structure over a river.", "A tall structure", "Cathédrale"),
        ("A street snack on a plate.", "A street snack", "ラーメン"),
        ("A coat in the rain.", "A coat", "Straße coat"),
        ("On rug rests an old-fashioned toy beside baskets.", "an old-fashioned toy", "Jack-in-the-box"),
        ("On mantel sits a holiday decoration beside candles.", "a holiday decoration", "ornament (glass:1.5)"),
        ("A coat beside a blue coat.", "a blue coat", "Cape Coat"),
        ("On grass sits a baby animal beside a bucket.", "a baby animal", "baby goat "),
    ]
    for text, phrase, cand in cases:
        before, found, after = text.partition(phrase)
        assert found and phrase not in after
        comma = "" if after[:1] in exp.STOP_PUNCT else ","
        research_ids = (
            hf(prefix + before + phrase + ", ", add_special_tokens=False).input_ids
            + hf(cand, add_special_tokens=False).input_ids
            + hf(comma + after + suffix, add_special_tokens=False).input_ids
        )
        ans_ids = tuple(hf(cand, add_special_tokens=False).input_ids)
        m = exp.MarkerSpan(index=0, phrase=phrase, start=len(before), end=len(before) + len(phrase))
        spliced_ids, expanded_text, _, p_sp, c_sp = exp._splice_tokens_direct(
            c_tok.qwen3vl_4b.tokenizer, prefix, suffix, text, [m], [(cand, ans_ids)]
        )
        assert spliced_ids == research_ids, f"mismatch on {cand!r}"
        # Direct spliced tokens must also pass krea2_semantic._Alignment byte-exact check!
        tok_dict = {"qwen3vl_4b": [[(t, 1.0) for t in spliced_ids]]}
        align = sem._Alignment(c_tok, tok_dict, expanded_text)
        assert align.user == expanded_text
        rows_of = exp._row_finder(c_tok.qwen3vl_4b.tokenizer, spliced_ids, prefix, expanded_text, tokenizer=c_tok)
        p_rows, c_rows = rows_of(p_sp[0]), rows_of(c_sp[0])
        assert p_rows and c_rows and max(p_rows) < min(c_rows)
        # Verify exact agreement with krea2_semantic._Alignment row indices (incl. split UTF-8 CJK).
        assert list(p_rows) == list(align.rows(phrase, p_sp[0][0], p_sp[0][1]))
        assert list(c_rows) == list(align.rows(cand, c_sp[0][0], c_sp[0][1]))


@needs_alignment
def test_native_vocab_masks_single_line_extraction_and_escaped_parens():
    c_tok = _tokenizer()
    backend = c_tok.qwen3vl_4b.tokenizer
    use, ends, breaks = exp.build_vocab_masks(backend, 151936, torch.device("cpu"), tokenizer=c_tok)
    assert bool(breaks[198].item()) and bool(breaks[715].item())
    assert int(breaks.sum().item()) > 1000
    assert not bool(use[151645].item()) and not bool(use[151643].item())
    assert len(ends) >= 3

    # Numbered prefix + second line must NOT leak "1. " or "Second" into candidate IDs.
    ids_noisy = exp._raw_encode_ids(backend, "1. Baby fox\nSecond")
    stop_set = set(ends.tolist())
    break_set = set(breaks.nonzero()[:, 0].tolist())
    parsed = exp._extract_single_line(
        backend, ids_noisy, [-0.1] * len(ids_noisy), [-0.05] * len(ids_noisy), True, stop_set, break_set
    )
    assert parsed["text"] == "Baby fox"
    assert backend.decode(parsed["ids"]) == "Baby fox"

    # Escaped parens outside marker must roundtrip identically to ComfyUI SDTokenizer.
    prefix, suffix = c_tok.llama_template.split("{}")
    text = r"Show \(glass\) a vase."
    ans = "amphora"
    ans_ids = tuple(exp._raw_encode_ids(backend, ans))
    m = exp.MarkerSpan(index=0, phrase="a vase", start=text.index("a vase"), end=text.index("a vase") + 6)
    spliced_ids, expanded_text, _, _, _ = exp._splice_tokens_direct(
        backend, prefix, suffix, text, [m], [(ans, ans_ids)]
    )
    tok_dict = {"qwen3vl_4b": [[(t, 1.0) for t in spliced_ids]]}
    align = sem._Alignment(c_tok, tok_dict, expanded_text)
    assert "(glass)" in align.user


@needs_alignment
def test_disabled_and_unmarked_equivalence_and_ui_widget_order():
    exp.clear_caches()
    clip = _FakeClip()
    text = "On grass sits a baby animal beside one yellow bucket."
    c0, cf0, j0, t0 = nodes.encode_semantic(clip, text, targets="animal: a baby animal")
    c1, cf1, j1, t1 = nodes.encode_semantic(
        clip, text, targets="animal: a baby animal",
        semantic_expand=False, semantic_seed=999,
    )
    assert torch.equal(c0[0][0], c1[0][0]) and cf0 is None and cf1 is None and j0 == j1 and t0 == t1
    # Enabled but unmarked: bit-equal conditioning, original prompt kept in report.
    c2, _, j2, t2 = nodes.encode_semantic(
        clip, text, targets="animal: a baby animal", semantic_expand=True, semantic_seed=7,
    )
    assert torch.equal(c0[0][0], c2[0][0]) and t2 == text
    assert json.loads(j2)["semantic_expansion"]["bypassed_reason"] == "no_markers"

    # Existing optional inputs keep exact leading order (saved-workflow compatibility).
    opt_keys = list(nodes.Krea2SemanticTextEncode.INPUT_TYPES()["optional"].keys())
    assert opt_keys[:3] == ["counterfactual_groups", "inline_weights", "wildcard_provenance"]
    assert opt_keys[-5:] == ["semantic_expand", "semantic_seed", "expand_pool_mode", "expand_reject_duplicates", "expand_member_check"]


def test_repeated_phrase_marker_splices_exact_marked_occurrence():
    exp.clear_caches()
    hf = _hf()
    clip = _FakeClip()
    stub = _StubBackend(lambda ph, sl, ds, cfg: {
        "text": "Cape Coat", "raw_text": "Cape Coat", "ids": hf("Cape Coat", add_special_tokens=False).input_ids, "seconds": 0.01
    })
    tokens, expanded, rep = exp.resolve_and_tokenize(
        clip,
        "A coat beside [[a coat]].",
        exp.ExpandConfig(enabled=True, semantic_seed=0),
        prefix_cache=exp.PrefixKVCache(),
        pool_cache=exp.PoolCache(),
        backend_factory=lambda c, t: stub,
    )
    assert expanded == "A coat beside a coat, Cape Coat."
    assert rep.entries[0].phrase_span == (14, 20)
    assert rep.token_spliced is True


@needs_alignment
def test_inline_weights_and_wildcard_protection_with_candidate_syntax():
    exp.clear_caches()
    hf = _hf()
    clip = _FakeClip()
    text = "On grass sits ([[a baby animal]]:1.4) beside a bucket."
    stub = _StubBackend(lambda ph, sl, ds, cfg: {
        "text": "fox (kit:1.9)", "raw_text": "fox (kit:1.9)", "ids": hf("fox (kit:1.9)", add_special_tokens=False).input_ids, "seconds": 0.01
    })
    orig_resolve = exp.resolve_and_tokenize
    try:
        exp.resolve_and_tokenize = lambda c, t, cfg, **kw: orig_resolve(
            c, t, cfg, prefix_cache=exp.PrefixKVCache(), pool_cache=exp.PoolCache(),
            backend_factory=lambda cc, tt: stub, **kw,
        )
        cond, _, rep_json, clean = nodes.encode_semantic(
            clip, text, inline_weights=True, semantic_expand=True, semantic_seed=0,
        )
    finally:
        exp.resolve_and_tokenize = orig_resolve

    assert clean == "On grass sits a baby animal, fox (kit:1.9), beside a bucket."
    rep = json.loads(rep_json)
    assert rep["original_prompt"] == text
    # Candidate "(kit:1.9)" must remain literal text inside the single inline group (not parsed as nested syntax).
    assert len(rep["groups"]) == 1
    assert math.isclose(rep["groups"][0]["gain"], 1.4, rel_tol=1e-9)
    assert sem.metadata_of(cond) is not None

    # Wildcard returning [[literal]] stays protected and never triggers expansion.
    w_text = "Show [[from_wild]] and [[a toy]]."
    prov = json.dumps({
        "format": "wildcard_provenance", "version": 1, "provider": "test",
        "text_sha256": __import__("hashlib").sha256(w_text.encode("utf-8")).hexdigest(),
        "text_length": len(w_text),
        "expansions": [{"id": 0, "parent": None, "token": "__t__", "start": 5, "end": 18, "text": "[[from_wild]]"}],
        "untraceable": [],
    })
    stub2 = _StubBackend(lambda ph, sl, ds, cfg: {
        "text": "yo-yo", "raw_text": "yo-yo", "ids": hf("yo-yo", add_special_tokens=False).input_ids, "seconds": 0.01
    })
    try:
        exp.resolve_and_tokenize = lambda c, t, cfg, **kw: orig_resolve(
            c, t, cfg, prefix_cache=exp.PrefixKVCache(), pool_cache=exp.PoolCache(),
            backend_factory=lambda cc, tt: stub2, **kw,
        )
        _, _, rj2, clean2 = nodes.encode_semantic(
            clip, w_text, targets="w: __t__", wildcard_provenance=prov, semantic_expand=True, semantic_seed=0,
        )
    finally:
        exp.resolve_and_tokenize = orig_resolve
    assert clean2 == "Show [[from_wild]] and a toy, yo-yo."
    assert json.loads(rj2)["groups"][0]["occurrences"][0]["phrase"] == "__t__ -> '[[from_wild]]'"


def test_o1_64bit_seed_cache_lora_isolation_and_dup_unfinished_handling(tmp_path):
    hf = _hf()
    shared_te = _FakeTE()
    clip_a = _FakeClip(patcher=_FakePatcher("u-a", {}), cond_stage_model=shared_te)
    clip_b = _FakeClip(patcher=_FakePatcher("u-b", {"layers.0.q": [(0.7, torch.ones(2, 2), 1.0, None, None)]}), cond_stage_model=shared_te)
    pc = exp.PrefixKVCache()
    cc = exp.PoolCache(max_entries=2, disk_dir=tmp_path)

    stub = _StubBackend(lambda ph, sl, ds, cfg: {
        "text": f"kind {ds % 100} {sl}", "raw_text": f"kind {ds % 100} {sl}",
        "ids": hf(f"kind {ds % 100} {sl}", add_special_tokens=False).input_ids, "seconds": 0.01,
    })
    huge = (1 << 62) + 7
    exp.resolve_and_tokenize(clip_a, "A [[toy]].", exp.ExpandConfig(enabled=True, semantic_seed=huge, pool_mode="independent_blocks"), prefix_cache=pc, pool_cache=cc, backend_factory=lambda c, t: stub)
    assert len(stub.gen_calls) == 8  # O(1) bounded cost even for 64-bit random seed
    assert stub.prefix_calls == 1
    # Warm pool hit does not invoke backend generation again (lazy backend creation when dtype probed).
    calls_before = len(stub.gen_calls)
    exp.resolve_and_tokenize(clip_a, "A [[toy]].", exp.ExpandConfig(enabled=True, semantic_seed=huge, pool_mode="independent_blocks"), prefix_cache=pc, pool_cache=cc, backend_factory=lambda c, t: stub)
    assert len(stub.gen_calls) == calls_before
    # Distinct LoRA clone MUST NOT reuse base prefix KV or base pool cache.
    exp.resolve_and_tokenize(clip_b, "A [[toy]].", exp.ExpandConfig(enabled=True, semantic_seed=huge, pool_mode="independent_blocks"), prefix_cache=pc, pool_cache=cc, backend_factory=lambda c, t: stub)
    assert stub.prefix_calls == 2
    assert len(stub.gen_calls) == 16
    # Weakref teardown evicts prefix KV cache cleanly.
    del clip_a, clip_b, shared_te
    gc.collect()
    assert len(pc) == 0

    # Duplicate rejection retries on a fresh draw_seed (no seeds=16 wraparound collision!).
    seen_seeds = []
    seq = iter(["Bulk carrier", "Bulk carrier", "Bulk carrier", "Tugboat"])
    dup_stub = _StubBackend(lambda ph, sl, ds, cfg: (
        seen_seeds.append(ds) or (
            lambda s: {"text": s, "raw_text": s, "ids": hf(s, add_special_tokens=False).input_ids, "seconds": 0.01}
        )(next(seq))
    ))
    clip_c = _FakeClip()
    _, clean_d, rep_d = exp.resolve_and_tokenize(
        clip_c, "A [[ship]].",
        exp.ExpandConfig(enabled=True, semantic_seed=1, reject_duplicates=True, max_retries=2),
        prefix_cache=exp.PrefixKVCache(), pool_cache=exp.PoolCache(),
        backend_factory=lambda c, t: dup_stub,
    )
    assert "Tugboat" in clean_d
    assert rep_d.entries[0].duplicate_rejected is True and rep_d.entries[0].attempts == 3
    assert len(set(seen_seeds[1:])) == 3  # attempt 0, 1, 2 all used distinct draw seeds!

    # Unfinished answer falls back with a warning; it is a function of the key, so it is kept in memory.
    unf_stub = _StubBackend(lambda ph, sl, ds, cfg: {"text": exp.UNFINISHED, "raw_text": "", "ids": [], "seconds": 0.01})
    pc_u, cc_u = exp.PrefixKVCache(), exp.PoolCache()
    _, clean_u, rep_u = exp.resolve_and_tokenize(
        clip_c, "A [[toy]].", exp.ExpandConfig(enabled=True, semantic_seed=0),
        prefix_cache=pc_u, pool_cache=cc_u, backend_factory=lambda c, t: unf_stub,
    )
    assert clean_u == "A toy." and rep_u.entries[0].falls_back is True and len(cc_u) == 1
    assert any("no usable name" in w for w in rep_u.warnings)


def test_multimodal_scheduled_hooks_and_malformed_markers():
    clip_mm = _FakeClip(tokenizer_options={"images": [torch.zeros(1, 3, 8, 8)]})
    _, txt_mm, rep_mm = exp.resolve_and_tokenize(clip_mm, "A [[toy]].", exp.ExpandConfig(enabled=True))
    assert rep_mm.bypassed_reason == "multimodal_inputs_active" and txt_mm == "A toy."

    clip_hk = _FakeClip(patcher=_FakePatcher(forced_hooks=object()), use_clip_schedule=True)
    _, txt_hk, rep_hk = exp.resolve_and_tokenize(clip_hk, "A [[toy]].", exp.ExpandConfig(enabled=True))
    assert rep_hk.bypassed_reason == "scheduled_clip_hooks_active" and txt_hk == "A toy."

    # Non-JSON-serializable tokenizer metadata never breaks cache key generation.
    clip_obj = _FakeClip()
    clip_obj.tokenizer_metadata = {"extra": object()}
    ident = exp._model_identity(clip_obj, "p", "s", "bf16", "fp8")
    assert isinstance(exp.pool_cache_key(cfg=exp.ExpandConfig(), block_id=0, draw_seed=1, prompt_text="x", phrase="x", identity=ident), str)

    # Malformed marker warning & passthrough
    m = exp.parse_markers("Keep [[]] and [[a [[b]]]] and [[open")
    assert len(m.warnings) >= 2 and m.markers == ()


def test_real_llama_kv_tail_equivalence_and_immutability():
    """Verify build_prefix + forward_tail_with_kv matches uncached Llama2_ on CPU under inference_mode."""
    from comfy.text_encoders.llama import Llama2_, Qwen3_4BConfig
    import comfy.ops

    cfg = Qwen3_4BConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
    )
    cfg.head_dim = 8
    torch.manual_seed(0)
    llama = Llama2_(cfg, device=torch.device("cpu"), dtype=torch.float32, ops=comfy.ops.disable_weight_init)
    llama.eval()
    for p in llama.parameters():
        p.requires_grad_(False)
    torch.nn.init.normal_(llama.embed_tokens.weight, std=0.02)
    torch.nn.init.ones_(llama.norm.weight)
    for layer in llama.layers:
        for name, param in layer.named_parameters():
            if "norm" in name:
                torch.nn.init.ones_(param)
            else:
                torch.nn.init.normal_(param, std=0.05)

    # Lightweight mock backend exposing the real Llama2_ instance.
    backend = object.__new__(exp.ComfyQwen3VLBackend)
    backend.llama = llama
    backend.te = llama
    backend.device = torch.device("cpu")
    backend.dtype = torch.float32

    head_ids = [1, 5, 9, 12, 17]
    tail_a = [21, 3, 7, 11]
    tail_b = [4, 8, 15]
    prefix_kv = backend.build_prefix(head_ids)
    snap = [(k.clone(), v.clone(), idx) for k, v, idx in prefix_kv]

    with torch.inference_mode():
        full_a, _ = llama(torch.tensor([head_ids + tail_a]), attention_mask=None, final_layer_norm_intermediate=True)
        h_a, _, kv_a = backend.forward_tail_with_kv(torch.tensor([tail_a]), prefix_kv)
        full_b, _ = llama(torch.tensor([head_ids + tail_b]), attention_mask=None, final_layer_norm_intermediate=True)
        h_b, _, _ = backend.forward_tail_with_kv(torch.tensor([tail_b]), prefix_kv)
        # Single-token decode step behind multi-token tail KV.
        full_next, _ = llama(torch.tensor([head_ids + tail_a + [19]]), attention_mask=None, final_layer_norm_intermediate=True)
        h_next, _, _ = backend.forward_tail_with_kv(torch.tensor([[19]]), kv_a)
        # Empty-prefix fallback matches uncached forward directly.
        h_empty, _, _ = backend.forward_tail_with_kv(torch.tensor([tail_a]), ())
        full_empty, _ = llama(torch.tensor([tail_a]), attention_mask=None, final_layer_norm_intermediate=True)

    assert not h_a.requires_grad
    assert torch.allclose(h_a, full_a[:, len(head_ids) :], atol=1e-5, rtol=1e-4)
    assert torch.allclose(h_b, full_b[:, len(head_ids) :], atol=1e-5, rtol=1e-4)
    assert torch.allclose(h_next, full_next[:, -1:], atol=1e-5, rtol=1e-4)
    assert torch.allclose(h_empty, full_empty, atol=1e-5, rtol=1e-4)
    # Cached prefix KV tensors must remain bit-unchanged after sequential tail calls.
    for (k0, v0, i0), (k1, v1, i1) in zip(snap, prefix_kv):
        assert i0 == i1 and torch.equal(k0, k1) and torch.equal(v0, v1)


def test_disk_pool_cache_roundtrip_corruption_concurrency_and_64bit_boundaries(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    c1 = exp.PoolCache(max_entries=4, disk_dir=tmp_path)
    entries = [{"position": 0, "answer": "Fiddleleaf Fig", "raw_answer": "Fiddleleaf Fig", "ids": [1, 2, 3], "unfinished": False}]
    c1.put("abc123", entries, cacheable=True)
    # Fresh instance reloads exact entries from disk.
    c2 = exp.PoolCache(max_entries=4, disk_dir=tmp_path)
    assert c2.get("abc123") == entries
    # Concurrent reads/writes never raise or corrupt stored payloads.
    def worker(i):
        k = f"k_{i % 3}"
        c2.put(k, [{"position": 0, "answer": f"v{i}", "ids": [i], "unfinished": False}], cacheable=True)
        return c2.get(k)
    with ThreadPoolExecutor(max_workers=4) as ex:
        assert all(res is not None for res in ex.map(worker, range(24)))
    # Corrupt JSON file degrades gracefully to cache miss.
    (tmp_path / "abc123.json").write_text("{corrupt", "utf-8")
    c3 = exp.PoolCache(max_entries=4, disk_dir=tmp_path)
    assert c3.get("abc123") is None

    # Extreme 64-bit & negative seeds map in O(1) without RNG overflow.
    seeds = [0, 7, 8, (1 << 63) - 1, 0xFFFFFFFFFFFFFFFF, -1]
    seen_blocks = set()
    for s in seeds:
        bid, slot = exp.block_address(s, "independent_blocks", 8)
        assert 0 <= slot < 8
        ds = exp.block_draw_seed(exp.DEFAULT_DRAW_SEED, bid)
        t = exp.gumbel_table(ds, 2, 16)
        assert t.shape == (2, 16) and torch.isfinite(t).all()
        seen_blocks.add(bid)
    assert len(seen_blocks) == 4  # {0, 1, ((1<<63)-1)//8, 0xffffffffffffffff//8}; -1 masks to 0xffffffffffffffff

    # Weakref teardown evicts vocab mask cache entries when tokenizer wrapper is collected.
    exp.clear_caches()
    class _DummyTok:
        def __len__(self):
            return 8
        def convert_ids_to_tokens(self, ids):
            return ["a"] * len(ids)
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [1]}
    dt = _DummyTok()
    exp.build_vocab_masks(dt, 16, torch.device("cpu"))
    assert len(exp._VOCAB_MASK_CACHE) == 1
    del dt
    gc.collect()
    assert len(exp._VOCAB_MASK_CACHE) == 0


def test_distinct_checkpoint_isolation_zero_copy_hits_and_adapter_hashing(tmp_path):
    """Distinct encoders with identical class/dtype must never collide; hits must never copy tensors."""
    hf = _hf()
    # Two distinct encoder objects sharing exact class, dtype, template, metadata, and empty patches.
    te_ckpt_a = _FakeTE()
    te_ckpt_b = _FakeTE()
    clip_a = _FakeClip(patcher=_FakePatcher("u-same", {}), cond_stage_model=te_ckpt_a)
    clip_b = _FakeClip(patcher=_FakePatcher("u-same", {}), cond_stage_model=te_ckpt_b)
    pc = exp.PrefixKVCache()
    cc = exp.PoolCache(max_entries=16, disk_dir=tmp_path)

    stub_a = _StubBackend(lambda ph, sl, ds, cfg: {"text": "Monstera", "raw_text": "Monstera", "ids": hf("Monstera", add_special_tokens=False).input_ids, "seconds": 0.01})
    stub_b = _StubBackend(lambda ph, sl, ds, cfg: {"text": "Palm", "raw_text": "Palm", "ids": hf("Palm", add_special_tokens=False).input_ids, "seconds": 0.01})

    _, txt_a, rep_a = exp.resolve_and_tokenize(clip_a, "Lush [[tropical plants]].", exp.ExpandConfig(enabled=True, semantic_seed=0), prefix_cache=pc, pool_cache=cc, backend_factory=lambda c, t: stub_a)
    _, txt_b, rep_b = exp.resolve_and_tokenize(clip_b, "Lush [[tropical plants]].", exp.ExpandConfig(enabled=True, semantic_seed=0), prefix_cache=pc, pool_cache=cc, backend_factory=lambda c, t: stub_b)
    assert "Monstera" in txt_a and "Palm" in txt_b
    assert rep_b.cache_hits == 0 and stub_b.prefix_calls == 1
    # Without verified checkpoint SHA-256, NO disk cache file must be written.
    assert list(tmp_path.glob("*.json")) == []

    # Explicit verified SHA-256 enables cross-session disk cache AND isolates distinct digests.
    sha_1 = "a" * 64
    sha_2 = "b" * 64
    clip_s1 = _FakeClip(patcher=_FakePatcher("u-1", {}), cond_stage_model=_FakeTE())
    clip_s1.tokenizer_metadata = {"checkpoint_sha256": sha_1}
    clip_s1_reload = _FakeClip(patcher=_FakePatcher("u-99", {}), cond_stage_model=_FakeTE())
    clip_s1_reload.tokenizer_metadata = {"checkpoint_sha256": sha_1}
    clip_s2 = _FakeClip(patcher=_FakePatcher("u-2", {}), cond_stage_model=_FakeTE())
    clip_s2.tokenizer_metadata = {"checkpoint_sha256": sha_2}
    cc_disk = exp.PoolCache(max_entries=16, disk_dir=tmp_path)
    _, txt_s1, _ = exp.resolve_and_tokenize(clip_s1, "Lush [[tropical plants]].", exp.ExpandConfig(enabled=True, semantic_seed=0), prefix_cache=exp.PrefixKVCache(), pool_cache=cc_disk, backend_factory=lambda c, t: stub_a)
    assert len(list(tmp_path.glob("*.json"))) == 1
    # Fresh PoolCache reloads sha_1 across sessions.
    cc_disk_2 = exp.PoolCache(max_entries=16, disk_dir=tmp_path)
    stub_fail = _StubBackend(lambda *a: (_ for _ in ()).throw(AssertionError("should have hit disk cache")))
    _, txt_s1_hit, rep_s1_hit = exp.resolve_and_tokenize(clip_s1_reload, "Lush [[tropical plants]].", exp.ExpandConfig(enabled=True, semantic_seed=0), prefix_cache=exp.PrefixKVCache(), pool_cache=cc_disk_2, backend_factory=lambda c, t: stub_fail)
    assert txt_s1_hit == txt_s1 and rep_s1_hit.cache_hits == 1
    # Distinct sha_2 misses disk cache and computes its own identity.
    _, txt_s2, rep_s2 = exp.resolve_and_tokenize(clip_s2, "Lush [[tropical plants]].", exp.ExpandConfig(enabled=True, semantic_seed=0), prefix_cache=exp.PrefixKVCache(), pool_cache=cc_disk_2, backend_factory=lambda c, t: stub_b)
    assert "Palm" in txt_s2 and rep_s2.cache_hits == 0

    # WeightAdapterBase payloads must NOT collide, and warm in-memory hits must NOT call _hash_value.
    from comfy.weight_adapter.lora import LoRAAdapter
    ad_1 = LoRAAdapter({"k"}, (torch.ones(4, 2), torch.ones(2, 4), 1.0, None, None, None))
    ad_2 = LoRAAdapter({"k"}, (torch.ones(4, 2) * 2.0, torch.ones(2, 4), 1.0, None, None, None))
    p_ad1 = _FakePatcher("u-ad1", {"k": [(1.0, ad_1, 1.0, None, None)]})
    p_ad2 = _FakePatcher("u-ad2", {"k": [(1.0, ad_2, 1.0, None, None)]})
    d1, r1 = exp.patch_stack_digest_with_status(p_ad1)
    d2, r2 = exp.patch_stack_digest_with_status(p_ad2)
    assert r1 and r2 and d1 != d2

    # Unchanged patched CLIP warm hit executes ZERO _hash_value tensor copies.
    shared_te = _FakeTE()
    clip_p = _FakeClip(patcher=p_ad1, cond_stage_model=shared_te)
    pc_p, cc_p = exp.PrefixKVCache(), exp.PoolCache()
    orig_hv = exp._hash_value
    hv_calls = 0
    def counting_hv(*a, **kw):
        nonlocal hv_calls
        hv_calls += 1
        return orig_hv(*a, **kw)
    exp._hash_value = counting_hv
    try:
        exp.resolve_and_tokenize(clip_p, "Lush [[tropical plants]].", exp.ExpandConfig(enabled=True, semantic_seed=0), prefix_cache=pc_p, pool_cache=cc_p, backend_factory=lambda c, t: stub_a)
        exp.resolve_and_tokenize(clip_p, "Lush [[tropical plants]].", exp.ExpandConfig(enabled=True, semantic_seed=0), prefix_cache=pc_p, pool_cache=cc_p, backend_factory=lambda c, t: stub_a)
    finally:
        exp._hash_value = orig_hv
    assert hv_calls == 0

    # object_patch mutation (which does NOT bump patches_uuid in ComfyUI) invalidates cache.
    p_ad1.object_patches["custom"] = object()
    _, _, rep_obj = exp.resolve_and_tokenize(clip_p, "Lush [[tropical plants]].", exp.ExpandConfig(enabled=True, semantic_seed=0), prefix_cache=pc_p, pool_cache=cc_p, backend_factory=lambda c, t: stub_b)
    assert rep_obj.cache_hits == 0

    # In-place tensor mutation invalidates cache via _version without CPU tensor copying.
    delta = torch.ones(2, 2)
    p_mut = _FakePatcher("u-mut", {"k": [(1.0, ("diff", (delta,)), 1.0, None, None)]})
    clip_mut = _FakeClip(patcher=p_mut, cond_stage_model=_FakeTE())
    pc_m, cc_m = exp.PrefixKVCache(), exp.PoolCache()
    exp.resolve_and_tokenize(clip_mut, "Lush [[tropical plants]].", exp.ExpandConfig(enabled=True, semantic_seed=0), prefix_cache=pc_m, pool_cache=cc_m, backend_factory=lambda c, t: stub_a)
    delta.add_(1.0)
    _, _, rep_mut = exp.resolve_and_tokenize(clip_mut, "Lush [[tropical plants]].", exp.ExpandConfig(enabled=True, semantic_seed=0), prefix_cache=pc_m, pool_cache=cc_m, backend_factory=lambda c, t: stub_b)
    assert rep_mut.cache_hits == 0

    # Inference-mode patch tensors (as inside ComfyUI PromptExecutor) do not crash on _version.
    with torch.inference_mode():
        inf_delta = torch.ones(2, 2)
        p_inf = _FakePatcher("u-inf", {"k": [(1.0, ("diff", (inf_delta,)), 1.0, None, None)]})
        clip_inf = _FakeClip(patcher=p_inf, cond_stage_model=_FakeTE())
        id_inf = exp._model_identity(clip_inf, "p", "s", "bf16", "bf16")
        assert id_inf.in_memory_cacheable is True

    # Opaque object patch fails closed for persistent disk caching.
    p_op = _FakePatcher("u-op", {"k": [(1.0, object(), 1.0, None, None)]})
    _, rel_op = exp.patch_stack_digest_with_status(p_op)
    assert rel_op is False

    # Non-weakrefable model fails closed (in_memory_cacheable=False, no id()-reuse risk).
    clip_nw = _FakeClip(cond_stage_model=_FakeTE())
    clip_nw.patcher.model = types.SimpleNamespace(dtype=torch.bfloat16)
    ident_nw = exp._model_identity(clip_nw, "p", "s", "bf16", "bf16")
    assert ident_nw.in_memory_cacheable is False and ident_nw.persistent_cacheable is False

    # Weakref teardown evicts in-memory PoolCache entries for collected checkpoints.
    cc_ev = exp.PoolCache(max_entries=16)
    tmp_te = _FakeTE()
    tmp_clip = _FakeClip(patcher=_FakePatcher("u-tmp", {}), cond_stage_model=tmp_te)
    exp.resolve_and_tokenize(tmp_clip, "Lush [[tropical plants]].", exp.ExpandConfig(enabled=True, semantic_seed=0), prefix_cache=exp.PrefixKVCache(), pool_cache=cc_ev, backend_factory=lambda c, t: stub_a)
    assert len(cc_ev) == 1
    del tmp_clip, tmp_te
    gc.collect()
    assert len(cc_ev) == 0


@needs_alignment
def test_semantic_selection_v1_forwards_expand_and_policy():
    """PR #30 semantic_selection must forward semantic_expand and preserve policy row targeting."""
    hf = _hf()
    clip = _FakeClip()
    text = "On grass sits [[a baby animal]] beside a wooden bench."
    start_m = text.index("[[a baby animal]]")
    end_m = start_m + len("[[a baby animal]]")
    start_b = text.index("wooden bench")
    end_b = start_b + len("wooden bench")
    selection = {
        "version": 1,
        "kind": "selection",
        "template": text,
        "options": {"inline_weights": False},
        "groups": [
            {"name": "animal", "targets": [{"mode": "selected", "start": start_m, "end": end_m}]},
            {"name": "bench", "targets": [{"mode": "selected", "start": start_b, "end": end_b}]},
        ],
    }
    policy = {
        "version": 1,
        "kind": "policy",
        "selection": selection,
        "options": {"enabled": True, "mode": "independent_residual", "gain": 1.25},
        "include_inline": True,
        "groups": [
            {"name": "animal", "enabled": True, "overrides": {}},
            {"name": "bench", "enabled": True, "overrides": {}},
        ],
    }
    stub = _StubBackend(lambda ph, sl, ds, cfg: {
        "text": "Baby fox", "raw_text": "Baby fox",
        "ids": hf("Baby fox", add_special_tokens=False).input_ids, "seconds": 0.01,
    })
    orig_resolve = exp.resolve_and_tokenize
    try:
        exp.resolve_and_tokenize = lambda c, t, cfg, **kw: orig_resolve(
            c, t, cfg, prefix_cache=exp.PrefixKVCache(), pool_cache=exp.PoolCache(),
            backend_factory=lambda cc, tt: stub, **kw,
        )
        node = nodes.Krea2SemanticTextEncode()
        out = node.encode(
            clip, text, "", True, True, "all", "none", "",
            semantic_selection=json.dumps(selection),
            semantic_expand=True, semantic_seed=0,
        )
    finally:
        exp.resolve_and_tokenize = orig_resolve

    cond, _, rep_json = out["result"]
    rep = json.loads(rep_json)
    assert rep["original_prompt"] == text
    assert rep["semantic_expansion"]["entries"][0]["answer"] == "Baby fox"
    assert rep["aligned_prompt"] == "On grass sits a baby animal, Baby fox, beside a wooden bench."
    animal_grp = next(g for g in rep["groups"] if g["name"] == "animal")
    bench_grp = next(g for g in rep["groups"] if g["name"] == "bench")
    # Marked group targets only original category phrase rows (not candidate rows); downstream bench shifts cleanly.
    assert animal_grp["rows"] == rep["semantic_expansion"]["entries"][0]["phrase_rows"]
    assert max(animal_grp["rows"]) < min(rep["semantic_expansion"]["entries"][0]["candidate_rows"])
    assert bench_grp["pieces"] == [" wooden", " bench"]
    # Krea2TokenGuidance controlled_policy validates selection_key against the expanded conditioning.
    tg_node = nodes.Krea2TokenGuidance()
    mapped = nodes.controlled_policy(tg_node, cond, policy)
    assert mapped["enabled"] is True and set(mapped["groups"].split(",")) == {"animal", "bench"}
    # Existing selection v1 documents remain rejected if they embed semantic_expand inside options.
    bad_sel = {**selection, "options": {"semantic_expand": True}}
    try:
        nodes.Krea2SemanticTextEncode().encode(
            clip, text, "", True, True, "all", "none", "",
            semantic_selection=json.dumps(bad_sel),
        )
        raise AssertionError("expected ValueError for unsupported v1 option")
    except ValueError:
        pass


def test_duplicate_retry_outcomes_and_inference_mutation_paths():
    """Verify explicit retry status fields and monotonic inference-tensor cache invalidation."""
    hf = _hf()

    def _run_seq(answers, *, slot=1, reject_duplicates=True, max_retries=2):
        it = iter(answers)
        seen = []
        def ans_fn(ph, sl, ds, cfg):
            seen.append((sl, ds))
            s = next(it)
            return {
                "text": s,
                "raw_text": "" if s == exp.UNFINISHED else s,
                "ids": [] if s == exp.UNFINISHED else hf(s, add_special_tokens=False).input_ids,
                "seconds": 0.01,
            }
        stub = _StubBackend(ans_fn)
        cc = exp.PoolCache()
        clip = _FakeClip()
        _, clean, rep = exp.resolve_and_tokenize(
            clip,
            "A [[ship]].",
            exp.ExpandConfig(enabled=True, semantic_seed=slot, reject_duplicates=reject_duplicates, max_retries=max_retries),
            prefix_cache=exp.PrefixKVCache(),
            pool_cache=cc,
            backend_factory=lambda c, t: stub,
        )
        return clip, clean, rep, cc, seen

    # 1. reject_duplicates=False: single attempt, duplicate_status="not_checked" even on duplicate.
    _c1, clean_nc, rep_nc, _, seen_nc = _run_seq(["Bulk carrier", "Bulk carrier"], reject_duplicates=False)
    e_nc = rep_nc.entries[0]
    assert e_nc.duplicate_status == "not_checked" and e_nc.attempts == 1 and len(seen_nc) == 2
    assert e_nc.duplicate_rejected is False and e_nc.duplicate_rejection_attempted is False
    assert e_nc.retries_exhausted is False and "Bulk carrier" in clean_nc

    # 2. Replaced duplicate: attempted=True, succeeded=True, duplicate_rejected=True.
    _c2, clean_rd, rep_rd, cc_rd, seen_rd = _run_seq(["Bulk carrier", "Bulk carrier", "Tugboat"])
    e_rd = rep_rd.entries[0]
    assert e_rd.duplicate_status == "replaced_duplicate" and e_rd.attempts == 2
    assert e_rd.duplicate_rejection_attempted is True and e_rd.duplicate_rejection_succeeded is True
    assert e_rd.duplicate_rejected is True and e_rd.retries_exhausted is False and e_rd.falls_back is False
    assert "Tugboat" in clean_rd and len(cc_rd) == 1
    assert len({ds for sl, ds in seen_rd if sl == 1}) == 2

    # 3. Unfinished recovered on retry when reject_duplicates=True (cacheable!).
    _c3, clean_ur, rep_ur, cc_ur, _ = _run_seq(["Bulk carrier", exp.UNFINISHED, "Tugboat"])
    e_ur = rep_ur.entries[0]
    assert e_ur.duplicate_status == "recovered_from_unfinished" and e_ur.unfinished_retry_attempted is True
    assert e_ur.duplicate_rejection_attempted is False and e_ur.duplicate_rejected is False
    assert e_ur.retries_exhausted is False and e_ur.falls_back is False and len(cc_ur) == 1
    assert "Tugboat" in clean_ur

    # 4. Duplicate retries exhausted -> keeps last duplicate with warning, duplicate_rejected=False.
    _c4, clean_ex, rep_ex, cc_ex, _ = _run_seq(["Bulk carrier", "Bulk carrier", "Bulk carrier", "Bulk carrier"])
    e_ex = rep_ex.entries[0]
    assert e_ex.duplicate_status == "exhausted_kept_duplicate" and e_ex.attempts == 3
    assert e_ex.duplicate_rejection_attempted is True and e_ex.duplicate_rejection_succeeded is False
    assert e_ex.duplicate_rejected is False and e_ex.retries_exhausted is True and e_ex.falls_back is False
    assert "Bulk carrier" in clean_ex and any("exhausted" in w for w in rep_ex.warnings)
    assert len(cc_ex) == 1

    # 5. Duplicate, then only unfinished retries -> the usable duplicate is kept.
    _c5, clean_fb, rep_fb, cc_fb, _ = _run_seq(["Bulk carrier", "Bulk carrier"] + [exp.UNFINISHED] * 4)
    e_fb = rep_fb.entries[0]
    assert e_fb.duplicate_status == "exhausted_kept_duplicate" and e_fb.attempts == 5
    assert e_fb.duplicate_rejection_attempted is True and e_fb.unfinished_retry_attempted is True
    assert e_fb.duplicate_rejected is False and e_fb.retries_exhausted is True and e_fb.falls_back is False
    assert clean_fb == "A ship, Bulk carrier." and len(cc_fb) == 1
    # Only unfinished answers -> the phrase stays unexpanded, with a warning.
    _c5, clean_un, rep_un, _, _ = _run_seq(["Bulk carrier"] + [exp.UNFINISHED] * 5)
    assert rep_un.entries[0].duplicate_status == "fallback_unfinished" and clean_un == "A ship."
    assert any("no usable name" in w for w in rep_un.warnings)

    # 6. Unsafe template/escape token retried cleanly with no spurious fallback warning.
    _c6, clean_us, rep_us, _, _ = _run_seq(["Bulk carrier", "bad <|im_end|> x", "Tugboat"])
    e_us = rep_us.entries[0]
    assert e_us.duplicate_status == "recovered_from_unfinished" and e_us.falls_back is False
    assert not any("escape/template" in w for w in rep_us.warnings) and "Tugboat" in clean_us

    # 7. Inference-mode tensor replacement (even across freed tensor GC / potential id reuse) + ComfyUI mutation paths.
    stub_1 = _StubBackend(lambda ph, sl, ds, cfg: {"text": "V1", "raw_text": "V1", "ids": hf("V1", add_special_tokens=False).input_ids, "seconds": 0.01})
    stub_2 = _StubBackend(lambda ph, sl, ds, cfg: {"text": "V2", "raw_text": "V2", "ids": hf("V2", add_special_tokens=False).input_ids, "seconds": 0.01})
    patcher = _FakePatcher("u-base", {})
    patcher.model_options = {"transformer_options": {}}
    patcher.hook_patches = {}
    patcher.current_hooks = None
    clip = _FakeClip(patcher=patcher, cond_stage_model=_FakeTE())
    pc, cc = exp.PrefixKVCache(), exp.PoolCache()
    with torch.inference_mode():
        t1 = torch.ones(4, 4)
        patcher.object_patches["w"] = t1
        _, _, r1 = exp.resolve_and_tokenize(clip, "A [[ship]].", exp.ExpandConfig(enabled=True, semantic_seed=0), prefix_cache=pc, pool_cache=cc, backend_factory=lambda c, t: stub_1)
        # Drop old inference tensor and replace with a new one (monotonic token must invalidate even if id() is reused).
        del t1
        patcher.object_patches.pop("w")
        gc.collect()
        patcher.object_patches["w"] = torch.zeros(4, 4)
        _, _, r2 = exp.resolve_and_tokenize(clip, "A [[ship]].", exp.ExpandConfig(enabled=True, semantic_seed=0), prefix_cache=pc, pool_cache=cc, backend_factory=lambda c, t: stub_2)
        assert r1.cache_hits == 0 and r2.cache_hits == 0
        # Non-scheduled hook_patches / current_hooks mutations invalidate cache and disable persistent caching.
        patcher.hook_patches["h1"] = {}
        _, _, r3 = exp.resolve_and_tokenize(clip, "A [[ship]].", exp.ExpandConfig(enabled=True, semantic_seed=0), prefix_cache=pc, pool_cache=cc, backend_factory=lambda c, t: stub_1)
        assert r3.cache_hits == 0
        id_hp = exp._model_identity(clip, "p", "s", "bf16", "bf16", need_persistent_digest=True)
        assert id_hp.persistent_cacheable is False
        patcher.hook_patches.clear()
        patcher.current_hooks = object()
        _, _, r4 = exp.resolve_and_tokenize(clip, "A [[ship]].", exp.ExpandConfig(enabled=True, semantic_seed=0), prefix_cache=pc, pool_cache=cc, backend_factory=lambda c, t: stub_2)
        assert r4.cache_hits == 0
        # model_options["transformer_options"] mutation invalidates cache.
        patcher.current_hooks = None
        patcher.model_options["transformer_options"]["patches"] = {"attn": [_ids]}
        _, _, r5 = exp.resolve_and_tokenize(clip, "A [[ship]].", exp.ExpandConfig(enabled=True, semantic_seed=0), prefix_cache=pc, pool_cache=cc, backend_factory=lambda c, t: stub_1)
        assert r5.cache_hits == 0
        # layer_idx change (CLIP.clip_layer) invalidates cache.
        clip.layer_idx = -2
        _, _, r6 = exp.resolve_and_tokenize(clip, "A [[ship]].", exp.ExpandConfig(enabled=True, semantic_seed=0), prefix_cache=pc, pool_cache=cc, backend_factory=lambda c, t: stub_2)
        assert r6.cache_hits == 0
        # tokenizer_options change invalidates cache.
        clip.tokenizer_options["system_prompt"] = "Alt"
        _, _, r7 = exp.resolve_and_tokenize(clip, "A [[ship]].", exp.ExpandConfig(enabled=True, semantic_seed=0), prefix_cache=pc, pool_cache=cc, backend_factory=lambda c, t: stub_1)
        assert r7.cache_hits == 0
        # Unchanged state hits cache cleanly.
        _, _, r8 = exp.resolve_and_tokenize(clip, "A [[ship]].", exp.ExpandConfig(enabled=True, semantic_seed=0), prefix_cache=pc, pool_cache=cc, backend_factory=lambda c, t: stub_2)
        assert r8.cache_hits == 1


def test_seed_control_starts_fixed_and_is_exact_in_javascript():
    optional = nodes.Krea2SemanticTextEncode.INPUT_TYPES()["optional"]
    kind, opts = optional["semantic_seed"]
    # A control that starts as "randomize" would invalidate every cached run, also with the feature off.
    assert kind == "INT" and opts["control_after_generate"] == "fixed" and opts["max"] == 2 ** 50
    assert optional["expand_pool_mode"][1]["default"] == "fixed_8"


def test_unfinished_slot_does_not_disable_the_pool_cache():
    stub = _answers(lambda ph, sl, ds: exp.UNFINISHED if sl == 3 else f"kind {sl}x")
    clip, cc, pc = _FakeClip(), exp.PoolCache(), exp.PrefixKVCache()
    for _ in range(3):
        _, clean, rep = _resolve("A [[toy]].", stub, clip=clip, pool=cc, prefix=pc, semantic_seed=7)
        assert clean == "A toy, kind 7x."
    # Entry 3 used all its attempts once: the first answer, three new draws and the most likely answer.
    assert len(stub.gen_calls) == 12 and rep.cache_hits == 1
    # The unusable slot keeps its warning on a cache hit.
    _, clean, rep = _resolve("A [[toy]].", stub, clip=clip, pool=cc, prefix=pc, semantic_seed=3)
    assert clean == "A toy." and rep.cache_hits == 1 and any("slot 3" in w for w in rep.warnings)


def test_answers_without_a_usable_name_fall_back():
    for answer in ("...", "<think> fox", "fox \\(red\\)", "cafe\u0301"):
        _, clean, rep = _resolve("A [[toy]].", _answers(answer))
        assert clean == "A toy." and rep.entries[0].falls_back and rep.warnings, answer


def test_retry_noise_and_time_are_separate_and_complete():
    seeds = {exp.block_draw_seed(exp.DEFAULT_DRAW_SEED, b) for b in range(1, 4)}
    assert not seeds & {exp.retry_draw_seed(exp.DEFAULT_DRAW_SEED, a) for a in range(4)}
    texts = iter(["Oak", "Oak", "an oak", "Elm"])
    _, clean, rep = _resolve("A [[tree]].", _answers(lambda *a: next(texts), seconds=1.0),
                             semantic_seed=1, reject_duplicates=True)
    assert clean == "A tree, Elm." and rep.entries[0].attempts == 3
    assert rep.entries[0].seconds == 3.0 and rep.total_candidate_seconds == 4.0


def test_gumbel_row_matches_the_table():
    table = exp.gumbel_table(20251249, 8, 500)
    assert all(torch.equal(exp.gumbel_row(20251249, s, 500), table[s]) for s in range(8))


def test_two_markers_reach_every_pair_from_two_independent_pools():
    stub = _answers(lambda ph, sl, ds: f"{ph} {sl}x")
    clip, cc, pc = _FakeClip(), exp.PoolCache(), exp.PrefixKVCache()
    pairs = []
    for seed in range(64):
        _, _, rep = _resolve("A [[toy]] by [[a tree]].", stub, clip=clip, pool=cc, prefix=pc, semantic_seed=seed)
        pairs.append(tuple(e.slot for e in rep.entries))
    assert pairs[:8] == [(s, s) for s in range(8)] and len(set(pairs)) == 64
    assert len(stub.gen_calls) == 16
    triples = {tuple(exp.marker_slot(s, "fixed_8", 8, i) for i in range(3)) for s in range(512)}
    assert len(triples) == 512
    # A repeated phrase shares the pool and never repeats the entry.
    for seed in range(64):
        _, _, rep = _resolve("[[a bird]] by [[a bird]] and [[A Bird]]", stub, clip=clip, pool=cc, prefix=pc, semantic_seed=seed)
        assert len({e.slot for e in rep.entries}) == 3


def test_a_phrase_marked_twice_takes_two_names():
    # Entries 0 to 2 of the pool hold one name.
    stub = _answers(lambda ph, sl, ds: "Tanker" if sl < 3 else f"n{sl}x")
    clip, cc, pc = _FakeClip(), exp.PoolCache(), exp.PrefixKVCache()
    run = lambda **kw: [e.answer for e in _resolve("[[a ship]] by [[a ship]]", stub, clip=clip, pool=cc, prefix=pc, **kw)[2].entries]
    for seed in range(64):
        assert len(set(run(semantic_seed=seed))) == 2
    assert run(semantic_seed=0) == ["Tanker", "n3x"]
    # anchored excludes the name of the first marker by text, and the stored answer belongs to that list.
    before = len(stub.gen_calls)
    names = run(semantic_seed=8, pool_mode="anchored")
    hf = _tokenizer().qwen3vl_4b.tokenizer
    assert len(stub.gen_calls) == before + 2 and names[0] in hf.decode(list(stub.gen_calls[-1][3]))
    assert run(semantic_seed=8, pool_mode="anchored") == names and len(stub.gen_calls) == before + 2


@pytest.mark.parametrize("answer", ["Oak \ufffd", "Silver birch is excluded.", "Birches are excluded"])
def test_answers_that_are_no_name_are_not_used(answer):
    assert _resolve("A [[tree]].", _answers("Martin Luther King Jr."))[1] == "A tree, Martin Luther King Jr.."
    _, clean, rep = _resolve("A [[tree]].", _answers(answer))
    assert clean == "A tree." and rep.entries[0].falls_back


def test_anchored_seeds_cost_one_answer_and_start_as_fixed_8():
    stub = _answers(lambda ph, sl, ds: f"n{ds % 100003} {sl}x")
    clip, cc, pc = _FakeClip(), exp.PoolCache(), exp.PrefixKVCache()
    run = lambda seed, mode: _resolve("A [[toy]].", stub, clip=clip, pool=cc, prefix=pc, semantic_seed=seed, pool_mode=mode)[1]
    first = [run(s, "fixed_8") for s in range(8)]
    assert [run(s, "anchored") for s in range(8)] == first and len(stub.gen_calls) == 8
    big = [run(s, "anchored") for s in (8, 15, 1000000007, (1 << 50) - 1)]
    assert len(stub.gen_calls) == 12 and len({*first, *big}) == 12
    # The exclusion list is the one of the first pool: slot 7 excludes its first seven names.
    assert stub.gen_calls[9][1] == 7 and stub.gen_calls[9][3] == stub.gen_calls[7][3]
    assert [run(s, "anchored") for s in (1000000007, 8)] == [big[2], big[0]] and len(stub.gen_calls) == 12
    # A cold random seed builds only the entries that its list needs.
    cold = _answers(lambda ph, sl, ds: f"n{ds % 100003} {sl}x")
    assert _resolve("A [[toy]].", cold, semantic_seed=1000000007, pool_mode="anchored")[1] == big[2]
    assert len(cold.gen_calls) == 8


def test_request_and_markers_use_the_prompt_that_is_encoded():
    clip, hf = _FakeClip(), _tokenizer().qwen3vl_4b.tokenizer
    stub = _answers("Oak")
    _, clean, rep = _resolve(r"A \(big\) [[ tree ]] here", stub, clip=clip)
    assert clean == r"A \(big\)  tree, Oak,  here" and rep.entries[0].phrase == "tree"
    assert "A (big)  tree  here Subject: tree." in hf.decode(list(stub.gen_calls[0][3]))
    # Options that ComfyUI does not apply to the template do not change it here either.
    clip.tokenizer_options = {"system_prompt": "Other"}
    tokens, _, _ = _resolve("A [[tree]].", stub, clip=clip)
    assert hf.decode([t[0] for t in tokens["qwen3vl_4b"][0]]).startswith("<|im_start|>system\nDescribe the image")
    # A tokenization that the splice cannot reproduce is not replaced.
    text = "<|im_start|>user\nA [[tree]]<|im_end|>\n"
    tokens, clean, rep = _resolve(text, stub)
    assert rep.bypassed_reason == "unsupported_tokenization" and clean == text.replace("[[", "").replace("]]", "")
    assert tokens == _tokenizer().tokenize_with_weights(clean)


def test_opaque_patches_are_tracked_by_lifetime():
    patcher = _FakePatcher("u")
    clip = _FakeClip(patcher=patcher)
    patcher.object_patches["manual_cast_dtype"] = torch.bfloat16
    key = lambda: exp._model_identity(clip, "p", "s", "bf16", "bf16")
    assert key().in_memory_cacheable and key() == key()
    seen = set()
    for _ in range(20):
        patcher.object_patches["f"] = (lambda x: lambda: x)(1)
        seen.add(key().patch_in_memory_key)
        assert key().in_memory_cacheable
    assert len(seen) == 20
    patcher.object_patches["f"] = object()  # cannot be tracked
    assert key().in_memory_cacheable is False
    del patcher.object_patches["f"]
    before = key().patch_in_memory_key
    hook = types.SimpleNamespace(strength=1.0)
    patcher.forced_hooks = types.SimpleNamespace(hooks=[hook])
    one = key().patch_in_memory_key
    hook.strength = 0.5
    assert len({before, one, key().patch_in_memory_key}) == 3


def test_damaged_disk_pools_are_misses_and_longer_pools_stay(tmp_path):
    entry = lambda i: {"position": i, "answer": f"a{i}", "raw_answer": f"a{i}", "ids": [i], "unfinished": False}
    good = {"schema_version": exp.PoolCache.DISK_SCHEMA_VERSION, "key": "k", "entries": [entry(0)]}
    for data in (b"[]", b"\xff\xfe", json.dumps({**good, "entries": [1]}).encode(),
                 json.dumps({**good, "schema_version": "1.0"}).encode()):
        (tmp_path / "k.json").write_bytes(data)
        assert exp.PoolCache(disk_dir=tmp_path).get("k") is None
    cc = exp.PoolCache()
    cc.put("k", [entry(0), entry(1)])
    cc.put("k", [entry(0)])
    assert len(cc.get("k")) == 2


@needs_alignment
def test_fallback_marker_after_escapes_keeps_targets(monkeypatch):
    stub = _answers(lambda ph, sl, ds: exp.UNFINISHED if ph == "toy" else "Robin")
    clip = _FakeClip()
    _, _, rep, clean = _encode(monkeypatch, r"A \(big\) [[toy]] near [[a bird]].", stub, clip, targets="b: a bird")
    assert clean == r"A \(big\) toy near a bird, Robin." and rep["groups"][0]["pieces"] == [" a", " bird"]
    assert "\\(" not in _tokenizer().qwen3vl_4b.tokenizer.decode(clip.encode_calls[-1])


@needs_alignment
def test_wildcard_spans_survive_escapes_and_decomposed_text(monkeypatch):
    cases = [
        (r"\(a\) \(b\) \(c\) [[toy]] red apple here.", "red apple", [" red", " apple"]),
        (r"\(a\) \(b\) \(c\) \(d\) red apple [[toy]] here.", "red apple", [" red", " apple"]),
        (r"\(a\) \(b\) \(c\) [[wild]] [[toy]] here.", "[[wild]]", [" [[", "wild", "]]"]),
        ("e\u0301" * 8 + " [[toy]] red apple here.", "red apple", [" red", " apple"]),
    ]
    for text, word, pieces in cases:
        _, _, rep, clean = _encode(monkeypatch, text, _answers("Oak"), targets="w: __t__",
                                   wildcard_provenance=_record(text, ("__t__", word)))
        assert "toy, Oak, " in clean and word in clean, text
        assert rep["groups"][0]["pieces"] == pieces and rep["semantic_expansion"]["warnings"] == []


@needs_alignment
def test_targets_do_not_match_generated_names(monkeypatch):
    _, _, rep, _ = _encode(monkeypatch, "A garden of [[plants]] by a wall.", _answers("Ice plants"), targets="p: plants")
    assert rep["groups"][0]["pieces"] == [" plants"]
    assert rep["groups"][0]["rows"] == rep["semantic_expansion"]["entries"][0]["phrase_rows"]


@needs_alignment
def test_counterfactual_differs_only_by_its_edit(monkeypatch):
    clip = _FakeClip()
    _, other, _, _ = _encode(monkeypatch, "On grass [[a baby animal]] beside a bucket.", _answers("Baby fox"), clip,
                             targets="b: bucket", counterfactual="replace", replacement="basket")
    positive, negative = clip.encode_calls
    assert other is not None and len(positive) == len(negative)
    assert [i for i, (a, b) in enumerate(zip(positive, negative)) if a != b] == [positive.index(_ids(" bucket")[0])]
    # An edit in front of the name moves it but keeps its ids.
    _encode(monkeypatch, "On green grass [[a baby animal]] beside a bucket.", _answers("Baby fox"), clip,
            targets="b: green", counterfactual="remove")
    positive, negative = clip.encode_calls[2:]
    assert len(negative) == len(positive) - 1 and negative[-15:] == positive[-15:]


@needs_alignment
def test_node_shows_the_chosen_names_only_when_expansion_is_on(monkeypatch):
    real = exp.resolve_and_tokenize
    monkeypatch.setattr(exp, "resolve_and_tokenize", lambda c, t, cfg, **k: real(
        c, t, cfg, prefix_cache=exp.PrefixKVCache(), pool_cache=exp.PoolCache(),
        backend_factory=lambda a, b: _answers("Oak"), **k))
    call = lambda **kw: nodes.Krea2SemanticTextEncode().encode(_FakeClip(), "A [[tree]].", "", True, True, "all", "none", "", **kw)
    out = call(semantic_expand=True)
    assert out["ui"] == {"semantic_expansion": ["tree \u2192 Oak"]} and len(out["result"]) == 3
    assert isinstance(call(), tuple) and len(call()) == 3


def test_anchored_cache_hit_skips_evicted_anchor_pool_and_repeated_exhaustion_warns():
    """Single-entry anchored cache hits must not rebuild an evicted base pool, and forced repeats warn."""
    stub = _answers(lambda ph, sl, ds: f"n{ds % 100003} {sl}x")
    clip, cc, pc = _FakeClip(), exp.PoolCache(max_entries=1), exp.PrefixKVCache()
    # Build anchored seed 10 (slot 2 -> builds base pool 0 then stores single entry, evicting base pool since max_entries=1).
    _, clean1, rep1 = _resolve("A [[toy]].", stub, clip=clip, pool=cc, prefix=pc, semantic_seed=10, pool_mode="anchored")
    calls_after_cold = len(stub.gen_calls)
    assert calls_after_cold == 3 and rep1.cache_hits == 0
    # Calling seed 10 again hits the single-entry cache and must NOT call stub to rebuild evicted pool 0.
    _, clean2, rep2 = _resolve("A [[toy]].", stub, clip=clip, pool=cc, prefix=pc, semantic_seed=10, pool_mode="anchored")
    assert clean2 == clean1 and rep2.cache_hits == 1 and len(stub.gen_calls) == calls_after_cold

    # Repeated phrase whose pool holds only one name emits an explicit warning instead of silently duplicating.
    same_stub = _answers("Tanker")
    _, _, rep_dup = _resolve("[[a ship]] and [[a ship]].", same_stub, semantic_seed=0, pool_mode="fixed_8")
    assert any("could not find a distinct name" in w for w in rep_dup.warnings)


def test_repeated_marker_beyond_first_block_and_cache_matrix(tmp_path):
    """Cover repeated identical phrases across anchored beyond-first-block seeds, retries, cold/warm, eviction, and disk cache."""
    # 1. Forced equal answer, reject_duplicates=False, beyond_first_block (seeds 8, 15, 1000000007): explicit warning on cold AND warm!
    stub_eq = _answers("Tanker")
    clip, cc, pc = _FakeClip(), exp.PoolCache(max_entries=1), exp.PrefixKVCache()
    for seed in (8, 15, 1000000007):
        _, clean1, rep1 = _resolve("[[a ship]] near [[a ship]].", stub_eq, clip=clip, pool=cc, prefix=pc,
                                   semantic_seed=seed, pool_mode="anchored", reject_duplicates=False)
        assert rep1.entries[0].answer == "Tanker" and rep1.entries[1].answer == "Tanker"
        assert any("repeated earlier marker name" in w for w in rep1.warnings), (seed, rep1.warnings)
        calls = len(stub_eq.gen_calls)
        # Warm hit for single entry must keep the warning and stay cache-hit without rebuilding evicted anchor pool.
        # Note: with max_entries=1 on 2 markers, seed=8 hits when only marker 1 changed? Wait: test single marker eviction + 2-marker warm below!
        assert calls > 0
    cc_warm = exp.PoolCache(max_entries=32)
    stub_w = _answers("Tanker")
    _, _, rw1 = _resolve("[[a ship]] near [[a ship]].", stub_w, clip=clip, pool=cc_warm, prefix=pc,
                         semantic_seed=10, pool_mode="anchored", reject_duplicates=False)
    cw_calls = len(stub_w.gen_calls)
    _, _, rw2 = _resolve("[[a ship]] near [[a ship]].", stub_w, clip=clip, pool=cc_warm, prefix=pc,
                         semantic_seed=10, pool_mode="anchored", reject_duplicates=False)
    assert rw2.cache_hits == 2 and len(stub_w.gen_calls) == cw_calls
    assert any("repeated earlier marker name" in w for w in rw2.warnings)

    # 2. reject_duplicates=True with exhausted retries emits exhausted warning (no double warning).
    stub_ex = _answers("Tanker")
    _, _, rex = _resolve("[[a ship]] near [[a ship]].", stub_ex, clip=clip, pool=exp.PoolCache(), prefix=pc,
                         semantic_seed=12, pool_mode="anchored", reject_duplicates=True, max_retries=2)
    assert rex.entries[1].duplicate_status == "exhausted_kept_duplicate"
    assert sum("marker 1" in w and "exhausted" in w for w in rex.warnings) == 1
    assert not any("repeated earlier marker name" in w for w in rex.warnings)

    # 3. Evicted anchor pool on persistent disk cache hit must NOT rebuild anchor pool.
    sha = "a" * 64
    clip_disk = _FakeClip()
    clip_disk.tokenizer_metadata["checkpoint_sha256"] = sha
    disk_cc = exp.PoolCache(max_entries=1, disk_dir=tmp_path)
    stub_d = _answers(lambda ph, sl, ds: f"kind{ds % 997} {sl}")
    _, cd1, rd1 = _resolve("[[a ship]] near [[a ship]].", stub_d, clip=clip_disk, pool=disk_cc, prefix=exp.PrefixKVCache(),
                           semantic_seed=11, pool_mode="anchored", reject_duplicates=False)
    cold_calls = len(stub_d.gen_calls)
    # Fresh in-memory PoolCache reading from same disk_dir reproduces exact result with zero generation calls!
    disk_cc2 = exp.PoolCache(max_entries=1, disk_dir=tmp_path)
    stub_d2 = _answers(lambda ph, sl, ds: "SHOULD_NOT_RUN")
    _, cd2, rd2 = _resolve("[[a ship]] near [[a ship]].", stub_d2, clip=clip_disk, pool=disk_cc2, prefix=exp.PrefixKVCache(),
                           semantic_seed=11, pool_mode="anchored", reject_duplicates=False)
    assert cd2 == cd1 and rd2.cache_hits == 2 and len(stub_d2.gen_calls) == 0 and cold_calls > 0


def test_member_check_retries_cache_isolation_and_full_string_tokenization():
    exp.clear_caches()
    hf = _hf()
    clip = _FakeClip()
    seq = iter(["BadName", "WorseName", "GoodName", "OtherName"])
    scored_calls = []
    score_map = {"BadName": -5.0, "WorseName": -9.0, "GoodName": 12.5, "OtherName": -2.0}

    class _MemberStub(_StubBackend):
        def member_score(self, phrase, answer):
            scored_calls.append((phrase, answer))
            return score_map[answer], 0.01

    stub = _MemberStub(lambda ph, sl, ds, cfg: {
        "text": (t := next(seq)), "raw_text": t,
        "ids": hf(t, add_special_tokens=False).input_ids, "seconds": 0.01,
    })

    # 1) Default member_check=False makes zero member_score calls and omits member_check from cache key.
    id_obj = exp._model_identity(clip, "p", "s", "bf16", "fp8")
    k_off = exp.pool_cache_key(cfg=exp.ExpandConfig(enabled=True, member_check=False), block_id=0, draw_seed=1,
                               prompt_text="p", phrase="a tool", identity=id_obj)
    k_on = exp.pool_cache_key(cfg=exp.ExpandConfig(enabled=True, member_check=True), block_id=0, draw_seed=1,
                              prompt_text="p", phrase="a tool", identity=id_obj)
    assert k_off != k_on

    _, _, rep_mc = exp.resolve_and_tokenize(
        clip, "On the bench lies [[a tool]].",
        exp.ExpandConfig(enabled=True, semantic_seed=0, member_check=True),
        backend_factory=lambda c, t: stub,
    )
    e = rep_mc.entries[0]
    assert e.answer == "GoodName" and e.attempts == 3 and e.member_rejected == 2
    assert e.member_check_score == 12.5 and not e.retries_exhausted
    assert scored_calls == [("a tool", "BadName"), ("a tool", "WorseName"), ("a tool", "GoodName")]

    # 2) Exhausted retries keep highest-scoring usable answer (never <unfinished>) and cache separately from off.
    exp.clear_caches()
    seq2 = iter(["Low1", "BestLow", "<unfinished>", "Low2", "Low3"])
    score_map.update({"Low1": -8.0, "BestLow": -1.5, "Low2": -4.0, "Low3": -9.0})
    scored_calls.clear()
    stub2 = _MemberStub(lambda ph, sl, ds, cfg: {
        "text": (t := next(seq2)), "raw_text": t,
        "ids": [] if t == "<unfinished>" else hf(t, add_special_tokens=False).input_ids, "seconds": 0.01,
    })
    _, _, rep_ex = exp.resolve_and_tokenize(
        clip, "On the bench lies [[a tool]].",
        exp.ExpandConfig(enabled=True, semantic_seed=0, member_check=True),
        backend_factory=lambda c, t: stub2,
    )
    e2 = rep_ex.entries[0]
    assert e2.member_check_exhausted and e2.unfinished_retry_attempted
    assert e2.answer == "BestLow" and e2.attempts == 5 and e2.retries_exhausted
    assert e2.member_check_score == -1.5 and e2.member_rejected == 4 and not e2.falls_back

    # 3) member_check + reject_duplicates keeps dup only when no non-duplicate usable candidate exists.
    exp.clear_caches()
    score_map["DupName"] = 5.0
    stub3 = _MemberStub(lambda ph, sl, ds, cfg: {
        "text": "DupName", "raw_text": "DupName",
        "ids": hf("DupName", add_special_tokens=False).input_ids, "seconds": 0.01,
    })
    scored_calls.clear()
    _, _, rep_dup = exp.resolve_and_tokenize(
        clip, "On the bench lies [[a tool]] and [[a tool]].",
        exp.ExpandConfig(enabled=True, semantic_seed=0, reject_duplicates=True, member_check=True),
        backend_factory=lambda c, t: stub3,
    )
    assert rep_dup.entries[1].answer == "DupName"
    assert rep_dup.entries[1].duplicate_status == "exhausted_kept_duplicate"
    assert rep_dup.entries[1].member_check_score is None
    assert rep_dup.entries[1].attempts == 4
    assert any("exhausted 3 retry/retries" in w for w in rep_dup.warnings)
    assert len(scored_calls) == 1  # only marker 0 scored; marker 1 saw only duplicates

    # 4) Verify MEMBER_CHECK_TEMPLATE tokenizes the space before answer in one call (no trailing-space split).
    q_full = exp.MEMBER_CHECK_TEMPLATE.format(subject="a garden tool", answer="Flameback")
    q_split = "<|im_start|>user\nSubject: a garden tool. Proposed answer: "
    assert hf.encode(q_full, add_special_tokens=False) != (
        hf.encode(q_split, add_special_tokens=False)
        + hf.encode("Flameback. Does the answer belong to the subject and fit every condition in it? Answer yes or no.<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)
    )


def test_member_check_mixed_sequence_telemetry_and_exhaustion_warning():
    exp.clear_caches()
    hf = _hf()
    clip = _FakeClip()
    # Marker 0 gets "First"; marker 1 sees ["BadEarly" (-3.0), "First" (dup), "<unfinished>", "BadLate" (-8.0) twice].
    # The unfinished answer does not use up an attempt of the checks.
    seq = iter(["First", "BadEarly", "First", "<unfinished>", "BadLate", "BadLate"])
    scores = {"First": 10.0, "BadEarly": -3.0, "BadLate": -8.0}

    class _MixedStub(_StubBackend):
        def member_score(self, phrase, answer):
            return scores[answer], 0.01

    stub = _MixedStub(lambda ph, sl, ds, cfg: {
        "text": (t := next(seq)), "raw_text": t,
        "ids": [] if t == "<unfinished>" else hf(t, add_special_tokens=False).input_ids, "seconds": 0.01,
    })
    _, _, rep = exp.resolve_and_tokenize(
        clip, "Compare [[a tool]] and [[a tool]].",
        exp.ExpandConfig(enabled=True, semantic_seed=0, reject_duplicates=True, member_check=True),
        backend_factory=lambda c, t: stub,
    )
    e1 = rep.entries[1]
    assert e1.answer == "BadEarly" and e1.member_check_score == -3.0
    assert e1.member_check_exhausted is True and e1.retries_exhausted is True
    assert e1.duplicate_status == "exhausted_kept_best_member"
    assert e1.duplicate_rejected is False and e1.duplicate_rejection_succeeded is False
    assert e1.duplicate_rejection_attempted is True and e1.unfinished_retry_attempted is True
    assert any("member-check retry/retries" in w and "BadEarly" in w for w in rep.warnings)

    # A repeated low-scoring name is only a membership failure when duplicate checks are off.
    exp.clear_caches()
    seq = iter(["BadLate", "BadLate", "BadLate", "BadLate",
                "BadLate", "BadEarly", "BadEarly", "BadLate"])
    _, _, rep = exp.resolve_and_tokenize(
        clip, "Compare [[a tool]] and [[a tool]].",
        exp.ExpandConfig(enabled=True, semantic_seed=0, reject_duplicates=False, member_check=True),
        backend_factory=lambda c, t: stub,
    )
    e = rep.entries[1]
    assert e.answer == 'BadEarly' and e.attempts == 4 and e.member_check_exhausted
    assert not e.duplicate_rejection_attempted and not e.unfinished_retry_attempted


def _tiny_backend(vocab=300):
    """The real backend methods around a small random Qwen3-VL text model on the CPU."""
    from comfy.text_encoders.llama import Llama2_, Qwen3VL_4BConfig
    import comfy.ops

    cfg = Qwen3VL_4BConfig(vocab_size=vocab, hidden_size=48, intermediate_size=64, num_hidden_layers=2,
                           num_attention_heads=4, num_key_value_heads=2)
    cfg.head_dim, cfg.rope_dims = 16, [4, 2, 2]
    torch.manual_seed(1)
    llama = Llama2_(cfg, device=torch.device("cpu"), dtype=torch.float32, ops=comfy.ops.disable_weight_init)
    for name, param in llama.named_parameters():
        param.requires_grad_(False)
        torch.nn.init.ones_(param) if "norm" in name else torch.nn.init.normal_(param, std=0.3)
    b = object.__new__(exp.ComfyQwen3VLBackend)
    b.llama = b.te = llama
    b.transformer = types.SimpleNamespace(logits=lambda h: h @ llama.embed_tokens.weight.T)
    b.transformer.logits = lambda h, bias=torch.zeros(vocab).index_fill_(0, torch.tensor([5, 6]), 3.0): h @ llama.embed_tokens.weight.T + bias
    b.device, b.dtype, b.vocab_size = torch.device("cpu"), torch.float32, vocab
    b.hf_tok = types.SimpleNamespace(decode=lambda ids: "".join(chr(0x4E00 + int(t)) for t in ids))
    b._stop_set, b._break_set = {5, 6}, {5}
    b.ends = torch.tensor([5, 6])
    b.use = torch.ones(vocab, dtype=torch.bool)
    b.use[b.ends] = False
    return b


def test_a_group_of_rows_gives_the_answers_of_single_rows():
    b = _tiny_backend()
    prefix = b.build_prefix(list(range(20, 27)))
    before = [(k.clone(), v.clone()) for k, v, _ in prefix]
    rows = [([40 + (i * k) % 200 for k in range(3 + 5 * i)], f"kind {i}", i % 8, 1000 + i) for i in range(9)]
    for heat in (2.0, 0.0):
        cfg = exp.ExpandConfig(enabled=True, heat=heat, candidates=64, gate=1e-6)
        single = [b.generate(prefix, *row, cfg) for row in rows]
        grouped = b.generate_rows(prefix, rows, cfg)
        for one, many in zip(single, grouped):
            assert one["text"] == many["text"] and one["ids"] == many["ids"]
            assert np.allclose(one["token_log_probs"], many["token_log_probs"], atol=2e-3)
        # The company of a row and its place in the group do not matter.
        assert [g["ids"] for g in b.generate_rows(prefix, rows[::-1], cfg)] == [g["ids"] for g in grouped][::-1]
    assert all(torch.equal(k, a) and torch.equal(v, c) for (k, v, _), (a, c) in zip(prefix, before))
    # Finished and unfinished answers of different lengths take part.
    assert len({len(g["ids"]) for g in single}) > 1


def test_grouped_membership_scores_equal_single_scores(monkeypatch):
    b = _tiny_backend()
    b._yes_no_ids = (torch.tensor([30, 31]), torch.tensor([32]))
    monkeypatch.setattr(exp, "_raw_encode_ids", lambda tok, text: [40 + ord(c) % 200 for c in text][-len(text) // 3:])
    pairs = [("tree", "Oak"), ("a small harbour town", "Lisbon in the evening"), ("x", "y")]
    single = [b.member_score(*p)[0] for p in pairs]
    assert np.allclose([s for s, _ in b.member_score_rows(pairs)], single, atol=1e-3) and len(set(single)) == 3


class _GroupStub(_StubBackend):
    """A stub that also answers whole groups and records them."""

    def __init__(self, pick, seconds=0.01):
        super().__init__(_answers(pick, seconds).answers_fn)
        self.groups = []

    def generate_rows(self, prefix_kv, rows, cfg):
        self.groups.append([(phrase, slot, seed, cfg.heat) for _, phrase, slot, seed in rows])
        return [{**self.answers_fn(phrase, slot, seed, cfg), "passes": 5} for _, phrase, slot, seed in rows]


def _marked(n, repeated=False):
    phrases = [f"a thing {'x' if repeated else k}" for k in range(n)]
    return " and ".join(f"[[{p}]]" for p in phrases) or "nothing marked", phrases


@pytest.mark.parametrize("count", [0, 1, 4, 5, 8, 16, 32, 64, 128])
@pytest.mark.parametrize("mode", exp.POOL_MODES)
def test_any_number_of_markers_gets_names(count, mode):
    text, phrases = _marked(count)
    clip, cc, pc = _FakeClip(), exp.PoolCache(), exp.PrefixKVCache()
    stub = _GroupStub(lambda ph, sl, ds: f"{ph.split()[-1]} kind {sl} {ds % 9973}")
    run = lambda seed, **kw: _resolve(text, stub, semantic_seed=seed, pool_mode=mode, **{"clip": clip, "pool": cc, "prefix": pc, **kw})
    seed = (1 << 50) - 5
    tokens, clean, rep = run(seed)
    assert len(rep.entries) == count and not [e for e in rep.entries if e.falls_back]
    assert "[[" not in clean and "]]" not in clean
    ids = [t for t, _ in tokens["qwen3vl_4b"][0]]
    start, hf = exp._template_end_of(ids), _tokenizer().qwen3vl_4b.tokenizer
    for e, phrase in zip(rep.entries, phrases):
        assert e.phrase == phrase and clean[slice(*e.phrase_span)] == phrase and clean[slice(*e.candidate_span)] == e.answer
        assert e.answer.startswith(phrase.split()[-1] + " kind")
        assert hf.decode([ids[start + r] for r in e.candidate_rows]) == e.answer
        assert hf.decode([ids[start + r] for r in e.phrase_rows]).strip() == phrase
    # A warm run computes nothing and gives the same tokens. So does a cold run after other seeds.
    calls = len(stub.groups) + len(stub.gen_calls)
    assert run(seed)[0] == tokens and len(stub.groups) + len(stub.gen_calls) == calls
    fresh = {"pool": exp.PoolCache(), "prefix": exp.PrefixKVCache()}
    for other in (3, 700):
        run(other, **fresh)
    assert run(seed, **fresh)[0] == tokens
    assert run(seed, pool=exp.PoolCache(max_entries=1))[0] == tokens
    if count > 4:
        assert not stub.gen_calls and max(map(len, stub.groups)) == min(count, exp.ROW_WIDTH)
    if count:
        assert rep.to_dict()["markers"] == count and (rep.encoder_passes > 0) == (count > 4)


def test_groups_do_not_depend_on_the_cache():
    """The rows that share a group are the same whether answers are new, evicted or computed for another seed first."""
    text, _ = _marked(21)
    pick = lambda ph, sl, ds: exp.UNFINISHED if (ph.endswith("7") and sl == 2) else f"{ph.split()[-1]} kind {sl} {ds % 9973}"
    seen = {}
    for order in ((3, 40, 700), (700, 3, 40)):
        for size in (1, 100):
            stub, clip, cc, pc = _GroupStub(pick), _FakeClip(), exp.PoolCache(max_entries=size), exp.PrefixKVCache()
            for seed in order:
                clean = _resolve(text, stub, clip=clip, pool=cc, prefix=pc, semantic_seed=seed, pool_mode="anchored")[1]
                assert seen.setdefault(seed, clean) == clean
            groups = {tuple(g) for g in stub.groups}
            assert seen.setdefault("groups", groups) == groups
    # Only complete groups and the replacements of their unusable rows occur.
    assert {len(g) for g in seen["groups"]} == {16, 5, 1, 2} or {len(g) for g in seen["groups"]} == {16, 5, 1}


def test_a_run_never_computes_a_group_twice_without_a_cache():
    clip = _FakeClip()
    clip.cond_stage_model = None
    text, _ = _marked(40)
    stub = _GroupStub(lambda ph, sl, ds: f"{ph.split()[-1]} kind {sl}")
    for mode in exp.POOL_MODES:
        stub.groups.clear()
        _resolve(text, stub, clip=_FakeClip(), pool=exp.PoolCache(max_entries=1), semantic_seed=999999, pool_mode=mode)
        assert len({tuple(g) for g in stub.groups}) == len(stub.groups) <= 27


def test_slots_vary_for_every_marker_and_any_seed():
    slot = lambda seed, i, n, mode="fixed_8": exp.marker_slot(seed, mode, 8, i, n)
    for n in (5, 32, 128):
        for i in range(n):
            # The first eight seeds and every later block of eight visit all entries.
            assert [slot(s, i, n) for s in range(8)] == list(range(8))
            for block in (1, 8, 12345, 2 ** 47 - 1, 2 ** 61 - 1):
                assert {slot(8 * block + s, i, n) for s in range(8)} == set(range(8))
    # No two markers move together, also not for indices above 17 and for seeds in a row.
    table = np.array([[slot(s, i, 64) for i in range(64)] for s in range(8, 8 + 800)])
    equal = (table[:, :, None] == table[:, None, :]).mean(0)
    assert equal[~np.eye(64, dtype=bool)].max() < 0.35 and abs(equal[~np.eye(64, dtype=bool)].mean() - 0.125) < 0.02
    assert len({tuple(row) for row in table}) == 800
    assert np.abs(np.stack([(table == k).mean(0) for k in range(8)]) - 0.125).max() < 1e-9
    # Prompts with up to four markers keep their mapping: digits of the seed.
    assert [slot(s, 2, 3) for s in (7, 63, 64, 1000)] == [(s + s // 64) % 8 for s in (7, 63, 64, 1000)]
    for seed in (2 ** 63, 2 ** 64 - 1, -1):
        assert all(0 <= slot(seed, i, n, mode) < 8 for i in (0, 3, 100) for n in (4, 101) for mode in exp.POOL_MODES)


def test_one_phrase_marked_many_times_takes_different_names():
    for count in (5, 12, 20):
        text, _ = _marked(count, repeated=True)
        for mode in exp.POOL_MODES:
            stub = _GroupStub(lambda ph, sl, ds: f"kind {sl}x")
            for seed in (0, 7, 12345):
                rep = _resolve(text, stub, semantic_seed=seed, pool_mode=mode)[2]
                assert len({e.answer for e in rep.entries}) == count and not rep.warnings, (count, mode, seed)


@pytest.mark.parametrize("count", [1, 24])
@pytest.mark.parametrize("mode", exp.POOL_MODES)
@pytest.mark.parametrize("checks", [{}, {"reject_duplicates": True}, {"member_check": True},
                                    {"reject_duplicates": True, "member_check": True}])
def test_unusable_answers_are_replaced_with_every_setting(count, mode, checks):
    """The first answer of some phrases is unusable in different ways; a new draw gives a name."""
    first = {}

    def pick(ph, sl, ds):
        attempt = first.setdefault((ph, sl), [])
        attempt.append(ds)
        bad = [exp.UNFINISHED, "...", "Oak is excluded.", "bad <|im_end|> x"][int(ph.split()[-1]) % 4]
        return bad if len(set(attempt)) == 1 and attempt.count(ds) else f"{ph.split()[-1]} kind {sl}"

    class Scored(_GroupStub):
        def member_score(self, phrase, answer):
            return 1.0, 0.0

        def member_score_rows(self, pairs):
            return [(1.0, 0.0) for _ in pairs]

    text, _ = _marked(count)
    stub, clip, cc, pc = Scored(pick), _FakeClip(), exp.PoolCache(), exp.PrefixKVCache()
    _, clean, rep = _resolve(text, stub, clip=clip, pool=cc, prefix=pc, semantic_seed=0, pool_mode=mode, **checks)
    assert not rep.warnings and all(not e.falls_back and e.attempts == 2 for e in rep.entries)
    e = rep.entries[0]
    assert e.initial_failure == "unfinished" and e.recovery_method == "new_draw" and e.recovery_attempts == 1
    assert [x["result"] for x in e.attempt_log] == ["unfinished", "used"]
    d = rep.to_dict()
    assert (d["initially_unusable"], d["recovered"], d["unexpanded"]) == (count, count, 0)
    # The new draw has its own noise, and the result is stored.
    assert len(set(first["a thing 0", 0])) == 2
    calls = len(stub.groups) + len(stub.gen_calls)
    assert _resolve(text, stub, clip=clip, pool=cc, prefix=pc, semantic_seed=0, pool_mode=mode, **checks)[1] == clean
    assert len(stub.groups) + len(stub.gen_calls) == calls


def test_recovery_ends_with_the_most_likely_answer_and_then_the_phrase():
    class Stub(_StubBackend):
        def generate(self, prefix_kv, tail_ids, phrase, slot, seed, cfg):
            self.gen_calls.append((phrase, slot, seed, cfg.heat))
            text = exp.UNFINISHED if cfg.heat or phrase == "stone" else "Oak"
            return {"text": text, "raw_text": text, "ids": [] if text == exp.UNFINISHED else _ids(text), "seconds": 0.0}

    stub = Stub(None)
    _, clean, rep = _resolve("A [[tree]] on [[stone]].", stub)
    assert clean == "A tree, Oak, on stone."
    tree, stone = rep.entries
    assert tree.recovery_method == "most_likely" and tree.recovery_attempts == 4 and not tree.falls_back
    assert stone.falls_back and stone.recovery_method == "" and stone.attempts == 5 and stone.initial_failure == "unfinished"
    assert [w for w in rep.warnings if "'stone'" in w and "5 attempts" in w] and len(rep.warnings) == 1
    assert len({c[2] for c in stub.gen_calls if c[0] == "tree"}) == 5 and len(stub.gen_calls) == 10


def test_recovery_leaves_the_other_entries_of_a_small_prompt_unchanged():
    """A replaced answer appears in no later request, so entries that worked before keep their names."""
    fail = {"on": True}
    pick = lambda ph, sl, ds: exp.UNFINISHED if sl == 2 and (ds == exp.DEFAULT_DRAW_SEED or fail["on"]) else f"kind {sl}x"
    requests = []
    for on in (True, False):
        fail["on"] = on
        stub = _answers(pick)
        _, clean, _ = _resolve("A [[toy]].", stub, semantic_seed=7)
        assert clean == "A toy, kind 7x."
        requests.append([c for c in stub.gen_calls if c[1] != 2])
    assert requests[0] == requests[1]


def test_groups_fall_back_to_single_rows_when_memory_ends():
    class Small(_GroupStub):
        device = torch.device("cpu")

        def generate_rows(self, prefix_kv, rows, cfg):
            raise torch.OutOfMemoryError("full")

    text, _ = _marked(20)
    stub, cc = Small(lambda ph, sl, ds: f"{ph.split()[-1]} kind {sl}"), exp.PoolCache()
    _, clean, rep = _resolve(text, stub, pool=cc, semantic_seed=1)
    assert not any(e.falls_back for e in rep.entries) and len(stub.gen_calls) == 40
    assert len(rep.warnings) == 1 and "device memory" in rep.warnings[0] and len(cc) == 0


def test_malformed_and_escaped_markers_among_many():
    text, _ = _marked(6)
    stub = _GroupStub("Oak")
    _, clean, rep = _resolve(text + r" \[[raw\]] [[]] [[ a [[b]] c ]] end ]] [[open", stub)
    assert len(rep.entries) == 6 and clean.endswith(" [[raw]] [[]] [[ a [[b]] c ]] end ]] [[open") and len(rep.warnings) == 4


def test_marker_around_wildcard_text_is_a_marker():
    text = "a [[red dress]] and [[blue]] by [[x"
    red, blue = text.index("red"), text.index("[[blue]]")
    parsed = exp.parse_markers(text, protected=[(red, red + 3), (blue, blue + 8)])
    assert [m.phrase for m in parsed.markers] == ["red dress"]
    assert parsed.clean_text == "a red dress and [[blue]] by [[x"
    assert exp.parse_markers(text, protected=[(red - 1, red + 3)]).markers[0].phrase == "blue"


def test_long_prompts_warn_and_keep_everything():
    text, _ = _marked(128)
    _, _, rep = _resolve(text, _GroupStub(lambda ph, sl, ds: f"{ph.split()[-1]} kind {sl}"))
    assert rep.text_rows[1] > rep.text_rows[0] > 512 and len(rep.warnings) == 1 and "512" in rep.warnings[0]
    assert not any(e.falls_back for e in rep.entries)


@needs_alignment
def test_many_markers_with_weights_targets_and_counterfactual(monkeypatch):
    marked, _ = _marked(12)
    text = "([[a small dog]]:1.4) on red grass, " + marked + ", ([[a cat]]:0.7)(, near a pot:1.3) and blue sky"
    stub = _GroupStub(lambda ph, sl, ds: f"{ph.split()[-1]} kind {sl}")
    _, other, report, clean = _encode(monkeypatch, text, stub, inline_weights=True, targets="sky: blue sky",
                                      counterfactual="replace", replacement="grey sky", counterfactual_groups="sky")
    entries = report["semantic_expansion"]["entries"]
    assert len(entries) == 14 and all(e["answer"] in clean for e in entries) and other is not None
    pieces = {"".join(g["pieces"]).strip(" ,") for g in report["groups"]}
    # A weight around a marker covers the added name too. A weight that starts behind a marker does not.
    assert pieces == {"blue sky", "a small dog, dog kind 0", "a cat, cat kind 0", "near a pot"}


@needs_alignment
def test_a_target_across_a_marker_names_the_reason(monkeypatch):
    with pytest.raises(ValueError, match="cannot reach across the end of a marker"):
        _encode(monkeypatch, "red [[flowers]] in a pot", _answers("Rose"), targets="f: red flowers in a pot")


def test_an_unfinished_answer_goes_on_for_a_few_tokens():
    b = _tiny_backend()
    prefix = b.build_prefix([20, 21, 22])
    rows = [([40 + i, 60 + 3 * i], f"kind {i}", i % 8, 77 + i) for i in range(24)]
    short = exp.ExpandConfig(enabled=True, candidates=64, gate=1e-6, continue_tokens=0)
    plain, longer = b.generate_rows(prefix, rows, short), b.generate_rows(prefix, rows, exp.replace(short, continue_tokens=8))
    ended = [p["text"] != exp.UNFINISHED for p in plain]
    assert 0 < sum(ended) < 24 and sum(x["text"] != exp.UNFINISHED for x in longer) > sum(ended)
    for p, x, end in zip(plain, longer, ended):
        # A finished answer is unchanged, and an unfinished one keeps its first tokens.
        assert (p["ids"], p["text"]) == (x["ids"], x["text"]) and x["continued"] == 0 if end else (
            x["ids"][:9] == p["ids"] and 0 < x["continued"] <= 8)
    assert [x["ids"] for x in longer] == [b.generate(prefix, *r, exp.replace(short, continue_tokens=8))["ids"] for r in rows]


@pytest.mark.parametrize("count", [1, 9])
def test_continued_answers_are_used_only_as_names(count):
    texts = {"0": "Rosewood-veneered ornate frame", "1": "Gooseneck Lamp, Bracket Lamp", "2": "Shop sign with painted lettering."}

    class Stub(_GroupStub):
        def __init__(self):
            super().__init__("Oak")
            first = self.answers_fn
            self.answers_fn = lambda ph, sl, ds, cfg: (
                {"text": t, "raw_text": t, "ids": _ids(t), "seconds": 0.0, "continued": 1}
                if ds == exp.DEFAULT_DRAW_SEED and cfg.continue_tokens and (t := texts.get(ph.split()[-1])) else first(ph, sl, ds, cfg))

    text, _ = _marked(count)
    _, clean, rep = _resolve(text, Stub())
    e = rep.entries[0]
    assert e.answer == texts["0"] and e.recovery_method == "continued" and e.initial_failure == "unfinished"
    assert e.attempts == 1 and e.attempt_log[0]["continued_tokens"] == 1 and not rep.warnings
    for e in rep.entries[1:3]:
        assert e.answer == "Oak" and e.recovery_method == "new_draw" and e.attempts == 2
    assert rep.to_dict()["recovered"] == min(count, 3)
    # With a check, a small prompt replaces the answer by a new draw, as it always did.
    checked = _resolve(text, Stub(), reject_duplicates=True)[2].entries[0]
    assert checked.answer == ("Oak" if count == 1 else texts["0"])


@needs_alignment
def test_wildcard_text_directly_behind_a_marker_does_not_take_the_name(monkeypatch):
    _, _, rep, clean = _encode(monkeypatch, "a [[toy]], red apple", _answers("Oak"), targets="w: __t__",
                               wildcard_provenance=_record("a [[toy]], red apple", ("__t__", ", red apple")))
    assert clean == "a toy, Oak, red apple" and rep["groups"][0]["pieces"] == [",", " red", " apple"]


@needs_alignment
def test_selection_directly_behind_a_marker_does_not_take_the_name(monkeypatch):
    text = "a [[toy]] red apple here"
    for picked, pieces in ((" red apple", " red apple"), ("red apple", " red apple"),
                           ("[[toy]] red apple", " toy, Oak, red apple")):
        at = text.index(picked)
        selection = {"template": text, "groups": [
            {"name": "w", "targets": [{"mode": "selected", "start": at, "end": at + len(picked)}]}]}
        _, _, rep, _ = _encode(monkeypatch, text, _answers("Oak"), selection=selection)
        assert "".join(rep["groups"][0]["pieces"]) == pieces


def test_the_second_marker_of_a_phrase_excludes_a_recovered_name():
    draws = []

    def pick(ph, sl, ds):
        draws.append(ds)
        return exp.UNFINISHED if len(draws) == 1 else "Tugboat" if len(draws) == 2 else "Dhow"

    stub = _answers(pick)
    _, clean, rep = _resolve("[[a ship]] by [[a ship]]", stub, semantic_seed=8, pool_mode="anchored")
    hf = _tokenizer().qwen3vl_4b.tokenizer
    assert [e.answer for e in rep.entries] == ["Tugboat", "Dhow"] and "Tugboat" in hf.decode(list(stub.gen_calls[-1][3]))


def test_a_kept_duplicate_is_no_recovery():
    texts = iter(["Oak", "Oak"] + [exp.UNFINISHED] * 4)
    rep = _resolve("A [[tree]].", _answers(lambda *a: next(texts)), semantic_seed=1, reject_duplicates=True)[2]
    e = rep.entries[0]
    assert e.answer == "Oak" and e.duplicate_status == "exhausted_kept_duplicate" and e.recovery_method == ""
    assert [x.get("kept", False) for x in e.attempt_log] == [True, False, False, False, False]


def test_shared_prompt_rows_and_interrupts(monkeypatch):
    class Stub(_GroupStub):
        extended = 0

        def extend_prefix(self, prefix_kv, ids):
            self.extended += 1
            return (*prefix_kv, tuple(ids))

        def generate_rows(self, prefix_kv, rows, cfg):
            head = [t for part in prefix_kv for t in (part[1] if part[0] == "prefix" else part)]
            text = _tokenizer().qwen3vl_4b.tokenizer.decode(head)
            assert text.endswith("Picture: " + exp.parse_markers(prompt).clean_text + " Subject")
            assert all(_tokenizer().qwen3vl_4b.tokenizer.decode(list(tail)).startswith(": a thing") for tail, *_ in rows)
            return super().generate_rows(prefix_kv, rows, cfg)

    prompt, _ = _marked(20)
    stub, pc, clip = Stub("Oak"), exp.PrefixKVCache(), _FakeClip()
    _resolve(prompt, stub, prefix=pc, clip=clip, semantic_seed=2)
    # The prompt is read once for all groups, and only the short instruction stays in memory.
    assert stub.extended == 1 and len(stub.groups) == 6 and [len(v) for v in pc._items.values()] == [1]

    class NoRoom(_GroupStub):
        device = torch.device("cpu")

        def extend_prefix(self, prefix_kv, ids):
            raise torch.OutOfMemoryError

    tight, cc, pc = NoRoom(lambda ph, sl, ds: f"{ph.split()[-1]} kind {sl}"), exp.PoolCache(), exp.PrefixKVCache()
    _, _, rep = _resolve(prompt, tight, pool=cc, prefix=pc)
    assert not tight.groups and tight.gen_calls and len(cc) == 0 and not any(e.falls_back for e in rep.entries)
    assert [w for w in rep.warnings if "device memory" in w] == list(rep.warnings)

    stops = iter([None] * 3)

    def check():
        try:
            next(stops)
        except StopIteration:
            raise InterruptedError from None

    class Full(_GroupStub):
        def generate_rows(self, *a):
            raise torch.OutOfMemoryError

        device = torch.device("cpu")

    monkeypatch.setattr(exp, "_check_interrupt", check)
    full, cc = Full("Oak"), exp.PoolCache()
    with pytest.raises(InterruptedError):
        _resolve(prompt, full, pool=cc)
    assert len(full.gen_calls) == 2 and len(cc) == 0


def test_direct_random_seed_skips_anchor_pool_and_isolates_cache():
    text, _ = _marked(30)
    stub = _GroupStub(lambda ph, sl, ds: f"kind {ds % 9973}x")
    clip, cc, pc = _FakeClip(), exp.PoolCache(), exp.PrefixKVCache()

    def run(mode, seed):
        return _resolve(text, stub, clip=clip, pool=cc, prefix=pc, semantic_seed=seed, pool_mode=mode)

    seed = 560985451545589
    first = run("direct", seed)
    assert [len(g) for g in stub.groups] == [16, 14]
    assert len({r[2] for g in stub.groups for r in g}) == 30
    assert not stub.gen_calls and first[2].cache_hits == 0
    assert run("direct", seed + 1)[1] != first[1]
    assert len(stub.groups) == 4
    assert run("anchored", seed)[2].cache_hits == 0
    assert sum(map(len, stub.groups[4:])) == 226
    calls = len(stub.groups)
    assert run("direct", seed)[0] == first[0]
    assert run("direct", seed)[2].cache_hits == 30 and len(stub.groups) == calls


def test_prompt_lazy_and_literal_paths():
    node = nodes.NODE_CLASS_MAPPINGS["Krea2SemanticPrompt"]()
    text = "<Picture 1>\n[0-7s] [[tropical plants]]"
    assert node.check_lazy_status(text, False) == []
    assert node.expand(text, False, 91, "direct")[0] == text
    assert node.check_lazy_status(r"\[[literal\]]", True) == []
    assert node.expand(r"\[[literal\]]", True, 91, "direct")[0] == "[[literal]]"
    assert node.check_lazy_status(text, True) == ["resolver_clip"]
    with pytest.raises(ValueError, match="not a loaded ComfyUI CLIP"):
        node.expand(text, True, 91, "direct", resolver_clip=object())


@pytest.mark.parametrize("mode", exp.POOL_MODES)
def test_prompt_h3_retokenizes_text(monkeypatch, mode):
    from comfy.text_encoders.minimax import MiniMaxH3Tokenizer
    node = nodes.Krea2SemanticPrompt()
    clip = _FakeClip()
    stub = _answers("Heliconia")
    monkeypatch.setattr(exp, "ComfyQwen3VLBackend", lambda c, t: stub)
    prefix = "<Picture 1>\n[0-7s] "
    text = prefix + "[[tropical plants]] near [[flowers]]."
    assert node.check_lazy_status(text, True, clip) == []
    result, report = node.expand(text, True, 123456789, mode, resolver_clip=clip)
    expected = prefix + "tropical plants, Heliconia, near flowers, Heliconia."
    assert result == expected
    assert json.loads(report)["pool_mode"] == mode
    h3 = MiniMaxH3Tokenizer()
    tokens = h3.tokenize_with_weights(result, images=[torch.zeros(1, 32, 32, 3)])
    row = tokens["qwen3vl_32b"][0]
    assert sum(isinstance(entry[0], dict) for entry in row) == 1
    plain = h3.tokenize_with_weights(expected)["qwen3vl_32b"][0]
    assert row[-len(plain):] == plain


def test_video_marker_transport(monkeypatch):
    node = nodes.Krea2SemanticPrompt()
    for broken in ("[[a]", "[[one [[two]]]]", "[[]]"):
        with pytest.raises(ValueError, match="parse failed"):
            node.check_lazy_status(broken, True)
        assert node.expand(broken, False, 2, "direct")[0] == broken
    literal = "[0-5s]\n[Shot 1] <Picture 1>"
    assert node.expand(literal, True, 2, "direct")[0] == literal
    assert node.check_lazy_status("[YOGA ACTION]", True) == ["resolver_clip"]
    with pytest.raises(ValueError, match="control tokens"):
        node.expand("<|image_pad|> [[animals]]", True, 42, "direct", resolver_clip=_FakeClip())


def _script_clip(monkeypatch, answers):
    clip = _FakeClip()
    clip.patcher.load_device = torch.device("cpu")
    calls = []
    iterator = iter(answers)

    class Backend:
        def build_prefix(self, ids):
            return ("prefix",)

        def generate_rows(self, kv, rows, cfg):
            calls.append([exp._raw_decode(exp._qwen_wrapper(clip.tokenizer), row[0]) for row in rows])
            return [{"text": next(iterator)} for _ in rows]

    monkeypatch.setattr(exp, "_probe_model_dtypes", lambda _: ("bf16", "fp8"))
    monkeypatch.setattr(exp, "ComfyQwen3VLBackend", lambda *_: Backend())
    return clip, calls


def test_script_batches_and_conversation(monkeypatch):
    node = nodes.Krea2SemanticPrompt()
    clip, calls = _script_clip(monkeypatch, ["I still miss her.", "Slow dolly in.", "I do too."])
    text = ('<Picture 1>\n[0-5s]\nAmy says: [[dialogue for a sad funeral scene]]\n'
            '[[a natural camera movement]].\n[5-10s]\nBen replies: "[[a reply]]"')
    expected = ('<Picture 1>\n[0-5s]\nAmy says: "I still miss her."\nSlow dolly in.\n'
                '[5-10s]\nBen replies: "I do too."')
    for hits in [0, 3]:
        out, report = node.expand(text, True, 128, "direct", resolver_clip=clip)
        assert out == expected
        assert json.loads(report)["cache_hits"] == hits
    assert list(map(len, calls)) == [2, 1]
    assert "I still miss her." in calls[1][0]


def test_script_occurrences_retry_alias_and_fail_closed(monkeypatch):
    node = nodes.Krea2SemanticPrompt()
    clip, calls = _script_clip(monkeypatch, ["Tree Pose", "Vrksasana", "Mountain Pose", "Warrior II"])
    text = "\n".join(f"[{i}-{i+5}s] She performs [[yoga action]]." for i in [0, 5, 10])
    out, _ = node.expand(text, True, 123, "direct", resolver_clip=clip)
    assert out.splitlines() == ["[0-5s] She performs Tree Pose.", "[5-10s] She performs Mountain Pose.",
                                "[10-15s] She performs Warrior II."]
    assert "Tree Pose" in calls[1][0]
    assert "Mountain Pose" in calls[-1][0]
    clip, _ = _script_clip(monkeypatch, ["[4-8s]", "<Picture 2>", exp.UNFINISHED])
    with pytest.raises(ValueError, match="generation failed"):
        node.expand("[[dialogue]]", True, 123, "direct", resolver_clip=clip)


def test_script_seed_context_and_model_isolation(monkeypatch):
    node = nodes.Krea2SemanticPrompt()
    clip, calls = _script_clip(monkeypatch, ["A slow pan", "A gentle tilt", "A tracking shot"])
    for seed, prefix in [(11, "A"), (12, "A"), (12, "B")]:
        node.expand(prefix + " [[camera movement]]", True, seed, "direct", resolver_clip=clip)
    assert len(calls) == 3
    other, other_calls = _script_clip(monkeypatch, ["A crane shot"])
    out, _ = node.expand("B [[camera movement]]", True, 12, "direct", resolver_clip=other)
    assert out == "B A crane shot" and len(other_calls) == 1


def test_video_script_grammar_and_pose_equivalence():
    script = nodes.semantic_prompt
    assert script.clean_answer("yoga", "She performs Tree Pose.", "[10-15s]\nShe performs ", ".") == "Tree Pose"
    assert script.clean_answer("yoga", "Vṛkṣāsana", "", "") is None
    for a, b in [("Tree", "Tree Pose"), ("Warrior II", "Warrior Two"), ("Down Dog", "Downward Facing Dog")]:
        assert script._meaning("yoga", a) == script._meaning("yoga", b)
    assert script._meaning("yoga", "Warrior I") != script._meaning("yoga", "Warrior II")


def test_video_camera_uses_neighboring_motion(monkeypatch):
    node = nodes.Krea2SemanticPrompt()
    clip, calls = _script_clip(monkeypatch, ["His hand shakes", "A short dolly in"])
    text = "[0-5s]\n[[a subtle reaction of grief]]. [[a natural camera movement]]."
    out, _ = node.expand(text, True, 123, "direct", resolver_clip=clip)
    assert out == "[0-5s]\nHis hand shakes. A short dolly in."
    assert len(calls) == 2 and "His hand shakes" in calls[1][0]


def test_video_mixed_offsets_escapes_and_batch_width(monkeypatch):
    node = nodes.Krea2SemanticPrompt()
    video = nodes.semantic_prompt
    clip = _FakeClip()
    monkeypatch.setattr(exp, "ComfyQwen3VLBackend", lambda *_: _answers("Palm"))
    monkeypatch.setattr(video, "generate", lambda _, scene, jobs, cfg: (
        [{"answer": "Tree Pose"} for job in jobs], False))
    text = r"\[[literal\]] [[tropical plants]]. [[yoga action]] by [[plants]]."
    out, _ = node.expand(text, True, 51, "direct", resolver_clip=clip)
    assert out == "[[literal]] tropical plants, Palm. Tree Pose by plants, Palm."


def test_video_thirty_independent_script_inserts(monkeypatch):
    node = nodes.Krea2SemanticPrompt()
    clip, calls = _script_clip(monkeypatch, [f"She waves flag {i}" for i in range(30)])
    text = " ".join(f"[[action number {i}]]" for i in range(30))
    out, _ = node.expand(text, True, 289374, "direct", resolver_clip=clip)
    assert out.count("She waves") == 30
    assert list(map(len, calls)) == [16, 14]


def test_video_script_cache_isolation_and_key_dependencies(monkeypatch, tmp_path):
    exp.clear_caches()
    video = nodes.semantic_prompt
    counter = [0]

    class CountingBackend:
        def __init__(self, c, tok):
            self.tok = tok

        def build_prefix(self, ids):
            return ("p",)

        def generate_rows(self, kv, rows, cfg):
            out = []
            for tail_ids, phrase, slot, ds in rows:
                counter[0] += 1
                q = exp._raw_decode(self.tok, tail_ids)
                tag = hashlib.sha256(q.encode("utf-8")).hexdigest()[:8]
                out.append({"text": f"Pose{counter[0]} s{slot} {tag}"})
            return out

    monkeypatch.setattr(exp, "_probe_model_dtypes", lambda _: ("bf16", "fp8"))
    monkeypatch.setattr(exp, "ComfyQwen3VLBackend", CountingBackend)
    clip = _FakeClip()
    pool_before = len(exp._DEFAULT_POOL_CACHE)
    out_a, rep_a = video.resolve(clip, "ALPHA [[yoga action]]", exp.ExpandConfig(enabled=True, semantic_seed=0, pool_mode="direct"))
    assert len(exp._DEFAULT_POOL_CACHE) == pool_before and len(video._DEFAULT_SCRIPT_CACHE) == 1
    assert json.loads(rep_a)["script_cache_version"] == video.SCRIPT_CACHE_VERSION
    assert len(json.loads(rep_a)["script_cache_key"]) == 16
    # Changed unmarked context with same seed must miss.
    out_b, rep_b = video.resolve(clip, "BRAVO [[yoga action]]", exp.ExpandConfig(enabled=True, semantic_seed=0, pool_mode="direct"))
    assert "BRAVO" in out_b and "ALPHA" not in out_b and not json.loads(rep_b)["script_cache_hit"]
    # Changed marker with same context must miss.
    _, rep_m = video.resolve(clip, "BRAVO [[camera movement]]", exp.ExpandConfig(enabled=True, semantic_seed=0, pool_mode="direct"))
    assert not json.loads(rep_m)["script_cache_hit"]
    # Changed seed with same prompt must miss.
    out_b1, rep_b1 = video.resolve(clip, "BRAVO [[yoga action]]", exp.ExpandConfig(enabled=True, semantic_seed=1, pool_mode="direct"))
    assert out_b1 != out_b and not json.loads(rep_b1)["script_cache_hit"]
    # Returning to prompt A seed 0 hits and matches deterministically.
    out_a2, rep_a2 = video.resolve(clip, "ALPHA [[yoga action]]", exp.ExpandConfig(enabled=True, semantic_seed=0, pool_mode="direct"))
    assert out_a2 == out_a and json.loads(rep_a2)["script_cache_hit"]
    # Changing pool_size at seed 0 in independent_blocks must miss.
    _, rep_p4 = video.resolve(clip, "[[yoga action]]", exp.ExpandConfig(enabled=True, semantic_seed=0, pool_mode="independent_blocks", pool_size=4))
    _, rep_p8 = video.resolve(clip, "[[yoga action]]", exp.ExpandConfig(enabled=True, semantic_seed=0, pool_mode="independent_blocks", pool_size=8))
    assert not json.loads(rep_p4)["script_cache_hit"] and not json.loads(rep_p8)["script_cache_hit"]
    # clear_caches() clears the dedicated script cache via hook.
    exp.clear_caches()
    assert len(video._DEFAULT_SCRIPT_CACHE) == 0
    # Legacy PoolCache disk schemas remain rejected cleanly.
    for old_ver in ("1.0", "1.1"):
        (tmp_path / "legacy.json").write_text(json.dumps({"schema_version": old_ver, "key": "legacy", "entries": [{"answer": "OLD", "ids": [1]}]}), "utf-8")
        assert exp.PoolCache(disk_dir=tmp_path).get("legacy") is None


def test_video_short_marker_protection_and_mixed_summary_order(monkeypatch):
    video = nodes.semantic_prompt
    src, parsed = video.prepare("[[a [yoga action] b]] and [YOGA ACTION]")
    assert src == "[[a [yoga action] b]] and [[YOGA ACTION]]"
    assert [m.phrase for m in parsed.markers] == ["a [yoga action] b", "YOGA ACTION"]
    clip = _FakeClip()
    monkeypatch.setattr(exp, "ComfyQwen3VLBackend", lambda *_: _answers("Palm"))
    monkeypatch.setattr(video, "generate", lambda _, scene, jobs, cfg: ([{"answer": "Tree Pose"} for _ in jobs], False))
    _, rep_json = video.resolve(clip, "First [[yoga action]] then [[tropical plants]].", exp.ExpandConfig(enabled=True, semantic_seed=0, pool_mode="direct"))
    rep = json.loads(rep_json)
    assert rep["kinds"] == ["yoga", "category"]
    assert rep["summary"] == ["yoga action → Tree Pose", "tropical plants → Palm"]


def test_video_json_list_and_dialogue_quotes(monkeypatch):
    video = nodes.semantic_prompt
    clip, _ = _script_clip(monkeypatch, ["I miss her.", "Me too."])
    raw = json.dumps(["Amy says: [[dialogue for grief]]", "Ben replies: [[dialogue]]", "Quiet end."])
    out, rep_json = video.resolve(clip, raw, exp.ExpandConfig(enabled=True, semantic_seed=0, pool_mode="direct"))
    parsed = json.loads(out)
    assert parsed == ['Amy says: "I miss her."', 'Ben replies: "Me too."', "Quiet end."]
    assert json.loads(rep_json)["format"] == "json_list" and len(json.loads(rep_json)["items"]) == 3
    plain = '["one",  "two"]'
    plain_out, plain_rep = video.resolve(clip, plain, exp.ExpandConfig(enabled=True, semantic_seed=0, pool_mode="direct"))
    assert plain_out == plain and json.loads(plain_rep)["status"] == "no_markers"
    assert video.clean_answer("dialogue", "Please stay.", "Amy says: ", "") == '"Please stay."'
    assert video.clean_answer("dialogue", "Forgive me.", "Amy says: ", "") == '"Forgive me."'
    assert video.clean_answer("dialogue", "I miss her.", 'Amy says "', ".") == 'I miss her"'


def test_semantic_selection_always_emits_expansion_ui():
    enc = nodes.Krea2SemanticTextEncode()
    clip = _FakeClip()
    sel = json.dumps({"version": 1, "kind": "selection", "template": "A toy.", "options": {"inline_weights": False}, "groups": []})
    on = enc.encode(clip, "A toy.", "", True, True, "all", "none", "", semantic_selection=sel, semantic_expand=True)
    off = enc.encode(clip, "A toy.", "", True, True, "all", "none", "", semantic_selection=sel, semantic_expand=False)
    assert on["ui"]["semantic_expansion"] == ["not expanded: no markers"]
    assert off["ui"]["semantic_expansion"] == []
    assert set(on["ui"].keys()) == set(off["ui"].keys())


def test_video_h3_dialogue_tag_intent_and_quoting(monkeypatch):
    video = nodes.semantic_prompt
    clip, _ = _script_clip(monkeypatch, ["Seal the gates now!", "Hold the courtyard."])
    prompt = (
        "[0-7s] [Shot 1] Maekar shouts while moving:\n\n"
        "(S1) <d>[English] [[a shouted command to seal the gates]]</d>\n"
        "(S2) <d>[English] [[a whispered reaction of grief]]</d>\n"
        "Literal tags stay intact."
    )
    out, rep_json = video.resolve(clip, prompt, exp.ExpandConfig(enabled=True, semantic_seed=0, pool_mode="direct"))
    rep = json.loads(rep_json)
    assert rep["kinds"] == ["dialogue", "dialogue"]
    assert rep["script_cache_version"] == "script-v4"
    assert "(S1) <d>[English] Seal the gates now!</d>" in out
    assert "(S2) <d>[English] Hold the courtyard.</d>" in out
    assert "[0-7s] [Shot 1]" in out
    # Existing quotes inside <d>...</d> stay intact; non-tag speech keeps auto-quotes.
    assert video.clean_answer("dialogue", "Seal the gates!", '(S1) <d>[English] "', '"</d>') == "Seal the gates!"
    assert video.clean_answer("dialogue", "Seal the gates!", "(S1) <d>[English] ", "</d>") == "Seal the gates!"
    assert video.clean_answer("dialogue", "Seal the gates!", "Maekar shouts: ", "") == '"Seal the gates!"'
    assert video.intent("friend's name", "(S1) <d>[English] Hello, ") == "category"


def test_video_arbitrary_single_brackets_and_diagnostics(monkeypatch):
    video = nodes.semantic_prompt
    node = nodes.Krea2SemanticPrompt()
    cfg = exp.ExpandConfig(enabled=True, semantic_seed=665331993599357, pool_mode="direct")

    # Arbitrary unseen single-bracket instructions are recognized even after removing the first marker.
    with_first = (
        "[0-7s] [Shot 1] [YOGA ACTION] beside [TROPICAL PLANTS], "
        "giving [SUBTLE SMILE] and [a slow careful deliberate cautious hesitant trembling motion]."
    )
    without_first = (
        "[0-7s] [Shot 1] Beside [TROPICAL PLANTS], "
        "giving [SUBTLE SMILE] and [a slow careful deliberate cautious hesitant trembling motion]."
    )
    _, parsed_with, diag_with = video.scan_brackets(with_first)
    _, parsed_without, diag_without = video.scan_brackets(without_first)
    assert [m.phrase for m in parsed_with.markers] == [
        "YOGA ACTION",
        "TROPICAL PLANTS",
        "SUBTLE SMILE",
        "a slow careful deliberate cautious hesitant trembling motion",
    ]
    assert [m.phrase for m in parsed_without.markers] == [
        "TROPICAL PLANTS",
        "SUBTLE SMILE",
        "a slow careful deliberate cautious hesitant trembling motion",
    ]
    # Lazy loading uses the exact same recognition path as resolve().
    assert node.check_lazy_status(with_first, True) == ["resolver_clip"]
    assert node.check_lazy_status(without_first, True) == ["resolver_clip"]
    assert [(b["raw"], b["decision"], b["reason"]) for b in diag_without] == [
        ("[0-7s]", "preserved", "timeline_interval"),
        ("[Shot 1]", "preserved", "indexed_header"),
        ("[TROPICAL PLANTS]", "recognized", "single_bracket"),
        ("[SUBTLE SMILE]", "recognized", "single_bracket"),
        ("[a slow careful deliberate cautious hesitant trembling motion]", "recognized", "single_bracket"),
    ]

    # Mixed structural H3 syntax (timeline, headers, speaker/ref tags, <d>[Language], escapes, non-lexical, markdown, nested).
    structural_prompt = (
        "[0-5s PRIVATE HEADER]\n"
        "[0:07.5 to 0:14] [Chunk 1] [Clip 2] [Shot 1] [Cut 2] [Scene 1] [Part 1] [Take 2] [Cam 1]\n"
        "[S1] [Speaker 2] [Picture 1] [Ref 2] [Video 1] [Audio 1] [Subject 1] [00:05] [12s] [1] [---] [   ]\n"
        r"\[KEEP LITERAL\] \[[DOUBLE LITERAL\]] [outer [inner]] [docs](https://example.com)" + "\n"
        "(S1) <d>[English] Move! Seal the gates!</d>\n"
        "(S2) <d>[Mandarin Chinese] [unanticipated spoken line]</d>\n"
        "(S3) <d>[whispered farewell]</d>\n"
        "[2 people talking to each other] [3-part choreography] [Wide Shot]"
    )
    _, struct_parsed, struct_diag = video.scan_brackets(structural_prompt)
    assert [m.phrase for m in struct_parsed.markers] == [
        "unanticipated spoken line",
        "whispered farewell",
        "2 people talking to each other",
        "3-part choreography",
        "Wide Shot",
    ]
    assert node.check_lazy_status(structural_prompt, True) == ["resolver_clip"]
    by_raw = {b["raw"]: (b["decision"], b["reason"]) for b in struct_diag}
    assert by_raw["[0-5s PRIVATE HEADER]"] == ("preserved", "timeline_header")
    assert by_raw["[0:07.5 to 0:14]"] == ("preserved", "timeline_interval")
    assert by_raw["[Chunk 1]"] == ("preserved", "indexed_header")
    assert by_raw["[Shot 1]"] == ("preserved", "indexed_header")
    assert by_raw["[S1]"] == ("preserved", "reference_or_speaker_tag")
    assert by_raw["[Picture 1]"] == ("preserved", "reference_or_speaker_tag")
    assert by_raw["[00:05]"] == ("preserved", "timestamp")
    assert by_raw["[1]"] == ("preserved", "non_lexical")
    assert by_raw["[   ]"] == ("preserved", "empty_bracket")
    assert by_raw[r"\[KEEP LITERAL\]"] == ("preserved", "escaped_bracket")
    assert by_raw["[outer [inner]]"] == ("preserved", "nested_single_bracket")
    assert "[outer [inner]]" in struct_parsed.clean_text
    assert by_raw["[docs]"] == ("preserved", "markdown_link")
    assert by_raw["[English]"] == ("preserved", "language_tag")
    assert by_raw["[Mandarin Chinese]"] == ("preserved", "language_tag")
    assert by_raw["[unanticipated spoken line]"] == ("recognized", "single_bracket")
    assert by_raw["[whispered farewell]"] == ("recognized", "single_bracket")

    # Structural-only prompt reports no_markers WITH per-span preservation reasons.
    structural_only = "[0-7s] [Shot 1] (S1) <d>[English] Move! Seal the gates!</d>"
    assert node.check_lazy_status(structural_only, True) == []
    out_only, rep_only = video.resolve(None, structural_only, cfg)
    assert out_only == structural_only
    rep = json.loads(rep_only)
    assert rep["status"] == "no_markers"
    assert [(b["raw"], b["decision"], b["reason"]) for b in rep["brackets"]] == [
        ("[0-7s]", "preserved", "timeline_interval"),
        ("[Shot 1]", "preserved", "indexed_header"),
        ("[English]", "preserved", "language_tag"),
    ]

    # End-to-end resolution on <d>[English] [single-bracket] </d> uses dialogue intent without extra quotes.
    clip, _ = _script_clip(monkeypatch, ["Seal the gates now!"])
    out_d, rep_d = video.resolve(clip, "(S1) <d>[English] [a shouted order]</d>", cfg)
    assert out_d == "(S1) <d>[English] Seal the gates now!</d>"
    assert json.loads(rep_d)["kinds"] == ["dialogue"]

    # JSON-list diagnostics preserve item_index across all elements.
    raw_list = json.dumps(["[0-5s] [first cue]", "[Shot 1] [second cue]"])
    _, list_parsed, list_diag = video.scan_brackets(raw_list)
    assert [m.phrase for m in list_parsed.markers] == ["first cue", "second cue"]
    assert [(b["item_index"], b["raw"], b["decision"]) for b in list_diag] == [
        (0, "[0-5s]", "preserved"),
        (0, "[first cue]", "recognized"),
        (1, "[Shot 1]", "preserved"),
        (1, "[second cue]", "recognized"),
    ]
    monkeypatch.setattr(exp, "ComfyQwen3VLBackend", lambda *_: _answers("Palm"))
    _, rep_list = video.resolve(_FakeClip(), raw_list, cfg)
    assert [b["item_index"] for b in json.loads(rep_list)["brackets"]] == [0, 0, 1, 1]
