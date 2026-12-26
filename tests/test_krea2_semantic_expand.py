"""CPU tests for krea2_semantic_expand with real ComfyUI Krea2Tokenizer and semantic_nodes."""
from __future__ import annotations

import gc
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import types

import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
if "--cpu" not in sys.argv:
    sys.argv.append("--cpu")
if "/home/toor/ComfyUI" not in sys.path:
    sys.path.insert(0, "/home/toor/ComfyUI")

import comfy.options
comfy.options.enable_args_parsing()
from comfy.text_encoders.krea2 import Krea2Tokenizer
from transformers import AutoTokenizer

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
RESEARCH_TOK_DIR = "/home/toor/semantic-expansion-runs/hf/hub/models--Qwen--Qwen3-VL-4B-Instruct/snapshots/ebb281ec70b05090aa6165b016eac8ec08e71b17"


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
        self.tokenizer = Krea2Tokenizer()
        self.patcher = patcher or _FakePatcher()
        self.cond_stage_model = cond_stage_model or _FakeTE()
        self.tokenizer_metadata = {"name": "Krea2Tokenizer"}
        self.tokenizer_options = dict(tokenizer_options or {})
        self.use_clip_schedule = use_clip_schedule
        self.encode_calls = []

    def tokenize(self, text):
        opts = dict(self.tokenizer_options)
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


def test_direct_token_id_splice_matches_research_phrase_images_expanded():
    hf = _hf()
    c_tok = Krea2Tokenizer()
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
        p_rows = exp._rows_for_user_span(c_tok.qwen3vl_4b.tokenizer, spliced_ids, prefix, expanded_text, p_sp[0], tokenizer=c_tok)
        c_rows = exp._rows_for_user_span(c_tok.qwen3vl_4b.tokenizer, spliced_ids, prefix, expanded_text, c_sp[0], tokenizer=c_tok)
        assert p_rows and c_rows and max(p_rows) < min(c_rows)
        # Verify exact agreement with krea2_semantic._Alignment row indices (incl. split UTF-8 CJK).
        assert list(p_rows) == list(align.rows(phrase, p_sp[0][0], p_sp[0][1]))
        assert list(c_rows) == list(align.rows(cand, c_sp[0][0], c_sp[0][1]))


def test_native_vocab_masks_single_line_extraction_and_escaped_parens():
    c_tok = Krea2Tokenizer()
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
    assert opt_keys[-4:] == ["semantic_expand", "semantic_seed", "expand_pool_mode", "expand_reject_duplicates"]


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
        "text": f"kind_{ds % 100}_{sl}", "raw_text": f"kind_{ds % 100}_{sl}",
        "ids": hf(f"kind_{ds % 100}_{sl}", add_special_tokens=False).input_ids, "seconds": 0.01,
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

    # Unfinished answer falls back cleanly and never poisons pool cache.
    unf_stub = _StubBackend(lambda ph, sl, ds, cfg: {"text": exp.UNFINISHED, "raw_text": "", "ids": [], "seconds": 0.01})
    pc_u, cc_u = exp.PrefixKVCache(), exp.PoolCache()
    _, clean_u, rep_u = exp.resolve_and_tokenize(
        clip_c, "A [[toy]].", exp.ExpandConfig(enabled=True, semantic_seed=0),
        prefix_cache=pc_u, pool_cache=cc_u, backend_factory=lambda c, t: unf_stub,
    )
    assert clean_u == "A toy." and rep_u.entries[0].falls_back is True and len(cc_u) == 0


def test_multimodal_scheduled_hooks_and_malformed_markers():
    clip_mm = _FakeClip(tokenizer_options={"images": [torch.zeros(1, 3, 8, 8)]})
    _, txt_mm, rep_mm = exp.resolve_and_tokenize(clip_mm, "A [[toy]].", exp.ExpandConfig(enabled=True))
    assert rep_mm.bypassed_reason == "multimodal_inputs_active" and txt_mm == "A [[toy]]."

    clip_hk = _FakeClip(patcher=_FakePatcher(forced_hooks=object()), use_clip_schedule=True)
    _, txt_hk, rep_hk = exp.resolve_and_tokenize(clip_hk, "A [[toy]].", exp.ExpandConfig(enabled=True))
    assert rep_hk.bypassed_reason == "scheduled_clip_hooks_active" and txt_hk == "A [[toy]]."

    # Non-JSON-serializable tokenizer metadata never breaks cache key generation.
    clip_obj = _FakeClip()
    clip_obj.tokenizer_metadata = {"extra": object()}
    ident = exp._model_identity(clip_obj, "p", "s", "bf16", "fp8")
    assert isinstance(exp.pool_cache_key(cfg=exp.ExpandConfig(), block_id=0, draw_seed=1, prompt_text="x", marker_span=(0, 1), phrase="x", identity=ident), str)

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

    # 5. Duplicate then unfinished retries exhausted -> fallback_unfinished, NOT cached.
    _c5, clean_fb, rep_fb, cc_fb, _ = _run_seq(["Bulk carrier", "Bulk carrier", exp.UNFINISHED, exp.UNFINISHED])
    e_fb = rep_fb.entries[0]
    assert e_fb.duplicate_status == "fallback_unfinished" and e_fb.attempts == 3
    assert e_fb.duplicate_rejection_attempted is True and e_fb.unfinished_retry_attempted is True
    assert e_fb.duplicate_rejection_succeeded is False and e_fb.duplicate_rejected is False
    assert e_fb.retries_exhausted is True and e_fb.falls_back is True
    assert clean_fb == "A ship." and len(cc_fb) == 0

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
        patcher.model_options["transformer_options"]["patches"] = {"attn": [object()]}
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
