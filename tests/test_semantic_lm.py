"""CPU tests for semantic_lm with ComfyUI's own decoder classes and tokenizers at reduced size.

``COMFY_ROOT`` names the ComfyUI checkout.
"""
from __future__ import annotations

import functools
import inspect
import json
import re
import types

import pytest
import torch

import test_krea2_semantic_expand as base
from comfy import ops
from comfy.text_encoders import flux, gemma4, llama, qwen35

exp, nodes = base.exp, base.nodes
video = nodes.semantic_prompt
lm = video.semantic_lm
SMALL = dict(hidden_size=32, intermediate_size=48, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2)
QWEN_VOCAB = 151936


@functools.lru_cache(maxsize=1)
def _qwen():
    return flux.KleinTokenizer8B()


def _init(model, seed=0):
    generator = torch.Generator().manual_seed(seed)
    for name, param in model.named_parameters():
        param.requires_grad_(False)
        if "norm" in name:
            torch.nn.init.ones_(param)
        elif param.is_floating_point():
            param.copy_(torch.randn(param.shape, generator=generator) * 0.3)
    return model


class _Clip:
    """The parts of ``comfy.sd.CLIP`` that the resolver uses, around one decoder class."""

    def __init__(self, model_class, config=None, *, name="qwen3_8b", tokenizer=None, seed=0):
        transformer = _init(model_class({**SMALL, **(config or {})}, torch.float32, "cpu", ops.disable_weight_init), seed)
        te = torch.nn.Module()
        setattr(te, name, torch.nn.Module())
        getattr(te, name).transformer = transformer
        self.cond_stage_model, self.transformer = te, transformer
        self.tokenizer = tokenizer or _qwen()
        self.patcher = base._FakePatcher()
        self.patcher.model = te
        self.loads = 0

    def tokenize(self, text):
        return self.tokenizer.tokenize_with_weights(text)

    def load_model(self, tokens):
        self.loads += 1


@pytest.fixture
def working(monkeypatch):
    """Random weights cannot pass the self-check, so these tests state its result."""
    monkeypatch.setattr(lm.Resolver, "check", lm.ModelCheck(0.0, ""))


@pytest.fixture(autouse=True)
def _empty_caches():
    exp.clear_caches()


def _cfg(**kw):
    return exp.ExpandConfig(enabled=True, pool_mode="direct", **kw)


# -- what a model must have ----------------------------------------------------

def test_the_error_names_the_missing_part():
    clip = _Clip(llama.Qwen3_8B)
    assert lm.open_resolver(clip).lm.model_class == "Qwen3_8B"
    clip.transformer.model.lm_head.weight = None
    with pytest.raises(lm.ResolverUnsupported, match="does not contain lm_head.weight"):
        lm.open_resolver(clip)
    with pytest.raises(lm.ResolverUnsupported, match="no final normalization"):
        lm.open_resolver(_Clip(llama.Qwen3_8B, dict(final_norm=False)))
    with pytest.raises(lm.ResolverUnsupported, match="does not define logits"):
        lm.open_resolver(_Clip(llama.Llama2))
    with pytest.raises(lm.ResolverUnsupported, match="no tokenizer of the same name"):
        lm.open_resolver(_Clip(llama.Qwen3_8B, name="other"))
    encoder = _Clip(llama.Qwen3_8B)
    encoder.cond_stage_model = torch.nn.Linear(2, 2)
    with pytest.raises(lm.ResolverUnsupported, match="no causal decoder"):
        lm.open_resolver(encoder)
    with pytest.raises(lm.ResolverUnsupported, match="do not belong together"):
        lm.open_resolver(_Clip(llama.Qwen3_8B, dict(vocab_size=5000)))


def test_a_tied_model_needs_no_projection_and_a_separate_one_is_used():
    tied = _Clip(llama.Qwen3_4B, name="qwen3_8b")
    assert lm.open_resolver(tied).lm.transformer is tied.transformer
    clip = _Clip(llama.Qwen3_8B)
    hidden = torch.randn(1, 1, 32)
    before = clip.transformer.logits(hidden).clone()
    clip.transformer.model.lm_head.weight.mul_(2)
    assert torch.allclose(clip.transformer.logits(hidden), before * 2)


def test_the_self_check_refuses_weights_that_are_no_language_model(monkeypatch):
    clip = _Clip(llama.Qwen3_8B)
    with pytest.raises(lm.ResolverUnsupported, match="does not work as a language model"):
        video.resolve(clip, "Trees: [[tropical plants]].", _cfg())
    # The failure is stored, so another run does not repeat the pass.
    monkeypatch.setattr(lm.Resolver, "_run_check", lambda self: pytest.fail("checked again"))
    with pytest.raises(lm.ResolverUnsupported, match="does not work as a language model"):
        video.resolve(clip, "Trees: [[tropical plants]].", _cfg())


def test_the_self_check_refuses_a_projection_without_its_scale(monkeypatch):
    clip = _Clip(llama.Qwen3_8B)
    ids = exp._raw_encode_ids(_qwen().qwen3_8b.tokenizer, lm.CHECK_ANSWER)
    copied = torch.nn.functional.one_hot(torch.tensor(ids), QWEN_VOCAB).float()[:, None] * 50
    monkeypatch.setattr(clip.transformer, "logits", lambda x: copied, raising=False)
    assert 0 < lm.open_resolver(clip).check.spread < 1
    exp.clear_caches()
    copied = copied * 1000
    with pytest.raises(lm.ResolverUnsupported, match="without its scale"):
        lm.open_resolver(clip).check


@pytest.mark.parametrize("starts_reasoning", [False, True])
def test_a_reasoning_model_gets_a_closed_block(monkeypatch, starts_reasoning):
    clip = _Clip(llama.Qwen3_8B)
    tok = _qwen().qwen3_8b.tokenizer
    answer = exp._raw_encode_ids(tok, lm.CHECK_ANSWER)
    first = exp._raw_encode_ids(tok, "<think>") if starts_reasoning else answer[:1]
    copied = torch.nn.functional.one_hot(torch.tensor(first + answer[1:]), QWEN_VOCAB).float()[:, None] * 50
    monkeypatch.setattr(clip.transformer, "logits", lambda x: copied, raising=False)
    prefix, suffix = lm.open_resolver(clip).name_frame()
    assert suffix.endswith("</think>\n\n") is starts_reasoning
    assert lm.open_resolver(clip).frame("S")[1] == suffix


# -- formats and tokenizers ----------------------------------------------------

def test_the_krea2_encoder_keeps_its_requests(working):
    clip = _Clip(llama.Qwen3_4B, name="qwen3vl_4b", tokenizer=base._tokenizer())
    resolver = lm.open_resolver(clip)
    assert resolver.name_frame() == exp.effective_template(clip.tokenizer)
    assert resolver.member_prompt("a", "b") == exp.MEMBER_CHECK_TEMPLATE.format(subject="a", answer="b")
    native = object.__new__(exp.ComfyQwen3VLBackend)
    native.__init__(clip, resolver.tok)
    ours = lm.BatchedBackend(resolver)
    for a, b in ((native.use, ours.use), (native.ends, ours.ends), (native.breaks, ours.breaks)):
        assert torch.equal(a, b)
    assert min(resolver.control_ids) == exp.SPECIAL_ID_MIN


class _PieceTokenizer:
    """A tokenizer without the Hugging Face interface: it adds a start token and reads control tokens as letters."""

    def __init__(self):
        pieces = ["<bos>", "<eos>", "<start_of_turn>", "<end_of_turn>", "\n", "\u010a"]
        pieces += [chr(c) for c in range(32, 127)]
        self.vocab = {p: i for i, p in enumerate(pieces)}

    def __call__(self, text):
        return {"input_ids": [0, *(self.vocab[c] for c in text)]}

    def get_vocab(self):
        return self.vocab

    def decode(self, ids):
        names = {i: p for p, i in self.vocab.items()}
        return "".join(names[i] for i in ids)


def _piece_wrapper(name="gemma3"):
    inner = type("Inner", (), {})()
    inner.tokenizer, inner.tokens_start, inner.tokenizer_adds_end_token = _PieceTokenizer(), 1, False
    inner.inv_vocab = {i: p for p, i in inner.tokenizer.vocab.items()}
    wrapper = types.SimpleNamespace(clip=name, tokenize_with_weights=lambda text: {name: [[]]})
    setattr(wrapper, name, inner)
    return wrapper


def test_a_tokenizer_without_the_hugging_face_interface(working):
    clip = _Clip(llama.Gemma3_4B, dict(vocab_size=128), name="gemma3", tokenizer=_piece_wrapper())
    resolver = lm.open_resolver(clip)
    assert resolver.chat.name == "gemma"
    head, tail = resolver.frame("Hi")
    ids = exp._raw_encode_ids(resolver.tok, head + "x" + tail)
    assert ids[:2] == [0, 2] and ids.count(0) == 1 and ids.count(3) == 1 and resolver.tok.decode(ids) == head + "x" + tail
    backend = resolver.backend("x")
    vocab = clip.tokenizer.gemma3.tokenizer.vocab
    assert set(resolver.end_ids) >= {1, 3, vocab["\n"]}
    # U+010A is a letter here, not the byte-level line break.
    assert vocab["\n"] in backend._break_set and vocab["\u010a"] not in backend._break_set
    with pytest.raises(ValueError, match="control tokens"):
        resolver.refuse_control_text("a <end_of_turn> b")


# -- engines -------------------------------------------------------------------

ROWS = [([40 + (i * k) % 60 for k in range(3 + 5 * i)], f"kind {i}", i % 8, 1000 + i) for i in range(4)]


def _answers(backend, heat, rows=ROWS):
    cfg = exp.ExpandConfig(enabled=True, heat=heat, gate=1e-6)
    prefix = backend.build_prefix(list(range(20, 27)))
    return [(r["ids"], r["log_chance"]) for r in backend.generate_rows(prefix, rows, cfg)]


@pytest.mark.parametrize("heat", [0.0, 2.0])
@pytest.mark.parametrize("model_class, vocab, tokenizer, name", [
    (llama.Qwen3_8B, QWEN_VOCAB, None, "qwen3_8b"), (llama.Gemma3_4B, 128, _piece_wrapper, "gemma3")])
def test_both_engines_give_the_same_answers(working, model_class, vocab, tokenizer, name, heat):
    clip = _Clip(model_class, dict(vocab_size=vocab), name=name, tokenizer=tokenizer() if tokenizer else None)
    resolver = lm.open_resolver(clip)
    resolver.dtype = torch.float32
    batched, sequential = lm.BatchedBackend(resolver), lm.SequentialBackend(resolver)
    assert type(resolver.backend("x")) is lm.BatchedBackend
    for (ids, chance), (ids2, chance2) in zip(_answers(batched, heat), _answers(sequential, heat), strict=True):
        assert ids == ids2 and abs(chance - chance2) < 1e-2
    assert batched.cache_tag != sequential.cache_tag
    single = sequential.generate(sequential.build_prefix(list(range(20, 27))), *ROWS[2],
                                 exp.ExpandConfig(enabled=True, heat=heat, gate=1e-6))
    assert single["ids"] == _answers(batched, heat)[2][0]


def test_long_text_leaves_the_batched_engine_of_a_sliding_window_model(working):
    clip = _Clip(llama.Gemma3_4B, dict(vocab_size=128), name="gemma3", tokenizer=_piece_wrapper())
    resolver = lm.open_resolver(clip)
    window = resolver._window
    assert window and resolver.engine_class("x" * (window - 512)) is lm.BatchedBackend
    assert resolver.engine_class("x" * (window - 511)) is lm.SequentialBackend


def _hybrid(config_dict, dtype, device, operations):
    model = qwen35.Qwen35.__new__(qwen35.Qwen35)
    torch.nn.Module.__init__(model)
    config = qwen35._make_config("qwen35_2b", dict(SMALL, num_hidden_layers=4, vocab_size=QWEN_VOCAB))
    model.model, model.dtype = qwen35.Qwen35Transformer(config, device=device, dtype=dtype, ops=operations), dtype
    model.mtp = model.dflash = None  # newer ComfyUI versions look for draft layers
    return model


def _shared_kv(config_dict, dtype, device, operations):
    model = type("Text", (gemma4.Gemma4Base,), {}).__new__(gemma4.Gemma4Base)
    torch.nn.Module.__init__(model)
    config = gemma4.Gemma4Config(**dict(SMALL, num_hidden_layers=8, num_kv_shared_layers=2, vocab_size=QWEN_VOCAB,
                                        hidden_size_per_layer_input=4))
    model.model, model.dtype = gemma4.Gemma4Transformer(config, device=device, dtype=dtype, ops=operations), dtype
    return model


@pytest.mark.parametrize("model_class", [_hybrid, _shared_kv])
def test_other_layer_states_follow_the_models_own_generation(working, model_class):
    clip = _Clip(model_class)
    resolver = lm.open_resolver(clip)
    resolver.dtype = torch.float32
    backend = resolver.backend("x")
    assert type(backend) is lm.SequentialBackend
    prompt = [*range(20, 27), *ROWS[2][0]]
    hidden, feed = backend._rows_prefill(backend.build_prefix(prompt[:7]), [prompt[7:], prompt[7:12]], 6)
    ours = []
    for _ in range(6):
        token = clip.transformer.logits(hidden)[:, -1].argmax(-1, keepdim=True)
        ours.append(int(token[0]))
        hidden = feed(token)
    ids = torch.tensor([prompt])
    embeds = clip.transformer.model.embed_tokens(ids).float()
    extra = {}
    if "model_state" in inspect.signature(llama.BaseGenerate.generate).parameters:
        from comfy.model_state import ModelState
        extra["model_state"] = ModelState()
    theirs = clip.transformer.generate(embeds, do_sample=False, max_length=6, repetition_penalty=1.0, stop_tokens=[],
                                       execution_dtype=torch.float32, initial_input_ids=ids, **extra)
    assert ours == theirs


def test_a_replaced_forward_pass_leaves_the_batched_engine():
    core = _Clip(llama.Qwen3_8B).transformer.model
    assert lm.supports_batched_engine(core)
    layer = core.layers[1]
    layer.forward = lambda *a, **k: None
    assert not lm.supports_batched_engine(core)


# -- answers that repeat the phrase ------------------------------------------------

@pytest.mark.parametrize("count", [2, 6])  # row by row, and one group
@pytest.mark.parametrize("second, expected", [("Rattan", "Rattan Chair"), (None, "Chair"), ("", "Chair")])
def test_an_answer_that_repeats_the_phrase_gets_a_more_specific_request(working, monkeypatch, count, second, expected):
    clip = _Clip(llama.Qwen3_8B)
    asked = []

    def answer(row):
        text = resolver.tok.decode(row[0])
        asked.append("more specific than the subject" in text)
        name = row[1].removeprefix("a ").title()
        if asked[-1] and second is not None:
            name = f"{second} {name}" if second else exp.UNFINISHED
        ids = [] if name == exp.UNFINISHED else exp._raw_encode_ids(resolver.tok, name)
        return {"text": name, "ids": ids, "raw_text": name}

    resolver = lm.open_resolver(clip)
    stub = types.SimpleNamespace(build_prefix=lambda ids: (), cache_tag="stub", hf_tok=resolver.tok,
                                 generate=lambda kv, ids, phrase, slot, seed, cfg: answer((ids, phrase)),
                                 generate_rows=lambda kv, rows, cfg: [answer(r) for r in rows])
    monkeypatch.setattr(lm.Resolver, "backend", lambda self, text="": stub)
    names = ["a chair", "a table", "a lamp", "a sofa", "a shelf", "a stool"][:count]
    out, report = video.resolve(clip, ", ".join(f"[[{n}]]" for n in names) + ".", _cfg())
    assert f"a chair, {expected}" in out
    assert asked[0] is False and asked[-1] is True
    entry = json.loads(report)["resolver"]["entries"][0]
    assert entry["attempt_log"][0]["result"] == "echo" and entry["answer"] == expected and not entry["falls_back"]


def test_markdown_emphasis_around_an_insert_is_removed():
    assert video.clean_answer("yoga", "**Mountain Pose**.", "She does ", ".") == "Mountain Pose"
    assert video.clean_answer("dialogue", '**"Keep breathing."**', "She says: ", "") == '"Keep breathing."'


# -- models that run out of answers ---------------------------------------------------

def _stub(monkeypatch, answer):
    clip = _Clip(llama.Qwen3_8B)
    resolver = lm.open_resolver(clip)

    def one(ids, phrase):
        name = answer(phrase)
        return {"text": name, "raw_text": name, "ids": exp._raw_encode_ids(resolver.tok, name)}

    stub = types.SimpleNamespace(build_prefix=lambda ids: (), cache_tag="stub", hf_tok=resolver.tok,
                                 generate=lambda kv, ids, phrase, slot, seed, cfg: one(ids, phrase),
                                 generate_rows=lambda kv, rows, cfg: [one(r[0], r[1]) for r in rows])
    monkeypatch.setattr(lm.Resolver, "backend", lambda self, text="": stub)
    return clip


@pytest.mark.parametrize("phrase, kind", [
    ("Various actions and poses", "action"), ("Various actions / poses", "action"), ("facial expressions", "action"),
    ("camera movements", "camera"), ("yoga poses", "yoga"), ("short replies", "dialogue"),
    ("action figures", "category"), ("a dance pose", "category")])
def test_plural_instructions_ask_for_an_insert(phrase, kind):
    assert video.intent(phrase, "She does ") == kind


def test_repeated_action_markers_continue_when_the_model_runs_out(working, monkeypatch):
    answers = iter(["turns toward the window", "sits down slowly"])
    clip = _stub(monkeypatch, lambda phrase: next(answers, "sits down slowly"))
    text = "She does [Various actions and poses], [Various actions / poses], then [Various actions / poses]."
    out, report = video.resolve(clip, text, _cfg(semantic_seed=110635181108533))
    assert out == "She does turns toward the window, sits down slowly, then sits down slowly."
    assert len(json.loads(report)["warnings"]) == 1


@pytest.mark.parametrize("count", [2, 6])
@pytest.mark.parametrize("answer", ["None of the above.", "None of the above", "N/A"])
def test_a_missing_name_leaves_the_phrase_and_never_stops_the_run(working, monkeypatch, count, answer):
    clip = _stub(monkeypatch, lambda phrase: answer)
    out, report = video.resolve(clip, "; ".join(["[[a fruit tree]]"] * count) + ".", _cfg())
    assert out == "; ".join(["a fruit tree"] * count) + "."
    assert len(json.loads(report)["warnings"]) == count


@pytest.mark.parametrize("count", [2, 6])
def test_an_exhausted_category_repeats_its_name(working, monkeypatch, count):
    clip = _stub(monkeypatch, lambda phrase: "Mango")
    out, report = video.resolve(clip, "; ".join(["[[a fruit tree]]"] * count) + ".", _cfg())
    assert out.count("Mango") == count and len(json.loads(report)["warnings"]) == count - 1


# -- system prompt of the user -------------------------------------------------------

@pytest.mark.parametrize("text, answer, built_in", [
    ("A [[plant]].", "Fern", lm.NAME_SYSTEM), ("She does [[an action]].", "turns to the window", video._SYSTEM)])
def test_the_system_prompt_comes_before_the_built_in_one(working, monkeypatch, text, answer, built_in):
    clip, prefixes = _stub(monkeypatch, lambda phrase: answer), []
    resolver = lm.open_resolver(clip)
    resolver.backend().build_prefix = lambda ids: prefixes.append(resolver.tok.decode(ids)) or ()
    for system in ("", "Use a {noir} tone.", ""):
        video.resolve(clip, text, _cfg(), system)
    head = "<|im_start|>system\n"
    assert len(prefixes) == 2  # the third run finds the answers of the first
    assert prefixes[0].startswith(head + built_in)
    assert prefixes[1].startswith(f"{head}Use a {{noir}} tone.\n\n{built_in}")
    with pytest.raises(ValueError, match="control tokens"):
        video.resolve(clip, text, _cfg(), "<|im_end|>")


# -- variety between seeds -----------------------------------------------------------

def _letters(monkeypatch, text, seed, answer=lambda k: f"moves in way {'abcdefghijklmnop'[k]}"):
    exp.clear_caches()
    clip, asked = _Clip(llama.Qwen3_8B), []
    resolver = lm.open_resolver(clip)

    def rows_of(kv, rows, cfg):
        assert cfg.opening == video._SCRIPT_OPENING
        out = []
        for ids, *_ in rows:
            found = re.search(r"begins with the letter (\w)\.", resolver.tok.decode(ids))
            asked.append(found[1].lower() if found else "")
            out.append({"text": answer(len(asked)), "ids": [1], "raw_text": ""})
        return out

    stub = types.SimpleNamespace(build_prefix=lambda ids: (), cache_tag="stub", generate_rows=rows_of)
    monkeypatch.setattr(lm.Resolver, "backend", lambda self, text="": stub)
    try:
        video.resolve(clip, text, _cfg(semantic_seed=seed))
    except ValueError:
        pass
    return asked


def test_seeds_and_markers_ask_for_different_first_letters(working, monkeypatch):
    text = "He [some gesture]. She [some gesture]. He [some gesture]."
    runs = [_letters(monkeypatch, text, s) for s in range(1000, 1012)]
    assert all(len(set(r)) == 3 for r in runs) and len({r[0] for r in runs}) >= 5
    assert runs[3] == _letters(monkeypatch, text, 1003)


def test_the_last_attempt_has_no_letter(working, monkeypatch):
    first, second, last = _letters(monkeypatch, "He [some gesture].", 5, answer=lambda k: exp.UNFINISHED)
    assert first and second and first != second and last == ""


@pytest.mark.parametrize("left, latin", [
    ("He says: <d>[English] ", True), ("Er sagt: <d>[German] ", True), ("He says: <d>[Japanese] ", False),
    ("He says: <d>[Mandarin Chinese] ", False), ("\u041e\u043d \u0433\u043e\u0432\u043e\u0440\u0438\u0442: ", False)])
def test_dialogue_without_latin_letters_gets_no_letter(left, latin):
    assert bool(video.first_letter("dialogue", left, 1, 0)) is latin


# -- model changes ---------------------------------------------------------------

def _pick(seed):
    return lambda phrase, slot, ds: f"{['Palm', 'Fern'][seed]} {'abcdefgh'[ds % 8]}"


def test_models_do_not_share_answers_or_states(working, monkeypatch):
    clips = [_Clip(llama.Qwen3_8B, seed=s) for s in (0, 1)]
    calls = []

    def backend(self, text=""):
        index = next(i for i, c in enumerate(clips) if c is self.clip)
        calls.append(index)
        stub = base._answers(_pick(index))
        stub.generate_rows = lambda kv, rows, cfg: [{"text": f"{['Tree', 'Boat'][index]} Pose"} for _ in rows]
        return stub

    monkeypatch.setattr(lm.Resolver, "backend", backend)
    text = "A [[plant]]. She does a [[yoga pose]]."

    def run(index, prompt=text, seed=4):
        calls.clear()
        out, report = video.resolve(clips[index], prompt, _cfg(semantic_seed=seed))
        return out, json.loads(report)["script_cache_key"], len(calls)

    first, second = run(0), run(1)
    assert "Palm" in first[0] and "Tree Pose" in first[0] and "Fern" in second[0] and "Boat Pose" in second[0]
    assert first[1] != second[1] and first[2] and second[2]
    assert run(1, text + " Night.")[2] and run(1, seed=5)[2]
    # Both models find their own stored answers again.
    assert run(0) == (*first[:2], 0) and run(1) == (*second[:2], 0)
    assert run(1, seed=5)[2] == 0


def test_prefix_states_of_engines_and_models_have_their_own_keys(working):
    keys = set()
    for seed in (0, 1):
        resolver = lm.open_resolver(_Clip(llama.Qwen3_8B, seed=seed))
        identity = resolver.identity("a", "b")
        for engine in (lm.BatchedBackend, lm.SequentialBackend):
            keys.add(exp.prefix_cache_key(resolver.clip.cond_stage_model, identity, [1, 2], engine(resolver).cache_tag))
    assert len(keys) == 4


def test_the_check_runs_once_for_each_model_and_patch(monkeypatch):
    runs = []
    monkeypatch.setattr(lm.Resolver, "_run_check", lambda self: runs.append(1) or lm.ModelCheck(0.0, ""))
    clip = _Clip(llama.Qwen3_8B)
    for _ in range(3):
        assert lm.open_resolver(clip).check.reasoning == ""
    assert len(runs) == 1
    clip.patcher.patches_uuid = "u-2"
    clip.patcher.patches = {"k": [(1.0, torch.ones(1), 1.0, None, None)]}
    assert lm.open_resolver(clip).check and len(runs) == 2
    assert lm.open_resolver(_Clip(llama.Qwen3_8B)).check and len(runs) == 3


# -- files without their projection ----------------------------------------------

def test_the_loader_moves_the_whole_projection(tmp_path, monkeypatch):
    import comfy.sd
    from safetensors.torch import save_file

    embed = torch.randn(10, 4)
    record = torch.tensor(list(json.dumps({"format": "float8_e4m3fn"}).encode()), dtype=torch.uint8)
    save_file({"model.embed_tokens.weight": embed, "lm_head.weight": torch.zeros(10, 4)}, str(tmp_path / "model.safetensors"))
    save_file({"lm_head.weight": embed.to(torch.float8_e4m3fn), "lm_head.weight_scale": torch.ones(1),
               "lm_head.comfy_quant": record, "model.embed_tokens.weight": embed}, str(tmp_path / "head.safetensors"))
    save_file({"lm_head.weight": torch.zeros(10, 5)}, str(tmp_path / "wide.safetensors"))
    seen = []

    def load(states, **kwargs):
        seen.append(states[0])
        return _Clip(llama.Qwen3_8B if len(seen) == 1 else llama.Qwen3_4B)

    monkeypatch.setattr(comfy.sd, "load_text_encoder_state_dicts", load)
    paths = {n: str(tmp_path / f"{n}.safetensors") for n in ("model", "head", "wide")}
    clip = lm.load_with_projection(paths["model"], paths["head"])
    assert set(seen[0]) == {"model.embed_tokens.weight", "model.lm_head.weight", "model.lm_head.weight_scale",
                            "model.lm_head.comfy_quant"}
    assert seen[0]["model.lm_head.weight"].dtype == torch.float8_e4m3fn
    restore, arguments = clip.patcher.cached_patcher_init
    assert restore is lm._load_patcher and arguments[:2] == (paths["model"], paths["head"])
    with pytest.raises(ValueError, match="no separate output projection"):
        lm.load_with_projection(paths["model"], paths["head"])
    with pytest.raises(ValueError, match="different architectures"):
        lm.load_with_projection(paths["model"], paths["wide"])
    with pytest.raises(ValueError, match="no embed_tokens.weight"):
        lm.load_with_projection(paths["wide"], paths["head"])
    save_file({"a": torch.zeros(1)}, str(tmp_path / "none.safetensors"))
    with pytest.raises(ValueError, match="no lm_head.weight"):
        lm.load_with_projection(paths["model"], str(tmp_path / "none.safetensors"))

