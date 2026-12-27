"""Replay managed prompt transport using local DoRA, Impact, Continuum and ComfyUI checkouts.

Set DORA_REPO_ROOT, IMPACT_PACK_SOURCE, H3_CONTINUUM_SOURCE and COMFY_ROOT.
Run pytest on this file with --rootdir=tests --confcutdir=tests.
"""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

for key in ("DORA_REPO_ROOT", "IMPACT_PACK_SOURCE", "H3_CONTINUUM_SOURCE", "COMFY_ROOT"):
    if not os.environ.get(key):
        pytest.skip(f"Set {key} for integration tests", allow_module_level=True)

os.environ["COMFYUI_PATH"] = os.environ["COMFY_ROOT"]
sys.path.insert(0, str(Path(os.environ["DORA_REPO_ROOT"]) / "tests"))
import test_managed_transport_end_to_end as transport
from test_managed_transport_end_to_end import reviewed_stack
import importlib.util

spec = importlib.util.spec_from_file_location("dora_fixtures", Path(sys.path[0]) / "conftest.py")
fixtures = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixtures)
dora_modules = fixtures.dora_modules
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_krea2_semantic_expand import fake_language_model  # noqa: E402,F401  (autouse)


@pytest.mark.parametrize("marker", ["[[yoga action]]", "[YOGA ACTION]"])
def test_managed_script_to_physical_tokenizer(reviewed_stack, monkeypatch, marker):
    import test_krea2_semantic_expand as t
    from comfy.text_encoders.minimax import MiniMaxH3Tokenizer

    nodes, bridge, prompts, handler, processor, _, physical, runtime, masked = reviewed_stack
    raw = "<Picture 1> __managed/shared__\n\n" + "\n".join(
        f"[{i}-{i+5}s]\nShe performs {marker}." for i in [0, 5, 10])
    char = transport._character(raw)
    store = nodes._get_state_manager_store()
    store.replace([char], store.snapshot()["revision"])
    data = transport._queue(nodes, char)
    p = data["prompt"]
    consumer = p["260"]["inputs"]
    consumer["sequence_prompt"] = ["364", 0]
    p["364"] = {"class_type": "Krea2SemanticPrompt", "inputs": {"text": ["251", 0]}}
    bridge.materialize_state_manager_impact_prompts(
        data, resolve_payload=nodes._resolve_dora_state_payload,
        resolve_snapshot=nodes._resolve_dora_state_payload_snapshot,
        library_user_from_ui_state=nodes._queued_library_user_from_ui_state,
        text_for_box=nodes._state_payload_text_for_box, ordering_verified=True)
    assert not consumer["managed_prompt_source_json"]
    assert p["251"]["inputs"]["wildcard_text"] == raw
    handler(data)
    text = processor().doit(**p["251"]["inputs"])[0]
    assert text.count(marker) == 3 and "SHARED_ENV_SENTINEL" in text
    node = t.nodes.Krea2SemanticPrompt()
    assert node.check_lazy_status(text, True) == ["resolver_clip"]
    names = ["Tree Pose", "Mountain Pose", "Warrior II"]
    clip, calls = t._script_clip(monkeypatch, names)
    out, _ = node.expand(text, True, 100, "direct", resolver_clip=clip)
    assert len(calls) == 3
    plan = prompts.build_sampler_prompt_plan(
        prompt_mode="Auto", prompt_script=out, sequence_prompt=out, prompt_plan=None,
        chunks=3, chunk_seconds=5.0, managed_prompt_source_json=consumer["managed_prompt_source_json"])
    assert plan["prompts"] == [f"<Picture 1> SHARED_ENV_SENTINEL\n\nShe performs {name}." for name in names]
    descriptor = physical.make_physical_sample_descriptor(
        group_id="chunk:2", logical_indices=(1,), retained_before=120, context_frames=24,
        total_frames=144, target_duration_frames=360, continuation_method=masked.CONTINUATION_GUIDE,
        initial_state_origin="sequence", include_first=False, include_last=False,
        presentation_contract={"include_first": False, "include_last": False}, guided_overlap=True)
    monkeypatch.setattr(runtime, "physical_prompt_compiler_enabled", lambda: True)
    tokenizer = MiniMaxH3Tokenizer()

    class Capture:
        def tokenize(self, prompt, **kwargs):
            self.text = prompt
            return tokenizer.tokenize_with_weights(prompt, **kwargs)

        def encode_from_tokens_scheduled(self, tokens):
            assert tokens["qwen3vl_32b"][0]
            return [["conditioning", {}]]

    capture = Capture()
    runtime.encode_physical_prompt_conditioning(
        clip=capture, plan=plan, descriptor=descriptor, legacy_text=plan["prompts"][1],
        assets=SimpleNamespace(first_image=None, last_image=None), include_first=False, include_last=False)
    assert "Mountain Pose" in capture.text and marker not in capture.text and "<Picture 1>" in capture.text


def test_executor_lazy_seed_and_preview(monkeypatch):
    import asyncio
    import integration_krea2_wildcard_execution as driver
    import test_krea2_semantic_expand as t
    import execution
    import nodes
    from comfy_extras.nodes_preview_any import PreviewAny

    calls = []

    class Loader:
        RETURN_TYPES = ("CLIP",)
        FUNCTION = "load"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {}}

        def load(self):
            calls.append("load")
            return (t._FakeClip(),)

    class Source:
        RETURN_TYPES = ("STRING",)
        FUNCTION = "run"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"value": ("STRING", {"multiline": True})}}

        def run(self, value):
            return (value,)

    def generate(clip, scene, jobs, cfg):
        calls.append(cfg.semantic_seed)
        return [{"answer": "Tree Pose"}], False

    monkeypatch.setattr(t.nodes.semantic_prompt, "generate", generate)
    for name, cls in dict(ScriptSource=Source, ScriptLoader=Loader, PreviewAny=PreviewAny,
                          Krea2SemanticPrompt=t.nodes.Krea2SemanticPrompt).items():
        monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, name, cls)
    executor = execution.PromptExecutor(driver.Server(), cache_type=execution.CacheType.CLASSIC,
                                        cache_args={"lru": 0, "ram": 0, "ram_inactive": 0})
    marker = "[[yoga action]]"
    cases = [("plain", True, 0), (marker, False, 1), (marker, True, 2), (marker, True, 2), (marker, True, 3)]
    for index, (text, enabled, seed) in enumerate(cases):
        graph = {
            "1": dict(class_type="ScriptLoader", inputs={}),
            "2": dict(class_type="ScriptSource", inputs=dict(value=text)),
            "3": dict(class_type="Krea2SemanticPrompt", inputs=dict(
                resolver_clip=["1", 0], text=["2", 0], semantic_expand=enabled, semantic_seed=seed,
                expand_pool_mode="direct", expand_reject_duplicates=False, expand_member_check=False)),
            "4": dict(class_type="PreviewAny", inputs=dict(source=["3", 0])),
            "5": dict(class_type="PreviewAny", inputs=dict(source=["3", 1])),
        }
        valid = asyncio.run(execution.validate_prompt(str(index), graph, None))
        assert valid[0], valid
        result = executor.execute(graph, str(index), {}, valid[2])
        run = result if result is not None else executor
        assert run.success
        outputs = run.history_result["outputs"]
        assert outputs["4"]["text"][0] == ("Tree Pose" if index >= 2 else text)
        assert json.loads(outputs["5"]["text"][0])["semantic_seed"] == seed
        if index < 2:
            assert not calls
    assert calls == ["load", 2, 3]


@pytest.mark.parametrize("cache_name", ["CLASSIC", "LRU"])
def test_executor_af_cache_and_multiprompt_matrix(monkeypatch, cache_name):
    import asyncio
    import hashlib
    import integration_krea2_wildcard_execution as driver
    import test_krea2_semantic_expand as t
    import execution
    import nodes
    from comfy_extras.nodes_preview_any import PreviewAny

    exp = t.exp
    exp.clear_caches()
    calls = []
    consumed = []

    class Loader:
        RETURN_TYPES = ("CLIP",)
        FUNCTION = "load"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {}}

        def load(self):
            return (t._FakeClip(),)

    class Source:
        RETURN_TYPES = ("STRING",)
        FUNCTION = "run"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"value": ("STRING", {"multiline": True})}}

        def run(self, value):
            return (value,)

    class ListSource:
        RETURN_TYPES = ("STRING",)
        OUTPUT_IS_LIST = (True,)
        FUNCTION = "run"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"items_json": ("STRING", {"multiline": True})}}

        def run(self, items_json):
            return (json.loads(items_json),)

    class Sink:
        RETURN_TYPES = ()
        OUTPUT_NODE = True
        FUNCTION = "run"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"text": ("STRING", {"forceInput": True})}}

        @classmethod
        def IS_CHANGED(cls, **kwargs):
            return float("nan")

        def run(self, text):
            consumed.append(text)
            return {}

    class Backend:
        def __init__(self, clip, tok):
            self.tok = tok

        def build_prefix(self, ids):
            return ("p",)

        def generate_rows(self, kv, rows, cfg):
            out = []
            for tail_ids, phrase, slot, ds in rows:
                digest = hashlib.sha256(exp._raw_decode(self.tok, tail_ids).encode("utf-8")).hexdigest()[:8]
                calls.append((phrase, slot, ds, digest))
                out.append({"text": f"ACT s{slot} d{ds % 97} {digest}"})
            return out

        def generate(self, kv, tail_ids, phrase, slot, ds, cfg):
            digest = hashlib.sha256(exp._raw_decode(self.tok, tail_ids).encode("utf-8")).hexdigest()[:8]
            text = f"CAT s{slot} d{ds % 97} {digest}"
            calls.append((phrase, slot, ds, digest))
            return {"text": text, "raw_text": text, "ids": exp._raw_encode_ids(self.tok, text), "seconds": 0.0, "passes": 1}

    monkeypatch.setattr(exp, "ComfyQwen3VLBackend", Backend)
    for name, cls in dict(MatrixLoader=Loader, MatrixSource=Source, MatrixList=ListSource, MatrixSink=Sink,
                          PreviewAny=PreviewAny, Krea2SemanticPrompt=t.nodes.Krea2SemanticPrompt).items():
        monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, name, cls)
    executor = execution.PromptExecutor(driver.Server(), cache_type=getattr(execution.CacheType, cache_name),
                                        cache_args={"lru": 32, "ram": 16, "ram_inactive": 16})
    prompt_a = "ALPHA_ANCHOR [[yoga action]] near [[tropical plants]]."
    prompt_b = "BRAVO_ANCHOR [[yoga action]] beside [[flowering shrubs]]."

    def run(tag, source_node, seed):
        consumed.clear()
        before = len(calls)
        graph = {
            "1": dict(class_type="MatrixLoader", inputs={}),
            "2": source_node,
            "3": dict(class_type="Krea2SemanticPrompt", inputs=dict(
                resolver_clip=["1", 0], text=["2", 0], semantic_expand=True, semantic_seed=seed,
                expand_pool_mode="direct", expand_reject_duplicates=False, expand_member_check=False)),
            "4": dict(class_type="PreviewAny", inputs=dict(source=["3", 0])),
            "5": dict(class_type="PreviewAny", inputs=dict(source=["3", 1])),
            "6": dict(class_type="MatrixSink", inputs=dict(text=["3", 0])),
        }
        valid = asyncio.run(execution.validate_prompt(tag, graph, None))
        assert valid[0], valid
        result = executor.execute(graph, tag, {"client_id": "test"}, valid[2])
        active = result if result is not None else executor
        assert active.success
        out = active.history_result["outputs"]
        assert out["4"]["text"] == consumed
        return out["4"]["text"], [json.loads(x) for x in out["5"]["text"]], len(calls) - before

    a0, ra0, ca0 = run("A", dict(class_type="MatrixSource", inputs=dict(value=prompt_a)), 0)
    b0, rb0, cb0 = run("B", dict(class_type="MatrixSource", inputs=dict(value=prompt_b)), 0)
    b1, rb1, cb1 = run("C", dict(class_type="MatrixSource", inputs=dict(value=prompt_b)), 1)
    a0_r, ra0_r, ca0_r = run("D", dict(class_type="MatrixSource", inputs=dict(value=prompt_a)), 0)
    e, re_list, ce = run("E", dict(class_type="MatrixList", inputs=dict(items_json=json.dumps([prompt_a, prompt_b]))), 0)
    f, rf_list, cf = run("F", dict(class_type="MatrixList", inputs=dict(items_json=json.dumps([prompt_b, prompt_a]))), 0)

    assert ca0 == 2 and cb0 == 2 and cb1 == 2 and ca0_r == 0 and ce == 0 and cf == 0
    assert "ALPHA_ANCHOR" in a0[0] and "BRAVO_ANCHOR" not in a0[0]
    assert "BRAVO_ANCHOR" in b0[0] and "ALPHA_ANCHOR" not in b0[0]
    assert b1[0] != b0[0] and rb1[0]["semantic_seed"] == 1
    assert a0_r == a0 and ra0_r[0]["input_sha256"] == ra0[0]["input_sha256"]
    assert e == [a0[0], b0[0]] and f == [b0[0], a0[0]]
    assert [r["status"] for r in re_list] == ["expanded", "expanded"]
    assert [r["status"] for r in rf_list] == ["expanded", "expanded"]
