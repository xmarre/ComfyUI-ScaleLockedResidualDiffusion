"""Replay managed prompt transport using local DoRA, Impact, Continuum and ComfyUI checkouts.

Set DORA_REPO_ROOT, IMPACT_PACK_SOURCE, H3_CONTINUUM_SOURCE and COMFY_ROOT.
Run pytest on this file with --rootdir=tests --confcutdir=tests.
"""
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
