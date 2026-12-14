"""CPU queue integration with the installed State Manager bridge, Impact and ComfyUI."""
import argparse
import asyncio
import tempfile
import uuid
import importlib
import json
from pathlib import Path
import sys
import types

import integration_krea2_wildcard_execution as harness
from smoke_krea2_semantic import FakeKrea2Clip


class CaptureGuidance:
    FUNCTION = "capture"
    OUTPUT_NODE = True
    RETURN_TYPES = ()
    last = None

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"settings": ("KREA2_ASAG",)}}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def capture(self, settings):
        CaptureGuidance.last = settings.asag.token_guidance
        return {}


def main():
    parser = argparse.ArgumentParser()
    for name in ("comfy", "impact", "dora"):
        parser.add_argument(f"--{name}-root", type=Path, required=True)
    args = parser.parse_args()
    torch, execution, nodes, package, name = harness.setup(args)
    dora = types.ModuleType("state_box")
    dora.__path__ = [str(args.dora_root.resolve())]
    sys.modules[dora.__name__] = dora
    bridge = importlib.import_module("state_box.state_manager_prompt_bridge")
    state = importlib.import_module("state_box.nodes")
    server = harness.Server()
    _, processor, populate = harness.load_impact(args.impact_root.resolve(), server)
    clip = FakeKrea2Clip(torch, 16)
    clip.package = name
    token = "Krea2TokenGuidance"
    box = "State Manager Text Box"
    nodes.NODE_CLASS_MAPPINGS.update({
        harness.PROCESSOR: processor, "CaptureProcessor": harness.CaptureProcessor,
        "CaptureTargets": harness.CaptureTargets, "CaptureGuidance": CaptureGuidance,
        "TestKrea2Clip": harness.clip_loader(clip), box: state.StateManagerTextBox,
        "State Manager": state.StateManager,
        "State Manager Semantic Queue Rejected": state.StateManagerSemanticQueueRejected,
        harness.SEMANTIC: package.NODE_CLASS_MAPPINGS[harness.SEMANTIC], token: package.NODE_CLASS_MAPPINGS[token]})

    server.add_on_prompt_handler = server.on_prompt_handlers.append
    bridge.register_prompt_bridge(
        types.SimpleNamespace(instance=server), resolve_payload=state._resolve_dora_state_payload,
        resolve_snapshot=state._resolve_dora_state_payload_snapshot,
        library_user_from_ui_state=state._queued_library_user_from_ui_state,
        text_for_box=state._state_payload_text_for_box)
    # Impact's top-level onprompt returns its request; the extracted population
    # helper mutates in place and has no return value.
    def impact_handler(data):
        populate(data)
        return data

    server.on_prompt_handlers.append(impact_handler)
    queue = harness.Queue(execution, server)
    wf = harness.Workflow()
    wf.node("clip", "TestKrea2Clip", {})
    text = "😀 red, __wave__, waving"
    harness.graph(wf, "10", text, 42, "pose: __wave__")
    defaults = {k: v[1]["default"] for k, v in package.NODE_CLASS_MAPPINGS[token].INPUT_TYPES()["required"].items()
                if k != "semantic_conditioning"}
    defaults.update(mode="selective_log_odds", execution="partitioned", group_overrides="pose: gain=4 stage=planner_only")
    wf.node("20", token, dict(defaults, semantic_conditioning=["e10", 0]))
    wf.node("30", "CaptureGuidance", dict(settings=["20", 0]))

    def run():
        result = queue.run(wf)
        assert result.success, result.errors
        return harness.targets_capture(result, "p"), CaptureGuidance.last, result.cached

    manual, expected, _ = run()
    group = dict(id="g", name="pose", color="#ffddee", enabled=True, overrides=dict(gain=4, stage="planner_only"))
    doc = dict(id="d", version=1, groups=[group], options=dict(mode="selective_log_odds"), encoder={},
               anchors=[{"id": "a", "group": "g", "mode": "selected", "from": 8, "to": 16}])
    wf.node("40", box, dict(role="positive", state_slot="default", text=text))
    wf.nodes["10"]["widgets"]["wildcard_text"] = ["40", 0]
    wf.nodes["e10"]["widgets"].update(semantic_selection=["40", 1], targets="")
    wf.nodes["20"]["widgets"].update(semantic_policy=["40", 2], group_overrides="")

    def authored():
        wf.nodes["40"]["widgets"]["semantic_snapshot"] = json.dumps(
            dict(document=doc, workflow=dict(execution="partitioned")))
        return run()

    report, actual, _ = authored()
    assert manual["groups"] == report["groups"] and manual["ids_sha256"] == report["ids_sha256"]
    assert expected.groups == actual.groups and expected.active_schedules == actual.active_schedules
    assert len(clip.calls) == 2 and clip.calls[0] == clip.calls[1]
    group["color"] = "#00ff00"
    _, _, color = authored()
    assert {"e10", "20"} <= color and len(clip.calls) == 2
    group["overrides"]["gain"] = 2
    _, changed, gain = authored()
    assert "e10" in gain and "20" not in gain and len(clip.calls) == 2
    assert changed.groups[0][2] == 2
    print("Matched tokenizer input, rows, gain and stage. Color reused both nodes. Gain reused encoding.")

    # Managed preset: verify the actual registered handler and immutable
    # per-box snapshot, rather than only local documents or a direct projection.
    with tempfile.TemporaryDirectory() as directory:
        previous = state.folder_paths.get_user_directory
        state.folder_paths.get_user_directory = lambda: directory
        try:
            cid, pid = str(uuid.uuid4()), str(uuid.uuid4())
            store = state._get_state_manager_store()
            character = {"id": cid, "name": "Managed", "prompts": [
                {"id": pid, "name": "Prompt", "positive": text, "negative": "", "text_boxes": [
                    {"role": "positive", "slot": "default", "label": "Positive", "text": text,
                     "semantic_document": doc}]}]}
            store.replace([character], 0)
            wf.node("39", "State Manager", dict(state_json=json.dumps(state._state_manager_default_binding()),
                ui_state_json="", selected_character_id=cid, selected_prompt_id=pid))
            wf.nodes["40"]["widgets"].update(state_control=["39", 7], text="stale local value")

            def managed_snapshot(trial=None):
                snapshot = dict(user="default", expected_box=dict(text=text, semantic_document=doc),
                                workflow=dict(execution="partitioned"))
                if trial is not None:
                    snapshot["trial_policy"] = trial
                wf.nodes["40"]["widgets"]["semantic_snapshot"] = json.dumps(snapshot)

            def save_document():
                snapshot = store.snapshot()
                store.update_prompt_text_box(cid, pid, "positive", "default", text,
                                             snapshot["revision"], semantic_document=doc)

            managed_snapshot()
            resolved, actual, _ = run()
            assert resolved["groups"] == report["groups"] and actual.groups == changed.groups
            group["color"] = "#112233"
            save_document()
            managed_snapshot()
            _, _, cached = run()
            assert {"10", "e10", "20"} <= cached, cached
            group["overrides"]["gain"] = 3
            save_document()
            managed_snapshot()
            _, actual, cached = run()
            assert "e10" in cached and "20" not in cached
            assert actual.groups[0][2] == 3
            snapshot = store.snapshot()
            store.update_prompt_text_box(cid, pid, "negative", "default", "unrelated",
                                         snapshot["revision"])
            _, _, cached = run()
            assert {"10", "e10", "20"} <= cached, cached
            # A stale box must fail core validation before any output executes.
            group["overrides"]["gain"] = 5
            save_document()
            payload = {"prompt": wf.api_prompt(), "client_id": "test",
                       "extra_data": {"extra_pnginfo": {"workflow": wf.saved()}},
                       "partial_execution_targets": ["30"]}
            rejected = server.trigger_on_prompt(payload)
            assert len(rejected["prompt"]) == 1, rejected["prompt"]
            valid = asyncio.run(execution.validate_prompt(str(uuid.uuid4()), rejected["prompt"],
                                                           rejected["partial_execution_targets"]))
            assert valid[0] is False, valid
            print("Managed box: color, gain and unrelated-slot cache boundaries; stale submission rejected by validation.")
        finally:
            state.folder_paths.get_user_directory = previous


if __name__ == "__main__":
    main()
