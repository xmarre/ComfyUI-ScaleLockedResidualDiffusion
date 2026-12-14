"""CPU queue integration with the installed State Manager bridge, Impact and ComfyUI."""
import argparse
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
        harness.SEMANTIC: package.NODE_CLASS_MAPPINGS[harness.SEMANTIC], token: package.NODE_CLASS_MAPPINGS[token]})

    def prepare(data):
        bridge.materialize_state_manager_impact_prompts(
            data, resolve_payload=state._resolve_dora_state_payload,
            resolve_snapshot=state._resolve_dora_state_payload_snapshot,
            library_user_from_ui_state=state._queued_library_user_from_ui_state,
            text_for_box=state._state_payload_text_for_box)
        populate(data)
        return data

    server.on_prompt_handlers.append(prepare)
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


if __name__ == "__main__":
    main()
