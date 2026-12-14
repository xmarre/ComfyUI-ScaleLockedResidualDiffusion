"""Wildcard targets through ComfyUI's real queue path (CPU, no model weights).

Every prompt goes the way a queued prompt goes: the on-prompt handler (Impact Pack's queue-time
wildcard population, compiled from its source), ``execution.validate_prompt`` and
``execution.PromptExecutor`` with the classic output cache. The graph is the real Impact Wildcard
Processor feeding the real Scale-Locked encoders (real Krea 2 tokenizer, deterministic stand-in text
encoder).

The frontend is modelled, not run: a per-node state submits a transient feedback receipt and
applies the client-scoped ``impact-wildcard-feedback`` pair only for that receipt. The record is
stored in the node property ``wildcard_provenance`` and submitted only outside populate mode;
the saved workflow is the ``extra_pnginfo`` workflow the handler patched. The Impact companion's
JavaScript tests independently exercise the actual feedback ownership module.

Checks: per-generation provenance across queued generations, occurrence identity for identical text
from different templates, crossed producer wiring, cached re-execution, template switching between
generations, save/reload replay, invalidation by an edited ``populated_text``, and that the queue-time
hidden record is the record the processor outputs at execution.

    python tests/integration_krea2_wildcard_execution.py --comfy-root <ComfyUI> --impact-root <Impact Pack>
"""
import argparse
import ast
import copy
import hashlib
import importlib.util
import json
import logging
from pathlib import Path
import sys
import types
import uuid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

DICTIONARY = {
    "positions": ["sitting sideways on a wooden bench", "standing, arms crossed", "kneeling on one knee",
                  "lying on her back", "crouching low"],
    "bench": ["sitting sideways on a wooden bench"],
    "wave": ["waving"],
    "chara": ["auburn braid, green cloak"],
    "charb": ["silver bob, red scarf"],
}

PROCESSOR = "ImpactWildcardProcessor"
SEMANTIC = "Krea2SemanticTextEncode"
WEIGHTED = "Krea2WeightedPromptEncode"


# ---------------------------------------------------------------------------------------------- setup

def setup(args):
    sys.path.insert(0, str(args.comfy_root.resolve()))
    sys.argv = [sys.argv[0], "--cpu", "--preview-method", "none"]
    import comfy.options
    comfy.options.enable_args_parsing()
    import torch
    import execution
    import nodes
    torch.set_num_threads(1)
    spec = importlib.util.spec_from_file_location("slrd_wildcard_exec", ROOT / "__init__.py",
                                                  submodule_search_locations=[str(ROOT)])
    package = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)
    return torch, execution, nodes, package, spec.name


def _extract(path: Path, names, namespace: dict):
    """Compile the named top-level definitions of ``path`` (and nothing else) into ``namespace``."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    body = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    missing = set(names) - {n.name for n in body}
    assert not missing, f"{path}: missing {sorted(missing)}"
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def load_impact(impact_root: Path, server):
    """The real wildcard engine, Wildcard Processor node and queue-time population handler."""
    modules = impact_root / "modules" / "impact"
    impact = types.ModuleType("impact")
    impact.__path__ = []
    for sub in ("config", "utils"):
        module = types.ModuleType(f"impact.{sub}")
        setattr(impact, sub, module)
        sys.modules[f"impact.{sub}"] = module
    sys.modules["impact"] = impact
    spec = importlib.util.spec_from_file_location("impact_wildcards_exec", modules / "wildcards.py")
    wildcards = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = wildcards
    spec.loader.exec_module(wildcards)
    impact.wildcards = wildcards
    wildcards.wildcard_dict.clear()
    wildcards.wildcard_dict.update({k: list(v) for k, v in DICTIONARY.items()})
    wildcards._on_demand_mode = False
    namespace = {"impact": impact, "logging": logging, "PromptServer": types.SimpleNamespace(instance=server)}
    _extract(modules / "impact_pack.py", {PROCESSOR}, namespace)
    _extract(modules / "impact_server.py",
             {"find_input_value", "resolve_wildcard_text_input", "onprompt_populate_wildcards"}, namespace)
    return wildcards, namespace[PROCESSOR], namespace["onprompt_populate_wildcards"]


class Server:
    """The parts of PromptServer the queue path uses: handlers, client id and message sink."""

    def __init__(self):
        self.client_id = None
        self.last_node_id = None
        self.last_prompt_id = None
        self.messages = []
        self.on_prompt_handlers = []

    def send_sync(self, event, data, sid=None):
        if event == "impact-wildcard-feedback":
            assert sid == "test", "wildcard feedback must be scoped to the queue client"
        self.messages.append((event, copy.deepcopy(data)))

    def send_progress_text(self, *args, **kwargs):
        pass

    def trigger_on_prompt(self, json_data):
        # server.PromptServer.trigger_on_prompt: a failing handler is logged and skipped.
        for handler in self.on_prompt_handlers:
            try:
                json_data = handler(json_data)
            except Exception:
                logging.exception("on_prompt handler failed")
        return json_data


CAPTURED = []


class CaptureProcessor:
    """Output node recording what the processor's two outputs delivered at execution (never cached)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"tag": ("STRING", {"default": ""}), "text": ("STRING", {"forceInput": True}),
                             "record": ("WILDCARD_PROVENANCE", {"forceInput": True})}}

    RETURN_TYPES = ()
    FUNCTION = "run"
    OUTPUT_NODE = True

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def run(self, tag, text, record):
        CAPTURED.append({"tag": tag, "kind": "processor", "text": text, "record": record})
        return {}


class CaptureTargets:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"tag": ("STRING", {"default": ""}), "report": ("STRING", {"forceInput": True})}}

    RETURN_TYPES = ()
    FUNCTION = "run"
    OUTPUT_NODE = True

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def run(self, tag, report):
        CAPTURED.append({"tag": tag, "kind": "targets", "report": json.loads(report)})
        return {}


def clip_loader(clip):
    class TestKrea2Clip:
        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {}}

        RETURN_TYPES = ("CLIP",)
        FUNCTION = "load"

        def load(self):
            return (clip,)
    return TestKrea2Clip


# --------------------------------------------------------------------------------- frontend model

class Workflow:
    """Frontend state of the graph: widget values and node properties per node, and links."""

    def __init__(self):
        self.nodes = {}

    def processor(self, nid, template, seed, mode="populate", populated=""):
        self.nodes[nid] = {"class_type": PROCESSOR, "widgets": {
            "wildcard_text": template, "populated_text": populated, "mode": mode, "seed": seed,
            "Select to add Wildcard": "Select the Wildcard to add to the text"}, "properties": {}}

    def node(self, nid, class_type, inputs):
        self.nodes[nid] = {"class_type": class_type, "widgets": dict(inputs), "properties": {}}

    def api_prompt(self):
        prompt = {}
        for nid, node in self.nodes.items():
            inputs = dict(node["widgets"])
            if node["class_type"] == PROCESSOR:
                # The hidden widget's serializeValue: the stored record outside populate mode only.
                stored = node["properties"].get("wildcard_provenance", "")
                if inputs["mode"] != "populate" and stored:
                    inputs["wildcard_provenance"] = stored
                node["feedback_id"] = uuid.uuid4().hex if inputs["mode"] in ("populate", "reproduce") else ""
                inputs["wildcard_feedback_id"] = node["feedback_id"]
            prompt[nid] = {"class_type": node["class_type"], "inputs": inputs}
        return prompt

    def saved(self):
        """LiteGraph-style workflow (ids, widgets_values in widget order, properties)."""
        out = []
        for nid, node in self.nodes.items():
            if node["class_type"] != PROCESSOR:
                continue
            w = node["widgets"]
            out.append({"id": int(nid), "type": PROCESSOR, "properties": copy.deepcopy(node["properties"]),
                        "widgets_values": [w["wildcard_text"], w["populated_text"], w["mode"], w["seed"],
                                           "fixed", w["Select to add Wildcard"]]})
        return {"nodes": out}

    def load_saved(self, saved):
        for item in saved["nodes"]:
            node = self.nodes[str(item["id"])]
            values = item["widgets_values"]
            node["widgets"].update(wildcard_text=values[0], populated_text=values[1], mode=values[2],
                                   seed=values[3])
            node["properties"] = copy.deepcopy(item.get("properties", {}))

    def feedback(self, messages):
        # The real frontend checks node identity and the latest receipt before applying the pair.
        for event, data in messages:
            if event != "impact-wildcard-feedback" or data["node_id"] not in self.nodes:
                continue
            node = self.nodes[data["node_id"]]
            if node.get("feedback_id") != data["feedback_id"]:
                continue
            node["feedback_id"] = ""
            if "populated_text" in data:
                node["widgets"]["populated_text"] = data["populated_text"]
                node["properties"]["wildcard_provenance"] = data["wildcard_provenance"]
            node["widgets"]["mode"] = data["mode"]


class Queue:
    """Submits a workflow the way POST /prompt and the prompt worker do."""

    def __init__(self, execution, server):
        self.execution = execution
        self.server = server
        self.executor = execution.PromptExecutor(server, cache_type=execution.CacheType.CLASSIC,
                                                 cache_args={"lru": 0, "ram": 0, "ram_inactive": 0})
        self.count = 0

    def run(self, workflow):
        import asyncio
        self.count += 1
        prompt_id = f"00000000-0000-4000-8000-{self.count:012d}"
        json_data = {"prompt": workflow.api_prompt(), "client_id": "test",
                     "extra_data": {"extra_pnginfo": {"workflow": workflow.saved()}}}
        self.server.messages = []
        json_data = self.server.trigger_on_prompt(json_data)
        feedback = list(self.server.messages)
        workflow.feedback(feedback)
        prompt = json_data["prompt"]
        assert all("wildcard_feedback_id" not in n["inputs"] for n in prompt.values())
        valid = asyncio.run(self.execution.validate_prompt(prompt_id, prompt, None))
        assert valid[0], valid
        CAPTURED.clear()
        self.server.messages = []
        extra = dict(json_data["extra_data"], client_id="test")
        run = self.executor.execute(prompt, prompt_id, extra, valid[2])
        messages = self.server.messages
        errors = [d for e, d in messages if e == "execution_error"]
        cached = next((d["nodes"] for e, d in messages if e == "execution_cached"), [])
        return types.SimpleNamespace(prompt=prompt, saved=json_data["extra_data"]["extra_pnginfo"]["workflow"],
                                     feedback=feedback, captured=list(CAPTURED), errors=errors,
                                     cached=set(cached), success=(run if run is not None else self.executor).success)


# ---------------------------------------------------------------------------------------- helpers

def processor_capture(result, tag):
    found = [c for c in result.captured if c["kind"] == "processor" and c["tag"] == tag]
    assert len(found) == 1, (tag, result.captured, result.errors)
    return found[0]


def targets_capture(result, tag):
    found = [c for c in result.captured if c["kind"] == "targets" and c["tag"] == tag]
    assert len(found) == 1, (tag, result.captured, result.errors)
    return found[0]["report"]


def group_phrases(report, name):
    group = next(g for g in report["groups"] if g["name"] == name)
    return [report["prompt"][o["start"]:o["end"]] for o in group["occurrences"]]


def error_text(result):
    assert not result.success and len(result.errors) == 1, (result.success, result.errors)
    return result.errors[0]["exception_message"]


def graph(workflow, pid, template, seed, targets, *, mode="populate", encoder=SEMANTIC, tag="p",
          text_from=None, populated=""):
    """Processor ``pid`` → capture, and encoder ``e<pid>`` (text and record from the processor) → capture."""
    workflow.processor(pid, template, seed, mode=mode, populated=populated)
    workflow.node(f"c{pid}", "CaptureProcessor", {"tag": tag, "text": [pid, 0], "record": [pid, 1]})
    inputs = {"clip": ["clip", 0], "text": [text_from or pid, 0], "targets": targets,
              "wildcard_provenance": [pid, 1]}
    if encoder == SEMANTIC:
        inputs.update(case_sensitive=True, whole_word=True, occurrences="all", counterfactual="none",
                      replacement="")
    workflow.node(f"e{pid}", encoder, inputs)
    workflow.node(f"t{pid}", "CaptureTargets", {"tag": tag, "report": [f"e{pid}", 2]})


# ------------------------------------------------------------------------------------------ cases

def authored_execution(queue):
    template = "waving, __wave__, red, __wave__, red"
    workflow = Workflow()
    workflow.node("clip", "TestKrea2Clip", {})
    graph(workflow, "11", template, 37, "")
    groups = []
    for name, target in (("second", "__wave__"), ("color", "red")):
        pos = template.rindex(target)
        groups.append(dict(name=name, targets=[dict(mode="selected", start=pos, end=pos+len(target))]))
    selection = dict(version=1, kind="selection", template=template, options={}, groups=groups)
    inputs = workflow.nodes["e11"]["widgets"]
    inputs["semantic_selection"] = json.dumps(selection)
    result = queue.run(workflow)
    assert result.success, result.errors
    report = targets_capture(result, "p")
    assert report["prompt"] == "waving, waving, red, waving, red"
    for group, word in zip(report["groups"], ("waving", "red")):
        occurrence, = group["occurrences"]
        assert occurrence["start"] == report["prompt"].rindex(word)
    selection["template"] = "foreign " + template
    inputs["semantic_selection"] = json.dumps(selection)
    failure = error_text(queue.run(workflow))
    assert "traceable" in failure, failure
    selection["groups"] = [dict(name="pose", targets=[dict(mode="all", phrase="__wave__")])]
    inputs["semantic_selection"] = json.dumps(selection)
    failure = error_text(queue.run(workflow))
    assert "another source template" in failure, failure
    selection["template"] = template
    inputs["semantic_selection"] = json.dumps(selection)
    result = queue.run(workflow)
    assert result.success, result.errors
    assert len(targets_capture(result, "p")["groups"][0]["occurrences"]) == 2
    return [g["rows"] for g in report["groups"]]


def two_generations(queue, wildcards):
    """Two queued generations with different selections: each carries its own expansion record."""
    template = "a woman, __positions__, soft light"
    seeds, seen = [], set()
    for seed in range(64):
        text = wildcards.process(template, seed)
        if text not in seen:
            seen.add(text)
            seeds.append(seed)
        if len(seeds) == 2:
            break
    wf = Workflow()
    wf.node("clip", "TestKrea2Clip", {})
    graph(wf, "10", template, seeds[0], "pose: __positions__")
    runs = []
    for seed in seeds:
        wf.nodes["10"]["widgets"]["seed"] = seed
        result = queue.run(wf)
        assert result.success, result.errors
        queued = result.prompt["10"]["inputs"]["wildcard_provenance"]
        captured = processor_capture(result, "p")
        # The queue-time hidden record is the record the processor outputs at execution.
        assert captured["record"] == queued, "hidden provenance did not survive execution"
        assert captured["text"] == result.prompt["10"]["inputs"]["populated_text"]
        record = json.loads(captured["record"])
        assert [e["text"] for e in record["expansions"]] == [captured["text"][len("a woman, "):-len(", soft light")]]
        report = targets_capture(result, "p")
        assert group_phrases(report, "pose") == [record["expansions"][0]["text"]]
        assert report["wildcard_provenance"]["producer"] == {"node": "10", "class_type": PROCESSOR}, report
        # Feedback: populated_text, the record (node property) and mode back to populate.
        assert wf.nodes["10"]["properties"]["wildcard_provenance"] == queued
        assert wf.nodes["10"]["widgets"]["populated_text"] == captured["text"]
        assert wf.nodes["10"]["widgets"]["mode"] == "populate"
        runs.append((captured["text"], record["text_sha256"]))
    assert runs[0] != runs[1], runs
    return {"seeds": seeds, "texts": [r[0] for r in runs]}


def identical_text(queue):
    """Identical populated text from two templates: each record keeps its own occurrence identity."""
    wf = Workflow()
    wf.node("clip", "TestKrea2Clip", {})
    graph(wf, "20", "__bench__ and waving", 1, "pose: __bench__", tag="a")
    graph(wf, "21", "sitting sideways on a wooden bench and __wave__", 2, "gesture: __wave__", tag="b")
    result = queue.run(wf)
    assert result.success, result.errors
    a, b = processor_capture(result, "a"), processor_capture(result, "b")
    assert a["text"] == b["text"] == "sitting sideways on a wooden bench and waving"
    assert a["record"] != b["record"]
    assert group_phrases(targets_capture(result, "a"), "pose") == ["sitting sideways on a wooden bench"]
    assert group_phrases(targets_capture(result, "b"), "gesture") == ["waving"]
    out = {"text": a["text"]}

    # The other processor's wildcard is not in this record: rejected, not resolved by identical text.
    wf.nodes["e21"]["widgets"]["targets"] = "pose: __bench__"
    message = error_text(queue.run(wf))
    assert "__bench__" in message, message
    wf.nodes["e21"]["widgets"]["targets"] = "gesture: __wave__"

    # Crossed wiring: text from processor 21, record from processor 20 (identical text).
    wf.nodes["e20"]["widgets"]["text"] = ["21", 0]
    message = error_text(queue.run(wf))
    assert "text comes from node 21" in message and "wildcard_provenance from node 20" in message, message
    out["crossed"] = message
    wf.nodes["e20"]["widgets"]["text"] = ["20", 0]

    # A literal text (not a link) with a connected record is rejected as well.
    wf.nodes["e20"]["widgets"]["text"] = "sitting sideways on a wooden bench and waving"
    message = error_text(queue.run(wf))
    assert "text is not linked" in message, message
    wf.nodes["e20"]["widgets"]["text"] = ["20", 0]

    # The weighted encoder binds the same way.
    graph(wf, "22", "__bench__ and waving", 1, "pose: __bench__", encoder=WEIGHTED, tag="w", text_from="21")
    message = error_text(queue.run(wf))
    assert "text comes from node 21" in message, message
    return out


def cached_execution(queue):
    """Cached processor and encoder outputs stay paired across re-runs and re-population."""
    wf = Workflow()
    wf.node("clip", "TestKrea2Clip", {})
    graph(wf, "30", "__positions__ at dusk", 7, "pose: __positions__", mode="fixed", tag="c")
    # Fixed mode, nothing stored: the processor expands populated_text itself at execution.
    wf.nodes["30"]["widgets"]["populated_text"] = "__positions__ at dusk"
    first = queue.run(wf)
    assert first.success, first.errors
    second = queue.run(wf)
    assert second.success, second.errors
    assert {"30", "e30"} <= second.cached, second.cached
    for result in (first, second):
        cap = processor_capture(result, "c")
        record = json.loads(cap["record"])
        assert cap["text"].startswith(record["expansions"][0]["text"])
        assert group_phrases(targets_capture(result, "c"), "pose") == [record["expansions"][0]["text"]]
    assert processor_capture(first, "c") == processor_capture(second, "c")

    # Populate mode: identical seed → identical queued inputs → cached; a new seed re-executes both.
    wf.nodes["30"]["widgets"].update(mode="populate", wildcard_text="__positions__ at dusk")
    third = queue.run(wf)
    fourth = queue.run(wf)
    assert third.success and fourth.success, (third.errors, fourth.errors)
    assert {"30", "e30"} <= fourth.cached, fourth.cached
    texts = {processor_capture(third, "c")["text"]}
    seed = 7
    while True:
        seed += 1
        wf.nodes["30"]["widgets"]["seed"] = seed
        fifth = queue.run(wf)
        assert fifth.success, fifth.errors
        cap = processor_capture(fifth, "c")
        assert "30" not in fifth.cached and "e30" not in fifth.cached
        record = json.loads(cap["record"])
        assert group_phrases(targets_capture(fifth, "c"), "pose") == [record["expansions"][0]["text"]]
        if cap["text"] not in texts:
            break
    return {"cached_nodes": sorted(second.cached), "reseeded": seed}


def template_switch(queue):
    """Switching the template (a character preset) between generations leaves no stale record."""
    wf = Workflow()
    wf.node("clip", "TestKrea2Clip", {})
    graph(wf, "40", "portrait, __chara__", 5, "who: __chara__", tag="s")
    first = queue.run(wf)
    assert first.success, first.errors
    assert group_phrases(targets_capture(first, "s"), "who") == ["auburn braid, green cloak"]
    stale = wf.nodes["40"]["properties"]["wildcard_provenance"]

    # Populate mode: the stored record of the previous character is not submitted.
    wf.nodes["40"]["widgets"]["wildcard_text"] = "portrait, __charb__"
    wf.nodes["e40"]["widgets"]["targets"] = "who: __charb__"
    second = queue.run(wf)
    assert second.success, second.errors
    assert "chara" not in processor_capture(second, "s")["record"]
    assert group_phrases(targets_capture(second, "s"), "who") == ["silver bob, red scarf"]
    wf.nodes["e40"]["widgets"]["targets"] = "who: __chara__"
    assert "__chara__" in error_text(queue.run(wf))

    # Fixed mode with the previous character's record still stored and the text switched to B:
    # the record does not describe the text and is dropped; nothing of A is targeted.
    wf.nodes["40"]["properties"]["wildcard_provenance"] = stale
    wf.nodes["40"]["widgets"].update(mode="fixed", populated_text="portrait, silver bob, red scarf")
    result = queue.run(wf)
    assert "chara" not in processor_capture_or_none(result, "s")
    message = error_text(result)
    assert "__chara__" in message, message
    return {"stale_dropped": True}


def processor_capture_or_none(result, tag):
    found = [c for c in result.captured if c["kind"] == "processor" and c["tag"] == tag]
    return found[0]["record"] if found else ""


def save_and_replay(queue):
    """A saved workflow replays its exact expansion; editing populated_text invalidates the record."""
    wf = Workflow()
    wf.node("clip", "TestKrea2Clip", {})
    graph(wf, "50", "a woman, __positions__, (__wave__:+2@hand)", 11, "stance: __positions__", encoder=WEIGHTED,
          tag="r")
    original = queue.run(wf)
    assert original.success, original.errors
    report = targets_capture(original, "r")
    saved = json.loads(json.dumps(original.saved))
    node = saved["nodes"][0]
    assert node["widgets_values"][2] == "reproduce"
    assert node["properties"]["wildcard_provenance"] == original.prompt["50"]["inputs"]["wildcard_provenance"]

    # Reload into a fresh frontend state and queue: reproduce mode submits the stored record.
    fresh = Workflow()
    fresh.node("clip", "TestKrea2Clip", {})
    graph(fresh, "50", "", 0, "stance: __positions__", encoder=WEIGHTED, tag="r")
    fresh.load_saved(saved)
    replay = queue.run(fresh)
    assert replay.success, replay.errors
    assert replay.prompt["50"]["inputs"]["wildcard_provenance"] == node["properties"]["wildcard_provenance"]
    assert targets_capture(replay, "r") == report
    assert processor_capture(replay, "r")["record"] == processor_capture(original, "r")["record"]
    assert fresh.nodes["50"]["widgets"]["mode"] == "populate"     # reproduce runs once

    # Fixed mode replay of the same saved state.
    fresh.load_saved(saved)
    fresh.nodes["50"]["widgets"]["mode"] = "fixed"
    fixed = queue.run(fresh)
    assert fixed.success, fixed.errors
    assert targets_capture(fixed, "r") == report

    # Edited populated_text: the stored record no longer describes it and is dropped.
    fresh.load_saved(saved)
    fresh.nodes["50"]["widgets"]["mode"] = "fixed"
    fresh.nodes["50"]["widgets"]["populated_text"] = node["widgets_values"][1].replace("a woman", "a man")
    edited = queue.run(fresh)
    message = error_text(edited)
    assert "__positions__" in message, message
    assert json.loads(processor_capture_or_none(edited, "r") or "{}").get("expansions", []) == []
    return {"annotations": [g["name"] for g in report["groups"]]}


def routed_execution(queue):
    """Native core string routing, selected branches and deterministic additions."""
    wf = Workflow()
    wf.node("clip", "TestKrea2Clip", {})
    graph(wf, "60", "portrait, __bench__", 2, "pose: __bench__", tag="route")
    # Same final text, different wildcard origin.
    wf.processor("61", "portrait, sitting sideways on a wooden bench", 2)
    wf.node("62", "PrimitiveStringMultiline", {"value": ["60", 0]})
    wf.node("63", "PrimitiveBoolean", {"value": False})
    wf.node("64", "ComfySwitchNode", {"switch": ["63", 0], "on_false": ["62", 0],
                                     "on_true": ["61", 0]})
    wf.node("65", "PreviewAny", {"source": ["64", 0]})
    wf.node("66", "StringConcatenate", {"string_a": ["65", 0], "string_b": "", "delimiter": ", "})
    wf.node("67", "PrimitiveBoolean", {"value": True})
    wf.node("68", "ComfySwitchNode", {"switch": ["67", 0], "on_false": ["65", 0],
                                     "on_true": ["66", 0]})
    wf.nodes["e60"]["widgets"]["text"] = ["68", 0]
    first = queue.run(wf)
    assert first.success, first.errors
    original = processor_capture(first, "route")
    report = targets_capture(first, "route")
    assert report["prompt"] == original["text"] + ", "
    assert group_phrases(report, "pose") == ["sitting sideways on a wooden bench"]
    provenance = report["wildcard_provenance"]
    assert provenance["producer"] == {"node": "60", "class_type": PROCESSOR}
    assert provenance["text_sha256"] == json.loads(original["record"])["text_sha256"]
    assert provenance["routed_text_sha256"] == hashlib.sha256(report["prompt"].encode()).hexdigest()
    assert provenance["routed_offset"] == 0
    cached = queue.run(wf)
    assert cached.success and "e60" in cached.cached, (cached.errors, cached.cached)

    # Disable concatenation; preview and primitive are identity routes.
    wf.nodes["67"]["widgets"]["value"] = False
    bypass = queue.run(wf)
    assert bypass.success, bypass.errors
    assert targets_capture(bypass, "route")["prompt"] == original["text"]
    assert "routed_text_sha256" not in targets_capture(bypass, "route")["wildcard_provenance"]

    # An inactive producer cannot supply provenance to the selected foreign
    # branch even when both branches produce identical bytes.
    wf.nodes["63"]["widgets"]["value"] = True
    assert "cannot prove the same producer execution" in error_text(queue.run(wf))
    wf.nodes["63"]["widgets"]["value"] = False
    wf.nodes["67"]["widgets"]["value"] = True

    # Prefix via a linked primitive; a repeated literal phrase must not become
    # part of the wildcard target. Actual source span is shifted.
    prefix = "sitting sideways on a wooden bench; "
    wf.node("69", "PrimitiveString", {"value": prefix})
    wf.nodes["66"]["widgets"].update(string_a=["69", 0], string_b=["65", 0], delimiter="")
    prefixed = queue.run(wf)
    assert prefixed.success, prefixed.errors
    report = targets_capture(prefixed, "route")
    assert report["prompt"] == prefix + original["text"]
    record = report["wildcard_provenance"]
    assert record["routed_offset"] == len(prefix)
    assert record["expansions"][0]["start"] == len(prefix) + json.loads(original["record"])["expansions"][0]["start"]
    assert group_phrases(report, "pose") == ["sitting sideways on a wooden bench"]

    # The weighted encoder also resolves its source through the route.
    wf.nodes["66"]["widgets"].update(string_a="(soft light:2@light), ", string_b=["65", 0], delimiter="")
    wf.nodes["e60"]["widgets"]["inline_weights"] = True
    wf.node("e70", WEIGHTED, {"clip": ["clip", 0], "text": ["68", 0],
                              "wildcard_provenance": ["60", 1], "targets": "pose: __bench__"})
    wf.node("t70", "CaptureTargets", {"tag": "weighted", "report": ["e70", 2]})
    weighted = queue.run(wf)
    assert weighted.success, weighted.errors
    w = targets_capture(weighted, "weighted")
    assert group_phrases(w, "light") == ["soft light"]
    assert group_phrases(w, "pose") == ["sitting sideways on a wooden bench"]

    # Unknown transformations must fail even when their output equals the
    # original string byte-for-byte.
    wf.node("71", "StringSubstring", {"string": ["65", 0], "start": 0, "end": len(original["text"])})
    wf.nodes["e60"]["widgets"]["text"] = ["71", 0]
    assert "unsupported or foreign node 71" in error_text(queue.run(wf))
    return {"routed": True, "cached": True, "foreign_rejected": True, "prefix": True, "weighted": True}


def route_rules(package_name, wildcards):
    """Graph proof and exact affix/record validation without any encoder calls."""
    module = sys.modules[package_name + ".semantic_nodes"]
    def node(kind, **inputs):
        return {"class_type": kind, "inputs": inputs}
    prompt = {"1": node(PROCESSOR), "2": node("StringConcatenate", string_a="prefix: ",
                                              string_b=["1", 0], delimiter=""),
              "3": node(SEMANTIC, text=["2", 0], wildcard_provenance=["1", 1])}
    text, record = wildcards.process_with_provenance("__bench__", 1)
    actual = "prefix: " + text
    proof = module.routed_wildcard_provenance(record, actual, (prompt, "3"), "E")
    assert proof.routed_offset == len("prefix: ")
    assert proof.expansions[0].start == len("prefix: ")

    def rejects(fn, message):
        try:
            fn()
        except (ValueError, module.semantic.SemanticUnsupported) as exc:
            assert message in str(exc), exc
        else:
            raise AssertionError(message)

    rejects(lambda: module.routed_wildcard_provenance(record, "bad: " + text, (prompt, "3"), "E"),
            "routing additions")
    rejects(lambda: module.routed_wildcard_provenance(record, actual + "x", (prompt, "3"), "E"),
            "describes another text")
    # A literal false selector proves the chosen branch without visiting an
    # unknown inactive input; nested additions preserve both literal boundaries.
    prompt["4"] = node("StringConcatenate", string_a=["1", 0], string_b="suffix", delimiter=", ")
    prompt["5"] = node("StringConcatenate", string_a="prefix", string_b=["4", 0], delimiter=": ")
    prompt["2"] = node("ComfySwitchNode", switch=False, on_false=["5", 0], on_true=["6", 0])
    prompt["6"] = node("UnknownRewrite")
    assert module.wildcard_route((prompt, "3"), "E") == (("1", PROCESSOR), "prefix: ", ", suffix")
    assert module.routed_wildcard_provenance(record, actual + ", suffix", (prompt, "3"), "E").routed_offset == len("prefix: ")
    prompt["2"] = node("StringConcatenate", string_a=["1", 0], string_b=["1", 0], delimiter="")
    rejects(lambda: module.wildcard_route((prompt, "3"), "E"), "exactly once")
    prompt["2"] = node("ComfySwitchNode", switch=["4", 0], on_false=["1", 0], on_true=["1", 0])
    prompt["4"] = node("UnknownBoolean")
    rejects(lambda: module.wildcard_route((prompt, "3"), "E"), "unsupported or foreign node 4")
    prompt["2"] = node("PrimitiveStringMultiline", value=["2", 0])
    rejects(lambda: module.wildcard_route((prompt, "3"), "E"), "cyclic")
    prompt["2"] = node("PreviewAny", source=["1", 1])
    rejects(lambda: module.wildcard_route((prompt, "3"), "E"), "incorrect wildcard processor output slots")
    return {"route_rules": 8}


def producer_rules(package_name):
    """wildcard_producer on prompts it cannot bind: unavailable graph, unconnected record, foreign links."""
    producer = sys.modules[package_name + ".semantic_nodes"].wildcard_producer
    link = {"text": ["7", 0], "wildcard_provenance": ["7", 1]}
    prompt = {"7": {"class_type": PROCESSOR, "inputs": {}}, "9": {"class_type": SEMANTIC, "inputs": link}}
    assert producer((prompt, "9"), "E") == ("7", PROCESSOR)
    assert producer((prompt, 9), "E") == ("7", PROCESSOR)
    assert producer(None, "E") == () and producer((None, None), "E") == ()
    assert producer((prompt, "missing"), "E") == ()            # node created by graph expansion
    unlinked = {"9": {"class_type": SEMANTIC, "inputs": {"text": "x", "wildcard_provenance": "{}"}}}
    assert producer((unlinked, "9"), "E") == ()                 # record given as a value: verified against text
    for inputs, match in (({"text": "x", "wildcard_provenance": ["7", 1]}, "not linked"),
                          ({"text": ["8", 0], "wildcard_provenance": ["7", 1]}, "text comes from node 8")):
        try:
            producer(({"9": {"class_type": SEMANTIC, "inputs": inputs}}, "9"), "E")
        except ValueError as exc:
            assert match in str(exc), exc
        else:
            raise AssertionError(inputs)
    return {"rules": 7}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy-root", type=Path, required=True)
    parser.add_argument("--impact-root", type=Path, required=True)
    args = parser.parse_args()
    torch, execution, nodes, package, package_name = setup(args)
    server = Server()
    wildcards, processor, populate = load_impact(args.impact_root.resolve(), server)

    def onprompt(json_data):
        populate(json_data)          # Impact's onprompt runs it for its side effects and returns nothing
        return json_data
    server.on_prompt_handlers.append(onprompt)

    shared = importlib.util.spec_from_file_location("smoke_krea2_semantic_exec", HERE / "smoke_krea2_semantic.py")
    smoke = importlib.util.module_from_spec(shared)
    shared.loader.exec_module(smoke)
    clip = smoke.FakeKrea2Clip(torch, 16)
    clip.package = package_name
    nodes.NODE_CLASS_MAPPINGS.update({
        PROCESSOR: processor, "CaptureProcessor": CaptureProcessor, "CaptureTargets": CaptureTargets,
        "TestKrea2Clip": clip_loader(clip),
        SEMANTIC: package.NODE_CLASS_MAPPINGS[SEMANTIC], WEIGHTED: package.NODE_CLASS_MAPPINGS[WEIGHTED]})
    from comfy_extras import nodes_logic, nodes_primitive, nodes_preview_any, nodes_string
    nodes.NODE_CLASS_MAPPINGS.update({
        "PrimitiveString": nodes_primitive.String, "PrimitiveStringMultiline": nodes_primitive.StringMultiline,
        "PrimitiveBoolean": nodes_primitive.Boolean, "PreviewAny": nodes_preview_any.PreviewAny,
        "ComfySwitchNode": nodes_logic.SwitchNode, "StringConcatenate": nodes_string.StringConcatenate,
        "StringSubstring": nodes_string.StringSubstring,
    })
    queue = Queue(execution, server)
    summary = {"authored": authored_execution(queue), "producer_rules": producer_rules(package_name),
               "route_rules": route_rules(package_name, wildcards),
               "routed_execution": routed_execution(queue),
               "two_generations": two_generations(queue, wildcards),
               "identical_text": identical_text(queue),
               "cached": cached_execution(queue),
               "template_switch": template_switch(queue),
               "replay": save_and_replay(queue)}
    print(json.dumps({"case": "wildcard_execution", "summary": summary}, default=str))
    print("krea2 wildcard queued execution: ok")


if __name__ == "__main__":
    main()
