"""Structural contract tests for the public UI/API workflow pairs."""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WF = ROOT / "workflows"
SCHEMA = json.loads((WF / "krea2-reference-schema.json").read_text())
NAMES = ("basic", "advanced", "benchmark")


def load(name, api=False):
    return json.loads((WF / ("krea2-" + name + (".api.json" if api else ".json"))).read_text())


def test_ui_api_parity():
    for name in NAMES:
        graph, api = load(name), load(name, True)
        nodes = {n["id"]: n for n in graph["nodes"]}
        links = {l[0]: l for l in graph["links"]}
        assert len(nodes) == len(graph["nodes"]) == len(api)
        assert len(links) == len(graph["links"])
        assert graph["last_node_id"] == max(nodes)
        assert graph["last_link_id"] == max(links)
        used = set()
        for id, node in nodes.items():
            entry = api[str(id)]
            assert node["type"] == entry["class_type"]
            schema = SCHEMA[node["type"]]
            values = entry["inputs"]
            widget_values = list(node["widgets_values"])
            if node["type"] == "Krea2TurboFlowAlignedRegenerate":
                assert widget_values.pop(1) == "fixed"
            assert widget_values == [values[k] for k in schema["widgets"]]
            assert [(s["name"], s["type"]) for s in node["inputs"]] == [tuple(s) for s in schema["sockets"]]
            assert [(s["name"], s["type"]) for s in node["outputs"]] == [tuple(s) for s in schema["outputs"]]
            assert set(values) <= set(schema["widgets"]) | {s[0] for s in schema["sockets"]}
            for slot, inp in enumerate(node["inputs"]):
                if inp["link"] is None:
                    assert inp["name"] not in values
                    continue
                link = links[inp["link"]]
                assert link[3:] == [id, slot, inp["type"]]
                assert link[1] < id
                assert values[inp["name"]] == [str(link[1]), link[2]]
                origin = nodes[link[1]]["outputs"][link[2]]
                assert origin["type"] == inp["type"] and link[0] in origin["links"]
                assert link[0] not in used
                used.add(link[0])
            for slot, out in enumerate(node["outputs"]):
                for link_id in out["links"]:
                    assert links[link_id][1:3] == [id, slot]
        assert used == set(links)


def test_current_custom_node_widget_order():
    # Parse the current INPUT_TYPES source without importing torch/ComfyUI.
    for filename, cls in (
        ("nodes.py", "Krea2TurboFlowAlignedRegenerate"),
        ("asag_nodes.py", "Krea2ASAGSettings"),
        ("semantic_nodes.py", "Krea2SemanticTextEncode"),
        ("semantic_nodes.py", "Krea2TokenGuidance"),
    ):
        module = ast.parse((ROOT / filename).read_text())
        node = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == cls)
        method = next(n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "INPUT_TYPES")
        ret = next(n.value for n in method.body if isinstance(n, ast.Return))
        dictionaries = {k.value: v for k, v in zip(ret.keys, ret.values)}
        socket_names = {s[0] for s in SCHEMA[cls]["sockets"]}
        inputs = [
            k.value
            for key in ("required", "optional")
            if key in dictionaries
            for k in dictionaries[key].keys
        ]
        assert [k for k in inputs if k not in socket_names] == SCHEMA[cls]["widgets"]
        assert [k for k in inputs if k in socket_names] == [s[0] for s in SCHEMA[cls]["sockets"]]


def by_kind(api, kind):
    return [n["inputs"] for n in api.values() if n["class_type"] == kind]


def test_reference_manifest_provenance():
    manifest = json.loads((WF / "krea2-reference-environment.json").read_text())
    repo = "https://github.com/xmarre/ComfyUI-ScaleLockedResidualDiffusion"
    runtime, = (r for r in manifest["repositories"] if r["repository"] == repo)
    assert runtime["revision"] == "42d2d1effe8414c9d5535909ae74d0b8e0113418"
    assert "release" not in runtime
    assert runtime["revision_role"].startswith("Post-v1.4.1 runtime commit")
    assert manifest["historical_manifest"] == (
        f"{repo}/blob/adb912b3c63dbbd8e7adc87e061e2fa1f361a865/workflows/krea2-reference-environment.json"
    )
    assert manifest["benchmark_environment"]["torch"] == "2.10.0+cu130"
    assert "CK_SPARK_EIGH" not in manifest["launch_environment"]


def test_profile_configuration():
    manifest = json.loads((WF / "krea2-reference-environment.json").read_text())
    model_paths = {m["path"].split("/")[-1] for m in manifest["models"]}
    for name in NAMES:
        api = load(name, True)
        for cls, field in (("UNETLoader", "unet_name"), ("CLIPLoader", "clip_name"), ("VAELoader", "vae_name")):
            assert by_kind(api, cls)[0][field] in model_paths
        assert by_kind(api, "CLIPLoader")[0]["type"] == "krea2"
        sampler = by_kind(api, "Krea2TurboFlowAlignedRegenerate")[0]
        assert sampler["cfg"] == 1 and not sampler["nag_enabled"]
        assert sampler["sampler_name"] == "euler"
        assert sampler["seed"] == 42
        assert by_kind(api, "SaveImage")[0]["filename_prefix"].startswith("ScaleLocked/")
        assert all("Lora" not in n["class_type"] and "Wildcard" not in n["class_type"] for n in api.values())
        if name == "basic":
            assert "asag" not in sampler
            assert not by_kind(api, "BlockSparseAttention")
        else:
            assert by_kind(api, "BlockSparseAttention")[0]["selection"] == "spark-attn"
            asag = by_kind(api, "Krea2ASAGSettings")[0]
            assert asag["preset"] == "advanced" and asag["reference_mode"] == "provided_conditioning"
            assert "reference_conditioning" in asag
            token = by_kind(api, "Krea2TokenGuidance")[0]
            assert token["semantic_conditioning"] == sampler["positive"]
            assert token["mode"] == "selective_log_odds"
            assert token["mass_policy"] == "preserve_text_mass"
            assert token["consolidation"] == "exact_equal_gain"
            encode = by_kind(api, "Krea2SemanticTextEncode")[0]
            for line in encode["targets"].splitlines():
                _, phrase = line.split(": ", 1)
                assert phrase in encode["text"]
        if name == "advanced":
            assert not by_kind(api, "SpectrumApplyKrea2")[0]["enabled"]
            assert not by_kind(api, "ModeExplorerKrea2")[0]["enabled"]
        if name == "benchmark":
            assert not by_kind(api, "SpectrumApplyKrea2")
            assert not by_kind(api, "ModeExplorerKrea2")
            latent = by_kind(api, "EmptySD3LatentImage")[0]
            assert (latent["width"], latent["height"]) == (3552, 5328)
            assert (sampler["steps"], sampler["first_stage_steps"], sampler["restart_stage_steps"]) == (8, 4, 2)
            assert sampler["planner_megapixels"] == 2
            assert by_kind(api, "Krea2TokenGuidance")[0]["gain"] == 4
    assert manifest["launch_environment"] == {
        "SLRD_ASAG_FUSION": "full",
        "COMFY_KREA2_SHARED_INT8": "1", "COMFY_KREA2_GATED_INT8": "0",
    }


def test_node_layout_has_no_overlaps():
    for name in NAMES:
        nodes = load(name)["nodes"]
        for i, a in enumerate(nodes):
            ax, ay = a["pos"]
            aw, ah = a["size"]
            for b in nodes[i + 1:]:
                bx, by = b["pos"]
                bw, bh = b["size"]
                assert ax + aw <= bx or bx + bw <= ax or ay + ah <= by or by + bh <= ay, (name, a["id"], b["id"])
