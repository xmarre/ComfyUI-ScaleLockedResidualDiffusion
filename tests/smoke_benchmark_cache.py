"""Use real ComfyUI prompt keys with no model or inference required."""
import argparse
import asyncio
import copy
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import types

ROOT = Path(__file__).resolve().parents[1]
TYPE = "Krea2TurboFlowAlignedRegenerate"


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "__init__.py",
                                                  submodule_search_locations=[str(ROOT)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod.NODE_CLASS_MAPPINGS[TYPE]


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--comfy-root", type=Path, required=True)
    sys.path.insert(0, str(parser.parse_args().comfy_root.resolve()))
    sys.argv = [sys.argv[0], "--cpu"]
    import comfy.options
    comfy.options.enable_args_parsing()
    import execution
    import nodes
    import torch
    from comfy_execution.caching import CacheKeySetInputSignature
    from comfy_execution.graph import DynamicPrompt

    handlers = []
    server = types.SimpleNamespace(add_on_prompt_handler=handlers.append)
    sys.modules["server"] = types.SimpleNamespace(PromptServer=types.SimpleNamespace(instance=server))
    os.environ.pop("SLRD_BENCH_REEXECUTE", None)
    normal = load("normal")
    assert not hasattr(normal, "IS_CHANGED") and not handlers
    os.environ["SLRD_BENCH_REEXECUTE"] = "1"
    nodes.NODE_CLASS_MAPPINGS[TYPE] = load("bench")
    handler, = handlers
    template = {"prompt": {
        "1": {"class_type": "EmptyLatentImage", "inputs": {}},
        "2": {"class_type": TYPE, "inputs": {"seed": 123, "latent": ["1", 0]}},
        "3": {"class_type": "SaveImage", "inputs": {"images": ["2", 0]}}}}

    async def keys(request, pid):
        prompt = request["prompt"]
        dyn = DynamicPrompt(prompt)
        memo = execution.IsChangedCache(pid, dyn, None)
        sig = CacheKeySetInputSignature(dyn, prompt.keys(), memo)
        await sig.add_keys(prompt.keys())
        tag = await memo.get("2")
        assert len(tag) == 1 and isinstance(tag[0], str) and tag == prompt["2"]["is_changed"]
        assert tag == await execution.IsChangedCache(pid, dyn, None).get("2")
        assert prompt["2"]["inputs"]["seed"] == 123
        json.dumps(request, allow_nan=False)
        return tuple(sig.get_data_key(k) for k in prompt)

    rng, state = random.getstate(), torch.random.get_rng_state()
    original = handler(copy.deepcopy(template))
    first = await keys(original, "a")
    snapshot = copy.deepcopy(original)
    assert first == await keys(copy.deepcopy(snapshot), "memoized")
    for pid, payload in (("fresh", template), ("replay", original)):
        second = await keys(handler(copy.deepcopy(payload)), pid)
        assert first[0] == second[0] and first[1] != second[1] and first[2] != second[2]
    assert handler(original)["prompt"]["1"] is original["prompt"]["1"]
    assert original == snapshot
    assert rng == random.getstate() and torch.equal(state, torch.random.get_rng_state())
    print("Sampler fingerprint, ancestry, replay, serialization and RNG checks passed")


if __name__ == "__main__":
    asyncio.run(main())
