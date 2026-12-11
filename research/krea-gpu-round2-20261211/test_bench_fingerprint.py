"""The re-execution fingerprint through ComfyUI's real executor and classic cache (CPU).

    COMFY_ROOT=<ComfyUI checkout> python -m pytest -q test_bench_fingerprint.py
"""
import asyncio
import copy
import json
import math
import os
from pathlib import Path
import sys

import pytest

HERE = Path(__file__).resolve().parent
COMFY = os.environ.get("COMFY_ROOT")
pytestmark = pytest.mark.skipif(not COMFY, reason="set COMFY_ROOT to a ComfyUI checkout")

RUNS = {"source": 0, "sampler": 0, "sink": 0}


class Source:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"value": ("INT", {"default": 3})}}
    RETURN_TYPES = ("INT",)
    FUNCTION = "run"
    CATEGORY = "test"

    def run(self, value):
        RUNS["source"] += 1
        return (value,)


class Sampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"x": ("INT",), "seed": ("INT", {"default": 7})}}
    RETURN_TYPES = ("INT",)
    FUNCTION = "run"
    CATEGORY = "test"

    def run(self, x, seed):
        RUNS["sampler"] += 1
        return (x * 1000 + seed,)


class Sink:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"x": ("INT",)}}
    RETURN_TYPES = ()
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "test"
    SEEN = []

    def run(self, x):
        RUNS["sink"] += 1
        Sink.SEEN.append(x)
        return {}


class Server:
    client_id = None
    last_node_id = None
    last_prompt_id = None

    def send_sync(self, *args, **kwargs):
        pass

    def send_progress_text(self, *args, **kwargs):
        pass


@pytest.fixture(scope="module")
def comfy():
    sys.path.insert(0, str(Path(COMFY).resolve()))
    sys.argv = [sys.argv[0], "--cpu"]
    import comfy.options
    comfy.options.enable_args_parsing()
    import execution
    import nodes
    nodes.NODE_CLASS_MAPPINGS.update({"FPSource": Source, "FPSampler": Sampler, "FPSink": Sink})
    sys.path.insert(0, str(HERE))
    import bench_fingerprint
    return execution, bench_fingerprint


PROMPT = {"1": {"class_type": "FPSource", "inputs": {"value": 3}},
          "2": {"class_type": "FPSampler", "inputs": {"x": ["1", 0], "seed": 7}},
          "3": {"class_type": "FPSink", "inputs": {"x": ["2", 0]}}}


def run(execution, executor, n):
    prompt = copy.deepcopy(PROMPT)
    prompt_id = f"00000000-0000-4000-8000-{n:012d}"
    valid = asyncio.run(execution.validate_prompt(prompt_id, prompt, None))
    assert valid[0], valid
    executor.execute(prompt, prompt_id, {}, valid[2])
    return prompt


def fresh(execution):
    for key in RUNS:
        RUNS[key] = 0
    Sink.SEEN.clear()
    return execution.PromptExecutor(Server(), cache_type=execution.CacheType.CLASSIC,
                                    cache_args={"lru": 0, "ram": 0, "ram_inactive": 0})


def test_disabled_keeps_cache(comfy):
    execution, _ = comfy
    if hasattr(Sampler, "IS_CHANGED"):
        del Sampler.IS_CHANGED
    executor = fresh(execution)
    for n in range(3):
        run(execution, executor, n)
    # The output node always executes; its cached inputs do not rerun.
    assert RUNS == {"source": 1, "sampler": 1, "sink": 1}


@pytest.mark.parametrize("fingerprint", ["token", "nan"])
def test_reexecutes_sampler_and_dependents_only(comfy, fingerprint):
    execution, bench = comfy
    if fingerprint == "token":
        bench.install(Sampler)
    else:
        Sampler.IS_CHANGED = classmethod(lambda cls, **kw: float("nan"))
    try:
        executor = fresh(execution)
        prompts = [run(execution, executor, n) for n in range(3)]
    finally:
        del Sampler.IS_CHANGED
    assert RUNS == {"source": 1, "sampler": 3, "sink": 3}
    assert Sink.SEEN == [3007] * 3          # same seed and input every run
    values = [p["2"]["is_changed"] for p in prompts]
    if fingerprint == "nan":
        # The defect: the executed prompt carries NaN into metadata.
        assert all(math.isnan(v[0]) for v in values)
        with pytest.raises(ValueError):
            json.dumps(prompts[0], allow_nan=False)
    else:
        assert len({v[0] for v in values}) == 3
        for prompt in prompts:
            json.loads(json.dumps(prompt, allow_nan=False))
        assert "is_changed" not in prompts[0]["1"] or prompts[0]["1"]["is_changed"] is False


def test_replayed_fingerprint_is_reused(comfy):
    """Documented limitation: a prompt that already carries is_changed is not re-fingerprinted."""
    execution, bench = comfy
    bench.install(Sampler)
    try:
        executor = fresh(execution)
        first = run(execution, executor, 0)
        replay = copy.deepcopy(first)
        valid = asyncio.run(execution.validate_prompt("replay", replay, None))
        executor.execute(replay, "00000000-0000-4000-8000-000000000099", {}, valid[2])
    finally:
        del Sampler.IS_CHANGED
    assert RUNS["sampler"] == 1
