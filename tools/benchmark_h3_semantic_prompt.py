"""Measure the standalone language model resolver and native H3 text conditioning on one CUDA device."""

import argparse
import importlib
import json
from pathlib import Path
import sys
import time
import types

import torch


def measure(stage, call):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    initial = torch.cuda.memory_allocated()
    start = time.perf_counter()
    result = call()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    print(json.dumps(dict(stage=stage, seconds=elapsed, initial_bytes=initial,
                          peak_bytes=torch.cuda.max_memory_allocated(),
                          final_bytes=torch.cuda.memory_allocated())), flush=True)
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy-root", type=Path, required=True)
    parser.add_argument("--resolver", type=Path, required=True)
    parser.add_argument("--resolver-type", default="krea2", help="type of the CLIP loader, as in ComfyUI")
    parser.add_argument("--projection", type=Path, help="file with lm_head.weight for a resolver file without it")
    parser.add_argument("--h3", type=Path, required=True)
    parser.add_argument("--prompt", type=Path, help="UTF-8 text with [[markers]]")
    parser.add_argument("--seed", type=int, default=75123901)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is required for GPU timing")
    sys.path.insert(0, str(args.comfy_root.resolve()))
    import comfy.sd
    package = types.ModuleType("slrd_benchmark")
    package.__path__ = [str(Path(__file__).resolve().parents[1])]
    sys.modules[package.__name__] = package
    prompt = importlib.import_module("slrd_benchmark.semantic_prompt")

    phrases = (
        "tropical plants|a geological formation|a blue summer dress|a silver necklace|a Gothic building|"
        "a wild African mammal|a palm tree|a flowering shrub|a small bird|a butterfly|a fruit tree|"
        "a mountain range|a desert landform|a river feature|an arched window|a stone bridge|a roof style|"
        "a garden path|a hairstyle|a handbag|summer shoes|a pair of earrings|a bracelet|a fabric|a woven hat|"
        "a ceramic vase|a wooden chair|a musical instrument|a sailing boat|a cloud formation"
    ).split("|")
    text = args.prompt.read_text(encoding="utf-8") if args.prompt else ", ".join(f"[[{p}]]" for p in phrases) + "."
    if not prompt.prepare(text)[1].markers:
        parser.error("The prompt must contain a well-formed marker")
    clip_type = getattr(comfy.sd.CLIPType, args.resolver_type.upper(), None)
    if clip_type is None:
        parser.error(f"Unknown CLIP type: {args.resolver_type}")
    if args.projection:
        loader = importlib.import_module("slrd_benchmark.semantic_lm").load_with_projection
        resolver = measure("load_resolver", lambda: loader(str(args.resolver), str(args.projection), clip_type=clip_type))
    else:
        resolver = measure("load_resolver", lambda: comfy.sd.load_clip([str(args.resolver)], clip_type=clip_type))
    h3 = measure("load_h3", lambda: comfy.sd.load_clip(
        [str(args.h3)], clip_type=comfy.sd.CLIPType.MINIMAX))
    if h3.tokenizer.clip != "qwen3vl_32b":
        parser.error("Expected the MiniMax H3 video encoder")
    for label, seed in (("cold", args.seed), ("repeat", args.seed), ("changed", args.seed + 1)):
        cfg = prompt.exp.ExpandConfig(enabled=True, semantic_seed=seed, pool_mode="direct")
        expanded, report = measure(label + "_resolve", lambda: prompt.resolve(resolver, text, cfg))
        print(report, flush=True)
        if label == "cold":
            first = expanded
        elif label == "repeat" and first != expanded:
            raise RuntimeError("The repeated seed changed the expansion")
        tokens = measure(label + "_tokenize", lambda: h3.tokenize(expanded))
        conditioning = measure(label + "_condition", lambda: h3.encode_from_tokens_scheduled(tokens))
        del conditioning


if __name__ == "__main__":
    main()
