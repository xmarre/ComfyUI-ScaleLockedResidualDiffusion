"""Measure experimental Spark with the production selective-ASAG arithmetic.

A synthetic run or a captured single-block BHND post-RoPE Q/K/V fixture is
accepted. The fixture is a torch.save dictionary of tensors q, k, v (image
queries/keys/values), text_k, text_v, ref_k, ref_v; optional text_q, ref_q
are used for propagation metrics. Groups are disjoint text-row indices and
gains supplied with --groups. The sampled FP64 image reference avoids
materializing a full quadratic attention matrix. Kernel timing measures the
full image partition; correction metrics use sampled queries.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import krea2_guidance_ops as ops
import krea2_semantic as semantic


def heads_last(x):
    return x.transpose(1, 2).flatten(2)


def operator(image, text, ref, groups, *, strength=1.0, text_gain=0.35):
    """The actual production arithmetic for selective_log_odds/preserve_text_mass,
    continuous competition at anchor 1, content 0, and a correction_l2 bound.
    """
    i, li = image
    t, lt, _ = semantic.selective_partition(*text, groups, "preserve_text_mass")
    r, lr = ref
    i, t, r = i.float(), t.float(), r.float()
    log_gain = math.log(text_gain)
    p = ops.text_mass(lt, li, log_gain).unsqueeze(-1)
    pr = ops.text_mass(lr, li, log_gain).unsqueeze(-1)
    delta = ops.text_mass_difference(lt, lr, li, log_gain).unsqueeze(-1)
    baseline = heads_last(torch.addcmul(i, p, t - i))
    raw = heads_last(ops.decomposed_contrast(
        i, t, p, r, pr, 0.0, 1.0, mass_difference=delta, basis="continuous", anchor=1.0)) * strength
    out = ops.apply_correction(baseline, raw.clone(), ops.CorrectionSpec("correction_l2", 1.0))
    return {"competition": delta, "text_mass": p, "text_mixture": t, "raw": raw,
            "delivered": out - baseline, "output": out}


def reference(q, k, v, scale):
    # All keys are used; sample only the queries. Chunking prevents a giant
    # FP64 score allocation when the fixture has many batch rows or heads.
    outputs, logs = [], []
    for start in range(0, q.shape[2], 8):
        scores = q[:, :, start:start + 8].double() @ k.double().transpose(-1, -2) * scale
        outputs.append((scores.softmax(-1) @ v.double()).float())
        logs.append(scores.logsumexp(-1).float())
    return torch.cat(outputs, 2), torch.cat(logs, 2)


def distribution(x):
    x = x.detach().float().flatten()
    if not bool(torch.isfinite(x).all()):
        raise RuntimeError("nonfinite benchmark metric")
    levels = torch.tensor([0., .05, .5, .95, .99, 1.], device=x.device)
    return dict(zip(("min", "p05", "p50", "p95", "p99", "max"), x.quantile(levels).tolist())) | {
        "mean": float(x.mean())}


def relative_rms(value, ref):
    return float((value - ref).square().mean().sqrt() / ref.square().mean().sqrt().clamp_min(1e-30))


def measure(run, device, repeats):
    torch.cuda.synchronize(device)
    begin = time.perf_counter()
    run()
    torch.cuda.synchronize(device)
    first = 1000 * (time.perf_counter() - begin)
    for _ in range(2):
        run()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    initial = torch.cuda.memory_allocated(device)
    allocated = torch.cuda.memory_stats(device).get("allocated_bytes.all.allocated")
    samples, timeline, submission = [], [], []
    result = None
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for _ in range(repeats):
        del result
        begin = time.perf_counter()
        start.record()
        result = run()
        submission.append(1000 * (time.perf_counter() - begin))
        stop.record()
        stop.synchronize()
        samples.append(1000 * (time.perf_counter() - begin))
        timeline.append(start.elapsed_time(stop))
    total = torch.cuda.memory_stats(device).get("allocated_bytes.all.allocated")
    return result, {"calls": repeats + 3, "first_call_ms": first, "wall_ms_median": statistics.median(samples),
                    "wall_ms_samples": samples, "cuda_event_ms": timeline, "submission_ms": submission,
                    "wall_ms_mad": statistics.median(abs(t - statistics.median(samples)) for t in samples),
                    "cuda_event_ms_median": statistics.median(timeline),
                    "allocation_bytes_per_call": None if allocated is None or total is None else
                        (total - allocated) / repeats,
                    "peak_allocated_above_inputs_bytes": torch.cuda.max_memory_allocated(device) - initial,
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}


def differences(image, baseline, got, wanted):
    error = image[1] - baseline[1]
    result = {"image_lse_signed_error_nats": distribution(error),
              "image_lse_abs_error_nats": distribution(error.abs()),
              "image_output_relative_rms": relative_rms(image[0].float(), baseline[0].float()),
              "signed_text_mass_error": distribution(got["text_mass"] - wanted["text_mass"]),
              "competition_abs_error": distribution((got["competition"] - wanted["competition"]).abs())}
    for field in ("raw", "delivered", "output"):
        result[field + "_relative_rms"] = relative_rms(got[field], wanted[field])
    result["delivered_cosine"] = distribution(torch.nn.functional.cosine_similarity(
        got["delivered"], wanted["delivered"], dim=-1))
    return result


def route_summary(workspace, plan, order, queries):
    # Kitchen's grouped self-attention routes index *reordered* 64-row tiles.
    # Count the partial tile at its actual length and ignore unused list slots.
    b, h, n = order.shape
    blocks = (n + 63) // 64
    if not (blocks == plan["NQ"] == plan["NTB"] < 32768):
        raise ValueError("unexpected Spark routing geometry")
    rows = b*h*blocks
    ids = workspace[plan["idx"]:][:2*rows*blocks].view(torch.int16).view(b*h, blocks, blocks)
    counts = workspace[plan["cnt"]:][:4*rows].view(torch.int32).view(b*h, blocks)
    slots = torch.arange(n, device=order.device).expand(b*h, n)
    inverse = torch.empty_like(slots).scatter_(1, order.reshape(b*h, n).long(), slots)
    selected = inverse[:, queries] // 64
    live = counts.gather(1, selected)
    routes = ids.gather(1, selected[:, :, None].expand(-1, -1, blocks)).long()
    valid = torch.arange(blocks, device=order.device) < live[..., None]
    mask = torch.zeros((*selected.shape, blocks + 1), dtype=torch.bool, device=order.device)
    mask.scatter_(2, routes.masked_fill(~valid, blocks), True)
    if not torch.equal(mask[..., :blocks].sum(-1), live.long()):
        raise RuntimeError("invalid or duplicate exact tiles")
    lengths = live * 64 - mask[..., blocks - 1].int() * (blocks * 64 - n)
    levels = max(0, (blocks - 1).bit_length() - 4)
    return {"blocks": blocks, "recursive_levels": levels, "workspace_bytes": workspace.numel(),
            "grouping_slots": math.ceil(blocks / (1 << levels)) * (64 << levels),
            "exact_blocks": distribution(live), "exact_key_fraction": distribution(lengths.float() / n),
            "tail_keys": distribution(n - lengths), "sampled_original_rows": queries.tolist()}


def inspect_routes(q, k, v, ratio, scale, rows, measured):
    from comfy_kitchen.backends import cuda
    metrics = {}
    lse = torch.empty(q.shape[:3], dtype=torch.float32, device=q.device)

    def collect(ws, plan, order):
        metrics.update(route_summary(ws, plan, order, rows))

    y = cuda.sol_attn(*(x.transpose(1, 2) for x in (q, k, v)), topk_ratio=ratio, scale=scale, key_order_from=0,
                      _lse=lse, _inspect_routes=collect)
    metrics["matches_timed_sample"] = (
        torch.equal(y.transpose(1, 2).index_select(2, rows), measured[0])
        and torch.equal(lse.index_select(2, rows), measured[1]))
    return metrics


def compare_reference(q, rk, rv, kernel, rows, image, text, parts, args, scale):
    import krea2_asag_triton as fused

    candidate, failures = ops.lse_only_kernel(q.device, q.dtype, q.shape[-1], text_kernel=kernel)
    report = {"full_provider": kernel.name, "rejections": failures}
    if candidate is None:
        return report
    report["lse_provider"] = candidate.name
    b, h, n, d = q.shape
    offset = math.log(args.text_gain)
    spec = ops.CorrectionSpec("correction_l2", 1.)
    exact = reference(q.index_select(2, rows), rk, rv, scale)[1]

    def full():
        return ops.attention_lse(kernel, q, rk, rv, scale)[1]

    def only():
        return ops.reference_lse(candidate, q, rk, scale)

    def guided(fn):
        lr = fn()
        out = q.new_empty((b, n, h*d))
        if not fused.try_span(*image, lr, *text, None, parts, out, 0, n, False,
                              "preserve_text_mass", offset, 1., args.strength, spec):
            raise RuntimeError("reference comparison requires a fused span")
        return out

    def delta(lr):
        return ops.text_mass_difference(text[1], lr, image[1], offset)

    control, report["full"] = measure(full, q.device, args.repeats)
    other, report["lse_only"] = measure(only, q.device, args.repeats)
    for name, value in (("full", control), ("lse_only", other)):
        report[name]["abs_error_nats"] = distribution((value.index_select(2, rows) - exact).abs())
    report["competition_abs_error"] = distribution((delta(other) - delta(control)).abs())
    report["abs_difference_nats"] = distribution((other - control).abs())
    report["unused_value_bytes"] = q.numel() * q.element_size()
    del control, other
    left, report["full_with_fusion"] = measure(lambda: guided(full), q.device, args.repeats)
    right, report["lse_only_with_fusion"] = measure(lambda: guided(only), q.device, args.repeats)
    report["guided_relative_rms"] = relative_rms(right.float(), left.float())
    report["guided_max_abs"] = float((right.float() - left.float()).abs().max())
    return report


def correction_benchmark(image, text, ref_lse, parts, args):
    """Time the post-attention region on fixed full-length partition outputs."""
    import krea2_asag_triton as fused

    if ops.FUSION != "off":
        raise RuntimeError("run --compare-fusion with SLRD_ASAG_FUSION=off for the eager control")
    x, li = image
    b, h, n, d = x.shape
    log_gain = math.log(args.text_gain)
    spec = ops.CorrectionSpec("correction_l2", 1.)
    step = ops.token_step(b * h * d * 4)

    def eager():
        out = x.new_empty((b, n, h*d))
        for a in range(0, n, step):
            z = slice(a, a+step)
            i = x[:, :, z].float()
            t, lt, _ = semantic.selective_partition(
                text[0][:, :, z], text[1][:, :, z],
                [(u[:, :, z], l[:, :, z], gain) for u, l, gain in parts], "preserve_text_mass")
            mass = ops.text_mass(lt, li[:, :, z], log_gain).unsqueeze(-1)
            direction = t.to(torch.float32, copy=True).sub_(i)
            base = torch.addcmul(i, mass, direction)
            diff = ops.text_mass_difference(lt, ref_lse[:, :, z], li[:, :, z], log_gain)
            raw = heads_last(direction.mul_(diff.unsqueeze(-1)).mul_(1.)).mul_(args.strength)
            out[:, z] = ops.apply_correction(heads_last(base), raw, spec).to(x.dtype)
            del base, direction, mass, raw, t, diff, i
        return out

    def candidate():
        out = x.new_empty((b, n, h*d))
        if not fused.try_span(x, li, ref_lse, *text, None, parts, out, 0, n, False,
                              "preserve_text_mass", log_gain, 1., args.strength, spec):
            raise RuntimeError("unsupported fused configuration")
        return out

    control, baseline = measure(eager, x.device, args.repeats)
    actual, timing = measure(candidate, x.device, args.repeats)
    error = actual.float() - control.float()
    return {"eager": baseline, "fused": timing, "queries": n, "eager_chunks": math.ceil(n / step),
            "max_abs": float(error.abs().max()), "changed_fraction": float((actual != control).float().mean()),
            "relative_rms": float(error.norm() / control.float().norm().clamp_min(1.e-30))}


def synthetic(tokens, args, device):
    gen = torch.Generator(device=device).manual_seed(args.seed)
    # Joint sequence views. Repeating GQA heads after RoPE materializes
    # BHND keys and values. The image slices retain the text rows in their pitches.
    p, r = args.positive_tokens, args.reference_tokens
    width = p + tokens + r
    def rand(*shape):
        return torch.randn(shape, dtype=getattr(torch, args.dtype), generator=gen, device=device)
    heads = args.heads
    kv = heads // 4 if heads % 4 == 0 else heads
    q = rand(1, width, heads, args.width).transpose(1, 2)
    k, v = (rand(1, kv, width, args.width).repeat_interleave(heads // kv, 1) for _ in range(2))
    return {prefix + name: x[:, :, start:end]
            for prefix, start, end in (("text_", 0, p), ("", p, p+tokens), ("ref_", p+tokens, width))
            for name, x in zip(("q", "k", "v"), (q, k, v))}


def run(fixture, args, device):
    import comfy_kitchen as ck
    q, k, v, tk, tv, rk, rv = (fixture[name] for name in
                              ("q", "k", "v", "text_k", "text_v", "ref_k", "ref_v"))
    if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("fixture needs matching BHND image q/k/v")
    scale = float(fixture.get("scale", q.shape[-1] ** -0.5))
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("invalid fixture scale")
    kernel, reasons = ops.lse_kernel(device, q.dtype, q.shape[-1])
    if kernel is None:
        raise RuntimeError(str(reasons))
    int8, reasons = ops.int8_lse_kernel(device, q.dtype, q.shape[-1], text_kernel=kernel)
    if int8 is None:
        raise RuntimeError(str(reasons))
    def partition(q, k, v, scale):
        out, lse = ck.spark_attention_with_lse(*(x.transpose(1, 2) for x in (q, k, v)),
                                               topk_ratio=args.keep, scale=scale)
        return out.transpose(1, 2), lse
    grouped = ops.LSEKernel("comfy_kitchen_spark_lse", partition)

    def spark():
        return ops.attention_lse(grouped, q, k, v, scale)
    rows = torch.linspace(0, q.shape[2] - 1, min(args.query_samples, q.shape[2]), device=device).long()
    qs = q.index_select(2, rows)
    # Use the same qualified exact text kernel for all arms, as the runtime does.
    text = ops.attention_lse(kernel, qs, tk, tv, scale)
    ref = ops.attention_lse(kernel, qs, rk, rv, scale)
    groups, keys = [], []
    seen = set()
    for indices, gain in fixture.get("groups", json.loads(args.groups)):
        if not indices or seen.intersection(indices) or len(set(indices)) != len(indices) or not all(
                type(x) is int and 0 <= x < tk.shape[2] for x in indices) or not 0.5 <= gain <= 4.0:
            raise ValueError("groups must be disjoint nonempty valid text-row indices with gains in [0.5, 4]")
        seen.update(indices)
        index = torch.tensor(indices, device=device)
        keys.append((tk.index_select(2, index), tv.index_select(2, index), math.log(gain)))
        groups.append(ops.attention_lse(kernel, qs, *keys[-1][:2], scale)
                      + (math.log(gain),))
    if not groups:
        raise ValueError("at least one group is required")
    exact = reference(qs, k, v, scale)
    expected = operator(exact, text, ref, groups, strength=args.strength, text_gain=args.text_gain)
    result = {"strides": [list(x.stride()) for x in (q, k, v)], "shape": list(q.shape),
              "dtype": str(q.dtype), "torch": torch.__version__, "device": torch.cuda.get_device_name(device)}
    result.update(stage=fixture.get("stage"), block=fixture.get("block"), scale=scale,
                  keep=args.keep, positive_tokens=tk.shape[2], reference_tokens=rk.shape[2],
                  source="fixture" if args.fixture else "synthetic", strength=args.strength,
                  text_gain=args.text_gain, seed=None if args.fixture else args.seed,
                  text_provider=kernel.name, dense_provider=int8.name)
    if args.compare_fusion or args.compare_reference:
        if len(keys) > 2 or not (q.shape[0]*q.shape[1]*q.shape[2]*len(keys)
                                  * (q.shape[3]*q.element_size()+4) <= 2048 << 20):
            raise ValueError("fusion comparison requires at most two partitions within one 2048 MiB span")
        full_text = ops.attention_lse(kernel, q, tk, tv, scale)
        parts = [(*ops.attention_lse(kernel, q, kh, vh, scale), g) for kh, vh, g in keys]
        dense = ops.attention_lse(int8, q, k, v, scale)
        if args.compare_reference:
            result["reference"] = compare_reference(q, rk, rv, kernel, rows, dense, full_text, parts, args, scale)
        if args.compare_fusion:
            lr = ops.attention_lse(kernel, q, rk, rv, scale)[1]
            result["correction"] = correction_benchmark(dense, full_text, lr, parts, args)
            del lr
        del full_text, dense, parts
    samples = {}
    for name, fn in (("spark", spark), ("dense_int8", lambda: ops.attention_lse(int8, q, k, v, scale))):
        stats = getattr(ck, "spark_basis_stats", None)
        before = stats() if callable(stats) else None
        (out, lse), timing = measure(fn, device, args.repeats)
        if name == "spark":
            timing["batched_qualified"] = False
        if name == "spark" and before and before.get("version") == 1:
            after = stats()
            basis = timing["basis"] = {"requested": after["requested"], **{
                key: after[key] - before[key] for key in ("batched", "fallback")}}
            timing["batched_qualified"] = (basis["requested"] == "batched"
                                           and basis["batched"] == timing["calls"]
                                           and basis["fallback"] == 0)
        sampled = (out.index_select(2, rows), lse.index_select(2, rows))
        del out, lse
        got = operator(sampled, text, ref, groups, strength=args.strength, text_gain=args.text_gain)
        samples[name] = (sampled, got)
        result[name] = timing | differences(sampled, exact, got, expected)
    sparse, sg = samples["spark"]
    dense, dg = samples["dense_int8"]
    result["spark_vs_dense"] = differences(sparse, dense, sg, dg)
    result["spark_vs_dense"]["wall_speedup"] = result["dense_int8"]["wall_ms_median"] / result["spark"]["wall_ms_median"]
    if args.routes:
        result["routing_replay"] = inspect_routes(q, k, v, args.keep, scale, rows, sparse)
    if "text_q" in fixture and "ref_q" in fixture:
        # Compare alternative rectangular propagation only as a separate
        # experiment: the production path uses matching partition arithmetic.
        propagation = {}
        for label, tq, key, val in (("positive", fixture["text_q"], tk, tv),
                                    ("reference", fixture["ref_q"], rk, rv)):
            def split():
                return ops.combine_partitions((ops.attention_lse(kernel, tq, key, val, scale),
                                               ops.attention_lse(kernel, tq, k, v, scale)))[0]
            def rect():
                return ops.attention_lse(kernel, tq, torch.cat((key, k), 2),
                                         torch.cat((val, v), 2), scale)[0]
            left, split_stats = measure(split, device, args.repeats)
            right, rect_stats = measure(rect, device, args.repeats)
            propagation[label] = {"split": split_stats, "rectangular_with_concat": rect_stats,
                                  "relative_rms_difference": relative_rms(right.float(), left.float())}
        result["text_propagation"] = propagation
    return {"image_tokens": q.shape[2], "groups": len(groups), **result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, help="torch.save mapping of post-RoPE BHND tensors")
    parser.add_argument("--tokens", nargs="+", type=int, default=[7744, 24025, 73984])
    parser.add_argument("--positive-tokens", type=int, default=128)
    parser.add_argument("--reference-tokens", type=int, default=73)
    parser.add_argument("--routes", action="store_true", help="inspect exact key coverage in a separate replay")
    parser.add_argument("--compare-reference", action="store_true", help="time qualified LSE-only with and without fused ASAG")
    parser.add_argument("--heads", type=int, default=48)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--groups", default=json.dumps([[list(range(30)), 4.0], [list(range(30, 38)), 2.0]]))
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument("--text-gain", type=float, default=0.35)
    parser.add_argument("--keep", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=754)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--compare-fusion", action="store_true", help="time full-span ASAG over fixed dense INT8 image outputs")
    parser.add_argument("--query-samples", type=int, default=32)
    args = parser.parse_args()
    if min(*args.tokens, args.positive_tokens, args.reference_tokens, args.heads, args.width, args.repeats, args.query_samples) <= 0 or not 0 < args.keep < 1:
        parser.error("positive dimensions and 0 < keep < 1 required")
    if args.text_gain <= 0 or args.strength < 0:
        parser.error("positive text gain and nonnegative strength required")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for Spark qualification")
    device = torch.device("cuda", torch.cuda.current_device())
    with torch.inference_mode():
        if args.fixture:
            fixture = torch.load(args.fixture, map_location=device, weights_only=True)
            args.strength = float(fixture.get("strength", args.strength))
            args.text_gain = float(fixture.get("text_gain", args.text_gain))
            print(json.dumps(run(fixture, args, device), allow_nan=False), flush=True)
        else:
            for tokens in args.tokens:
                print(json.dumps(run(synthetic(tokens, args, device), args, device), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
