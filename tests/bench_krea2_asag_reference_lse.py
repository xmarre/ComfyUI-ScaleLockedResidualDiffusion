"""CUDA micro-benchmark: reference image-query partition and anchored correction arithmetic.

Not a test. Compares, at Krea 2 production attention shapes (48 query heads,
head dim 128, token-major non-contiguous views):

1. the full-output reference partition (the qualified fused LSE kernel,
   value output + LSE) against the LSE-only reference kernel;
2. the original anchored competition-only chunk arithmetic against the shared
   T - I direction (same FP32 chunking as the runtime).

For each case it reports the median time over repetitions (CUDA events,
after warmup), the peak allocated memory of the call above the inputs, and
the maximum LSE / correction difference between the two paths. Synchronization
happens only here, not in the production path.

Usage (from the repository root)::

    python tests/bench_krea2_asag_reference_lse.py [--dtype fp16|bf16] [--reps 20] [--json out.json]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import statistics
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("slrd_bench_ops", ROOT / "krea2_guidance_ops.py")
ops = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ops
_spec.loader.exec_module(ops)

# Image tokens of the production stage ladder (16 px per token: 8x VAE, patch 2).
IMAGE_TOKENS = {"planner_1408x2112": 88 * 132, "intermediate_2304x3440": 144 * 215,
                "final_3744x5616": 234 * 351}
REFERENCE_TOKENS = (16, 64, 77, 128, 256)
HEADS, HEAD_DIM = 48, 128


def _views(tokens, heads, dim, dtype, device, generator):
    # (B, L, H, D) storage viewed as (B, H, L, D): the layout the runtime slices.
    return torch.randn(1, tokens, heads, dim, generator=generator, device=device, dtype=dtype).permute(0, 2, 1, 3)


def _time(fn, reps, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times), min(times)


def _peak(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    result = fn()
    torch.cuda.synchronize()
    return result, torch.cuda.max_memory_allocated() - before


def bench_reference(args, device, dtype):
    full, failures = ops.lse_kernel(device, dtype, HEAD_DIM)
    lse_only, lse_failures = ops.lse_only_kernel(device, dtype, HEAD_DIM)
    if full is None or lse_only is None:
        raise SystemExit(f"kernels unavailable: full={failures} lse_only={lse_failures}")
    g = torch.Generator(device=device).manual_seed(0)
    rows = []
    for stage, n_i in IMAGE_TOKENS.items():
        q = _views(n_i, HEADS, HEAD_DIM, dtype, device, g)
        for n_r in REFERENCE_TOKENS:
            k, v = _views(n_r, HEADS, HEAD_DIM, dtype, device, g), _views(n_r, HEADS, HEAD_DIM, dtype, device, g)
            scale = HEAD_DIM ** -0.5
            (out, lse_full), peak_full = _peak(lambda: ops.attention_lse(full, q, k, v, scale))
            del out
            lse_new, peak_new = _peak(lambda: ops.reference_lse(lse_only, q, k, scale))
            t_full = _time(lambda: ops.attention_lse(full, q, k, v, scale), args.reps)
            t_new = _time(lambda: ops.reference_lse(lse_only, q, k, scale), args.reps)
            rows.append(dict(stage=stage, image_tokens=n_i, reference_tokens=n_r, full_kernel=full.name,
                             lse_only_kernel=lse_only.name, full_ms_median=t_full[0], full_ms_min=t_full[1],
                             lse_only_ms_median=t_new[0], lse_only_ms_min=t_new[1],
                             full_peak_mib=peak_full / 2 ** 20, lse_only_peak_mib=peak_new / 2 ** 20,
                             max_lse_difference=float((lse_full - lse_new).abs().max())))
            print(json.dumps(rows[-1]), flush=True)
            del k, v, lse_full, lse_new
        del q
        torch.cuda.empty_cache()
    return rows


def _chunks(n_i, b, h, d):
    step = ops.token_step(b * h * d * 4)
    return [(s, min(n_i, s + step)) for s in range(0, n_i, step)]


def _original(image, text, lse_i, lse_t, lse_r, competition, coef, spec):
    b, h, n_i, d = image.shape
    out = torch.empty(b, n_i, h * d, dtype=image.dtype, device=image.device)
    for s, e in _chunks(n_i, b, h, d):
        img_c, txt_c = image[:, :, s:e].float(), text[:, :, s:e].float()
        li = lse_i[:, :, s:e]
        mass = ops.text_mass(lse_t[:, :, s:e], li).unsqueeze(-1)
        base = torch.addcmul(img_c, mass, txt_c - img_c)
        ref_mass = ops.text_mass(lse_r[:, :, s:e], li).unsqueeze(-1)
        diff = ops.text_mass_difference(lse_t[:, :, s:e], lse_r[:, :, s:e], li).unsqueeze(-1)
        term = ops.decomposed_contrast(img_c, txt_c, mass, None, ref_mass, 0.0, competition,
                                       mass_difference=diff, basis="positive_anchored")
        term = term.permute(0, 2, 1, 3).reshape(b, e - s, h * d).mul_(coef)
        base = base.permute(0, 2, 1, 3).reshape(b, e - s, h * d)
        out[:, s:e] = ops.apply_correction(base, term, spec).to(out.dtype)
    return out


def _shared(image, text, lse_i, lse_t, lse_r, competition, coef, spec):
    b, h, n_i, d = image.shape
    out = torch.empty(b, n_i, h * d, dtype=image.dtype, device=image.device)
    for s, e in _chunks(n_i, b, h, d):
        img_c = image[:, :, s:e].float()
        li = lse_i[:, :, s:e]
        mass = ops.text_mass(lse_t[:, :, s:e], li).unsqueeze(-1)
        direction = text[:, :, s:e].to(torch.float32, copy=True).sub_(img_c)
        base = torch.addcmul(img_c, mass, direction)
        diff = ops.text_mass_difference(lse_t[:, :, s:e], lse_r[:, :, s:e], li).unsqueeze(-1)
        term = direction.mul_(diff).mul_(competition)
        term = term.permute(0, 2, 1, 3).reshape(b, e - s, h * d).mul_(coef)
        base = base.permute(0, 2, 1, 3).reshape(b, e - s, h * d)
        out[:, s:e] = ops.apply_correction(base, term, spec).to(out.dtype)
    return out


def bench_arithmetic(args, device, dtype):
    spec = ops.CorrectionSpec(normalization="correction_l2", limit=1.0, project=True)
    g = torch.Generator(device=device).manual_seed(1)
    rows = []
    for stage, n_i in IMAGE_TOKENS.items():
        image, text = (_views(n_i, HEADS, HEAD_DIM, dtype, device, g) for _ in range(2))
        lse_i, lse_t, lse_r = (torch.randn(1, HEADS, n_i, generator=g, device=device) for _ in range(3))
        call = (image, text, lse_i, lse_t, lse_r, 1.0, 2.0, spec)
        a, peak_a = _peak(lambda: _original(*call))
        b_, peak_b = _peak(lambda: _shared(*call))
        t_a, t_b = _time(lambda: _original(*call), args.reps), _time(lambda: _shared(*call), args.reps)
        rows.append(dict(stage=stage, image_tokens=n_i, original_ms_median=t_a[0], shared_ms_median=t_b[0],
                         original_peak_mib=peak_a / 2 ** 20, shared_peak_mib=peak_b / 2 ** 20,
                         bitwise_equal=bool(torch.equal(a, b_))))
        print(json.dumps(rows[-1]), flush=True)
        del image, text, a, b_
        torch.cuda.empty_cache()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="fp16")
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    device = torch.device("cuda")
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    report = {"device": torch.cuda.get_device_name(device), "torch": torch.__version__, "dtype": args.dtype,
              "reference": bench_reference(args, device, dtype), "arithmetic": bench_arithmetic(args, device, dtype)}
    if args.json:
        args.json.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
