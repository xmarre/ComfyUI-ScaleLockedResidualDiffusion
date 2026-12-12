"""Opt-in shadow qualification of grouped Spark image-key attention.

Set ``SLRD_SPARK_SHADOW`` to a JSON Lines path before launching ComfyUI. Every
block that realizes the grouped Spark image-key partition then also runs the
image-key kernel that the same block uses without Spark, on the same queries,
keys and values, and appends one record of their difference. Generation keeps
the Spark result, so the images are those of the Spark route.

Each record holds, for the stage role, image-token count, evaluation and
block:

- ``lse_err``/``abs_lse_err``: quantiles over every query row and head of the
  Spark minus dense log normalizer, in nats.
- ``mass_bound_p99``: ``0.25 * p99 |lse_err|``. The ASAG text mass
  ``sigmoid(L_T - L_I + log g)`` changes by at most a quarter of an image-LSE
  change, so this bounds the change of the positive and reference mixture
  coefficients for 99% of rows.
- ``out_rrms``: relative RMS of the image output over sampled query rows, and
  its per-head quantiles.

The extra dense call adds work, a host synchronization and one dense output
per block. Never time or profile a shadowed run. Summarize a file with
``python krea2_spark_shadow.py records.jsonl``.
"""
from __future__ import annotations

import json
import statistics
import sys
import threading

import torch

OUTPUT_ROWS = 4096
_LOCK = threading.Lock()
_QUANTILES = (0.5, 0.95, 0.99)


def _distribution(x: torch.Tensor) -> dict:
    x = x.detach().float().flatten()
    if x.numel() > 1 << 24:  # torch.quantile input limit; deterministic stride sample
        x = x[:: -(-x.numel() // (1 << 24))]
    p50, p95, p99 = torch.quantile(x, torch.tensor(_QUANTILES, device=x.device)).tolist()
    return {"mean": float(x.mean()), "p50": p50, "p95": p95, "p99": p99,
            "min": float(x.min()), "max": float(x.max())}


def compare(spark, dense, rows: int = OUTPUT_ROWS) -> dict:
    """Difference of two ``(output [B, H, N, D], lse [B, H, N])`` image-key partitions."""
    (so, sl), (do, dl) = spark, dense
    err = sl.float() - dl.float()
    n = so.shape[2]
    index = torch.linspace(0, n - 1, min(rows, n), device=so.device).long()
    so, do = so.index_select(2, index).float(), do.index_select(2, index).float()
    if not bool(torch.isfinite(err).all() and torch.isfinite(so).all() and torch.isfinite(do).all()):
        return {"nonfinite": True}
    diff = (so - do).square()
    per_head = (diff.sum((-1, -2)) / do.square().sum((-1, -2)).clamp_min(1e-30)).sqrt()
    abs_err = _distribution(err.abs())
    return {"lse_err": _distribution(err), "abs_lse_err": abs_err,
            "mass_bound_p99": 0.25 * abs_err["p99"],
            "out_rrms": float((diff.sum() / do.square().sum().clamp_min(1e-30)).sqrt()),
            "out_rrms_per_head": _distribution(per_head), "output_rows": int(index.numel())}


def record(path: str, spark_result, dense_result, /, **meta) -> dict:
    """Compare and append one JSON line. ``meta`` must be JSON serializable."""
    with torch.no_grad():
        result = {**meta, **compare(spark_result, dense_result)}
    line = json.dumps(result, allow_nan=False, sort_keys=True)
    with _LOCK, open(path, "a", encoding="utf-8") as stream:
        stream.write(line + "\n")
    return result


def summarize(lines) -> dict:
    """Aggregate records per stage role and image-token count.

    ``outlier_blocks`` lists blocks whose median output error is at least three
    times the median over the stage's blocks.
    """
    stages = {}
    for line in lines:
        if not line.strip():
            continue
        r = json.loads(line)
        key = f"{r.get('stage')}:{r.get('tokens')}"
        s = stages.setdefault(key, {"calls": 0, "nonfinite": 0, "abs_lse_p99": [], "mass_bound_p99": [],
                                    "out_rrms": [], "blocks": {}})
        s["calls"] += 1
        if r.get("nonfinite"):
            s["nonfinite"] += 1
            continue
        s["abs_lse_p99"].append(r["abs_lse_err"]["p99"])
        s["mass_bound_p99"].append(r["mass_bound_p99"])
        s["out_rrms"].append(r["out_rrms"])
        s["blocks"].setdefault(r.get("block"), []).append(r["out_rrms"])
    out = {}
    for key, s in stages.items():
        if not s["out_rrms"]:
            out[key] = {"calls": s["calls"], "nonfinite": s["nonfinite"]}
            continue
        blocks = {b: statistics.median(v) for b, v in s["blocks"].items()}
        typical = statistics.median(blocks.values())
        out[key] = {
            "calls": s["calls"], "nonfinite": s["nonfinite"], "blocks": len(blocks),
            "abs_lse_p99_max": max(s["abs_lse_p99"]), "abs_lse_p99_median": statistics.median(s["abs_lse_p99"]),
            "mass_bound_p99_max": max(s["mass_bound_p99"]),
            "out_rrms_median": statistics.median(s["out_rrms"]), "out_rrms_max": max(s["out_rrms"]),
            "block_out_rrms_median": {str(b): v for b, v in sorted(blocks.items(), key=lambda kv: str(kv[0]))},
            "outlier_blocks": sorted(str(b) for b, v in blocks.items() if typical > 0 and v >= 3 * typical),
        }
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python krea2_spark_shadow.py records.jsonl")
    with open(sys.argv[1], encoding="utf-8") as f:
        print(json.dumps(summarize(f), indent=2, sort_keys=True))
