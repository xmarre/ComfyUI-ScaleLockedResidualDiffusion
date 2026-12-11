"""Prototype: shadow qualification of grouped Spark against the dense INT8 image-key partition.

Diagnostic only. During a real generation, each Spark image-key call is also
evaluated with the dense INT8 kernel that the same block would use without
Spark (the production baseline). Per call, sampled query rows of all heads give:

- ``lse_err``: Spark minus dense natural-log normalizer (nats), signed.
- ``out_rrms``: relative RMS of the image output difference.
- ``mass_bound``: 0.25 * |lse_err|, the largest possible change of an ASAG text
  mass ``sigmoid(L_T - L_I + log g)`` for that LSE change. It bounds both the
  positive and the reference mixture coefficient.

Records are keyed by image-token count (the stage), evaluation and block. The
returned Spark result is passed through unchanged, so the run's images are the
Spark arm's images. The extra dense call changes timing and peak memory; never
time a shadowed run.

Installation wraps the Scale-Locked module's ``_spark_partitions``. The block
index of each call is the n-th block that the planner reported eligible for
the evaluation; a runtime tensor fallback skips the kernel and is reported as
an index mismatch rather than silently realigned.
"""
from __future__ import annotations

import json
import os
import threading
import time

import torch


def _quantiles(x: torch.Tensor) -> dict:
    x = x.detach().float().flatten().cpu()
    q = torch.tensor([0.5, 0.95, 0.99])
    p50, p95, p99 = torch.quantile(x, q).tolist()
    return {"mean": float(x.mean()), "p50": p50, "p95": p95, "p99": p99,
            "min": float(x.min()), "max": float(x.max())}


def compare(spark, dense, rows: torch.Tensor) -> dict:
    """``spark``/``dense``: (output BHND, lse BHN) of one partition; ``rows``: sampled query rows."""
    so, sl = spark
    do, dl = dense
    so, do = so.index_select(2, rows).float(), do.index_select(2, rows).float()
    err = sl.index_select(-1, rows).float() - dl.index_select(-1, rows).float()
    if not bool(torch.isfinite(err).all() and torch.isfinite(so).all()):
        return {"nonfinite": True}
    diff = (so - do).square().sum((-1, -2)) / do.square().sum((-1, -2)).clamp_min(1e-30)
    return {"lse_err": _quantiles(err), "abs_lse_err": _quantiles(err.abs()),
            "out_rrms": float(((so - do).square().sum() / do.square().sum().clamp_min(1e-30)).sqrt()),
            "out_rrms_per_head": _quantiles(diff.sqrt()),
            "mass_bound_p99": 0.25 * _quantiles(err.abs())["p99"]}


class Recorder:
    def __init__(self, path=None, rows=512):
        self.path = path
        self.rows = rows
        self.records = []
        self.lock = threading.Lock()

    def add(self, record):
        with self.lock:
            self.records.append(record)
            if self.path:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record, allow_nan=False) + "\n")


def wrap(kernel_function, dense_function, reasons, recorder: Recorder, evaluation: int):
    """A Spark partition function that also records its error against ``dense_function``."""
    eligible = [i for i, r in enumerate(reasons) if r is None]
    calls = [0]

    def partition(q, k, v, scale):
        result = kernel_function(q, k, v, scale)
        n = q.shape[2]
        rows = torch.linspace(0, n - 1, min(recorder.rows, n), device=q.device).long()
        with torch.no_grad():
            dense = dense_function(q, k, v, scale)
            record = compare(result, dense, rows)
        index = calls[0]
        calls[0] += 1
        record.update({"tokens": n, "evaluation": evaluation, "call": index,
                       "block": eligible[index] if index < len(eligible) else None,
                       "heads": q.shape[1], "dtype": str(q.dtype), "time": time.time()})
        recorder.add(record)
        return result

    partition.basis_stats = getattr(kernel_function, "basis_stats", None)
    return partition


def install(module, recorder: Recorder):
    """Wrap ``module._spark_partitions`` of a loaded Scale-Locked ``krea2_nag`` module."""
    original = module._spark_partitions
    ops = module.ops
    counter = [0]

    def _spark_partitions(options, previous, image_tokens, device, dtype, blocks):
        kernel, reasons = original(options, previous, image_tokens, device, dtype, blocks)
        if kernel is None:
            return kernel, reasons
        head_dim = blocks[0].attn.headdim
        text, _ = ops.lse_kernel(device, dtype, head_dim)
        dense, failures = ops.int8_lse_kernel(device, dtype, head_dim, text_kernel=text)
        if dense is None:
            raise RuntimeError(f"shadow needs the dense INT8 kernel: {failures}")
        counter[0] += 1
        fn = wrap(kernel.function, dense.function, reasons, recorder, counter[0])
        return ops.LSEKernel(kernel.name, fn), reasons

    module._spark_partitions = _spark_partitions
    return original


def install_from_environment():
    """For a research-only custom node: SLRD_SPARK_SHADOW=<jsonl path>."""
    import sys
    path = os.environ.get("SLRD_SPARK_SHADOW")
    if not path:
        return None
    modules = [m for m in list(sys.modules.values())
               if getattr(m, "__name__", "").endswith("krea2_nag") and hasattr(m, "_spark_partitions")]
    if len(modules) != 1:
        raise RuntimeError(f"expected one loaded krea2_nag module, found {len(modules)}")
    recorder = Recorder(path)
    install(modules[0], recorder)
    return recorder


def summarize(path):
    """Aggregate a JSONL record by stage (token count) and block."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("nonfinite"):
                out.setdefault("nonfinite", 0)
                out["nonfinite"] += 1
                continue
            s = out.setdefault(r["tokens"], {"calls": 0, "worst_abs_lse_p99": 0.0, "worst_out_rrms": 0.0,
                                             "mean_out_rrms": 0.0, "blocks": {}})
            s["calls"] += 1
            s["worst_abs_lse_p99"] = max(s["worst_abs_lse_p99"], r["abs_lse_err"]["p99"])
            s["worst_out_rrms"] = max(s["worst_out_rrms"], r["out_rrms"])
            s["mean_out_rrms"] += (r["out_rrms"] - s["mean_out_rrms"]) / s["calls"]
            b = s["blocks"].setdefault(str(r["block"]), [])
            b.append(round(r["out_rrms"], 5))
    return out
