"""CPU tests of the shadow harness with stand-in kernels (no Spark arithmetic is tested here)."""
import json
from types import SimpleNamespace as NS

import torch

import spark_shadow as shadow


def exact(q, k, v, scale):
    s = (q.float() @ k.float().transpose(-1, -2)) * scale
    return (s.softmax(-1) @ v.float()).to(q.dtype), s.logsumexp(-1)


def truncated(keep):
    """A crude sparse stand-in: drop the trailing keys."""
    def fn(q, k, v, scale):
        n = int(k.shape[2] * keep)
        return exact(q, k[:, :, :n], v[:, :, :n], scale)
    return fn


def data(n=300, h=3, d=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(1, h, n, d, generator=g) for _ in range(3)]


def test_identical_kernels_report_zero():
    q, k, v = data()
    rows = torch.arange(0, 300, 7)
    r = shadow.compare(exact(q, k, v, 0.25), exact(q, k, v, 0.25), rows)
    assert r["abs_lse_err"]["max"] == 0 and r["out_rrms"] == 0


def test_dropped_mass_is_negative_lse_error():
    q, k, v = data()
    rows = torch.arange(300)
    r = shadow.compare(truncated(0.5)(q, k, v, 0.25), exact(q, k, v, 0.25), rows)
    # Removing keys can only lower the normalizer.
    assert r["lse_err"]["max"] < 0 and r["out_rrms"] > 0
    assert r["mass_bound_p99"] == 0.25 * r["abs_lse_err"]["p99"]


def test_wrap_passes_result_through_and_indexes_blocks(tmp_path):
    q, k, v = data()
    rec = shadow.Recorder(str(tmp_path / "s.jsonl"), rows=64)
    reasons = ("dense block", None, None, "dense block", None)
    spark = truncated(0.8)
    fn = shadow.wrap(spark, exact, reasons, rec, evaluation=3)
    outs = [fn(q, k, v, 0.25) for _ in range(4)]
    for o in outs:
        ref = spark(q, k, v, 0.25)
        assert torch.equal(o[0], ref[0]) and torch.equal(o[1], ref[1])
    assert [r["block"] for r in rec.records] == [1, 2, 4, None]
    lines = (tmp_path / "s.jsonl").read_text().splitlines()
    assert len(lines) == 4 and json.loads(lines[0])["evaluation"] == 3
    summary = shadow.summarize(tmp_path / "s.jsonl")
    assert summary[300]["calls"] == 4


def test_install_wraps_module_function():
    calls = []

    def original(options, previous, image_tokens, device, dtype, blocks):
        calls.append(image_tokens)
        return ops.LSEKernel("spark", truncated(0.5)), (None, None)

    class LSEKernel:
        def __init__(self, name, function):
            self.name, self.function = name, function

    ops = NS(LSEKernel=LSEKernel, lse_kernel=lambda *a: (LSEKernel("exact", exact), ()),
             int8_lse_kernel=lambda *a, **kw: (LSEKernel("int8", exact), ()))
    module = NS(_spark_partitions=original, ops=ops)
    rec = shadow.Recorder(rows=16)
    shadow.install(module, rec)
    blocks = [NS(attn=NS(headdim=16))] * 2
    kernel, reasons = module._spark_partitions({}, None, 300, "cpu", torch.float32, blocks)
    q, k, v = data()
    kernel.function(q, k, v, 0.25)
    assert calls == [300] and rec.records[0]["block"] == 0 and rec.records[0]["out_rrms"] > 0
