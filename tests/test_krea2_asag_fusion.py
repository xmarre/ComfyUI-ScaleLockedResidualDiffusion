"""Interpreter coverage of the launchers with CPU equivalents of libdevice math.

Set TRITON_INTERPRET=0 on an NVIDIA host to exercise compiled kernels instead.
"""
import math
import os
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("triton")
import krea2_asag_triton as fused
import krea2_guidance_ops as ops
import krea2_semantic as semantic

CPU = os.getenv("TRITON_INTERPRET") == "1"
DEVICE = "cpu" if CPU else "cuda"


@pytest.fixture(autouse=True)
def math_functions(monkeypatch):
    if CPU:
        # The interpreter cannot call CUDA libdevice externs. Keep every
        # other operation, including exponent extraction and strides, intact.
        for name in ("exp", "log", "expm1", "log1p"):
            def unary(x, fn=getattr(np, name)):
                return fused.tl.tensor(type(x.handle)(fn(x.handle.data), x.handle.dtype), x.type)
            monkeypatch.setattr(fused.libdevice, name, unary)


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("width", [37, 6144, 8192])
def test_bound_extremes(order, width):
    gen = torch.Generator(device=DEVICE).manual_seed(7)
    base, c = torch.randn((2, 12, width), device=DEVICE, generator=gen)
    base[0].zero_()
    c[1].zero_()
    base[2:4] *= 2.**110
    c[2:4] *= 2.**115
    base[4:6] *= 2.**-145
    c[4:6] *= 2.**-142
    base[6] *= 2.**-60
    c[6] *= 2.**75
    base[7].fill_(2.**-149)
    c[7].fill_(2.**-148)
    base[8].fill_(2.**-56)
    c[8].fill_(2.**56)
    base[9].fill_(2.**116)
    c[9].fill_(-2.**125)
    for limit in (0.01, 1., 10.):
        with np.errstate(over="ignore", under="ignore"):
            actual = fused.bound(base, c, order, limit)
        spec = ops.CorrectionSpec(f"correction_l{order}", limit)
        eager = ops.apply_correction(base, c.clone(), spec)
        bn, cn = (t.double().norm(p=order, dim=-1, keepdim=True) for t in (base, c))
        # The public bound factor itself is FP32, even when subnormal.
        factor = torch.where(cn > 0, (limit * bn / cn).clamp_max(1), 1.).float()
        ref = base + factor * c
        assert torch.equal(actual[0], base[0]) and torch.equal(actual[1], base[1])
        for expected in (ref, eager):
            error = (actual.double() - expected.double()).abs()
            budget = base.double().abs() + (c.double() * factor).abs()
            assert (error <= 5e-6 * budget + 2.**-149).all(), (order, width, limit, error.max())


@pytest.mark.parametrize("mode,count", [(0, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3)])
@pytest.mark.parametrize("policy", ["coupled", "preserve_text_mass"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_span(mode, count, policy, dtype):
    gen = torch.Generator(device=DEVICE).manual_seed(44)
    b, h, t, d = 2, 3, 5, 16

    def draw(*shape):
        return torch.randn(*shape, generator=gen, device=DEVICE)

    def partition():
        return (draw(b, t + 7, h, d).to(dtype).transpose(1, 2)[:, :, 3:t+3],
                draw(b, t + 7, h).transpose(1, 2)[:, :, 3:t+3])

    img, li = partition()
    _, lr = partition()
    entries = [(*partition(), gain) for gain in
               ((-20., 0., 1.2) if mode == 2 else (0., -0.5, 1.2))[:count]]
    if mode == 1:
        for _, l, _ in entries[1:]:
            l.copy_(entries[0][1] - l.abs() - 1.)
    lr[..., 0] = entries[0][1][..., 0] + 1.e-6
    offset = math.log(.35)
    target = torch.full((b, t + 4, h*d), -123., device=DEVICE)
    out = target[:, 2:t+2]
    fused.launch(img, li, lr, entries, out, mode, policy == "coupled", offset, 1.25, 2.1, 2, .5)
    assert (target[:, :2] == -123).all() and (target[:, -2:] == -123).all()
    if mode == 2:
        text, lt = semantic.selective_logsumexp(entries, policy=policy)[:2]
    elif mode == 1:
        text, lt, _ = semantic.selective_partition(*entries[0][:2], entries[1:], policy)
    else:
        text, lt = entries[0][:2]
    mass = ops.text_mass(lt, li, offset).unsqueeze(-1)
    diff = ops.text_mass_difference(lt, lr, li, offset).unsqueeze(-1)
    direction = text.float() - img.float()
    base = torch.addcmul(img.float(), mass, direction).transpose(1, 2).flatten(2)
    raw = ((direction * diff) * 1.25 * 2.1).transpose(1, 2).flatten(2)
    ref = ops.apply_correction(base, raw, ops.CorrectionSpec("correction_l2", .5))
    torch.testing.assert_close(out, ref, rtol=5e-6, atol=3e-6)


def test_reference_selection(monkeypatch):
    monkeypatch.setattr(ops, "FUSION", "full")
    assert ops.fusion_backend(torch.zeros(5), ops.CorrectionSpec()) is None
    assert fused.try_bound(torch.zeros(32, 32).T, torch.ones(32, 32), 1, 1.) is None


@pytest.mark.parametrize("stable", [False, True])
@pytest.mark.parametrize("fail_after_first", [False, True])
@pytest.mark.parametrize("explicit_policy", [False, True])
def test_partitioned_runtime_spans(monkeypatch, stable, fail_after_first, explicit_policy):
    """Real attention partitions, partial spans, unchanged propagation and retry."""
    from contextlib import nullcontext
    from types import SimpleNamespace as NS
    import krea2_nag as nag

    p, i, r = 5, 11, 3
    h, d = 2, 16
    g = torch.Generator(device=DEVICE).manual_seed(778)
    q, k, v = torch.randn(3, 1, h, p+i+r, d, device=DEVICE, generator=g)
    kernel = ops.LSEKernel("math", ops.attention_lse_math)
    owner = NS(stage_role="final", asag=NS(
        diagnostics=False, anchored_fast_path="arithmetic_only",
        fast_path_references=("global",), shared_direction_requested=True),
        plan=NS(text_reference=True, independent_budget=False,
                operator=lambda kind: NS(competition=1.5)),
        _spec=ops.CorrectionSpec("correction_l1", .3),
        _token=NS(overlap_regions=(), mode="selective_log_odds", diagnostics=False,
                  mass_policy="preserve_text_mass", partition_queries=lambda *args: 4,
                  selective_route="logsumexp" if stable else "auto"),
        token_complement=lambda *args: torch.arange(2, p, device=DEVICE))
    call = nag._Call(owner, p, i, r, streams=(("global", p+i, r),), kernel=kernel)
    override = nag._AttentionOverride(call, None)
    parts = tuple((torch.tensor([j], device=DEVICE), gain, (j,)) for j, gain in enumerate((.5, -.2)))
    monkeypatch.setattr(nag.ops, "token_step", lambda _: 2)

    def run(flag):
        if explicit_policy:
            from dataclasses import replace
            # Opposing startup defaults make accidental global dispatch visible.
            monkeypatch.setattr(nag.ops, "FUSION", "full" if flag == "off" else "off")
            owner._spec = replace(owner._spec, fusion_policy="eager" if flag == "off" else "full")
        else:
            monkeypatch.setattr(nag.ops, "FUSION", flag)
        owner.stats = nag.NAGStats()
        return override._asag_partitioned(None, q, k, v, h, {}, {}, 0,
            NS(kind="math", rectangular=False), 2., 0., -.6, parts), owner.stats

    expected, ref = run("off")
    if CPU:
        monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    def attempt(*args):
        return False if fail_after_first and owner.stats.fused_spans else fused.try_span(*args)
    monkeypatch.setattr(nag.ops, "fusion_backend", lambda *args: NS(try_span=attempt, try_bound=lambda *a: None))
    actual, stats = run("full")
    assert stats.fused_spans == (1 if fail_after_first else 3)
    assert stats.fused_queries == (4 if fail_after_first else i)
    assert stats.token_query_spans == ref.token_query_spans == 3
    assert stats.token_kernel_calls == ref.token_kernel_calls == 6
    assert stats.partition_attention_calls == ref.partition_attention_calls
    assert stats.reference_propagations == ref.reference_propagations == 1
    assert torch.equal(actual[:, :p], expected[:, :p])
    assert torch.equal(actual[:, -r:], expected[:, -r:])
    torch.testing.assert_close(actual, expected, rtol=5e-6, atol=3e-6)


@pytest.mark.parametrize("fallback", [False, True])
def test_spark_basis_forecast_witness(fallback):
    from types import SimpleNamespace as NS
    import krea2_nag as nag

    counters = dict(version=1, requested="batched", batched=5, fallback=4)

    def partition(*args):
        counters["fallback" if fallback else "batched"] += 1
        return ops.attention_lse_math(*args)

    partition.basis_stats = counters.copy
    stats = nag.NAGStats(spark_partition_realized=[None], spark_partition_plan=("spark",))
    owner = NS(stage_role="final", stats=stats, _spec=ops.CorrectionSpec(),
               plan=NS(independent_budget=False),
               asag=NS(diagnostics=False, anchored_fast_path="off", shared_direction_requested=False))
    kernel = ops.LSEKernel("math", ops.attention_lse_math)
    call = nag._Call(owner, 2, 64, 0, kernel=kernel, spark_image_kernel=ops.LSEKernel("spark", partition),
                     execution="partitioned_spark", spark_ineligible=(None,))
    override = nag._AttentionOverride(call, None)
    x = torch.zeros(1, 2, 66, 16, dtype=torch.float16, device=DEVICE)
    out = override._asag_partitioned(None, x, x, x, 2, {}, {}, 0, NS(kind="math", rectangular=False),
                                     0., 0., 0.)
    assert out.shape == (1, 66, 32)
    _, plan, expected, actual, realized = nag.Krea2NAG.spark_partition_witness(owner)
    assert expected == actual == 1
    # A basis solver fallback is provenance, not a route change.
    assert realized == plan
    assert stats.spark_batched_solves == int(not fallback)
    assert stats.spark_basis_fallbacks == int(fallback)


@pytest.mark.parametrize("mode", [1, 2])
@pytest.mark.parametrize("coupled", [False, True])
def test_full_row_against_fp64_key_bias(mode, coupled):
    # All 6144 features participate in one correction budget. Build the
    # oracle from logits over individual keys, without partition arithmetic.
    gen = torch.Generator(device=DEVICE).manual_seed(765)
    b, h, t, d = 1, 48, 3, 128
    logits = torch.randn(b, h, t, 14, generator=gen, device=DEVICE, dtype=torch.float64)
    values = torch.randn(b, h, 14, d, generator=gen, device=DEVICE, dtype=torch.float64)

    def attention(start, end):
        a = logits[..., start:end]
        return a.softmax(-1) @ values[:, :, start:end], a.logsumexp(-1)

    image, li = attention(0, 5)
    _, lr = attention(11, 14)
    low = -.4 if mode == 1 else -18.
    entries = [(*attention(5 if mode == 1 else 9, 11), 0.),
               (*attention(5, 7), low), (*attention(7, 9), 1.2)]
    out = torch.empty(b, t, h*d, device=DEVICE)
    offset = math.log(.35)
    fused.launch(image.float(), li.float(), lr.float(), [(x.float(), l.float(), g) for x, l, g in entries],
                 out, mode, coupled, offset, 1.5, 2.1, 2, .15)
    txt = logits[..., 5:11]
    biased = txt + txt.new_tensor([low, low, 1.2, 1.2, 0., 0.])
    direction = biased.softmax(-1) @ values[:, :, 5:11] - image
    p = ((biased if coupled else txt).logsumexp(-1) - li + offset).sigmoid()
    q = (lr - li + offset).sigmoid()
    base = (image + p[..., None] * direction).transpose(1, 2).flatten(2)
    raw = (3.15 * (p-q)[..., None] * direction).transpose(1, 2).flatten(2)
    factor = (.15 * base.norm(dim=-1) / raw.norm(dim=-1)).clamp_max(1)
    oracle = base + raw * factor[..., None]
    torch.testing.assert_close(out.double(), oracle, rtol=5e-6, atol=3e-6)


def test_fusion_backend_rejection_logged_once(monkeypatch, caplog):
    import logging

    monkeypatch.setattr(ops, "FUSION", "full")
    ops._fusion_backend_rejection.cache_clear()
    with caplog.at_level(logging.INFO):
        for _ in range(2):
            assert ops.fusion_backend(torch.zeros(5), ops.CorrectionSpec()) is None
    assert caplog.text.count("requires NVIDIA CUDA") == 1
    ops._fusion_backend_rejection.cache_clear()


def test_span_layout_rejection_reports_partition(caplog):
    import logging

    image = torch.zeros(1, 2, 5, 16)
    li = torch.zeros(1, 2, 5)
    text = torch.zeros(1, 2, 16, 5).transpose(-1, -2)
    out = torch.empty(1, 5, 32)
    fused._dispatch_note.cache_clear()
    with caplog.at_level(logging.INFO):
        for _ in range(2):
            assert not fused.try_span(image, li, li, text, li, None, (), out,
                                      0, 5, False, "preserve_text_mass", 0., 1., 1.,
                                      ops.CorrectionSpec("correction_l2", 1.))
    assert caplog.text.count("full span ineligible: text[0]") == 1
    assert "stride=" in caplog.text
    fused._dispatch_note.cache_clear()


@pytest.mark.parametrize("eligible", [True, False])
def test_spark_shadow_records_realized_blocks_only(eligible, monkeypatch, tmp_path):
    import json
    from types import SimpleNamespace as NS
    import krea2_nag as nag

    shift = .01

    def partition(q, k, v, scale):
        out, lse = ops.attention_lse_math(q, k, v, scale)
        return out * 1.5, lse + shift

    def run(path):
        monkeypatch.setattr(nag, "_SHADOW", path)
        stats = nag.NAGStats(spark_partition_realized=[None], spark_partition_plan=("spark",),
                             spark_partition_evaluations=3)
        owner = NS(stage_role="intermediate", stats=stats, _spec=ops.CorrectionSpec(),
                   plan=NS(independent_budget=False),
                   asag=NS(diagnostics=False, anchored_fast_path="off", shared_direction_requested=False))
        call = nag._Call(owner, 2, 64, 0, kernel=ops.LSEKernel("math", ops.attention_lse_math),
                         spark_image_kernel=ops.LSEKernel("spark", partition), execution="partitioned_spark",
                         spark_ineligible=(None if eligible else "dense block",))
        gen = torch.Generator(device=DEVICE).manual_seed(5)
        x = torch.randn(1, 2, 66, 16, generator=gen, device=DEVICE).half()
        return nag._AttentionOverride(call, None)._asag_partitioned(
            None, x, x, x, 2, {}, {}, 0, NS(kind="math", rectangular=False), 0., 0., 0.)

    path = tmp_path / "shadow.jsonl"
    control = run("")
    assert torch.equal(run(str(path)), control)  # the Spark result is used unchanged
    if not eligible:
        assert not path.exists()
        return
    (record,) = [json.loads(line) for line in path.read_text().splitlines()]
    assert (record["stage"], record["tokens"], record["evaluation"], record["block"]) == ("intermediate", 64, 3, 0)
    assert (record["spark"], record["dense"], record["heads"]) == ("spark", "math", 2)
    assert record["lse_err"]["min"] == pytest.approx(shift, abs=1e-6)
    assert record["lse_err"]["max"] == pytest.approx(shift, abs=1e-6)
    assert record["mass_bound_p99"] == pytest.approx(shift / 4, abs=1e-6)
    assert record["out_rrms"] == pytest.approx(.5, rel=1e-3)
