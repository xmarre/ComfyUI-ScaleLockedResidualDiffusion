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
