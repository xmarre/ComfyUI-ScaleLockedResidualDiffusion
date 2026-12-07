"""NAG equations, normalization axes and parameter contract (no ComfyUI needed)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("slrd_krea2_nag_math_test", ROOT / "krea2_nag.py")
nag = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = nag
_spec.loader.exec_module(nag)


def reference(z_pos, z_neg, phi, tau, alpha):
    """The published NAG equations, written out without any rearrangement."""
    z_pos, z_neg = z_pos.double(), z_neg.double()
    guided = z_pos + phi * (z_pos - z_neg)
    eps = torch.finfo(torch.float32).eps
    ratio = guided.abs().sum(-1, keepdim=True).clamp_min(eps) / z_pos.abs().sum(-1, keepdim=True).clamp_min(eps)
    normalized = guided * torch.minimum(ratio, torch.full_like(ratio, tau)) / ratio
    return alpha * normalized + (1 - alpha) * z_pos


def official_nag(z_positive, z_negative, scale, tau, alpha):
    """Official NAG ``nag()`` helper; its ``scale`` is the positive coefficient."""
    z_guidance = z_positive * scale - z_negative * (scale - 1)
    norm_positive = torch.norm(z_positive, p=1, dim=-1, keepdim=True).expand(*z_positive.shape)
    norm_guidance = torch.norm(z_guidance, p=1, dim=-1, keepdim=True).expand(*z_guidance.shape)
    s = norm_guidance / norm_positive
    z_guidance = z_guidance * torch.minimum(s, s.new_full((1,), tau)) / s
    return z_guidance * alpha + z_positive * (1 - alpha)


@pytest.mark.parametrize("phi,tau,alpha", [(3.0, 2.5, 0.25), (1.0, 2.5, 0.25), (5.0, 1.0, 1.0),
                                           (30.0, 10.0, 0.5), (0.5, 1.5, 0.75)])
def test_matches_equations_and_official_convention(phi, tau, alpha):
    g = torch.Generator().manual_seed(0)
    pos = torch.randn(2, 37, 64, generator=g, dtype=torch.float64)
    neg = torch.randn(2, 37, 64, generator=g, dtype=torch.float64)
    ours = nag.normalized_attention_guidance(pos, neg, phi, tau, alpha)
    assert ours.dtype == torch.float64
    # FP32 arithmetic inside; compare at FP32 accuracy.
    torch.testing.assert_close(ours, reference(pos, neg, phi, tau, alpha), rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(ours, official_nag(pos, neg, phi + 1.0, tau, alpha), rtol=2e-6, atol=2e-6)


def test_tau_bounds_the_per_token_l1_ratio_and_axes_are_per_token():
    g = torch.Generator().manual_seed(1)
    pos = torch.randn(3, 50, 48, generator=g)
    neg = torch.randn(3, 50, 48, generator=g)
    phi, tau = 8.0, 1.7
    guided = nag.normalized_attention_guidance(pos, neg, phi, tau, alpha=1.0)
    ratio = guided.abs().sum(-1) / pos.abs().sum(-1)
    assert float(ratio.max()) <= tau * (1 + 1e-5)
    # Changing one token/batch row changes no other row.
    neg2 = neg.clone()
    neg2[1, 7] += 100.0
    other = nag.normalized_attention_guidance(pos, neg2, phi, tau, alpha=1.0)
    changed = (other != guided).any(-1)
    assert changed[1, 7] and int(changed.sum()) == 1


def test_identities_and_degenerate_norms():
    g = torch.Generator().manual_seed(2)
    pos = torch.randn(1, 9, 16, generator=g)
    neg = torch.randn(1, 9, 16, generator=g)
    assert torch.equal(nag.normalized_attention_guidance(pos, neg, 0.0, 1.0, 0.7), pos)
    assert torch.equal(nag.normalized_attention_guidance(pos, neg, 4.0, 2.5, 0.0), pos)
    assert torch.equal(nag.normalized_attention_guidance(pos, pos, 4.0, 2.5, 0.5), pos)
    zeros = torch.zeros(1, 4, 16)
    out = nag.normalized_attention_guidance(zeros, zeros, 3.0, 2.5, 0.25)
    assert torch.equal(out, zeros)
    # Zero positive norm: the guided term is bounded, never inf/nan.
    out = nag.normalized_attention_guidance(zeros, torch.ones(1, 4, 16), 3.0, 2.5, 1.0)
    assert torch.isfinite(out).all() and float(out.abs().sum(-1).max()) <= 2.5 * 16 * torch.finfo(torch.float32).eps * 1.01
    tiny = torch.full((1, 2, 16), 1e-30)
    assert torch.isfinite(nag.normalized_attention_guidance(tiny, -tiny, 3.0, 2.5, 0.25)).all()


def test_nonfinite_rows_stay_local_and_are_not_masked():
    pos = torch.randn(2, 6, 8)
    neg = torch.randn(2, 6, 8)
    neg[0, 2, 3] = float("nan")
    pos[1, 4, 0] = float("inf")
    out = nag.normalized_attention_guidance(pos, neg, 3.0, 2.5, 0.25)
    bad = ~torch.isfinite(out).all(-1)
    assert bad[0, 2] and bad[1, 4] and int(bad.sum()) == 2


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_low_precision_inputs_use_fp32_arithmetic(dtype):
    g = torch.Generator().manual_seed(3)
    pos = (torch.randn(2, 33, 128, generator=g) * 4).to(dtype)
    neg = (torch.randn(2, 33, 128, generator=g) * 4).to(dtype)
    out = nag.normalized_attention_guidance(pos, neg, 3.0, 2.5, 0.25)
    assert out.dtype == dtype and out.shape == pos.shape
    expected = reference(pos.float(), neg.float(), 3.0, 2.5, 0.25).to(dtype)
    # FP32 arithmetic and one final rounding to the activation dtype.
    torch.testing.assert_close(out, expected)


def test_chunking_is_exact(monkeypatch):
    g = torch.Generator().manual_seed(4)
    pos = torch.randn(2, 41, 24, generator=g)
    neg = torch.randn(2, 41, 24, generator=g)
    whole = nag.normalized_attention_guidance(pos, neg, 3.0, 2.5, 0.25)
    monkeypatch.setattr(nag, "_CHUNK_ELEMENTS", 2 * 24 * 5)
    chunked = nag.normalized_attention_guidance(pos, neg, 3.0, 2.5, 0.25)
    assert torch.equal(whole, chunked)
    out = torch.full_like(pos, float("nan"))
    assert nag.normalized_attention_guidance(pos, neg, 3.0, 2.5, 0.25, out=out) is out
    assert torch.equal(out, whole)


def test_settings_contract():
    s = nag.NAGSettings()
    assert (s.scale, s.tau, s.alpha, s.stage_scope, s.sigma_start, s.sigma_end) == (3.0, 2.5, 0.25, "all", 1.0, 0.0)
    assert s.full_window and not s.identity
    assert nag.NAGSettings(scale=0.0).identity and nag.NAGSettings(alpha=0.0).identity
    for bad in (dict(scale=-0.1), dict(tau=0.99), dict(alpha=1.01), dict(scale=float("nan")),
                dict(stage_scope="highres"), dict(sigma_start=0.4, sigma_end=0.4),
                dict(sigma_start=0.3, sigma_end=0.5), dict(sigma_start=1.2), dict(scale=True)):
        with pytest.raises(ValueError):
            nag.NAGSettings(**bad)
    w = nag.NAGSettings(sigma_start=0.8, sigma_end=0.2)
    assert not w.full_window and w.contains(0.8) and w.contains(0.2) and not w.contains(0.81)
    assert nag.NAGSettings(stage_scope="planner_only").stage_enabled("planner")
    assert not nag.NAGSettings(stage_scope="planner_only").stage_enabled("highres")
    assert nag.NAGSettings(stage_scope="refinement_only").stage_enabled("highres")
    assert not nag.NAGSettings(stage_scope="refinement_only").stage_enabled("planner")
    with pytest.raises(ValueError):
        s.stage_enabled("standalone")
    with pytest.raises(Exception):
        s.scale = 1.0  # frozen


def test_auxiliary_scope_and_generated_image_slice():
    from types import SimpleNamespace
    owner = nag.Krea2NAG(nag.NAGSettings(), torch.zeros(1, 7, 32),
                        SimpleNamespace(blocks=[None, None]), "planner")
    main = owner.stats
    main.forwards = main.active_forwards = 1
    main.guided_attention_calls = 2
    call = nag._Call(owner, 3, 15, 7)
    options = {"img_slice": [3, 25], "optimized_attention_override": nag._AttentionOverride(call, None)}
    assert owner.image_slice(options, 25, 15) == (3, 18)
    assert owner.image_slice({"img_slice": [3, 18]}, 18, 15) == (3, 18)
    with pytest.raises(RuntimeError, match="generated-image token slice"):
        owner.image_slice(options, 25, 22)
    with owner.auxiliary_scope():
        assert owner.stats is not main
        owner.stats.forwards = owner.stats.active_forwards = 1
        owner.stats.guided_attention_calls = 2
        with owner.auxiliary_scope():
            assert owner.stats.forwards == 0
        assert owner.stats.active_forwards == 1
    assert owner.stats is main and main.active_forwards == 1
    with pytest.raises(RuntimeError, match="interrupt"):
        with owner.auxiliary_scope():
            raise RuntimeError("interrupt")
    assert owner.stats is main
    owner.verify()


@pytest.mark.parametrize("scope, expected", [
    ("all", {"planner", "highres", "native", "intermediate", "final"}),
    ("planner_only", {"planner"}),
    ("refinement_only", {"highres", "intermediate", "final"}),
    ("intermediate_only", {"intermediate"}),
    ("planner_and_intermediate", {"planner", "intermediate"}),
    ("final_only", {"final"}),
])
def test_resolution_role_scope_membership(scope, expected):
    settings = nag.NAGSettings(stage_scope=scope)
    assert {stage for stage in nag.STAGES if settings.stage_enabled(stage)} == expected
    assert nag.scoped_stages(settings, ()) == ()
    roles = ("planner", "intermediate", "final")
    assert nag.scoped_stages(settings, roles) == tuple(r for r in roles if r in expected)
