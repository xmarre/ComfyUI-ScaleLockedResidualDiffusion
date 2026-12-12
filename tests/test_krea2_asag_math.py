"""ASAG operators, partitioned attention, schedules and the FP32 sigma window (no ComfyUI)."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("slrd_krea2_asag_math_nag", ROOT / "krea2_nag.py")
nag = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = nag
_spec.loader.exec_module(nag)
ops = nag.ops
asag = nag.asag_config


# ---------------------------------------------------------------------------
# Sigma window
# ---------------------------------------------------------------------------
def test_saved_workflow_boundary_includes_the_evaluated_img2img_sigma():
    # Saved widget values: img2img_start_sigma 0.5000000000000002, nag_sigma_end 0.5000000000000001.
    # The img2img stage evaluates FP32 sigma 0.5 exactly.
    settings = nag.NAGSettings(scale=2.0, tau=3.0, alpha=0.25, sigma_start=1.0, sigma_end=0.5000000000000001)
    evaluated = float(torch.tensor([0.5000000000000002], dtype=torch.float32).item())
    assert evaluated == 0.5
    assert not (0.5000000000000001 <= evaluated)  # the previous FP64 comparison
    assert settings.contains(evaluated)
    assert settings.contains(1.0)
    assert not settings.contains(0.4999999)


def test_window_endpoints_and_narrow_windows():
    full = nag.NAGSettings(sigma_start=1.0, sigma_end=0.0)
    assert full.contains(0.0) and full.contains(1.0) and full.full_window
    narrow = nag.NAGSettings(sigma_start=0.5000001, sigma_end=0.5)
    assert narrow.contains(0.5) and narrow.contains(ops.f32(0.5000001))
    # The next FP32 values outside the window are excluded.
    below = float(torch.nextafter(torch.tensor(0.5), torch.tensor(0.0)))
    above = float(torch.nextafter(torch.tensor(ops.f32(0.5000001)), torch.tensor(1.0)))
    assert not narrow.contains(below) and not narrow.contains(above)
    # A boundary never moves by more than half an FP32 ulp.
    for value in (0.1, 0.25, 0.5000000000000001, 0.7, 0.999999999):
        ulp = math.ulp(ops.f32(value)) * 2 ** 29  # FP32 ulp from the FP64 ulp of the rounded value
        assert abs(ops.f32(value) - value) <= ulp / 2


def test_batched_sigma_values_are_fp32_rows():
    values = ops.sigma_values(torch.tensor([0.5, 0.75], dtype=torch.float64))
    assert values == [0.5, 0.75]


# ---------------------------------------------------------------------------
# Blocks and schedules
# ---------------------------------------------------------------------------
def test_block_selection_parsing():
    assert ops.depth_ranges(28) == {"early": (0, 10), "middle": (10, 19), "late": (19, 28), "all": (0, 28)}
    assert ops.parse_block_spec("all", 3) == (1.0, 1.0, 1.0)
    w = ops.parse_block_spec("early:1.5, 19-27:0.5", 28)
    assert w[:10] == (1.5,) * 10 and w[10:19] == (0.0,) * 9 and w[19:] == (0.5,) * 9
    assert ops.parse_block_spec("1", 3) == (0.0, 1.0, 0.0)
    for bad in ("", "1-0", "x", "1:-1", "1:nan", "a-b", "1,,2"):
        with pytest.raises(ValueError):
            ops.parse_block_spec(bad, 28)
    with pytest.raises(ValueError, match="more than once"):
        ops.parse_block_spec("early,5", 28)
    with pytest.raises(ValueError, match="names block"):
        ops.parse_block_spec("27-28", 28)


def test_sigma_schedules():
    assert ops.sigma_weight("constant", 0.7, 1.0, 0.5) == 1.0
    assert ops.sigma_weight("linear_decay", 1.0, 1.0, 0.5) == 1.0
    assert ops.sigma_weight("linear_decay", 0.5, 1.0, 0.5) == 0.0
    assert ops.sigma_weight("linear_rise", 0.75, 1.0, 0.5) == pytest.approx(0.5)
    assert ops.sigma_weight("smooth_decay", 0.75, 1.0, 0.5) == pytest.approx(0.5)
    assert ops.sigma_weight("smooth_decay", 0.625, 1.0, 0.5) == pytest.approx(0.15625)
    with pytest.raises(ValueError):
        ops.sigma_weight("cosine", 0.5, 1.0, 0.0)


# ---------------------------------------------------------------------------
# Correction operators
# ---------------------------------------------------------------------------
def _pair(seed, shape=(2, 33, 48), scale=1.0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g) * scale, torch.randn(*shape, generator=g) * scale


@pytest.mark.parametrize("norm", ops.NORMALIZATIONS)
@pytest.mark.parametrize("project", [False, True])
def test_zero_correction_is_exact_identity(norm, project):
    base, _ = _pair(0)
    spec = ops.CorrectionSpec(normalization=norm, project=project, orthogonal=0.3, parallel=2.0)
    out = ops.apply_correction(base.clone(), torch.zeros_like(base), spec)
    assert torch.equal(out, base)


@pytest.mark.parametrize("norm,order", [("correction_l1", 1), ("correction_l2", 2)])
@pytest.mark.parametrize("limit", [0.05, 0.5, 3.0])
def test_correction_bound(norm, order, limit):
    base, other = _pair(1)
    correction = (base - other) * 4.0
    spec = ops.CorrectionSpec(normalization=norm, limit=limit)
    out = ops.apply_correction(base.clone(), correction.clone(), spec)
    applied = out - base
    size = torch.linalg.vector_norm(applied, ord=order, dim=-1)
    bound = limit * torch.linalg.vector_norm(base, ord=order, dim=-1)
    assert bool((size <= bound * (1 + 1e-5) + 1e-6).all())
    # Unclipped tokens receive the full correction; clipped ones reach the bound exactly.
    raw = torch.linalg.vector_norm(correction, ord=order, dim=-1)
    clipped = raw > bound
    torch.testing.assert_close(size[clipped], bound[clipped], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(applied[~clipped], correction[~clipped], rtol=1e-6, atol=1e-6)
    # The native vector keeps coefficient one: out - r C == B.
    factor = torch.clamp(bound / raw, max=1.0).unsqueeze(-1)
    torch.testing.assert_close(out - factor * correction, base, rtol=1e-5, atol=1e-5)


def test_zero_and_near_zero_norms():
    base = torch.zeros(1, 4, 8)
    base[0, 1] = 1e-30
    correction = torch.ones(1, 4, 8)
    correction[0, 3] = 0.0
    for norm in ("correction_l1", "correction_l2"):
        out = ops.apply_correction(base.clone(), correction.clone(), ops.CorrectionSpec(normalization=norm))
        assert torch.isfinite(out).all()
        assert torch.equal(out[0, 0], base[0, 0])          # ||B|| == 0: nothing injected
        assert torch.equal(out[0, 3], base[0, 3])          # ||C|| == 0: exact identity
        assert float((out[0, 1] - base[0, 1]).abs().max()) <= 1e-29  # bounded by the tiny native norm
    out = ops.apply_correction(base.clone(), correction.clone(), ops.CorrectionSpec(normalization="legacy_nag"))
    assert torch.isfinite(out).all()


def test_large_finite_values_stay_finite():
    base, other = _pair(2, scale=1e15)
    for norm in ops.NORMALIZATIONS:
        out = ops.apply_correction(base.clone(), (base - other) * 3.0,
                                   ops.CorrectionSpec(normalization=norm, project=True, orthogonal=0.5))
        assert torch.isfinite(out).all(), norm


@pytest.mark.parametrize("phi,tau,alpha", [(2.0, 3.0, 0.25), (8.0, 1.2, 1.0), (0.5, 10.0, 0.6)])
def test_legacy_nag_normalization_is_bitwise_legacy(phi, tau, alpha):
    base, ref = _pair(3)
    legacy = nag.normalized_attention_guidance(base, ref, phi, tau, alpha)
    correction = (base - ref).mul_(phi)
    ours = ops.apply_correction(base.clone(), correction, ops.CorrectionSpec(normalization="legacy_nag",
                                                                             tau=tau, alpha=alpha))
    assert torch.equal(ours, legacy)


def test_identical_reference_is_identity():
    base, _ = _pair(4)
    for norm in ("correction_l1", "correction_l2", "none", "legacy_nag"):
        out = ops.apply_correction(base.clone(), (base - base.clone()).mul_(5.0), ops.CorrectionSpec(normalization=norm))
        assert torch.equal(out, base)


def _projection(base, correction, o, p):
    coef = (correction * base).sum(-1, keepdim=True) / (base * base).sum(-1, keepdim=True)
    parallel = coef * base
    return o * (correction - parallel) + p * parallel, parallel


def test_projection_components():
    base, other = _pair(5)
    base, other = base.double(), other.double()
    correction = base - other
    none = ops.CorrectionSpec(normalization="none", project=True, orthogonal=1.0, parallel=1.0)
    out = ops.apply_correction(base.clone(), correction.clone(), none)
    assert torch.equal(out, base + correction)  # neutral projection is exact
    for o, p in ((1.0, 0.0), (0.0, 1.0), (0.4, 1.7)):
        spec = ops.CorrectionSpec(normalization="none", project=True, orthogonal=o, parallel=p)
        out = ops.apply_correction(base.clone(), correction.clone(), spec)
        expected, _ = _projection(base, correction, o, p)
        torch.testing.assert_close(out - base, expected, rtol=1e-10, atol=1e-10)
        if p == 0.0:
            assert float(((out - base) * base).sum(-1).abs().max()) < 1e-9
        if o == 0.0:
            cos = ((out - base) * base).sum(-1).abs() / (
                torch.linalg.vector_norm(out - base, dim=-1) * torch.linalg.vector_norm(base, dim=-1))
            torch.testing.assert_close(cos, torch.ones_like(cos), rtol=1e-9, atol=1e-9)
    # Projection happens before the bound: the bound applies to the projected correction.
    spec = ops.CorrectionSpec(normalization="correction_l2", limit=0.1, project=True, orthogonal=1.0, parallel=0.0)
    out = ops.apply_correction(base.clone(), (correction * 10).clone(), spec)
    applied = out - base
    assert float((applied * base).sum(-1).abs().max()) < 1e-8
    size = torch.linalg.vector_norm(applied, dim=-1)
    assert bool((size <= 0.1 * torch.linalg.vector_norm(base, dim=-1) * (1 + 1e-9)).all())


def test_projection_with_zero_base_is_finite():
    base = torch.zeros(1, 3, 8)
    out = ops.apply_correction(base.clone(), torch.ones(1, 3, 8),
                               ops.CorrectionSpec(normalization="none", project=True, orthogonal=0.5, parallel=2.0))
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, torch.full_like(out, 0.5))


def test_diagnostics_accumulate_without_changing_results():
    base, other = _pair(6)
    spec = ops.CorrectionSpec(normalization="correction_l1", limit=0.2, project=True, orthogonal=1.0, parallel=0.5)
    plain = ops.apply_correction(base.clone(), (base - other).clone(), spec)
    diag = ops.new_diagnostics(torch.device("cpu"))
    traced = ops.apply_correction(base.clone(), (base - other).clone(), spec, diag)
    assert torch.equal(plain, traced)
    d = dict(zip(ops.DIAG_FIELDS, diag.tolist()))
    # apply_correction counts only the pooled correction population; the caller counts the baseline.
    assert d["correction_tokens"] == 2 * 33 and d["correction_elements"] == base.numel()
    assert d["tokens"] == d["elements"] == d["base_sq"] == 0
    assert 0 < d["clipped"] <= d["correction_tokens"]
    assert d["correction_sq"] == pytest.approx(float((plain - base).double().square().sum()), rel=1e-6)


# ---------------------------------------------------------------------------
# Partitioned attention
# ---------------------------------------------------------------------------
def _dense(q, k, v, bias=None):
    logits = torch.matmul(q.double(), k.double().transpose(-1, -2)) * q.shape[-1] ** -0.5
    if bias is not None:
        logits = logits + bias
    return torch.matmul(torch.softmax(logits, -1), v.double()), torch.logsumexp(logits, -1)


def _kernel():
    kernel, failures = ops.lse_kernel(torch.device("cpu"), torch.float32, 16)
    assert kernel is not None, failures
    return kernel


@pytest.mark.parametrize("text_tokens", [1, 7, 23])
def test_partition_recombination_matches_dense(text_tokens):
    g = torch.Generator().manual_seed(7)
    q = torch.randn(2, 3, 19, 16, generator=g)
    k = torch.randn(2, 3, text_tokens + 19, 16, generator=g)
    v = torch.randn(2, 3, text_tokens + 19, 16, generator=g)
    kernel = _kernel()
    dense, dense_lse = _dense(q, k, v)
    text = ops.attention_lse(kernel, q, k[:, :, :text_tokens], v[:, :, :text_tokens])
    image = ops.attention_lse(kernel, q, k[:, :, text_tokens:], v[:, :, text_tokens:])
    joint, lse = ops.combine_partitions((text, image))
    torch.testing.assert_close(joint.double(), dense, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(lse.double(), dense_lse, rtol=2e-5, atol=2e-5)
    # Joint = (1 - p) I + p T with p the exact text mass.
    p = ops.text_mass(text[1], image[1]).unsqueeze(-1)
    torch.testing.assert_close((image[0] + p * (text[0] - image[0])).double(), dense, rtol=2e-5, atol=2e-5)
    # The math fallback agrees with the fused kernel, including the LSE convention.
    for (o, l), (om, lm) in ((text, ops.attention_lse_math(q, k[:, :, :text_tokens], v[:, :, :text_tokens])),
                             (image, ops.attention_lse_math(q, k[:, :, text_tokens:], v[:, :, text_tokens:]))):
        torch.testing.assert_close(o, om, rtol=2e-5, atol=2e-5)
        torch.testing.assert_close(l, lm, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("gain", [0.25, 1.0, 1.5, 7.0])
def test_text_logit_bias_equals_odds_rebalancing(gain):
    g = torch.Generator().manual_seed(8)
    t = 5
    q = torch.randn(1, 2, 11, 16, generator=g)
    k = torch.randn(1, 2, t + 11, 16, generator=g)
    v = torch.randn(1, 2, t + 11, 16, generator=g)
    bias = torch.zeros(t + 11, dtype=torch.float64)
    bias[:t] = math.log(gain)
    dense, _ = _dense(q, k, v, bias)
    kernel = _kernel()
    text = ops.attention_lse(kernel, q, k[:, :, :t], v[:, :, :t])
    image = ops.attention_lse(kernel, q, k[:, :, t:], v[:, :, t:])
    p_native = ops.text_mass(text[1], image[1])
    p = ops.text_mass(text[1], image[1], math.log(gain))
    torch.testing.assert_close(p.double(), (gain * p_native / (1 - p_native + gain * p_native)).double(),
                               rtol=1e-5, atol=1e-6)
    adjusted = image[0] + p.unsqueeze(-1) * (text[0] - image[0])
    torch.testing.assert_close(adjusted.double(), dense, rtol=2e-5, atol=2e-5)
    if gain == 1.0:
        assert torch.equal(p, p_native)


def test_image_only_contrast_is_text_mass_times_text_minus_image():
    g = torch.Generator().manual_seed(9)
    q = torch.randn(1, 2, 9, 16, generator=g)
    k = torch.randn(1, 2, 13, 16, generator=g)
    v = torch.randn(1, 2, 13, 16, generator=g)
    kernel = _kernel()
    text = ops.attention_lse(kernel, q, k[:, :, :4], v[:, :, :4])
    image = ops.attention_lse(kernel, q, k[:, :, 4:], v[:, :, 4:])
    joint, _ = ops.combine_partitions((text, image))
    dense_image, _ = _dense(q, k[:, :, 4:], v[:, :, 4:])
    p = ops.text_mass(text[1], image[1]).unsqueeze(-1)
    torch.testing.assert_close((joint.double() - dense_image), (p * (text[0] - image[0])).double(),
                               rtol=5e-5, atol=5e-5)
    # Extrapolation A + l (A - I) equals raising the text coefficient to (1 + l) p.
    lam = 0.75
    extrapolated = joint + lam * (joint - image[0])
    torch.testing.assert_close(extrapolated, image[0] + (1 + lam) * p * (text[0] - image[0]), rtol=5e-5, atol=5e-5)


def test_partitioned_attention_rejects_grouped_heads():
    kernel = _kernel()
    q = torch.randn(1, 4, 5, 16)
    k = torch.randn(1, 2, 5, 16)
    with pytest.raises(ValueError, match="expanded"):
        ops.attention_lse(kernel, q, k, k)


def test_explicit_scale_is_honoured():
    g = torch.Generator().manual_seed(10)
    q, k, v = (torch.randn(1, 2, 6, 16, generator=g) for _ in range(3))
    kernel = _kernel()
    out, lse = ops.attention_lse(kernel, q, k, v, scale=0.5)
    logits = torch.matmul(q.double(), k.double().transpose(-1, -2)) * 0.5
    torch.testing.assert_close(lse.double(), torch.logsumexp(logits, -1), rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(out.double(), torch.softmax(logits, -1) @ v.double(), rtol=2e-5, atol=2e-5)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
def test_presets_resolve_to_explicit_values():
    widgets = dict(strength=2.0, reference_mode="image_only", normalization="correction_l2",
                   correction_limit=0.7, nag_tau=3.0, nag_alpha=0.25, text_attention_gain=2.0,
                   execution="auto", projection_enabled=False, orthogonal_retention=1.0,
                   parallel_retention=0.5, concept_strength=0.0, text_residual_enabled=False,
                   text_residual_strength=0.3, text_residual_blocks="all", sigma_schedule="linear_decay",
                   refinement_strength_scale=0.5, block_selection="early", diagnostics=False)
    legacy = asag.build_config("legacy_nag", **widgets)
    assert (legacy.reference_mode, legacy.normalization, legacy.text_attention_gain, legacy.execution,
            legacy.sigma_schedule, legacy.block_selection, legacy.strength, legacy.nag_tau) == \
        ("zero_conditioning", "legacy_nag", 1.0, "backend", "constant", "all", 2.0, 3.0)
    direct = asag.build_config("direct_semantic", **widgets)
    assert (direct.reference_mode, direct.normalization, direct.text_attention_gain, direct.projection_enabled,
            direct.text_residual_strength) == ("image_only", "correction_l1", 1.0, False, 0.0)
    assert direct.sigma_schedule == "linear_decay" and direct.block_selection == "early"
    rebalance = asag.build_config("semantic_rebalance", **widgets)
    assert rebalance.text_attention_gain == 1.5 and rebalance.execution == "partitioned"
    projected = asag.build_config("projected_semantic", **widgets)
    assert projected.projection_enabled and projected.parallel_retention == 0.5
    advanced = asag.build_config("advanced", **widgets)
    assert advanced.text_attention_gain == 2.0 and advanced.normalization == "correction_l2"
    assert advanced.text_residual_strength == 0.0  # text_residual_enabled is off


def test_configuration_validation_and_identity():
    with pytest.raises(asag.ASAGUnsupported):
        asag.ASAGConfig(reference_mode="provided_conditioning")
    with pytest.raises(asag.ASAGUnsupported):
        asag.ASAGConfig(concept_strength=1.0)
    with pytest.raises(asag.ASAGUnsupported):
        asag.ASAGConfig(text_attention_gain=0.0)
    with pytest.raises(asag.ASAGUnsupported):
        asag.ASAGConfig(block_selection="1-0")
    assert asag.ASAGConfig(strength=0.0).identity
    assert not asag.ASAGConfig(strength=0.0, text_attention_gain=1.2).identity
    assert not asag.ASAGConfig(strength=0.0, text_residual_strength=0.1).identity
    assert asag.ASAGConfig(normalization="legacy_nag", nag_alpha=0.0, strength=3.0).identity
    settings = nag.NAGSettings(asag=asag.ASAGConfig(strength=0.0))
    assert settings.identity
    assert "ASAG" in nag.NAGSettings(asag=asag.ASAGConfig()).describe()
    legacy = nag.NAGSettings(scale=2.0, tau=3.0, alpha=0.25)
    assert legacy.describe() == ("scale(phi)=2 (positive coefficient 3) tau=3 alpha=0.25 stage_scope=all "
                                 "sigma_window=[0, 1]")


def test_nvtx_ranges_are_opt_in_stage_scoped_and_exception_safe(monkeypatch):
    from contextlib import contextmanager

    events = []

    @contextmanager
    def fake_range(label):
        events.append(("enter", label))
        try:
            yield
        finally:
            events.append(("exit", label))

    monkeypatch.setattr(torch.cuda.nvtx, "range", fake_range)
    cuda = torch.device("cuda")
    monkeypatch.setattr(nag, "_NVTX_STAGE", "")
    with nag.profile_range("final", cuda, "test"):
        pass
    monkeypatch.setattr(nag, "_NVTX_STAGE", "final")
    with nag.profile_range("planner", cuda, "test"):
        pass
    with nag.profile_range("final", torch.device("cpu"), "test"):
        pass
    assert events == []
    with pytest.raises(RuntimeError, match="intentional"):
        with nag.profile_range("final", cuda, "outer"):
            with nag.profile_range("final", cuda, "inner"):
                raise RuntimeError("intentional")
    assert events == [
        ("enter", "SLRD/final/outer"), ("enter", "SLRD/final/inner"),
        ("exit", "SLRD/final/inner"), ("exit", "SLRD/final/outer"),
    ]
    monkeypatch.setattr(nag, "_NVTX_STAGE", "all")
    with nag.profile_range("planner", cuda, "test"):
        pass
    assert events[-2:] == [("enter", "SLRD/planner/test"), ("exit", "SLRD/planner/test")]


def test_projection_description_preserves_dispatch_precision():
    value = math.nextafter(1., 0.)
    config = asag.ASAGConfig(projection_enabled=True, expansive_retention=value)
    assert f"expansive={value!r}" in config.describe()
    assert not config.correction_spec.projection_identity
    assert asag.ASAGConfig(projection_enabled=True).correction_spec.projection_identity



@pytest.mark.parametrize("startup", ["off", "bound", "full", "unrecognized"])
def test_fusion_policy_is_per_config(monkeypatch, startup):
    monkeypatch.setattr(ops, "FUSION", startup)
    inherited = asag.ASAGConfig()
    expected = startup if startup in ("bound", "full") else "off"
    assert inherited.correction_spec.effective_fusion == expected
    for policy, route in (("auto", "full"), ("full", "full"), ("bound", "bound"), ("eager", "off")):
        cfg = asag.build_config("advanced", fusion_policy=policy)
        assert cfg.correction_spec.effective_fusion == route
        assert asag.with_window(cfg, strength=1.5).correction_spec.effective_fusion == route
        assert f"fusion_policy={policy}" in cfg.describe()
    assert inherited.correction_spec.effective_fusion == expected
    assert ops.FUSION == startup
    with pytest.raises(ValueError, match="fusion_policy"):
        asag.ASAGConfig(fusion_policy="invalid")
    with pytest.raises(ValueError, match="fusion_policy"):
        ops.CorrectionSpec(fusion_policy="invalid")


def test_explicit_eager_never_calls_fusion_backend(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(ops, "FUSION", "full")
    calls = []

    def backend(base, spec):
        calls.append(spec.fusion_policy)
        return SimpleNamespace(try_bound=lambda *args: None)

    monkeypatch.setattr(ops, "fusion_backend", backend)
    base = torch.ones(1, 2, 8)
    correction = torch.full_like(base, 0.1)
    expected = ops.apply_correction(base, correction.clone(), ops.CorrectionSpec(fusion_policy="eager"))
    for policy in ("bound", "auto", "full", "inherit"):
        result = ops.apply_correction(base, correction.clone(), ops.CorrectionSpec(fusion_policy=policy))
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
    assert calls == ["bound", "auto", "full", "inherit"]
    assert ops.FUSION == "full"
