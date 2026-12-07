"""ASAG operator plans, kernel qualification, routes, decomposition and projection (no ComfyUI)."""
from __future__ import annotations

from contextvars import copy_context
import importlib.util
from pathlib import Path
import sys
import types

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("slrd_krea2_asag_operators_nag", ROOT / "krea2_nag.py")
nag = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = nag
_spec.loader.exec_module(nag)
ops = nag.ops
asag = nag.asag_config


# ---------------------------------------------------------------------------
# LSE kernel qualification
# ---------------------------------------------------------------------------
def _qkv(b=1, h=2, lq=5, lk=7, d=16, dtype=torch.float32):
    g = torch.Generator().manual_seed(3)
    return (torch.randn(b, h, lq, d, generator=g).to(dtype), torch.randn(b, h, lk, d, generator=g).to(dtype),
            torch.randn(b, h, lk, d, generator=g).to(dtype))


def test_lse_contract_rejects_shape_device_and_dtype_violations():
    q, k, v = _qkv()
    out, lse = ops.attention_lse_math(q, k, v)
    assert ops.check_lse_result(out, lse, q, k, v) is None
    # Broadcastable or padded LSE shapes are rejected (not just broadcast-compatible ones).
    assert "LSE shape" in ops.check_lse_result(out, lse[:, :, :1], q, k, v)
    assert "LSE shape" in ops.check_lse_result(out, lse.unsqueeze(-1), q, k, v)
    assert "LSE shape" in ops.check_lse_result(out, torch.cat((lse, lse[:, :, :1]), 2), q, k, v)
    assert "output shape" in ops.check_lse_result(out[:, :, :4], lse, q, k, v)
    assert "output dtype" in ops.check_lse_result(out.double(), lse, q, k, v)
    assert "LSE dtype" in ops.check_lse_result(out, lse.half(), q, k, v)
    meta = types.SimpleNamespace(shape=out.shape, device=torch.device("meta"), dtype=out.dtype)
    assert ops.check_lse_result(out, lse.to("meta"), q, k, v) is not None
    del meta


@pytest.mark.parametrize("bad", ["nan_out", "inf_lse", "nan_lse", "wrong_lse", "short_lse", "raises"])
def test_self_check_rejects_nonfinite_and_wrong_kernels(bad):
    def kernel(q, k, v, scale):
        out, lse = ops.attention_lse_math(q, k, v, scale)
        if bad == "nan_out":
            out = out.clone()
            out[..., 0, 0] = float("nan")
        elif bad == "inf_lse":
            lse = lse.clone()
            lse[..., 0] = float("inf")
        elif bad == "nan_lse":
            lse = torch.full_like(lse, float("nan"))
        elif bad == "wrong_lse":
            lse = lse / 2.0  # base-2 convention
        elif bad == "short_lse":
            lse = lse[..., :1]
        else:
            raise RuntimeError("unsupported")
        return out, lse

    problem = ops._self_check(ops.LSEKernel("fake", kernel), torch.device("cpu"), torch.float32, 16)
    assert problem is not None


def test_self_check_accepts_the_exact_definition_including_head_dim_128_and_strided_views():
    exact = ops.LSEKernel("math", lambda q, k, v, s: ops.attention_lse_math(q, k, v, s))
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        for head_dim in (16, 128):
            assert ops._self_check(exact, torch.device("cpu"), dtype, head_dim) is None, (dtype, head_dim)
    cases = list(ops._probe_cases(torch.device("cpu"), torch.float32, 128))
    assert any(not q.is_contiguous() for q, _, _ in cases)
    assert any(q.shape[2] != k.shape[2] for q, k, _ in cases)


def test_attention_lse_checks_the_contract_on_every_call():
    q, k, v = _qkv()
    calls = []

    def flaky(q, k, v, scale):
        calls.append(1)
        out, lse = ops.attention_lse_math(q, k, v, scale)
        return (out, lse) if len(calls) == 1 else (out, lse[..., :1])

    kernel = ops.LSEKernel("flaky", flaky)
    ops.attention_lse(kernel, q, k, v)
    with pytest.raises(RuntimeError, match="broke its contract"):
        ops.attention_lse(kernel, q, k, v)


def test_unsupported_dtypes_are_not_qualified():
    kernel, failures = ops.lse_kernel(torch.device("cpu"), torch.float64, 16)
    assert kernel is None and any("unsupported dtype" in f for f in failures)


# ---------------------------------------------------------------------------
# Sigma windows and composed coefficients
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("schedule", ops.SIGMA_SCHEDULES)
def test_one_point_windows_have_unit_weight_for_every_schedule(schedule):
    assert ops.sigma_weight(schedule, 0.5, 0.5, 0.5) == 1.0
    # FP64 edges that round to the same FP32 value form a one-point window.
    cfg = asag.ASAGConfig(sigma_schedule=schedule)
    settings = nag.NAGSettings(sigma_start=0.5000000000000001, sigma_end=0.5, asag=cfg)
    assert settings.contains(0.5) and settings.schedule_weight(0.5) == 1.0
    assert settings.constant_operator


def test_rise_schedules_are_zero_only_at_the_high_noise_edge_of_a_real_window():
    assert ops.sigma_weight("linear_rise", 1.0, 1.0, 0.5) == 0.0
    assert ops.sigma_weight("linear_rise", 0.5, 1.0, 0.5) == 1.0


def test_block_multipliers_are_bounded_and_composed_coefficients_validated():
    with pytest.raises(ValueError, match="multiplier"):
        ops.parse_block_spec("0:1e39", 3)
    with pytest.raises(ValueError):
        ops.parse_block_spec("0:inf", 3)
    cfg = asag.ASAGConfig(strength=30.0, block_selection="1:10", refinement_strength_scale=4.0)
    cfg.plan(3, "planner")  # 300 <= 1000
    with pytest.raises(asag.ASAGUnsupported, match="block 1"):
        cfg.plan(3, "highres")  # 30 x 10 x 4 = 1200
    # Decomposition weights scale text-reference contrasts only: an image_only
    # global contrast is validated at its applied coefficient strength x block x stage.
    concept = torch.zeros(1, 2, 8)
    zero_weights = asag.ASAGConfig(strength=30.0, reference_mode="image_only", concept=concept,
                                   concept_strength=1.0, content_strength=0.0, competition_strength=0.0,
                                   block_selection="1:10", refinement_strength_scale=4.0)
    zero_weights.plan(3, "planner")
    with pytest.raises(asag.ASAGUnsupported, match=r"^strength 30 x block 1 multiplier 10 x stage multiplier 4 "
                                                   r"exceeds"):
        zero_weights.plan(3, "highres")  # applied global coefficient 1200
    weighted = asag.ASAGConfig(strength=30.0, reference_mode="image_only", concept=concept,
                               concept_strength=1.0, content_strength=4.0, block_selection="1:10")
    weighted.plan(3, "planner")  # global 30 x 10 = 300, concept 1 x 10 x 4 = 40
    text_weighted = asag.ASAGConfig(strength=30.0, reference_mode="zero_conditioning", content_strength=4.0,
                                    block_selection="1:10")
    with pytest.raises(asag.ASAGUnsupported, match="x decomposition weight 4 exceeds"):
        text_weighted.plan(3, "planner")  # text reference: 30 x 10 x 4 = 1200
    gain = asag.ASAGConfig(strength=0.0, text_attention_gain=20.0, block_selection="2:10", execution="partitioned",
                           refinement_strength_scale=2.0)
    gain.plan(3, "planner")  # |log 20| x 10 = 29.96
    with pytest.raises(asag.ASAGUnsupported, match="log-odds"):
        gain.plan(3, "highres")
    residual = asag.ASAGConfig(strength=0.0, text_residual_strength=1.0, text_residual_blocks="0:10",
                               refinement_strength_scale=2.0)
    residual.plan(3, "planner")
    with pytest.raises(asag.ASAGUnsupported, match="text_residual_blocks block 0"):
        residual.plan(3, "highres")


@pytest.mark.parametrize("name,value", [
    ("correction_limit", 1e39), ("correction_limit", 1e-39), ("correction_limit", 0.0),
    ("strength", 1e39), ("concept_strength", 31.0), ("text_attention_gain", 1e-39),
    ("text_attention_gain", 21.0), ("nag_tau", 1e39), ("nag_alpha", 1.5), ("orthogonal_retention", 1e39),
    ("expansive_retention", -1.0), ("content_strength", 1e39), ("text_residual_strength", 2.0),
    ("refinement_strength_scale", 1e39),
])
def test_runtime_scalar_ranges_reject_fp32_unsafe_values(name, value):
    with pytest.raises(asag.ASAGUnsupported, match=name + r" .* outside the supported range"):
        asag.ASAGConfig(**{name: value})


def test_linked_widget_values_are_validated_like_widgets():
    # A linked (non-widget) input bypasses the node's widget bounds; build_config must still reject it.
    with pytest.raises(asag.ASAGUnsupported, match="correction_limit"):
        asag.build_config("direct_semantic", correction_limit=1e39)
    with pytest.raises(asag.ASAGUnsupported, match="strength"):
        asag.build_config("advanced", strength=float("inf"))
    for name, (lo, hi) in asag.RANGES.items():
        for value in (lo, hi):  # both range ends are accepted
            asag.ASAGConfig(reference_mode="zero_conditioning", concept=torch.zeros(1, 2, 8), **{name: value})


@pytest.mark.parametrize("normalization", ["correction_l1", "correction_l2"])
def test_zero_baseline_correction_is_finite_at_the_largest_limit(normalization):
    base = torch.zeros(1, 3, 8)
    base[0, 1] = torch.randn(8)
    correction = torch.full((1, 3, 8), 1e30)
    spec = ops.CorrectionSpec(normalization=normalization, limit=asag.RANGES["correction_limit"][1])
    out = ops.apply_correction(base.clone(), correction, spec)
    assert torch.isfinite(out).all()
    # Rows with a zero baseline receive nothing; the bound caps the others.
    assert torch.equal(out[0, 0], base[0, 0]) and torch.equal(out[0, 2], base[0, 2])
    assert torch.isfinite(out[0, 1]).all()


def test_partitions_are_required_only_by_active_consumers():
    concept = torch.zeros(1, 2, 8)
    # image_only global + concept whose content/competition are both 0: the concept contrast is
    # annihilated and image_only has no reference text, so nothing consumes partition statistics.
    dormant = asag.ASAGConfig(reference_mode="image_only", concept_strength=1.0, concept=concept,
                              content_strength=0.0, competition_strength=0.0)
    assert not dormant.concept_contrast and not dormant.decomposition_active and not dormant.needs_partitions
    plan = dormant.plan(3, "planner")
    assert not plan.needs_partitions and not plan.needs_concept and plan.changes_image_rows
    asag.ASAGConfig(reference_mode="image_only", concept_strength=1.0, concept=concept, content_strength=0.0,
                    competition_strength=0.0, execution="backend")  # accepted
    # Residual-only: no image rows change, no partitions.
    residual = asag.ASAGConfig(strength=0.0, text_residual_strength=0.3, execution="partitioned")
    plan = residual.plan(3, "planner")
    assert not plan.needs_partitions and not plan.changes_image_rows
    # Decomposition on blocks masked to 0 consumes nothing.
    masked = asag.ASAGConfig(reference_mode="zero_conditioning", content_strength=0.5, block_selection="all:0",
                             text_residual_strength=0.2)
    assert masked.needs_partitions and not masked.plan(3, "planner").needs_partitions
    # Genuinely active decomposition and partitioned rebalancing still require partitions.
    active = asag.ASAGConfig(reference_mode="zero_conditioning", content_strength=0.5)
    assert active.decomposition_active and active.plan(3, "planner").needs_partitions
    with pytest.raises(asag.ASAGUnsupported, match="partition statistics"):
        asag.ASAGConfig(reference_mode="zero_conditioning", content_strength=0.5, execution="backend")
    gain = asag.ASAGConfig(text_attention_gain=1.5)
    assert gain.plan(3, "planner").needs_partitions
    key_bias = asag.ASAGConfig(text_attention_gain=1.5, execution="backend_key_bias")
    assert not key_bias.plan(3, "planner").needs_partitions


def _execution_owner(cfg, stage="planner"):
    return types.SimpleNamespace(asag=cfg, plan=cfg.plan(3, stage),
                                 inner=types.SimpleNamespace(blocks=[types.SimpleNamespace(
                                     attn=types.SimpleNamespace(headdim=16))]))


def test_dormant_features_neither_qualify_kernels_nor_substitute_backends(monkeypatch):
    calls = []
    monkeypatch.setattr(ops, "lse_kernel", lambda *a: calls.append(a) or (None, ("unavailable",)))
    kitchen = nag._route("kitchen", "block", "kitchen_int8")
    dense = nag._route("pytorch", "global", "pytorch")
    dev, dt = torch.device("cpu"), torch.float32
    # Residual-only with explicit partitioned execution: no kernel, backend route kept.
    residual = asag.ASAGConfig(strength=0.0, text_residual_strength=0.3, execution="partitioned")
    assert nag._resolve_execution(_execution_owner(residual), (dense,) * 3, dev, dt) == ("backend", None, None)
    # image_only + annihilated concept decomposition on a quantized route: backend, no qualification.
    dormant = asag.ASAGConfig(concept_strength=1.0, concept=torch.zeros(1, 2, 8), content_strength=0.0,
                              competition_strength=0.0)
    assert nag._resolve_execution(_execution_owner(dormant), (kitchen,) * 3, dev, dt) == ("backend", None, None)
    assert calls == []
    # An active consumer qualifies a kernel, and its absence is an error.
    active = asag.ASAGConfig(reference_mode="zero_conditioning", content_strength=0.5)
    with pytest.raises(nag.Krea2NAGUnsupported, match="partitioned execution is unavailable"):
        nag._resolve_execution(_execution_owner(active), (kitchen,) * 3, dev, dt)
    assert len(calls) == 1


def _report(**sums):
    acc = ops.new_diagnostics(torch.device("cpu"))
    for name, value in sums.items():
        acc[ops.DIAG[name]] = value
    return nag.Krea2NAG.describe_diagnostics(None, types.SimpleNamespace(diagnostics=acc))


def _field(report, name):
    return float(report.split(name + "=")[1].split()[0])


def test_diagnostics_average_each_metric_over_its_own_population():
    # 100 guided elements; 25 rebalanced and measured, 40 corrected, 10 decomposed, 60 with known native.
    report = _report(tokens=10, elements=100, base_sq=400.0, rebalanced_elements=25, native_sq=100.0,
                     rebalance_sq=25.0, correction_tokens=4, correction_elements=40, correction_sq=40.0,
                     factor_sum=4.0, decomposed_samples=10, content_sq=90.0, competition_sq=40.0,
                     global_elements=30, raw_sq=120.0, reference_sq=270.0, concept_elements=10, concept_sq=160.0,
                     total_elements=60, total_sq=240.0, mass_samples=5, text_mass_native=1.0,
                     text_mass_adjusted=2.0)
    assert _field(report, "baseline_rms") == pytest.approx(2.0)
    assert _field(report, "native_attention_rms") == pytest.approx(2.0)       # sqrt(100 / 25), not / 100
    assert _field(report, "rebalance_displacement_rms") == pytest.approx(1.0)
    assert _field(report, "pooled_correction_rms") == pytest.approx(1.0)      # sqrt(40 / 40)
    assert _field(report, "mean_bound_factor") == pytest.approx(1.0)
    assert _field(report, "content_rms") == pytest.approx(3.0)                # sqrt(90 / 10)
    assert _field(report, "competition_rms") == pytest.approx(2.0)
    assert _field(report, "global_raw_contrast_rms") == pytest.approx(2.0)    # sqrt(120 / 30)
    assert _field(report, "global_reference_rms") == pytest.approx(3.0)
    assert _field(report, "concept_raw_contrast_rms") == pytest.approx(4.0)   # sqrt(160 / 10)
    assert _field(report, "total_displacement_rms") == pytest.approx(2.0)     # sqrt(240 / 60)
    assert _field(report, "text_mass_native") == pytest.approx(0.2)
    assert "unmeasured" not in report


def test_key_bias_diagnostics_report_unmeasured_quantities_instead_of_estimates():
    # Rebalance-only key-bias block: no correction, no native baseline, no text mass.
    report = _report(tokens=4, elements=32, base_sq=32.0, unmeasured_native_elements=32)
    assert _field(report, "baseline_rms") == pytest.approx(1.0)
    for absent in ("native_attention_rms", "text_mass_native", "rebalance_displacement_rms",
                   "total_displacement_rms", "pooled_correction_rms"):
        assert absent not in report, report
    assert "unmeasured(backend_key_bias)=native_attention,text_mass" in report and "unmeasured_fraction=1" in report
    # Correction-only rows of the same run keep a measured total displacement over their own population.
    mixed = _report(tokens=8, elements=64, base_sq=64.0, unmeasured_native_elements=32, correction_tokens=4,
                    correction_elements=32, correction_sq=8.0, factor_sum=4.0, total_elements=32, total_sq=8.0)
    assert _field(mixed, "total_displacement_rms") == pytest.approx(0.5)
    assert "unmeasured_fraction=0.5" in mixed


# ---------------------------------------------------------------------------
# Effective operator plans
# ---------------------------------------------------------------------------
def test_effective_identity_plans():
    assert asag.ASAGConfig(block_selection="all:0").plan(4, "planner").identity
    scaled = asag.ASAGConfig(refinement_strength_scale=0.0)
    assert not scaled.plan(4, "planner").identity and scaled.plan(4, "highres").identity
    # legacy_nag with alpha 0 corrects nothing, but rebalancing and residuals still act.
    dead = asag.ASAGConfig(reference_mode="zero_conditioning", normalization="legacy_nag", nag_alpha=0.0)
    assert dead.identity and dead.plan(4, "planner").identity
    odds = asag.ASAGConfig(reference_mode="zero_conditioning", normalization="legacy_nag", nag_alpha=0.0,
                           text_attention_gain=1.5)
    plan = odds.plan(4, "planner")
    assert not plan.identity and not any(plan.global_contrast) and all(plan.rebalance)
    assert not plan.needs_global_text  # no zero-reference stream is appended
    both_zero = asag.ASAGConfig(projection_enabled=True, orthogonal_retention=0.0, parallel_retention=0.0)
    assert both_zero.identity
    residual_only = asag.ASAGConfig(strength=0.0, text_residual_strength=0.3, text_residual_blocks="2")
    plan = residual_only.plan(4, "planner")
    assert not plan.identity and plan.residual == (0.0, 0.0, 0.3, 0.0) and not plan.needs_partitions
    # Zero contrast strengths alone are not an identity (documented examples).
    assert asag.ASAGConfig(strength=0.0, text_residual_strength=0.0).identity
    rebalance_only = asag.ASAGConfig(strength=0.0, text_attention_gain=1.5, execution="partitioned")
    assert not rebalance_only.identity and not rebalance_only.plan(4, "planner").identity
    masked_residual = asag.ASAGConfig(block_selection="all:0", text_residual_strength=0.3)
    assert not masked_residual.plan(4, "planner").identity
    concept_masked = asag.ASAGConfig(strength=0.0, concept_strength=1.0, concept=torch.zeros(1, 2, 8),
                                     block_selection="1")
    plan = concept_masked.plan(3, "planner")
    assert plan.concept_contrast == (False, True, False) and plan.needs_concept


def test_reference_streams_follow_the_planned_blocks():
    zero = asag.ASAGConfig(reference_mode="zero_conditioning", strength=1.0, block_selection="1")
    plan = zero.plan(3, "planner")
    assert plan.needs_global_text and plan.global_contrast == (False, True, False)
    # Rebalancing follows the block mask: a fully masked operator is an identity.
    masked = asag.ASAGConfig(reference_mode="zero_conditioning", strength=1.0, block_selection="all:0",
                             text_attention_gain=1.5, execution="partitioned")
    assert masked.plan(3, "planner").identity
    # Residual-only operators append no reference stream.
    residual = asag.ASAGConfig(reference_mode="zero_conditioning", strength=0.0, text_residual_strength=0.2)
    assert not residual.plan(3, "planner").needs_global_text


# ---------------------------------------------------------------------------
# Content / competition decomposition
# ---------------------------------------------------------------------------
def _decomposition_inputs(dtype=torch.float64):
    g = torch.Generator().manual_seed(9)
    shape = (2, 3, 5, 4)
    image, text, ref_text = (torch.randn(*shape, generator=g, dtype=dtype) for _ in range(3))
    mass = torch.rand(2, 3, 5, 1, generator=g, dtype=dtype)
    ref_mass = torch.rand(2, 3, 5, 1, generator=g, dtype=dtype)
    return image, text, mass, ref_text, ref_mass


def test_decomposition_is_exact_and_weights_each_part():
    image, text, mass, ref_text, ref_mass = _decomposition_inputs()
    a_pos = image + mass * (text - image)
    a_ref = image + ref_mass * (ref_text - image)
    m = (mass + ref_mass) / 2
    content = m * (text - ref_text)
    competition = (mass - ref_mass) * ((text + ref_text) / 2 - image)
    torch.testing.assert_close(content + competition, a_pos - a_ref, rtol=0, atol=1e-12)
    full = ops.decomposed_contrast(image, text, mass, ref_text, ref_mass, 1.0, 1.0)
    torch.testing.assert_close(full, a_pos - a_ref, rtol=0, atol=1e-12)
    torch.testing.assert_close(ops.decomposed_contrast(image, text, mass, ref_text, ref_mass, 1.0, 0.0),
                               content, rtol=0, atol=1e-12)
    torch.testing.assert_close(ops.decomposed_contrast(image, text, mass, ref_text, ref_mass, 0.0, 1.0),
                               competition, rtol=0, atol=1e-12)
    torch.testing.assert_close(ops.decomposed_contrast(image, text, mass, ref_text, ref_mass, 2.5, 0.5),
                               2.5 * content + 0.5 * competition, rtol=0, atol=1e-12)
    # An explicit mass difference replaces mass - ref_mass in the competition part only.
    for weights in ((1.0, 1.0), (0.0, 1.0), (2.5, 0.5)):
        assert torch.equal(ops.decomposed_contrast(image, text, mass, ref_text, ref_mass, *weights,
                                                   mass_difference=mass - ref_mass),
                           ops.decomposed_contrast(image, text, mass, ref_text, ref_mass, *weights))
    torch.testing.assert_close(
        ops.decomposed_contrast(image, text, mass, ref_text, ref_mass, 0.0, 1.0,
                                mass_difference=2 * (mass - ref_mass)), 2 * competition, rtol=0, atol=1e-12)
    # Inputs are not modified.
    again = _decomposition_inputs()
    for a, b in zip((image, text, mass, ref_text, ref_mass), again):
        assert torch.equal(a, b)


def test_decomposition_diagnostics_accumulate_both_parts():
    image, text, mass, ref_text, ref_mass = _decomposition_inputs(torch.float32)
    diag = ops.new_diagnostics(torch.device("cpu"))
    ops.decomposed_contrast(image, text, mass, ref_text, ref_mass, 1.0, 1.0, diag)
    content = (mass + ref_mass) / 2 * (text - ref_text)
    competition = (mass - ref_mass) * ((text + ref_text) / 2 - image)
    d = dict(zip(ops.DIAG_FIELDS, diag.tolist()))
    assert d["content_sq"] == pytest.approx(float(content.double().square().sum()), rel=1e-5)
    assert d["competition_sq"] == pytest.approx(float(competition.double().square().sum()), rel=1e-5)
    assert d["content_competition"] == pytest.approx(float((content * competition).double().sum()), rel=1e-4,
                                                     abs=1e-6)


def test_decomposition_configuration_rules():
    with pytest.raises(asag.ASAGUnsupported, match="image_only has no reference text"):
        asag.ASAGConfig(reference_mode="image_only", content_strength=0.0)
    with pytest.raises(asag.ASAGUnsupported, match="partition statistics"):
        asag.ASAGConfig(reference_mode="zero_conditioning", content_strength=0.0, execution="backend")
    cfg = asag.ASAGConfig(reference_mode="zero_conditioning", content_strength=0.0, competition_strength=1.0)
    assert cfg.needs_partitions and cfg.plan(2, "planner").needs_partitions
    off = asag.ASAGConfig(reference_mode="zero_conditioning", content_strength=0.0, competition_strength=0.0)
    assert off.identity
    mixed = asag.ASAGConfig(reference_mode="image_only", concept_strength=1.0, concept=torch.zeros(1, 2, 8),
                            content_strength=0.0, competition_strength=0.0)
    assert mixed.global_contrast and not mixed.concept_contrast  # image_only is not decomposed


# ---------------------------------------------------------------------------
# One-sided projection
# ---------------------------------------------------------------------------
def _projection_inputs():
    g = torch.Generator().manual_seed(5)
    base = torch.randn(4, 9, 32, generator=g)
    correction = torch.randn(4, 9, 32, generator=g)
    # Make the parallel coefficient of both signs present.
    correction[:, ::2] += 2.0 * base[:, ::2]
    correction[:, 1::2] -= 2.0 * base[:, 1::2]
    return base, correction


def test_one_sided_projection_scales_each_sign_separately():
    base, correction = _projection_inputs()
    spec = ops.CorrectionSpec(normalization="none", project=True, orthogonal=0.7, parallel=0.9,
                              expansive=1.5, contractive=0.25)
    out = ops.apply_correction(base, correction.clone(), spec)
    b, c = base.double(), correction.double()
    k = (c * b).sum(-1, keepdim=True) / (b * b).sum(-1, keepdim=True)
    parallel = k * b
    s = torch.where(k > 0, torch.tensor(0.9 * 1.5, dtype=torch.float64), torch.tensor(0.9 * 0.25, dtype=torch.float64))
    expected = b + 0.7 * (c - parallel) + s * parallel
    assert bool((k > 0).any()) and bool((k < 0).any())
    torch.testing.assert_close(out.double(), expected, rtol=1e-5, atol=1e-5)


def test_symmetric_projection_settings_are_numerically_unchanged():
    base, correction = _projection_inputs()
    for o, p in ((1.0, 0.3), (0.5, 1.0), (0.2, 2.0)):
        spec = ops.CorrectionSpec(normalization="correction_l2", limit=0.6, project=True, orthogonal=o, parallel=p)
        assert not spec.one_sided
        out = ops.apply_correction(base, correction.clone(), spec)
        # The Phase 1 arithmetic: o * C + (p - o) * P, then the bound.
        c = correction.clone()
        coef = ops._parallel_coefficient(c, base)
        parallel = base * coef
        if o != 1.0:
            c.mul_(o)
        if p != o:
            c.add_(parallel, alpha=p - o)
        reference = ops.apply_correction(base, c, ops.CorrectionSpec(normalization="correction_l2", limit=0.6))
        assert torch.equal(out, reference), (o, p)
    neutral = ops.CorrectionSpec(normalization="correction_l1", project=True)
    plain = ops.CorrectionSpec(normalization="correction_l1")
    assert neutral.projection_identity
    assert torch.equal(ops.apply_correction(base, correction.clone(), neutral),
                       ops.apply_correction(base, correction.clone(), plain))


def test_projection_retentions_that_annihilate_the_correction():
    assert ops.CorrectionSpec(project=True, orthogonal=0.0, parallel=0.0).annihilates
    assert ops.CorrectionSpec(project=True, orthogonal=0.0, expansive=0.0, contractive=0.0).annihilates
    assert not ops.CorrectionSpec(project=True, orthogonal=0.0, expansive=0.0, contractive=0.5).annihilates


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
def _inner(*methods):
    blocks = []
    for method in methods:
        pref = None if method is None else types.SimpleNamespace(function=lambda *a, **k: None, method=method)
        blocks.append(types.SimpleNamespace(attn=types.SimpleNamespace(comfy_attention=pref)))
    return types.SimpleNamespace(blocks=blocks)


def test_block_routes_follow_wrap_attn_precedence():
    fallback = nag._route("global attention_pytorch", "global", "pytorch")
    routes = nag.block_routes(_inner(None, "comfy_kitchen_int8", "comfy_kitchen_sol"), None, fallback)
    assert [r.kind for r in routes] == ["pytorch", "kitchen_int8", "kitchen_sol"]
    assert routes[0].exact_dense and routes[0].rectangular and not routes[0].order_sensitive
    assert routes[1].rectangular and routes[1].order_sensitive and routes[1].key_bias
    assert not routes[2].rectangular and routes[2].sparse
    label = nag.describe_routes(routes)
    assert label.startswith("mixed:") and "blocks 0" in label and "blocks 2" in label
    # An override replaces every per-block preference.
    sol = types.SimpleNamespace(_sol_krea2_owner=object())
    overridden = nag.block_routes(_inner(None, "comfy_kitchen_int8"), sol, fallback)
    assert {r.kind for r in overridden} == {"sol_krea2"}
    unknown = nag.block_routes(_inner("future_method"), None, fallback)[0]
    assert unknown.kind == "unknown" and not unknown.rectangular and unknown.order_sensitive


def test_core_sparse_override_and_patcher_callbacks_are_rejected():
    def override(func, *args, **kwargs):
        return func(*args, **kwargs)

    override.__module__ = "comfy_extras.nodes_sparse_attention"
    assert nag.is_core_sparse_override(override)
    with pytest.raises(nag.Krea2NAGUnsupported, match="BlockSparseAttention"):
        nag._check_transformer_options({"transformer_options": {"optimized_attention_override": override}})
    patcher = types.SimpleNamespace(callbacks={"on_prepare_state": {"block_sparse_attention": [object()]}})
    with pytest.raises(nag.Krea2NAGUnsupported, match="every sampling step"):
        nag._check_transformer_options({}, None, patcher)
    with pytest.raises(nag.Krea2NAGUnsupported, match="BlockSparseAttention"):
        nag.check_runtime_composition(patcher, {})
    multigpu = types.SimpleNamespace(callbacks={}, get_additional_models_with_key=lambda key: [object()])
    with pytest.raises(nag.Krea2NAGUnsupported, match="multi-GPU"):
        nag._check_transformer_options({}, None, multigpu)
    clean = types.SimpleNamespace(callbacks={"on_prepare_state": {}}, get_additional_models_with_key=lambda k: [])
    nag._check_transformer_options({}, None, clean)


def test_sol_plan_restrictions_are_known_before_sampling():
    sol_routes = (nag._route("Sol-Krea2 sparse override", "override", "sol_krea2"),) * 3
    direct = asag.ASAGConfig(reference_mode="image_only")
    with pytest.raises(nag.Krea2NAGUnsupported, match="image_only"):
        nag._check_sol_plan(direct, direct.plan(3, "planner"), sol_routes, ())
    zero = asag.ASAGConfig(reference_mode="zero_conditioning")
    plan = zero.plan(3, "planner")
    with pytest.raises(nag.Krea2NAGUnsupported, match="snapshotted length"):
        nag._check_sol_plan(zero, plan, sol_routes, (("global", None),))
    nag._check_sol_plan(zero, plan, sol_routes, (("global", torch.zeros(1, 3, 8)),))
    # A plan whose blocks do not correct (all:0) does not need the reference.
    masked = asag.ASAGConfig(reference_mode="image_only", block_selection="all:0", text_residual_strength=0.2)
    nag._check_sol_plan(masked, masked.plan(3, "planner"), sol_routes, ())
    with pytest.raises(nag.Krea2NAGUnsupported, match="partitioned"):
        part = asag.ASAGConfig(reference_mode="zero_conditioning", execution="partitioned")
        nag._check_asag_routes(part, (part.plan(3, "planner"),), sol_routes, ())
    # A residual-only plan consumes no partitions: explicit partitioned is not an obstacle.
    residual = asag.ASAGConfig(strength=0.0, text_residual_strength=0.2, execution="partitioned")
    nag._check_asag_routes(residual, (residual.plan(3, "planner"),), sol_routes, ())


def test_key_bias_execution_needs_a_key_bias_route_on_rebalanced_blocks():
    cfg = asag.ASAGConfig(strength=0.0, text_attention_gain=1.5, execution="backend_key_bias", block_selection="1")
    assert not cfg.needs_partitions
    plan = cfg.plan(2, "planner")
    kitchen = nag._route("kitchen", "per_block", "kitchen_int8")
    pytorch = nag._route("pytorch", "global", "pytorch")
    nag._check_asag_routes(cfg, (plan,), (pytorch, kitchen), ())  # block 0 is not rebalanced
    with pytest.raises(nag.Krea2NAGUnsupported, match="key bias"):
        nag._check_asag_routes(cfg, (plan,), (kitchen, pytorch), ())


# ---------------------------------------------------------------------------
# Invocation-local witnesses
# ---------------------------------------------------------------------------
def _owner():
    inner = types.SimpleNamespace(blocks=[object(), object()])
    return nag.Krea2NAG(nag.NAGSettings(scale=1.0), torch.zeros(1, 2, 8), inner, "native")


def test_run_scopes_are_nested_restored_and_context_local():
    owner = _owner()
    base = owner.stats
    with owner.run_scope() as outer:
        assert owner.stats is outer
        owner.stats.forwards += 1
        with owner.run_scope() as inner:
            owner.stats.forwards += 5
            assert owner.stats is inner
        assert owner.stats is outer and outer.forwards == 1 and inner.forwards == 5
    assert owner.stats is base and base.forwards == 0
    with pytest.raises(KeyboardInterrupt):
        with owner.run_scope():
            raise KeyboardInterrupt
    assert owner.stats is base
    # A separate context (another sampling call or thread) does not see this scope.
    with owner.run_scope() as mine:
        seen = copy_context().run(lambda: owner.stats)
        assert seen is mine  # copied context inherits
        fresh = types.SimpleNamespace()

        def other():
            with owner.run_scope() as theirs:
                theirs.forwards += 3
                fresh.stats = theirs
            return owner.stats

        restored = copy_context().run(other)
        assert restored is mine and mine.forwards == 0 and fresh.stats.forwards == 3


def test_a_run_nested_in_an_auxiliary_scope_has_its_own_witnesses(monkeypatch):
    owner = _owner()
    monkeypatch.setattr(owner.__class__, "verify", lambda self: None)
    base = owner.stats
    with owner.auxiliary_scope():
        auxiliary = owner.stats
        assert auxiliary is not base
        auxiliary.forwards += 2
        with owner.run_scope() as run:
            assert owner.stats is run  # innermost scope wins
            owner.stats.forwards += 7
            with owner.auxiliary_scope():
                nested_auxiliary = owner.stats
                assert nested_auxiliary not in (run, auxiliary)
                nested_auxiliary.forwards += 1
            assert owner.stats is run
        assert owner.stats is auxiliary and auxiliary.forwards == 2 and run.forwards == 7
    assert owner.stats is base and base.forwards == 0
    with pytest.raises(RuntimeError):
        with owner.auxiliary_scope():
            with owner.run_scope():
                raise RuntimeError
    assert owner.stats is base


def test_mode_explorer_rejection_of_sol_before_mode_explorer_is_raised_before_sampling(monkeypatch):
    module = types.ModuleType("fake_pkg.mode_explorer.runtime")
    module.NAG_COMPOSITION_API = nag.MODE_EXPLORER_NAG_API
    order = {"sol_first": True}

    def attention_feature(*args, **kwargs):
        return None

    attention_feature.__module__ = module.__name__
    module.attention_feature = attention_feature
    module.supports_nag_composition = lambda options, registered: True

    def verified_sol(options, registered):
        if order["sol_first"]:
            raise RuntimeError("Apply ModeExplorer before Sol-Krea2 so auxiliary passes can use an isolated "
                               "attention scope.")
        return None

    module.verified_sol = verified_sol
    monkeypatch.setitem(sys.modules, module.__name__, module)
    options = {"transformer_options": {"patches": {"attn1_output_patch": [attention_feature]}}}
    with pytest.raises(nag.Krea2NAGUnsupported, match="Apply ModeExplorer before Sol-Krea2"):
        nag._check_transformer_options(options)
    order["sol_first"] = False
    nag._check_transformer_options(options)


def test_runtime_composition_revalidates_the_installation_and_its_companions(monkeypatch):
    module = types.ModuleType("fake_runtime_pkg.mode_explorer.runtime")
    module.NAG_COMPOSITION_API = nag.MODE_EXPLORER_NAG_API

    def attention_feature(*args, **kwargs):
        return None

    attention_feature.__module__ = module.__name__
    module.attention_feature = attention_feature
    module.supports_nag_composition = lambda options, registered: True
    monkeypatch.setitem(sys.modules, module.__name__, module)
    owner = _owner()

    def options(**patches):
        patches.setdefault("post_input", [owner.post_input])
        return {"transformer_options": {nag.OPTIONS_KEY: owner, "patches": patches}}

    # The installation itself, with and without the verified ModeExplorer feature hook.
    nag.check_runtime_composition(None, options(), owner)
    nag.check_runtime_composition(None, options(attn1_output_patch=[attention_feature]), owner)
    rejected = {
        "attn1_patch": options(attn1_patch=[lambda *a: a]),
        "extra attn1_output_patch": options(attn1_output_patch=[attention_feature, lambda *a: a]),
        "extra post_input": options(post_input=[owner.post_input, lambda data: data]),
        "duplicated post_input": options(post_input=[owner.post_input, owner.post_input]),
        "missing post_input": options(post_input=[]),
        "replaced owner": {"transformer_options": {nag.OPTIONS_KEY: _owner(),
                                                   "patches": {"post_input": [owner.post_input]}}},
        "patches_replace": dict(options(), **{}),
    }
    rejected["patches_replace"]["transformer_options"]["patches_replace"] = {"dit": {("double_block", 0): 1}}
    for label, runtime_options in rejected.items():
        with pytest.raises(nag.Krea2NAGUnsupported):
            nag.check_runtime_composition(None, runtime_options, owner)
    # Without an owner (Scale-Locked sampler path) only the post-install attention checks apply.
    nag.check_runtime_composition(None, options(attn1_patch=[lambda *a: a]))


@pytest.mark.parametrize("weights", [(0.0, 1.0), (0.0, 1.75), (0.5, 0.0), (0.0, 0.0)])
def test_single_component_fast_path_matches_full_diagnostics(weights):
    inputs = _decomposition_inputs(torch.float32)
    before = tuple(x.clone() for x in inputs)
    diag = ops.new_diagnostics(torch.device("cpu"))
    expected = ops.decomposed_contrast(*inputs, *weights, diag)
    actual = ops.decomposed_contrast(*inputs, *weights)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
    assert all(torch.equal(a, b) for a, b in zip(inputs, before))
    assert diag[ops.DIAG["content_sq"]] > 0 and diag[ops.DIAG["competition_sq"]] > 0


@pytest.mark.parametrize("role", ["intermediate", "final"])
def test_resolution_role_uses_existing_refinement_operator_plan(role):
    cfg = asag.ASAGConfig(refinement_strength_scale=0.25)
    inner = types.SimpleNamespace(blocks=[None] * 4)
    plan = nag._plan(cfg, inner, role)
    assert plan == cfg.plan(4, "highres")
    assert plan.stage_scale == 0.25
    assert nag._plan(asag.ASAGConfig(refinement_strength_scale=0.0), inner, role).identity


def _plain_bound_factor(base, correction, order, limit):
    # The FP32 formula used before overflow-safe norms (normal-range reference).
    plain_limit = torch.linalg.vector_norm(base, ord=order, dim=-1, keepdim=True).mul_(limit)
    size = torch.linalg.vector_norm(correction, ord=order, dim=-1, keepdim=True)
    return torch.where(size > 0, plain_limit / size.clamp_min(torch.finfo(torch.float32).tiny),
                       torch.ones_like(size)).clamp_max_(1.0)


@pytest.mark.parametrize("order", [1, 2])
def test_correction_bound_is_unchanged_in_the_normal_range(order):
    g = torch.Generator().manual_seed(3)
    base = torch.randn(64, 6144, generator=g) * torch.logspace(-8, 8, 64).unsqueeze(-1)
    correction = torch.randn(64, 6144, generator=g) * torch.logspace(8, -8, 64).unsqueeze(-1)
    correction[5].zero_()
    base[7].zero_()
    assert torch.equal(ops._bound_factor(base, correction, order, 0.7),
                       _plain_bound_factor(base, correction, order, 0.7))


@pytest.mark.parametrize("normalization", ["correction_l1", "correction_l2"])
@pytest.mark.parametrize("base_scale,correction_scale", [
    (1.0, 1e19), (1e19, 1e20), (1e35, 1e36), (1e-30, 1e-29), (1e-41, 1e-40), (1e-20, 1e19),
])
def test_correction_bound_holds_for_large_and_tiny_finite_rows(normalization, base_scale, correction_scale):
    # Plain FP32 norms overflow (L2 above ~1.8e19 per element sum of squares)
    # or underflow here: an overflowing correction norm used to drop the
    # correction, an overflowing base norm to skip the bound.
    order = 1 if normalization == "correction_l1" else 2
    g = torch.Generator().manual_seed(4)
    base = torch.randn(8, 3072, generator=g) * base_scale
    correction = torch.randn(8, 3072, generator=g) * correction_scale
    spec = ops.CorrectionSpec(normalization=normalization, limit=0.5)
    factor = ops._bound_factor(base, correction, order, 0.5)
    b = base.double().norm(p=order, dim=-1, keepdim=True)
    c = correction.double().norm(p=order, dim=-1, keepdim=True)
    expected = (0.5 * b / c).clamp(max=1.0)
    assert bool(torch.isfinite(factor).all())
    torch.testing.assert_close(factor.double(), expected, rtol=1e-5, atol=1e-45)
    result = ops.apply_correction(base.clone(), correction.clone(), spec)
    injected = (result.double() - base.double()).norm(p=order, dim=-1, keepdim=True)
    assert bool(torch.isfinite(result).all())
    assert bool((injected <= 0.5 * b * (1 + 1e-4)).all())
    if correction_scale >= base_scale:
        assert bool((injected >= 0.5 * b * (1 - 1e-4)).all())  # bounded, not dropped
