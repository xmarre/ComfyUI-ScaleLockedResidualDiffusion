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
        nag._check_asag_routes(asag.ASAGConfig(execution="partitioned"), (), sol_routes, ())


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
