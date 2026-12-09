"""Per-role ASAG operator policies: overrides, inheritance, ramps (no GPU, no ComfyUI)."""
from __future__ import annotations

import dataclasses
import importlib.util
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("slrd_krea2_asag_stage_policy_nag", ROOT / "krea2_nag.py")
nag = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = nag
_spec.loader.exec_module(nag)
ops = nag.ops
asag = nag.asag_config

CONCEPT = torch.randn(1, 4, 8)
REFERENCE = torch.randn(1, 5, 8)


def _cfg(**kw):
    base = dict(strength=2.0, reference_mode="provided_conditioning", reference=REFERENCE,
                execution="partitioned", content_strength=0.0, competition_strength=1.0,
                competition_basis="continuous", competition_anchor=1.0, concept=CONCEPT)
    base.update(kw)
    return asag.ASAGConfig(**base)


def _settings(cfg=None, overrides=(), **kw):
    kw.setdefault("stage_scope", "all")
    return nag.NAGSettings(sigma_start=1.0, sigma_end=0.5, asag=cfg or _cfg(), stage_overrides=overrides, **kw)


FIELDS = [f.name for f in dataclasses.fields(asag.ASAGConfig)]


def _same(a, b, skip=()):
    for name in FIELDS:
        if name in skip:
            continue
        x, y = getattr(a, name), getattr(b, name)
        assert x is y or x == y, name


# -- inheritance and precedence ---------------------------------------------
def test_no_override_and_legacy_override_are_unchanged():
    settings = _settings()
    assert settings.for_role("planner") is settings
    legacy = _settings(overrides=(nag.StageOverride("final", 1.0, 0.0, strength_scale=0.75,
                                                    resolution_compensation=0.25),))
    final = legacy.for_role("final")
    _same(final.asag, legacy.asag, skip=("refinement_strength_scale", "resolution_compensation"))
    assert final.asag.refinement_strength_scale == 0.75 and final.asag.resolution_compensation == 0.25
    assert (final.sigma_start, final.sigma_end) == (1.0, 0.0)
    assert legacy.for_role("intermediate").asag is legacy.asag
    assert legacy.for_role("planner").asag is legacy.asag


def test_planner_override_replaces_absolute_operator_fields_only_for_the_planner():
    cfg = _cfg()
    item = nag.StageOverride("planner", strength=2.5, concept_strength=0.4, text_attention_gain=1.25,
                             sigma_schedule="linear_rise")
    settings = _settings(cfg, (item,))
    planner = settings.for_role("planner")
    assert planner.asag.strength == 2.5 and planner.asag.concept_strength == 0.4
    assert planner.asag.text_attention_gain == 1.25 and planner.asag.sigma_schedule == "linear_rise"
    # Window inherited; shared configuration and other roles untouched (immutability).
    assert (planner.sigma_start, planner.sigma_end) == (1.0, 0.5)
    assert settings.asag is cfg and cfg.strength == 2.0 and cfg.concept_strength == 0.0
    for role in ("intermediate", "final"):
        assert settings.for_role(role).asag is cfg
    _same(planner.asag, cfg, skip=("strength", "concept_strength", "text_attention_gain", "sigma_schedule"))


def test_explicit_zero_is_distinct_from_inherit():
    settings = _settings(overrides=(nag.StageOverride("final", strength=0.0),
                                    nag.StageOverride("intermediate")))
    final, intermediate = settings.for_role("final").asag, settings.for_role("intermediate").asag
    assert final.strength == 0.0 and not final.global_contrast and final.identity
    assert intermediate.strength == 2.0 and intermediate.global_contrast
    assert not settings.identity  # the shared and intermediate operators act


def test_planner_rejects_the_refinement_stage_multiplier():
    with pytest.raises(nag.Krea2NAGUnsupported, match="planner override cannot set strength_scale"):
        nag.StageOverride("planner", strength_scale=0.5)


def test_window_edges_are_replaced_together():
    with pytest.raises(nag.Krea2NAGUnsupported, match="both sigma window edges"):
        nag.StageOverride("final", 1.0, None)


def test_role_local_activation_and_reference_validation():
    # Concept tensor connected, shared concept strength 0: only the final role uses it.
    settings = _settings(overrides=(nag.StageOverride("final", concept_strength=0.5),))
    plan_final = settings.for_role("final").asag.plan(3, "highres")
    plan_inter = settings.for_role("intermediate").asag.plan(3, "highres")
    assert plan_final.needs_concept and not plan_inter.needs_concept
    # Without the concept tensor the role configuration is rejected at construction.
    with pytest.raises(nag.Krea2NAGUnsupported, match="final override.*concept_conditioning"):
        _settings(_cfg(concept=None), (nag.StageOverride("final", concept_strength=0.5),))
    # Gain needs partition statistics: rejected for a backend role configuration.
    with pytest.raises(nag.Krea2NAGUnsupported, match="planner override"):
        _settings(_cfg(execution="backend", content_strength=1.0, competition_basis="symmetric"),
                  (nag.StageOverride("planner", text_attention_gain=1.5),))


def test_identity_shared_but_active_planner_role():
    cfg = _cfg(strength=0.0)
    settings = _settings(cfg, (nag.StageOverride("planner", strength=1.0),), stage_scope="final_only")
    assert cfg.identity and not settings.identity
    assert settings.stage_enabled("planner") and not settings.stage_enabled("intermediate")


def test_role_override_composes_with_the_stage_multiplier():
    settings = _settings(overrides=(nag.StageOverride("final", strength=3.0, strength_scale=0.5),))
    plan = settings.for_role("final").asag.plan(2, "highres")
    assert plan.stage_scale == 0.5 and plan.correction == (0.5, 0.5)


# -- ramps ------------------------------------------------------------------
def test_neutral_ramps_are_exact_identities():
    cfg = _cfg()
    assert not cfg.ramped and cfg.ramp_multipliers(None) == (1.0, 1.0, 1.0, 1.0)
    assert _settings(cfg).constant_operator


def test_ramp_endpoints_and_linearity():
    cfg = _cfg(global_ramp=(1.0, 0.6), compensation_ramp=(0.0, 1.0), text_attention_gain=1.5,
               gain_ramp=(0.5, 1.0))
    assert cfg.ramped and not _settings(cfg).constant_operator
    assert cfg.ramp_multipliers(1.0) == (1.0, 1.0, 0.5, 0.0)
    assert cfg.ramp_multipliers(0.0) == (0.6, 1.0, 1.0, 1.0)
    g, _, gain, comp = cfg.ramp_multipliers(0.25)
    assert math.isclose(g, 0.7) and math.isclose(gain, 0.875) and math.isclose(comp, 0.75)
    with pytest.raises(ValueError, match="progress"):
        cfg.ramp_multipliers(None)


def test_gain_ramp_interpolates_odds_geometrically():
    cfg = _cfg(text_attention_gain=2.0, gain_ramp=(1.0, 0.0))
    for u in (0.0, 0.3, 1.0):
        log_gain = cfg.log_gain * cfg.ramp_multipliers(u)[2]
        assert math.isclose(math.exp(log_gain), 2.0 ** u)


def test_zero_peak_ramp_disables_its_operator():
    cfg = _cfg(global_ramp=(0.0, 0.0))
    assert not cfg.global_contrast and cfg.identity
    assert not _cfg(text_attention_gain=1.5, gain_ramp=(0.0, 0.0)).rebalances
    assert not _cfg(resolution_compensation=1.0, compensation_ramp=(0.0, 0.0)).compensates


def test_ramp_peak_bounds_composed_coefficients():
    with pytest.raises(asag.ASAGUnsupported, match="ramp peak 4"):
        _cfg(strength=30.0, block_selection="1:10", global_ramp=(4.0, 1.0)).plan(2, "planner")
    with pytest.raises(asag.ASAGUnsupported, match="gain ramp peak"):
        _cfg(text_attention_gain=20.0, block_selection="1:10", gain_ramp=(1.0, 4.0)).plan(2, "planner")


@pytest.mark.parametrize("ramp", [(1.0,), (1.0, -0.1), (5.0, 1.0), "1,1"])
def test_invalid_ramps_are_rejected(ramp):
    with pytest.raises(asag.ASAGUnsupported):
        _cfg(global_ramp=ramp)


def test_override_ramps_and_domain():
    settings = _settings(overrides=(nag.StageOverride("intermediate", concept_strength=0.5,
                                                      concept_ramp=(0.0, 1.0), ramp_domain="window"),))
    role = settings.for_role("intermediate").asag
    assert role.concept_ramp == (0.0, 1.0) and role.ramp_domain == "window"
    with pytest.raises(nag.Krea2NAGUnsupported, match="ramp_domain"):
        _settings(overrides=(nag.StageOverride("final", ramp_domain="index"),))
    assert "concept_ramp=0->1" in settings.describe() and "ramps(window: concept=0->1)" in role.describe()


def _owner(cfg, start=1.0, end=0.0):
    settings = nag.NAGSettings(sigma_start=start, sigma_end=end, asag=cfg)
    return SimpleNamespace(asag=cfg, settings=settings, _ramp_knots=None)


def test_pass_progress_uses_first_and_last_evaluated_knots():
    owner = _owner(_cfg(global_ramp=(1.0, 0.5)))
    knots = torch.tensor([0.612339, 0.5, 0.387176, 0.2, 0.0])
    options = {"sample_sigmas": knots}
    progress = lambda s: nag.Krea2NAG.progress(owner, options, s)  # noqa: E731
    assert progress(0.612339) == 1.0 and progress(0.2) == 0.0
    assert 0.0 < progress(0.5) < 1.0
    assert progress(0.9) == 1.0 and progress(0.1) == 0.0  # clamped sub-steps
    # The knot values are read once per pass (cached on the tensor identity).
    cached = owner._ramp_knots
    progress(0.5)
    assert owner._ramp_knots is cached
    # A one-evaluation pass (two knots) is u = 1: the start multiplier.
    assert nag.Krea2NAG.progress(owner, {"sample_sigmas": torch.tensor([0.387176, 0.0])}, 0.387176) == 1.0
    with pytest.raises(RuntimeError, match="sample_sigmas"):
        nag.Krea2NAG.progress(_owner(_cfg(global_ramp=(1.0, 0.5))), {}, 0.5)


def test_window_progress_matches_the_sigma_schedule_domain():
    cfg = _cfg(global_ramp=(1.0, 0.5), ramp_domain="window")
    owner = _owner(cfg, 0.8, 0.2)
    for sigma in (0.8, 0.5, 0.2, 0.35):
        u = nag.Krea2NAG.progress(owner, {}, sigma)
        assert math.isclose(u, ops.sigma_weight("linear_decay", ops.f32(sigma), owner.settings._start32,
                                                owner.settings._end32))
    assert nag.Krea2NAG.progress(_owner(_cfg()), {}, None) is None


def test_offset_check_includes_the_gain_ramp():
    cfg = _cfg(text_attention_gain=20.0, execution="partitioned")
    plan = cfg.plan(2, "planner")
    owner = SimpleNamespace(asag=cfg, plan=plan, reference_tokens=4096)
    nag._check_offsets(owner, 1.0, 0.0, 4096, 1.0)
    with pytest.raises(nag.Krea2NAGUnsupported, match="text-key logit offset"):
        nag._check_offsets(owner, 1.0, 28.0, 4096, 1.0)
    nag._check_offsets(owner, 1.0, 28.0, 4096, 0.0)


def test_operates_now_respects_ramp_multipliers():
    plan = _cfg(concept_strength=0.5).plan(2, "planner")
    assert nag._operates_now(plan, (1.0, 1.0, 1.0, 1.0))
    assert nag._operates_now(plan, (0.0, 0.5, 1.0, 1.0))
    assert not nag._operates_now(plan, (0.0, 0.0, 1.0, 1.0))


def test_describe_evaluations():
    text = nag.describe_evaluations([(0.612339, 1.0, 1.0, 1.0, 1.0, 0.5, 0.25), (None, 1.0, 1, 1, 1, 1, 0.0)], True)
    assert "sigma=0.612339:w=1:ramps(global=1,concept=1,gain=1,compensation=0.5):compensation_offset=+0.25" in text
    assert "sigma=unread" in text


# -- delivered global/concept attribution -----------------------------------
@pytest.mark.parametrize("spec", [
    ops.CorrectionSpec(normalization="correction_l2", limit=0.3),
    ops.CorrectionSpec(normalization="correction_l1", limit=0.5, project=True, orthogonal=0.7, parallel=1.3),
    ops.CorrectionSpec(normalization="correction_l2", limit=0.2, project=True, expansive=0.4, contractive=1.6),
    ops.CorrectionSpec(normalization="none", project=True, orthogonal=0.5),
])
def test_attributed_parts_sum_to_the_delivered_correction(spec):
    torch.manual_seed(0)
    base = torch.randn(2, 37, 24, dtype=torch.float64)
    g, c = torch.randn_like(base) * 3.0, torch.randn_like(base)
    diag = ops.new_diagnostics("cpu").double()
    result = ops.apply_correction(base, g + c, spec, diag, (g.clone(), c.clone()))
    plain = ops.apply_correction(base, g + c, spec)
    assert torch.equal(result, plain)  # attribution does not change the output
    delivered = result - base
    pg = ops._delivered_part(base, g, spec, ops._parallel_coefficient(g + c, base) > 0,
                             None if spec.normalization == "none" else
                             ops._bound_factor(base, _projected(base, g + c, spec),
                                               1 if spec.normalization == "correction_l1" else 2, spec.limit))
    d = dict(zip(ops.DIAG_FIELDS, diag.tolist()))
    assert d["delivered_elements"] == base.numel()
    total = d["delivered_global_sq"] + d["delivered_concept_sq"] + 2 * d["delivered_dot"]
    # The attributed parts reconstruct the bounded correction (FP64 here: rounding-level residual).
    assert math.isclose(total, d["bounded_sq"], rel_tol=1e-9)
    assert d["delivered_residual_sq"] <= 1e-20 * d["bounded_sq"]
    assert math.isclose(total, float((delivered ** 2).sum()), rel_tol=1e-9)
    assert math.isclose(d["delivered_global_sq"], float((pg ** 2).sum()), rel_tol=1e-6)  # the bound factor is formed in FP32


# -- bounded correction versus realized displacement (FP32, production dtype) ----------
def _accounting(base, correction, spec, components=None):
    diag = ops.new_diagnostics("cpu").double()
    plain = ops.apply_correction(base.clone(), correction.clone(), spec)
    result = ops.apply_correction(base.clone(), correction.clone(), spec, diag,
                                  None if components is None else tuple(t.clone() for t in components))
    assert torch.equal(result, plain)  # diagnostics never change the output arithmetic
    return result, dict(zip(ops.DIAG_FIELDS, diag.tolist()))


BOUNDED_SPECS = [
    ops.CorrectionSpec(normalization="correction_l2", limit=0.5),
    ops.CorrectionSpec(normalization="correction_l1", limit=0.5, project=True, orthogonal=0.7, parallel=1.3),
    ops.CorrectionSpec(normalization="correction_l2", limit=0.5, project=True, expansive=0.4, contractive=1.6),
    ops.CorrectionSpec(normalization="none"),
]


@pytest.mark.parametrize("spec", BOUNDED_SPECS)
def test_near_zero_correction_realized_displacement_exceeds_the_bounded_correction(spec):
    """B = 1, C = 1e-7: fl(B + C) - B = 2^-23 > C. The bound is inactive; bounded = pre-bound exactly."""
    base = torch.ones(1, 3, 8)
    correction = torch.full_like(base, 1e-7)
    if spec.project:  # keep the projection an identity map on this correction: orthogonal to B
        correction[..., 1::2] = -1e-7
    result, d = _accounting(base, correction, spec)
    assert d["clipped"] == 0
    assert d["bounded_sq"] <= d["pre_bound_sq"]
    assert d["correction_sq"] > d["pre_bound_sq"]  # the realized displacement is not a bound quantity
    realized = (result - base).double()
    assert d["correction_sq"] == pytest.approx(float(realized.square().sum()), rel=1e-6)
    assert d["displacement_residual_sq"] > 0
    assert math.sqrt(d["displacement_residual_sq"] / d["correction_elements"]) <= 2.0 ** -23


@pytest.mark.parametrize("spec", BOUNDED_SPECS)
def test_cancellation_correction_is_accounted_exactly_on_the_bounded_tensor(spec):
    """C close to -B: the output nearly cancels; the bounded correction is measured before the addition."""
    torch.manual_seed(3)
    base = torch.randn(2, 9, 16)
    correction = -base * (1 - 1e-6) + 1e-7 * torch.randn_like(base)
    result, d = _accounting(base, correction, spec)
    assert d["bounded_sq"] <= d["pre_bound_sq"]
    bound = 2.0 ** -23 * (math.sqrt(float(base.double().square().sum())) + math.sqrt(d["bounded_sq"]))
    assert math.sqrt(d["displacement_residual_sq"]) <= bound
    assert abs(math.sqrt(d["correction_sq"]) - math.sqrt(d["bounded_sq"])) \
        <= math.sqrt(d["displacement_residual_sq"]) * (1 + 1e-9) + 1e-30


@pytest.mark.parametrize("spec", BOUNDED_SPECS[:3])
def test_clipping_reduces_the_bounded_correction(spec):
    torch.manual_seed(4)
    base = torch.randn(2, 9, 16)
    correction = 5.0 * torch.randn_like(base)
    _, d = _accounting(base, correction, spec)
    assert d["clipped"] == d["correction_tokens"]
    assert d["bounded_sq"] < d["pre_bound_sq"]
    assert d["factor_sum"] < d["correction_tokens"]


@pytest.mark.parametrize("spec", BOUNDED_SPECS)
def test_fp32_attribution_residual_is_reported(spec):
    torch.manual_seed(5)
    base = torch.randn(2, 13, 16)
    g, c = 2.0 * torch.randn_like(base), torch.randn_like(base)
    _, d = _accounting(base, g + c, spec, (g, c))
    total = d["delivered_global_sq"] + d["delivered_concept_sq"] + 2 * d["delivered_dot"]
    residual = math.sqrt(d["delivered_residual_sq"])
    # FP32 rounding of the projection of the separate parts and of the pre-summed correction.
    assert 0 <= residual <= 1e-5 * math.sqrt(d["bounded_sq"])
    # The energy identity |g'|^2 + |c'|^2 + 2<g', c'> = |bounded|^2 additionally carries the FP32
    # rounding of the per-token norms and dot products the accumulators are formed from.
    assert abs(math.sqrt(total) - math.sqrt(d["bounded_sq"])) <= residual + 1e-6 * math.sqrt(d["bounded_sq"])
    if spec.normalization == "none" and not spec.project:
        assert residual == 0.0  # the parts are the pre-summed inputs: their FP32 sum is the correction


def test_legacy_nag_bounded_correction_is_the_affine_delta():
    torch.manual_seed(6)
    base = torch.randn(1, 7, 8)
    correction = 4.0 * torch.randn_like(base)
    spec = ops.CorrectionSpec(normalization="legacy_nag")
    result, d = _accounting(base, correction, spec)
    assert d["bounded_sq"] > 0 and d["delivered_elements"] == 0
    bound = 2.0 ** -23 * (math.sqrt(float(base.double().square().sum())) + math.sqrt(d["bounded_sq"]))
    assert math.sqrt(d["displacement_residual_sq"]) <= bound


def _projected(base, correction, spec):
    out = correction.clone()
    if spec.project and not spec.projection_identity:
        k = ops._parallel_coefficient(correction, base)
        scale = torch.where(k > 0, spec.parallel * spec.expansive, spec.parallel * spec.contractive)
        out = spec.orthogonal * correction + (scale - spec.orthogonal) * k * base
    return out


def test_legacy_nag_bound_is_not_attributed():
    base = torch.randn(1, 5, 8, dtype=torch.float64)
    g, c = torch.randn_like(base), torch.randn_like(base)
    diag = ops.new_diagnostics("cpu").double()
    ops.apply_correction(base, g + c, ops.CorrectionSpec(normalization="legacy_nag"), diag, (g, c))
    assert diag[ops.DIAG["delivered_elements"]] == 0


# -- mixed-sigma evaluations with ramps -------------------------------------
def _scheduler(cfg, start=1.0, end=0.0):
    settings = nag.NAGSettings(sigma_start=start, sigma_end=end, asag=cfg)
    owner = SimpleNamespace(asag=cfg, settings=settings, _ramp_knots=None)
    owner._window = lambda options: nag.Krea2NAG._window(owner, options)
    owner.progress = lambda options, sigma: nag.Krea2NAG.progress(owner, options, sigma)
    return lambda options: nag.Krea2NAG._schedule(owner, options)


RAMPED_OPERATORS = {
    "global": dict(global_ramp=(1.0, 0.0)),
    "concept": dict(concept_strength=0.5, concept_ramp=(1.0, 0.0)),
    "gain": dict(text_attention_gain=1.5, gain_ramp=(1.0, 0.0)),
    "compensation": dict(resolution_compensation=0.5, resolution_reference="fixed_tokens",
                         resolution_reference_tokens=64, compensation_ramp=(1.0, 0.0)),
}
KNOTS = torch.tensor([0.8, 0.5, 0.2, 0.0])


@pytest.mark.parametrize("domain", ["pass", "window"])
@pytest.mark.parametrize("operator", sorted(RAMPED_OPERATORS))
def test_mixed_sigma_rows_with_different_ramp_multipliers_are_rejected(domain, operator):
    schedule = _scheduler(_cfg(ramp_domain=domain, **RAMPED_OPERATORS[operator]))
    options = {"sigmas": torch.tensor([0.8, 0.2]), "sample_sigmas": KNOTS}
    with pytest.raises(RuntimeError, match="different operator ramp multipliers"):
        schedule(options)
    # One shared sigma is accepted, with the first row's sigma.
    inside, sigma, weight = schedule({"sigmas": torch.tensor([0.5, 0.5]), "sample_sigmas": KNOTS})
    assert inside and math.isclose(sigma, 0.5, rel_tol=1e-6) and weight == 1.0


def test_mixed_sigma_rows_at_equal_ramp_multipliers_are_accepted():
    # Both rows clamp to u = 0 below the last evaluated knot of the pass.
    schedule = _scheduler(_cfg(global_ramp=(1.0, 0.0)))
    assert schedule({"sigmas": torch.tensor([0.15, 0.1]), "sample_sigmas": KNOTS})[0]


@pytest.mark.parametrize("operator", sorted(RAMPED_OPERATORS))
def test_constant_operators_keep_mixed_sigma_batches(operator):
    changes = {k: v for k, v in RAMPED_OPERATORS[operator].items() if not k.endswith("_ramp")}
    cfg = _cfg(**changes)
    settings = nag.NAGSettings(sigma_start=1.0, sigma_end=0.0, asag=cfg)
    assert settings.constant_operator and settings.full_window
    assert _scheduler(cfg)({"sigmas": torch.tensor([0.8, 0.2])}) == (True, None, 1.0)
    # Partial window: rows are read, the constant operator is shared.
    inside, sigma, weight = _scheduler(cfg, 0.9, 0.1)({"sigmas": torch.tensor([0.8, 0.2])})
    assert inside and math.isclose(sigma, 0.8, rel_tol=1e-6) and weight == 1.0


# -- dormant ramps -----------------------------------------------------------
@pytest.mark.parametrize("operator,dormant", [
    ("global", dict(strength=0.0, concept_strength=0.5)),
    ("concept", dict(concept_strength=0.0)),
    ("gain", dict(text_attention_gain=1.0)),
    ("compensation", dict(resolution_compensation=0.0, resolution_reference="fixed_tokens",
                          resolution_reference_tokens=64)),
])
def test_dormant_ramps_are_neutral_in_the_stage_plan(operator, dormant):
    ramp = {f"{operator}_ramp": (1.0, 0.0)}
    cfg = _cfg(**dict(dormant, **ramp))
    plan = cfg.plan(2, "planner")
    effective = cfg.without_dormant_ramps(plan)
    assert cfg.ramped and not effective.ramped
    assert effective.ramp(operator) == asag.NEUTRAL_RAMP
    reference = _cfg(**dormant)
    assert nag.NAGSettings(sigma_start=1.0, sigma_end=0.0, asag=effective).constant_operator
    assert effective.describe() == reference.describe()
    assert effective.plan(2, "planner") == reference.plan(2, "planner")
    # An active operator keeps its ramp.
    active = _cfg(**dict(RAMPED_OPERATORS[operator]))
    assert active.without_dormant_ramps(active.plan(2, "planner")) is active


def test_stage_multiplier_zero_makes_contrast_ramps_dormant():
    cfg = _cfg(global_ramp=(1.0, 0.0), refinement_strength_scale=0.0, text_attention_gain=1.5,
               gain_ramp=(0.5, 1.0))
    highres = cfg.without_dormant_ramps(cfg.plan(2, "highres"))
    assert highres.global_ramp == asag.NEUTRAL_RAMP and highres.gain_ramp == asag.NEUTRAL_RAMP
    assert cfg.without_dormant_ramps(cfg.plan(2, "planner")) is cfg


# -- effective-zero evaluations versus bypass --------------------------------
def _report_function(logs):
    import ast
    source = ast.parse((ROOT / "nodes.py").read_text())
    fn = next(n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == "_report_krea2_nag")
    logger = SimpleNamespace(info=lambda *a: logs.append(("info", a[0] % a[1:])),
                             warning=lambda *a: logs.append(("warning", a[0] % a[1:])))
    namespace = {"logger": logger, "krea2_nag": SimpleNamespace(report_resolution=lambda *a: [],
                                                            report_token_guidance=lambda *a: None,
                                                            report_generation_provenance=lambda *a, **k: None)}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "nodes.py", "exec"), namespace)
    return namespace["_report_krea2_nag"]


def _pass(role, forwards, active, inert):
    stats = nag.NAGStats(requests=forwards, forwards=forwards, active_forwards=active, inert_forwards=inert)
    return SimpleNamespace(stats=stats, stage_role=role, asag=None, verify=lambda: None,
                           describe_stats=lambda: "")


def test_effective_zero_passes_are_reported_as_such():
    logs = []
    report = _report_function(logs)
    report(SimpleNamespace(owners=[_pass("intermediate", 1, 0, 1), _pass("final", 2, 1, 1)]))
    warnings = [text for level, text in logs if level == "warning"]
    assert len(warnings) == 1 and "effective operator was zero" in warnings[0] and "window" in warnings[0]
    with pytest.raises(RuntimeError, match="effective operator was zero at every evaluation"):
        report(SimpleNamespace(owners=[_pass("final", 1, 0, 1)]))
    with pytest.raises(RuntimeError, match="no model evaluation fell inside"):
        report(SimpleNamespace(owners=[_pass("final", 1, 0, 0)]))
    # A bypassing wrapper (requests without native forwards) is still rejected first.
    bypass = _pass("final", 0, 0, 0)
    bypass.stats.requests = 3
    with pytest.raises(RuntimeError, match="replaced the native forward"):
        report(SimpleNamespace(owners=[bypass]))


# -- resolution probe ramps --------------------------------------------------
def _probe():
    spec = importlib.util.spec_from_file_location("slrd_stage_policy_probe", ROOT / "krea2_resolution_probe.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["krea2_guidance_ops"] = ops
    sys.modules["krea2_nag"] = nag
    spec.loader.exec_module(module)
    return module


def test_probe_native_mode_neutralizes_ramps_and_states_production_semantics():
    probe = _probe()
    cfg = _cfg(global_ramp=(0.5, 1.0), text_attention_gain=1.5, gain_ramp=(1.0, 0.0), ramp_domain="window")
    settings = nag.NAGSettings(sigma_start=1.0, sigma_end=0.0, asag=cfg)
    native = probe.probe_settings(settings, "native_attention").asag
    assert not native.ramped and all(native.ramp(k) == asag.NEUTRAL_RAMP for k in asag.RAMP_OPERATORS)
    assert probe.ramp_semantics(native) is None
    production = probe.probe_settings(settings, "production_asag").asag
    assert production.ramped and "u = sigma" in probe.ramp_semantics(production)
    passing = probe.probe_settings(replace_cfg(settings, ramp_domain="pass"), "production_asag").asag
    assert "start multiplier" in probe.ramp_semantics(passing)


def replace_cfg(settings, **changes):
    return dataclasses.replace(settings, asag=dataclasses.replace(settings.asag, **changes))
