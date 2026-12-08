"""ASAG resolution compensation, stage overrides and resolution diagnostics (no ComfyUI).

The fixed-input controls isolate the algebra of image-key cardinality: they
do not establish that Krea 2's cross-resolution attention behaves like pure
duplication, nor any image-quality effect.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import math
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("slrd_krea2_asag_resolution_nag", ROOT / "krea2_nag.py")
nag = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = nag
_spec.loader.exec_module(nag)
ops = nag.ops
asag = nag.asag_config


def _qkv(seed=0, b=2, h=3, lq=17, lt=5, li=23, d=16, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(b, h, lq, d, generator=g, dtype=dtype)
    kt, vt = torch.randn(b, h, lt, d, generator=g, dtype=dtype), torch.randn(b, h, lt, d, generator=g, dtype=dtype)
    ki, vi = torch.randn(b, h, li, d, generator=g, dtype=dtype), torch.randn(b, h, li, d, generator=g, dtype=dtype)
    return q, kt, vt, ki, vi


def _attn(q, k, v, bias=None):
    logits = q @ k.transpose(-1, -2) * q.shape[-1] ** -0.5
    if bias is not None:
        logits = logits + bias
    lse = torch.logsumexp(logits, -1)
    return torch.softmax(logits, -1) @ v, lse


# ---------------------------------------------------------------------------
# Fixed-input causal control: pure image-key cardinality
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("r", [1, 2, 3, 7])
def test_duplicating_image_keys_shifts_only_the_partition_sum(r):
    q, kt, vt, ki, vi = _qkv()
    image, lse_i = _attn(q, ki, vi)
    image_r, lse_ir = _attn(q, ki.repeat(1, 1, r, 1), vi.repeat(1, 1, r, 1))
    # The independently normalized image output is invariant; L_I grows by log r.
    torch.testing.assert_close(image_r, image, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(lse_ir, lse_i + math.log(r), rtol=0, atol=1e-12)
    _, lse_t = _attn(q, kt, vt)
    p = ops.text_mass(lse_t, lse_i)
    p_r = ops.text_mass(lse_t, lse_ir)
    # logit(p_r) = logit(p) - log r exactly.
    torch.testing.assert_close(torch.logit(p_r), torch.logit(p) - math.log(r), rtol=0, atol=1e-9)
    # beta = 1 restores the original mass exactly; beta = 0 is the native mass.
    cfg = asag.ASAGConfig(resolution_compensation=1.0, execution="partitioned")
    offset = cfg.compensation_offset(23 * r, 23)
    assert offset == pytest.approx(math.log(r), abs=1e-15)
    torch.testing.assert_close(ops.text_mass(lse_t, lse_ir, offset), p, rtol=0, atol=1e-12)
    assert asag.ASAGConfig().compensation_offset(23 * r, 23) == 0.0


@pytest.mark.parametrize("r", [2, 5])
def test_compensated_joint_attention_equals_reference_resolution_attention(r):
    """Exact joint attention over [text | r x image] with the offset equals the r = 1 attention."""
    q, kt, vt, ki, vi = _qkv(seed=1)
    joint, _ = _attn(q, torch.cat((kt, ki), 2), torch.cat((vt, vi), 2))
    kd, vd = torch.cat((kt, ki.repeat(1, 1, r, 1)), 2), torch.cat((vt, vi.repeat(1, 1, r, 1)), 2)
    diluted, _ = _attn(q, kd, vd)
    bias = torch.zeros(kd.shape[2], dtype=q.dtype)
    bias[:kt.shape[2]] = math.log(r)
    compensated, _ = _attn(q, kd, vd, bias)
    assert (diluted - joint).abs().max() > 1e-4  # dilution is real at fixed Q/K/V
    torch.testing.assert_close(compensated, joint, rtol=1e-10, atol=1e-12)
    # The partitioned recombination with the shared offset gives the same output.
    t_out, lse_t = _attn(q, kt, vt)
    i_out, lse_i = _attn(q, ki.repeat(1, 1, r, 1), vi.repeat(1, 1, r, 1))
    combined, _ = ops.combine_partitions(((t_out, lse_t + math.log(r)), (i_out, lse_i)))
    # combine_partitions accumulates in FP32.
    torch.testing.assert_close(combined, joint, rtol=1e-5, atol=1e-6)


def test_shared_offset_restores_the_positive_anchored_operator():
    """A' = I + [p' + s (p' - q')] (T - I) equals the reference-resolution operator under duplication."""
    q, kt, vt, ki, vi = _qkv(seed=2)
    kr = torch.randn_like(kt[:, :, :3])
    T, lse_t = _attn(q, kt, vt)
    _, lse_r = _attn(q, kr, torch.zeros_like(kr))
    I, lse_i = _attn(q, ki, vi)
    s = 2.0

    def operator(lse_image, offset):
        p = ops.text_mass(lse_t, lse_image, offset).unsqueeze(-1)
        diff = ops.text_mass_difference(lse_t, lse_r, lse_image, offset).unsqueeze(-1)
        return I + (p + s * diff) * (T - I)

    reference = operator(lse_i, 0.0)
    r = 10
    diluted = operator(lse_i + math.log(r), 0.0)
    assert (diluted - reference).abs().max() > 1e-3
    torch.testing.assert_close(operator(lse_i + math.log(r), math.log(r)), reference, rtol=1e-10, atol=1e-12)


def test_shared_offset_does_not_monotonically_increase_competition():
    """d/db [sigmoid(a + b) - sigmoid(c + b)] changes sign at b = -(a + c) / 2 (both masses saturate)."""
    a, c = torch.tensor([-1.0], dtype=torch.float64), torch.tensor([-3.0], dtype=torch.float64)
    zero = torch.zeros(1, dtype=torch.float64)
    offsets = torch.linspace(-8, 8, 321, dtype=torch.float64)
    diff = torch.stack([ops.text_mass_difference(a, c, zero, float(b)) for b in offsets]).squeeze()
    peak = offsets[int(diff.argmax())]
    assert abs(float(peak) - 2.0) <= 0.05 + 1e-12
    assert diff[0] < diff.max() and diff[-1] < diff.max()
    # At the peak the masses are symmetric around 1/2; the difference is 2 sigmoid(1) - 1.
    assert float(diff.max()) == pytest.approx(2 * torch.sigmoid(torch.tensor(1.0)).item() - 1.0, abs=1e-4)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_offset_masses_are_finite_and_accurate_across_dtypes(dtype):
    lse_t = torch.tensor([-80.0, -5.0, 0.0, 5.0, 80.0]).to(dtype)
    lse_r = (lse_t.float() - 0.25).to(dtype)
    lse_i = torch.tensor([60.0, 2.0, 0.5, -1.0, -60.0]).to(dtype)
    for offset in (0.0, math.log(10.0), -math.log(10.0), 9.2):
        p = ops.text_mass(lse_t.float(), lse_i.float(), offset)
        d = ops.text_mass_difference(lse_t.float(), lse_r.float(), lse_i.float(), offset)
        assert torch.isfinite(p).all() and torch.isfinite(d).all()
        exact = (torch.sigmoid(lse_t.double() - lse_i.double() + offset)
                 - torch.sigmoid(lse_r.double() - lse_i.double() + offset))
        torch.testing.assert_close(d.double(), exact, rtol=1e-5, atol=1e-7)
        assert ((d >= 0) | (exact.abs() < 1e-30)).all()  # sign of lse_t - lse_r (> 0 here)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
def test_default_configuration_is_unchanged_and_beta_zero_is_neutral():
    cfg = asag.ASAGConfig()
    assert cfg.resolution_compensation == 0.0 and not cfg.compensates and not cfg.resolution_diagnostics
    plan = cfg.plan(4, "highres")
    assert not plan.compensation and not plan.measures
    neutral = asag.ASAGConfig(strength=0.0, execution="partitioned")
    assert neutral.identity
    assert not asag.ASAGConfig(strength=0.0, execution="partitioned", resolution_compensation=0.5).identity
    assert not asag.ASAGConfig(strength=0.0, execution="partitioned", resolution_diagnostics=True).identity


def test_planner_reference_never_changes_the_planner():
    cfg = asag.ASAGConfig(strength=0.0, execution="auto", resolution_compensation=1.0)
    assert cfg.plan(4, "planner").identity
    highres = cfg.plan(4, "highres")
    assert highres.compensation and highres.needs_partitions and highres.changes_image_rows
    fixed = dataclasses.replace(cfg, resolution_reference="fixed_tokens", resolution_reference_tokens=1024)
    assert fixed.plan(4, "planner").compensation
    with pytest.raises(asag.ASAGUnsupported, match="fixed_tokens"):
        cfg.plan(4, "native")
    assert fixed.plan(4, "native").compensation


def test_key_bias_compensation_does_not_need_partitions():
    cfg = asag.ASAGConfig(strength=0.0, execution="backend_key_bias", resolution_compensation=1.0)
    plan = cfg.plan(4, "highres")
    assert plan.compensation and not plan.needs_partitions and plan.changes_image_rows


@pytest.mark.parametrize("kwargs, match", [
    (dict(execution="backend", resolution_compensation=1.0), "resolution_compensation"),
    (dict(execution="backend", resolution_diagnostics=True), "resolution_diagnostics"),
    (dict(execution="backend_key_bias", resolution_diagnostics=True), "resolution_diagnostics"),
    (dict(resolution_compensation=2.5), "outside"),
    (dict(resolution_compensation=-0.1), "outside"),
    (dict(resolution_reference="native"), "resolution_reference"),
    (dict(resolution_reference_tokens=0), "resolution_reference_tokens"),
    (dict(resolution_reference_tokens=1.5), "resolution_reference_tokens"),
    (dict(resolution_reference_tokens=True), "resolution_reference_tokens"),
    (dict(resolution_diagnostics=1), "boolean"),
    (dict(resolution_diagnostics_path=None), "string"),
])
def test_invalid_resolution_configurations_are_rejected(kwargs, match):
    with pytest.raises(asag.ASAGUnsupported, match=match):
        asag.ASAGConfig(**kwargs)


def test_compensation_offset_is_exact_for_arbitrary_and_non_square_ratios():
    cfg = asag.ASAGConfig(resolution_compensation=0.75, execution="partitioned")
    # Non-square grids with padding: Krea 2 pads each latent axis to the patch size.
    model = type("Inner", (), {"patch": 2})()
    assert nag.image_tokens(model, (145, 217)) == 73 * 109
    assert nag.image_tokens(model, (144, 216)) == 72 * 108
    n_ref, n = nag.image_tokens(model, (144, 216)), nag.image_tokens(model, (456, 684))
    assert cfg.compensation_offset(n, n_ref) == pytest.approx(0.75 * math.log(n / n_ref), rel=1e-15)
    assert cfg.compensation_offset(n_ref, n_ref) == 0.0
    assert cfg.compensation_offset(n_ref // 2, n_ref) < 0.0  # below the reference: negative offset
    with pytest.raises(asag.ASAGUnsupported):
        cfg.compensation_offset(0, n_ref)


def test_describe_names_the_resolution_settings():
    text = asag.ASAGConfig(resolution_compensation=0.5, execution="partitioned", resolution_diagnostics=True).describe()
    assert "resolution_compensation=0.5 resolution_reference=planner" in text and "resolution_diagnostics=on" in text
    assert "resolution" not in asag.ASAGConfig().describe()


# ---------------------------------------------------------------------------
# Stage overrides
# ---------------------------------------------------------------------------
def _settings(**overrides):
    cfg = asag.ASAGConfig(strength=1.0, reference_mode="image_only", execution="partitioned")
    return nag.NAGSettings(stage_scope="planner_only", sigma_start=1.0, sigma_end=0.5, asag=cfg, **overrides)


def test_override_replaces_only_its_role():
    final = nag.StageOverride("final", 0.8, 0.0, strength_scale=0.5, resolution_compensation=1.0)
    settings = _settings(stage_overrides=(final,))
    assert settings.stage_enabled("planner") and settings.stage_enabled("final")
    assert not settings.stage_enabled("intermediate")
    for other in ("planner", "intermediate"):
        plain = settings.for_role(other)
        assert plain.stage_overrides == () and plain.asag is settings.asag
        assert (plain.sigma_start, plain.sigma_end) == (settings.sigma_start, settings.sigma_end)
    role = settings.for_role("final")
    assert (role.sigma_start, role.sigma_end) == (0.8, 0.0) and role.stage_overrides == ()
    assert role.asag.refinement_strength_scale == 0.5 and role.asag.resolution_compensation == 1.0
    assert role.contains(0.1) and not settings.contains(0.1)
    # Inherited fields are unchanged.
    for f in dataclasses.fields(settings.asag):
        if f.name not in ("refinement_strength_scale", "resolution_compensation"):
            assert getattr(role.asag, f.name) is getattr(settings.asag, f.name) or \
                getattr(role.asag, f.name) == getattr(settings.asag, f.name), f.name
    assert "overrides(final: sigma_window=[0, 0.8]" in settings.describe()


def test_inheriting_override_changes_only_the_window():
    settings = _settings(stage_overrides=(nag.StageOverride("intermediate", 0.7, 0.2),))
    role = settings.for_role("intermediate")
    assert role.asag is settings.asag and (role.sigma_start, role.sigma_end) == (0.7, 0.2)
    assert settings.for_role("final").asag is settings.asag


def test_override_validation():
    with pytest.raises(nag.Krea2NAGUnsupported, match="role"):
        nag.StageOverride("planner", 1.0, 0.0)
    with pytest.raises(nag.Krea2NAGUnsupported, match="window"):
        nag.StageOverride("final", 0.3, 0.3)
    with pytest.raises(nag.Krea2NAGUnsupported, match="at most one"):
        _settings(stage_overrides=(nag.StageOverride("final", 1, 0), nag.StageOverride("final", 0.9, 0)))
    with pytest.raises(nag.Krea2NAGUnsupported, match="need an ASAG"):
        nag.NAGSettings(stage_overrides=(nag.StageOverride("final", 1, 0),))
    # The overridden role's configuration is validated at construction.
    backend = asag.ASAGConfig(strength=1.0, reference_mode="image_only", execution="backend")
    with pytest.raises(nag.Krea2NAGUnsupported, match="final override"):
        nag.NAGSettings(asag=backend, stage_overrides=(nag.StageOverride("final", 1, 0, resolution_compensation=1.0),))
    with pytest.raises(nag.Krea2NAGUnsupported, match="final override"):
        _settings(stage_overrides=(nag.StageOverride("final", 1, 0, strength_scale=5.0),))


def test_identity_accounts_for_overrides():
    cfg = asag.ASAGConfig(strength=0.0, execution="partitioned")
    assert nag.NAGSettings(asag=cfg).identity
    compensating = nag.NAGSettings(asag=cfg, stage_overrides=(
        nag.StageOverride("final", 1, 0, resolution_compensation=1.0),))
    assert not compensating.identity
    assert compensating.for_role("intermediate").identity and not compensating.for_role("final").identity


def test_compensation_reference_resolution():
    cfg = asag.ASAGConfig(strength=0.0, execution="partitioned", resolution_compensation=1.0)
    plan = cfg.plan(2, "highres")
    assert nag._compensation_reference(cfg, plan, 7776) == 7776
    with pytest.raises(nag.Krea2NAGUnsupported, match="planner resolution"):
        nag._compensation_reference(cfg, plan, None)
    fixed = dataclasses.replace(cfg, resolution_reference="fixed_tokens", resolution_reference_tokens=4096)
    assert nag._compensation_reference(fixed, fixed.plan(2, "highres"), None) == 4096
    assert nag._compensation_reference(cfg, cfg.plan(2, "planner"), None) is None


# ---------------------------------------------------------------------------
# Resolution diagnostics accumulator
# ---------------------------------------------------------------------------
def _ids(h, w, batch=2):
    rows = torch.arange(h).repeat_interleave(w).float()
    cols = torch.arange(w).repeat(h).float()
    ids = torch.stack((torch.zeros_like(rows), rows, cols), -1)
    return ids.unsqueeze(0).repeat(batch, 1, 1)


def test_resolution_bins_follow_normalized_positions_on_non_square_grids():
    bins, grid = ops.resolution_bins(_ids(6, 10))
    assert grid.tolist() == [6.0, 10.0]
    assert bins.shape == (60,) and bins.dtype == torch.long
    assert bins[0] == 0 and bins[-1] == ops.RES_GRID ** 2 - 1
    # Row 3 of 6 is the third of four row bins, column 5 of 10 the third of four column bins.
    assert bins[3 * 10 + 5] == 2 * ops.RES_GRID + 2
    counts = torch.bincount(bins, minlength=16)
    assert counts.sum() == 60 and (counts > 0).all()


def test_record_matches_direct_statistics():
    g = torch.Generator().manual_seed(3)
    b, h, n = 2, 3, 24
    lse_t = torch.randn(b, h, n, generator=g) * 2
    lse_r = {"global": torch.randn(b, h, n, generator=g) * 2, "concept": torch.randn(b, h, n, generator=g) * 2}
    lse_i = torch.randn(b, h, n, generator=g) * 2 + 3
    bins, grid = ops.resolution_bins(_ids(4, 6))
    record = ops.ResolutionRecord(dict(image_tokens=n, text_tokens=5, reference_streams=[("global", 3),
                                                                                        ("concept", 4)]),
                                  2, h, "cpu", bins=bins, grid_hw=grid, references=("global", "concept"))
    offset = 0.7
    # Two chunks of block 1 must add up to the whole; both references are kept apart.
    for sl in (slice(0, 10), slice(10, n)):
        record.accumulate(1, lse_t[..., sl], lse_i[..., sl], offset, sl, {k: v[..., sl] for k, v in lse_r.items()})
    record.note_route(1, "operator")
    record.note_coefficient(1, "global", 2.0)
    st = record.stats[1].double()
    logit = (lse_t - lse_i).double()
    assert st[:, ops.RES["count"]].tolist() == [b * n] * h
    torch.testing.assert_close(st[:, ops.RES["logit"]], logit.sum(dim=(0, 2)), rtol=1e-6, atol=1e-5)
    torch.testing.assert_close(st[:, ops.RES["mass_eff"]], torch.sigmoid(logit + offset).sum(dim=(0, 2)),
                               rtol=1e-6, atol=1e-5)
    torch.testing.assert_close(st[:, ops.RES["lse_image_sq"]], lse_i.double().square().sum(dim=(0, 2)),
                               rtol=1e-6, atol=1e-4)
    for index, kind in enumerate(("global", "concept")):
        rf = record.refs[1, :, index].double()
        diff = (torch.sigmoid(lse_t.double() - lse_i + offset)
                - torch.sigmoid(lse_r[kind].double() - lse_i + offset))
        torch.testing.assert_close(rf[:, ops.REF["diff_eff"]], diff.sum(dim=(0, 2)), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(rf[:, ops.REF["logit_ref"]], (lse_r[kind] - lse_i).double().sum(dim=(0, 2)),
                                   rtol=1e-6, atol=1e-5)
    assert record.stats[0].abs().sum() == 0 and record.refs[0].abs().sum() == 0
    assert record.hist[1].sum() == b * h * n and record.hist[0].sum() == 0
    sp = record.spatial[1]
    assert sp[:, 0].sum() == b * h * n
    torch.testing.assert_close(sp[:, 1].sum(), logit.sum(), rtol=1e-6, atol=1e-4)
    # Per cell: the head- and batch-summed log-odds of that cell's tokens.
    for cell in range(ops.RES_GRID ** 2):
        mask = bins == cell
        torch.testing.assert_close(sp[cell, 1], logit[..., mask].sum(), rtol=1e-6, atol=1e-4)
    host = record.to_host()
    assert host["version"] == ops.RESOLUTION_RECORD_VERSION
    assert host["meta"]["grid_hw"] == (4, 6) and host["blocks_measured"] == [1]
    assert host["meta"]["block_routes"] == {1: "operator"} and host["meta"]["measurement_only_blocks"] == []
    assert host["meta"]["rerouted_blocks"] == []
    torch.testing.assert_close(host["refs"], record.refs)
    summary = ops.summarize_resolution(host)
    assert summary["lme_image"] == pytest.approx(summary["lse_image"] - math.log(n))
    assert summary["lme_text"] == pytest.approx(summary["lse_text"] - math.log(5))
    assert summary["logit"] == pytest.approx(logit.mean().item(), abs=1e-5)
    assert summary["logit_eff"] == pytest.approx(logit.mean().item() + offset, abs=1e-5)
    assert summary["logit_q10"] <= summary["logit_q50"] <= summary["logit_q90"]
    refs = summary["references"]
    assert set(refs) == {"global", "concept"}
    assert refs["concept"]["lme_ref"] == pytest.approx(refs["concept"]["lse_ref"] - math.log(4))
    diff_global = (torch.sigmoid(lse_t.double() - lse_i + offset)
                   - torch.sigmoid(lse_r["global"].double() - lse_i + offset)).mean().item()
    assert refs["global"]["competition_term_mean"] == pytest.approx(2.0 * diff_global, abs=1e-5)
    # Mixture coefficient of (T - I) before projection and bound: p' + c (p' - q').
    mass_eff = torch.sigmoid(lse_t.double() - lse_i + offset).mean().item()
    assert refs["global"]["mixture_coefficient_mean"] == pytest.approx(mass_eff + 2.0 * diff_global, abs=1e-5)
    assert "mixture_coefficient_mean" not in refs["concept"]


def test_record_routes_reject_conflicts_and_unknown_references():
    record = ops.ResolutionRecord(dict(image_tokens=2, text_tokens=1), 2, 1, "cpu", references=("global",))
    record.note_route(0, "measurement_only")
    record.note_route(0, "measurement_only")
    with pytest.raises(RuntimeError):
        record.note_route(0, "operator")
    with pytest.raises(ValueError):
        record.note_route(1, "fused")
    x = torch.zeros(1, 1, 2)
    with pytest.raises(RuntimeError):
        record.accumulate(1, x, x, 0.0, slice(0, 2), {"concept": x})
    record.note_route(1, "rerouted_operator")
    meta = record.to_host()["meta"]
    assert meta["measurement_only_blocks"] == [0] and meta["rerouted_blocks"] == [0, 1]


def test_record_correction_slot_measures_baseline_and_bound():
    """The per-block accumulator collects apply_correction's statistics without changing its result."""
    g = torch.Generator().manual_seed(5)
    base = torch.randn(2, 7, 12, generator=g)
    correction = torch.randn(2, 7, 12, generator=g) * 3
    spec = ops.CorrectionSpec(normalization="correction_l2", limit=0.5)
    plain = ops.apply_correction(base, correction.clone(), spec)
    record = ops.ResolutionRecord(dict(image_tokens=7, text_tokens=1), 3, 1, "cpu")
    slot = record.correction_slot(2)
    slot[ops.DIAG["elements"]] += base.numel()
    slot[ops.DIAG["base_sq"]] += ops.sq_sum(base)
    measured = ops.apply_correction(base, correction.clone(), spec, slot)
    assert torch.equal(plain, measured)
    host = record.to_host()
    summary = ops.summarize_resolution(host)
    assert summary["base_rms"] == pytest.approx(base.double().square().mean().sqrt().item(), rel=1e-6)
    assert summary["correction_pre_projection_rms"] == pytest.approx(
        correction.double().square().mean().sqrt().item(), rel=1e-6)
    assert summary["correction_rms"] == pytest.approx((plain - base).double().square().mean().sqrt().item(),
                                                      rel=1e-5)
    factor = torch.clamp(0.5 * base.norm(dim=-1) / correction.norm(dim=-1), max=1.0)
    assert summary["bound_active_fraction"] == pytest.approx((factor < 1).double().mean().item())
    assert record.correction[:2].abs().sum() == 0


def test_histogram_clamps_extreme_log_odds_to_the_edge_bins():
    record = ops.ResolutionRecord(dict(image_tokens=2, text_tokens=1), 1, 1, "cpu")
    lse_t = torch.tensor([[[-100.0, 100.0]]])
    record.accumulate(0, lse_t, torch.zeros_like(lse_t), 0.0, slice(0, 2))
    assert record.hist[0, 0] == 1 and record.hist[0, -1] == 1
    assert torch.isfinite(record.stats).all()


def test_histogram_paths_agree():
    """histc and the strict-determinism scatter path give the same counts."""
    values = torch.randn(4, 5, 300, generator=torch.Generator().manual_seed(2)) * 9 - 6
    fast = ops._histogram(values)
    previous = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        strict = ops._histogram(values)
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn)
    assert torch.equal(fast, strict) and fast.sum() == values.numel()


# ---------------------------------------------------------------------------
# Cross-resolution analysis
# ---------------------------------------------------------------------------
def _probe_module():
    spec = importlib.util.spec_from_file_location("slrd_krea2_resolution_probe", ROOT / "krea2_resolution_probe.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["krea2_guidance_ops"] = ops  # standalone import of the siblings
    sys.modules["krea2_nag"] = nag
    spec.loader.exec_module(module)
    return module


def _synthetic_record(n, sigma, beta, blocks=2, heads=3, text=7, spatial_beta=None, noise=0.0, seed=0,
                      operator="x", empty_cells=()):
    """Record whose text log-odds fall by beta(head) log N; ``beta`` is a float or a per-head list."""
    record = ops.ResolutionRecord(dict(image_tokens=n, text_tokens=text, sigma=sigma, operator=operator), blocks,
                                  heads, "cpu")
    g = torch.Generator().manual_seed(seed)
    lme_image = torch.randn(1, heads, 1, generator=torch.Generator().manual_seed(9))
    betas = torch.tensor(beta if isinstance(beta, (list, tuple)) else [beta] * heads).view(1, heads, 1)
    for block in range(blocks):
        lse_i = (lme_image + math.log(n)).expand(1, heads, 4).clone()
        lse_t = lse_i + 0.5 - betas * math.log(n) + noise * torch.randn(1, heads, 4, generator=g)
        record.accumulate(block, lse_t, lse_i, 0.0, slice(0, 4))
        if spatial_beta is not None:
            record.spatial[block, :, 0] = 1.0
            record.spatial[block, :, 1] = torch.tensor(spatial_beta, dtype=torch.float64) * -math.log(n)
            for cell in empty_cells:
                record.spatial[block, cell] = 0.0
    return record.to_host()


def _only(result):
    assert len(result["populations"]) == 1
    return result["populations"][0]["sigmas"]


def test_analysis_recovers_the_cardinality_exponent_and_decomposition():
    probe = _probe_module()
    spatial = [0.0] * 8 + [1.0] * 8
    records = [_synthetic_record(n, 0.6, beta=1.0, spatial_beta=spatial, noise=0.01, seed=k)
               for n in (100, 400, 1000) for k in range(3)]
    records += [_synthetic_record(n, 0.9, beta=0.4) for n in (100, 1000)]
    sigmas = _only(probe.analyze(records))
    full = sigmas["0.6"]
    assert full["image_tokens"] == [100, 400, 1000] and full["realizations"] == [3, 3, 3]
    assert full["beta"]["q50"] == pytest.approx(1.0, abs=0.02)
    assert full["lse_image_slope"]["mean"] == pytest.approx(1.0, abs=1e-6)
    assert full["lme_image_slope"]["mean"] == pytest.approx(0.0, abs=1e-6)
    assert full["beta_spatial_grid"][0] == pytest.approx([0.0] * 4) and full["beta_spatial_grid"][3] == pytest.approx([1.0] * 4)
    assert sigmas["0.9"]["beta"]["mean"] == pytest.approx(0.4, abs=1e-6)
    # A single size gives no fit.
    assert "0.3" not in _only(probe.analyze([_synthetic_record(100, 0.3, 1.0)]))


def test_beta_quantiles_are_quantiles_of_beta():
    """Heterogeneous, asymmetric per-head exponents: q10 < q50 < q90 of beta itself (not of the slope)."""
    probe = _probe_module()
    betas = [0.32, 1.0, 1.8, 0.5, 2.6]
    records = [_synthetic_record(n, 0.6, beta=betas, heads=5) for n in (100, 400, 1000)]
    beta = _only(probe.analyze(records))["0.6"]["beta"]
    expected = torch.quantile(torch.tensor(betas * 2, dtype=torch.float64),
                              torch.tensor([0.1, 0.5, 0.9], dtype=torch.float64))
    assert beta["q10"] == pytest.approx(expected[0].item(), abs=1e-6)
    assert beta["q50"] == pytest.approx(expected[1].item(), abs=1e-6)
    assert beta["q90"] == pytest.approx(expected[2].item(), abs=1e-6)
    assert beta["q10"] < beta["q50"] < beta["q90"]
    assert beta["mean"] == pytest.approx(sum(betas) / len(betas), abs=1e-6)


def test_empty_spatial_cells_are_excluded_not_zero():
    probe = _probe_module()
    spatial = [0.5] * 16
    records = [_synthetic_record(n, 0.6, beta=1.0, spatial_beta=spatial, empty_cells=(5, 6) if n == 1000 else (5,))
               for n in (100, 400, 1000)]
    grid = _only(probe.analyze(records))["0.6"]["beta_spatial_grid"]
    flat = [v for row in grid for v in row]
    assert flat[5] is None and flat[6] == pytest.approx(0.5)  # cell 6 has two supported sizes
    assert all(v == pytest.approx(0.5) for i, v in enumerate(flat) if i != 5)
    json_text = __import__("json").dumps(probe.analyze(records), allow_nan=False)
    assert "NaN" not in json_text


def test_analysis_separates_incompatible_populations():
    probe = _probe_module()
    records = [_synthetic_record(n, 0.6, beta=1.0, operator="a") for n in (100, 1000)]
    records += [_synthetic_record(n, 0.6, beta=0.2, operator="b") for n in (100, 1000)]
    result = probe.analyze(records)
    populations = {p["provenance"]["operator"]: p["sigmas"]["0.6"]["beta"]["mean"] for p in result["populations"]}
    assert populations == {"a": pytest.approx(1.0, abs=1e-6), "b": pytest.approx(0.2, abs=1e-6)}
    stale = dict(records[0], version=1)
    with pytest.raises(ValueError):
        probe.analyze([stale, records[1]])


_ANCHORED = dict(preset="advanced", reference_mode="provided_conditioning", reference=torch.zeros(1, 2, 8),
                 content_strength=0.0, competition_strength=1.0, competition_basis="positive_anchored")


def test_separate_runs_are_never_pooled():
    probe = _probe_module()
    records = []
    for run in ("run-a", "run-b"):
        for n in (100, 1000):
            record = _synthetic_record(n, 0.6, beta=1.0)
            record["meta"]["experiment_id"] = run
            records.append(record)
    assert len(probe.analyze(records)["populations"]) == 2
    a, b = torch.zeros(1, 4, 8), torch.zeros(1, 4, 8)
    b[0, 0, 0] = 1.0
    assert probe.fingerprint([[a, {}]]) == probe.fingerprint([[a.clone(), {}]])
    assert probe.fingerprint([[a, {}]]) != probe.fingerprint([[b, {}]])  # same shape, different content
    assert probe.fingerprint([None, None]) is None


def test_unmeasured_execution_is_the_choice_without_measurement():
    """Measurement makes auto partitioned; the record must compare against the unmeasured choice."""
    from types import SimpleNamespace
    dense = (SimpleNamespace(exact_dense=True),)
    fused = (SimpleNamespace(exact_dense=False),)

    def owner(**kw):
        cfg = asag.ASAGConfig(resolution_diagnostics=True, **kw)
        return SimpleNamespace(asag=cfg, plan=cfg.plan(1, "native"))

    undecomposed = owner(execution="auto", strength=1.5, **dict(_ANCHORED, content_strength=1.0))
    assert undecomposed.plan.needs_partitions  # only because of the measurement
    assert nag._unmeasured_execution(undecomposed, fused, "partitioned") == "backend"
    assert nag._unmeasured_execution(undecomposed, dense, "partitioned") == "partitioned"
    decomposed = owner(execution="auto", strength=1.5, **_ANCHORED)
    assert nag._unmeasured_execution(decomposed, fused, "partitioned") == "partitioned"
    explicit = owner(execution="partitioned_int8", strength=1.5, **dict(_ANCHORED, content_strength=1.0))
    assert nag._unmeasured_execution(explicit, fused, "partitioned_int8") == "partitioned_int8"
    measure_only = owner(execution="partitioned", strength=0.0)
    assert nag._unmeasured_execution(measure_only, fused, "partitioned") == "backend"


def test_probe_measurement_modes():
    probe = _probe_module()
    production = nag.NAGSettings(asag=asag.ASAGConfig(
        strength=2.0, concept_strength=0.0, anchored_fast_path="arithmetic_only", text_attention_gain=1.5,
        execution="partitioned_int8", **_ANCHORED), sigma_start=1.0, sigma_end=0.5)
    # The production operator itself cannot run at strength 0 (arithmetic_only needs an active reference).
    with pytest.raises(ValueError):
        dataclasses.replace(production.asag, strength=0.0)
    native = probe.probe_settings(production, "native_attention")
    cfg = native.asag
    assert (cfg.strength, cfg.concept_strength, cfg.text_attention_gain, cfg.anchored_fast_path,
            cfg.resolution_compensation, cfg.resolution_diagnostics) == (0.0, 0.0, 1.0, "off", 0.0, True)
    assert native.full_window and native.stage_scope == "all"
    kept = probe.probe_settings(production, "production_asag")
    assert kept.asag.strength == 2.0 and kept.asag.anchored_fast_path == "arithmetic_only"
    assert kept.asag.resolution_diagnostics and kept.full_window
    with pytest.raises(ValueError):
        probe.probe_settings(production, "other")


def test_composed_offsets_are_checked_per_block():
    """Cancelling rebalancing and compensation offsets are accepted; the composed offset is what is bounded."""
    from types import SimpleNamespace
    limit = asag.MAX_LOG_ODDS_OFFSET
    cfg = SimpleNamespace(log_gain=20.0, resolution_compensation=1.0)
    owner = SimpleNamespace(asag=cfg, reference_tokens=100,
                            plan=SimpleNamespace(correction=(1.0, 0.5), rebalance=(True, True)))
    nag._check_offsets(owner, 1.0, -15.0, 10)        # |20 - 15| and |10 - 15| are in range
    with pytest.raises(nag.Krea2NAGUnsupported):
        nag._check_offsets(owner, 1.0, 15.0, 10)     # 20 + 15 is not
    owner.plan.rebalance = (False, False)
    nag._check_offsets(owner, 1.0, limit, 10)
    with pytest.raises(nag.Krea2NAGUnsupported):
        nag._check_offsets(owner, 1.0, -(limit + 1e-3), 10)


def test_stage_override_window_is_resolved_before_widening():
    """A diagnostic that widens a role's window must widen the role's own settings."""
    settings = nag.NAGSettings(asag=asag.ASAGConfig(strength=1.0), sigma_start=1.0, sigma_end=0.5,
                               stage_overrides=(nag.StageOverride("final", 0.9, 0.8, resolution_compensation=1.0),))
    naive = dataclasses.replace(settings, stage_scope="all", sigma_start=1.0, sigma_end=0.0)
    assert not naive.for_role("final").contains(0.3)  # the override restores its window
    widened = dataclasses.replace(settings.for_role("final"), stage_scope="all", sigma_start=1.0, sigma_end=0.0)
    role = widened.for_role("final")
    assert role.contains(0.3) and role.asag.resolution_compensation == 1.0


def test_resized_grid_keeps_even_sizes():
    probe = _probe_module()
    assert probe.resized_grid((144, 96), 1.0) == (144, 96)
    assert probe.resized_grid((144, 96), 3.162) == (456, 304)
    assert all(v % 2 == 0 for v in probe.resized_grid((145, 97), 1.37))
    with pytest.raises(ValueError):
        probe._parse_floats("1, x", "scales", 0.1, 8)
    with pytest.raises(ValueError):
        probe._parse_floats("9", "scales", 0.1, 8)
