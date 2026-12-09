"""ASAG continuous competition basis (no ComfyUI).

Expected values come from explicit FP64 softmax attention over concatenated
key sets and closed-form FP64 projection/bound oracles; no expected value is
built with the production decomposition helper it checks.
"""
from __future__ import annotations

import ast
import dataclasses
import importlib.util
import json
import math
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("slrd_krea2_asag_continuous_nag", ROOT / "krea2_nag.py")
nag = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = nag
_spec.loader.exec_module(nag)
ops = nag.ops
asag = nag.asag_config

CONCEPT = torch.zeros(1, 2, 8)
_rng = random.Random(20261207)
ANCHORS = [0.5, 0.625, 0.75, 0.875, 1.0] + [round(_rng.uniform(0.5, 1.0), 6) for _ in range(2)]
WEIGHTS = [(1.0, 1.0), (0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.5, 2.5), (4.0, 0.25)]


# ---------------------------------------------------------------------------
# FP64 oracle
# ---------------------------------------------------------------------------
def _softmax_attend(q, keys, values, bias=None):
    logits = q @ keys.transpose(-1, -2) / math.sqrt(q.shape[-1])
    if bias is not None:
        logits = logits + bias
    weights = torch.softmax(logits, dim=-1)
    return weights @ values, weights


def _oracle(q, ki, vi, kt, vt, kr, vr, log_gain=0.0):
    """B, B_R, I, T, R, p, q with an additive log-gain on every text logit (all FP64)."""
    q, ki, vi, kt, vt, kr, vr = (x.double() for x in (q, ki, vi, kt, vt, kr, vr))
    m = ki.shape[-2]

    def bias(n):
        return torch.cat((torch.zeros(m, dtype=torch.float64), torch.full((n,), log_gain, dtype=torch.float64)))

    joint, w = _softmax_attend(q, torch.cat((ki, kt), -2), torch.cat((vi, vt), -2), bias(kt.shape[-2]))
    joint_ref, w_ref = _softmax_attend(q, torch.cat((ki, kr), -2), torch.cat((vi, vr), -2), bias(kr.shape[-2]))
    image, _ = _softmax_attend(q, ki, vi)
    text, _ = _softmax_attend(q, kt, vt)
    ref, _ = _softmax_attend(q, kr, vr)
    return SimpleNamespace(B=joint, BR=joint_ref, I=image, T=text, R=ref,
                           p=w[..., m:].sum(-1, keepdim=True), q=w_ref[..., m:].sum(-1, keepdim=True))


def _continuous(o, a, content, competition):
    content_term = ((1 - a) * o.p + a * o.q) * (o.T - o.R)
    competition_term = (o.p - o.q) * (a * o.T + (1 - a) * o.R - o.I)
    return content * content_term + competition * competition_term


def _lse(q, keys):
    return torch.logsumexp(q.double() @ keys.double().transpose(-1, -2) / math.sqrt(q.shape[-1]), -1,
                           keepdim=True)


def _case(name, seed=0, lt=4, lr=4):
    g = torch.Generator().manual_seed(seed)
    b, h, n, m, d = 1, 2, 6, 9, 16

    def r(*shape):
        return torch.randn(*shape, generator=g)

    q, ki, vi = r(b, h, n, d), r(b, h, m, d), r(b, h, m, d)
    kt, vt, kr, vr = r(b, h, lt, d), r(b, h, lt, d), r(b, h, lr, d), r(b, h, lr, d)
    if name == "equal":
        kr, vr = kt.clone(), vt.clone()
    elif name == "near_equal":
        kr, vr = kt + 1e-4 * r(*kt.shape), vt.clone()
    elif name == "positive_difference":
        kr = kr * 0.1 - 3.0 * q.mean(-2, keepdim=True).expand(b, h, lr, d)
    elif name == "negative_difference":
        kt = kt * 0.1 - 3.0 * q.mean(-2, keepdim=True).expand(b, h, lt, d)
    elif name == "extreme":
        q = q * 12.0
    return q, ki, vi, kt, vt, kr, vr


CASES = [("random", 4, 4, 0.0), ("equal", 4, 4, 0.0), ("near_equal", 4, 4, 0.0),
         ("positive_difference", 4, 4, 0.0), ("negative_difference", 4, 4, 0.0), ("extreme", 4, 4, 0.0),
         ("unequal_lengths", 2, 11, 0.0), ("gain", 4, 6, math.log(1.7)), ("gain_below_one", 5, 3, math.log(0.6))]


def _inputs(name, lt, lr, log_gain, seed=0):
    case = _case(name, seed=seed, lt=lt, lr=lr)
    q, ki, vi, kt, vt, kr, vr = case
    o = _oracle(*case, log_gain=log_gain)
    lse_i, lse_t, lse_r = _lse(q, ki).float(), _lse(q, kt).float(), _lse(q, kr).float()
    mass, ref_mass = ops.text_mass(lse_t, lse_i, log_gain), ops.text_mass(lse_r, lse_i, log_gain)
    difference = ops.text_mass_difference(lse_t, lse_r, lse_i, log_gain)
    return o, SimpleNamespace(image=o.I.float(), text=o.T.float(), ref=o.R.float(), mass=mass,
                              ref_mass=ref_mass, difference=difference)


def _call(x, content, competition, basis="continuous", anchor=None, diag=None, prefix=None, ref=True):
    return ops.decomposed_contrast(x.image, x.text, x.mass, x.ref if ref else None, x.ref_mass, content,
                                   competition, diag=diag, mass_difference=x.difference, basis=basis,
                                   diag_prefix=prefix, anchor=anchor)


def _scale(o):
    return max(1.0, *(float(t.abs().max()) for t in (o.T, o.R, o.I)))


# ---------------------------------------------------------------------------
# A. Continuous decomposition correctness
# ---------------------------------------------------------------------------
def test_oracle_continuous_identity_is_exact_for_every_anchor():
    o, _ = _inputs("random", 4, 4, 0.0)
    for a in ANCHORS + [0.6, 0.99]:
        content = ((1 - a) * o.p + a * o.q) * (o.T - o.R)
        competition = (o.p - o.q) * (a * o.T + (1 - a) * o.R - o.I)
        assert torch.allclose(content + competition, o.p * (o.T - o.I) - o.q * (o.R - o.I), atol=1e-13)
        assert torch.allclose(content + competition, o.B - o.BR, atol=1e-12)


@pytest.mark.parametrize("name,lt,lr,log_gain", CASES)
@pytest.mark.parametrize("anchor", ANCHORS)
@pytest.mark.parametrize("weights", WEIGHTS)
def test_continuous_contrast_matches_fp64_oracle(name, lt, lr, log_gain, anchor, weights):
    o, x = _inputs(name, lt, lr, log_gain)
    saved = {k: v.clone() for k, v in vars(x).items()}
    expected = _continuous(o, anchor, *weights)
    tol = 2e-6 * _scale(o) * max(1.0, sum(weights))
    for diag in (None, ops.new_diagnostics("cpu")):
        actual = _call(x, *weights, anchor=anchor, diag=diag, prefix=None if diag is None else "global_ref_")
        assert actual.dtype == torch.float32 and torch.isfinite(actual).all()
        assert torch.allclose(actual.double(), expected, atol=tol, rtol=0), (actual.double() - expected).abs().max()
        # Inputs are never modified.
        assert all(torch.equal(getattr(x, k), v) for k, v in saved.items())
    if weights == (1.0, 1.0):
        assert torch.allclose(actual.double(), o.B - o.BR, atol=tol, rtol=0)
    if weights == (0.0, 0.0):
        assert torch.equal(actual, torch.zeros_like(actual))
    if name == "equal":
        assert torch.equal(actual, torch.zeros_like(actual))


@pytest.mark.parametrize("anchor", [0.55, 0.625, 0.75, 0.875, 0.95])
def test_content_mass_and_competition_feature_move_with_the_anchor(anchor):
    o, x = _inputs("random", 4, 4, 0.0)
    content = _call(x, 1.0, 0.0, anchor=anchor)
    expected = ((1 - anchor) * o.p + anchor * o.q) * (o.T - o.R)
    assert torch.allclose(content.double(), expected, atol=2e-6)
    # Neither the symmetric nor the anchored content mass (content changes continuously too).
    for mass in ((o.p + o.q) / 2, o.q):
        assert not torch.allclose(content.double(), mass * (o.T - o.R), atol=1e-5)
    competition = _call(x, 0.0, 1.0, anchor=anchor)
    expected = (o.p - o.q) * (anchor * o.T + (1 - anchor) * o.R - o.I)
    assert torch.allclose(competition.double(), expected, atol=2e-6)
    # The interior competition reads R: it changes when R changes, and R is required.
    other = SimpleNamespace(**dict(vars(x), ref=x.ref + 1.0))
    assert not torch.allclose(_call(other, 0.0, 1.0, anchor=anchor), competition)
    with pytest.raises(TypeError):
        _call(x, 0.0, 1.0, anchor=anchor, ref=False)


def test_continuous_mixture_coefficients_and_diagnostic_ranges():
    o, x = _inputs("positive_difference", 4, 4, 0.0)
    for a, s_content, s_competition in ((0.75, 0.0, 2.0), (0.625, 0.4, 1.3)):
        correction = _continuous(o, a, s_content, s_competition)
        m_a = (1 - a) * o.p + a * o.q
        image = 1 - o.p - s_competition * (o.p - o.q)
        positive = o.p + s_content * m_a + s_competition * a * (o.p - o.q)
        reference = -s_content * m_a + s_competition * (1 - a) * (o.p - o.q)
        assert torch.allclose(image + positive + reference, torch.ones_like(image), atol=1e-12)
        assert torch.allclose(o.B + correction, image * o.I + positive * o.T + reference * o.R, atol=1e-12)
        diag = ops.new_diagnostics("cpu")
        ops.diag_mixture(diag, "global_ref_", x.mass, x.ref_mass, x.difference, s_content, s_competition, a)
        d = {k: diag[i].item() for k, i in ops.DIAG.items()}
        for field, value in (("coefficient", positive), ("image_coefficient", image),
                             ("reference_coefficient", reference)):
            assert math.isclose(d["global_ref_" + field + "_min"], value.min().item(), abs_tol=2e-6), field
            assert math.isclose(d["global_ref_" + field + "_max"], value.max().item(), abs_tol=2e-6), field
        assert d["global_ref_coefficient_samples"] == positive.numel()
        assert d["global_ref_coefficient_outside"] == ((positive < 0) | (positive > 1)).sum().item()
        assert d["concept_ref_reference_coefficient_min"] == math.inf
        assert d["concept_ref_image_coefficient_max"] == -math.inf


def test_continuous_diagnostics_measure_both_endpoint_directions_and_do_not_change_output():
    o, x = _inputs("random", 4, 4, 0.0)
    plain = _call(x, 0.5, 2.0, anchor=0.7)
    diag = ops.new_diagnostics("cpu")
    traced = _call(x, 0.5, 2.0, anchor=0.7, diag=diag, prefix="concept_ref_")
    assert torch.equal(plain, traced)
    d = {k: diag[i].item() for k, i in ops.DIAG.items()}
    own = (o.p - o.q) * (0.7 * o.T + 0.3 * o.R - o.I)
    symmetric = (o.p - o.q) * ((o.T + o.R) / 2 - o.I)
    anchored = (o.p - o.q) * (o.T - o.I)
    assert math.isclose(d["concept_ref_competition_sq"], own.square().sum().item(), rel_tol=1e-5)
    assert math.isclose(d["concept_ref_alternate_competition_sq"], symmetric.square().sum().item(), rel_tol=1e-5)
    assert math.isclose(d["concept_ref_competition_alternate_dot"], (own * symmetric).sum().item(), rel_tol=1e-5)
    assert math.isclose(d["concept_ref_anchored_competition_sq"], anchored.square().sum().item(), rel_tol=1e-5)
    assert math.isclose(d["concept_ref_competition_anchored_dot"], (own * anchored).sum().item(), rel_tol=1e-5)
    content = (0.3 * o.p + 0.7 * o.q) * (o.T - o.R)
    assert math.isclose(d["concept_ref_content_sq"], content.square().sum().item(), rel_tol=1e-5)
    assert d["global_ref_decomposed_elements"] == 0


# ---------------------------------------------------------------------------
# B. Endpoints run the existing arithmetic
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("weights", WEIGHTS)
@pytest.mark.parametrize("endpoint,basis", [(0.5, "symmetric"), (1.0, "positive_anchored")])
def test_continuous_endpoints_are_bitwise_the_existing_bases(weights, endpoint, basis):
    _, x = _inputs("random", 4, 6, math.log(1.3), seed=3)
    for with_diag in (False, True):
        d_old, d_new = ((ops.new_diagnostics("cpu"), ops.new_diagnostics("cpu")) if with_diag else (None, None))
        prefix = "global_ref_" if with_diag else None
        old = _call(x, *weights, basis=basis, diag=d_old, prefix=prefix)
        new = _call(x, *weights, anchor=endpoint, diag=d_new, prefix=prefix)
        assert torch.equal(old, new)
        if with_diag:
            assert torch.equal(d_old, d_new)
    if endpoint == 1.0 and weights[0] == 0.0 and weights[1] != 0.0:
        # The positive-anchored no-reference-value path is kept at the endpoint.
        assert torch.equal(_call(x, *weights, anchor=1.0, ref=False), _call(x, *weights, anchor=1.0))


def test_endpoint_operators_resolve_to_the_existing_bases():
    R = asag.ReferenceOperator
    assert R.resolve("continuous", 0.5, 0.0, 1.0) == R("symmetric", 0.0, 1.0)
    assert R.resolve("continuous", 1.0, 0.0, 1.0) == R("positive_anchored", 0.0, 1.0)
    assert R.resolve("continuous", 1, 0.0, 1.0) == R("positive_anchored", 0.0, 1.0)
    assert R.resolve("continuous", 0.75, 0.0, 1.0) == R("continuous", 0.0, 1.0, 0.75)
    # The anchor is ignored (and not stored) for the other bases.
    assert R.resolve("symmetric", 0.6, 0.0, 1.0) == R("symmetric", 0.0, 1.0)
    assert R.resolve("positive_anchored", 0.9, 0.0, 1.0).anchor is None
    cfg = asag.ASAGConfig(reference_mode="zero_conditioning", content_strength=0.0, competition_basis="continuous",
                          competition_anchor=1.0)
    assert cfg.plan(3, "planner").global_operator == R("positive_anchored", 0.0, 1.0)


# ---------------------------------------------------------------------------
# C. Dual-stream (anchored + symmetric on one reference) versus continuous
# ---------------------------------------------------------------------------
def _bound_oracle(base, correction, normalization, limit=1.0, tau=2.5, alpha=0.25, projection=None):
    b, c = base.double(), correction.double()
    if projection is not None:
        o_ret, p_ret, expansive, contractive = projection
        k = (c * b).sum(-1, keepdim=True) / (b * b).sum(-1, keepdim=True)
        par = k * b
        s = torch.where(k > 0, torch.full_like(k, expansive), torch.full_like(k, contractive))
        c = o_ret * (c - par) + p_ret * s * par
    if normalization == "none":
        return b + c
    if normalization == "legacy_nag":
        guided = b + c
        r = (tau * b.abs().sum(-1, keepdim=True) / guided.abs().sum(-1, keepdim=True)).clamp(max=1.0)
        return (1 - alpha) * b + alpha * r * guided
    order = 1 if normalization == "correction_l1" else 2
    bn, cn = b.norm(p=order, dim=-1, keepdim=True), c.norm(p=order, dim=-1, keepdim=True)
    return b + torch.where(cn > 0, (limit * bn / cn).clamp(max=1.0), torch.ones_like(cn)) * c


DUAL = [(1.0, 1.0), (0.5, 1.5), (1.5, 0.5), (1.0, 1.25), (2.0, 0.0), (0.0, 2.0), (0.3, 0.9)]
SPECS = [
    dict(normalization="correction_l2", limit=1.0, projection=None),
    dict(normalization="correction_l1", limit=0.05, projection=None),          # active clipping
    dict(normalization="correction_l2", limit=0.05, projection=(0.5, 0.0, 1.0, 1.0)),
    dict(normalization="correction_l2", limit=1.0, projection=(1.0, 0.4, 0.5, 1.5)),  # one-sided
    dict(normalization="legacy_nag", tau=1.5, alpha=0.5, projection=None),
    dict(normalization="none", projection=(1.0, 0.7, 1.0, 1.0)),
]


@pytest.mark.parametrize("u,v", DUAL)
@pytest.mark.parametrize("spec", SPECS, ids=lambda s: f"{s['normalization']}-{s.get('limit')}-{s['projection']}")
@pytest.mark.parametrize("w", [1.0, 0.37])
def test_dual_stream_hybrid_equals_single_continuous_reference(u, v, spec, w):
    o, x = _inputs("random", 4, 5, 0.0, seed=11)
    total = u + v
    anchor = (u + v / 2) / total
    if (u, v) == (1.0, 1.0):
        assert total == 2.0 and anchor == 0.75
    # Dual stream as the runtime forms it: each reference's weighted contrast x its coefficient, summed.
    dual = (_call(x, 0.0, 1.0, basis="positive_anchored").mul_(u * w)
            .add_(_call(x, 0.0, 1.0, basis="symmetric").mul_(v * w)))
    single = _call(x, 0.0, 1.0, anchor=anchor).mul_(total * w)
    oracle = total * w * (o.p - o.q) * (anchor * o.T + (1 - anchor) * o.R - o.I)
    tol = 4e-6 * _scale(o) * total
    assert torch.allclose(dual.double(), oracle, atol=tol, rtol=0)
    assert torch.allclose(single.double(), oracle, atol=tol, rtol=0)
    base = o.B.float()
    cspec = ops.CorrectionSpec(normalization=spec["normalization"], limit=spec.get("limit", 1.0),
                               tau=spec.get("tau", 2.5), alpha=spec.get("alpha", 0.25),
                               project=spec["projection"] is not None,
                               **(dict(zip(("orthogonal", "parallel", "expansive", "contractive"), spec["projection"]))
                                  if spec["projection"] else {}))
    out_dual = ops.apply_correction(base.clone(), dual.clone(), cspec)
    out_single = ops.apply_correction(base.clone(), single.clone(), cspec)
    expected = _bound_oracle(base, oracle, spec["normalization"], spec.get("limit", 1.0), spec.get("tau", 2.5),
                             spec.get("alpha", 0.25), spec["projection"])
    assert torch.allclose(out_single.double(), expected, atol=1e-5, rtol=0)
    assert torch.allclose(out_dual.double(), expected, atol=1e-5, rtol=0)
    assert torch.allclose(out_single, out_dual, atol=1e-5, rtol=0)


def test_separately_bounded_corrections_differ_from_the_shared_bound():
    # Guards the contract: one shared bound of the summed correction (not per component).
    o, x = _inputs("random", 4, 5, 0.0, seed=11)
    anchored = _call(x, 0.0, 1.0, basis="positive_anchored")
    symmetric = _call(x, 0.0, 1.0, basis="symmetric")
    base = o.B.float()
    spec = ops.CorrectionSpec(normalization="correction_l2", limit=0.02)
    shared = ops.apply_correction(base.clone(), anchored + symmetric, spec)
    separate = (ops.apply_correction(base.clone(), anchored.clone(), spec)
                + ops.apply_correction(base.clone(), symmetric.clone(), spec) - base)
    single = ops.apply_correction(base.clone(), _call(x, 0.0, 1.0, anchor=0.75).mul_(2.0), spec)
    assert torch.allclose(single, shared, atol=1e-5)
    assert not torch.allclose(single, separate, atol=1e-4)


# ---------------------------------------------------------------------------
# D. Configuration, plan and validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("changes,text", [
    (dict(competition_basis="Continuous"), "competition_basis must be one of"),
    (dict(concept_competition_basis="blend"), "concept_competition_basis must be one of"),
    (dict(competition_anchor=0.49), "competition_anchor"),
    (dict(competition_anchor=1.01), "competition_anchor"),
    (dict(competition_anchor=float("nan")), "competition_anchor"),
    (dict(competition_anchor=float("inf")), "competition_anchor"),
    (dict(competition_anchor=True), "competition_anchor"),
    (dict(competition_anchor="0.75"), "competition_anchor"),
    (dict(concept_competition_anchor=0.0), "concept_competition_anchor"),
])
def test_continuous_fields_are_validated(changes, text):
    with pytest.raises(asag.ASAGUnsupported, match=text):
        asag.ASAGConfig(**changes)
    with pytest.raises(asag.ASAGUnsupported, match=text):
        asag.build_config("advanced", **changes)  # linked (non-widget) values


def test_anchor_range_ends_are_accepted_and_dormant_anchor_adds_no_work():
    for value in (0.5, 1.0):
        asag.ASAGConfig(competition_anchor=value, concept_competition_anchor=value)
    # A continuous basis with neutral weights is the undecomposed contrast: no partitions, backend valid.
    neutral = asag.ASAGConfig(reference_mode="zero_conditioning", competition_basis="continuous",
                              execution="backend", concept_strength=1.0, concept=CONCEPT,
                              concept_decomposition="independent", concept_competition_basis="continuous")
    plan = neutral.plan(3, "planner")
    assert plan.global_operator is None and plan.concept_operator is None and not plan.needs_partitions
    # Anchors on non-continuous bases are ignored.
    cfg = asag.ASAGConfig(reference_mode="zero_conditioning", content_strength=0.0, competition_anchor=0.6)
    assert cfg.global_operator == asag.ReferenceOperator("symmetric", 0.0, 1.0)
    # Zero strength: dormant continuous weights, no global stream.
    off = asag.ASAGConfig(reference_mode="provided_conditioning", strength=0.0, content_strength=0.0,
                          competition_basis="continuous")
    assert off.identity and not off.plan(3, "planner").needs_partitions


def test_continuous_operators_resolve_per_reference():
    R = asag.ReferenceOperator
    inherited = asag.ASAGConfig(reference_mode="zero_conditioning", content_strength=0.0,
                                competition_basis="continuous", competition_anchor=0.8, concept_strength=1.0,
                                concept=CONCEPT, concept_competition_basis="positive_anchored",
                                concept_competition_anchor=0.6)
    plan = inherited.plan(3, "planner")
    assert plan.global_operator == plan.concept_operator == R("continuous", 0.0, 1.0, 0.8)
    independent = asag.ASAGConfig(reference_mode="zero_conditioning", content_strength=0.0,
                                  competition_basis="positive_anchored", concept_strength=1.0, concept=CONCEPT,
                                  concept_decomposition="independent", concept_competition_basis="continuous",
                                  concept_competition_anchor=0.6, concept_content_strength=0.0)
    plan = independent.plan(3, "planner")
    assert plan.global_operator == R("positive_anchored", 0.0, 1.0)
    assert plan.concept_operator == R("continuous", 0.0, 1.0, 0.6)
    image_only = asag.ASAGConfig(reference_mode="image_only", concept_strength=1.0, concept=CONCEPT,
                                 concept_decomposition="independent", concept_competition_basis="continuous",
                                 concept_content_strength=0.0, concept_competition_anchor=0.7)
    plan = image_only.plan(3, "planner")
    assert plan.global_operator is None and plan.concept_operator.anchor == 0.7 and plan.needs_partitions
    # The single-stream production configuration uses one text reference stream only.
    single = asag.ASAGConfig(reference_mode="provided_conditioning", reference=CONCEPT, strength=2.0,
                             content_strength=0.0, competition_basis="continuous", competition_anchor=0.75,
                             normalization="correction_l2", execution="partitioned_int8")
    plan = single.plan(28, "planner")
    assert plan.needs_global_text and not plan.needs_concept and plan.needs_partitions
    assert plan.global_operator == R("continuous", 0.0, 1.0, 0.75)
    assert "competition_basis=continuous competition_anchor=0.75" in single.describe()


def test_active_continuous_decomposition_is_rejected_on_backend_routes():
    for execution in ("backend", "backend_key_bias"):
        with pytest.raises(asag.ASAGUnsupported, match="need partition statistics"):
            asag.ASAGConfig(reference_mode="zero_conditioning", content_strength=0.0, competition_basis="continuous",
                            execution=execution)
        with pytest.raises(asag.ASAGUnsupported, match="concept content/competition weights"):
            asag.ASAGConfig(reference_mode="image_only", concept_strength=1.0, concept=CONCEPT,
                            concept_decomposition="independent", concept_competition_basis="continuous",
                            concept_content_strength=0.0, execution=execution)
    cfg = asag.ASAGConfig(reference_mode="zero_conditioning", content_strength=0.0, competition_basis="continuous")
    with pytest.raises(nag.Krea2NAGUnsupported, match="partitioned execution"):
        nag._check_sol_plan(cfg, cfg.plan(3, "planner"), [SimpleNamespace(kind="sol_krea2")],
                            (("global", CONCEPT),))


def test_coefficient_bounds_are_unchanged_by_the_anchor():
    for anchor in (0.5, 0.75, 1.0):
        cfg = asag.ASAGConfig(reference_mode="zero_conditioning", strength=30.0, content_strength=4.0,
                              competition_basis="continuous", competition_anchor=anchor, block_selection="1:10")
        with pytest.raises(asag.ASAGUnsupported, match="x decomposition weight 4 exceeds"):
            cfg.plan(3, "planner")


def test_presets_pin_the_continuous_fields():
    widgets = dict(competition_basis="continuous", competition_anchor=0.6, concept_competition_basis="continuous",
                   concept_competition_anchor=0.9, content_strength=0.0)
    for preset in ("legacy_nag", "direct_semantic", "semantic_rebalance", "projected_semantic"):
        cfg = asag.build_config(preset, **widgets)
        assert (cfg.competition_basis, cfg.competition_anchor, cfg.concept_competition_basis,
                cfg.concept_competition_anchor) == ("symmetric", 0.75, "symmetric", 0.75)
    matched = asag.build_config("matched_prompt", reference_conditioning=[[torch.zeros(1, 2, 8), {}]], **widgets)
    assert (matched.competition_basis, matched.competition_anchor) == ("continuous", 0.6)
    assert (matched.concept_competition_basis, matched.concept_competition_anchor) == ("symmetric", 0.75)
    advanced = asag.build_config("advanced", reference_mode="zero_conditioning", **widgets)
    assert advanced.global_operator == asag.ReferenceOperator("continuous", 0.0, 1.0, 0.6)


def _settings_node():
    source = ast.parse((ROOT / "asag_nodes.py").read_text())
    body = [n for n in source.body if (isinstance(n, ast.ClassDef) and n.name == "Krea2ASAGSettings")
            or (isinstance(n, ast.FunctionDef) and n.name == "build_settings")]
    namespace = {"krea2_asag": asag, "krea2_nag": nag, "ops": ops, "ASAG_TYPE": "KREA2_ASAG"}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(ROOT / "asag_nodes.py"), "exec"), namespace)
    return namespace["Krea2ASAGSettings"]()


def test_saved_33_slot_and_api_workflows_keep_their_configuration():
    node = _settings_node()
    schema = node.INPUT_TYPES()
    optional = list(schema["optional"])
    assert optional[-9:-6] == ["competition_anchor", "concept_competition_anchor", "anchored_fast_path"]
    assert len(schema["required"]) + len(optional[2:-9]) == 33
    assert schema["optional"]["competition_basis"][0] == ["symmetric", "positive_anchored", "continuous"]
    for name in ("competition_anchor", "concept_competition_anchor"):
        spec = schema["optional"][name][1]
        assert (spec["default"], spec["min"], spec["max"], spec["step"]) == (0.75, 0.5, 1.0, 0.0001)
        # The documented anchors (0.625, 0.6875, 0.8125, 0.875) are whole multiples of the step.
        assert all(abs(round(v / spec["step"]) * spec["step"] - v) < 1e-12 for v in (0.625, 0.6875, 0.8125, 0.875))
    (inputs,) = [n["inputs"] for n in json.loads((ROOT / "workflows" / "krea2-asag.api.json").read_text()).values()
                 if n["class_type"] == "Krea2ASAGSettings"]
    production = dict(inputs, preset="advanced", reference_mode="provided_conditioning", strength=1.0,
                      reference_conditioning=[[torch.zeros(1, 2, 8), {}]], concept_strength=1.0,
                      concept_conditioning=[[torch.zeros(1, 2, 8), {}]], content_strength=0.0,
                      competition_basis="positive_anchored", concept_decomposition="independent",
                      concept_competition_basis="symmetric", concept_content_strength=0.0,
                      execution="partitioned_int8", normalization="correction_l2")
    old, = node.build(**production)  # a 33-slot workflow: no anchor widgets
    explicit, = node.build(**production, competition_anchor=0.75, concept_competition_anchor=0.75)
    for field in dataclasses.fields(old.asag):
        if field.name not in ("reference", "concept"):
            assert getattr(old.asag, field.name) == getattr(explicit.asag, field.name), field.name
    assert old.asag.global_operator == asag.ReferenceOperator("positive_anchored", 0.0, 1.0)
    assert old.asag.concept_operator == asag.ReferenceOperator("symmetric", 0.0, 1.0)
