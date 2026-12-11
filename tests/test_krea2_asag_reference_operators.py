"""ASAG reference operators: competition bases, independent concept operator (no ComfyUI).

The decomposition oracle below is written from explicit FP64 softmax over
concatenated key sets; it does not call the production helpers it checks.
"""
from __future__ import annotations

import ast
import dataclasses
import importlib.util
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("slrd_krea2_asag_reference_operators_nag", ROOT / "krea2_nag.py")
nag = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = nag
_spec.loader.exec_module(nag)
ops = nag.ops
asag = nag.asag_config

BASES = ("symmetric", "positive_anchored")
EXISTING_WIDGETS = [
    "preset", "enabled", "strength", "reference_mode", "normalization", "correction_limit", "nag_tau",
    "nag_alpha", "text_attention_gain", "execution", "projection_enabled", "orthogonal_retention",
    "parallel_retention", "concept_strength", "text_residual_enabled", "text_residual_strength",
    "text_residual_blocks", "sigma_start", "sigma_end", "sigma_schedule", "stage_scope",
    "refinement_strength_scale", "block_selection", "diagnostics", "expansive_retention",
    "contractive_retention", "content_strength", "competition_strength",
]
NEW_WIDGETS = ["competition_basis", "concept_decomposition", "concept_competition_basis",
               "concept_content_strength", "concept_competition_strength"]


# ---------------------------------------------------------------------------
# Independent FP64 oracle
# ---------------------------------------------------------------------------
def _attend(q, keys, values):
    """Explicit FP64 softmax attention of q over one concatenated key set."""
    logits = q @ keys.transpose(-1, -2) / math.sqrt(q.shape[-1])
    weights = torch.softmax(logits, dim=-1)
    return weights @ values, weights


def _oracle(q, ki, vi, kt, vt, kr, vr):
    """B, B_R, I, T, R, p, q from joint and per-set softmax (all FP64)."""
    q, ki, vi, kt, vt, kr, vr = (x.double() for x in (q, ki, vi, kt, vt, kr, vr))
    m = ki.shape[-2]
    joint, w = _attend(q, torch.cat((ki, kt), -2), torch.cat((vi, vt), -2))
    joint_ref, w_ref = _attend(q, torch.cat((ki, kr), -2), torch.cat((vi, vr), -2))
    image, _ = _attend(q, ki, vi)
    text, _ = _attend(q, kt, vt)
    ref, _ = _attend(q, kr, vr)
    p = w[..., m:].sum(-1, keepdim=True)
    q_mass = w_ref[..., m:].sum(-1, keepdim=True)
    return SimpleNamespace(B=joint, BR=joint_ref, I=image, T=text, R=ref, p=p, q=q_mass)


def _expected(o, basis, content, competition):
    if basis == "symmetric":
        content_term = (o.p + o.q) / 2 * (o.T - o.R)
        competition_term = (o.p - o.q) * ((o.T + o.R) / 2 - o.I)
    else:
        content_term = o.q * (o.T - o.R)
        competition_term = (o.p - o.q) * (o.T - o.I)
    return content * content_term + competition * competition_term


def _lse(q, keys):
    return torch.logsumexp(q.double() @ keys.double().transpose(-1, -2) / math.sqrt(q.shape[-1]), -1,
                           keepdim=True)


def _case(name, seed=0, lt=4, lr=4):
    g = torch.Generator().manual_seed(seed)
    b, h, n, m, d = 1, 2, 6, 9, 16

    def r(*shape, scale=1.0):
        return torch.randn(*shape, generator=g) * scale

    q, ki, vi = r(b, h, n, d), r(b, h, m, d), r(b, h, m, d)
    kt, vt = r(b, h, lt, d), r(b, h, lt, d)
    kr, vr = r(b, h, lr, d), r(b, h, lr, d)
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
    elif name == "unequal_lengths":
        pass  # lt != lr from the caller
    return q, ki, vi, kt, vt, kr, vr


CASES = [("random", 4, 4), ("equal", 4, 4), ("near_equal", 4, 4), ("positive_difference", 4, 4),
         ("negative_difference", 4, 4), ("extreme", 4, 4), ("unequal_lengths", 2, 11)]
WEIGHTS = [(1.0, 1.0), (0.0, 1.0), (1.0, 0.0), (0.0, 0.0), (0.5, 2.5), (4.0, 0.25)]


def _fp32_inputs(case):
    """Production inputs: FP32 partition outputs, masses and the cancellation-free difference."""
    q, ki, vi, kt, vt, kr, vr = case
    o = _oracle(*case)
    lse_i, lse_t, lse_r = _lse(q, ki).float(), _lse(q, kt).float(), _lse(q, kr).float()
    mass, ref_mass = ops.text_mass(lse_t, lse_i), ops.text_mass(lse_r, lse_i)
    difference = ops.text_mass_difference(lse_t, lse_r, lse_i)
    return o, o.I.float(), o.T.float(), o.R.float(), mass, ref_mass, difference


def test_oracle_partition_identities_hold():
    o = _oracle(*_case("random"))
    assert torch.allclose(o.B, o.I + o.p * (o.T - o.I), atol=1e-12)
    assert torch.allclose(o.BR, o.I + o.q * (o.R - o.I), atol=1e-12)
    for basis in BASES:
        assert torch.allclose(_expected(o, basis, 1.0, 1.0), o.B - o.BR, atol=1e-12)


@pytest.mark.parametrize("name,lt,lr", CASES)
@pytest.mark.parametrize("basis", BASES)
@pytest.mark.parametrize("weights", WEIGHTS)
def test_decomposed_contrast_matches_fp64_oracle(name, lt, lr, basis, weights):
    o, image, text, ref, mass, ref_mass, difference = _fp32_inputs(_case(name, lt=lt, lr=lr))
    content, competition = weights
    expected = _expected(o, basis, content, competition)
    for diag in (None, ops.new_diagnostics("cpu")):
        actual = ops.decomposed_contrast(image, text, mass, ref_text=ref, ref_mass=ref_mass, content=content,
                                         competition=competition, diag=diag, mass_difference=difference,
                                         basis=basis, diag_prefix=None if diag is None else "global_ref_")
        assert actual.dtype == torch.float32 and torch.isfinite(actual).all()
        scale = max(1.0, o.T.abs().max().item(), o.R.abs().max().item(), o.I.abs().max().item())
        assert torch.allclose(actual.double(), expected, atol=2e-6 * scale * max(1.0, content + competition),
                              rtol=0), (actual.double() - expected).abs().max()
    if weights == (1.0, 1.0):
        # Either basis sums to the exact contrast B - B_R.
        assert torch.allclose(actual.double(), o.B - o.BR, atol=2e-6 * scale, rtol=0)
    if weights == (0.0, 0.0):
        assert torch.equal(actual, torch.zeros_like(actual))
    if name == "equal":
        # Identical reference conditioning: p == q exactly and T == R, so every term vanishes.
        assert torch.equal(difference, torch.zeros_like(difference))
        assert torch.equal(actual, torch.zeros_like(actual))


@pytest.mark.parametrize("name,lt,lr", CASES)
def test_mass_difference_matches_oracle_with_relative_accuracy(name, lt, lr):
    q, ki, vi, kt, vt, kr, vr = _case(name, lt=lt, lr=lr)
    lse_i, lse_t, lse_r = _lse(q, ki).float(), _lse(q, kt).float(), _lse(q, kr).float()
    difference = ops.text_mass_difference(lse_t, lse_r, lse_i)
    assert torch.isfinite(difference).all()
    # Exact difference of the masses the FP32 LSE inputs define (FP64 evaluation).
    given = torch.sigmoid((lse_t.double() - lse_i.double())) - torch.sigmoid(lse_r.double() - lse_i.double())
    assert torch.equal(torch.sign(difference.double()), torch.sign(given))
    live = given.abs() > 1e-30
    rel = ((difference.double() - given).abs() / given.abs().clamp_min(1e-300))[live]
    assert rel.numel() == 0 or rel.max() < 1e-5, rel.max()
    # Against the FP64 oracle masses (exact LSEs), the error is the FP32 rounding of the LSE inputs.
    o = _oracle(q, ki, vi, kt, vt, kr, vr)
    assert torch.allclose(difference.double(), o.p - o.q, atol=1e-6, rtol=0)
    if name == "near_equal":
        naive = ops.text_mass(lse_t, lse_i) - ops.text_mass(lse_r, lse_i)
        naive_rel = ((naive.double() - given).abs() / given.abs().clamp_min(1e-300))[live]
        assert rel.max() < naive_rel.max()


def test_anchored_competition_is_invariant_to_reference_values_symmetric_is_not():
    _, image, text, ref, mass, ref_mass, difference = _fp32_inputs(_case("random"))
    other_ref = torch.randn_like(ref) * 3.0
    for weights in ((0.0, 1.0), (0.0, 2.5)):
        anchored = [ops.decomposed_contrast(image, text, mass, r, ref_mass, *weights, mass_difference=difference,
                                            basis="positive_anchored") for r in (ref, other_ref, None)]
        assert torch.equal(anchored[0], anchored[1]) and torch.equal(anchored[0], anchored[2])
        symmetric = [ops.decomposed_contrast(image, text, mass, r, ref_mass, *weights, mass_difference=difference)
                     for r in (ref, other_ref)]
        assert not torch.allclose(symmetric[0], symmetric[1])
    # With p, q, T and I fixed, the anchored competition is (p - q)(T - I) for any R.
    expected = difference * (text - image)
    assert torch.allclose(anchored[0], 2.5 * expected, atol=1e-6)


def test_anchored_content_uses_the_reference_mass():
    _, image, text, ref, mass, ref_mass, difference = _fp32_inputs(_case("random"))
    other_mass = torch.rand_like(mass)
    anchored = [ops.decomposed_contrast(image, text, m, ref, ref_mass, 1.0, 0.0, basis="positive_anchored")
                for m in (mass, other_mass)]
    assert torch.equal(anchored[0], anchored[1])
    assert torch.allclose(anchored[0], ref_mass * (text - ref), atol=1e-7)
    symmetric = [ops.decomposed_contrast(image, text, m, ref, ref_mass, 1.0, 0.0) for m in (mass, other_mass)]
    assert not torch.allclose(symmetric[0], symmetric[1])


@pytest.mark.parametrize("strength", [0.25, 1.0, 3.0])
def test_effective_coefficient_identity_and_diagnostic_range(strength):
    o, image, text, ref, mass, ref_mass, difference = _fp32_inputs(_case("positive_difference"))
    # B + s (p - q)(T - I) == I + (p + s (p - q))(T - I): unclamped extrapolated coefficient.
    a = o.p + strength * (o.p - o.q)
    competition = _expected(o, "positive_anchored", 0.0, 1.0)
    assert torch.allclose(o.B + strength * competition, o.I + a * (o.T - o.I), atol=1e-12)
    diag = ops.new_diagnostics("cpu")
    ops.diag_coefficient(diag, "concept_ref_", mass, difference, strength)
    d = {name: diag[i].item() for name, i in ops.DIAG.items()}
    assert d["concept_ref_coefficient_samples"] == a.numel()
    assert math.isclose(d["concept_ref_coefficient_min"], a.min().item(), abs_tol=1e-6)
    assert math.isclose(d["concept_ref_coefficient_max"], a.max().item(), abs_tol=1e-6)
    assert d["concept_ref_coefficient_outside"] == ((a < 0) | (a > 1)).sum().item()
    # The other reference's range fields stay at their empty-population sentinels.
    assert d["global_ref_coefficient_min"] == math.inf and d["global_ref_coefficient_max"] == -math.inf


def test_reference_diagnostics_match_oracle_and_leave_output_unchanged():
    o, image, text, ref, mass, ref_mass, difference = _fp32_inputs(_case("random"))
    plain = ops.decomposed_contrast(image, text, mass, ref, ref_mass, 0.5, 2.0, mass_difference=difference,
                                    basis="positive_anchored")
    diag = ops.new_diagnostics("cpu")
    with_diag = ops.decomposed_contrast(image, text, mass, ref, ref_mass, 0.5, 2.0, diag=diag,
                                        mass_difference=difference, basis="positive_anchored",
                                        diag_prefix="global_ref_")
    assert torch.equal(plain, with_diag)
    ops.diag_masses(diag, "global_ref_", mass, ref_mass, difference)
    d = {name: diag[i].item() for name, i in ops.DIAG.items()}
    anchored = (o.p - o.q) * (o.T - o.I)
    symmetric = (o.p - o.q) * ((o.T + o.R) / 2 - o.I)
    assert math.isclose(d["global_ref_competition_sq"], anchored.square().sum().item(), rel_tol=1e-5)
    assert math.isclose(d["global_ref_alternate_competition_sq"], symmetric.square().sum().item(), rel_tol=1e-5)
    assert math.isclose(d["global_ref_competition_alternate_dot"], (anchored * symmetric).sum().item(),
                        rel_tol=1e-5)
    assert math.isclose(d["global_ref_content_sq"], (o.q * (o.T - o.R)).square().sum().item(), rel_tol=1e-5)
    assert d["global_ref_mass_samples"] == o.p.numel()
    assert math.isclose(d["global_ref_p_sum"], o.p.sum().item(), rel_tol=1e-6)
    assert math.isclose(d["global_ref_q_sum"], o.q.sum().item(), rel_tol=1e-6)
    exact = o.p - o.q
    assert d["global_ref_diff_positive"] == (exact > 0).sum().item()
    assert d["global_ref_diff_negative"] == (exact < 0).sum().item()
    assert d["concept_ref_mass_samples"] == 0


# ---------------------------------------------------------------------------
# The symmetric basis is bitwise the earlier implementation
# ---------------------------------------------------------------------------
def _frozen_symmetric(image, text, mass, ref_text, ref_mass, content, competition, diag=None,
                      mass_difference=None):
    """The symmetric decomposition as released before the basis option (verbatim arithmetic)."""
    D = ops.DIAG
    difference = mass - ref_mass if mass_difference is None else mass_difference
    if diag is None:
        if content == 0.0:
            return text.add(ref_text).mul_(0.5).sub_(image).mul_(difference).mul_(competition)
        if competition == 0.0:
            return (text - ref_text).mul_(mass.add(ref_mass).mul_(0.5)).mul_(content)
    content_term = (text - ref_text).mul_(mass.add(ref_mass).mul_(0.5))
    competition_term = text.add(ref_text).mul_(0.5).sub_(image).mul_(difference)
    if diag is not None:
        diag[D["content_sq"]] += ops.sq_sum(content_term)
        diag[D["competition_sq"]] += ops.sq_sum(competition_term)
        diag[D["content_competition"]] += (content_term * competition_term).sum(-1).double().sum()
        diag[D["decomposed_samples"]] += content_term.numel()
    if content != 1.0:
        content_term.mul_(content)
    return content_term.add_(competition_term, alpha=competition)


POOLED = ("content_sq", "competition_sq", "content_competition", "decomposed_samples")


@pytest.mark.parametrize("weights", WEIGHTS)
@pytest.mark.parametrize("use_difference", [False, True])
def test_symmetric_basis_is_bitwise_the_previous_operator(weights, use_difference):
    _, image, text, ref, mass, ref_mass, difference = _fp32_inputs(_case("random", seed=5))
    kwargs = dict(mass_difference=difference if use_difference else None)
    for with_diag in (False, True):
        old_diag, new_diag = (ops.new_diagnostics("cpu"), ops.new_diagnostics("cpu")) if with_diag else (None, None)
        old = _frozen_symmetric(image, text, mass, ref, ref_mass, *weights, diag=old_diag, **kwargs)
        new = ops.decomposed_contrast(image, text, mass, ref, ref_mass, *weights, diag=new_diag, **kwargs)
        assert torch.equal(old, new)
        if with_diag:
            for name in POOLED:
                assert torch.equal(old_diag[ops.DIAG[name]], new_diag[ops.DIAG[name]]), name


def test_decomposed_contrast_rejects_unknown_basis():
    _, image, text, ref, mass, ref_mass, _ = _fp32_inputs(_case("random"))
    with pytest.raises(ValueError, match="basis"):
        ops.decomposed_contrast(image, text, mass, ref, ref_mass, 1.0, 0.0, basis="anchored")


# ---------------------------------------------------------------------------
# Projection and bound applied to an anchored correction (independent oracle)
# ---------------------------------------------------------------------------
def _correction_oracle(base, correction, normalization, limit, project, o_ret, p_ret, expansive, contractive):
    b, c = base.double(), correction.double()
    if project:
        k = (c * b).sum(-1, keepdim=True) / (b * b).sum(-1, keepdim=True)
        parallel = k * b
        s = torch.where(k > 0, torch.full_like(k, expansive), torch.full_like(k, contractive))
        c = o_ret * (c - parallel) + p_ret * s * parallel
    order = 1 if normalization == "correction_l1" else 2
    bn, cn = b.norm(p=order, dim=-1, keepdim=True), c.norm(p=order, dim=-1, keepdim=True)
    r = torch.where(cn > 0, (limit * bn / cn).clamp(max=1.0), torch.ones_like(cn))
    return b + r * c


@pytest.mark.parametrize("normalization", ["correction_l1", "correction_l2"])
@pytest.mark.parametrize("projection", [None, (1.0, 1.0, 1.0, 1.0), (0.5, 0.0, 1.0, 1.0), (1.0, 1.0, 0.0, 1.0)])
@pytest.mark.parametrize("limit", [0.05, 1.0])
def test_anchored_correction_through_projection_and_bound(normalization, projection, limit):
    o, image, text, ref, mass, ref_mass, difference = _fp32_inputs(_case("random", seed=7))
    correction = ops.decomposed_contrast(image, text, mass, None, ref_mass, 0.0, 1.5, mass_difference=difference,
                                         basis="positive_anchored")
    base = o.B.float()
    project = projection is not None
    o_ret, p_ret, expansive, contractive = projection or (1.0, 1.0, 1.0, 1.0)
    spec = ops.CorrectionSpec(normalization=normalization, limit=limit, project=project, orthogonal=o_ret,
                              parallel=p_ret, expansive=expansive, contractive=contractive)
    actual = ops.apply_correction(base.clone(), correction.clone(), spec)
    expected = _correction_oracle(base, correction, normalization, limit, project, o_ret, p_ret, expansive,
                                  contractive)
    assert torch.allclose(actual.double(), expected, atol=5e-6, rtol=0), (actual.double() - expected).abs().max()


# ---------------------------------------------------------------------------
# Configuration, plan and presets
# ---------------------------------------------------------------------------
CONCEPT = torch.zeros(1, 2, 8)


@pytest.mark.parametrize("changes,text", [
    (dict(competition_basis="anchored"), "competition_basis must be one of"),
    (dict(concept_competition_basis=""), "concept_competition_basis must be one of"),
    (dict(concept_decomposition="separate"), "concept_decomposition must be one of"),
    (dict(concept_content_strength=-0.05), "concept_content_strength"),
    (dict(concept_content_strength=4.05), "concept_content_strength"),
    (dict(concept_competition_strength=float("nan")), "concept_competition_strength"),
    (dict(concept_competition_strength=True), "concept_competition_strength"),
])
def test_new_fields_are_validated(changes, text):
    with pytest.raises(asag.ASAGUnsupported, match=text):
        asag.ASAGConfig(**changes)
    # Linked (non-widget) inputs go through the same validation.
    with pytest.raises(asag.ASAGUnsupported, match=text):
        asag.build_config("advanced", **changes)


def test_defaults_are_symmetric_and_inherited():
    cfg = asag.ASAGConfig()
    assert (cfg.competition_basis, cfg.concept_decomposition, cfg.concept_competition_basis,
            cfg.concept_content_strength, cfg.concept_competition_strength) == (
        "symmetric", "inherit", "symmetric", 1.0, 1.0)
    inherited = asag.ASAGConfig(reference_mode="zero_conditioning", content_strength=0.0,
                                competition_basis="positive_anchored", concept_strength=1.0, concept=CONCEPT,
                                concept_competition_basis="symmetric", concept_content_strength=3.0)
    # inherit ignores the concept_* operator fields.
    assert inherited.concept_operator == inherited.global_operator == asag.ReferenceOperator(
        "positive_anchored", 0.0, 1.0)


def test_global_weights_need_a_consumer_and_partition_statistics():
    # Independent concept operator does not consume the global weights.
    with pytest.raises(asag.ASAGUnsupported, match="concept_decomposition=inherit"):
        asag.ASAGConfig(reference_mode="image_only", content_strength=0.0, concept_strength=1.0, concept=CONCEPT,
                        concept_decomposition="independent")
    asag.ASAGConfig(reference_mode="image_only", content_strength=0.0, concept_strength=1.0, concept=CONCEPT)
    # A disabled global contrast (strength 0) leaves its weights dormant: accepted, no global stream,
    # and partitions only for the independent concept operator.
    for mode in asag.REFERENCE_MODES:
        isolated = asag.ASAGConfig(reference_mode=mode, strength=0.0, content_strength=0.0, competition_strength=1.0,
                                   concept_strength=1.0, concept=CONCEPT, concept_decomposition="independent",
                                   concept_content_strength=1.0, concept_competition_strength=0.0)
        assert not isolated.global_contrast and not isolated.global_decomposition_active
        plan = isolated.plan(3, "planner")
        assert plan.global_operator is None and not plan.needs_global_text and not plan.needs_image_only
        assert plan.concept_operator == asag.ReferenceOperator("symmetric", 1.0, 0.0) and plan.needs_partitions
        neutral_concept = asag.ASAGConfig(reference_mode=mode, strength=0.0, content_strength=0.0,
                                          concept_strength=1.0, concept=CONCEPT,
                                          concept_decomposition="independent", execution="backend")
        assert not neutral_concept.plan(3, "planner").needs_partitions
        assert asag.ASAGConfig(reference_mode=mode, strength=0.0, content_strength=0.0).identity
    with pytest.raises(asag.ASAGUnsupported, match="concept content/competition weights other than 1 need partition"):
        asag.ASAGConfig(reference_mode="image_only", concept_strength=1.0, concept=CONCEPT, execution="backend",
                        concept_decomposition="independent", concept_content_strength=0.0)
    with pytest.raises(asag.ASAGUnsupported, match="content_strength/competition_strength other than 1 need"):
        asag.ASAGConfig(reference_mode="zero_conditioning", content_strength=0.0, execution="backend_key_bias")
    # A basis alone (neutral weights) is the undecomposed contrast: backend stays valid.
    neutral = asag.ASAGConfig(reference_mode="zero_conditioning", competition_basis="positive_anchored",
                              execution="backend", concept_strength=1.0, concept=CONCEPT,
                              concept_decomposition="independent", concept_competition_basis="positive_anchored")
    assert not neutral.decomposition_active and not neutral.needs_partitions


def test_coefficient_bounds_use_each_references_own_weights():
    # Independent concept weight 1: concept 30 x 10 = 300 is in range although the global weight is 4.
    independent = asag.ASAGConfig(reference_mode="zero_conditioning", strength=1.0, content_strength=4.0,
                                  concept_strength=30.0, concept=CONCEPT, concept_decomposition="independent",
                                  block_selection="1:10")
    independent.plan(3, "planner")
    # Inherited, the concept contrast carries the global weight 4: 30 x 10 x 4 = 1200.
    inherited = asag.ASAGConfig(reference_mode="zero_conditioning", strength=1.0, content_strength=4.0,
                                concept_strength=30.0, concept=CONCEPT, block_selection="1:10")
    with pytest.raises(asag.ASAGUnsupported, match="^concept_strength 30 x block 1 multiplier 10 x stage "
                                                   "multiplier 1 x decomposition weight 4 exceeds"):
        inherited.plan(3, "planner")
    # Independent concept weight 4 in a highres stage: 30 x 3 x 4 x 4 = 1440 (planner: 360).
    highres = asag.ASAGConfig(reference_mode="image_only", strength=1.0, concept_strength=30.0, concept=CONCEPT,
                              concept_decomposition="independent", concept_competition_strength=4.0,
                              block_selection="1:3", refinement_strength_scale=4.0)
    highres.plan(3, "planner")
    with pytest.raises(asag.ASAGUnsupported, match="^concept_strength 30 x block 1 multiplier 3 x stage "
                                                   "multiplier 4 x decomposition weight 4 exceeds"):
        highres.plan(3, "highres")


def _plan(**changes):
    return asag.ASAGConfig(**changes).plan(3, "planner")


def test_plan_resolves_operators_and_partitions_per_reference():
    plan = _plan(reference_mode="zero_conditioning", content_strength=0.0, competition_basis="positive_anchored")
    assert plan.global_operator == asag.ReferenceOperator("positive_anchored", 0.0, 1.0)
    assert plan.concept_operator is None and plan.needs_partitions
    # Decomposed independent concept with an image_only global contrast.
    plan = _plan(reference_mode="image_only", concept_strength=1.0, concept=CONCEPT,
                 concept_decomposition="independent", concept_competition_basis="positive_anchored",
                 concept_content_strength=1.0, concept_competition_strength=0.0)
    assert plan.global_operator is None and plan.needs_partitions
    assert plan.concept_operator == asag.ReferenceOperator("positive_anchored", 1.0, 0.0)
    assert plan.operator("global") is None and plan.operator("concept") is plan.concept_operator
    # Decomposed global, neutral independent concept: only the global contrast is decomposed.
    plan = _plan(reference_mode="zero_conditioning", content_strength=0.0, concept_strength=1.0, concept=CONCEPT,
                 concept_decomposition="independent")
    assert plan.global_operator is not None and plan.concept_operator is None
    # Neutral weights in a non-default basis: no partitions.
    plan = _plan(reference_mode="zero_conditioning", competition_basis="positive_anchored", concept_strength=1.0,
                 concept=CONCEPT, concept_decomposition="independent",
                 concept_competition_basis="positive_anchored")
    assert plan.global_operator is None and plan.concept_operator is None and not plan.needs_partitions
    # Dormant independent weights (concept_strength 0) add no work.
    plan = _plan(reference_mode="image_only", concept_decomposition="independent", concept_content_strength=0.0)
    assert plan.concept_operator is None and not plan.needs_partitions and not plan.needs_concept


def test_identity_detection_per_reference():
    zero_global = asag.ASAGConfig(reference_mode="zero_conditioning", content_strength=0.0,
                                  competition_strength=0.0, competition_basis="positive_anchored")
    assert zero_global.identity
    zero_concept = asag.ASAGConfig(strength=0.0, concept_strength=1.0, concept=CONCEPT,
                                   concept_decomposition="independent", concept_content_strength=0.0,
                                   concept_competition_strength=0.0)
    assert zero_concept.identity
    # Zero global weights do not silence an independent concept contrast.
    live_concept = asag.ASAGConfig(reference_mode="zero_conditioning", content_strength=0.0,
                                   competition_strength=0.0, concept_strength=1.0, concept=CONCEPT,
                                   concept_decomposition="independent", concept_content_strength=0.0)
    assert not live_concept.identity and not live_concept.global_contrast and live_concept.concept_contrast
    plan = live_concept.plan(3, "planner")
    assert not any(plan.global_contrast) and all(plan.concept_contrast)


def test_presets_pin_the_reference_operator_defaults():
    widgets = dict(competition_basis="positive_anchored", concept_decomposition="independent",
                   concept_competition_basis="positive_anchored", concept_content_strength=0.0,
                   concept_competition_strength=2.0, content_strength=0.0)
    for preset in ("legacy_nag", "direct_semantic", "semantic_rebalance", "projected_semantic"):
        cfg = asag.build_config(preset, **widgets)
        assert (cfg.competition_basis, cfg.content_strength, cfg.competition_strength, cfg.concept_decomposition,
                cfg.concept_competition_basis, cfg.concept_content_strength,
                cfg.concept_competition_strength) == ("symmetric", 1.0, 1.0, "inherit", "symmetric", 1.0, 1.0)
    matched = asag.build_config("matched_prompt", reference_conditioning=[[torch.zeros(1, 2, 8), {}]], **widgets)
    # matched_prompt: global operator from the widgets, concept fields pinned.
    assert (matched.competition_basis, matched.content_strength, matched.competition_strength) == (
        "positive_anchored", 0.0, 1.0)
    assert (matched.concept_decomposition, matched.concept_competition_basis, matched.concept_content_strength,
            matched.concept_competition_strength) == ("inherit", "symmetric", 1.0, 1.0)
    advanced = asag.build_config("advanced", reference_mode="zero_conditioning", **widgets)
    assert advanced.concept_operator == asag.ReferenceOperator("positive_anchored", 0.0, 2.0)
    assert advanced.global_operator == asag.ReferenceOperator("positive_anchored", 0.0, 1.0)


def test_describe_names_the_operators():
    cfg = asag.ASAGConfig(reference_mode="zero_conditioning", competition_basis="positive_anchored",
                          content_strength=0.0, concept_strength=1.0, concept=CONCEPT,
                          concept_decomposition="independent", concept_content_strength=0.5)
    text = cfg.describe()
    assert "competition_basis=positive_anchored" in text
    assert "concept_decomposition=independent concept_competition_basis=symmetric concept_content_strength=0.5" in text
    assert "competition_basis" not in asag.ASAGConfig().describe()


def test_sol_override_rejects_a_decomposed_concept_reference():
    cfg = asag.ASAGConfig(reference_mode="zero_conditioning", concept_strength=1.0, concept=CONCEPT,
                          concept_decomposition="independent", concept_content_strength=0.0)
    plan = cfg.plan(3, "planner")
    routes = [SimpleNamespace(kind="sol_krea2")]
    with pytest.raises(nag.Krea2NAGUnsupported, match="partitioned execution"):
        nag._check_sol_plan(cfg, plan, routes, (("global", torch.zeros(1, 2, 8)), ("concept", CONCEPT)))


# ---------------------------------------------------------------------------
# Node widgets: saved workflows keep their slots and behavior
# ---------------------------------------------------------------------------
def _settings_node():
    source = ast.parse((ROOT / "asag_nodes.py").read_text())
    body = [n for n in source.body if (isinstance(n, ast.ClassDef) and n.name == "Krea2ASAGSettings")
            or (isinstance(n, ast.FunctionDef) and n.name == "build_settings")]
    assert len(body) == 2
    namespace = {"krea2_asag": asag, "krea2_nag": nag, "ops": ops, "ASAG_TYPE": "KREA2_ASAG"}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(ROOT / "asag_nodes.py"), "exec"), namespace)
    return namespace["Krea2ASAGSettings"]()


def test_node_widget_slots_are_unchanged_and_new_widgets_are_appended():
    schema = _settings_node().INPUT_TYPES()
    assert list(schema["required"]) == EXISTING_WIDGETS
    # The 33 saved slots (28 required, then the reference-operator widgets) are an unchanged
    # prefix; the continuous-basis coefficients follow them.
    assert list(schema["optional"]) == (["reference_conditioning", "concept_conditioning"] + NEW_WIDGETS
                                        + ["competition_anchor", "concept_competition_anchor", "anchored_fast_path"]
                                        + ["resolution_compensation", "resolution_reference",
                                           "resolution_reference_tokens", "resolution_diagnostics",
                                           "resolution_diagnostics_path"]
                                        + ["correction_budget", "fusion_policy"])
    optional = schema["optional"]
    assert optional["competition_basis"][0] == list(BASES) + ["continuous"] and optional["competition_basis"][1]["default"] == "symmetric"
    assert optional["concept_decomposition"][0] == ["inherit", "independent"]
    assert optional["concept_decomposition"][1]["default"] == "inherit"
    assert optional["concept_competition_basis"][1]["default"] == "symmetric"
    for name in ("concept_content_strength", "concept_competition_strength"):
        assert {k: optional[name][1][k] for k in ("default", "min", "max", "step")} == {
            "default": 1.0, "min": 0.0, "max": 4.0, "step": 0.05}
        assert (optional[name][1]["min"], optional[name][1]["max"]) == asag.RANGES[name]


def test_saved_workflow_inputs_build_the_previous_configuration():
    import json
    workflow = json.loads((ROOT / "workflows" / "krea2-asag.api.json").read_text())
    (inputs,) = [n["inputs"] for n in workflow.values() if n["class_type"] == "Krea2ASAGSettings"]
    assert list(inputs) == EXISTING_WIDGETS
    node = _settings_node()
    old = dict(inputs, preset="advanced", reference_mode="zero_conditioning", content_strength=0.0)
    settings, = node.build(**old)
    cfg = settings.asag
    assert cfg.global_operator == asag.ReferenceOperator("symmetric", 0.0, 1.0)
    assert cfg.concept_decomposition == "inherit" and cfg.concept_operator == cfg.global_operator
    explicit, = node.build(**old, competition_basis="symmetric", concept_decomposition="inherit",
                           concept_competition_basis="symmetric", concept_content_strength=1.0,
                           concept_competition_strength=1.0)
    # ASAGConfig compares by identity; compare every field.
    assert all(getattr(explicit.asag, f.name) == getattr(cfg, f.name) for f in dataclasses.fields(cfg))
    anchored, = node.build(**old, competition_basis="positive_anchored", concept_decomposition="independent",
                           concept_content_strength=0.5)
    assert anchored.asag.global_operator.basis == "positive_anchored"
    assert anchored.asag.concept_operator == asag.ReferenceOperator("symmetric", 0.5, 1.0)
