"""Selective token guidance: partition arithmetic against dense FP64 references, configuration (no ComfyUI)."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("slrd_krea2_semantic_nag", ROOT / "krea2_nag.py")
nag = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = nag
_spec.loader.exec_module(nag)
ops = nag.ops
asag = nag.asag_config
sem = nag.semantic


def _qkv(seed, b=1, h=2, lq=7, lt=9, li=13, d=8, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(b, h, lq, d, generator=g, dtype=torch.float64) * scale
    kt = torch.randn(b, h, lt, d, generator=g, dtype=torch.float64) * scale
    vt = torch.randn(b, h, lt, d, generator=g, dtype=torch.float64)
    ki = torch.randn(b, h, li, d, generator=g, dtype=torch.float64) * scale
    vi = torch.randn(b, h, li, d, generator=g, dtype=torch.float64)
    return q, kt, vt, ki, vi


def _attn(q, k, v, bias=None):
    logits = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
    if bias is not None:
        logits = logits + bias
    lse = torch.logsumexp(logits, -1)
    return torch.softmax(logits, -1) @ v, lse


def _parts(q, kt, vt, groups, weight=1.0):
    out = []
    for rows, gain in groups:
        idx = torch.tensor(rows)
        h, lse = _attn(q, kt[:, :, idx], vt[:, :, idx])
        out.append((h, lse, weight * math.log(gain)))
    return out


def _dense_selective(q, kt, vt, groups, weight=1.0):
    bias = torch.zeros(kt.shape[2], dtype=torch.float64)
    for rows, gain in groups:
        bias[list(rows)] = weight * math.log(gain)
    return _attn(q, kt, vt, bias)


@pytest.mark.parametrize("groups", [
    [((1, 2, 3), 1.15)],
    [((0,), 1.25), ((4, 5), 1.05)],
    [((2, 6, 8), 0.5)],
    [((0, 1, 2, 3, 4, 5, 6, 7, 8), 4.0)],      # the group is the whole text partition
    [((0, 1, 2, 3, 4, 5, 6, 7), 0.5)],          # nearly all mass, suppressing
])
def test_selective_text_equals_dense_logit_offset(groups):
    q, kt, vt, _, _ = _qkv(3)
    t, lse = _attn(q, kt, vt)
    got, got_lse = sem.selective_text(t.float(), lse.float(), [(h.float(), l.float(), g)
                                                              for h, l, g in _parts(q, kt, vt, groups)])
    ref, ref_lse = _dense_selective(q, kt, vt, groups)
    assert torch.allclose(got.double(), ref, atol=2e-6, rtol=1e-5)
    assert torch.allclose(got_lse.double(), ref_lse, atol=2e-6)


def test_selective_text_matches_complement_recombination():
    # L'_T = logaddexp(L_H + log g, L_O) with the explicit complement partition O.
    q, kt, vt, _, _ = _qkv(5)
    rows, gain = (1, 4, 7), 1.2
    other = [r for r in range(kt.shape[2]) if r not in rows]
    h, lh = _attn(q, kt[:, :, list(rows)], vt[:, :, list(rows)])
    o, lo = _attn(q, kt[:, :, other], vt[:, :, other])
    ref, ref_lse = ops.combine_partitions(((h, lh + math.log(gain)), (o, lo)))
    t, lt = _attn(q, kt, vt)
    got, got_lse = sem.selective_text(t, lt, [(h, lh, math.log(gain))])
    # selective_text computes in FP32 (the runtime precision).
    assert torch.allclose(got.double(), ref, atol=1e-6)
    assert torch.allclose(got_lse.double(), ref_lse, atol=1e-6)


def test_neutral_selective_gain_is_exact():
    q, kt, vt, _, _ = _qkv(7)
    t, lse = _attn(q, kt, vt)
    t32, l32 = t.float(), lse.float()
    got, got_lse = sem.selective_text(t32, l32, [(t32, l32, 0.0)])
    assert torch.equal(got, t32) and torch.equal(got_lse, l32)


def test_joint_selective_with_global_gain_and_compensation_matches_dense():
    # Image queries over [text | image]: selective gains on the target keys, then one text-key offset
    # (log text_attention_gain + compensation) applied once, to every text key.
    q, kt, vt, ki, vi = _qkv(11)
    groups = [((2, 3), 1.15), ((6,), 1.3)]
    offset = math.log(1.25) + 0.37
    t, lt = _attn(q, kt, vt)
    i, li = _attn(q, ki, vi)
    ts, lts = sem.selective_text(t, lt, _parts(q, kt, vt, groups))
    mass = ops.text_mass(lts.double(), li, offset).unsqueeze(-1)
    got = i + mass.double() * (ts.double() - i)
    bias = torch.zeros(kt.shape[2] + ki.shape[2], dtype=torch.float64)
    bias[:kt.shape[2]] = offset
    for rows, gain in groups:
        bias[list(rows)] += math.log(gain)
    ref, _ = _attn(q, torch.cat((kt, ki), 2), torch.cat((vt, vi), 2), bias)
    assert torch.allclose(got, ref, atol=1e-6)


def test_selective_weight_scales_log_gain():
    q, kt, vt, _, _ = _qkv(13)
    groups = [((1, 2), 1.5)]
    t, lt = _attn(q, kt, vt)
    got, _ = sem.selective_text(t, lt, _parts(q, kt, vt, groups, weight=0.4))
    ref, _ = _dense_selective(q, kt, vt, groups, weight=0.4)
    assert torch.allclose(got.double(), ref, atol=1e-6)


def test_residual_term_matches_formula():
    q, kt, vt, ki, vi = _qkv(17)
    groups = [((0, 5), 1.15), ((3,), 0.8)]
    t, lt = _attn(q, kt, vt)
    i, li = _attn(q, ki, vi)
    m = ops.text_mass(lt, li, 0.2).unsqueeze(-1)
    got = sem.residual_term(i, m, lt, _parts(q, kt, vt, groups))
    ref = torch.zeros_like(i)
    for rows, gain in groups:
        h, lh = _attn(q, kt[:, :, list(rows)], vt[:, :, list(rows)])
        # m_H = exp(L_H + log g_T - logaddexp(L_T + log g_T, L_I)): the group's joint mass.
        m_h = torch.exp(lh + 0.2 - torch.logaddexp(lt + 0.2, li)).unsqueeze(-1)
        ref += (gain - 1.0) * m_h * (h - i)
    assert torch.allclose(got, ref, atol=1e-12)


def test_residual_with_unit_gain_is_zero():
    q, kt, vt, ki, vi = _qkv(19)
    t, lt = _attn(q, kt, vt)
    i, li = _attn(q, ki, vi)
    m = ops.text_mass(lt, li).unsqueeze(-1)
    got = sem.residual_term(i, m, lt, _parts(q, kt, vt, [((1,), 1.0)]))
    assert torch.count_nonzero(got) == 0


def test_independent_residual_bound_preserves_asag_output():
    # out = A + bound(C): the ASAG output is the base of the token bound; C = 0 returns it exactly.
    g = torch.Generator().manual_seed(23)
    a = torch.randn(2, 5, 16, generator=g)
    c = torch.randn(2, 5, 16, generator=g) * 10
    spec = ops.CorrectionSpec(normalization="correction_l2", limit=0.2)
    out = ops.apply_correction(a, c.clone(), spec)
    disp = (out - a).double()
    assert torch.all(disp.norm(dim=-1) <= 0.2 * a.double().norm(dim=-1) * (1 + 1e-5))
    assert torch.equal(ops.apply_correction(a, torch.zeros_like(a), spec), a)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
def _meta(rows=12, groups=(("id", (2, 3, 4)), ("hair", (7, 8)))):
    resolved = tuple(sem.ResolvedGroup(n, (n,), tuple(r), tuple(range(len(r))), tuple("x" for _ in r), ())
                     for n, r in groups)
    return sem.SemanticMetadata(version=1, prompt_sha256="p", ids_sha256="i", template_end=34,
                                token_count=34 + rows, rows=rows, groups=resolved, options=(),
                                fingerprints=("f",))


def _token(**kw):
    meta = kw.pop("metadata", _meta())
    groups = kw.pop("groups", (("id", (2, 3, 4), 1.15),))
    return sem.TokenGuidanceConfig(mode=kw.pop("mode", "independent_residual"), groups=groups, metadata=meta, **kw)


def test_parse_targets():
    groups = sem.parse_targets("id: ohwx | ohwx person\nred hair\n# comment\na photo: of x")
    assert [g.name for g in groups] == ["id", "group2", "group3"]
    assert groups[0].phrases == ("ohwx", "ohwx person")
    assert groups[2].phrases == ("a photo: of x",)
    with pytest.raises(sem.SemanticUnsupported):
        sem.parse_targets("a: x\na: y")
    with pytest.raises(sem.SemanticUnsupported):
        sem.parse_targets("a: x || y")


def test_token_config_validation():
    assert _token(groups=(("id", (2, 3, 4), 1.0),)).identity
    assert not _token().identity
    for bad in ((("id", (2, 3), 0.3),), (("id", (2, 99), 1.1),), (("a", (2, 3), 1.1), ("b", (3,), 1.1)),
                (("id", (), 1.1),), (("id", (2, 2), 1.1),), (("id", (2,), float("nan")),)):
        with pytest.raises(sem.SemanticUnsupported):
            _token(groups=bad)
    with pytest.raises(sem.SemanticUnsupported):
        _token(sigma_start=0.3, sigma_end=0.5)
    with pytest.raises(sem.SemanticUnsupported):
        _token(mode="weighted")


def test_token_window_schedule_and_stage_scope():
    t = _token(sigma_start=0.8, sigma_end=0.2, schedule="linear_decay")
    assert not t.constant
    assert t.weight(0.9) == 0.0 and t.weight(0.1) == 0.0
    assert t.weight(0.8) == pytest.approx(1.0) and t.weight(0.2) == pytest.approx(0.0, abs=1e-6)
    assert _token().weight(None) == 1.0
    inherit = _token()
    assert inherit.stage_enabled("planner", True) and not inherit.stage_enabled("planner", False)
    planner = _token(stage_scope="planner_only")
    assert planner.stage_enabled("planner", False) and not planner.stage_enabled("final", True)
    refinement = _token(stage_scope="refinement_only")
    assert refinement.stage_enabled("intermediate", False) and refinement.stage_enabled("final", False)
    assert not refinement.stage_enabled("native", True)


def test_asag_config_token_integration_and_plan():
    token = _token(blocks="0:1.0,2:0.5")
    cfg = asag.ASAGConfig(strength=0.0, execution="partitioned", token_guidance=token)
    assert not cfg.identity and cfg.needs_partitions
    plan = cfg.plan(3, "planner")
    assert plan.token == (1.0, 0.0, 0.5) and plan.token_active and not plan.identity
    assert plan.needs_partitions and plan.changes_image_rows and not plan.operates
    neutral = asag.ASAGConfig(strength=0.0, execution="partitioned",
                              token_guidance=_token(groups=(("id", (2,), 1.0),)))
    assert neutral.identity and neutral.plan(3, "planner").identity
    with pytest.raises(asag.ASAGUnsupported):
        asag.ASAGConfig(strength=0.0, execution="backend", token_guidance=token)
    with pytest.raises(asag.ASAGUnsupported):
        asag.ASAGConfig(strength=0.0, execution="backend_key_bias", token_guidance=token)


def test_token_stage_scope_composes_with_asag_scope():
    token = _token(stage_scope="planner_only")
    cfg = asag.ASAGConfig(strength=1.0, execution="partitioned", token_guidance=token)
    settings = nag.NAGSettings(stage_scope="refinement_only", asag=cfg)
    assert settings.stage_enabled("planner") and not settings.asag_stage_enabled("planner")
    planner = nag.role_settings(settings, "planner")
    assert planner.asag.token_guidance is token and planner.asag.strength == 0.0
    assert planner.asag.plan(3, "planner").token_active and not planner.asag.plan(3, "planner").operates
    final = nag.role_settings(settings, "final")
    assert final.asag.token_guidance is None and final.asag.strength == 1.0
    inherit = nag.NAGSettings(stage_scope="planner_only",
                              asag=asag.ASAGConfig(strength=1.0, execution="partitioned", token_guidance=_token()))
    assert nag.role_settings(inherit, "final") is None
    assert nag.role_settings(inherit, "planner").asag.token_guidance is not None


def test_token_window_makes_operator_sigma_dependent():
    cfg = asag.ASAGConfig(strength=1.0, execution="partitioned",
                          token_guidance=_token(sigma_start=0.9, sigma_end=0.1))
    assert not nag.NAGSettings(asag=cfg).constant_operator
    constant = asag.ASAGConfig(strength=1.0, execution="partitioned", token_guidance=_token())
    assert nag.NAGSettings(asag=constant).constant_operator


def test_correction_budget_validation():
    concept = torch.zeros(1, 2, 4)
    cfg = asag.ASAGConfig(strength=1.0, concept_strength=1.0, concept=concept, execution="partitioned",
                          correction_budget="independent")
    assert cfg.independent_budget and cfg.needs_partitions
    assert cfg.plan(2, "planner").independent_budget
    with pytest.raises(asag.ASAGUnsupported):
        asag.ASAGConfig(strength=1.0, concept_strength=1.0, concept=concept, execution="backend",
                        correction_budget="independent")
    with pytest.raises(asag.ASAGUnsupported):
        asag.ASAGConfig(correction_budget="joint")
    # Inactive with one contrast: the original operator.
    assert not asag.ASAGConfig(strength=1.0, correction_budget="independent").independent_budget
    # A token residual cannot join a correction whose contrasts are bounded separately: rejected when built.
    with pytest.raises(asag.ASAGUnsupported, match="shared_with_asag"):
        asag.ASAGConfig(strength=1.0, concept_strength=1.0, concept=concept, execution="partitioned",
                        correction_budget="independent", token_guidance=_token(budget="shared_with_asag"))
    assert asag.ASAGConfig(strength=1.0, concept_strength=1.0, concept=concept, execution="partitioned",
                           correction_budget="independent",
                           token_guidance=_token(budget="independent")).token_active
    # One contrast only: the shared token budget is valid.
    assert asag.ASAGConfig(strength=1.0, execution="partitioned", correction_budget="independent",
                           token_guidance=_token(budget="shared_with_asag")).token_active


def test_counterfactual_text_edits():
    meta = sem.SemanticMetadata(
        version=1, prompt_sha256="p", ids_sha256="i", template_end=0, token_count=1, rows=1, options=(),
        groups=(sem.ResolvedGroup("id", ("ohwx",), (0,), (0,), ("x",),
                                  (sem.Occurrence("ohwx", 11, 15, (0,)), sem.Occurrence("ohwx", 27, 31, (0,)))),))
    text = "a photo of ohwx woman, and ohwx."
    edited, edits = sem.counterfactual_text(text, meta, "remove")
    assert edited == "a photo of woman, and." and len(edits) == 2
    replaced, _ = sem.counterfactual_text(text, meta, "replace", "a")
    assert replaced == "a photo of a woman, and a."
    with pytest.raises(sem.SemanticUnsupported):
        sem.counterfactual_text(text, meta, "replace", " ")


# ---------------------------------------------------------------------------
# Execution routing, composed gains, launch sizing
# ---------------------------------------------------------------------------
def test_auto_execution_outside_the_token_window_keeps_the_asag_route():
    import dataclasses
    import types
    cfg = asag.ASAGConfig(strength=1.0, reference_mode="zero_conditioning", execution="auto",
                          token_guidance=_token())
    plan = cfg.plan(3, "planner")
    without = dataclasses.replace(plan, token=())
    assert plan.needs_partitions and not without.needs_partitions
    inner = types.SimpleNamespace(blocks=[types.SimpleNamespace(attn=types.SimpleNamespace(headdim=8))])
    owner = types.SimpleNamespace(asag=cfg, plan=plan, inner=inner)
    # A selected route that is not exact dense attention: auto keeps it unless partitions are needed.
    routes = [types.SimpleNamespace(name="custom", exact_dense=False, kind="override", rectangular=True)] * 3
    cpu = torch.device("cpu")
    assert nag._resolve_execution(owner, routes, cpu, torch.float32, without)[0] == "backend"
    assert nag._resolve_execution(owner, routes, cpu, torch.float32)[0] == "partitioned"
    assert nag._unmeasured_execution(owner, routes, "backend", without) == "backend"


def test_selective_composed_attenuation_is_bounded():
    def plan(gain, blocks, mode="selective_log_odds"):
        token = _token(mode=mode, groups=(("id", (2, 3, 4), gain),), blocks=blocks)
        return asag.ASAGConfig(strength=0.0, execution="partitioned", token_guidance=token).plan(3, "planner")
    assert plan(0.5, "all").token_active
    assert plan(0.8, "all:3").token_active                       # 0.8 ** 3 = 0.512
    with pytest.raises(asag.ASAGUnsupported, match="effective gain"):
        plan(0.5, "all:10")                                       # 0.5 ** 10
    with pytest.raises(asag.ASAGUnsupported, match="effective gain"):
        plan(0.7, "0:1,1-2:2")                                    # 0.7 ** 2 = 0.49 in blocks 1-2
    # Reinforcing gains have no cancellation; the residual operator has no denominator.
    assert plan(4.0, "all:2").token_active
    assert plan(0.5, "all:10", mode="independent_residual").token_active


def test_selective_rewrite_at_the_composed_floor_matches_dense_fp64():
    q, kt, vt, _, _ = _qkv(11, lt=6)
    rows = (0, 1, 2, 3, 4)                                        # nearly all of the text mass
    bias = torch.zeros(6, dtype=torch.float64)
    bias[list(rows)] = 4.0
    kt_logits = q @ kt.transpose(-1, -2) / math.sqrt(q.shape[-1]) + bias
    text, lse = torch.softmax(kt_logits, -1) @ vt, torch.logsumexp(kt_logits, -1)
    g = sem.MIN_SELECTIVE_EFFECTIVE_GAIN
    sub = kt_logits[..., list(rows)]
    h, lh = torch.softmax(sub, -1) @ vt[:, :, list(rows)], torch.logsumexp(sub, -1)
    got, got_lse = sem.selective_text(text.float(), lse.float(), [(h.float(), lh.float(), math.log(g))])
    ref_logits = kt_logits.clone()
    ref_logits[..., list(rows)] += math.log(g)
    ref = torch.softmax(ref_logits, -1) @ vt
    assert torch.allclose(got.double(), ref, atol=2e-5)
    assert torch.allclose(got_lse.double(), torch.logsumexp(ref_logits, -1), atol=2e-5)


def test_partition_span_sizing():
    token = _token(partition_chunk_mb=1)
    # 1 MiB / 1000 bytes per query = 1048 queries -> multiple of the 100-query correction chunk.
    assert token.partition_queries(1000, 100, 10_000) == 1000
    assert token.partition_queries(10 << 20, 100, 10_000) == 100     # never below one correction chunk
    assert token.partition_queries(1000, 100, 500) == 500             # never beyond the image rows
    assert _token(partition_chunk_mb=0).partition_queries(1000, 100, 10_000) == 10_000
    with pytest.raises(sem.SemanticUnsupported):
        _token(partition_chunk_mb=-1)


def test_token_projection_configuration():
    spec = _token(projection=True, parallel_retention=0.0).correction_spec
    assert spec.project and spec.parallel == 0.0 and spec.orthogonal == 1.0
    assert not _token().correction_spec.project
    with pytest.raises(sem.SemanticUnsupported, match="projection"):
        _token(projection=True, budget="shared_with_asag")
    with pytest.raises(sem.SemanticUnsupported, match="projection"):
        _token(projection=True, mode="selective_log_odds")
    with pytest.raises(sem.SemanticUnsupported):
        _token(orthogonal_retention=5.0)


# ---------------------------------------------------------------------------
# correction_budget=independent: arithmetic and diagnostics
# ---------------------------------------------------------------------------
def test_apply_independent_matches_the_separately_bounded_sum_bitwise():
    g = torch.Generator().manual_seed(3)
    base = torch.randn(2, 5, 16, generator=g)
    cg, cc = torch.randn(2, 5, 16, generator=g) * 3, torch.randn(2, 5, 16, generator=g)
    spec = ops.CorrectionSpec(normalization="correction_l2", limit=0.3)
    expected = ops.apply_correction(base, cg.clone(), spec).sub_(base).add_(ops.apply_correction(base, cc.clone(),
                                                                                                  spec))
    assert torch.equal(ops.apply_independent(base, cg.clone(), cc.clone(), spec), expected)
    diag = ops.new_diagnostics(base.device)
    assert torch.equal(ops.apply_independent(base, cg.clone(), cc.clone(), spec, diag), expected)
    d = dict(zip(ops.DIAG_FIELDS, diag.tolist()))
    assert d["correction_tokens"] == 0 and d["factor_sum"] == 0          # pooled population untouched
    assert d["independent_tokens"] == 10 and d["independent_elements"] == base.numel()
    # Per-term bounds: each separately clipped against B.
    assert 0 < d["independent_global_factor_sum"] < 10 and d["independent_global_clipped"] > 0
    assert d["independent_global_bounded_sq"] <= d["independent_global_pre_bound_sq"]
    # Exact delivered attribution: the two delivered parts sum to out - B up to FP32 rounding.
    total = float(((expected - base).double() ** 2).sum())
    joint = d["delivered_global_sq"] + d["delivered_concept_sq"] + 2 * d["delivered_dot"]
    assert abs(joint - total) <= 1e-4 * total and d["delivered_residual_sq"] <= 1e-8 * total


# ---------------------------------------------------------------------------
# Token diagnostics: per group, availability
# ---------------------------------------------------------------------------
def test_residual_term_accumulates_per_group_requests():
    q, kt, vt, ki, vi = _qkv(5)
    parts = _parts(q, kt, vt, [((0, 1), 1.3), ((4, 5, 6), 0.8)])
    text, lse = _attn(q, kt, vt)
    image, _ = _attn(q, ki, vi)
    mass = torch.full(lse.shape + (1,), 0.4, dtype=torch.float32)
    diag = sem.new_token_diagnostics("cpu", 2)
    term = sem.residual_term(image.float(), mass, lse.float(), [(o.float(), l.float(), g) for o, l, g in parts],
                             diag)
    single = [sem.residual_term(image.float(), mass, lse.float(), [(o.float(), l.float(), g)])
              for o, l, g in parts]
    for k, piece in enumerate(single):
        assert math.isclose(float(diag[sem.token_group_index(k, "requested_sq")]),
                            float((piece.double() ** 2).sum()), rel_tol=1e-5)
    assert torch.allclose(term, single[0] + single[1], atol=1e-6)


def _entries(config, groups=1):
    t = sem.new_token_diagnostics("cpu", groups)
    t[sem.TOKEN_DIAG["mass_samples"]] = 4
    t[sem.TOKEN_DIAG["elements"]] = 8
    t[sem.TOKEN_DIAG["asag_sq"]] = 8
    t[sem.TOKEN_DIAG["shared_sq"]] = 18
    t[sem.TOKEN_DIAG["shared_requested_sq"]] = 2
    b = ops.new_diagnostics("cpu")
    return {(0, 0): (t, b)}


def test_token_summary_marks_unavailable_and_not_applicable_values():
    shared = _token(budget="shared_with_asag")
    s = sem.summarize_token_diagnostics(_entries(shared), shared)["overall"]
    assert s["shared_correction_rms"] == 1.5 and s["requested_rms"] == 0.5
    assert str(s["realized_rms"]).startswith("unavailable") and str(s["asag_rms"]).startswith("unavailable")
    selective = _token(mode="selective_log_odds")
    s = sem.summarize_token_diagnostics(_entries(selective), selective)["overall"]
    assert s["asag_rms"] == 1.0 and str(s["requested_rms"]).startswith("not_applicable")
    independent = _token()
    s = sem.summarize_token_diagnostics(_entries(independent), independent)["overall"]
    assert s["asag_rms"] == 1.0 and "id" in s["groups"]


# ---------------------------------------------------------------------------
# Matched counterfactual provenance
# ---------------------------------------------------------------------------
def test_counterfactual_provenance_binds_both_tensors():
    import json
    positive = torch.randn(1, 6, 4)
    other = torch.randn(1, 4, 4)
    record = {"source_prompt_sha256": "p", "source_fingerprints": [sem.fingerprint(positive)],
              "fingerprints": [sem.fingerprint(other)], "ids": [1, 2, 3, 4]}
    options = {sem.COUNTERFACTUAL_KEY: json.dumps(record)}
    provenance = sem.counterfactual_provenance(options)
    sem.verify_counterfactual(other, provenance)
    sem.verify_counterfactual_source(provenance, [positive])
    with pytest.raises(sem.SemanticUnsupported, match="re-encoded"):
        sem.verify_counterfactual(other * 1.01, provenance)
    with pytest.raises(sem.SemanticUnsupported, match="different positive"):
        sem.verify_counterfactual_source(provenance, [positive + 1.0])
    with pytest.raises(sem.SemanticUnsupported, match="fingerprints"):
        sem.counterfactual_provenance({sem.COUNTERFACTUAL_KEY: json.dumps({"ids": []})})
    assert sem.counterfactual_provenance({}) is None
    # ASAG inputs: a matched counterfactual is verified and its source recorded; plain conditioning as before.
    cfg = asag.build_config("advanced", strength=1.0, concept_strength=1.0, execution="partitioned",
                            concept_conditioning=[[other, options]])
    assert cfg.matched_sources == (("concept_conditioning", (sem.fingerprint(positive),)),)
    assert asag.build_config("advanced", strength=1.0, concept_strength=1.0, execution="partitioned",
                             concept_conditioning=[[other, {}]]).matched_sources == ()
    with pytest.raises(asag.ASAGUnsupported, match="re-encoded"):
        asag.build_config("advanced", strength=1.0, concept_strength=1.0, execution="partitioned",
                          concept_conditioning=[[other * 2.0, options]])
    nag.verify_matched_sources(cfg, [positive])
    with pytest.raises(nag.Krea2NAGUnsupported, match="different positive"):
        nag.verify_matched_sources(cfg, [positive * 2.0])
