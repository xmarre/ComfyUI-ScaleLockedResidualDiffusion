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
    assert _token(groups=(("id", (2, 3), 2.0 ** -8),)).active_groups          # extended range: strength -8
    assert _token(groups=(("id", (2, 3), 256.0),)).active_groups              # strength +8
    for bad in ((("id", (2, 3), 0.003),), (("id", (2, 3), 300.0),), (("id", (2, 3), 0.0),),
                (("id", (2, 3), -0.5),), (("id", (2, 99), 1.1),), (("a", (2, 3), 1.1), ("a", (3,), 1.1)),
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
    """Strong composed attenuation is evaluated (log-space recombination), only the log-odds offset is bounded."""
    def plan(gain, blocks, mode="selective_log_odds"):
        token = _token(mode=mode, groups=(("id", (2, 3, 4), gain),), blocks=blocks)
        return asag.ASAGConfig(strength=0.0, execution="partitioned", token_guidance=token).plan(3, "planner")
    assert plan(0.5, "all").token_active
    assert plan(0.8, "all:3").token_active                       # 0.8 ** 3 = 0.512
    assert plan(0.5, "all:10").token_active                      # 0.5 ** 10: recombination route
    assert plan(0.7, "0:1,1-2:2").token_active                   # 0.7 ** 2 = 0.49 in blocks 1-2
    assert plan(2.0 ** -8, "all:5").token_active                 # |log g| x 5 = 27.7 <= 30
    with pytest.raises(asag.ASAGUnsupported, match="log-odds offset"):
        plan(2.0 ** -8, "all:6")                                  # 33.3 nats
    with pytest.raises(asag.ASAGUnsupported, match="log-odds offset"):
        plan(256.0, "all:6")
    assert plan(4.0, "all:2").token_active
    assert plan(0.5, "all:10", mode="independent_residual").token_active
    # The route of auto is the earlier qualification region of the rewrite.
    assert sem.rewrite_qualified([math.log(0.5), 0.0, math.log(4.0)])
    assert not sem.rewrite_qualified([math.log(0.49)])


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


# ---------------------------------------------------------------------------
# Inline weighting grammar
# ---------------------------------------------------------------------------
def test_inline_grammar_spans_names_and_escapes():
    p = sem.parse_inline("(a cat:2), on (a mat:0.5@floor), \\(lit\\), (ratio 16\\:9:1.5), ( padded :1), (a cat:4)")
    assert p.clean == "a cat, on a mat, (lit), ratio 16:9,  padded , a cat"
    got = [(a.phrase, p.clean[a.start:a.end], a.gain, a.name) for a in p.annotations]
    assert got == [("a cat", "a cat", 2.0, "a_cat"), ("a mat", "a mat", 0.5, "floor"),
                   ("ratio 16:9", "ratio 16:9", 1.5, "ratio_16_9"), ("padded", "padded", 1.0, "padded"),
                   ("a cat", "a cat", 4.0, "a_cat_2")]
    # Repeated identical phrases: one group per annotation, each with its own span and gain.
    groups = {name: (spans, gain) for name, _, spans, gain in p.groups()}
    assert groups["a_cat"] == ([("a cat", 0, 5)], 2.0) and groups["a_cat_2"][1] == 4.0
    assert groups["a_cat_2"][0][0][1] == len(p.clean) - 5
    # Named groups collect several annotations with one gain; unnamed names avoid explicit names.
    q = sem.parse_inline("(x:2@g), (y:2@g), (g:3)")
    assert [(n, ph) for n, ph, _, _ in q.groups()] == [("g", ("x", "y")), ("g_2", ("g",))]
    # Decimal gains, NFC normalization.
    assert sem.parse_inline("(a:.5)").annotations[0].gain == 0.5
    assert sem.parse_inline("(Café:2)").clean == "Café"


@pytest.mark.parametrize("text, match", [
    ("((a:2):3)", "nested"), ("(a (b:2):3)", "nested"), ("(cat)", "not an inline weight"),
    ("(cat:)", "not an inline weight"), ("(cat:x)", "not an inline weight"), ("(cat:--1)", "not an inline weight"),
    ("(cat:1e1)", "not an inline weight"), ("(cat:300)", "outside"), ("(cat:0.001)", "outside"),
    ("(cat:-9)", "outside"), ("(cat:+8.5)", "outside"), ("(cat:0)", "outside"), ("(cat:+-1)", "not an inline weight"),
    ("(:2)", "empty phrase"), ("(  :2)", "empty phrase"), ("a)", "unbalanced"), ("(a:2", "unbalanced"),
    ("(a:2@bad name)", "not an inline weight"), ("(a:2@g) (b:3@g)", "different gains"),
    ("(a\\:2)", "not an inline weight"), ("(e:2)́", "combining character"),
])
def test_inline_grammar_rejects(text, match):
    with pytest.raises(sem.SemanticUnsupported, match=match):
        sem.parse_inline(text).groups()


def test_inline_without_annotations_is_the_text():
    p = sem.parse_inline("a plain prompt: with colons, 3:2 ratio")
    assert p.clean == "a plain prompt: with colons, 3:2 ratio" and not p.annotations


def test_group_overrides_parsing():
    gains, overrides = sem.parse_group_overrides(
        "# comment\nskin: stage=refinement_only gain=2\nframing: sigma_start=1 sigma_end=0.6 schedule=linear_decay "
        "blocks=0-13:1.5,14-27")
    assert gains == {"skin": 2.0}
    assert overrides == (sem.GroupOverride("skin", stage_scope="refinement_only"),
                         sem.GroupOverride("framing", sigma_start=1.0, sigma_end=0.6, schedule="linear_decay",
                                           blocks="0-13:1.5,14-27"))
    for bad in ("skin stage=all", "skin: color=red", "skin: stage=all stage=all", "a: gain=x", "a: gain=2\na: stage=all",
                "a:"):
        with pytest.raises(sem.SemanticUnsupported):
            sem.parse_group_overrides(bad)


# ---------------------------------------------------------------------------
# Per-group schedules, mass policy, consolidation
# ---------------------------------------------------------------------------
def _multi(**kw):
    meta = _meta(rows=16, groups=(("a", (1, 2)), ("b", (4,)), ("c", (6, 7)), ("d", (9,))))
    groups = kw.pop("groups", (("a", (1, 2), 2.0), ("b", (4,), 2.0), ("c", (6, 7), 0.5), ("d", (9,), 1.0)))
    return _token(metadata=meta, groups=groups, mode=kw.pop("mode", "selective_log_odds"), **kw)


def test_group_schedules_inherit_and_override():
    t = _multi(stage_scope="planner_only", sigma_start=0.9, sigma_end=0.1,
               group_overrides=(sem.GroupOverride("b", stage_scope="refinement_only", sigma_end=0.5),
                                sem.GroupOverride("c", blocks="0:1,1:0")))
    a, b, c = t.active_schedules
    assert (a.stage_scope, a.sigma_start, a.sigma_end, a.blocks) == ("planner_only", 0.9, 0.1, "all")
    assert (b.stage_scope, b.sigma_start, b.sigma_end) == ("refinement_only", 0.9, 0.5)
    assert c.blocks == "0:1,1:0" and c.window == a.window
    assert t.slots == 2 and t.slot_of == (0, 1, 0) and not t.constant
    assert t.weights(0.7) == (1.0, 1.0) and t.weights(0.3) == (1.0, 0.0) and t.weights(0.95) == (0.0, 0.0)
    assert t.group_block_multipliers(2) == ((1.0, 1.0, 1.0), (1.0, 1.0, 0.0))
    with pytest.raises(RuntimeError):
        t.weight(0.5)       # several slots: weights() only
    # Stage restriction: a new configuration with only the groups acting in the role.
    planner = t.for_stage("planner", False)
    assert [g[0] for g in planner.groups] == ["a", "c"] and [o.name for o in planner.group_overrides] == ["c"]
    final = t.for_stage("final", False)
    assert [g[0] for g in final.groups] == ["b"] and final.slots == 1
    assert t.for_stage("native", True) is None and [g[0] for g in t.groups] == ["a", "b", "c", "d"]
    assert t.stage_enabled("final", False) and t.stage_enabled("planner", False)
    with pytest.raises(sem.SemanticUnsupported, match="not guided"):
        _multi(group_overrides=(sem.GroupOverride("zz", stage_scope="all"),))
    with pytest.raises(sem.SemanticUnsupported, match="sigma window"):
        _multi(group_overrides=(sem.GroupOverride("a", sigma_start=0.2, sigma_end=0.4),))


def test_shared_schedule_keeps_one_slot_and_the_old_weight():
    t = _multi(sigma_start=0.8, sigma_end=0.2, schedule="linear_decay")
    assert t.slots == 1 and t.slot_of == (0, 0, 0)
    for sigma in (0.9, 0.8, 0.5, 0.2, 0.1):
        assert t.weights(sigma) == (t.weight(sigma),)
    assert _multi().constant and _multi().weights(None) == (1.0,)


def test_mass_policy_and_consolidation_validation():
    for policy in sem.MASS_POLICIES:
        assert _multi(mass_policy=policy).mass_policy == policy
    with pytest.raises(sem.SemanticUnsupported, match="selective_log_odds"):
        _multi(mode="independent_residual", mass_policy="mass_only")
    with pytest.raises(sem.SemanticUnsupported):
        _multi(mass_policy="half")
    with pytest.raises(sem.SemanticUnsupported):
        _multi(consolidation="approximate")


def test_per_group_composed_bound_uses_each_groups_blocks():
    ok = asag.ASAGConfig(strength=0.0, execution="partitioned", token_guidance=_multi(
        group_overrides=(sem.GroupOverride("c", blocks="0:1,1:0"),)))
    plan = ok.plan(2, "planner")
    assert plan.token_groups == ((1.0, 1.0, 1.0), (1.0, 1.0, 0.0)) and plan.token == (1.0, 1.0)
    # 0.5 ** 1.5 is below the rewrite's region: accepted (recombination route), not rejected.
    assert asag.ASAGConfig(strength=0.0, execution="partitioned", token_guidance=_multi(
        group_overrides=(sem.GroupOverride("c", blocks="0:1.5,1:0"),))).plan(2, "planner").token_active
    groups = (("a", (1, 2), 2.0), ("b", (4,), 2.0), ("c", (6, 7), 2.0 ** -8), ("d", (9,), 1.0))
    with pytest.raises(asag.ASAGUnsupported, match="'c'"):
        asag.ASAGConfig(strength=0.0, execution="partitioned", token_guidance=_multi(
            groups=groups, group_overrides=(sem.GroupOverride("c", blocks="0:6,1:0"),))).plan(2, "planner")  # 6x8 ln2 > 30
    assert asag.ASAGConfig(strength=0.0, execution="partitioned", token_guidance=_multi(
        groups=groups, group_overrides=(sem.GroupOverride("c", blocks="0:5,1:0"),))).plan(2, "planner").token_active


def _union_parts(q, kt, vt, classes):
    out = []
    for rows, log_gain in classes:
        idx = torch.tensor(sorted(rows))
        h, lse = _attn(q, kt[:, :, idx], vt[:, :, idx])
        out.append((h, lse, log_gain))
    return out


# The rewrite accumulates in FP32 (inputs of any float dtype); group outputs carry the kernel's dtype.
@pytest.mark.parametrize("dtype, tol", [(torch.float64, 3e-6), (torch.float32, 3e-6),
                                        (torch.bfloat16, 2e-2), (torch.float16, 3e-3)])
def test_equal_gain_union_partition_equals_separate_groups(dtype, tol):
    # Disjoint groups a, b (gain 2) and c (gain 0.5): the union of a and b with one log gain is the
    # same operator as a and b separately, in every policy; equal to the dense biased reference.
    q, kt, vt, _, _ = _qkv(11, lt=12)
    groups = [((1, 2), 2.0), ((4, 9), 2.0), ((6, 7), 0.5)]
    t, lse = _attn(q, kt, vt)
    separate = [(h.to(dtype), l.float(), g) for h, l, g in _parts(q, kt, vt, groups)]
    union = [(h.to(dtype), l.float(), g) for h, l, g in
             _union_parts(q, kt, vt, [((1, 2, 4, 9), math.log(2.0)), ((6, 7), math.log(0.5))])]
    ref, ref_lse = _dense_selective(q, kt, vt, groups)
    for policy in sem.MASS_POLICIES:
        a = sem.selective_partition(t.to(dtype), lse.float(), separate, policy)
        b = sem.selective_partition(t.to(dtype), lse.float(), union, policy)
        assert torch.allclose(a[0].double(), b[0].double(), atol=tol, rtol=0), policy
        assert torch.allclose(a[1].double(), b[1].double(), atol=max(tol, 1e-6), rtol=0), policy
        if policy == "coupled":
            assert torch.allclose(b[0].double(), ref, atol=tol + 2e-6, rtol=0)
            assert torch.allclose(b[1].double(), ref_lse, atol=2e-6)
        assert torch.isfinite(b[0]).all() and torch.isfinite(b[1]).all()


def test_mass_policies_against_dense_references():
    q, kt, vt, ki, vi = _qkv(13, lt=10)
    groups = [((0, 3), 4.0), ((5,), 0.5)]
    t, lse = _attn(q, kt, vt)
    parts = _parts(q, kt, vt, groups)
    ref_t, ref_lse = _dense_selective(q, kt, vt, groups)
    coupled = sem.selective_partition(t, lse, parts, "coupled")
    preserve = sem.selective_partition(t, lse, parts, "preserve_text_mass")
    mass_only = sem.selective_partition(t, lse, parts, "mass_only")
    assert torch.allclose(coupled[0].double(), ref_t, atol=3e-6) and torch.allclose(coupled[1], ref_lse, atol=1e-12)
    # preserve_text_mass: reweighted mixture, native log-mass; mass_only: native mixture, reweighted log-mass.
    assert torch.allclose(preserve[0].double(), ref_t, atol=3e-6) and torch.equal(preserve[1], lse)
    assert mass_only[0] is t and torch.allclose(mass_only[1], ref_lse, atol=1e-12)
    assert torch.allclose(coupled[2], ref_lse - lse, atol=1e-12)
    # Joint [text | image] outputs: coupled = dense biased attention; the controls swap one factor.
    i, lse_i = _attn(q, ki, vi)
    joint = lambda tt, ll: ops.combine_partitions(((tt, ll), (i, lse_i)))[0]  # noqa: E731
    dense, _ = _attn(q, torch.cat((kt, ki), 2), torch.cat((vt, vi), 2),
                     torch.cat((torch.tensor([math.log(4.0) if r in (0, 3) else math.log(0.5) if r == 5 else 0.0
                                              for r in range(10)], dtype=torch.float64),
                                torch.zeros(ki.shape[2], dtype=torch.float64))))
    assert torch.allclose(joint(coupled[0].double(), coupled[1]), dense, atol=3e-6)
    assert not torch.allclose(joint(preserve[0].double(), preserve[1]), dense, atol=1e-3)
    assert not torch.allclose(joint(*mass_only[:2]), dense, atol=1e-3)
    # Neutral partitions: every policy is the native partition.
    for policy in sem.MASS_POLICIES:
        out = sem.selective_partition(t, lse, [(h, l, 0.0) for h, l, _ in parts], policy)
        assert torch.equal(out[1], lse) and torch.allclose(out[0].double(), t, atol=1e-6)


class _PartitionOwner:
    """The attributes Krea2NAG.token_partitions reads (no model)."""

    def __init__(self, token):
        self._token = token
        self._token_groups = tuple((n, torch.tensor(r), token.parameter(g)) for n, r, g in token.active_groups)
        self._device_context, self._token_plans = {}, {}

    def token_rows(self, device):
        return nag.Krea2NAG.token_rows(self, device)


def test_token_partitions_group_exact_equal_effective_gains():
    t = _multi(sigma_start=1.0, sigma_end=0.0, consolidation="exact_equal_gain",
               group_overrides=(sem.GroupOverride("b", sigma_start=0.8, sigma_end=0.0, schedule="linear_decay"),))
    owner = _PartitionOwner(t)
    parts = lambda w, m=(1.0, 1.0, 1.0): nag.Krea2NAG.token_partitions(owner, w, m, "cpu")  # noqa: E731
    # b's weight 1 at its window edge: a and b have the same effective log gain -> one union partition.
    same = parts((1.0, 1.0))
    assert [(p[2], p[0].tolist()) for p in same] == [((0, 1), [1, 2, 4]), ((2,), [6, 7])]
    assert same[0][1] == math.log(2.0) and same[1][1] == math.log(0.5)
    # Diverging schedules: separate partitions; an inactive group (weight 0) gets none.
    assert [p[2] for p in parts((1.0, 0.5))] == [(0,), (1,), (2,)]
    assert [p[2] for p in parts((1.0, 0.0))] == [(0,), (2,)]
    # Block multipliers enter the effective gain; a zero multiplier excludes the group.
    assert [p[2] for p in parts((1.0, 1.0), (1.0, 0.5, 0.0))] == [(0,), (1,)]
    assert parts((0.0, 0.0)) == ()
    # Cached per (weights, multipliers): the same tuple object is returned.
    assert parts((1.0, 1.0)) is same
    # consolidation=off: one partition per group, the per-group execution order and gains.
    off = _PartitionOwner(_multi(consolidation="off"))
    plain = nag.Krea2NAG.token_partitions(off, (1.0,), (1.0, 1.0, 1.0), "cpu")
    assert [(p[2], p[0].tolist(), p[1]) for p in plain] == [((0,), [1, 2], math.log(2.0)), ((1,), [4], math.log(2.0)),
                                                            ((2,), [6, 7], math.log(0.5))]
    # Effective log gain = (slot weight x block multiplier) x log g, the previous per-group expression.
    w, m = 0.37, 0.8
    scaled = nag.Krea2NAG.token_partitions(off, (w,), (m, m, m), "cpu")
    assert [p[1] for p in scaled] == [(w * m) * math.log(2.0), (w * m) * math.log(2.0), (w * m) * math.log(0.5)]


def test_token_summary_labels_partitions():
    t = _multi(diagnostics=True)
    width = len(sem.TOKEN_DIAG_FIELDS) + 3 * len(sem.TOKEN_GROUP_FIELDS)
    vec = torch.zeros(width, dtype=torch.float64)
    vec[sem.TOKEN_DIAG["mass_samples"]] = 10
    vec[sem.token_group_index(0, "mass_native")] = 3.0
    vec[sem.token_group_index(1, "mass_native")] = 1.0
    entries = {(0, 0): (vec, ops.new_diagnostics("cpu"), ("a+b", "c")),
               (0, 1): (vec.clone(), ops.new_diagnostics("cpu"), ("a+b", "c"))}
    summary = sem.summarize_token_diagnostics(entries, t)
    groups = summary["overall"]["groups"]
    assert list(groups) == ["a+b", "c"] and groups["a+b"]["mass_native"] == pytest.approx(0.3)
    assert summary["overall"]["log_mass_shift_requested"] == 0.0


@pytest.mark.parametrize("text, reserved, expected", [
    # A generated suffix never equals a later phrase's own slug (or the other way round).
    ("(red dress:2), (red dress:3), (red dress 2:4)", (), ["red_dress", "red_dress_2", "red_dress_2_2"]),
    ("(red dress 2:4), (red dress:2), (red dress:3)", (), ["red_dress_2", "red_dress", "red_dress_3"]),
    # Explicit @names are taken wherever they appear.
    ("(red dress:3), (red dress:4), (x:2@red_dress_2)", (), ["red_dress", "red_dress_3", "red_dress_2"]),
    # Transliterated Unicode and truncated slugs.
    ("(café:2), (cafe:3)", (), ["cafe", "cafe_2"]),
    ("(%s a:2), (%s b:3)" % ("x" * 40, "x" * 40), (), ["x" * 40, "x" * 40 + "_2"]),
    # Reserved names (explicit target groups of the same encoder).
    ("(hair:2), (hair:3)", ("hair", "hair_2"), ["hair_3", "hair_4"]),
])
def test_inline_generated_names_are_globally_unique(text, reserved, expected):
    names = [a.name for a in sem.parse_inline(text, reserved=reserved).annotations]
    assert names == expected
    assert len(set(names)) == len(names)


def test_inline_distinct_phrases_with_colliding_slugs_keep_distinct_gains():
    groups = sem.parse_inline("(red dress:2), (red dress:3), (red dress 2:4)").groups()
    assert [(name, gain) for name, _, _, gain in groups] == [
        ("red_dress", 2.0), ("red_dress_2", 3.0), ("red_dress_2_2", 4.0)]


def test_token_guidance_config_defaults_to_per_group_execution():
    cfg = sem.TokenGuidanceConfig(mode="selective_log_odds", groups=(("id", (2, 3, 4), 2.0),), metadata=_meta())
    assert cfg.consolidation == "off"


def test_evaluation_sigma_snapshot_is_one_transfer_per_evaluation(monkeypatch):
    calls = []
    original = ops.sigma_values
    monkeypatch.setattr(ops, "sigma_values", lambda t: calls.append(1) or original(t))
    options = {"sigmas": torch.tensor([0.5, 0.5])}
    assert nag.evaluation_sigmas(options) == (0.5, 0.5)
    assert nag.evaluation_sigmas(options) == (0.5, 0.5)
    assert len(calls) == 1
    # A new sigmas tensor in the same dict (or a new evaluation's dict) is never served stale values.
    options["sigmas"] = torch.tensor([0.25])
    assert nag.evaluation_sigmas(options) == (0.25,)
    assert nag.evaluation_sigmas({"sigmas": torch.tensor([0.75])}) == (0.75,)
    assert len(calls) == 3


# Overlaps are resolved to disjoint key sets before either attention operator.
@pytest.mark.parametrize("consolidation", sem.CONSOLIDATIONS)
@pytest.mark.parametrize("weights,multipliers", [
    ((1.0, 1.0), (1.0, 1.0, 1.0)),
    ((1.0, 0.5), (1.0, 2.0, 0.0)),
    ((1.0, 0.0), (1.0, 1.0, 1.0)),
    ((0.4, 0.7), (0.5, 1.0, 0.75)),
])
def test_overlapping_selective_matches_dense_per_key_bias(consolidation, weights, multipliers):
    groups = (("scene", (0, 1, 2), 4.0), ("surface", (2, 3, 4), 0.25),
              ("light", (4, 5), 2.0))
    token = _token(mode="selective_log_odds", groups=groups, consolidation=consolidation,
                   group_overrides=(sem.GroupOverride("surface", sigma_start=0.8),))
    owner = _PartitionOwner(token)
    plans = nag.Krea2NAG.token_partitions(owner, weights, multipliers, "cpu")
    assert plans is nag.Krea2NAG.token_partitions(owner, weights, multipliers, "cpu")
    q, kt, vt, _, _ = _qkv(513, lt=12)
    native, lse = _attn(q, kt, vt)
    bias = torch.zeros(12, dtype=torch.float64)
    for k, (_, rows, gain) in enumerate(groups):
        bias[list(rows)] += weights[token.slot_of[k]] * multipliers[k] * math.log(gain)
    actual_bias = torch.zeros_like(bias)
    selected = set()
    parts = []
    for rows, value, _ in plans:
        assert selected.isdisjoint(rows.tolist())
        selected.update(rows.tolist())
        actual_bias[rows] = value
        h, l = _attn(q, kt[:, :, rows], vt[:, :, rows])
        parts.append((h, l, value))
    torch.testing.assert_close(actual_bias, bias, atol=1e-14, rtol=0)
    other = nag.Krea2NAG.token_complement(owner, plans, 12, "cpu")
    assert other.tolist() == sorted(set(range(12)) - selected)
    if weights == (1.0, 1.0):
        assert 2 in other.tolist()   # 4 * 0.25 cancels exactly, not a duplicate guided key
    complement = _attn(q, kt[:, :, other], vt[:, :, other])
    expected, expected_lse = _attn(q, kt, vt, bias)
    for policy in sem.MASS_POLICIES:
        result = sem.selective_logsumexp(parts, complement, policy, native=True)
        reference_t = native if policy == "mass_only" else expected
        reference_lse = lse if policy == "preserve_text_mass" else expected_lse
        torch.testing.assert_close(result[0].double(), reference_t, atol=3e-6, rtol=0)
        torch.testing.assert_close(result[1], reference_lse, atol=1e-12, rtol=0)
        if sem.rewrite_qualified(p for _, p, _ in plans):
            rewrite = sem.selective_partition(native, lse, parts, policy)
            torch.testing.assert_close(rewrite[0].double(), reference_t, atol=3e-6, rtol=0)
            torch.testing.assert_close(rewrite[1], reference_lse, atol=1e-12, rtol=0)


@pytest.mark.parametrize("consolidation", sem.CONSOLIDATIONS)
@pytest.mark.parametrize("signed", [False, True])
def test_overlapping_residual_matches_sum_of_independent_group_terms(consolidation, signed):
    values = (2.0, -0.5, -1.5) if signed else (2.0, 0.25, 0.25)
    groups = tuple((name, rows, value) for name, rows, value in zip(
        ("scene", "surface", "light"), ((0, 1, 2), (2, 3, 4), (4, 5)), values))
    token = _token(mode="independent_residual", groups=groups, consolidation=consolidation,
                   residual_parameterization="signed_coefficient" if signed else "gain",
                   group_overrides=(sem.GroupOverride("surface", sigma_start=0.8),))
    weights, multipliers = (0.7, 0.9), (0.5, 1.0, 0.8)
    owner = _PartitionOwner(token)
    plans = nag.Krea2NAG.token_partitions(owner, weights, multipliers, "cpu")
    q, kt, vt, ki, vi = _qkv(514, lt=12)
    _, lt = _attn(q, kt, vt)
    image, li = _attn(q, ki, vi)
    mass = ops.text_mass(lt, li, 0.2).unsqueeze(-1)
    parts = []
    seen = set()
    for rows, p, _ in plans:
        assert seen.isdisjoint(rows.tolist())
        seen.update(rows.tolist())
        h, l = _attn(q, kt[:, :, rows], vt[:, :, rows])
        parts.append((h, l, p))
    got = sem.residual_term(image.float(), mass, lt, parts, linear=True)
    ref = torch.zeros_like(image)
    for k, (_, rows, value) in enumerate(groups):
        w = weights[token.slot_of[k]] * multipliers[k]
        coefficient = w * value if signed else math.expm1(w * math.log(value))
        h, l = _attn(q, kt[:, :, list(rows)], vt[:, :, list(rows)])
        ref += coefficient * torch.exp(l - lt).unsqueeze(-1) * mass * (h - image)
    torch.testing.assert_close(got.double(), ref, atol=3e-6, rtol=1e-5)


def test_overlapping_regions_cancellation_and_stage_restriction():
    groups = (("scene", (1, 2), 4.0), ("surface", (1, 2), 0.25))
    token = _token(mode="selective_log_odds", groups=groups)
    owner = _PartitionOwner(token)
    assert nag.Krea2NAG.token_partitions(owner, (1.0,), (1.0, 1.0), "cpu") == ()
    staged = _token(mode="selective_log_odds", groups=groups,
                    group_overrides=(sem.GroupOverride("scene", stage_scope="planner_only"),
                                     sem.GroupOverride("surface", stage_scope="refinement_only")))
    planner = staged.for_stage("planner", True)
    final = staged.for_stage("final", True)
    assert not planner.overlap_regions and planner.active_groups == groups[:1]
    assert not final.overlap_regions and final.active_groups == groups[1:]
    assert staged.overlap_regions


def test_overlapping_composed_parameter_bounds():
    def plan(mode, values, blocks, signed=False):
        token = _token(mode=mode, groups=(("scene", (1, 2), values[0]), ("surface", (2, 3), values[1])),
                       blocks=blocks, residual_parameterization="signed_coefficient" if signed else "gain")
        return asag.ASAGConfig(strength=0.0, execution="partitioned", token_guidance=token).plan(3, "planner")
    with pytest.raises(asag.ASAGUnsupported, match="composed log-odds offset"):
        plan("selective_log_odds", (256.0, 256.0), "all:3")
    assert plan("selective_log_odds", (256.0, 1.0 / 256.0), "all:3").token_active
    with pytest.raises(asag.ASAGUnsupported, match="composed residual coefficient"):
        plan("independent_residual", (8.0, 8.0), "all:3", signed=True)
    with pytest.raises(asag.ASAGUnsupported, match="composed residual coefficient"):
        plan("independent_residual", (256.0, 256.0), "all:5.4")


def test_overlap_diagnostics_variable_partition_counts():
    token = _token(mode="selective_log_odds", groups=(("scene", (1, 2), 2.0), ("surface", (2, 3), 3.0)))
    entries = {}
    for key, labels, masses in (((0, 0), ("scene", "scene&surface", "surface"), (1., 2., 3.)),
                                ((0, 1), ("scene+scene&surface",), (4.,))):
        vec = sem.new_token_diagnostics("cpu", len(labels))
        vec[sem.TOKEN_DIAG["mass_samples"]] = 10
        vec[sem.TOKEN_DIAG["mass_native"]] = sum(masses)
        for k, mass in enumerate(masses):
            vec[sem.token_group_index(k, "mass_native")] = mass
        entries[key] = (vec, ops.new_diagnostics("cpu"), labels)
    out = sem.summarize_token_diagnostics(entries, token)["overall"]
    assert out["mass_native"] == pytest.approx(0.5)
    assert out["groups"]["scene&surface"]["mass_native"] == pytest.approx(0.1)
    assert out["groups"]["scene+scene&surface"]["mass_native"] == pytest.approx(0.2)
