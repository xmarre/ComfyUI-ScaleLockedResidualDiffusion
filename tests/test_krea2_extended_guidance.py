"""Extended bidirectional token guidance: log-space selective recombination, signed strengths and
signed residual coefficients, against dense FP64 references (no ComfyUI, CPU)."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("slrd_krea2_semantic_nag", ROOT / "krea2_nag.py")
if _spec.name in sys.modules:
    nag = sys.modules[_spec.name]
else:
    nag = importlib.util.module_from_spec(_spec)
    sys.modules[_spec.name] = nag
    _spec.loader.exec_module(nag)
ops = nag.ops
asag = nag.asag_config
sem = nag.semantic


def _qkv(seed, b=2, h=3, lq=11, lt=14, li=9, d=8, scale=1.0):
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
    return torch.softmax(logits, -1) @ v, torch.logsumexp(logits, -1)


def _sub(q, kt, vt, rows, bias=None):
    idx = torch.tensor(sorted(rows))
    return _attn(q, kt[:, :, idx], vt[:, :, idx], None if bias is None else bias[..., idx])


def _dense(q, kt, vt, groups, bias=None):
    """Dense reference: one softmax over every text key with additive key bias log g (FP64)."""
    offset = torch.zeros(kt.shape[2], dtype=torch.float64)
    for rows, log_gain in groups:
        offset[list(rows)] = log_gain
    return _attn(q, kt, vt, offset if bias is None else bias + offset)


def _inputs(q, kt, vt, groups, dtype=torch.float64, bias=None):
    parts = []
    for rows, log_gain in groups:
        h, l = _sub(q, kt, vt, rows, bias)
        parts.append((h.to(dtype), l.float(), log_gain))
    guided = {r for rows, _ in groups for r in rows}
    rest = [r for r in range(kt.shape[2]) if r not in guided]
    comp = None
    if rest:
        h, l = _sub(q, kt, vt, rest, bias)
        comp = (h.to(dtype), l.float())
    return parts, comp


EXTENDED = [2.0 ** -8, 2.0 ** -6, 0.1, 0.49, 0.5, 0.75, 1.3, 4.0, 16.0, 2.0 ** 8]


# ---------------------------------------------------------------------------
# Log-space recombination against the dense additive-key-bias reference
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("gain", EXTENDED)
def test_logsumexp_equals_dense_key_bias_over_the_extended_range(gain):
    q, kt, vt, _, _ = _qkv(1)
    groups = [((1, 2, 5), math.log(gain)), ((7,), math.log(2.0)), ((9, 10), -math.log(3.0))]
    parts, comp = _inputs(q, kt, vt, groups)
    ref, ref_lse = _dense(q, kt, vt, groups)
    nat, nat_lse = _attn(q, kt, vt)
    out, lse, shift, t_nat, l_nat = sem.selective_logsumexp(parts, comp, "coupled", native=True)
    assert torch.allclose(out.double(), ref, atol=2e-6, rtol=0)
    assert torch.allclose(lse.double(), ref_lse, atol=2e-6)
    assert torch.allclose(shift.double(), ref_lse - nat_lse, atol=2e-6)
    assert torch.allclose(t_nat.double(), nat, atol=2e-6) and torch.allclose(l_nat.double(), nat_lse, atol=2e-6)


@pytest.mark.parametrize("policy", sorted(("coupled", "preserve_text_mass", "mass_only")))
def test_policies_match_the_rewrite_and_the_dense_reference(policy):
    q, kt, vt, _, _ = _qkv(2)
    groups = [((0, 3), math.log(4.0)), ((5, 6), math.log(0.6))]          # rewrite-qualified gains
    parts, comp = _inputs(q, kt, vt, groups)
    nat, nat_lse = _attn(q, kt, vt)
    ref, ref_lse = _dense(q, kt, vt, groups)
    got = sem.selective_logsumexp(parts, comp, policy, native=True)
    legacy = sem.selective_partition(nat.float(), nat_lse.float(), parts, policy)
    want_out = {"coupled": ref, "preserve_text_mass": ref, "mass_only": nat}[policy]
    want_lse = {"coupled": ref_lse, "preserve_text_mass": nat_lse, "mass_only": ref_lse}[policy]
    assert torch.allclose(got[0].double(), want_out, atol=2e-6) and torch.allclose(got[1].double(), want_lse, atol=2e-6)
    assert torch.allclose(got[0].double(), legacy[0].double(), atol=3e-6)
    assert torch.allclose(got[1].double(), legacy[1].double(), atol=3e-6)
    assert torch.allclose(got[2].double(), legacy[2].double(), atol=3e-6)


@pytest.mark.parametrize("bias", [4.0, 12.0])
def test_dominant_group_attenuation_rewrite_cancels_logsumexp_does_not(bias):
    """The guided keys hold nearly all of the text mass (r -> 1) and are strongly attenuated.

    The rewrite divides by S = 1 + (g - 1) r ~ g + (1 - r): the rounding of T (kernel dtype) and of
    r is amplified by 1 / S, and S underflows to 0 or below once g drops under FP32 resolution of
    1 - r. The log-space route never subtracts. Errors against the FP64 dense reference.
    """
    q, kt, vt, _, _ = _qkv(3, lt=10)
    offset = torch.zeros(10, dtype=torch.float64)
    rows = (0, 1, 2, 3, 4, 5, 6, 7)
    offset[list(rows)] = bias
    nat, nat_lse = _attn(q, kt, vt, offset)
    for log_gain in (math.log(0.5), -8 * math.log(2.0), -16 * math.log(2.0), -30.0):
        groups = [(rows, log_gain)]
        ref, ref_lse = _dense(q, kt, vt, groups, offset)
        for dtype, tol in ((torch.float32, 2e-6), (torch.bfloat16, 1e-2)):
            parts, comp = _inputs(q, kt, vt, groups, dtype, offset)
            stable = sem.selective_logsumexp(parts, comp, "coupled")
            assert (stable[0].double() - ref).abs().max() < tol, (bias, log_gain, dtype)
            assert (stable[1].double() - ref_lse).abs().max() < 2e-6, (bias, log_gain, dtype)
            rewrite = sem.selective_partition(nat.to(dtype), nat_lse.float(), parts, "coupled")
            error = (rewrite[0].double() - ref).abs().max().item()
            if log_gain == math.log(0.5):
                assert error < tol                      # the rewrite's qualified region
            elif bias == 4.0 and dtype == torch.bfloat16:
                assert error > 1.0                      # kernel-dtype rounding amplified by 1 / S
            elif bias == 12.0 and log_gain == -30.0:
                assert not torch.isfinite(rewrite[0]).all()      # S underflows: no result at all


def test_empty_complement_uses_no_artificial_partition():
    q, kt, vt, _, _ = _qkv(4, lt=8)
    groups = [((0, 1, 2), math.log(0.01)), ((3, 4, 5, 6, 7), math.log(8.0))]
    parts, comp = _inputs(q, kt, vt, groups)
    assert comp is None
    ref, ref_lse = _dense(q, kt, vt, groups)
    out, lse, *_ = sem.selective_logsumexp(parts, None, "coupled")
    assert torch.allclose(out.double(), ref, atol=2e-6) and torch.allclose(lse.double(), ref_lse, atol=2e-6)


def test_single_group_covering_all_text_is_a_uniform_reweight():
    # Every text key in one group: the text mixture is unchanged; coupled shifts L_T by exactly log g;
    # preserve_text_mass is the identity (a uniform reweight of all text keys is neutral).
    q, kt, vt, _, _ = _qkv(5, lt=6)
    for gain in (2.0 ** -8, 0.3, 16.0):
        parts, comp = _inputs(q, kt, vt, [(tuple(range(6)), math.log(gain))])
        assert comp is None
        nat, nat_lse = _attn(q, kt, vt)
        out, lse, shift, _, _ = sem.selective_logsumexp(parts, None, "coupled")
        assert torch.allclose(out.double(), nat, atol=1e-6)
        assert torch.allclose(shift.double(), torch.full_like(nat_lse, math.log(gain)), atol=1e-6)
        kept = sem.selective_logsumexp(parts, None, "preserve_text_mass")
        assert torch.equal(kept[0], parts[0][0].float()) and torch.equal(kept[1], parts[0][1])


def test_neutral_parts_recompose_the_native_partition():
    q, kt, vt, _, _ = _qkv(6)
    parts, comp = _inputs(q, kt, vt, [((2, 3), 0.0), ((8,), 0.0)])
    nat, nat_lse = _attn(q, kt, vt)
    for policy in sem.MASS_POLICIES:
        out, lse, shift, *_ = sem.selective_logsumexp(parts, comp, policy)
        assert torch.allclose(out.double(), nat, atol=2e-6) and torch.allclose(lse.double(), nat_lse, atol=2e-6)
        assert shift.abs().max() < 1e-6


@pytest.mark.parametrize("dtype, tol", [(torch.float32, 3e-6), (torch.bfloat16, 2e-2), (torch.float16, 3e-3)])
def test_kernel_dtypes_accumulate_in_fp32(dtype, tol):
    q, kt, vt, _, _ = _qkv(7)
    groups = [((1, 4), math.log(2.0 ** -7)), ((6, 11, 12), math.log(5.0))]
    parts, comp = _inputs(q, kt, vt, groups, dtype)
    ref, ref_lse = _dense(q, kt, vt, groups)
    out, lse, *_ = sem.selective_logsumexp(parts, comp, "coupled")
    assert out.dtype == torch.float32 and lse.dtype == torch.float32
    assert torch.allclose(out.double(), ref, atol=tol) and torch.allclose(lse.double(), ref_lse, atol=2e-6)


def test_query_chunks_compose_to_the_whole():
    q, kt, vt, _, _ = _qkv(8, lq=17)
    groups = [((0, 2), math.log(0.02)), ((5,), math.log(3.0))]
    parts, comp = _inputs(q, kt, vt, groups)
    whole = sem.selective_logsumexp(parts, comp, "coupled")
    pieces = [sem.selective_logsumexp([(h[:, :, s:e], l[:, :, s:e], g) for h, l, g in parts],
                                      (comp[0][:, :, s:e], comp[1][:, :, s:e]), "coupled")
              for s, e in ((0, 5), (5, 12), (12, 17))]
    assert torch.equal(torch.cat([p[0] for p in pieces], 2), whole[0])
    assert torch.equal(torch.cat([p[1] for p in pieces], 2), whole[1])


def test_equal_gain_union_equals_separate_groups_in_logsumexp():
    q, kt, vt, _, _ = _qkv(9)
    lg = math.log(2.0 ** -5)
    separate, comp = _inputs(q, kt, vt, [((1, 2), lg), ((7, 9), lg), ((4,), math.log(3.0))])
    union, comp_u = _inputs(q, kt, vt, [((1, 2, 7, 9), lg), ((4,), math.log(3.0))])
    a = sem.selective_logsumexp(separate, comp, "coupled")
    b = sem.selective_logsumexp(union, comp_u, "coupled")
    assert torch.allclose(a[0], b[0], atol=2e-6) and torch.allclose(a[1], b[1], atol=2e-6)


def test_joint_text_image_output_equals_dense_biased_attention():
    q, kt, vt, ki, vi = _qkv(10)
    groups = [((0, 3, 4), math.log(2.0 ** -8)), ((10,), math.log(2.0 ** 8))]
    parts, comp = _inputs(q, kt, vt, groups)
    out, lse, *_ = sem.selective_logsumexp(parts, comp, "coupled")
    i, lse_i = _attn(q, ki, vi)
    joint = ops.combine_partitions(((out.double(), lse.double()), (i, lse_i)))[0]
    bias = torch.zeros(kt.shape[2] + ki.shape[2], dtype=torch.float64)
    for rows, g in groups:
        bias[list(rows)] = g
    dense, _ = _attn(q, torch.cat((kt, ki), 2), torch.cat((vt, vi), 2), bias)
    assert torch.allclose(joint, dense, atol=3e-6)


def test_route_selection_is_a_host_function_of_effective_log_gains():
    assert sem.rewrite_qualified([])
    assert sem.rewrite_qualified([math.log(0.5), math.log(256.0)])
    assert not sem.rewrite_qualified([math.log(0.5) - 1e-9])
    # Effective log gain = schedule x block x log g: a qualified gain can compose below the floor.
    assert not sem.rewrite_qualified([2.0 * math.log(0.6)])


# ---------------------------------------------------------------------------
# Runtime route: complement partitions and counters (fake owner, real Krea2NAG methods)
# ---------------------------------------------------------------------------
class _Owner:
    def __init__(self, groups):
        from types import SimpleNamespace
        self._token = SimpleNamespace(overlap_regions=())
        self._token_groups = tuple((n, torch.tensor(r), lg) for n, r, lg in groups)
        self._device_context = {}


def test_token_complement_is_cached_per_membership_and_none_when_empty():
    owner = _Owner((("a", (1, 2), 0.0), ("b", (4,), 0.0), ("c", (0, 3, 5), 0.0)))
    parts = ((None, 0.0, (0,)), (None, 0.0, (1,)))
    rows = nag.Krea2NAG.token_complement(owner, parts, 6, "cpu")
    assert rows.tolist() == [0, 3, 5]
    assert nag.Krea2NAG.token_complement(owner, parts, 6, "cpu") is rows
    assert nag.Krea2NAG.token_complement(owner, parts + ((None, 0.0, (2,)),), 6, "cpu") is None


# ---------------------------------------------------------------------------
# Signed strength
# ---------------------------------------------------------------------------
def test_strength_maps_to_gain_and_is_bounded():
    assert sem.gain_of_strength(0.0) == 1.0 and sem.gain_of_strength(-1.0) == 0.5
    assert sem.gain_of_strength(8.0) == 256.0 and sem.gain_of_strength(-8.0) == 2.0 ** -8
    for bad in (8.5, -9.0, float("nan"), float("inf"), True, "1"):
        with pytest.raises(sem.SemanticUnsupported):
            sem.gain_of_strength(bad)
    for bad in (0.0, -0.5, 2.0 ** -8.5, 300.0, float("nan")):
        with pytest.raises(sem.SemanticUnsupported):
            sem.check_gain(bad)


@pytest.mark.parametrize("text, gain, strength", [
    ("(cat:2)", 2.0, None), ("(cat:+2)", 4.0, 2.0), ("(cat:-2)", 0.25, -2.0), ("(cat:-0.5)", 2.0 ** -0.5, -0.5),
    ("(cat:+0)", 1.0, 0.0), ("(cat:0.0625)", 0.0625, None), ("(cat:-8@pet)", 2.0 ** -8, -8.0), ("(cat:16)", 16.0, None),
])
def test_inline_gain_and_strength_forms(text, gain, strength):
    (a,) = sem.parse_inline(text).annotations
    assert a.gain == pytest.approx(gain) and a.strength == strength
    request = sem.parse_inline(text).requests()[a.name]
    assert request == (("gain", gain) if strength is None else ("strength", strength))


def test_group_values_accept_one_of_gain_strength_or_coefficient():
    values, overrides = sem.parse_group_values("a: strength=-3\nb: gain=0.1 blocks=0:1\nc: coefficient=-0.5")
    assert values == {"a": ("strength", -3.0), "b": ("gain", 0.1), "c": ("coefficient", -0.5)}
    assert [o.name for o in overrides] == ["b"]
    for bad in ("a: gain=2 strength=1", "a: strength=nan", "a: strength=x", "a: coefficient=inf"):
        with pytest.raises(sem.SemanticUnsupported):
            sem.parse_group_values(bad)


def test_strength_request_is_reported_and_the_log_gain_is_canonical():
    meta = _meta()
    cfg = sem.TokenGuidanceConfig(mode="selective_log_odds", groups=(("id", (2, 3), 0.25),), metadata=meta,
                                  requests=(("id", "strength", -2.0),))
    assert cfg.request_of("id") == ("strength", -2.0)
    assert cfg.parameter(0.25) == pytest.approx(math.log(0.25))
    assert "strength" in cfg.describe()


def _meta(rows=12, groups=(("id", (2, 3, 4)), ("hair", (7, 8)))):
    resolved = tuple(sem.ResolvedGroup(n, (n,), tuple(r), tuple(range(len(r))), tuple("x" for _ in r), ())
                     for n, r in groups)
    return sem.SemanticMetadata(version=1, prompt_sha256="p", ids_sha256="i", template_end=34,
                                token_count=34 + rows, rows=rows, groups=resolved, options=(),
                                fingerprints=("f",))


# ---------------------------------------------------------------------------
# Signed residual coefficient
# ---------------------------------------------------------------------------
def test_signed_coefficient_residual_matches_the_reference_and_the_gain_form():
    q, kt, vt, ki, vi = _qkv(11)
    t, lse_t = _attn(q, kt, vt)
    i, _ = _attn(q, ki, vi)
    mass = torch.rand(t.shape[:-1] + (1,), generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    rows = [(1, 2), (6,)]
    subs = [_sub(q, kt, vt, r) for r in rows]
    coefficients = [-0.75, 2.5]
    linear = sem.residual_term(i.float(), mass.float(), lse_t.float(),
                               [(h, l, c) for (h, l), c in zip(subs, coefficients)], linear=True)
    ref = sum(c * torch.exp(l - lse_t).unsqueeze(-1) * mass * (h - i) for (h, l), c in zip(subs, coefficients))
    assert torch.allclose(linear.double(), ref, atol=2e-6)
    # c = g - 1 reproduces the gain parameterization exactly in value.
    gains = [0.25, 3.5]
    by_gain = sem.residual_term(i.float(), mass.float(), lse_t.float(),
                                [(h, l, math.log(g)) for (h, l), g in zip(subs, gains)])
    by_coef = sem.residual_term(i.float(), mass.float(), lse_t.float(),
                                [(h, l, g - 1.0) for (h, l), g in zip(subs, gains)], linear=True)
    assert torch.allclose(by_gain, by_coef, atol=1e-6)
    # Zero coefficient: no residual.
    zero = sem.residual_term(i.float(), mass.float(), lse_t.float(), [(h, l, 0.0) for h, l in subs], linear=True)
    assert zero.abs().max() == 0


def test_signed_coefficient_configuration():
    meta = _meta()
    cfg = sem.TokenGuidanceConfig(mode="independent_residual", groups=(("id", (2, 3), -0.5), ("hair", (7,), 0.0)),
                                  metadata=meta, residual_parameterization="signed_coefficient")
    assert cfg.signed_coefficients and [n for n, _, _ in cfg.active_groups] == ["id"]
    assert cfg.parameter(-0.5) == -0.5
    with pytest.raises(sem.SemanticUnsupported):
        sem.TokenGuidanceConfig(mode="selective_log_odds", groups=(("id", (2, 3), -0.5),), metadata=meta,
                                residual_parameterization="signed_coefficient")
    with pytest.raises(sem.SemanticUnsupported):
        sem.TokenGuidanceConfig(mode="independent_residual", groups=(("id", (2, 3), 9.0),), metadata=meta,
                                residual_parameterization="signed_coefficient")
    with pytest.raises(sem.SemanticUnsupported):
        sem.TokenGuidanceConfig(mode="selective_log_odds", groups=(("id", (2, 3), 2.0),), metadata=meta,
                                selective_route="fast")
    plan = asag.ASAGConfig(strength=0.0, execution="partitioned", token_guidance=sem.TokenGuidanceConfig(
        mode="independent_residual", groups=(("id", (2, 3), -8.0),), metadata=meta,
        residual_parameterization="signed_coefficient", blocks="all:4")).plan(2, "planner")
    assert plan.token_active                                          # |c| x 4 = 32
    with pytest.raises(asag.ASAGUnsupported):
        asag.ASAGConfig(strength=0.0, execution="partitioned", token_guidance=sem.TokenGuidanceConfig(
            mode="independent_residual", groups=(("id", (2, 3), -8.0),), metadata=meta,
            residual_parameterization="signed_coefficient", blocks="all:4.5")).plan(2, "planner")
