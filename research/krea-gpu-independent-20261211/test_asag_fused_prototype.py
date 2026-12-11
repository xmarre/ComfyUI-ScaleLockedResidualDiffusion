"""Fused anchored-ASAG prototype vs the pinned eager operators (run with TRITON_INTERPRET=1).

The eager reference composes the exact functions the partitioned ASAG path calls for one chunk
(krea2_guidance_ops / krea2_semantic at the pinned revision), in the same order.
"""
import math
import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))

import krea2_guidance_ops as ops  # noqa: E402
import krea2_semantic as semantic  # noqa: E402
from asag_fused_prototype import asag_anchored  # noqa: E402


def heads_last(x):
    b, h, l, d = x.shape
    return x.permute(0, 2, 1, 3).reshape(b, l, h * d)


def eager(image, lse_i, text, lse_t, refs, log_gain, limit, order, parts, policy, out_dtype):
    img_c = image.float()
    text_s, lse_s = text, lse_t
    if parts:
        text_s, lse_s, _ = semantic.selective_partition(text, lse_t, parts, policy)
    mass = ops.text_mass(lse_s, lse_i, log_gain).unsqueeze(-1)
    direction = text_s.to(torch.float32, copy=True).sub_(img_c)
    base = torch.addcmul(img_c, mass, direction)
    correction = None
    users = len(refs)
    for lse_r, comp, coef in refs:
        diff = ops.text_mass_difference(lse_s, lse_r, lse_i, log_gain).unsqueeze(-1)
        users -= 1
        feature = direction.mul_(diff) if users == 0 else direction.mul(diff)
        term = heads_last(feature.mul_(comp))
        term.mul_(coef)
        correction = term if correction is None else correction.add_(term)
    base = heads_last(base)
    spec = ops.CorrectionSpec(normalization="correction_l2" if order == 2 else "correction_l1", limit=limit,
                              project=True, orthogonal=1.0, parallel=1.0, expansive=1.0, contractive=1.0)
    return ops.apply_correction(base, correction, spec).to(out_dtype)


def make(b=1, h=6, l=19, d=16, dtype=torch.bfloat16, seed=0, n_parts=2, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    image = (r(b, l, h, d) * scale).to(dtype).transpose(1, 2)          # BTHD storage, BHLD view (Spark)
    text = (r(b, h, l, d) * scale).to(dtype)
    lse_i = r(b, h, l) * 2 + 8
    lse_t = r(b, h, l) * 2 + 4
    # group partitions are disjoint subsets of the text keys: their masses r_u = exp(L_u - L_T) sum below 1
    share = torch.softmax(r(4, b, h, l), 0) * torch.rand(b, h, l, generator=g).clamp(0.05, 0.95)
    parts = [((r(b, h, l, d) * scale).to(dtype), lse_t + share[u].log(), math.log(gain))
             for u, gain in enumerate((1.6, 0.7, 2.5)[:n_parts])]
    lse_r = lse_t + r(b, h, l) * 0.3
    return image, lse_i, text, lse_t, parts, lse_r


def run_both(image, lse_i, text, lse_t, parts, refs, log_gain=math.log(0.35), limit=1.0, order=2,
             policy="preserve_text_mass", out_dtype=torch.bfloat16, pad=3):
    b, h, l, d = image.shape
    expected = eager(image, lse_i, text, lse_t, refs, log_gain, limit, order, parts, policy, out_dtype)
    out = torch.full((b, pad + l + 2, h * d), 7.0, dtype=out_dtype)
    asag_anchored(image, lse_i, text, lse_t, refs, out, pad, log_gain, limit, order, parts, policy)
    assert torch.all(out[:, :pad] == 7.0) and torch.all(out[:, pad + l:] == 7.0)   # no stray writes
    return out[:, pad:pad + l], expected


def ulp_diff_bf16(a, b):
    ai = a.view(torch.int16).int()
    bi = b.view(torch.int16).int()
    ai = torch.where(ai < 0, -32768 - ai, ai)
    bi = torch.where(bi < 0, -32768 - bi, bi)
    return (ai - bi).abs()


@pytest.mark.parametrize("policy", ["preserve_text_mass", "coupled"])
@pytest.mark.parametrize("n_parts", [0, 1, 2])
@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("n_refs", [1, 2])
def test_typical_values_match_eager(policy, n_parts, order, n_refs):
    image, lse_i, text, lse_t, parts, lse_r = make(n_parts=n_parts, seed=n_parts + 3 * order)
    refs = [(lse_r, 1.0, 1.0)] + ([(lse_r - 0.2, 0.5, 0.8)] if n_refs == 2 else [])
    got, exp = run_both(image, lse_i, text, lse_t, parts, refs, order=order, policy=policy,
                        out_dtype=torch.float32)
    rel = ((got - exp).norm(dim=-1) / exp.norm(dim=-1).clamp_min(1e-30)).max().item()
    assert rel < 2e-6, rel
    got, exp = run_both(image, lse_i, text, lse_t, parts, refs, order=order, policy=policy)
    assert ulp_diff_bf16(got, exp).max().item() <= 1


def test_tight_limit_clips_and_matches():
    image, lse_i, text, lse_t, parts, lse_r = make(seed=11)
    refs = [(lse_r, 1.0, 25.0)]
    got, exp = run_both(image, lse_i, text, lse_t, parts, refs, limit=0.05, out_dtype=torch.float32)
    rel = ((got - exp).norm(dim=-1) / exp.norm(dim=-1)).max().item()
    assert rel < 2e-6, rel


def test_zero_correction_is_exact_identity():
    image, lse_i, text, lse_t, _, _ = make(seed=5)
    refs = [(lse_t.clone(), 1.0, 1.0)]       # q == p: difference exactly 0, C == 0
    got, exp = run_both(image, lse_i, text, lse_t, [], refs, out_dtype=torch.float32)
    base = heads_last(torch.addcmul(image.float(), ops.text_mass(lse_t, lse_i, math.log(0.35)).unsqueeze(-1),
                                    text.float() - image.float()))
    assert torch.equal(exp, base)          # eager: exact identity
    # fused: exact identity of its own baseline (C == 0 gives factor 1 and B + 0 C == B); the baseline
    # itself differs from eager only by the rounding of sigmoid/exp (tolerance-level, checked below)
    own = torch.zeros_like(got.unsqueeze(0).expand(1, -1, -1, -1)[0])
    b_, h_, l_, d_ = image.shape
    out0 = torch.zeros((b_, l_, h_ * d_))
    asag_anchored(image, lse_i, text, lse_t, [], out0, 0, math.log(0.35), 1.0, 2)
    assert torch.equal(got, out0)
    assert ((got - base).norm(dim=-1) / base.norm(dim=-1)).max().item() < 1e-6


@pytest.mark.parametrize("scale", [2.0 ** 100, 2.0 ** 60, 2.0 ** -60, 2.0 ** -100, 2.0 ** -126])
def test_extreme_magnitudes_take_the_scaled_path_like_eager(scale):
    # FP32 inputs so the extreme magnitudes survive storage
    image, lse_i, text, lse_t, parts, lse_r = make(dtype=torch.float32, scale=scale, seed=7)
    refs = [(lse_r, 1.0, 3.0)]
    got, exp = run_both(image, lse_i, text, lse_t, parts, refs, limit=0.25, out_dtype=torch.float32)
    assert torch.isfinite(exp).all()
    assert torch.equal(torch.isfinite(got), torch.isfinite(exp))
    got, exp = got / scale, exp / scale   # exact power-of-two rescale before measuring
    rel = ((got - exp).norm(dim=-1) / exp.norm(dim=-1)).max().item()
    assert rel < 2e-6, (scale, rel)


def test_mixed_rows_huge_and_tiny_in_one_chunk():
    image, lse_i, text, lse_t, parts, lse_r = make(dtype=torch.float32, seed=9)
    for t, s in ((0, 2.0 ** 120), (1, 2.0 ** -140), (2, 0.0)):
        image[:, :, t] *= s
        text[:, :, t] *= s
        for p in parts:
            p[0][:, :, t] *= s
    refs = [(lse_r, 1.0, 2.0)]
    got, exp = run_both(image, lse_i, text, lse_t, parts, refs, limit=0.3, out_dtype=torch.float32)
    fin = torch.isfinite(exp)
    assert torch.equal(torch.isfinite(got), fin)
    assert torch.equal(got[:, 2], exp[:, 2])             # zero row
    rescale = torch.tensor([2.0 ** -120, 2.0 ** 140, 1.0] + [1.0] * (got.shape[1] - 3),
                           dtype=torch.float64)[None, :, None]
    g2, e2 = got.double() * rescale, exp.double() * rescale
    rel = ((g2 - e2).norm(dim=-1) / e2.norm(dim=-1).clamp_min(1e-30))
    assert rel[:, 3:].max().item() < 2e-6 and rel[:, :2].max().item() < 2e-6, rel


def test_nonfinite_rows_propagate_like_eager():
    image, lse_i, text, lse_t, _, lse_r = make(dtype=torch.float32, seed=13)
    image[0, 1, 3, 2] = float("nan")
    text[0, 2, 5, 0] = float("inf")
    refs = [(lse_r, 1.0, 1.0)]
    got, exp = run_both(image, lse_i, text, lse_t, [], refs, out_dtype=torch.float32)
    assert torch.equal(torch.isnan(got), torch.isnan(exp))
    assert torch.equal(torch.isinf(got), torch.isinf(exp))
    rows = torch.isfinite(exp).all(-1)
    rel = ((got - exp).norm(dim=-1) / exp.norm(dim=-1))[rows]
    assert rel.max().item() < 2e-6
    # rows holding an inf keep their finite elements within tolerance of eager
    ok = torch.isfinite(exp) & ~rows[..., None]
    scale = exp.abs().where(torch.isfinite(exp), torch.zeros_like(exp)).amax(-1, keepdim=True).expand_as(exp)
    assert ((got - exp).abs()[ok] <= 2e-6 * scale[ok]).all()


def test_strongly_attenuated_rewrite_matches_eager_cancellation():
    # gains below the rewrite qualification floor are routed to logsumexp in production; the
    # rewrite arithmetic itself must still match eager bit-for-bit-ish where it is evaluated
    image, lse_i, text, lse_t, parts, lse_r = make(seed=17, n_parts=1)
    parts = [(parts[0][0], lse_t - 0.01, math.log(0.55))]   # nearly every text key guided
    got, exp = run_both(image, lse_i, text, lse_t, parts, [(lse_r, 1.0, 1.0)], out_dtype=torch.float32)
    rel = ((got - exp).norm(dim=-1) / exp.norm(dim=-1)).max().item()
    assert rel < 1e-5, rel
