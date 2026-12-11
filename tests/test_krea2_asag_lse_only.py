"""LSE-only reference partitions and the shared anchored direction (no ComfyUI).

Expected values come from explicit FP64 score reductions and FP64 attention;
the Triton kernel runs under the Triton interpreter on CPU (set before the
kernel is built). With ``ASAG_REQUIRE_TRITON_TESTS=1`` a missing Triton fails
instead of skipping (CI).
"""
from __future__ import annotations

import ast
import dataclasses
import importlib.util
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("slrd_krea2_asag_lse_only_nag", ROOT / "krea2_nag.py")
nag = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = nag
_spec.loader.exec_module(nag)
ops = nag.ops
asag = nag.asag_config

try:
    import triton  # noqa: F401
    HAVE_TRITON = True
except ImportError:  # pragma: no cover - depends on the environment
    HAVE_TRITON = False
if not HAVE_TRITON and os.environ.get("ASAG_REQUIRE_TRITON_TESTS") == "1":  # pragma: no cover
    raise RuntimeError("ASAG_REQUIRE_TRITON_TESTS=1 but Triton is not importable")
needs_triton = pytest.mark.skipif(not HAVE_TRITON, reason="Triton not installed")

CONCEPT = torch.zeros(1, 2, 8)
DTYPES = [torch.float32, torch.float16, torch.bfloat16]


def _oracle(q, k, scale):
    kk = k.double()
    if kk.shape[1] != q.shape[1]:
        kk = kk.repeat_interleave(q.shape[1] // kk.shape[1], 1)
    return torch.logsumexp(torch.matmul(q.double(), kk.transpose(-1, -2)) * scale, dim=-1)


def _inputs(b, h, hk, lq, lk, d, dtype, seed=0, factor=1.0, layout="contiguous"):
    g = torch.Generator().manual_seed(seed)
    if layout == "token_major":
        # The native layout: (B, L, H, D) viewed as (B, H, L, D), sliced at an offset.
        q = torch.randn(b, lq + 5, h, d, generator=g).permute(0, 2, 1, 3)[:, :, 3:3 + lq]
        k = torch.randn(b, lk + 4, hk, d, generator=g).permute(0, 2, 1, 3)[:, :, 2:2 + lk]
    else:
        q, k = torch.randn(b, h, lq, d, generator=g), torch.randn(b, hk, lk, d, generator=g)
    return (q * factor).to(dtype), k.to(dtype)


SHAPES = [  # (b, h, hk, lq, lk, d)
    (1, 2, 2, 1, 3, 128), (1, 3, 3, 130, 129, 128), (2, 4, 4, 64, 64, 64), (1, 2, 2, 67, 200, 128),
    (1, 2, 2, 300, 17, 32), (2, 1, 1, 5, 7, 80),
]


# ---------------------------------------------------------------------------
# A. LSE-only kernels against the FP64 definition
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("layout", ["contiguous", "token_major"])
def test_cpu_score_reduction_matches_fp64(shape, dtype, layout):
    b, h, hk, lq, lk, d = shape
    q, k = _inputs(b, h, hk, lq, lk, d, dtype, layout=layout)
    scale = d ** -0.5 * 0.9
    for chunk in (ops.CHUNK_ELEMENTS, 97):  # one chunk, and many uneven chunks
        lse = ops.reference_lse_math(q, k, scale, chunk_elements=chunk)
        assert lse.dtype == torch.float32 and lse.shape == (b, h, lq) and lse.device == q.device
        assert float((lse.double() - _oracle(q, k, scale)).abs().max()) <= 2e-5


@needs_triton
@pytest.mark.parametrize("shape", SHAPES + [(1, 8, 2, 70, 33, 64), (2, 6, 3, 65, 66, 128)])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("layout", ["contiguous", "token_major"])
def test_triton_kernel_matches_fp64(shape, dtype, layout):
    b, h, hk, lq, lk, d = shape
    q, k = _inputs(b, h, hk, lq, lk, d, dtype, seed=1, layout=layout)
    scale = d ** -0.5
    lse = ops.triton_reference_lse(q, k, scale)
    assert lse.dtype == torch.float32 and lse.shape == (b, h, lq)
    assert float((lse.double() - _oracle(q, k, scale)).abs().max()) <= 2e-5


@needs_triton
@pytest.mark.parametrize("dtype", DTYPES)
def test_triton_kernel_large_logits_tiles_and_scale(dtype):
    q, k = _inputs(1, 2, 2, 129, 130, 128, dtype, seed=2, factor=7.0)
    for scale, block in ((128 ** -0.5, (64, 64)), (0.37, (16, 16)), (1.0, (32, 128))):
        lse = ops.triton_reference_lse(q, k, scale, block_m=block[0], block_n=block[1])
        ref = _oracle(q, k, scale)
        assert torch.isfinite(lse).all()
        assert float((lse.double() - ref).abs().max()) <= 1e-6 * max(1.0, float(ref.abs().max())) + 2e-5


@needs_triton
def test_triton_kernel_rejects_invalid_shapes():
    q = torch.randn(1, 6, 8, 64)
    with pytest.raises(ValueError):
        ops.triton_reference_lse(q, torch.randn(1, 4, 5, 64))   # 6 heads not divisible by 4
    with pytest.raises(ValueError):
        ops.triton_reference_lse(q, torch.randn(1, 6, 5, 32))   # head dims differ
    with pytest.raises(ValueError):
        ops.triton_reference_lse(q, torch.randn(1, 6, 0, 64))   # no keys
    with pytest.raises(ValueError):
        ops.triton_reference_lse(q, torch.randn(1, 6, 5, 64, dtype=torch.float64))   # dtypes differ


@needs_triton
@pytest.mark.parametrize("dtype", DTYPES)
def test_triton_kernel_qualifies(dtype):
    kernel = ops.LSEOnlyKernel("triton_lse_only", ops.triton_reference_lse)
    assert ops._self_check_lse_only(kernel, torch.device("cpu"), dtype, 128) is None


# ---------------------------------------------------------------------------
# Qualification and the per-call contract
# ---------------------------------------------------------------------------
def _broken(name, fn):
    return ops.LSEOnlyKernel(name, fn)


BROKEN = [
    _broken("base2", lambda q, k, s: ops.reference_lse_math(q, k, s) / math.log(2.0)),
    _broken("wrong_scale", lambda q, k, s: ops.reference_lse_math(q, k, s * 1.01)),
    _broken("padded", lambda q, k, s: torch.nn.functional.pad(ops.reference_lse_math(q, k, s), (0, 1))),
    _broken("fp64", lambda q, k, s: ops.reference_lse_math(q, k, s).double()),
    _broken("fp16", lambda q, k, s: ops.reference_lse_math(q, k, s).half()),
    _broken("nan", lambda q, k, s: ops.reference_lse_math(q, k, s).index_fill_(-1, torch.tensor([0]), float("nan"))),
    _broken("raises", lambda q, k, s: (_ for _ in ()).throw(RuntimeError("unsupported"))),
    _broken("drops_last_key", lambda q, k, s: ops.reference_lse_math(q, k[:, :, :-1], s)),
    _broken("tile_error", lambda q, k, s: ops.reference_lse_math(q, k, s) + 3e-4),
]


@pytest.mark.parametrize("kernel", BROKEN, ids=lambda k: k.name)
def test_qualification_rejects_broken_kernels(kernel):
    found, failures = ops.lse_only_kernel(torch.device("cpu"), torch.float32, 64, candidates=[kernel])
    assert found is None and failures and failures[0].startswith(kernel.name)


def test_qualification_selects_the_cpu_kernel_and_rejects_dtypes():
    kernel, failures = ops.lse_only_kernel(torch.device("cpu"), torch.bfloat16, 128)
    assert kernel is not None and kernel.name == "fp32_score_reduction_cpu" and kernel.value_free and not failures
    found, failures = ops.lse_only_kernel(torch.device("cpu"), torch.float64, 128)
    assert found is None and "unsupported dtype" in failures[0]
    # Falls through to a later candidate after a broken one.
    good = ops.LSEOnlyKernel("good", ops.reference_lse_math)
    found, failures = ops.lse_only_kernel(torch.device("cpu"), torch.float16, 64, candidates=[BROKEN[0], good])
    assert found is good and failures[0].startswith("base2")


# ---------------------------------------------------------------------------
# Pair qualification with the selected full-output kernel
# ---------------------------------------------------------------------------
CPU = torch.device("cpu")


def _text_kernel(dtype, head_dim=128):
    kernel, failures = ops.lse_kernel(CPU, dtype, head_dim)
    assert kernel is not None, failures
    return kernel


def _offset_text_kernel(base, offset):
    """Full-output kernel whose LSEs share a common offset (cancels in the original p - q)."""
    def function(q, k, v, scale):
        out, lse = base.function(q, k, v, scale)
        return out, lse + offset
    return ops.LSEKernel(f"{base.name}_lse_offset", function)


def _lse_only_kernels():
    out = [ops.LSEOnlyKernel("fp32_score_reduction_cpu", ops.reference_lse_math)]
    if HAVE_TRITON:
        out.append(ops.LSEOnlyKernel("triton_lse_only", ops.triton_reference_lse))
    return out


@pytest.mark.parametrize("kernel", _lse_only_kernels(), ids=lambda k: k.name)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("head_dim", [64, 128])
def test_pair_qualification_accepts_accurate_kernels(kernel, dtype, head_dim):
    assert ops._check_lse_only_pair(kernel, _text_kernel(dtype, head_dim), CPU, dtype, head_dim) is None


@pytest.mark.parametrize("dtype", DTYPES)
def test_pair_qualification_rejects_common_mode_offset_of_the_full_output_kernel(dtype):
    # A common LSE offset of 0.05 nats passes the full-output kernel's own FP64
    # qualification at FP16/BF16 (tolerance 0.12) and cancels in the original
    # p - q; an accurate LSE-only reference would no longer cancel it.
    offset = _offset_text_kernel(_text_kernel(dtype), 0.05)
    if dtype != torch.float32:
        assert ops._self_check(offset, CPU, dtype, 128) is None
    accurate = ops.LSEOnlyKernel("fp32_score_reduction_cpu", ops.reference_lse_math)
    assert ops._self_check_lse_only(accurate, CPU, dtype, 128) is None
    problem = ops._check_lse_only_pair(accurate, offset, CPU, dtype, 128)
    assert problem is not None and "reference LSE differs" in problem
    found, failures = ops.lse_only_kernel(CPU, dtype, 128, text_kernel=offset)
    assert found is None and "differs from" in failures[0]


def test_pair_qualification_bounds_the_mass_difference_and_correction():
    # LSE-only kernels inside the pair tolerance pass; a reference-only bias
    # beyond it fails, at the reference LSE agreement or later checks.
    text = _text_kernel(torch.float32)
    inside = ops.LSEOnlyKernel("inside", lambda q, k, s: ops.reference_lse_math(q, k, s) + 0.5 * ops.LSE_PAIR_TOLERANCE)
    assert ops._check_lse_only_pair(inside, text, CPU, torch.float32, 128) is None
    outside = ops.LSEOnlyKernel("outside", lambda q, k, s: ops.reference_lse_math(q, k, s) + 3 * ops.LSE_PAIR_TOLERANCE)
    assert ops._check_lse_only_pair(outside, text, CPU, torch.float32, 128) is not None
    raises = ops.LSEOnlyKernel("raises", lambda q, k, s: (_ for _ in ()).throw(RuntimeError("no")))
    assert "RuntimeError" in ops._check_lse_only_pair(raises, text, CPU, torch.float32, 128)
    assert ops.MASS_DIFFERENCE_TOLERANCE == pytest.approx(ops.LSE_PAIR_TOLERANCE / 4 + 1e-6)


def test_pair_probes_cover_the_required_cases():
    names = []
    for name, q, (ki, vi), (kt, vt), refs, factor, log_gain in ops._lse_only_pair_probes(CPU, torch.float16, 64):
        assert not q.is_contiguous() and q.shape[2] == 130 and kt.shape[2] == 48
        ref_names = [r[0] for r in refs]
        assert ref_names == ["identical", "near_equal", "independent_77"]
        assert torch.equal(refs[0][1], kt) and torch.equal(refs[0][2], vt)
        assert 0 < float((refs[1][1].float() - kt.float()).abs().max()) < 1e-2
        assert refs[2][1].shape[2] == 77
        names.append((name, factor, log_gain))
    assert names[0][1:] == (1.0, 0.0) and names[1][1] == 6.0 and names[1][2] == pytest.approx(math.log(1.7))


def test_lse_only_cache_is_keyed_by_the_full_output_kernel():
    text = _text_kernel(torch.float16)
    offset = _offset_text_kernel(text, 0.05)
    good, _ = ops.lse_only_kernel(CPU, torch.float16, 128, text_kernel=text)
    bad, failures = ops.lse_only_kernel(CPU, torch.float16, 128, text_kernel=offset)
    assert good is not None and bad is None and failures
    again, _ = ops.lse_only_kernel(CPU, torch.float16, 128, text_kernel=text)
    assert again is good
    default, _ = ops.lse_only_kernel(CPU, torch.float16, 128)
    assert default is good
    assert (CPU.type, CPU.index, torch.float16, 128, offset) in ops._LSE_ONLY_CACHE


def test_runtime_qualifies_against_the_selected_full_output_kernel(monkeypatch):
    seen = {}

    def fake(device, dtype, head_dim, text_kernel=None, candidates=None):
        seen["text_kernel"] = text_kernel
        return None, ("stand-in",)

    monkeypatch.setattr(ops, "lse_only_kernel", fake)
    cfg = asag.ASAGConfig(preset="advanced", strength=2.0, reference_mode="provided_conditioning", reference=CONCEPT,
                          execution="partitioned", content_strength=0.0, competition_strength=1.0,
                          competition_basis="positive_anchored", anchored_fast_path="auto")
    owner = SimpleNamespace(asag=cfg, plan=SimpleNamespace(operator=lambda kind: cfg.global_operator),
                            inner=SimpleNamespace(blocks=[SimpleNamespace(attn=SimpleNamespace(headdim=128))]),
                            __dict__={})
    marker = ops.LSEKernel("selected_text_kernel", ops._flash_cpu)
    assert nag._resolve_lse_only(owner, "partitioned", marker, CPU, torch.float16) is None
    assert seen["text_kernel"] is marker


# ---------------------------------------------------------------------------
# Autocast, 64-bit addressing and launch limits
# ---------------------------------------------------------------------------
def test_cpu_reduction_is_fp32_under_autocast():
    kernel, _ = ops.lse_only_kernel(CPU, torch.float32, 128)
    q, k = _inputs(1, 4, 4, 100, 77, 128, torch.float32, seed=5)
    ref = _oracle(q, k, 128 ** -0.5)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert torch.matmul(q, k.transpose(-1, -2)).dtype == torch.bfloat16  # autocast is active
        lse = ops.reference_lse(kernel, q, k)
    assert lse.dtype == torch.float32
    assert float((lse.double() - ref).abs().max()) <= 1e-5


_BIG_OFFSET = r"""
import importlib.util, os, sys, torch
os.environ["TRITON_INTERPRET"] = "1"
spec = importlib.util.spec_from_file_location("ops_big", sys.argv[1])
ops = importlib.util.module_from_spec(spec); sys.modules["ops_big"] = ops; spec.loader.exec_module(ops)
d, stride, n = 64, 2 ** 24, 130   # query row 128 starts at element 2**31
storage = torch.empty(stride * (n - 1) + d, dtype=torch.float16)   # untouched pages stay unallocated
q = storage.as_strided((1, 1, n, d), (0, 0, stride, 1))
g = torch.Generator().manual_seed(0)
for i in range(n):
    storage[i * stride:i * stride + d] = torch.randn(d, generator=g).half()
k = torch.randn(1, 1, 5, d, generator=g).half()
lse = ops.triton_reference_lse(q, k)
ref = torch.logsumexp(torch.matmul(q.double(), k.double().transpose(-1, -2)) * d ** -0.5, -1)
print("max_error", float((lse.double() - ref).abs().max()))
"""


@needs_triton
def test_triton_kernel_addresses_offsets_beyond_int32(tmp_path):
    # 32-bit row offsets wrap at element 2**31 (a segmentation fault in the
    # interpreter, an illegal address on CUDA); run in a subprocess.
    import subprocess
    script = tmp_path / "big_offset.py"
    script.write_text(_BIG_OFFSET)
    env = dict(os.environ, TRITON_INTERPRET="1")
    res = subprocess.run([sys.executable, "-I", str(script), str(ROOT / "krea2_guidance_ops.py")],
                         capture_output=True, text=True, timeout=600, env=env)
    assert res.returncode == 0, res.stderr[-2000:]
    error = float(res.stdout.split("max_error")[1])
    assert error <= 1e-5


@needs_triton
def test_triton_launcher_rejects_unsupported_launches():
    q, k = torch.randn(1, 65536, 1, 16), torch.randn(1, 65536, 1, 16)
    with pytest.raises(ValueError, match="65535"):
        ops.triton_reference_lse(q, k)
    storage = torch.zeros(2 ** 25 + 16)
    wide = storage.as_strided((1, 1, 2, 16), (0, 0, 2 ** 25, 1))
    with pytest.raises(ValueError, match="32-bit"):
        ops.triton_reference_lse(wide, torch.randn(1, 1, 3, 16))


def test_reference_lse_checks_the_contract_per_call():
    q, k = torch.randn(1, 2, 5, 16), torch.randn(1, 2, 3, 16)
    good = ops.LSEOnlyKernel("good", ops.reference_lse_math)
    assert torch.allclose(ops.reference_lse(good, q, k).double(), _oracle(q, k, 0.25), atol=1e-5)
    with pytest.raises(ValueError, match="expanded"):
        ops.reference_lse(good, q, torch.randn(1, 1, 3, 16))
    for kernel in BROKEN[2:5]:
        with pytest.raises(RuntimeError, match="broke its contract"):
            ops.reference_lse(kernel, q, k)


# ---------------------------------------------------------------------------
# B. Downstream quantities: q, p - q and the anchored correction
# ---------------------------------------------------------------------------
def _attention64(q, k, v, scale):
    w = torch.softmax(torch.matmul(q.double(), k.double().transpose(-1, -2)) * scale, -1)
    return torch.matmul(w, v.double())


@pytest.mark.parametrize("case", ["random", "near_equal", "positive", "negative", "large_logits"])
@pytest.mark.parametrize("log_gain", [0.0, math.log(1.6)])
def test_mass_difference_and_correction_match_full_output_path(case, log_gain):
    g = torch.Generator().manual_seed(7)
    b, h, n, m, lt, lr, d = 1, 3, 40, 50, 6, 9, 64
    scale = d ** -0.5
    q, ki, vi = (torch.randn(b, h, n, d, generator=g), torch.randn(b, h, m, d, generator=g),
                 torch.randn(b, h, m, d, generator=g))
    kt, vt = torch.randn(b, h, lt, d, generator=g), torch.randn(b, h, lt, d, generator=g)
    kr, vr = torch.randn(b, h, lr, d, generator=g), torch.randn(b, h, lr, d, generator=g)
    if case == "near_equal":
        kr, vr, lr = kt + 1e-4 * torch.randn(kt.shape, generator=g), vt.clone(), lt
    elif case == "positive":
        kr = kr * 0.1 - 2.0 * q.mean(-2, keepdim=True).expand(b, h, lr, d)
    elif case == "negative":
        kt = kt * 0.1 - 2.0 * q.mean(-2, keepdim=True).expand(b, h, lt, d)
    elif case == "large_logits":
        q = q * 6.0
    full = ops.LSEKernel("flash_cpu", ops._flash_cpu)
    image, lse_i = ops.attention_lse(full, q, ki, vi, scale)
    text, lse_t = ops.attention_lse(full, q, kt, vt, scale)
    _, lse_r_full = ops.attention_lse(full, q, kr, vr, scale)
    lse_r = ops.reference_lse(ops.LSEOnlyKernel("cpu", ops.reference_lse_math), q, kr, scale)
    lse_r64 = _oracle(q, kr, scale)
    e = float((lse_r.double() - lse_r64).abs().max())
    assert e <= 2e-5 and float((lse_r - lse_r_full).abs().max()) <= 4e-5
    q_new, q_old = ops.text_mass(lse_r, lse_i, log_gain), ops.text_mass(lse_r_full, lse_i, log_gain)
    d_new = ops.text_mass_difference(lse_t, lse_r, lse_i, log_gain)
    d_old = ops.text_mass_difference(lse_t, lse_r_full, lse_i, log_gain)
    # FP64 truth from the FP64 LSEs.
    a64 = lse_t.double() - lse_i.double() + log_gain
    b64 = lse_r64 - lse_i.double() + log_gain
    d64 = torch.sigmoid(a64) - torch.sigmoid(b64)
    # |d(p - q)| <= |e| / 4 from the reference LSE (first order), plus FP32 rounding of the stable form.
    bound = e / 4 + 1e-6 * d64.abs() + 1e-7
    assert ((d_new.double() - d64).abs() <= bound + 4e-7).all()
    assert float((q_new - q_old).abs().max()) <= 2e-5
    # Signs agree with FP64 wherever |p - q| exceeds the error bound (no unconditional claim below it).
    decided = d64.abs() > 4 * bound
    assert torch.equal(torch.sign(d_new.double())[decided], torch.sign(d64)[decided])
    # Anchored correction s (p - q)(T - I) with both LSE sources.
    s_weight = 1.7
    direction = (text.float() - image.float())
    c_new = direction * d_new.unsqueeze(-1) * s_weight
    c_old = direction * d_old.unsqueeze(-1) * s_weight
    c64 = (_attention64(q, kt, vt, scale) - _attention64(q, ki, vi, scale)) * d64.unsqueeze(-1) * s_weight
    scale_c = float(c64.abs().max()) + 1e-12
    assert float((c_new.double() - c_old.double()).abs().max()) <= 1e-4 * max(1.0, scale_c)
    assert float((c_new.double() - c64).abs().max()) <= 2e-4 * max(1.0, scale_c)
    if case == "near_equal":
        assert float(d64.abs().max()) < 1e-3  # the case actually exercises nearly equal masses


# ---------------------------------------------------------------------------
# C. Eligibility, validation, presets and widget
# ---------------------------------------------------------------------------
R = asag.ReferenceOperator


def test_operator_value_free_predicate():
    assert R("positive_anchored", 0.0, 1.0).value_free
    assert R.resolve("continuous", 1.0, 0.0, 2.0).value_free
    assert not R.resolve("continuous", 0.875, 0.0, 1.0).value_free
    assert not R("symmetric", 0.0, 1.0).value_free
    assert not R("positive_anchored", 0.3, 1.0).value_free
    assert not R("positive_anchored", 0.0, 0.0).value_free
    assert R("positive_anchored", 0.0, 0.0).reads_reference_value is False
    assert R("positive_anchored", 1.0, 1.0).reads_reference_value  # neutral: undecomposed B - B_R reads R


def _cfg(**kw):
    return asag.ASAGConfig(**kw)


def test_fast_path_references_per_reference():
    base = dict(reference_mode="zero_conditioning", content_strength=0.0, competition_basis="positive_anchored")
    assert _cfg(**base).fast_path_references == ("global",)
    assert _cfg(**dict(base, competition_basis="continuous", competition_anchor=1.0)).fast_path_references == (
        "global",)
    assert _cfg(**dict(base, competition_basis="continuous", competition_anchor=0.99)).fast_path_references == ()
    assert _cfg(**dict(base, competition_basis="symmetric")).fast_path_references == ()
    assert _cfg(**dict(base, content_strength=0.1)).fast_path_references == ()
    assert _cfg(**dict(base, diagnostics=True)).fast_path_references == ()
    assert _cfg(**dict(base, strength=0.0, concept=CONCEPT, concept_strength=1.0)).fast_path_references == (
        "concept",)  # inherited operator, global disabled
    assert _cfg(**dict(base, concept=CONCEPT, concept_strength=1.0)).fast_path_references == ("global", "concept")
    mixed = _cfg(**dict(base, concept=CONCEPT, concept_strength=1.0, concept_decomposition="independent",
                        concept_competition_basis="symmetric", concept_content_strength=0.0))
    assert mixed.fast_path_references == ("global",)
    image_only = _cfg(reference_mode="image_only", concept=CONCEPT, concept_strength=1.0,
                      concept_decomposition="independent", concept_competition_basis="positive_anchored",
                      concept_content_strength=0.0)
    assert image_only.fast_path_references == ("concept",)
    assert _cfg(reference_mode="zero_conditioning").fast_path_references == ()  # neutral weights
    assert _cfg(**dict(base, competition_strength=0.0)).fast_path_references == ()  # zero operator, inactive
    assert _cfg(**dict(base, normalization="legacy_nag", nag_alpha=0.0)).fast_path_references == ()  # identity


@pytest.mark.parametrize("mode", ["required", "lse_only", "arithmetic_only"])
def test_strict_modes_need_an_eligible_reference_and_no_diagnostics(mode):
    ok = dict(reference_mode="zero_conditioning", content_strength=0.0, competition_basis="positive_anchored")
    assert _cfg(anchored_fast_path=mode, **ok).anchored_fast_path == mode
    with pytest.raises(asag.ASAGUnsupported, match="needs diagnostics off"):
        _cfg(anchored_fast_path=mode, diagnostics=True, **ok)
    for bad in (dict(ok, competition_basis="symmetric"), dict(ok, content_strength=0.5), dict(),
                dict(ok, competition_basis="continuous", competition_anchor=0.75), dict(ok, strength=0.0)):
        with pytest.raises(asag.ASAGUnsupported, match=f"anchored_fast_path={mode} needs an active text reference"):
            _cfg(anchored_fast_path=mode, **bad)


def test_auto_and_off_accept_any_operator_and_bad_values_are_rejected():
    for kwargs in (dict(), dict(diagnostics=True), dict(reference_mode="zero_conditioning", content_strength=0.5)):
        for mode in ("off", "auto"):
            assert _cfg(anchored_fast_path=mode, **kwargs).anchored_fast_path == mode
    for bad in ("Auto", "on", True, None):
        with pytest.raises(asag.ASAGUnsupported, match="anchored_fast_path must be one of"):
            _cfg(anchored_fast_path=bad)
    cfg = _cfg(reference_mode="zero_conditioning", content_strength=0.0, competition_basis="positive_anchored",
               anchored_fast_path="auto")
    assert cfg.lse_only_requested and cfg.shared_direction_requested and "anchored_fast_path=auto" in cfg.describe()
    assert "anchored_fast_path" not in _cfg().describe()
    assert _cfg(anchored_fast_path="lse_only", **dict(reference_mode="zero_conditioning", content_strength=0.0,
                                                      competition_basis="positive_anchored")).lse_only_requested
    arith = _cfg(anchored_fast_path="arithmetic_only", reference_mode="zero_conditioning", content_strength=0.0,
                 competition_basis="positive_anchored")
    assert arith.shared_direction_requested and not arith.lse_only_requested


def test_presets_pin_the_fast_path_off():
    for preset in ("legacy_nag", "direct_semantic", "semantic_rebalance", "projected_semantic"):
        assert asag.build_config(preset, anchored_fast_path="auto").anchored_fast_path == "off"
    matched = asag.build_config("matched_prompt", reference_conditioning=[[torch.zeros(1, 2, 8), {}]],
                                content_strength=0.0, competition_basis="positive_anchored",
                                anchored_fast_path="required")
    assert matched.anchored_fast_path == "required"


def test_widget_is_appended_and_defaults_to_the_original_path():
    source = ast.parse((ROOT / "asag_nodes.py").read_text())
    body = [n for n in source.body if (isinstance(n, ast.ClassDef) and n.name == "Krea2ASAGSettings")
            or (isinstance(n, ast.FunctionDef) and n.name == "build_settings")]
    namespace = {"krea2_asag": asag, "krea2_nag": nag, "ops": ops, "ASAG_TYPE": "KREA2_ASAG"}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(ROOT / "asag_nodes.py"), "exec"), namespace)
    node = namespace["Krea2ASAGSettings"]()
    schema = node.INPUT_TYPES()
    # Count from the two sockets to preserve the saved widget slot.
    assert list(schema["optional"])[9] == "anchored_fast_path"
    assert schema["optional"]["anchored_fast_path"][0] == list(asag.ANCHORED_FAST_PATHS)
    assert schema["optional"]["anchored_fast_path"][1]["default"] == "off"
    kwargs = dict(preset="advanced", enabled=True, strength=2.0, reference_mode="provided_conditioning",
                  normalization="correction_l2", correction_limit=1.0, nag_tau=2.5, nag_alpha=0.25,
                  text_attention_gain=1.0, execution="partitioned_int8", projection_enabled=True,
                  orthogonal_retention=1.0, parallel_retention=1.0, concept_strength=0.0,
                  text_residual_enabled=False, text_residual_strength=0.0, text_residual_blocks="all",
                  sigma_start=1.0, sigma_end=0.5, sigma_schedule="constant", stage_scope="all",
                  refinement_strength_scale=1.0, block_selection="all", diagnostics=False,
                  expansive_retention=1.0, contractive_retention=1.0, content_strength=0.0,
                  competition_strength=1.0, reference_conditioning=[[torch.zeros(1, 2, 8), {}]],
                  competition_basis="continuous", competition_anchor=1.0)
    old, = node.build(**kwargs)  # saved before the widget existed
    fast, = node.build(**kwargs, anchored_fast_path="auto")
    assert old.asag.anchored_fast_path == "off" and fast.asag.anchored_fast_path == "auto"
    for f in dataclasses.fields(old.asag):
        if f.name not in ("reference", "concept", "anchored_fast_path"):
            assert getattr(old.asag, f.name) == getattr(fast.asag, f.name), f.name


# ---------------------------------------------------------------------------
# D. Shared direction: bitwise the original anchored competition term
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("competition", [1.0, 1.7])
def test_shared_direction_is_bitwise_the_anchored_term(competition):
    g = torch.Generator().manual_seed(3)
    image, text = torch.randn(1, 3, 37, 16, generator=g), torch.randn(1, 3, 37, 16, generator=g)
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        img_c, txt_raw = image.to(dtype).float(), text.to(dtype)
        txt_c = txt_raw.float()
        mass = torch.rand(1, 3, 37, 1, generator=g)
        diff = (torch.rand(1, 3, 37, 1, generator=g) - 0.5) * 0.1
        saved = (img_c.clone(), txt_raw.clone(), mass.clone(), diff.clone())
        base_old = torch.addcmul(img_c, mass, txt_c - img_c)
        term_old = ops.decomposed_contrast(img_c, txt_c, mass, None, mass, 0.0, competition,
                                           mass_difference=diff, basis="positive_anchored")
        # Lean form: direction in the FP32 copy of the text partition; last user mutates it.
        direction = txt_raw.to(torch.float32, copy=True).sub_(img_c)
        base_new = torch.addcmul(img_c, mass, direction)
        first = direction.mul(diff).mul_(competition)         # a non-last user
        last = direction.mul_(diff).mul_(competition)         # the last user (in place)
        assert torch.equal(base_old, base_new)
        assert torch.equal(term_old, first) and torch.equal(term_old, last)
        # No input changed (the FP32 text copy is private even for FP32 inputs).
        for before, after in zip(saved, (img_c, txt_raw, mass, diff)):
            assert torch.equal(before, after)
