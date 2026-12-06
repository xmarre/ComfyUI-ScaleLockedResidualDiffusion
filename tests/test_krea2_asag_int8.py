"""Quantized image-key partitions (execution=partitioned_int8).

CPU tests: the quantized qualification contract with stand-in kernels, the
execution resolution, and the error bounds that make a quantized image-key
partition safe for the competition operator. They do not exercise Comfy
Kitchen's CUDA kernel; tests/smoke_krea2_asag.py runs the full guided path
with a stand-in quantized kernel, and GPU qualification happens at runtime.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys
import types

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("slrd_krea2_asag_int8_nag", ROOT / "krea2_nag.py")
nag = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = nag
_spec.loader.exec_module(nag)
ops = nag.ops
asag = nag.asag_config


# ---------------------------------------------------------------------------
# Stand-in kernels (CPU)
# ---------------------------------------------------------------------------
def _exact(q, k, v, scale):
    return ops.attention_lse_math(q, k, v, scale)


def _quantize_rows(x):
    """Symmetric per-row INT8 quantization, dequantized to FP32."""
    step = x.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127.0
    return (x / step).round().clamp(-127, 127) * step


def _int8_emulation(restore_anchor=True, natural_log=True):
    """Kitchen-like INT8 attention: anchor-key subtraction, INT8 Q/K/V, u8 P.

    Subtracts the first key before quantizing K (softmax-invariant), and with
    ``restore_anchor`` adds ``scale * <q, k_0>`` back to the LSE as Comfy
    Kitchen's frontend does. The defective variants reproduce the dormant
    kernel output (base-2, anchor-shifted).
    """
    def run(q, k, v, scale):
        qf, kf, vf = q.float(), k.float(), v.float()
        anchor = kf[:, :, :1]
        logits = torch.matmul(_quantize_rows(qf), _quantize_rows(kf - anchor).transpose(-1, -2)) * scale
        m = logits.amax(-1, keepdim=True)
        probs = ((logits - m).exp() * 255.0).round() / 255.0
        denominator = probs.sum(-1)
        vq = _quantize_rows(vf.transpose(-1, -2)).transpose(-1, -2)
        out = (torch.matmul(probs, vq) / denominator.unsqueeze(-1)).to(q.dtype)
        lse = denominator.log() + m.squeeze(-1)
        if restore_anchor:
            lse = lse + (qf * anchor).sum(-1) * scale
        if not natural_log:
            lse = lse / math.log(2.0)
        return out, lse
    return run


def _kernel(name, function):
    return ops.LSEKernel(name, function)


# ---------------------------------------------------------------------------
# Quantized qualification contract
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_int8_contract_accepts_exact_and_int8_like_kernels(dtype):
    cpu = torch.device("cpu")
    assert ops._self_check_int8(_kernel("exact", _exact), cpu, dtype, 128) is None
    assert ops._self_check_int8(_kernel("int8", _int8_emulation()), cpu, dtype, 128) is None


def test_int8_contract_rejects_dormant_kernel_conventions():
    cpu = torch.device("cpu")
    # Anchor shift not restored (the emulation always subtracts a key; with a
    # large common key component the raw LSE is off by tens of nats).
    problem = ops._self_check_int8(_kernel("shifted", _int8_emulation(restore_anchor=False)), cpu,
                                   torch.bfloat16, 128)
    assert problem is not None and "LSE error" in problem
    # Base-2 LSE.
    problem = ops._self_check_int8(_kernel("base2", _int8_emulation(natural_log=False)), cpu,
                                   torch.bfloat16, 128)
    assert problem is not None and "LSE error" in problem


def test_int8_contract_rejects_structure_and_nonfinite_values():
    cpu = torch.device("cpu")

    def padded(q, k, v, scale):
        out, lse = _exact(q, k, v, scale)
        return out, torch.nn.functional.pad(lse, (0, 3))

    def nan_output(q, k, v, scale):
        out, lse = _exact(q, k, v, scale)
        return out.clone().fill_(float("nan")), lse

    def raises(q, k, v, scale):
        raise RuntimeError("no kernel image for this device")

    assert "LSE shape" in ops._self_check_int8(_kernel("padded", padded), cpu, torch.bfloat16, 128)
    assert "non-finite" in ops._self_check_int8(_kernel("nan", nan_output), cpu, torch.bfloat16, 128)
    assert "no kernel image" in ops._self_check_int8(_kernel("raises", raises), cpu, torch.bfloat16, 128)


def test_int8_contract_rejects_inaccurate_outputs_and_masses():
    cpu = torch.device("cpu")

    def noisy_output(q, k, v, scale):
        out, lse = _exact(q, k, v, scale)
        return (out.float() * 1.1).to(out.dtype), lse

    def biased_partition(q, k, v, scale):
        out, lse = _exact(q, k, v, scale)
        # Opposite LSE biases on the two 350-key halves: each within the
        # single-call LSE bound, but together they move the near-equal mass by
        # about 0.25 * 0.096 > INT8_MASS_TOLERANCE.
        if k.shape[2] != 350:
            return out, lse
        return out, lse + (0.048 if k.storage_offset() == 0 else -0.048)

    assert "output relative RMS error" in ops._self_check_int8(
        _kernel("noisy", noisy_output), cpu, torch.bfloat16, 128)
    problem = ops._self_check_int8(_kernel("biased", biased_partition), cpu, torch.bfloat16, 128)
    assert problem is not None and "partition" in problem, problem


def test_int8_kernel_requires_cuda_half_precision_and_a_capable_kitchen():
    kernel, failures = ops.int8_lse_kernel(torch.device("cpu"), torch.bfloat16, 128)
    assert kernel is None and "CUDA device" in failures[0]
    cuda = torch.device("cuda", 0)
    kernel, failures = ops.int8_lse_kernel(cuda, torch.float32, 128, provider=lambda: (None, "unused"))
    assert kernel is None and "FP16/BF16" in failures[0]
    kernel, failures = ops.int8_lse_kernel(cuda, torch.bfloat16, 128,
                                           provider=lambda: (None, "predates INT8 attention LSE"))
    assert kernel is None and "predates" in failures[0]
    kernel, failures = ops.int8_lse_kernel(cuda, torch.bfloat16, 128,
                                           provider=lambda: ((_exact, lambda device: False), None))
    assert kernel is None and "unavailable" in failures[0]


def test_kitchen_provider_detects_return_lse(monkeypatch):
    old = types.ModuleType("comfy_kitchen")
    old.int8_attention = lambda q, k, v, *, scale=None, attn_mask=None: None
    monkeypatch.setitem(sys.modules, "comfy_kitchen", old)
    resolved, reason = ops._kitchen_int8_provider()
    assert resolved is None and "return_lse" in reason
    new = types.ModuleType("comfy_kitchen")
    new.int8_attention = lambda q, k, v, *, scale=None, attn_mask=None, return_lse=False: None
    new.int8_attention_is_available = lambda device=None: True
    monkeypatch.setitem(sys.modules, "comfy_kitchen", new)
    resolved, reason = ops._kitchen_int8_provider()
    assert reason is None and resolved == (new.int8_attention, new.int8_attention_is_available)


# ---------------------------------------------------------------------------
# Why a quantized image-key partition is safe for the competition operator
# ---------------------------------------------------------------------------
def test_common_image_lse_error_preserves_competition_sign_and_bounds_coefficients():
    # p = sigmoid(lse_T - lse_I + g), q = sigmoid(lse_R - lse_I + g): an error
    # eps in lse_I (shared by p and q) scales p - q, p and q by factors within
    # [exp(-|eps|), exp(|eps|)]; sign(p - q) = sign(lse_T - lse_R) is unchanged.
    g = torch.Generator().manual_seed(7)
    lse_t = torch.randn(20000, generator=g, dtype=torch.float64) * 6
    lse_r = lse_t + torch.randn(20000, generator=g, dtype=torch.float64) * torch.logspace(-6, 1, 20000,
                                                                                         dtype=torch.float64)
    lse_i = torch.randn(20000, generator=g, dtype=torch.float64) * 6
    for log_gain in (0.0, math.log(1.7)):
        for eps in (0.05, -0.05, 0.5):
            p, q = ops.text_mass(lse_t, lse_i, log_gain), ops.text_mass(lse_r, lse_i, log_gain)
            p2, q2 = ops.text_mass(lse_t, lse_i + eps, log_gain), ops.text_mass(lse_r, lse_i + eps, log_gain)
            keep = (p - q).abs() > 1e-8  # FP64 cancellation below this
            ratio = ((p2 - q2)[keep] / (p - q)[keep])
            bound = math.exp(abs(eps)) * (1 + 1e-6)
            assert bool((ratio > 0).all())
            assert float(ratio.max()) <= bound and float(ratio.min()) >= 1 / bound
            for a, b in ((p2, p), (q2, q)):
                assert float((a / b).max()) <= bound and float((a / b).min()) >= 1 / bound


# ---------------------------------------------------------------------------
# Execution resolution
# ---------------------------------------------------------------------------
def _owner(cfg, stage="planner"):
    return types.SimpleNamespace(asag=cfg, plan=cfg.plan(3, stage),
                                 inner=types.SimpleNamespace(blocks=[types.SimpleNamespace(
                                     attn=types.SimpleNamespace(headdim=16))]))


def test_partitioned_int8_is_an_explicit_partitioned_execution():
    assert "partitioned_int8" in asag.EXECUTIONS
    cfg = asag.ASAGConfig(reference_mode="zero_conditioning", competition_strength=1.5, text_attention_gain=1.3,
                          execution="partitioned_int8")
    assert cfg.needs_partitions and cfg.plan(3, "planner").needs_partitions
    # The existing modes are unchanged; partitioned_int8 is not a default anywhere.
    assert asag.ASAGConfig().execution == "auto"
    assert all(p.get("execution") != "partitioned_int8" for p in asag.PRESET_FIELDS.values())


def test_resolve_partitioned_int8_uses_quantized_image_kernel_only(monkeypatch):
    exact = ops.LSEKernel("exact", _exact)
    int8 = ops.LSEKernel("int8", _int8_emulation())
    monkeypatch.setattr(ops, "lse_kernel", lambda *a: (exact, ()))
    monkeypatch.setattr(ops, "int8_lse_kernel", lambda *a: (int8, ()))
    dense = nag._route("pytorch", "global", "pytorch")
    kitchen = nag._route("kitchen", "block", "kitchen_int8")
    dev, dt = torch.device("cpu"), torch.bfloat16
    cfg = asag.ASAGConfig(reference_mode="zero_conditioning", execution="partitioned_int8")
    assert nag._resolve_execution(_owner(cfg), (kitchen,) * 3, dev, dt) == ("partitioned_int8", exact, int8)
    # partitioned keeps the exact kernel for the image partition; auto never quantizes.
    part = asag.ASAGConfig(reference_mode="zero_conditioning", execution="partitioned")
    assert nag._resolve_execution(_owner(part), (kitchen,) * 3, dev, dt) == ("partitioned", exact, exact)
    auto = asag.ASAGConfig(reference_mode="zero_conditioning", content_strength=0.5)
    assert nag._resolve_execution(_owner(auto), (kitchen,) * 3, dev, dt) == ("partitioned", exact, exact)
    assert nag._resolve_execution(_owner(asag.ASAGConfig()), (dense,) * 3, dev, dt)[0] == "partitioned"


def test_partitioned_int8_unavailable_is_an_actionable_error(monkeypatch):
    monkeypatch.setattr(ops, "lse_kernel", lambda *a: (ops.LSEKernel("exact", _exact), ()))
    kitchen = nag._route("kitchen", "block", "kitchen_int8")
    cfg = asag.ASAGConfig(reference_mode="zero_conditioning", execution="partitioned_int8")
    with pytest.raises(nag.Krea2NAGUnsupported, match="partitioned_int8 is unavailable.*CUDA device.*"
                                                       "execution=partitioned"):
        nag._resolve_execution(_owner(cfg), (kitchen,) * 3, torch.device("cpu"), torch.bfloat16)
    # Without an exact kernel for the text partitions it is unavailable too.
    monkeypatch.setattr(ops, "lse_kernel", lambda *a: (None, ("no exact kernel",)))
    with pytest.raises(nag.Krea2NAGUnsupported, match="no exact kernel"):
        nag._resolve_execution(_owner(cfg), (kitchen,) * 3, torch.device("cpu"), torch.bfloat16)


def test_partitioned_int8_is_rejected_with_the_sparse_override():
    sol = (nag._route("sol", "override", "sol_krea2"),) * 3
    cfg = asag.ASAGConfig(reference_mode="zero_conditioning", execution="partitioned_int8")
    with pytest.raises(nag.Krea2NAGUnsupported, match="execution=partitioned_int8 is unavailable with the Sol"):
        nag._check_asag_routes(cfg, (cfg.plan(3, "planner"),), sol, ())
