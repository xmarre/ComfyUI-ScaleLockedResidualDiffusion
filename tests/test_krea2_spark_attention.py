"""Spark ownership regression tests, independent of CUDA and optional custom nodes."""
import sys
from types import ModuleType

import pytest

from pathlib import Path
import importlib.util
_spec = importlib.util.spec_from_file_location("slrd_spark_attention_test", Path(__file__).resolve().parents[1] / "krea2_spark_attention.py")
_helper = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_helper)
spark_owner = _helper.spark_owner
spark_options_owner = _helper.spark_options_owner
spark_callbacks_match = _helper.spark_callbacks_match


@pytest.fixture
def provider(monkeypatch):
    module = ModuleType("test_spark.nodes")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    exec("""
class SparkAttnPatch: pass
class SparkAttnExtension: pass
class SparseAttnPatch:
    def __init__(self):
        self.spark_attn = True
        self.vsa = False
        self.extra_tokens = 0
        self.installed = set()
    def reset(self): pass
def make_attention_override(patch, previous):
    def override(func, *args, **kwargs):
        assert patch.spark_attn
        return (previous or func)(*args, **kwargs)
    return override
def make_chunked_override(patch):
    def override(*args):
        return patch
    return override
def install_override(patch, options):
    current = options.get("optimized_attention_override")
    if current not in patch.installed:
        fn = make_attention_override(patch, current)
        patch.installed.add(fn)
        options["optimized_attention_override"] = fn
def apply_block_sparse_attention(patch, options):
    install_override(patch, options)
    return (lambda model_patcher, timestep, model_options: install_override(patch, model_options),
            lambda model_patcher: patch.reset())
""", vars(module))
    return module


def test_spark_installed_owner_and_dense_fallback(provider):
    patch = provider.SparseAttnPatch()
    dense = lambda *a: None
    supported = lambda fn: fn is dense
    trans = {"optimized_attention_override": dense}
    prepare, cleanup = provider.apply_block_sparse_attention(patch, trans)
    trans["chunked_attention_override"] = provider.make_chunked_override(patch)
    override = trans["optimized_attention_override"]
    assert spark_owner(override, supported) is patch
    assert spark_options_owner(trans, supported) is patch
    assert spark_owner(override, lambda fn: False) is None
    class Patcher:
        callbacks = {"on_prepare_state": {"block_sparse_attention": [prepare]},
                     "on_cleanup": {"block_sparse_attention": [cleanup]}}
    assert spark_callbacks_match(Patcher(), trans, supported)
    prepare(None, None, trans)
    assert trans["optimized_attention_override"] is override
    trans["chunked_attention_override"] = provider.make_chunked_override(provider.SparseAttnPatch())
    assert spark_options_owner(trans, supported) is None
    assert not spark_callbacks_match(Patcher(), trans, supported)


def test_other_modes_uninstalled_and_nested_override_fail_closed(provider):
    patch = provider.SparseAttnPatch()
    supported = lambda fn: False
    uninstalled = provider.make_attention_override(patch, None)
    assert spark_owner(uninstalled, supported) is None
    trans = {}
    provider.install_override(patch, trans)
    override = trans["optimized_attention_override"]
    assert spark_owner(override, supported) is patch
    patch.spark_attn = False
    assert spark_owner(override, supported) is None
    patch.spark_attn = True
    second = provider.SparseAttnPatch()
    provider.install_override(second, trans)
    assert spark_owner(trans["optimized_attention_override"], supported) is None


def test_asag_route_capabilities(provider, monkeypatch):
    # Load the real NAG/ASAG module without requiring ComfyUI on the CPU unit-test job.
    spec = importlib.util.spec_from_file_location("slrd_spark_nag_test", Path(__file__).resolve().parents[1] / "krea2_nag.py")
    nag = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, nag)
    spec.loader.exec_module(nag)
    trans = {}
    provider.install_override(provider.SparseAttnPatch(), trans)
    override = trans["optimized_attention_override"]
    monkeypatch.setattr(nag, "is_core_attention_backend", lambda fn: False)
    assert nag.attention_override_supported(override)
    assert not nag.is_core_sparse_override(override)
    route = nag.override_route(override)
    assert route.kind == "spark_attn"
    assert route.sparse and route.order_sensitive
    assert not route.rectangular and not route.key_bias and not route.exact_dense


def test_spark_partition_policy_uses_image_tokens_and_excludes_dense_blocks(provider, monkeypatch):
    from types import SimpleNamespace
    import torch

    spec = importlib.util.spec_from_file_location("slrd_spark_policy_test", Path(__file__).resolve().parents[1] / "krea2_nag.py")
    nag = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, nag)
    spec.loader.exec_module(nag)
    calls = []

    def sparse(q, k, v, *, topk_ratio, scale):
        calls.append((q.shape, k.shape, v.shape, topk_ratio, scale))
        return q, q.new_zeros(q.transpose(1, 2).shape[:-1], dtype=torch.float32)

    monkeypatch.setitem(sys.modules, "comfy_kitchen", SimpleNamespace(
        spark_attention_with_lse=sparse, spark_attention_lse_is_available=lambda dev, width: width == 128))
    patch = provider.SparseAttnPatch()
    patch.min_tokens, patch.topk_ratio, patch.sigma_start, patch.sigma_end = 12288, 0.2, 0.8, 0.2
    patch.dense_reason = lambda options, size, i: "dense-block exclusion" if i == 1 else None
    options = {"sigmas": torch.tensor([0.5])}
    provider.install_override(patch, options)
    override = options["optimized_attention_override"]
    blocks = [SimpleNamespace(attn=SimpleNamespace(headdim=width)) for width in (128, 128, 96)]
    device = torch.device("cuda")
    assert nag._spark_partitions(options, override, 7744, device, torch.float16, blocks)[0] is None
    for tokens in (24025, 73984):
        kernel, reasons = nag._spark_partitions(options, override, tokens, device, torch.float16, blocks)
        assert reasons == (None, "dense-block exclusion", "Spark LSE kernel unavailable for head width")
        q = torch.zeros(1, 2, 64, 128, dtype=torch.float16)
        out, lse = nag.ops.attention_lse(kernel, q, q, q, 0.07)
        torch.testing.assert_close(out, q)
        assert lse.shape == (1, 2, 64)
    assert calls == [(torch.Size((1, 64, 2, 128)),) * 3 + (0.2, 0.07)] * 2
    outside = dict(options, sigmas=torch.tensor([0.95]))
    assert nag._spark_partitions(outside, override, 24025, device, torch.float16, blocks)[1] == (
        "outside Spark sigma window",) * len(blocks)
