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


@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16", "float32"])
def test_symmetric_text_propagation_identical_conditioning(dtype_name, monkeypatch):
    import torch
    from types import SimpleNamespace
    spec = importlib.util.spec_from_file_location("slrd_spark_sham_test", Path(__file__).resolve().parents[1] / "krea2_nag.py")
    nag = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, nag)
    spec.loader.exec_module(nag)
    dtype = getattr(torch, dtype_name)
    gen = torch.Generator().manual_seed(7)
    p, i, h, d = 13, 71, 2, 32
    kernel = nag.ops.LSEKernel("cpu_flash", nag.ops._flash_cpu)
    owner = SimpleNamespace(stats=nag.NAGStats())
    override = nag._AttentionOverride(SimpleNamespace(kernel=kernel, owner=owner), None)
    # Propagate identical text streams through several synthetic blocks. The
    # exact same arithmetic must not create artificial reference contrast.
    txt = torch.randn(1, h, p, d, generator=gen).to(dtype)
    ref = txt.clone()
    for _ in range(4):
        image = torch.randn(1, h, i, d, generator=gen).to(dtype)
        joined = torch.cat((txt, image, ref), dim=2)
        txt = override._partition_rows(joined, joined, joined, p, i, 0, p, {})
        ref = override._partition_rows(joined, joined, joined, p, i, p + i, p, {})
        torch.testing.assert_close(txt, ref, rtol=0, atol=0)
    assert owner.stats.partition_attention_calls == 16


def test_spark_capture_preflight(provider, monkeypatch):
    import torch
    from types import SimpleNamespace
    spec = importlib.util.spec_from_file_location("slrd_spark_capture_test", Path(__file__).resolve().parents[1] / "krea2_nag.py")
    nag = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, nag)
    spec.loader.exec_module(nag)
    patch = provider.SparseAttnPatch()
    patch.min_tokens, patch.topk_ratio = 0, 0.2
    trans = {}
    provider.install_override(patch, trans)
    monkeypatch.setitem(sys.modules, "comfy_kitchen", SimpleNamespace(
        spark_attention_with_lse=lambda *a, **k: None,
        spark_attention_lse_is_available=lambda *a: True))
    monkeypatch.setattr(nag, "_spark_stream_capturing", lambda device: True)
    kernel, reasons = nag._spark_partitions(trans, trans["optimized_attention_override"], 73984,
                                            torch.device("cuda"), torch.float16, (object(),))
    assert kernel is None and "uncaptured CUDA stream" in reasons[0]


def test_operator_benchmark_uses_selective_values_and_bounded_production_correction(monkeypatch):
    import torch
    spec = importlib.util.spec_from_file_location("spark_asag_benchmark",
        Path(__file__).resolve().parents[1] / "tools" / "benchmark_spark_asag.py")
    benchmark = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(benchmark)
    image = (torch.zeros(1, 1, 2, 4), torch.zeros(1, 1, 2))
    text = (torch.ones(1, 1, 2, 4), torch.zeros(1, 1, 2))
    ref = (torch.zeros_like(text[0]), torch.full_like(text[1], -1))
    # A nonuniform group value makes the reweighted mixture observable.
    group = (torch.full_like(text[0], 2), torch.full_like(text[1], -0.69314718056))
    a = benchmark.operator(image, text, ref, [group + (0.0,)])
    b = benchmark.operator(image, text, ref, [group + (1.38629436112,)])
    torch.testing.assert_close(a["text_mass"], b["text_mass"], rtol=0, atol=0)
    assert not torch.equal(a["text_mixture"], b["text_mixture"])
    assert not torch.equal(a["raw"], b["raw"])
    bounded = benchmark.operator(image, text, ref, [group + (1.38629436112,)], strength=100)
    assert (bounded["delivered"].norm(dim=-1) <=
            (bounded["output"] - bounded["delivered"]).norm(dim=-1) + 1e-6).all()


def test_benchmark_replay_counts_original_keys_and_partial_tiles():
    import torch

    spec = importlib.util.spec_from_file_location("spark_route_benchmark",
        Path(__file__).resolve().parents[1] / "tools" / "benchmark_spark_asag.py")
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    order = torch.arange(65).flip(0).view(1, 1, 65)
    # First query block retains both tiles, last query block only the
    # one-row partial tile. The dead list suffix contains garbage.
    ids = torch.tensor([1, 0, 1, -32768], dtype=torch.int16)
    counts = torch.tensor([2, 1], dtype=torch.int32)
    ws = torch.cat((ids.view(torch.uint8), counts.view(torch.uint8)))
    plan = dict(NQ=2, NTB=2, idx=0, cnt=8)
    for row, exact in ((0, 1), (64, 65)):
        result = bench.route_summary(ws, plan, order, torch.tensor([row]))
        assert result["exact_key_fraction"]["mean"] == pytest.approx(exact / 65)
        assert result["tail_keys"]["mean"] == 65 - exact
    ws.view(torch.int16)[0] = 0
    with pytest.raises(RuntimeError, match="duplicate"):
        bench.route_summary(ws, plan, order, torch.tensor([64]))


def test_fixture_preserves_joint_layout_and_never_overwrites(monkeypatch, tmp_path):
    import math
    from types import SimpleNamespace
    import torch

    spec = importlib.util.spec_from_file_location("fixture_nag",
        Path(__file__).resolve().parents[1] / "krea2_nag.py")
    nag = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, nag)
    spec.loader.exec_module(nag)
    call = SimpleNamespace(owner=SimpleNamespace(stage_role="intermediate"),
                           streams=(("global", 70, 7),), positive_tokens=5, image_tokens=65)
    path = tmp_path / "capture.pt"
    monkeypatch.setattr(nag, "_CAPTURE", "intermediate:2:" + str(path))
    q = torch.randn(1, 77, 4, 16).transpose(1, 2)
    k, v = (torch.randn(1, 4, 77, 16) for _ in range(2))
    args = (q, k, v, [(torch.tensor([2, 3]), math.log(2.), ())], None, math.log(.35), 1.)
    nag._capture_partition(call, 1, *args)
    assert not path.exists()
    nag._capture_partition(call, 2, *args)
    original = path.read_bytes()
    data = torch.load(path, weights_only=True)
    for name, x in zip(("q", "k", "v"), (q, k, v)):
        assert data[name].stride() == x.stride()
        assert torch.equal(torch.cat((data["text_"+name], data[name], data["ref_"+name]), 2), x)
    assert data["groups"] == [([2, 3], 2.)]
    assert data["scale"] == .25 and data["text_gain"] == pytest.approx(.35)
    q.zero_()
    nag._capture_partition(call, 2, *args)
    assert original == path.read_bytes()


def test_matched_benchmark_arms_and_reference_metrics(monkeypatch):
    """CPU stand-ins for CUDA timing, grouped/dense kernels and fused writer."""
    import json
    from types import SimpleNamespace
    import torch

    spec = importlib.util.spec_from_file_location("spark_matched_benchmark",
        Path(__file__).resolve().parents[1] / "tools" / "benchmark_spark_asag.py")
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    args = SimpleNamespace(positive_tokens=5, reference_tokens=4, heads=4, width=16,
                           dtype="float32", seed=1, keep=.05, repeats=1, query_samples=3,
                           compare_reference=True, compare_fusion=False, fixture=None,
                           strength=1., text_gain=.35, groups="[[[0,2],2]]", routes=False)
    device = torch.device("cpu")
    fixture = bench.synthetic(65, args, device)
    seen = []
    counts = dict(version=1, batched=0, fallback=0, requested="batched")

    def partition(q, k, v, scale):
        seen.append((q.data_ptr(), k.data_ptr(), v.data_ptr()))
        return bench.ops.attention_lse_math(q, k, v, scale)

    def sparse(q, k, v, topk_ratio, scale):
        assert topk_ratio == .05
        counts["batched"] += 1
        out, log = partition(*(x.transpose(1, 2) for x in (q, k, v)), scale)
        return out.transpose(1, 2), log

    def write(image, li, lr, text, lt, _, parts, out, *rest):
        out.copy_(bench.operator((image, li), (text, lt), (text, lr), parts)["output"])
        return True

    monkeypatch.setitem(sys.modules, "comfy_kitchen", SimpleNamespace(
        spark_attention_with_lse=sparse, spark_basis_stats=counts.copy))
    monkeypatch.setitem(sys.modules, "krea2_asag_triton", SimpleNamespace(try_span=write))
    monkeypatch.setattr(bench, "measure", lambda fn, *a: (fn(), {"calls": 1, "wall_ms_median": 1.}))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "test")
    monkeypatch.setattr(bench.ops, "lse_kernel", lambda *a: (
        bench.ops.LSEKernel("math", bench.ops.attention_lse_math), ()))
    monkeypatch.setattr(bench.ops, "int8_lse_kernel", lambda *a, **kw: (
        bench.ops.LSEKernel("dense", partition), ()))
    monkeypatch.setattr(bench.ops, "lse_only_kernel", lambda *a, **kw: (
        bench.ops.LSEOnlyKernel("only", bench.ops.reference_lse_math), ()))
    metrics = bench.run(fixture, args, device)
    json.dumps(metrics, allow_nan=False)
    assert len(seen) == 3 and len(set(seen)) == 1
    assert metrics["spark"]["basis"]["batched"] == 1
    assert metrics["spark"]["batched_qualified"]
    assert metrics["spark_vs_dense"]["competition_abs_error"]["max"] == 0.
    assert metrics["reference"]["guided_relative_rms"] < 1e-5
    def fallback(*a, **kw):
        counts["fallback"] += 1
        return sparse(*a, **kw)
    monkeypatch.setattr(sys.modules["comfy_kitchen"], "spark_attention_with_lse", fallback)
    def replay(q, k, v, **kw):
        assert kw["scale"] == .125 and kw["topk_ratio"] == .05
        y, lse = partition(*(t.transpose(1, 2) for t in (q, k, v)), kw["scale"])
        kw["_lse"].copy_(lse)
        return y.transpose(1, 2)
    monkeypatch.setitem(sys.modules, "comfy_kitchen.backends",
                        SimpleNamespace(cuda=SimpleNamespace(sol_attn=replay)))
    args.routes = True
    metrics = bench.run(dict(fixture, scale=.125), args, device)
    assert not metrics["spark"]["batched_qualified"]
    assert metrics["routing_replay"]["matches_timed_sample"]


def test_trace_associates_delayed_kernels_by_process_and_launch():
    import sqlite3

    spec = importlib.util.spec_from_file_location("krea_trace",
        Path(__file__).resolve().parents[1] / "tools" / "summarize_krea2_trace.py")
    trace = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trace)
    with sqlite3.connect(":memory:") as db:
        db.executescript("""
        CREATE TABLE StringIds(id,value);
        INSERT INTO StringIds VALUES(1,'cudaLaunchKernel'),(2,'_write'),(3,'cudaStreamSynchronize');
        CREATE TABLE NVTX_EVENTS(start,end,globalTid,text,textId);
        INSERT INTO NVTX_EVENTS VALUES(10,30,16777217,'SLRD/final/model_prediction',NULL),
           (12,20,16777217,'SLRD/final/fused_asag',NULL);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start,correlationId,nameId,globalTid);
        INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(13,4,1,16777217),(25,5,3,16777217);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(globalPid,correlationId,deviceId,shortName,demangledName,
           gridX,gridY,gridZ,blockX,blockY,blockZ,registersPerThread,start,end);
        INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(16777216,4,0,2,2,1,1,1,256,1,1,88,60,1060),
            (33554432,4,0,2,2,1,1,1,256,1,1,88,60,1060);
        """)
        data = trace.summarize(db)
    kernel, = data["kernels"]
    assert kernel["scope"] == "SLRD/final/fused_asag"
    assert kernel["launches"] == 1 and kernel["kernel_ms"] == .001
    assert data["ranges"][0]["sync_apis"] == 1


def test_spark_shadow_compare_and_summary():
    import json
    import torch

    spec = importlib.util.spec_from_file_location(
        "slrd_spark_shadow_test", Path(__file__).resolve().parents[1] / "krea2_spark_shadow.py")
    shadow = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shadow)
    gen = torch.Generator().manual_seed(3)
    out = torch.randn(1, 3, 100, 8, generator=gen)
    lse = torch.randn(1, 3, 100, generator=gen)
    error = torch.linspace(-.2, .2, 300).view(1, 3, 100)
    result = shadow.compare((out * 1.1, lse + error), (out, lse), rows=10)
    assert result["output_rows"] == 10
    assert result["out_rrms"] == pytest.approx(.1, rel=1e-4)
    assert result["abs_lse_err"]["max"] == pytest.approx(.2, rel=1e-5)
    assert result["mass_bound_p99"] == pytest.approx(.25 * result["abs_lse_err"]["p99"])
    assert shadow.compare((out, lse + float("nan")), (out, lse)) == {"nonfinite": True}

    def line(stage, block, rrms):
        dist = {"p99": rrms}
        return json.dumps({"stage": stage, "tokens": 100, "block": block, "out_rrms": rrms,
                           "abs_lse_err": dist, "mass_bound_p99": rrms / 4})

    lines = [line("final", b, .01) for b in range(2, 8)] + [line("final", 9, .05), line("final", 9, .04),
                                                            json.dumps({"stage": "final", "tokens": 100,
                                                                        "nonfinite": True})]
    summary = shadow.summarize(lines)["final:100"]
    assert summary["calls"] == 9 and summary["nonfinite"] == 1 and summary["blocks"] == 7
    assert summary["outlier_blocks"] == ["9"]
    assert summary["block_out_rrms_median"]["9"] == pytest.approx(.045)
    assert summary["out_rrms_max"] == .05
