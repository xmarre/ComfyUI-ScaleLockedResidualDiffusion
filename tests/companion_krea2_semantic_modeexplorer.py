"""Prompt weighting with ModeExplorer feature guidance, ReDiverse and Spectrum (real ComfyUI, tiny Krea 2, CPU).

Runs the Scale-Locked sampler with Prompt Weighting (several group windows, ASAG restricted to the
planner) on a model that also carries ModeExplorer feature guidance or a ReDiverse first-step adapter,
under Spectrum forecasting. It checks that every companion completes its own contract (ModeExplorer
trace, ReDiverse adaptation, Spectrum qualification, no fallback), that token guidance acts in the
planner, that the guided-call accounting of every pass holds with the companions' auxiliary forwards,
and that the generation provenance names the companions' wrappers. These are routing and contract
checks; they establish nothing about image quality, GPU backends or speed.

It uses ModeExplorer's own test fixtures and is run from ModeExplorer's tests directory (so that
ComfyUI is configured by ModeExplorer's test modules before anything imports it), with this package's
checkout in MODEEXPLORER_SCALE_LOCKED as in ModeExplorer's own Scale-Locked tests:

    cp tests/companion_krea2_semantic_modeexplorer.py <ModeExplorer>/tests/
    cd <ModeExplorer> && PYTHONPATH=<ComfyUI>:<Spectrum>:<ModeExplorer> \\
        MODEEXPLORER_SCALE_LOCKED=<this checkout> python -m pytest tests/companion_krea2_semantic_modeexplorer.py
"""
import asyncio
import importlib.util
import logging
import os
from pathlib import Path
import sys

import pytest
import torch

if not os.environ.get("MODEEXPLORER_SCALE_LOCKED"):
    pytest.skip("MODEEXPLORER_SCALE_LOCKED (this package's checkout) is not set", allow_module_level=True)
pytest.importorskip("comfyui_spectrum_krea2")

from test_comfy_integration import model, traces  # noqa: E402,F401 - ModeExplorer fixtures
from test_rediverse_integration import rediverse, workspace  # noqa: E402,F401
from test_spectrum_integration import logs, spectrum  # noqa: E402
from comfyui_spectrum_krea2.runtime import CURRENT  # noqa: E402
from mode_explorer.nodes import ModeExplorer  # noqa: E402

ROOT = Path(os.environ["MODEEXPLORER_SCALE_LOCKED"]).resolve()
PROMPT = "photo of (ohwx_person:2@id) woman, (red hair:1.5@hair), (soft light:2@light)"
OVERRIDES = "hair: sigma_start=0.8 sigma_end=0\nlight: schedule=linear_decay"


def _fake_clip_class():
    spec = importlib.util.spec_from_file_location("companion_semantic_smoke", ROOT / "tests" / "smoke_krea2_semantic.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.FakeKrea2Clip


@pytest.fixture
def scale_locked(model):
    import nodes

    assert asyncio.run(nodes.load_custom_node(str(ROOT)))
    mappings = nodes.NODE_CLASS_MAPPINGS
    package = mappings["Krea2PromptWeighting"].__module__.rpartition(".")[0]
    inner = model.get_model_object("diffusion_model")
    clip = _fake_clip_class()(torch, inner.txtlayers * inner.txtdim)
    clip.package = package
    cond, _, _ = mappings["Krea2WeightedPromptEncode"]().encode(clip, PROMPT)
    settings_node = mappings["Krea2ASAGSettings"]()
    defaults = {name: spec[1]["default"] for name, spec in settings_node.INPUT_TYPES()["required"].items()}
    asag = settings_node.build(**dict(defaults, preset="advanced", strength=1.5, reference_mode="zero_conditioning",
                                      execution="partitioned", stage_scope="planner_only"))[0]
    settings = mappings["Krea2PromptWeighting"]().apply(cond, True, "planner_only", OVERRIDES, "coupled", False,
                                                         "log", asag=asag)[0]
    assert settings.asag.token_guidance.slots == 3
    return mappings, sys.modules[package + ".krea2_nag"], sys.modules[package + ".nodes"], cond, settings


def _sample(scale_locked, guided, caplog, sampler="er_sde"):
    mappings, nag, nodes_module, cond, settings = scale_locked
    requests, manifests = [], []
    report, provenance = nodes_module._report_krea2_nag, nag.report_generation_provenance

    def capture(request, context=None):
        requests.append(request)
        return report(request, context)

    def capture_manifest(request, context=None):
        manifests.append(provenance(request, context))
        return manifests[-1]

    nodes_module._report_krea2_nag, nag.report_generation_provenance = capture, capture_manifest
    caplog.clear()
    caplog.set_level(logging.INFO)
    negative = [[torch.zeros_like(cond[0][0][:, :3]), {}]]
    if sampler == "sa_solver_pece":
        from comfyui_spectrum_krea2.nodes import SpectrumApplyKrea2

        guided, = SpectrumApplyKrea2().apply(
            guided, enabled=True, preset="turbo", degree=1, warmup=2, tail=1,
            window=1, bootstrap=True, debug=True, sa_pece_forecast_policy="max_speed")
    else:
        guided = spectrum(guided)
    try:
        with torch.inference_mode():
            _, planner, _ = mappings["Krea2TurboFlowAlignedRegenerate"]().sample(
                guided, cond, negative, {"samples": torch.zeros(1, 16, 1, 24, 28)}, 902, .01, 0., 0.,
                steps=12, sampler_name=sampler, regeneration_mode="planner_final_upscale_only",
                latent_upscale_method="interpolate", handoff_diagnostics="off", asag=settings,
                sa_planner_spectrum_forecasts=True)
    finally:
        nodes_module._report_krea2_nag, nag.report_generation_provenance = report, provenance
    assert torch.isfinite(planner["samples"]).all()
    (request,) = requests
    roles = {owner.stage_role: owner.stats.token_guided_calls for owner in request.owners}
    assert roles.get("planner", 0) > 0 and set(roles) == {"planner"}, roles
    (manifest,) = manifests
    spectrum_report = logs(caplog, "Spectrum Krea 2 summary: ")[0]
    assert spectrum_report["fallback"] is None and spectrum_report["nag"]["qualified"], spectrum_report
    assert spectrum_report["nag"]["nag_actual"] == spectrum_report["nag"]["nag_actual_expected"], spectrum_report
    assert CURRENT.get() is None
    return request, manifest, spectrum_report


def test_prompt_weighting_with_modeexplorer_and_spectrum(caplog, model, scale_locked):
    guided, = ModeExplorer().apply(model, adaptive=False, diagnostics=True, initialization=True)
    request, manifest, report = _sample(scale_locked, guided, caplog)
    trace, = logs(caplog, "MODEEXPLORER_TRACE ")
    assert trace["completed"] and trace["feature_reference_dit_calls"] >= 1, trace
    planner = manifest["stages"][0]
    assert planner["stage_role"] == "planner" and planner["installed"]
    # The token regime changes with sigma (a linear slot): the planner's guided forwards are all actual.
    assert report["nag"]["nag_forecast"] == 0, report["nag"]
    wrappers = repr(planner["model_patches"])
    assert "mode_explorer" in wrappers, wrappers


def test_prompt_weighting_with_rediverse_and_spectrum(caplog, model, workspace, scale_locked):
    request, manifest, report = _sample(scale_locked, rediverse(model, diagnostics=True), caplog)
    found = traces(caplog)
    assert len(found) == 1 and found[0]["stage"] == "planner", found
    assert found[0]["rediverse"]["adapted_evaluations"] == 1, found[0]["rediverse"]
    planner = manifest["stages"][0]
    assert planner["counts"]["token_guided_calls"] > 0
    assert "mode_explorer" in repr(planner["model_patches"]), planner["model_patches"]


@pytest.fixture
def spark_model(model, monkeypatch):
    """The actual pinned standalone generic dispatcher on native CPU Krea 2.

    H3-specific imports and CUDA kernel execution are outside this test.
    """
    import ast
    from types import ModuleType, SimpleNamespace
    import comfy
    source = ROOT / "_spark" / "nodes.py"
    if not source.is_file():
        pytest.skip("pinned Spark-Attn source not installed")
    provider = ModuleType("test_real_slrd_spark.nodes")
    monkeypatch.setitem(sys.modules, provider.__name__, provider)
    provider.__dict__.update(comfy=comfy, torch=torch, logging=logging,
                             MiniMaxH3Model=(), HEAD_DIM=128, BLOCK_SIZE=64,
                             SparkAttnPatch=object, SparkAttnExtension=object,
                             ck=SimpleNamespace(sol_attn_is_available=lambda device: False))
    names = {"SparseAttnPatch", "make_attention_override", "install_override",
             "make_chunked_override", "apply_block_sparse_attention", "_ineligible"}
    tree = ast.parse(source.read_text())
    body = [node for node in tree.body if getattr(node, "name", None) in names]
    assert {node.name for node in body} == names
    exec(compile(ast.Module(body=body, type_ignores=[]), str(source), "exec"), vars(provider))
    return provider.apply_block_sparse_attention(
        model, tau=1.3, topk_ratio=0.2, vsa=False, spark_attn=True,
        start_percent=0.2, end_percent=0.8, min_tokens=0, dense_blocks=set(),
        sink_conditioning="off", extra_tokens=0, verbose=False)


@pytest.mark.parametrize("kind", ["feature", "rediverse"])
def test_prompt_weighting_with_spark_attn_and_companions(
        caplog, spark_model, workspace, scale_locked, kind):
    mappings, nag, _, cond, settings = scale_locked
    override = spark_model.model_options["transformer_options"]["optimized_attention_override"]
    assert nag.override_route(override).kind == "spark_attn"
    # Preserve text mass, as in the selective token-odds guidance operator.
    from dataclasses import replace
    token = replace(settings.asag.token_guidance, mass_policy="preserve_text_mass")
    settings = replace(settings, asag=replace(settings.asag, token_guidance=token))
    scale_locked = (*scale_locked[:-1], settings)
    if kind == "feature":
        guided, = ModeExplorer().apply(spark_model, adaptive=False, diagnostics=True)
    else:
        guided = rediverse(spark_model, diagnostics=True)
    request, manifest, report = _sample(scale_locked, guided, caplog)
    trace, = traces(caplog)
    if kind == "feature":
        assert trace["feature_reference_dit_calls"] >= 1, trace
    else:
        assert trace["rediverse"]["adapted_evaluations"] == 1, trace
    counts = manifest["stages"][0]["counts"]
    assert counts["token_guided_calls"] > 0
    assert counts["spark_partition_calls"] == 0
    assert counts["positive_text_backends"]["pytorch_flash_cpu"] >= counts["token_guided_calls"]
    assert spark_model.model_options["transformer_options"]["optimized_attention_override"] is override



@pytest.mark.parametrize("sampler", ["er_sde", "sa_solver_pece"])
def test_spark_partition_mode_native_dense_fallback(caplog, spark_model, scale_locked, monkeypatch, sampler):
    from dataclasses import replace

    _, nag, _, _, settings = scale_locked
    token = replace(settings.asag.token_guidance, group_overrides=())
    settings = replace(settings, asag=replace(settings.asag, execution="partitioned_spark", token_guidance=token))
    # CPU can exercise the routing and forecast ownership, but it has no
    # qualified INT8 fallback. Keep the native exact kernel's tensor contract.
    monkeypatch.setattr(nag.ops, "int8_lse_kernel",
                        lambda device, dtype, width, text_kernel: (
                            nag.ops.LSEKernel("cpu_int8_stand_in", text_kernel.function), ()))
    request, manifest, report = _sample((*scale_locked[:-1], settings), spark_model, caplog, sampler)
    counts = manifest["stages"][0]["counts"]
    assert counts["quantized_partition_calls"] > 0
    assert counts["spark_partition_calls"] == counts["spark_runtime_fallbacks"] == 0
    assert sum(counts["spark_partition_fallbacks"].values()) == counts["quantized_partition_calls"]
    assert "partitioned_spark" in request.owners[0].stats.executions
    assert report["fallback"] is None
    assert report["forecast"] > 0
    assert report["nag"]["regime_resets"] >= 1  # ASAG switches off while token guidance stays active.
    if sampler == "sa_solver_pece":
        assert report["nag"]["nag_pece_solver_skip"] > 0
    else:
        assert report["nag"]["nag_forecast"] > 0


@pytest.mark.parametrize("sampler", ["er_sde", "sa_solver_pece"])
def test_spark_partition_mode_native_eligible_dispatch(caplog, spark_model, scale_locked, monkeypatch, sampler):
    from dataclasses import replace
    _, nag, _, _, settings = scale_locked
    token = replace(settings.asag.token_guidance, group_overrides=(), mass_policy="preserve_text_mass")
    settings = replace(settings, asag=replace(settings.asag, execution="partitioned_spark", token_guidance=token))
    calls = []

    basis = dict(version=1, requested="batched", fallback=0, batched=0)

    def eligible(options, previous, image_tokens, device, dtype, blocks):
        def run(q, k, v, scale):
            calls.append(q.shape)
            basis["fallback"] += 1
            return nag.ops._flash_cpu(q, k, v, scale)
        run.basis_stats = basis.copy
        return nag.ops.LSEKernel("instrumented_spark_cpu", run), (None,) * len(blocks)

    monkeypatch.setattr(nag, "_spark_partitions", eligible)
    monkeypatch.setattr(nag.ops, "int8_lse_kernel",
                        lambda device, dtype, width, text_kernel: (
                            nag.ops.LSEKernel("cpu_int8_stand_in", text_kernel.function), ()))
    # This fixture intentionally emulates an eligible kernel; no CUDA claim.
    monkeypatch.setattr(nag, "_spark_tensor_reason", lambda *args: None)
    request, manifest, report = _sample((*scale_locked[:-1], settings), spark_model, caplog, sampler)
    counts = manifest["stages"][0]["counts"]
    assert counts["spark_partition_calls"] == len(calls) > 0
    assert counts["spark_runtime_fallbacks"] == 0
    assert counts["quantized_partition_calls"] == 0
    assert request.owners[0].stats.spark_basis_fallbacks == len(calls)
    assert report["forecast"] > 0


@pytest.mark.skipif(os.environ.get("SLRD_TEST_CORE_SPARK") != "1", reason="requires the pinned native core Spark runtime")
def test_native_core_spark_late_dense_selector(caplog, model, scale_locked):
    from comfy_extras import nodes_sparse_attention
    from comfy.ldm.modules import attention

    spark = nodes_sparse_attention.apply_block_sparse_attention(
        model, tau=1.3, topk_ratio=0.2, vsa=False, spark_attn=True,
        start_percent=0.2, end_percent=0.8, min_tokens=0, dense_blocks=set(),
        sink_conditioning="off", extra_tokens=0, verbose=False)
    trans = spark.model_options["transformer_options"]
    original = trans["optimized_attention_override"]
    late = spark.clone()
    late.set_model_optimized_attention(attention.attention_pytorch)
    dense = late.model_options["transformer_options"]["optimized_attention_override"]
    _, nag, _, _, _ = scale_locked
    normalized = nag.spark.rebind_after_dense_selector(late, nag._dense_override)
    assert normalized is not late
    rebound = normalized.model_options["transformer_options"]["optimized_attention_override"]
    assert nag.spark.spark_owner(rebound, nag._dense_override) is nag.spark.spark_owner(original, nag._dense_override)
    assert nag.spark.spark_dense_override(rebound) is dense
    # The sampler must accept the original late-selector branch without
    # modifying it; the actual CPU provider falls back to dense.
    request, manifest, report = _sample(scale_locked, late, caplog)
    assert manifest["stages"][0]["counts"]["token_guided_calls"] > 0
    assert report["fallback"] is None
    assert trans["optimized_attention_override"] is original
    assert late.model_options["transformer_options"]["optimized_attention_override"] is dense


def test_real_selector_stage_crossover(spark_model, scale_locked, monkeypatch):
    """Actual SparseAttnPatch policy, only the CUDA capability is simulated."""
    import comfy_kitchen
    from types import SimpleNamespace
    _, nag, _, _, _ = scale_locked
    trans = spark_model.model_options["transformer_options"]
    previous = trans["optimized_attention_override"]
    patch = nag.spark.spark_owner(previous, nag._dense_override)
    monkeypatch.setattr(comfy_kitchen, "spark_attention_with_lse", lambda *a: None, raising=False)
    monkeypatch.setattr(comfy_kitchen, "spark_attention_lse_is_available", lambda d, w: True, raising=False)
    patch.dense_blocks = {0, 1, 27}
    patch.topk_ratio = .05
    blocks = [SimpleNamespace(attn=SimpleNamespace(headdim=128)) for _ in range(28)]

    def eligible(n, sigma):
        options = dict(trans, sigmas=torch.tensor([sigma]))
        _, reasons = nag._spark_partitions(options, previous, n, torch.device("cuda"), torch.float16, blocks)
        return [i for i, why in enumerate(reasons) if why is None]

    window = (patch.sigma_start + patch.sigma_end) / 2
    sparse = list(range(2, 27))
    for threshold in (32768, 16384):
        patch.min_tokens = threshold
        assert eligible(7776, window) == eligible(threshold - 1, window) == []
        assert eligible(threshold, window) == eligible(73926, window) == sparse
        assert eligible(23940, window) == (sparse if threshold == 16384 else [])
        assert eligible(73926, patch.sigma_start + 1.) == []


@pytest.mark.parametrize("solver", ["er_sde", "sa_solver_pece"])
def test_first_only_planner_with_completed_restart(caplog, model, scale_locked, solver):
    mappings, _, _, cond, settings = scale_locked
    guided, = ModeExplorer().apply(model, mode="Early Structural (B0)", diagnostics=True)
    caplog.set_level(logging.INFO)
    outputs = []
    with torch.inference_mode(), torch.random.fork_rng(devices=[]):
        for ambient in (23, 971):
            caplog.clear()
            torch.random.default_generator.manual_seed(ambient)
            before = torch.get_rng_state()
            output, _, _ = mappings["Krea2TurboFlowAlignedRegenerate"]().sample(
                spectrum(guided), cond, [[torch.zeros_like(cond[0][0][:, :3]), {}]],
                {"samples": torch.zeros(1, 16, 1, 24, 28)}, 902, .01, 0., 0.,
                steps=12, sampler_name="er_sde", highres_sampler_name=solver,
                stage_megapixels="0.02", composition_lock_sigma=.6, asag=settings,
                first_stage_source="completed_planner_independent_noise", first_stage_steps=5)
            assert torch.equal(before, torch.get_rng_state())
            assert CURRENT.get() is None
            outputs.append(output["samples"].clone())
    assert torch.equal(*outputs)
    assert torch.isfinite(output["samples"]).all()
    active = [r for r in traces(caplog) if r.get("feature_attempts")]
    assert len(active) == 1 and active[0]["stage"] == "planner", active
    reports = logs(caplog, "Spectrum Krea 2 summary: ")
    assert [r["stage"] for r in reports] == ["planner", "highres", "highres"]
    # ModeExplorer counts every eligible proposal, including unapplied proposals.
    assert [(r["stage"], d["step"]) for r in reports for d in r["denoiser_decisions"]
            if d.get("feature_edit_attempted")] == [("planner", 0)]
    assert all(r["fallback"] is None and r["denoiser_decisions"][0]["route"] == "actual" for r in reports)
    assert reports[1]["denoiser_calls"] == (9 if solver == "sa_solver_pece" else 5)
    assert CURRENT.get() is None
