"""ASAG resolution compensation and resolution diagnostics with real ComfyUI (tiny random Krea 2, CPU).

Checks, inside the native transformer and through the Scale-Locked sampler:
compensation is exactly the shared text-key offset (equivalent to the
matching text_attention_gain, with and without a positive-anchored
reference), measurement-only diagnostics reproduce native attention and
collect one record per evaluation, diagnostics on/off output parity, the
planner reference leaves the planner bitwise unchanged, stage overrides
select their role and window, records carry every reference stream, the
correction statistics and each block's route, mixed-route parity is bounded
rather than bitwise, mixed-sigma batches are rejected, the probe runs in
both measurement modes with unique files, and the first-handoff experiment
widens a role's own window. These are execution
and numerical checks; they establish nothing about image quality, GPU
backends or speed.
"""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def _shared():
    spec = importlib.util.spec_from_file_location("smoke_krea2_nag_shared_resolution", HERE / "smoke_krea2_nag.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def transformer_checks(torch, model, base, nag, asag):
    inner = base.diffusion_model
    blocks = len(inner.blocks)
    g = torch.Generator().manual_seed(17)
    x = torch.randn(2, 16, 6, 10, generator=g)  # 3 x 5 = 15 image tokens per row
    tokens = 15
    timesteps = torch.tensor([600.0, 600.0])
    pos_entry = torch.randn(1, 3, 32, generator=g)
    positive = pos_entry.expand(2, -1, -1).contiguous()
    provided = torch.randn(1, 5, 32, generator=g)
    results = {}

    def run(cfg, stage="final", window=(1.0, 0.0), reference_tokens=None, sigmas=(0.6, 0.6)):
        settings = nag.NAGSettings(asag=cfg, sigma_start=window[0], sigma_end=window[1])
        options = {}
        owner = nag.install(options, model, settings, None, stage, positive=[[pos_entry, {}]],
                            reference_tokens=reference_tokens)
        trans = dict(options.get("transformer_options", {}))
        trans.update({"sigmas": torch.tensor(sigmas), "cond_or_uncond": [0]})
        with torch.no_grad(), owner.run_scope() as stats:
            out = inner(x, timesteps, positive, transformer_options=trans)
            owner.verify()
        return out, owner, stats

    with torch.no_grad():
        native = inner(x, timesteps, positive, transformer_options={"sigmas": torch.full((2,), 0.6)})

    beta, n_ref = 0.75, 5
    offset = beta * math.log(tokens / n_ref)
    for label, extra in (("rebalance_only", dict(strength=0.0)),
                         ("anchored_reference", dict(reference_mode="provided_conditioning", strength=1.5,
                                                     reference=provided, competition_basis="positive_anchored",
                                                     content_strength=0.0, competition_strength=1.0,
                                                     normalization="correction_l2"))):
        compensated, owner, stats = run(asag.ASAGConfig(
            execution="partitioned", resolution_compensation=beta, resolution_reference="fixed_tokens",
            resolution_reference_tokens=n_ref, **extra))
        assert stats.compensations == ((tokens, offset),), stats.compensations
        gained, _, gstats = run(asag.ASAGConfig(execution="partitioned", text_attention_gain=math.exp(offset),
                                                **extra))
        error = (compensated - gained).abs().max().item()
        assert error < 1e-5, (label, error)
        assert (compensated - native).abs().max().item() > 1e-3, label
        assert stats.rebalanced_calls == blocks == gstats.rebalanced_calls
        results[f"compensation_equals_gain_{label}"] = {"max_abs": error, "offset": offset}

    # beta = 0 at the same reference: no installation (identity), native output.
    settings = nag.NAGSettings(asag=asag.ASAGConfig(execution="partitioned", strength=0.0,
                                                    resolution_reference="fixed_tokens",
                                                    resolution_reference_tokens=n_ref))
    assert nag.install({}, model, settings, None, "final") is None
    # Equal resolution (N = N_ref): zero offset, known before any kernel is resolved; the
    # evaluation returns before arming an override (no route, no reference rows).
    same, owner, stats = run(asag.ASAGConfig(execution="partitioned", strength=0.0, resolution_compensation=1.0,
                                             resolution_reference="fixed_tokens",
                                             resolution_reference_tokens=tokens))
    assert stats.compensations == () and stats.active_forwards == 0 and stats.executions == ()
    assert stats.partition_attention_calls == 0 and torch.equal(same, native)
    results["equal_resolution_native_bitwise"] = True

    # Measurement only: partitioned recombination of native attention, one record per evaluation.
    measured, owner, stats = run(asag.ASAGConfig(execution="auto", strength=0.0, resolution_diagnostics=True))
    error = (measured - native).abs().max().item()
    assert error < 1e-5, error
    assert len(stats.resolution_records) == 1 and stats.partition_attention_calls > 0
    host = owner.resolution_report(stats)[0]
    meta = host["meta"]
    assert meta["image_tokens"] == tokens and meta["text_tokens"] == 3 and meta["grid_hw"] == (3, 5)
    assert meta["reference_streams"] == [] and abs(meta["sigma"] - 0.6) < 1e-6
    assert host["blocks_measured"] == list(range(blocks))
    # Every block was re-routed only for the measurement: recorded as such.
    assert meta["measurement_only_blocks"] == list(range(blocks))
    counts = host["stats"][..., 0]
    assert torch.all(counts == 2 * tokens), counts
    assert host["hist"].sum().item() == blocks * inner.heads * 2 * tokens
    summary = nag.ops.summarize_resolution(host)
    assert math.isfinite(summary["logit"]) and summary["lme_image"] == summary["lse_image"] - math.log(tokens)
    results["measurement_only"] = {"max_abs_vs_native": error, "summary": summary}

    # Diagnostics on/off parity with an active production-like operator (bitwise).
    production = dict(execution="partitioned", reference_mode="provided_conditioning", strength=2.0,
                      reference=provided, competition_basis="continuous", competition_anchor=1.0,
                      content_strength=0.0, competition_strength=1.0, normalization="correction_l2",
                      anchored_fast_path="auto", resolution_compensation=0.5, resolution_reference="fixed_tokens",
                      resolution_reference_tokens=n_ref)
    off, _, _ = run(asag.ASAGConfig(**production))
    on, owner, stats = run(asag.ASAGConfig(resolution_diagnostics=True, **production))
    assert torch.equal(off, on)
    host = owner.resolution_report(stats)[0]
    assert host["meta"]["reference_streams"] == [("global", 5)]
    assert host["meta"]["measurement_only_blocks"] == [] and host["meta"]["rerouted_blocks"] == []
    assert host["meta"]["unmeasured_execution"] == "partitioned"  # every block runs its operator anyway
    st = host["stats"]
    ref = nag.ops.RES
    assert torch.all(host["refs"][..., 0, nag.ops.REF["count"]] == 2 * tokens)
    # Effective log-odds = native + offset for every (block, head).
    torch.testing.assert_close(st[..., ref["logit_eff"]] - st[..., ref["logit"]],
                               st[..., ref["count"]] * 0.5 * math.log(tokens / n_ref), rtol=1e-9, atol=1e-6)
    summary = nag.ops.summarize_resolution(host)
    assert summary["correction_rms"] > 0 and summary["base_rms"] > 0
    # The bound (factor <= 1) never enlarges the correction it is applied to: compared on the
    # bounded tensor itself, exactly. The realized displacement out - B also carries the FP32
    # rounding of the addition (it can exceed the unbounded correction when no bound is active);
    # it is compared with the bounded correction through its own residual.
    values = {k: summary[k] for k in ("correction_pre_bound_rms", "correction_bounded_rms", "correction_rms",
                                      "displacement_residual_rms", "base_rms", "bound_active_fraction")}
    assert summary["correction_pre_bound_rms"] >= summary["correction_bounded_rms"], values
    # Per element the residual of fl(fl(B + C) - B) - C is at most 2^-23 (|B| + |C|) to first order;
    # by Minkowski its RMS is at most 2^-23 (base_rms + bounded_rms). Checked with a 4x margin.
    assert summary["displacement_residual_rms"] \
        <= 4 * 2.0 ** -23 * (summary["base_rms"] + summary["correction_bounded_rms"]), values
    assert abs(summary["correction_rms"] - summary["correction_bounded_rms"]) \
        <= summary["displacement_residual_rms"] * (1 + 1e-9) + 1e-12, values  # triangle inequality
    assert 0.0 <= summary["bound_active_fraction"] <= 1.0
    reference = summary["references"]["global"]
    # Every block contributes with equal populations: the block average of p' + c (p' - q') is the
    # mean effective mass plus the mean competition term.
    assert abs(reference["mixture_coefficient_mean"] - reference["competition_term_mean"]
               - summary["mass_eff"]) < 1e-9, reference
    results["diagnostics_parity_bitwise"] = {k: summary[k] for k in (
        "base_rms", "correction_pre_projection_rms", "correction_pre_bound_rms", "correction_bounded_rms",
        "correction_rms", "displacement_residual_rms", "bound_active_fraction")}

    # The production fast path (arithmetic_only) is measured without changing its output.
    fast = dict(production, anchored_fast_path="arithmetic_only")
    off, _, _ = run(asag.ASAGConfig(**fast))
    on, owner, stats = run(asag.ASAGConfig(resolution_diagnostics=True, **fast))
    assert torch.equal(off, on) and stats.shared_direction_terms > 0
    assert "correction_rms" in nag.ops.summarize_resolution(owner.resolution_report(stats)[0])
    results["arithmetic_only_parity_bitwise"] = True

    # With the pass diagnostics on as well, both receive the same correction statistics.
    full = dict(production, anchored_fast_path="off", diagnostics=True)
    off, plain_owner, plain_stats = run(asag.ASAGConfig(**full))
    on, owner, stats = run(asag.ASAGConfig(resolution_diagnostics=True, **full))
    assert torch.equal(off, on)
    record = owner.resolution_report(stats)[0]["correction"].sum(0)
    D = nag.ops.DIAG
    for name in ("correction_sq", "pre_bound_sq", "bounded_sq", "displacement_residual_sq", "clipped",
                 "correction_elements"):
        a, b = stats.diagnostics[D[name]].item(), plain_stats.diagnostics[D[name]].item()
        assert math.isclose(a, b, rel_tol=1e-12), (name, a, b)
        assert math.isclose(record[D[name]].item(), a, rel_tol=1e-12), (name, record[D[name]].item(), a)
    results["pass_diagnostics_agree"] = True

    # Mixed routes: only block 0 corrects. The measurement re-routes the other blocks through
    # partitions, so diagnostics on/off parity is not bitwise there; the record says which blocks.
    mixed = dict(production, resolution_compensation=0.0, block_selection="0")
    off, _, _ = run(asag.ASAGConfig(**mixed))
    on, owner, stats = run(asag.ASAGConfig(resolution_diagnostics=True, **mixed))
    meta = owner.resolution_report(stats)[0]["meta"]
    assert meta["block_routes"][0] == "operator"
    assert meta["measurement_only_blocks"] == list(range(1, blocks)), meta["block_routes"]
    error = (off - on).abs().max().item()
    assert error < 1e-4, error
    results["mixed_routes"] = {"measurement_only_blocks": meta["measurement_only_blocks"], "max_abs": error}

    # execution=auto with an undecomposed contrast on a route that is not exact dense: without
    # diagnostics the evaluation runs through the backend; the measurement turns it partitioned,
    # so every guided block is listed as rerouted although it has an operator.
    import types
    import comfy.ldm.modules.attention as attention_module
    undecomposed = dict(execution="auto", reference_mode="provided_conditioning", strength=1.5, reference=provided,
                        content_strength=1.0, competition_strength=1.0)
    saved = [b.attn.__dict__.get("comfy_attention") for b in inner.blocks]
    for b in inner.blocks:
        object.__setattr__(b.attn, "comfy_attention", types.SimpleNamespace(
            function=attention_module.attention_pytorch, method="comfy_kitchen_int8"))
    try:
        off, _, off_stats = run(asag.ASAGConfig(**undecomposed))
        on, owner, stats = run(asag.ASAGConfig(resolution_diagnostics=True, **undecomposed))
    finally:
        for b, old in zip(inner.blocks, saved):
            if old is None:
                object.__delattr__(b.attn, "comfy_attention")
            else:
                object.__setattr__(b.attn, "comfy_attention", old)
    assert off_stats.executions == ("backend",) and stats.executions == ("partitioned",), (
        off_stats.executions, stats.executions)
    meta = owner.resolution_report(stats)[0]["meta"]
    assert meta["unmeasured_execution"] == "backend"
    assert set(meta["block_routes"].values()) == {"rerouted_operator"} and meta["rerouted_blocks"] == list(range(blocks))
    error = (off - on).abs().max().item()
    assert error < 1e-4, error
    results["rerouted_operator"] = {"rerouted_blocks": meta["rerouted_blocks"], "max_abs": error}

    # A record describes one sigma: mixed-sigma batches are rejected.
    try:
        run(asag.ASAGConfig(execution="auto", strength=0.0, resolution_diagnostics=True), sigmas=(0.6, 0.5))
    except RuntimeError as exc:
        assert "different sigmas" in str(exc), str(exc)
    else:
        raise AssertionError("a mixed-sigma batch was measured")
    return results


def node_checks(torch, base, model, package, package_name):
    node = package.NODE_CLASS_MAPPINGS["Krea2TurboFlowAlignedRegenerate"]()
    settings_node = package.NODE_CLASS_MAPPINGS["Krea2ASAGSettings"]()
    override_node = package.NODE_CLASS_MAPPINGS["Krea2ASAGStageOverride"]()
    apply_node = package.NODE_CLASS_MAPPINGS["Krea2ASAGApply"]()
    nodes_module = sys.modules[package_name + ".nodes"]
    nag = sys.modules[package_name + ".krea2_nag"]
    defaults = {name: spec[1]["default"] for name, spec in settings_node.INPUT_TYPES()["required"].items()}
    g = torch.Generator().manual_seed(11)
    pos_tensor = torch.randn(1, 3, 32, generator=g)
    positive, negative = [[pos_tensor, {}]], [[torch.zeros_like(pos_tensor), {}]]
    requests = []
    original_report = nodes_module._report_krea2_nag

    def capture(request, context=None):
        requests.append(request)
        return original_report(request, context)

    nodes_module._report_krea2_nag = capture

    def build(**changes):
        return settings_node.build(**dict(defaults, **changes))[0]

    def sample(selected, **kwargs):
        requests.clear()
        with torch.inference_mode():
            result = node.sample(selected, positive, negative, {"samples": torch.zeros(1, 4, 24, 28)}, 42, .01,
                                 0.0, 0.0, steps=8, stage_megapixels="0.02", **kwargs)
        return result, (requests[-1] if requests else None)

    summary = {}
    baseline, request = sample(model)
    assert request is None

    # Planner reference: compensation-only installs no planner owner; the planner is bitwise unchanged.
    comp = build(preset="advanced", strength=0.0, stage_scope="all", sigma_end=0.0, execution="auto",
                 resolution_compensation=1.0)
    result, request = sample(model, asag=comp)
    roles = [o.stage_role for o in request.owners]
    assert roles == ["intermediate", "final"], roles
    assert torch.equal(result[1]["samples"], baseline[1]["samples"])
    assert not torch.equal(result[0]["samples"], baseline[0]["samples"])
    planner_tokens = request.owners[0].reference_tokens
    hw = request.planner_latent_hw
    assert planner_tokens == math.ceil(hw[0] / 2) * math.ceil(hw[1] / 2), (planner_tokens, hw)
    offsets = [o.stats.compensations for o in request.owners]
    for owner, entries in zip(request.owners, offsets):
        for n, offset in entries:
            assert n > planner_tokens and abs(offset - math.log(n / planner_tokens)) < 1e-12
    summary["planner_reference"] = {"planner_latent_hw": hw, "planner_tokens": planner_tokens,
                                    "compensations": offsets}

    # Stage overrides: planner keeps its settings; the final pass gets its own window and compensation.
    planner_only = build(preset="direct_semantic", stage_scope="planner_only", sigma_start=1.0, sigma_end=0.5)
    plain, request = sample(model, asag=planner_only)
    assert [o.stage_role for o in request.owners] == ["planner"]
    overridden_settings, = override_node.apply(planner_only, True, "final", 0.6, 0.0, -1.0, 1.0)
    over, request = sample(model, asag=overridden_settings)
    roles = [o.stage_role for o in request.owners]
    assert roles == ["planner", "final"], roles
    final = request.owners[1]
    assert (final.settings.sigma_start, final.settings.sigma_end) == (0.6, 0.0)
    assert final.asag.resolution_compensation == 1.0 and final.stats.compensations
    assert request.owners[0].settings.sigma_end == 0.5 and request.owners[0].asag.resolution_compensation == 0.0
    assert final.stats.active_sigma_max is None or final.stats.active_sigma_max <= 0.6 + 1e-6
    assert torch.equal(over[1]["samples"], plain[1]["samples"])  # planner unchanged
    assert not torch.equal(over[0]["samples"], plain[0]["samples"])
    both, = override_node.apply(planner_only, True, "refinement", 0.9, 0.1, 0.0, 0.5)
    assert sorted(o.role for o in both.stage_overrides) == ["final", "intermediate"]
    passthrough, = override_node.apply(planner_only, False, "final", 0.6, 0.0, -1.0, 1.0)
    assert passthrough is planner_only
    for bad in ((-0.5, 1.0), (-1.0, -0.25)):
        try:
            override_node.apply(planner_only, True, "final", 0.6, 0.0, *bad)
        except ValueError as exc:
            assert "-1 (inherit)" in str(exc), str(exc)
        else:
            raise AssertionError(f"Stage Override accepted {bad}")
    summary["overrides"] = {"roles": roles, "final_window": [0.0, 0.6],
                            "final_compensations": final.stats.compensations}

    # Resolution diagnostics through the sampler: one record per guided evaluation, saved to disk.
    with tempfile.TemporaryDirectory() as directory:
        measured = build(preset="advanced", strength=0.0, stage_scope="all", sigma_end=0.0, execution="auto",
                         resolution_diagnostics=True, resolution_diagnostics_path=directory)
        result, request = sample(model, asag=measured)
        assert torch.allclose(result[0]["samples"], baseline[0]["samples"], atol=1e-4), \
            (result[0]["samples"] - baseline[0]["samples"]).abs().max()
        files = sorted(Path(directory).glob("asag_resolution_*.pt"))
        assert len(files) == len(request.owners), (files, len(request.owners))
        saved = [torch.load(f, weights_only=False) for f in files]
        records = sum((s["records"] for s in saved), [])
        assert len(records) == sum(o.stats.active_forwards for o in request.owners)
        roles = sorted({r["meta"]["stage_role"] for r in records})
        tokens = sorted({r["meta"]["image_tokens"] for r in records})
        assert roles == ["final", "intermediate", "planner"] and len(tokens) == 3, (roles, tokens)
        summary["diagnostics_records"] = {"records": len(records), "roles": roles, "image_tokens": tokens,
                                          "sigmas": [round(r["meta"]["sigma"], 4) for r in records]}

    # Planner-only window whose only planner sigma has schedule weight 0: rejected as ineffective, but
    # accepted when resolution diagnostics (or compensation) act there independently of the weight.
    edge = dict(preset="advanced", stage_scope="planner_only", sigma_start=1.0, sigma_end=0.99,
                sigma_schedule="linear_rise", execution="auto")
    try:
        sample(model, asag=build(**edge))
    except ValueError as exc:
        assert "weight 0" in str(exc), str(exc)
    else:
        raise AssertionError("a planner window with only zero-weight sigmas was accepted")
    _, request = sample(model, asag=build(resolution_diagnostics=True, **edge))
    assert [o.stage_role for o in request.owners] == ["planner"]
    assert len(request.owners[0].stats.resolution_records) == 1
    summary["planner_zero_weight_measured"] = True

    # Native sampling: the planner reference has no planner.
    try:
        apply_node.apply(model, comp)
    except Exception as exc:  # noqa: BLE001 - the message is checked
        assert "fixed_tokens" in str(exc), str(exc)
    else:
        raise AssertionError("native Apply accepted resolution_reference=planner")
    fixed = build(preset="advanced", strength=0.0, sigma_end=0.0, execution="auto", resolution_compensation=1.0,
                  resolution_reference="fixed_tokens", resolution_reference_tokens=16)
    patched, = apply_node.apply(model, fixed)
    assert patched is not model
    try:
        apply_node.apply(model, overridden_settings)
    except ValueError as exc:
        assert "Stage Override" in str(exc)
    else:
        raise AssertionError("native Apply accepted stage overrides")
    # Matched-state probe: one measured evaluation per (scale, sigma, seed), fitted slopes.
    asag = sys.modules[package_name + ".krea2_asag"]
    probe = package.NODE_CLASS_MAPPINGS["Krea2ASAGResolutionProbe"]()
    source = {"samples": torch.randn(1, 16, 8, 12, generator=g)}
    # A production-like operator (arithmetic_only fast path, strength 2) cannot itself run at strength 0;
    # native_attention neutralizes it, production_asag measures it with its reference stream.
    production = nag.NAGSettings(asag=asag.ASAGConfig(
        preset="advanced", strength=2.0, reference_mode="provided_conditioning",
        reference=torch.randn(1, 5, 32, generator=g), competition_basis="positive_anchored", content_strength=0.0,
        competition_strength=1.0, normalization="correction_l2", execution="partitioned",
        anchored_fast_path="arithmetic_only"), sigma_start=1.0, sigma_end=0.5)
    summary["probe"] = {}
    for mode in ("native_attention", "production_asag"):
        with tempfile.TemporaryDirectory() as directory:
            out = probe.probe(model, positive, source, production, "1.0,1.5,2.0", "0.8,0.5", 2, 3, "bicubic",
                              directory, mode)
            again = probe.probe(model, positive, source, production, "1.0,2.0", "0.8", 1, 3, "bicubic",
                                directory, mode)
            files = sorted(p.name for p in Path(directory).iterdir())
            assert len(files) == 4 and not any(name.endswith(".partial") for name in files), files
            saved = torch.load(next(Path(directory).glob("*.pt")), weights_only=False)
        analysis = json.loads(out["result"][0])
        assert analysis["measurement"] == mode and len(analysis["populations"]) == 1
        assert len(saved["records"]) in (3 * 2 * 2, 2)
        sigmas = analysis["populations"][0]["sigmas"]
        assert sorted(sigmas) == ["0.5", "0.8"]
        entry = sigmas["0.8"]
        assert entry["image_tokens"] == [24, 54, 96] and entry["realizations"] == [2, 2, 2], entry["image_tokens"]
        assert len(entry["beta"]["per_block"]) == len(base.diffusion_model.blocks)
        assert entry["beta"]["q10"] <= entry["beta"]["q50"] <= entry["beta"]["q90"]
        assert len(entry["beta_spatial_grid"]) == 4 and all(math.isfinite(v) for row in entry["beta_spatial_grid"]
                                                            for v in row)
        if mode == "native_attention":
            assert "global_diff_eff_slope" not in entry and "correction_rms_log_slope" not in entry
        else:
            assert entry["global_diff_eff_slope"]["mean"] is not None
            assert entry["correction_rms_log_slope"]["mean"] is not None
        summary["probe"][mode] = {s_: {"beta": e["beta"], "lme_image_slope": e["lme_image_slope"]["mean"]}
                                  for s_, e in sigmas.items()}

    # First-handoff experiment: a role override whose window excludes the first released sigma
    # must not leave "first_prediction_nag_on" unguided.
    import folder_paths
    runtime = sys.modules[package_name + ".slrd_runtime"]
    narrow, = override_node.apply(build(preset="advanced", strength=2.0, stage_scope="all", sigma_end=0.0,
                                        execution="partitioned"), True, "refinement", 1.0, 0.99, -1.0, -1.0)
    captured = {}
    original_experiment = runtime.run_first_handoff_experiment

    def recording_experiment(diagnostics, **kwargs):
        original_experiment(diagnostics, **kwargs)
        captured["results"] = dict(diagnostics.handoff_experiment)
        captured["sigma"] = float(kwargs["stage_sigmas"][kwargs["release_step"]])
        captured["nag_stage"] = kwargs.get("nag_stage")

    previous_output = folder_paths.get_output_directory()
    with tempfile.TemporaryDirectory() as output_dir:
        folder_paths.set_output_directory(output_dir)
        runtime.run_first_handoff_experiment = recording_experiment
        try:
            sample(model, asag=narrow, handoff_diagnostics="compare_first_handoff")
        finally:
            runtime.run_first_handoff_experiment = original_experiment
            folder_paths.set_output_directory(previous_output)
    assert captured, "the first-handoff experiment did not run"
    assert not narrow.for_role(captured["nag_stage"]).contains(captured["sigma"]), captured
    difference = captured["results"]["first_prediction_nag_on_vs_off"]
    value = difference if isinstance(difference, (int, float)) else next(iter(difference.values()))
    assert value > 0, captured["results"]
    summary["handoff_widening"] = {"role": captured["nag_stage"], "first_released_sigma": captured["sigma"],
                                   "nag_on_vs_off": difference}
    nodes_module._report_krea2_nag = original_report
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy-root", type=Path, required=True)
    parser.add_argument("--spectrum-root", type=Path)
    args = parser.parse_args()
    torch, comfy, base, model, package, package_name, _ = _shared().setup(args)
    nag = sys.modules[package_name + ".krea2_nag"]
    asag = sys.modules[package_name + ".krea2_asag"]
    print(json.dumps({"case": "transformer", "results": transformer_checks(torch, model, base, nag, asag)},
                     default=str))
    print(json.dumps({"case": "node", "summary": node_checks(torch, base, model, package, package_name)},
                     default=str))
    print("krea2 ASAG resolution smoke: ok")


if __name__ == "__main__":
    main()
