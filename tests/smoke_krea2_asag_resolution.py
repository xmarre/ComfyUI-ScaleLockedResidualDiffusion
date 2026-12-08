"""ASAG resolution compensation and resolution diagnostics with real ComfyUI (tiny random Krea 2, CPU).

Checks, inside the native transformer and through the Scale-Locked sampler:
compensation is exactly the shared text-key offset (equivalent to the
matching text_attention_gain, with and without a positive-anchored
reference), measurement-only diagnostics reproduce native attention and
collect one record per evaluation, diagnostics on/off output parity, the
planner reference leaves the planner bitwise unchanged, stage overrides
select their role and window, and records are saved. These are execution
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

    def run(cfg, stage="final", window=(1.0, 0.0), reference_tokens=None):
        settings = nag.NAGSettings(asag=cfg, sigma_start=window[0], sigma_end=window[1])
        options = {}
        owner = nag.install(options, model, settings, None, stage, positive=[[pos_entry, {}]],
                            reference_tokens=reference_tokens)
        trans = dict(options.get("transformer_options", {}))
        trans.update({"sigmas": torch.full((2,), 0.6), "cond_or_uncond": [0]})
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
    # Equal resolution (N = N_ref): zero offset, the evaluation is not re-routed.
    same, owner, stats = run(asag.ASAGConfig(execution="partitioned", strength=0.0, resolution_compensation=1.0,
                                             resolution_reference="fixed_tokens",
                                             resolution_reference_tokens=tokens))
    assert stats.compensations == ((tokens, 0.0),) and stats.rebalanced_calls == 0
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
    assert meta["reference_kind"] is None and abs(meta["sigma"] - 0.6) < 1e-6
    assert host["blocks_measured"] == list(range(blocks))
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
    assert host["meta"]["reference_kind"] == "global" and host["meta"]["reference_tokens"] == 5
    st = host["stats"]
    ref = nag.ops.RES
    assert torch.all(st[..., ref["ref_count"]] == 2 * tokens)
    # Effective log-odds = native + offset for every (block, head).
    torch.testing.assert_close(st[..., ref["logit_eff"]] - st[..., ref["logit"]],
                               st[..., ref["count"]] * 0.5 * math.log(tokens / n_ref), rtol=1e-9, atol=1e-6)
    results["diagnostics_parity_bitwise"] = True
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

    def capture(request):
        requests.append(request)
        return original_report(request)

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
    probe = package.NODE_CLASS_MAPPINGS["Krea2ASAGResolutionProbe"]()
    source = {"samples": torch.randn(1, 16, 8, 12, generator=g)}
    probe_settings = build(preset="advanced", strength=0.0, sigma_end=0.0, execution="auto")
    with tempfile.TemporaryDirectory() as directory:
        out = probe.probe(model, positive, source, probe_settings, "1.0,1.5,2.0", "0.8,0.5", 2, 3, "bicubic",
                          directory)
        saved = torch.load(next(Path(directory).glob("*.pt")), weights_only=False)
    analysis = json.loads(out["result"][0])
    assert len(saved["records"]) == 3 * 2 * 2
    assert sorted(analysis["sigmas"]) == ["0.5", "0.8"]
    entry = analysis["sigmas"]["0.8"]
    assert entry["image_tokens"] == [24, 54, 96] and entry["realizations"] == [2, 2, 2], entry["image_tokens"]
    assert len(entry["beta"]["per_block"]) == len(base.diffusion_model.blocks)
    assert len(entry["beta_spatial_grid"]) == 4 and all(math.isfinite(v) for row in entry["beta_spatial_grid"]
                                                        for v in row)
    summary["probe"] = {s_: {"beta": e["beta"]["q50"], "lme_image_slope": e["lme_image_slope"]["mean"]}
                        for s_, e in analysis["sigmas"].items()}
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
