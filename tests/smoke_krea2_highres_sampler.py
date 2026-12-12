"""Independent planner / high-resolution sampler selection with real ComfyUI (CPU).

Uses a tiny random native Krea 2 model. Checks inheritance parity, per-pass
model-evaluation counts, planner isolation, retimed and other regeneration
modes, Spectrum and NAG. These are execution checks; they do not establish
image quality or production GPU timing.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import smoke_krea2_nag as harness  # noqa: E402  (shared tiny-model setup)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy-root", type=Path, required=True)
    parser.add_argument("--spectrum-root", type=Path)
    args = parser.parse_args()
    torch, comfy, base, model, package, package_name, spectrum = harness.setup(args)
    node = package.NODE_CLASS_MAPPINGS["Krea2TurboFlowAlignedRegenerate"]()
    g = torch.Generator().manual_seed(23)
    positive = [[torch.randn(1, 3, 32, generator=g), {}]]
    negative = [[torch.randn(1, 5, 32, generator=g), {}]]
    calls = []

    def run(selected=model, latent=(1, 4, 24, 28), count=True, **kwargs):
        calls.clear()
        hook = base.diffusion_model.register_forward_pre_hook(
            lambda module, a: calls.append(tuple(a[0].shape[-2:]))) if count else None
        try:
            with torch.inference_mode():
                result = node.sample(selected, positive, negative, {"samples": torch.zeros(*latent)},
                                     42, .01, 0.0, 0.0, **kwargs)
        finally:
            if hook is not None:
                hook.remove()
        counts = {f"{h}x{w}": calls.count((h, w)) for h, w in dict.fromkeys(calls)}
        return result, counts

    def same(a, b):
        return all(torch.equal(x["samples"], y["samples"]) for x, y in zip(a, b))

    summary = {}
    ladder = dict(steps=8, stage_megapixels="0.02")

    # 1. Inheritance: no widget, same_as_planner and the identical explicit
    #    sampler run the same computation.
    for name in ("euler", "sa_solver_pece", "er_sde", "dpmpp_2m"):
        for extra in (ladder, dict(steps=8)):
            legacy, legacy_counts = run(sampler_name=name, **extra)
            inherited, inherited_counts = run(sampler_name=name, highres_sampler_name="same_as_planner", **extra)
            explicit, explicit_counts = run(sampler_name=name, highres_sampler_name=name, **extra)
            assert same(legacy, inherited) and same(legacy, explicit), name
            assert legacy_counts == inherited_counts == explicit_counts, name
    summary["inheritance_parity"] = "bitwise for euler, sa_solver_pece, er_sde, dpmpp_2m (ladder and single stage)"

    # 2. PECE planner with plain SA-Solver high-resolution passes.
    pece, pece_counts = run(sampler_name="sa_solver_pece", **ladder)
    plain, plain_counts = run(sampler_name="sa_solver", **ladder)
    mixed, mixed_counts = run(sampler_name="sa_solver_pece", highres_sampler_name="sa_solver", **ladder)
    # The planner keeps its PECE evaluations and its exact result.
    assert mixed_counts["12x14"] == pece_counts["12x14"] > plain_counts["12x14"], (pece_counts, mixed_counts)
    assert torch.equal(mixed[1]["samples"], pece[1]["samples"])
    # Every high-resolution pass evaluates the model as plain SA-Solver does.
    for shape in ("16x20", "24x28"):
        assert mixed_counts[shape] == plain_counts[shape] < pece_counts[shape], (shape, pece_counts, mixed_counts)
    assert not same(mixed, pece)
    summary["pece_planner_sa_highres"] = {"pece": pece_counts, "sa_solver": plain_counts, "mixed": mixed_counts}

    # 3. The two-step restart stage: plain SA-Solver 2 evaluations, PECE 3.
    assert pece_counts["24x28"] == 3 and mixed_counts["24x28"] == 2, (pece_counts, mixed_counts)
    # One-step suffix (only one interval after release): one evaluation either way.
    one_pece, one_pece_counts = run(sampler_name="sa_solver_pece", steps=6, composition_lock_sigma=0.6,
                                    stage_megapixels="0.02")
    one_mixed, one_mixed_counts = run(sampler_name="sa_solver_pece", highres_sampler_name="sa_solver", steps=6,
                                      composition_lock_sigma=0.6, stage_megapixels="0.02")
    assert one_pece_counts["24x28"] == one_mixed_counts["24x28"] == 1, (one_pece_counts, one_mixed_counts)
    summary["one_step_suffix"] = {"pece": one_pece_counts, "mixed": one_mixed_counts}

    # 4. Other combinations, single and multi-stage, are deterministic and
    #    never change the planner result.
    planners = {}
    for planner, highres in (("sa_solver", "sa_solver_pece"), ("euler", "er_sde"), ("er_sde", "sa_solver"),
                             ("sa_solver_pece", "euler"), ("euler", "dpmpp_2m"), ("dpmpp_2m", "sa_solver")):
        for extra in (ladder, dict(steps=8)):
            first, counts = run(sampler_name=planner, highres_sampler_name=highres, **extra)
            again, _ = run(sampler_name=planner, highres_sampler_name=highres, **extra)
            assert same(first, again), (planner, highres)
            assert all(torch.isfinite(x["samples"]).all() for x in first)
            reference = planners.setdefault((planner, tuple(extra)), run(sampler_name=planner, **extra)[0][1])
            assert torch.equal(first[1]["samples"], reference["samples"]), (planner, highres)
    summary["combinations"] = "deterministic; planner output independent of the high-resolution sampler"

    # 5. Regeneration modes: retimed restarts, img2img, native refine, progressive.
    retimed_pece, retimed_pece_counts = run(sampler_name="sa_solver_pece", steps=4, composition_lock_sigma=0.8,
                                            regeneration_mode="trajectory_auto_native",
                                            stage_planning="auto_two_passes")
    retimed_mixed, retimed_mixed_counts = run(sampler_name="sa_solver_pece", highres_sampler_name="sa_solver",
                                              steps=4, composition_lock_sigma=0.8,
                                              regeneration_mode="trajectory_auto_native",
                                              stage_planning="auto_two_passes")
    assert retimed_mixed_counts["24x28"] == 2 and retimed_pece_counts["24x28"] == 3, (
        retimed_pece_counts, retimed_mixed_counts)
    summary["retimed"] = {"pece": retimed_pece_counts, "mixed": retimed_mixed_counts}
    for label, extra in (
            ("img2img", dict(steps=8, regeneration_mode="planner_final_img2img", img2img_start_sigma=0.6,
                             stage_megapixels="0.02")),
            ("native_refine", dict(steps=8, regeneration_mode="planner_final_native_refine",
                                   img2img_start_sigma=0.6, latent_upscale_method="sesqui_wan21")),
            ("progressive", dict(steps=8, regeneration_mode="spectral_progressive",
                                 progressive_transition_sigmas="0.8, 0.6", stage_megapixels="0.02")),
    ):
        pece_mode, pece_mode_counts = run(sampler_name="sa_solver_pece", **extra)
        mixed_mode, mixed_mode_counts = run(sampler_name="sa_solver_pece", highres_sampler_name="sa_solver", **extra)
        assert mixed_mode_counts["12x14"] == pece_mode_counts["12x14"], label
        assert sum(mixed_mode_counts.values()) < sum(pece_mode_counts.values()), (label, mixed_mode_counts)
        assert torch.equal(mixed_mode[1]["samples"], pece_mode[1]["samples"]), label
        summary[label] = {"pece": pece_mode_counts, "mixed": mixed_mode_counts}

    # 6. NAG: every pass guided, with the selected sampler's evaluation count.
    nodes_module = sys.modules[package_name + ".nodes"]
    requests = []
    original = nodes_module._report_krea2_nag
    nodes_module._report_krea2_nag = lambda request, context=None: (requests.append(request), original(request, context))[1]
    try:
        _, nag_counts = run(sampler_name="sa_solver_pece", highres_sampler_name="sa_solver", nag_enabled=True, **ladder)
    finally:
        nodes_module._report_krea2_nag = original
    stages = [(o.stage, o.stats.forwards, o.stats.active_forwards) for o in requests[-1].owners]
    assert [s[1] for s in stages] == [nag_counts[k] for k in ("12x14", "16x20", "24x28")], (stages, nag_counts)
    assert nag_counts == mixed_counts and all(s[1] == s[2] for s in stages)
    summary["nag"] = stages

    # 6b. NAG refinement-only full-lock preflight uses the refinement sampler's
    #     effective sigmas. One step: Euler evaluates sigma 1.0, SNR solvers
    #     their offset first sigma. A lock threshold between the two locks the
    #     Euler refinement step and releases the SA-Solver one.
    runtime = sys.modules[package_name + ".slrd_runtime"]
    raw = runtime.calculate_sigmas(model, "simple", 1, 1.0).double()
    snr_first = float(runtime.effective_er_sde_sigmas(raw, model)[0])
    assert snr_first < float(raw[0]), (snr_first, raw)
    boundary = 0.5 * (snr_first + float(raw[0]))
    one_step = dict(steps=1, composition_lock_sigma=boundary, nag_enabled=True, nag_stage_scope="refinement_only")
    requests.clear()
    nodes_module._report_krea2_nag = lambda request, context=None: (requests.append(request), original(request, context))[1]
    try:
        # Euler planner -> SA-Solver refinement: released, guided.
        _, boundary_counts = run(sampler_name="euler", highres_sampler_name="sa_solver", **one_step)
    finally:
        nodes_module._report_krea2_nag = original
    highres = [o for o in requests[-1].owners if o.stage == "highres"]
    assert boundary_counts.get("24x28") == 1 and highres and highres[0].stats.active_forwards == 1, (
        boundary_counts, [(o.stage, o.stats.forwards, o.stats.active_forwards) for o in requests[-1].owners])
    # SA-Solver planner -> Euler refinement: fully locked, rejected before sampling.
    try:
        run(sampler_name="sa_solver", highres_sampler_name="euler", **one_step)
    except ValueError as exc:
        assert "fully locks every target step" in str(exc), exc
    else:
        raise AssertionError("fully locked Euler refinement accepted")
    assert calls == []
    summary["nag_full_lock_boundary"] = {"snr_first_sigma": snr_first, "lock": boundary,
                                         "euler_to_sa": boundary_counts, "sa_to_euler": "rejected"}

    # 7. Spectrum: PECE corrections only in the planner, forecasts still served.
    if spectrum is not None:
        selected = spectrum.apply().apply(model, preset="turbo")[0]
        for label, kwargs in (("pece_planner_sa_highres", dict(sampler_name="sa_solver_pece",
                                                               highres_sampler_name="sa_solver")),
                              ("sa_planner_pece_highres", dict(sampler_name="sa_solver",
                                                               highres_sampler_name="sa_solver_pece"))):
            reports = []
            token = spectrum.reports.set(reports)
            try:
                run(selected, count=False, steps=12, stage_megapixels="0.02", **kwargs)
            finally:
                spectrum.reports.reset(token)
            assert [r["stage"] for r in reports] == ["planner", "highres", "highres"], reports
            assert all(r["fallback"] is None for r in reports), reports
            corrections = [r["pece_corrector_calls"] for r in reports]
            planner_pece = kwargs["sampler_name"] == "sa_solver_pece"
            assert (corrections[0] > 0) == planner_pece and all((c > 0) != planner_pece for c in corrections[1:]), (
                label, corrections)
            assert reports[0]["forecast"] > 0, reports[0]
            summary["spectrum_" + label] = [{k: r[k] for k in ("stage", "actual", "forecast", "pece_corrector_calls")}
                                            for r in reports]

        # 7b. Spectrum and NAG together, with independent samplers. The two
        #     native-only switches are scoped independently:
        #     sa_planner_spectrum_forecasts=False -> the planner only, any sampler
        #     (an all-sampler override despite its historical name);
        #     sa_spectrum_forecasts=False -> every SA-Solver pass, whichever stage.
        sa = {"sa_solver", "sa_solver_pece"}
        cases = []
        for planner, highres in (("sa_solver_pece", "euler"), ("euler", "sa_solver"),
                                 ("sa_solver_pece", "sa_solver"), ("euler", "dpmpp_2m")):
            for switches in ({}, {"sa_planner_spectrum_forecasts": False}, {"sa_spectrum_forecasts": False}):
                if "sa_spectrum_forecasts" in switches and not ({planner, highres} & sa):
                    continue
                cases.append((planner, highres, switches))
        combined = {}
        for planner, highres, switches in cases:
            reports, requests = [], []
            token = spectrum.reports.set(reports)
            nodes_module._report_krea2_nag = lambda request, context=None: (requests.append(request), original(request, context))[1]
            try:
                # Uncounted: a forward hook on the transformer fails Spectrum's
                # native model contract check.
                run(selected, count=False, steps=12, stage_megapixels="0.02", sampler_name=planner,
                    highres_sampler_name=highres, nag_enabled=True, **switches)
            finally:
                nodes_module._report_krea2_nag = original
                spectrum.reports.reset(token)
            label = f"{planner}->{highres}" + "".join(f" {k}=0" for k in switches)
            assert [r["stage"] for r in reports] == ["planner", "highres", "highres"], (label, reports)
            assert all(r["fallback"] is None for r in reports), (label, reports)
            names = [planner, highres, highres]
            expected_native = [
                (name in sa and switches.get("sa_spectrum_forecasts") is False)
                or (i == 0 and switches.get("sa_planner_spectrum_forecasts") is False)
                for i, name in enumerate(names)
            ]
            assert [bool(r["native_only"]) for r in reports] == expected_native, (label, reports)
            for r, name, native in zip(reports, names, expected_native):
                assert (r["pece_corrector_calls"] > 0) == (name == "sa_solver_pece"), (label, r)
                if native:
                    assert r["forecast"] == 0, (label, r)
            assert all(r["nag"]["qualified"] for r in reports), (label, reports)
            # Per-stage accounting: Spectrum's actual transformer forwards are the
            # NAG owner's guided forwards; NAG-conditioned forecasts replace the
            # rest; PECE corrections are always actual forwards.
            owners = requests[-1].owners
            assert [o.stage for o in owners] == ["planner", "highres", "highres"], label
            for r, o in zip(reports, owners):
                assert r["actual"] == o.stats.forwards == o.stats.active_forwards == r["nag"]["nag_actual"], (
                    label, r, o.stats.forwards, o.stats.active_forwards)
                assert r["nag"]["nag_forecast"] == r["forecast"], (label, r)
                # Correction requests at composition-locked steps are answered by
                # planner predictions without a transformer forward.
                assert r["pece_corrector_evaluations"] <= r["pece_corrector_calls"], (label, r)
                assert r["actual"] >= r["pece_corrector_evaluations"], (label, r)
            assert reports[0]["forecast"] > 0 or expected_native[0], (label, reports[0])
            combined[label] = [{k: r[k] for k in ("stage", "actual", "forecast", "pece_corrector_calls",
                                                  "native_only")} for r in reports]
        summary["spectrum_nag_independent"] = combined

        # 7c. Planner forced native while high-resolution passes forecast. A
        #     long released suffix (lock 0.9) gives the high-resolution passes
        #     enough steps for Spectrum forecasts.
        forecasting = {}
        for planner, highres in (("euler", "sa_solver"), ("sa_solver", "sa_solver_pece")):
            reports, requests = [], []
            token = spectrum.reports.set(reports)
            nodes_module._report_krea2_nag = lambda request, context=None: (requests.append(request), original(request, context))[1]
            try:
                run(selected, count=False, steps=12, composition_lock_sigma=0.9, stage_megapixels="0.02",
                    sampler_name=planner, highres_sampler_name=highres, nag_enabled=True,
                    sa_planner_spectrum_forecasts=False)
            finally:
                nodes_module._report_krea2_nag = original
                spectrum.reports.reset(token)
            label = f"{planner}->{highres}"
            assert [r["stage"] for r in reports] == ["planner", "highres", "highres"], (label, reports)
            assert all(r["fallback"] is None for r in reports), (label, reports)
            assert reports[0]["native_only"] and reports[0]["forecast"] == 0, (label, reports[0])
            for r, o in zip(reports, requests[-1].owners):
                assert r["actual"] == o.stats.forwards == o.stats.active_forwards, (label, r)
                assert r["nag"]["nag_forecast"] == r["forecast"], (label, r)
            for r in reports[1:]:
                assert not r["native_only"] and r["forecast"] > 0, (label, r)
            if highres == "sa_solver_pece":
                first, restart = reports[1], reports[2]
                # First stage: corrections requested on every step after the
                # first, locked ones answered by planner predictions.
                assert first["pece_corrector_calls"] == first["outer_steps"] - 1, (label, first)
                assert 0 < first["pece_corrector_evaluations"] < first["pece_corrector_calls"], (label, first)
                # Every released step carries a native correction: 2r requests.
                assert first["actual"] + first["forecast"] == 2 * first["pece_corrector_evaluations"], (label, first)
                # Fresh restart: 2n-1 requests, n-1 native corrections; forecasts
                # replace predictor evaluations only.
                n = restart["outer_steps"]
                assert restart["pece_corrector_calls"] == restart["pece_corrector_evaluations"] == n - 1, (
                    label, restart)
                assert restart["actual"] + restart["forecast"] == 2 * n - 1, (label, restart)
            forecasting[label] = [{k: r[k] for k in ("stage", "actual", "forecast", "outer_steps",
                                                     "pece_corrector_calls", "pece_corrector_evaluations",
                                                     "native_only")} for r in reports]
        summary["spectrum_highres_forecasts_planner_native"] = forecasting

    # 8. Invalid selections fail before any model call.
    for value in ("sa_solver_pecee", "", None):
        try:
            run(highres_sampler_name=value, **ladder)
        except ValueError as exc:
            assert "high-resolution sampler" in str(exc)
        else:
            raise AssertionError(f"accepted {value!r}")
        assert calls == []
    for value in ("sa_solver_pecee", "", None, "same_as_planner"):
        try:
            run(final_sampler_name=value, **ladder)
        except ValueError as exc:
            assert "final sampler" in str(exc)
        else:
            raise AssertionError(f"accepted final {value!r}")
        assert calls == []

    # 9. Final diffusion stage sampler (final_sampler_name).
    final_summary = {}
    sources = []
    original_enlarge = runtime._enlarge_stage_source

    def recording_enlarge(model_, source, *a, **k):
        sources.append(source.detach().clone())
        return original_enlarge(model_, source, *a, **k)

    def arm(highres, final, **extra):
        sources.clear()
        runtime._enlarge_stage_source = recording_enlarge
        try:
            result, counts = run(sampler_name="sa_solver_pece", highres_sampler_name=highres,
                                 final_sampler_name=final, **extra)
        finally:
            runtime._enlarge_stage_source = original_enlarge
        return result, counts, list(sources)

    # 9a. Fixed-schedule factorial arms (trajectory, one intermediate stage).
    arms = {"A": ("sa_solver_pece", "sa_solver_pece"), "B": ("sa_solver_pece", "sa_solver"),
            "C": ("sa_solver", "sa_solver_pece"), "D": ("sa_solver", "sa_solver")}
    expected = {"A": (4, 3), "B": (4, 2), "C": (2, 3), "D": (2, 2)}
    results = {}
    for label, (highres, final) in arms.items():
        result, counts, handoffs = arm(highres, final, **ladder)
        results[label] = (result, handoffs)
        assert counts["12x14"] == pece_counts["12x14"], (label, counts)
        assert (counts["16x20"], counts["24x28"]) == expected[label], (label, counts)
        assert torch.equal(result[1]["samples"], pece[1]["samples"]), label  # planner unchanged
        assert len(handoffs) == 1, label
        final_summary[label] = counts
    # Same intermediate sampler -> bitwise-identical completed intermediate latent,
    # so A/B and C/D compare final samplers on a matched intermediate handoff.
    assert torch.equal(results["A"][1][0], results["B"][1][0])
    assert torch.equal(results["C"][1][0], results["D"][1][0])
    assert not torch.equal(results["A"][1][0], results["C"][1][0])
    # Arms A and D reproduce the single-sampler and PR #25 configurations.
    assert same(results["A"][0], pece) and same(results["D"][0], mixed)
    assert len({tuple(results[k][0][0]["samples"].flatten()[:64].tolist()) for k in arms}) == 4

    # 9b. Several intermediate stages: every stage before the last uses the
    #     high-resolution sampler, only the last the final sampler.
    multi = dict(steps=8, stage_megapixels="0.012, 0.02")
    _, counts, handoffs = arm("sa_solver_pece", "sa_solver", **multi)
    _, all_pece_counts, _ = arm("sa_solver_pece", "same_as_highres", **multi)
    assert len(handoffs) == 2 and len(counts) == 4, counts
    shapes = list(counts)
    assert [counts[k] for k in shapes[1:-1]] == [all_pece_counts[k] for k in shapes[1:-1]] == [4, 3], counts
    assert counts[shapes[-1]] == 2 and all_pece_counts[shapes[-1]] == 3, (counts, all_pece_counts)
    final_summary["multi_intermediate"] = counts

    # 9c. One refinement stage: it is the final stage, the high-resolution
    #     selection is inactive.
    single_final, single_counts, _ = arm("sa_solver_pece", "sa_solver", steps=8)
    single_inherited, single_inherited_counts = run(sampler_name="sa_solver_pece", highres_sampler_name="sa_solver",
                                                    steps=8)
    assert same(single_final, single_inherited) and single_counts == single_inherited_counts
    final_summary["single_stage"] = single_counts

    # 9d. Adaptive retimed restart: retiming eligibility and the restart use
    #     the final stage's sampler.
    retimed_extra = dict(steps=4, composition_lock_sigma=0.8, regeneration_mode="trajectory_auto_native",
                         stage_planning="auto_two_passes")
    _, retimed_b, retimed_b_sources = arm("sa_solver_pece", "sa_solver", **retimed_extra)
    _, _, retimed_a_sources = arm("sa_solver_pece", "same_as_highres", **retimed_extra)
    # Same intermediate sampler: same completed intermediate latent, hence the
    # same adaptive restart decision for every final sampler.
    assert torch.equal(retimed_b_sources[0], retimed_a_sources[0])
    _, retimed_c, _ = arm("sa_solver", "sa_solver_pece", **retimed_extra)
    assert (retimed_b["16x20"], retimed_b["24x28"]) == (retimed_pece_counts["16x20"], 2), retimed_b
    assert (retimed_c["16x20"], retimed_c["24x28"]) == (retimed_mixed_counts["16x20"], 3), retimed_c
    final_summary["retimed"] = {"B": retimed_b, "C": retimed_c}

    # 9e. Other modes.
    img2img_extra = dict(steps=8, regeneration_mode="planner_final_img2img", img2img_start_sigma=0.6,
                         stage_megapixels="0.02")
    _, img_b, img_sources = arm("sa_solver_pece", "sa_solver", **img2img_extra)
    _, img_a, img_sources_a = arm("sa_solver_pece", "same_as_highres", **img2img_extra)
    assert img_b["16x20"] == img_a["16x20"] and img_b["24x28"] < img_a["24x28"], (img_a, img_b)
    assert torch.equal(img_sources[1], img_sources_a[1])  # matched intermediate handoff
    # Descending img2img interval ladder. Witness the grids passed to native
    # guider.sample, including the final grid (which must be bitwise unchanged).
    img_grids = []
    original_create_guider = runtime.create_cfg_guider

    def record_img_grids(*a, **k):
        guider = original_create_guider(*a, **k)
        if k.get("spectrum_stage") == "highres":
            original_sample = guider.sample

            def recording_sample(noise, latent, sampler, sigmas, **opts):
                img_grids.append(sigmas.detach().clone())
                return original_sample(noise, latent, sampler, sigmas, **opts)

            guider.sample = recording_sample
        return guider

    img_multi = dict(steps=8, regeneration_mode="planner_final_img2img",
                     img2img_start_sigma=float(runtime.calculate_sigmas(model, "simple", 8, 1.0)[-3]),
                     stage_megapixels="0.012, 0.02", sampler_name="euler")
    runtime.create_cfg_guider = record_img_grids
    try:
        baseline, baseline_counts = run(**img_multi)
        baseline_grids = list(img_grids)
        img_grids.clear()
        graduated, graduated_counts = run(img2img_step_increment=1, **img_multi)
        assert [len(g) - 1 for g in baseline_grids] == [2, 2, 2]
        assert [len(g) - 1 for g in img_grids] == [4, 3, 2]
        assert torch.equal(img_grids[-1], baseline_grids[-1])
        assert all(g[0] == baseline_grids[-1][0] and g[-1] == 0
                   and bool((g[:-1] > g[1:]).all()) for g in img_grids)
        assert list(baseline_counts.values()) == [8, 2, 2, 2], baseline_counts
        assert list(graduated_counts.values()) == [8, 4, 3, 2], graduated_counts
        assert torch.equal(baseline[1]["samples"], graduated[1]["samples"])
        img_grids.clear()
        again, _ = run(img2img_step_increment=1, **img_multi)
        assert same(graduated, again)
        single_options = dict(img_multi, stage_megapixels="", max_stage_upscale=0)
        single, _ = run(**single_options)
        inactive, _ = run(img2img_step_increment=1, **single_options)
        assert same(single, inactive)
        infeasible = dict(img_multi, scheduler="normal", steps=7,
                          img2img_start_sigma=float(runtime.calculate_sigmas(model, "normal", 7, 1.0)[-2]))
        # Increment 1 gives at most 3 intervals here, whose last knot
        # (0.000332) is still above sigma_min (0.000316); increment 2 needs 5.
        try:
            run(img2img_step_increment=2, **infeasible)
        except ValueError as exc:
            assert "img2img_step_increment" in str(exc), exc
        else:
            raise AssertionError("accepted an img2img grid below the model minimum sigma")
        assert not calls, calls
    finally:
        runtime.create_cfg_guider = original_create_guider
    final_summary["img2img_step_ladder"] = graduated_counts

    # planner_final_native_refine: its img2img pass is the final diffusion stage;
    # the learned enlargement runs no sampler and the high-resolution selection is inactive.
    native_extra = dict(steps=8, regeneration_mode="planner_final_native_refine", img2img_start_sigma=0.6,
                        latent_upscale_method="sesqui_wan21")
    native_final, native_counts, _ = arm("sa_solver_pece", "sa_solver", **native_extra)
    native_inherited, native_inherited_counts = run(sampler_name="sa_solver_pece", highres_sampler_name="sa_solver",
                                                    **native_extra)
    assert same(native_final, native_inherited) and native_counts == native_inherited_counts, native_counts
    assert list(native_counts) == ["12x14", "16x20"], native_counts
    # planner_final_upscale_only: no high-resolution diffusion, selections dormant.
    upscale_extra = dict(steps=8, regeneration_mode="planner_final_upscale_only", stage_megapixels="0.02")
    up_a, up_a_counts = run(sampler_name="sa_solver_pece", **upscale_extra)
    up_b, up_b_counts, _ = arm("euler", "sa_solver", **upscale_extra)
    assert same(up_a, up_b) and up_a_counts == up_b_counts == {"12x14": pece_counts["12x14"]}, up_b_counts
    progressive_extra = dict(steps=8, regeneration_mode="spectral_progressive",
                             progressive_transition_sigmas="0.8, 0.6", stage_megapixels="0.02")
    _, prog_b, _ = arm("sa_solver_pece", "sa_solver", **progressive_extra)
    _, prog_a, _ = arm("sa_solver_pece", "same_as_highres", **progressive_extra)
    assert prog_b["12x14"] == prog_a["12x14"] and prog_b["16x20"] == prog_a["16x20"], (prog_a, prog_b)
    assert prog_b["24x28"] < prog_a["24x28"], (prog_a, prog_b)
    final_summary["modes"] = {"img2img": img_b, "native_refine": native_counts, "upscale_only": up_b_counts,
                              "progressive": prog_b}

    # 9f. Mixed families: Euler analytic handoff in the intermediate stage,
    #     SNR solver in the final stage, and the reverse.
    for highres, final in (("euler", "sa_solver_pece"), ("er_sde", "euler"), ("dpmpp_2m", "er_sde")):
        first, _, _ = arm(highres, final, **ladder)
        again, _, _ = arm(highres, final, **ladder)
        assert same(first, again) and all(torch.isfinite(x["samples"]).all() for x in first), (highres, final)

    # 9g. NAG refinement-only full-lock preflight with a single stage uses the
    #     final sampler (the only refinement stage), not the high-resolution one.
    one_step_nag = dict(steps=1, composition_lock_sigma=boundary, nag_enabled=True,
                        nag_stage_scope="refinement_only")
    _, accepted, _ = arm("euler", "sa_solver", **one_step_nag)
    assert accepted.get("24x28") == 1, accepted
    try:
        arm("sa_solver", "euler", **one_step_nag)
    except ValueError as exc:
        assert "fully locks every target step" in str(exc), exc
    else:
        raise AssertionError("fully locked Euler final stage accepted")
    assert calls == []

    # 9h. An exception inside the final stage leaves no state behind.
    def failing(module, a):
        if tuple(a[0].shape[-2:]) == (24, 28):
            raise RuntimeError("interrupted final stage")
    hook = base.diffusion_model.register_forward_pre_hook(failing)
    try:
        arm("sa_solver_pece", "sa_solver", **ladder)
    except RuntimeError as exc:
        assert "interrupted final stage" in str(exc)
    else:
        raise AssertionError("interruption not raised")
    finally:
        hook.remove()
    assert runtime._enlarge_stage_source is original_enlarge
    after, after_counts, _ = arm("sa_solver_pece", "sa_solver", **ladder)
    assert same(after, results["B"][0]) and after_counts == final_summary["B"]

    # 9i. Spectrum and NAG with all three samplers selected independently.
    if spectrum is not None:
        spectrum_arms = {}
        for label, (highres, final) in arms.items():
            reports, requests = [], []
            token = spectrum.reports.set(reports)
            nodes_module._report_krea2_nag = lambda request, context=None: (requests.append(request), original(request, context))[1]
            try:
                run(selected, count=False, steps=12, composition_lock_sigma=0.9, stage_megapixels="0.02",
                    sampler_name="sa_solver_pece", highres_sampler_name=highres, final_sampler_name=final,
                    nag_enabled=True, sa_planner_spectrum_forecasts=False)
            finally:
                nodes_module._report_krea2_nag = original
                spectrum.reports.reset(token)
            assert [r["stage"] for r in reports] == ["planner", "highres", "highres"], (label, reports)
            assert all(r["fallback"] is None for r in reports), (label, reports)
            assert [bool(r["native_only"]) for r in reports] == [True, False, False], (label, reports)
            for r, o, name in zip(reports, requests[-1].owners, ("sa_solver_pece", highres, final)):
                assert (r["pece_corrector_calls"] > 0) == (name == "sa_solver_pece"), (label, r)
                assert r["actual"] == o.stats.forwards == o.stats.active_forwards, (label, r)
                assert r["nag"]["nag_forecast"] == r["forecast"], (label, r)
            assert all(r["forecast"] > 0 for r in reports[1:]), (label, reports)
            spectrum_arms[label] = [{k: r[k] for k in ("stage", "actual", "forecast", "pece_corrector_calls",
                                                       "pece_corrector_evaluations")} for r in reports]
        final_summary["spectrum_nag"] = spectrum_arms
    summary["final_sampler"] = final_summary

    # 9j. Saved handoff diagnostics with independent per-stage samplers.
    import tempfile
    import folder_paths
    previous_output = folder_paths.get_output_directory()
    with tempfile.TemporaryDirectory() as output_dir:
        folder_paths.set_output_directory(output_dir)
        try:
            arm("sa_solver_pece", "sa_solver", handoff_diagnostics="log_and_save_latents", **ladder)
        finally:
            folder_paths.set_output_directory(previous_output)
        saved = sorted(p.name for p in Path(output_dir).rglob("*.latent"))
    sigma8 = runtime.calculate_sigmas(model, "simple", 8, 1.0).tolist()
    full_release = next(i for i, v in enumerate(sigma8) if v <= 0.6)
    for required in ("planner_final.latent", f"stage0_step{full_release:03d}_state.latent",
                     "stage0_completed.latent", "stage1_source_resized.latent", "stage1_completed.latent",
                     "final_output.latent"):
        assert required in saved, (required, saved)
    summary["diagnostics_files"] = [n for n in saved if "_x0" not in n]

    # 10. Independent restart-stage schedule (restart_stage_steps).
    restart = {}
    starts, budgets = [], []
    original_restart_sigmas = runtime.restart_stage_sigmas
    original_budget = runtime.apply_refinement_step_budget

    def recording_restart(model_, start_sigma, steps_, **k):
        starts.append(float(start_sigma))
        return original_restart_sigmas(model_, start_sigma, steps_, **k)

    def recording_budget(*a, **k):
        decision = original_budget(*a, **k)
        budgets.append(decision)
        return decision

    def restart_arm(highres, final, n, **extra):
        starts.clear()
        budgets.clear()
        runtime.restart_stage_sigmas = recording_restart
        runtime.apply_refinement_step_budget = recording_budget
        try:
            return arm(highres, final, restart_stage_steps=n, **extra)
        finally:
            runtime.restart_stage_sigmas = original_restart_sigmas
            runtime.apply_refinement_step_budget = original_budget

    # 10a. Equal evaluations: 2-step PECE (3 evaluations) vs 3-step SA (3
    #      evaluations) from the same restart sigma, on the same intermediate.
    _, pece2, pece2_sources = restart_arm("sa_solver_pece", "sa_solver_pece", 2, **ladder)
    pece2_start = list(starts)
    _, sa3, sa3_sources = restart_arm("sa_solver_pece", "sa_solver", 3, **ladder)
    assert pece2["24x28"] == sa3["24x28"] == 3, (pece2, sa3)
    assert pece2["16x20"] == sa3["16x20"] == 4
    assert torch.equal(pece2_sources[0], sa3_sources[0])
    release_sigma = sigma8[full_release]
    # The grid is built twice: validated before any model call, then executed.
    assert pece2_start == starts == [release_sigma, release_sigma], (pece2_start, starts, release_sigma)
    restart["equal_evaluations"] = {"pece_2": pece2, "sa_3": sa3, "restart_sigma": release_sigma}
    # The schedule-derived grid and a 2-interval independent grid agree to the
    # resolution of ComfyUI's discretized sigma table.
    independent = original_restart_sigmas(model, release_sigma, 2).tolist()
    assert max(abs(a - b) for a, b in zip(independent, sigma8[full_release:])) < 5e-4, independent
    # 10b. Adaptive restart: the selected restart sigma is preserved.
    _, auto_counts, _ = restart_arm("sa_solver_pece", "sa_solver", 3, **retimed_extra)
    decision = budgets[-1]
    sigma4 = runtime.calculate_sigmas(model, "simple", 4, 1.0).tolist()
    chosen = decision.retimed_sigmas[0] if decision.retimed_sigmas is not None else sigma4[decision.index]
    # Pre-sampling check at the largest possible restart (the release), then the selected restart.
    release4 = sigma4[next(i for i, v in enumerate(sigma4) if v <= 0.8)]
    assert starts == [release4, chosen] and auto_counts["24x28"] == 3, (starts, release4, chosen, auto_counts)
    restart["adaptive"] = {"selected_sigma": chosen, "counts": auto_counts, "reason": decision.reason}
    # 10c. Inactive without a restart stage, and rejected with band locks
    #      before any model call.
    plain, _ = run(sampler_name="sa_solver_pece", steps=8)
    inactive, _ = run(sampler_name="sa_solver_pece", steps=8, restart_stage_steps=3)
    assert same(plain, inactive)
    calls.clear()
    hook = base.diffusion_model.register_forward_pre_hook(lambda module, a: calls.append(1))
    try:
        with torch.inference_mode():
            node.sample(model, positive, negative, {"samples": torch.zeros(1, 4, 24, 28)}, 42, .01, 0.0, 0.1,
                        sampler_name="sa_solver_pece", restart_stage_steps=3, **ladder)
    except ValueError as exc:
        assert "restart_stage_steps requires" in str(exc), exc
    else:
        raise AssertionError("band locks accepted with restart_stage_steps")
    finally:
        hook.remove()
    assert calls == []
    # 10d. Spectrum forecasting on an independent grid.
    if spectrum is not None:
        reports = []
        token = spectrum.reports.set(reports)
        try:
            run(selected, count=False, steps=12,
                composition_lock_sigma=0.9, stage_megapixels="0.02", sampler_name="sa_solver_pece",
                highres_sampler_name="sa_solver_pece", final_sampler_name="sa_solver", restart_stage_steps=8,
                nag_enabled=True)
        finally:
            spectrum.reports.reset(token)
        assert all(r["fallback"] is None for r in reports), reports
        assert reports[-1]["outer_steps"] == 8 and reports[-1]["forecast"] > 0, reports[-1]
        restart["spectrum_final"] = {k: reports[-1][k] for k in ("actual", "forecast", "outer_steps")}
    summary["restart_stage_steps"] = restart

    # 11. Corrective checks.
    import logging
    corrective = {}

    class Capture(logging.Handler):
        def __init__(self):
            super().__init__(logging.INFO)
            self.lines = []

        def emit(self, record):
            self.lines.append(record.getMessage())

    runtime_logger = logging.getLogger(runtime.__name__)

    def logged(fn):
        handler = Capture()
        level = runtime_logger.level
        runtime_logger.addHandler(handler)
        runtime_logger.setLevel(logging.INFO)
        try:
            fn()
        finally:
            runtime_logger.removeHandler(handler)
            runtime_logger.setLevel(level)
        return handler.lines

    # 11a. Stage profiling is opt-in: the default path never asks for a
    #      profiling device, synchronizes, or touches CUDA peak statistics.
    hooks = {"device": 0, "sync": 0, "reset": 0, "peak": 0}
    saved_hooks = {name: getattr(runtime, name) for name in
                   ("_profiling_device", "_cuda_synchronize", "_cuda_reset_peak", "_cuda_peak_gib")}
    fake_cuda = object()
    runtime._profiling_device = lambda: (hooks.__setitem__("device", hooks["device"] + 1), fake_cuda)[1]
    runtime._cuda_synchronize = lambda device: (hooks.__setitem__("sync", hooks["sync"] + 1), None)[1]
    runtime._cuda_reset_peak = lambda device: (hooks.__setitem__("reset", hooks["reset"] + 1), None)[1]
    runtime._cuda_peak_gib = lambda device: (hooks.__setitem__("peak", hooks["peak"] + 1), (1.25, 2.5))[1]
    try:
        default_lines = logged(lambda: arm("sa_solver_pece", "sa_solver", **ladder))
        default_hooks = dict(hooks)
        assert default_hooks == {"device": 0, "sync": 0, "reset": 0, "peak": 0}, default_hooks
        profiled_lines = logged(lambda: arm("sa_solver_pece", "sa_solver", stage_profiling=True, **ladder))
    finally:
        for name, value in saved_hooks.items():
            setattr(runtime, name, value)
    timing = [line for line in default_lines if line.startswith("Scale-Locked stage timing")]
    profiled = [line for line in profiled_lines if line.startswith("Scale-Locked stage timing")]
    assert len(timing) == len(profiled) == 3, (timing, profiled)  # planner, intermediate, final
    assert all("clock=host" in line and "sampling_call_seconds=" in line and "stage_seconds=" in line
               for line in timing), timing
    assert all("clock=cuda_synchronized peak_allocated_gib=1.25 peak_reserved_gib=2.50" in line for line in profiled), profiled
    # One device lookup per run; each stage resets/reads the peak once and
    # synchronizes at stage start, call start, call end and stage end
    # (the planner's stage and call start coincide).
    assert hooks == {"device": 1, "sync": 3 + 4 * 2, "reset": 3, "peak": 3}, hooks
    corrective["profiling"] = {"default": default_hooks, "profiled": dict(hooks), "lines": timing}

    # 11b. An infeasible independent restart grid is rejected before any model
    #      evaluation: normal scheduler, 7 steps, lock 0.01, 4 restart steps.
    sigma_min = float(model.get_model_object("model_sampling").sigma_min)
    normal7 = runtime.calculate_sigmas(model, "normal", 7, 1.0).tolist()
    late_release = next(i for i, v in enumerate(normal7) if v <= 0.01)
    late_sigma = normal7[late_release]
    ms = model.get_model_object("model_sampling")
    low, high = 0.0, 1.0
    for _ in range(80):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if float(ms.percent_to_sigma(1.0 - middle)) < late_sigma else (low, middle)
    late_knots = [float(ms.percent_to_sigma(1.0 - 0.5 * (low + high) * (1 - k / 4))) for k in range(1, 4)]
    assert late_knots[-1] < sigma_min < late_sigma, (late_knots, sigma_min, late_sigma)
    for mode_extra in (dict(), dict(regeneration_mode="trajectory_auto_native")):
        try:
            run(sampler_name="euler", scheduler="normal", steps=7, composition_lock_sigma=0.01,
                stage_megapixels="0.02", restart_stage_steps=4, **mode_extra)
        except ValueError as exc:
            assert "below the model's minimum sigma" in str(exc) and "checked before sampling" in str(exc), exc
        else:
            raise AssertionError("infeasible restart grid accepted")
        assert calls == [], mode_extra
    corrective["early_rejection"] = {"restart_sigma": late_sigma, "last_knot": late_knots[-1],
                                     "sigma_min": sigma_min}

    # 11c. Exact endpoints and the minimum-sigma boundary.
    for n in (1, 2, 3, 5):
        grid = original_restart_sigmas(model, release_sigma, n)
        assert float(grid[0]) == float(torch.tensor(release_sigma, dtype=torch.float32)) and float(grid[-1]) == 0.0
        assert len(grid) == n + 1 and bool((grid[1:] < grid[:-1]).all())
    low, high = 0.0, 1.0
    for _ in range(80):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if float(ms.percent_to_sigma(1.0 - middle)) < sigma_min else (low, middle)
    t_min = 0.5 * (low + high)
    for n in (2, 4):
        edge = float(ms.percent_to_sigma(1.0 - n * t_min))
        grid = original_restart_sigmas(model, edge, n, dtype=torch.float64)
        assert abs(float(grid[-2]) - sigma_min) <= 1e-6 * sigma_min, (n, grid, sigma_min)
        try:
            original_restart_sigmas(model, edge * (1 - 1e-3), n, dtype=torch.float64)
        except ValueError as exc:
            assert "below the model's minimum sigma" in str(exc)
        else:
            raise AssertionError("knot below sigma_min accepted")
    # One interval: its start is the only evaluated knot and is checked too
    # (an explicit first-stage start sigma need not lie on a valid schedule).
    assert original_restart_sigmas(model, sigma_min, 1).tolist() == [
        float(torch.tensor(sigma_min, dtype=torch.float32)), 0.0]
    try:
        original_restart_sigmas(model, sigma_min * 0.5, 1)
    except ValueError as exc:
        assert "below the model's minimum sigma" in str(exc), exc
    else:
        raise AssertionError("one-interval grid below sigma_min accepted")

    # 11d. Independent grids with stochastic increments enabled.
    noise_requests = []
    sa_noise = runtime.Krea2PatchCoupledSANoise
    original_call = sa_noise.__call__

    def recording_call(self, sigma, sigma_next):
        result = original_call(self, sigma, sigma_next)
        # The matched interval index is the cursor before the base call advanced it.
        # Keep the sampler alive until the stage-identity assertion.
        noise_requests.append((self, self.stage_index, self.start_step + self.cursor - 1,
                               round(float(sigma), 6), round(float(sigma_next), 6), tuple(self.sigmas),
                               float(result.float().abs().mean())))
        return result

    def stochastic_run(n, **extra):
        noise_requests.clear()
        sa_noise.__call__ = recording_call
        try:
            result, counts, handoffs = arm("sa_solver", "sa_solver", restart_stage_steps=n, sa_eta=1.0,
                                           sa_sde_start_percent=0.0, sa_sde_end_percent=1.0, **ladder, **extra)
        finally:
            sa_noise.__call__ = original_call
        return result, counts, handoffs, list(noise_requests)

    first, _, _, first_requests = stochastic_run(3)
    second, _, _, second_requests = stochastic_run(3)
    assert same(first, second)
    strip = lambda requests: [r[1:] for r in requests]
    assert strip(first_requests) == strip(second_requests)
    final_requests = [r for r in first_requests if r[1] == 1]
    assert len({r[0] for r in final_requests}) == 1 and final_requests[0][0] not in {
        r[0] for r in first_requests if r[1] != 1}  # a fresh, stage-local noise sampler
    executed = original_restart_sigmas(model, release_sigma, 3).tolist()
    pairs = [(round(a, 6), round(b, 6)) for a, b in zip(executed, executed[1:]) if b > 0.0]
    assert [(r[3], r[4]) for r in final_requests] == pairs, (final_requests, pairs)
    assert [r[2] for r in final_requests] == [full_release + k for k in range(len(pairs))], final_requests
    assert all(r[6] > 0.0 for r in final_requests)
    # Different grids share the restart index's keys but not their intervals.
    _, _, _, schedule_requests = stochastic_run(0)
    schedule_final = [r for r in schedule_requests if r[1] == 1]
    assert [r[2] for r in schedule_final] == [full_release]
    assert (schedule_final[0][3], schedule_final[0][4]) != (final_requests[0][3], final_requests[0][4])
    # With the default SDE window the equal-evaluation restart stages are deterministic.
    noise_requests.clear()
    sa_noise.__call__ = recording_call
    try:
        arm("sa_solver_pece", "sa_solver_pece", restart_stage_steps=2, **ladder)
        arm("sa_solver_pece", "sa_solver", restart_stage_steps=3, **ladder)
    finally:
        sa_noise.__call__ = original_call
    assert not [r for r in noise_requests if r[1] == 1], noise_requests
    corrective["stochastic_restart"] = {"final_requests": [r[2:5] for r in final_requests],
                                        "schedule_final": [r[2:5] for r in schedule_final]}

    # 11e. A dormant intermediate selection builds no solver options natively.
    single_dormant, _ = run(sampler_name="euler", highres_sampler_name="sa_solver", final_sampler_name="euler",
                            steps=8, sa_sde_start_percent=0.9, sa_sde_end_percent=0.1)
    single_euler, _ = run(sampler_name="euler", steps=8)
    assert same(single_dormant, single_euler)
    try:
        run(sampler_name="euler", highres_sampler_name="sa_solver", final_sampler_name="euler",
            sa_sde_start_percent=0.9, sa_sde_end_percent=0.1, **ladder)
    except ValueError as exc:
        assert "SA-Solver" in str(exc), exc
    else:
        raise AssertionError("invalid options of an active intermediate sampler accepted")
    assert calls == []
    summary["corrective"] = corrective
    print(json.dumps({"case": "highres_sampler", "summary": summary}, default=str))
    print("krea2 high-resolution sampler smoke: ok")


if __name__ == "__main__":
    main()
