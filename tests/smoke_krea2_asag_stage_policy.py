"""Per-role ASAG policies and the first-stage handoff with real ComfyUI (tiny random Krea 2, CPU).

Checks through the Scale-Locked sampler: planner evaluations after the
composition-lock release never reach the trajectory refinement (the late
planner dependency invariant), a completed-planner first-stage source does
carry them, its blend endpoints and noise variants, planner and refinement
role overrides (absolute operator values, window inheritance, precedence),
legacy override calls, operator ramps at the executed sigma knots, and the
delivered global/concept attribution. These are execution and numerical
checks; they establish nothing about image quality, GPU backends or speed.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def _shared():
    spec = importlib.util.spec_from_file_location("smoke_krea2_nag_shared_policy", HERE / "smoke_krea2_nag.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def checks(torch, model, package, package_name):
    node = package.NODE_CLASS_MAPPINGS["Krea2TurboFlowAlignedRegenerate"]()
    settings_node = package.NODE_CLASS_MAPPINGS["Krea2ASAGSettings"]()
    override_node = package.NODE_CLASS_MAPPINGS["Krea2ASAGStageOverride"]()
    nodes_module = sys.modules[package_name + ".nodes"]
    defaults = {name: spec[1]["default"] for name, spec in settings_node.INPUT_TYPES()["required"].items()}
    g = torch.Generator().manual_seed(11)
    pos_tensor = torch.randn(1, 3, 32, generator=g)
    concept = [[torch.randn(1, 2, 32, generator=g), {}]]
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
    try:
        # -- Late planner dependency invariant -------------------------------------------------------
        # Planner-only ASAG, windows [0.5, 1] and [0, 1]: identical planner predictions down to the
        # composition-lock release (0.65), different afterwards.
        early = build(preset="direct_semantic", stage_scope="planner_only", sigma_start=1.0, sigma_end=0.5)
        late = build(preset="direct_semantic", stage_scope="planner_only", sigma_start=1.0, sigma_end=0.0)
        a, ra = sample(model, asag=early)
        b, rb = sample(model, asag=late)
        guided = (ra.owners[0].stats.active_forwards, rb.owners[0].stats.active_forwards)
        assert guided[0] < guided[1], guided
        assert not torch.equal(a[1]["samples"], b[1]["samples"]), "completed planners should differ"
        assert torch.equal(a[0]["samples"], b[0]["samples"]), \
            "trajectory refinement must not depend on post-release planner predictions"
        summary["late_planner_invariant"] = {
            "planner_guided_forwards": guided,
            "planner_difference_max": float((a[1]["samples"] - b[1]["samples"]).abs().max()),
            "final_bitwise_equal": True}

        # -- Completed-planner first-stage source ----------------------------------------------------
        source = dict(first_stage_source="completed_planner_coupled_noise")
        ca, _ = sample(model, asag=early, **source)
        cb, _ = sample(model, asag=late, **source)
        assert torch.equal(ca[1]["samples"], a[1]["samples"])  # the planner is unchanged by the handoff
        assert not torch.equal(ca[0]["samples"], a[0]["samples"])
        assert not torch.equal(ca[0]["samples"], cb[0]["samples"]), "late planner changes must now propagate"
        zero, _ = sample(model, asag=late, first_stage_source="completed_planner_coupled_noise",
                         first_stage_blend=0.0)
        assert torch.equal(zero[0]["samples"], b[0]["samples"]), "blend 0 is the trajectory source"
        half, _ = sample(model, asag=late, first_stage_source="completed_planner_coupled_noise",
                         first_stage_blend=0.5)
        assert not torch.equal(half[0]["samples"], b[0]["samples"])
        assert not torch.equal(half[0]["samples"], cb[0]["samples"])
        independent, _ = sample(model, asag=late, first_stage_source="completed_planner_independent_noise")
        repeat, _ = sample(model, asag=late, first_stage_source="completed_planner_independent_noise")
        assert torch.equal(independent[0]["samples"], repeat[0]["samples"]), "independent noise is deterministic"
        assert not torch.equal(independent[0]["samples"], cb[0]["samples"])
        for bad, match in ((dict(regeneration_mode="planner_final_img2img"), "trajectory regeneration mode"),
                           (dict(sampler_name="dpmpp_2m", first_stage_blend=0.5), "Euler"),
                           (dict(handoff_diagnostics="compare_first_handoff"), "compare_first_handoff")):
            try:
                sample(model, asag=late, first_stage_source="completed_planner_coupled_noise", **bad)
            except ValueError as exc:
                assert match in str(exc), str(exc)
            else:
                raise AssertionError(f"completed-planner source accepted {bad}")
        # -- Stage noise provenance (actual tensors) --------------------------------------------------
        runtime = sys.modules[package_name + ".slrd_runtime"]
        original_build = runtime._build_highres_noise
        built = []

        def recording_build(*args, **kwargs):
            out = original_build(*args, **kwargs)
            built.append(out.detach().clone())
            return out

        def stage_noises(**kwargs):
            built.clear()
            runtime._build_highres_noise = recording_build
            try:
                sample(model, asag=late, **kwargs)
            finally:
                runtime._build_highres_noise = original_build
            return list(built)

        noise = {}
        for restart in ("coupled", "independent"):
            for name in ("trajectory", "completed_planner_coupled_noise", "completed_planner_independent_noise"):
                extra = {} if name == "trajectory" else dict(first_stage_source=name)
                noise[restart, name] = stage_noises(restart_noise=restart, **extra)
        reference = noise["coupled", "trajectory"]
        # One noise construction per stage (no discarded first-stage construction), on every arm.
        assert all(len(v) == len(reference) for v in noise.values()), {k: len(v) for k, v in noise.items()}
        first = len(reference) - 2  # the last two constructions are the intermediate and final stages
        assert first >= 0, len(reference)
        for restart in ("coupled", "independent"):
            trajectory = noise[restart, "trajectory"]
            coupled = noise[restart, "completed_planner_coupled_noise"]
            fresh = noise[restart, "completed_planner_independent_noise"]
            # The coupled source keeps every stage's noise.
            assert all(torch.equal(a, b) for a, b in zip(trajectory, coupled)), restart
            # The independent source changes the first stage's noise.
            assert not torch.equal(fresh[first], trajectory[first]), restart
            assert all(torch.equal(a, b) for a, b in zip(trajectory[:first], fresh[:first])), restart
        # Later stage: lifted from the first stage's noise (coupled) or its own root (independent).
        assert not torch.equal(noise["coupled", "completed_planner_independent_noise"][first + 1],
                               noise["coupled", "trajectory"][first + 1])
        assert torch.equal(noise["independent", "completed_planner_independent_noise"][first + 1],
                           noise["independent", "trajectory"][first + 1])
        # The fresh first-stage root is independent of restart_noise.
        assert torch.equal(noise["coupled", "completed_planner_independent_noise"][first],
                           noise["independent", "completed_planner_independent_noise"][first])
        summary["stage_noise"] = {"constructions_per_run": len(reference),
                                  "independent_restarts_independent_of_source": True,
                                  "coupled_restarts_follow_first_stage_noise": True}

        summary["completed_planner_source"] = {
            "final_differs_across_late_planner_windows": True,
            "blend_zero_equals_trajectory": True,
            "coupled_vs_trajectory_max": float((ca[0]["samples"] - a[0]["samples"]).abs().max()),
            "independent_vs_coupled_max": float((independent[0]["samples"] - cb[0]["samples"]).abs().max())}

        # -- Planner role override ------------------------------------------------------------------
        shared = build(preset="advanced", strength=1.0, reference_mode="image_only", execution="partitioned",
                       stage_scope="all", sigma_start=1.0, sigma_end=0.0)
        plain, request = sample(model, asag=shared)
        assert [o.stage_role for o in request.owners] == ["planner", "intermediate", "final"]
        over, = override_node.apply(shared, True, "planner", 1.0, 0.0, -1.0, -1.0, sigma_window="inherit",
                                    strength=0.0, text_attention_gain=1.5)
        result, request = sample(model, asag=over)
        planner = request.owners[0]
        assert planner.stage_role == "planner" and planner.asag.strength == 0.0
        assert planner.asag.text_attention_gain == 1.5 and planner.stats.rebalanced_calls > 0
        assert planner.stats.image_correction_calls == 0
        for owner in request.owners[1:]:
            assert owner.asag is shared.asag  # refinement roles keep the shared configuration object
        assert not torch.equal(result[1]["samples"], plain[1]["samples"])
        # Legacy positional call: the window is replaced, nothing else changes.
        legacy, = override_node.apply(shared, True, "final", 0.6, 0.0, -1.0, -1.0)
        item = legacy.stage_overrides[0]
        assert (item.sigma_start, item.sigma_end) == (0.6, 0.0) and not item.operator_changes()
        # Precedence: a refinement override followed by a final override; final keeps only its own fields.
        chained, = override_node.apply(shared, True, "refinement", 1.0, 0.0, 0.75, -1.0, sigma_window="inherit")
        chained, = override_node.apply(chained, True, "final", 1.0, 0.0, -1.0, -1.0, sigma_window="inherit",
                                       strength=2.0)
        assert chained.for_role("intermediate").asag.refinement_strength_scale == 0.75
        final_role = chained.for_role("final").asag
        assert final_role.refinement_strength_scale == 1.0 and final_role.strength == 2.0
        try:
            override_node.apply(shared, True, "final", 1.0, 0.0, -1.0, -1.0, global_ramp_start=0.5)
        except ValueError as exc:
            assert "both edges" in str(exc), str(exc)
        else:
            raise AssertionError("a half-set ramp was accepted")
        summary["role_overrides"] = {"planner_rebalanced_calls": planner.stats.rebalanced_calls,
                                     "precedence": "last override per role, inherit = shared"}

        # -- Ramps at executed knots ----------------------------------------------------------------
        ramped, = override_node.apply(shared, True, "refinement", 1.0, 0.0, -1.0, -1.0, sigma_window="inherit",
                                      global_ramp_start=1.0, global_ramp_end=0.25)
        _, request = sample(model, asag=ramped)
        for owner in request.owners[1:]:
            entries = owner.stats.evaluations
            assert entries, owner.stage_role
            first, last = entries[0], entries[-1]
            assert first[2] == 1.0, entries
            if len(entries) > 1:
                assert abs(last[2] - 0.25) < 1e-6, entries
                assert all(e[0] is not None for e in entries)
        summary["ramps"] = {o.stage_role: [(e[0], round(e[2], 6)) for e in o.stats.evaluations]
                            for o in request.owners[1:]}
        # A zero multiplier at an evaluation skips that evaluation's operator and reference stream.
        text_ref = build(preset="advanced", strength=1.0, reference_mode="zero_conditioning",
                         execution="partitioned", stage_scope="final_only", sigma_start=1.0, sigma_end=0.0)
        tapered, = override_node.apply(text_ref, True, "final", 1.0, 0.0, -1.0, -1.0, sigma_window="inherit",
                                       global_ramp_start=1.0, global_ramp_end=0.0)
        _, request = sample(model, asag=tapered)
        final = request.owners[0]
        assert final.stats.forwards == 2 and final.stats.active_forwards == 1, final.describe_stats()
        # The zero-multiplier evaluation is counted as an in-window, effectively-zero evaluation.
        assert final.stats.inert_forwards == 1, final.describe_stats()
        assert "zero_operator_in_window_forwards=1" in final.describe_stats()
        assert final.stats.reference_propagations == final.blocks, final.describe_stats()
        summary["zero_ramp_skip"] = {"forwards": final.stats.forwards, "guided": final.stats.active_forwards,
                                     "zero_operator": final.stats.inert_forwards,
                                     "reference_propagations": final.stats.reference_propagations}

        # -- Delivered attribution with global and concept references ---------------------------------
        both = build(preset="advanced", strength=1.0, reference_mode="zero_conditioning", execution="partitioned",
                     stage_scope="planner_only", sigma_start=1.0, sigma_end=0.0, concept_strength=0.5,
                     concept_conditioning=concept, diagnostics=True, normalization="correction_l2",
                     correction_limit=0.2)
        _, request = sample(model, asag=both)
        text = request.owners[0].describe_diagnostics()
        assert "delivered_attribution(realized_per_token_projection_and_bound)" in text, text
        summary["attribution"] = text[text.index("delivered_attribution"):]
    finally:
        nodes_module._report_krea2_nag = original_report
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy-root", type=Path, required=True)
    parser.add_argument("--spectrum-root", type=Path)
    args = parser.parse_args()
    torch, comfy, base, model, package, package_name, _ = _shared().setup(args)
    print(json.dumps({"case": "stage_policy", "summary": checks(torch, model, package, package_name)}, default=str))
    print("krea2 ASAG stage policy smoke: ok")


if __name__ == "__main__":
    main()
