"""First trajectory stage controls with real ComfyUI (tiny random Krea 2, CPU).

Runs ``trajectory_auto`` with ``auto_two_passes``-free manual staging, Euler,
the simple scheduler and a composition lock that leaves exactly one planner
interval after the release, and checks ``first_stage_steps``,
``first_stage_upscale`` and ``first_stage_start_sigma``:

* the planner, the first stage's clean source, its noise and its start
  sigma are bitwise unchanged by ``first_stage_steps``; the first stage runs
  the requested number of model evaluations on valid, strictly decreasing
  knots, and ASAG pass ramps follow that grid;
* ``first_stage_upscale=configured`` runs the real bundled SesquiLSR Wan21
  upscaler (no stand-in) exactly once for the first stage, uses its output
  directly at blend 1, runs it not at all at blend 0, and leaves the default
  bilinear path unchanged;
* ``first_stage_start_sigma`` moves only the first stage's start knot; later
  adaptive restarts stay bounded by the release sigma;
* unsupported combinations are rejected before any model evaluation.

Downstream adaptive decisions are recorded, not asserted equal: the first
stage output changes, so later restart sigmas and grids may change. These
are execution and numerical checks; they establish nothing about image
quality, GPU backends or speed.
"""
import argparse
import copy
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
    torch, comfy, base, model, package, package_name, _ = harness.setup(args)
    runtime = sys.modules[package_name + ".slrd_runtime"]
    upscale_module = runtime  # slrd_runtime binds enlarge_completed_latent at import
    node = package.NODE_CLASS_MAPPINGS["Krea2TurboFlowAlignedRegenerate"]()
    settings_node = package.NODE_CLASS_MAPPINGS["Krea2ASAGSettings"]()
    override_node = package.NODE_CLASS_MAPPINGS["Krea2ASAGStageOverride"]()
    asag_defaults = {name: spec[1]["default"] for name, spec in settings_node.INPUT_TYPES()["required"].items()}
    g = torch.Generator().manual_seed(29)
    positive = [[torch.randn(1, 3, 32, generator=g), {}]]
    negative = [[torch.zeros(1, 3, 32), {}]]
    summary = {}
    record = {}
    forwards = [0]
    hook = model.model.diffusion_model.register_forward_hook(lambda *_: forwards.__setitem__(0, forwards[0] + 1))

    def run(**kwargs):
        """Run the node; record stage noises, enlargements, decisions and sampler calls."""
        record.clear()
        record.update(noise=[], enlargements=[], learned=[], decisions=[], samples=[], reconstructions=0)
        saved = {name: getattr(runtime, name) for name in
                 ("_build_highres_noise", "_enlarge_stage_source", "apply_refinement_step_budget",
                  "create_cfg_guider", "flow_euler_locked_clean_state")}

        def reconstruct(*a, **k):
            record["reconstructions"] += 1
            return saved["flow_euler_locked_clean_state"](*a, **k)
        saved_learned = upscale_module.enlarge_completed_latent

        def build_noise(*a, **k):
            out = saved["_build_highres_noise"](*a, **k)
            record["noise"].append(out.detach().clone())
            return out

        def enlarge(model_, source, hw, stage_samples, method, **k):
            out = saved["_enlarge_stage_source"](model_, source, hw, stage_samples, method, **k)
            record["enlargements"].append({"source": source.detach().clone(), "method": method,
                                           "out": out.detach().clone(), "dtype": k.get("dtype")})
            return out

        def learned(source, hw, method, **k):
            out = saved_learned(source, hw, method, **k)
            record["learned"].append(method)
            return out

        def budget(*a, **k):
            decision = saved["apply_refinement_step_budget"](*a, **k)
            record["decisions"].append({"restart_index": decision.index, "reason": decision.reason,
                                        "retimed": decision.retimed_sigmas})
            return decision

        def guider_factory(model_, positive_, negative_, cfg_, **k):
            guider = saved["create_cfg_guider"](model_, positive_, negative_, cfg_, **k)
            sample = guider.sample

            def recording_sample(noise, latent_image, sampler, sigmas, **kw):
                before = forwards[0]
                out = sample(noise, latent_image, sampler, sigmas, **kw)
                record["samples"].append({"noise": noise.detach().clone(), "latent": latent_image.detach().clone(),
                                          "sigmas": sigmas.detach().clone(), "forwards": forwards[0] - before,
                                          "out": out.detach().clone()})
                return out

            guider.sample = recording_sample
            return guider

        runtime._build_highres_noise = build_noise
        runtime._enlarge_stage_source = enlarge
        runtime.apply_refinement_step_budget = budget
        runtime.create_cfg_guider = guider_factory
        runtime.flow_euler_locked_clean_state = reconstruct
        upscale_module.enlarge_completed_latent = learned
        forwards[0] = 0
        try:
            with torch.inference_mode():
                result = node.sample(model, positive, negative, {"samples": torch.zeros(1, 4, 24, 28)},
                                     42, .01, 0.0, 0.0, **dict(base_options, **kwargs))
        finally:
            for name, value in saved.items():
                setattr(runtime, name, value)
            upscale_module.enlarge_completed_latent = saved_learned
        return result, copy.deepcopy(record)

    def rejected(match, **kwargs):
        forwards[0] = 0
        try:
            run(**kwargs)
        except ValueError as exc:
            assert match in str(exc), (match, str(exc))
        else:
            raise AssertionError(f"accepted {kwargs}")
        assert forwards[0] == 0, f"{kwargs} evaluated the model {forwards[0]} times before rejection"

    def same(a, b):
        return all(torch.equal(x["samples"], y["samples"]) for x, y in zip(a, b))

    # Euler, simple, 10 steps, composition lock 0.40: the release is the last
    # positive knot (0.259758), so the planner suffix after it is one interval.
    base_options = dict(steps=10, scheduler="simple", sampler_name="euler", composition_lock_sigma=0.40,
                        regeneration_mode="trajectory_auto", stage_megapixels="0.02",
                        restart_noise="independent", highres_min_step_fraction=0.0)
    planner_sigmas = [float(v) for v in runtime.calculate_sigmas(model, scheduler="simple", steps=10, denoise=1.0)]
    release = runtime.full_lock_prefix_length(planner_sigmas, 0.40)
    assert release == len(planner_sigmas) - 2, (release, planner_sigmas)
    release_sigma = planner_sigmas[release]
    try:
        # -- first_stage_steps: independent first-stage grid ---------------------------------------
        baseline, base_rec = run()
        explicit, explicit_rec = run(first_stage_steps=0)
        assert same(baseline, explicit)
        first = base_rec["samples"][1]
        assert first["sigmas"].tolist() == planner_sigmas[release:], first["sigmas"].tolist()
        assert first["forwards"] == 1, first["forwards"]
        grid_summary = {}
        for source in ("trajectory", "completed_planner_independent_noise"):
            extra = {} if source == "trajectory" else {"first_stage_source": source}
            reference, ref_rec = (baseline, base_rec) if source == "trajectory" else run(**extra)
            for steps in (2, 4):
                result, rec = run(first_stage_steps=steps, **extra)
                stage = rec["samples"][1]
                ref_stage = ref_rec["samples"][1]
                knots = stage["sigmas"].tolist()
                assert len(knots) == steps + 1 and knots[-1] == 0.0, knots
                assert knots[0] == ref_stage["sigmas"][0].item() == torch.tensor(
                    release_sigma, dtype=stage["sigmas"].dtype).item(), (knots, release_sigma)
                assert all(a > b for a, b in zip(knots, knots[1:])), knots
                assert all(k >= float(runtime._model_sampling_obj(model).sigma_min) for k in knots[:-1]), knots
                assert stage["forwards"] == steps, (steps, stage["forwards"])
                # Same planner, clean source, noise and initial state.
                assert torch.equal(result[1]["samples"], reference[1]["samples"])
                assert torch.equal(stage["latent"], ref_stage["latent"])
                assert torch.equal(stage["noise"], ref_stage["noise"])
                assert torch.equal(rec["noise"][0], ref_rec["noise"][0])
                assert not torch.equal(stage["out"], ref_stage["out"])
                grid_summary[f"{source}/{steps}"] = {
                    "first_stage_sigmas": [round(v, 6) for v in knots],
                    "first_stage_evaluations": stage["forwards"],
                    "downstream_decisions": rec["decisions"],
                    "downstream_sigmas": [[round(float(v), 6) for v in s["sigmas"].tolist()]
                                          for s in rec["samples"][2:]],
                    "baseline_downstream_sigmas": [[round(float(v), 6) for v in s["sigmas"].tolist()]
                                                   for s in ref_rec["samples"][2:]]}
        summary["first_stage_steps"] = grid_summary

        # -- ASAG pass ramps follow the executed first-stage grid -----------------------------------
        shared = settings_node.build(**dict(asag_defaults, preset="advanced", strength=1.0,
                                            reference_mode="image_only", execution="partitioned",
                                            stage_scope="all", sigma_start=1.0, sigma_end=0.0))[0]
        ramped, = override_node.apply(shared, True, "intermediate", 1.0, 0.0, -1.0, -1.0, sigma_window="inherit",
                                      global_ramp_start=1.0, global_ramp_end=0.25)
        requests = []
        nodes_module = sys.modules[package_name + ".nodes"]
        original_report = nodes_module._report_krea2_nag
        nodes_module._report_krea2_nag = lambda request, context=None: (requests.append(request), original_report(request, context))[1]
        try:
            run(asag=ramped, first_stage_steps=4)
            run(asag=ramped, first_stage_steps=4, highres_sampler_name="er_sde",
                first_stage_source="completed_planner_independent_noise")
        finally:
            nodes_module._report_krea2_nag = original_report
        assert len(requests) >= 2
        assert len(next(o for o in requests[-2].owners if o.stage_role == "intermediate").stats.evaluations) == 4
        intermediate = next(o for o in requests[-1].owners if o.stage_role == "intermediate")
        entries = intermediate.stats.evaluations
        assert len(entries) == 4, entries
        assert entries[0][2] == 1.0 and abs(entries[-1][2] - 0.25) < 1e-6, entries
        summary["asag_intermediate_ramp"] = [(e[0], round(e[2], 6)) for e in entries]

        # -- first_stage_upscale=configured: the real learned upscaler -------------------------------
        completed = dict(first_stage_source="completed_planner_independent_noise", first_stage_steps=4,
                         latent_upscale_method="sesqui_wan21")
        bilinear, bil_rec = run(**completed)
        default_explicit, _ = run(first_stage_upscale="interpolate", **completed)
        assert same(bilinear, default_explicit)
        # Bilinear first stage: only the later restart uses the learned upscaler.
        assert bil_rec["learned"] == ["sesqui_wan21"], bil_rec["learned"]
        learned_out, learned_rec = run(first_stage_upscale="configured", **completed)
        assert learned_rec["learned"] == ["sesqui_wan21", "sesqui_wan21"], learned_rec["learned"]
        first_enlarge = learned_rec["enlargements"][0]
        assert first_enlarge["method"] == "sesqui_wan21" and first_enlarge["dtype"] == torch.float32
        assert torch.equal(first_enlarge["source"], learned_out[1]["samples"])  # the completed planner
        stage = learned_rec["samples"][1]
        # Blend 1: the learned enlargement is the clean source itself.
        assert torch.equal(stage["latent"], first_enlarge["out"].to(stage["latent"].dtype))
        assert torch.equal(stage["noise"], bil_rec["samples"][1]["noise"])
        assert torch.equal(stage["sigmas"], bil_rec["samples"][1]["sigmas"])
        assert torch.equal(learned_out[1]["samples"], bilinear[1]["samples"])
        assert not torch.equal(stage["latent"], bil_rec["samples"][1]["latent"])
        zero, zero_rec = run(first_stage_upscale="configured", first_stage_blend=0.0, **completed)
        zero_bil, zero_bil_rec = run(first_stage_blend=0.0, **completed)
        assert zero_rec["learned"] == ["sesqui_wan21"], zero_rec["learned"]  # only the later restart
        assert torch.equal(zero_rec["samples"][1]["latent"], zero_bil_rec["samples"][1]["latent"])
        half, half_rec = run(first_stage_upscale="configured", first_stage_blend=0.5, **completed)
        assert half_rec["learned"] == ["sesqui_wan21", "sesqui_wan21"], half_rec["learned"]
        inactive, inactive_rec = run(first_stage_upscale="configured",
                                     **dict(completed, latent_upscale_method="interpolate"))
        plain, plain_rec = run(**dict(completed, latent_upscale_method="interpolate"))
        assert same(inactive, plain) and not inactive_rec["learned"]
        summary["first_stage_upscale"] = {
            "learned_calls_bilinear_first_stage": len(bil_rec["learned"]),
            "learned_calls_learned_first_stage": len(learned_rec["learned"]),
            "learned_minus_bilinear_source_max": float(
                (stage["latent"].float() - bil_rec["samples"][1]["latent"].float()).abs().max()),
            "downstream_decisions_bilinear": bil_rec["decisions"],
            "downstream_decisions_learned": learned_rec["decisions"]}

        # -- first_stage_start_sigma ---------------------------------------------------------------
        for start in (0.5, 0.15):
            moved, moved_rec = run(first_stage_start_sigma=start, **completed)
            knots = moved_rec["samples"][1]["sigmas"]
            assert knots[0].item() == torch.tensor(start, dtype=knots.dtype).item() and len(knots) == 5, knots
            assert moved_rec["samples"][1]["forwards"] == 4
            assert torch.equal(moved_rec["samples"][1]["latent"], bil_rec["samples"][1]["latent"])
            assert torch.equal(moved_rec["samples"][1]["noise"], bil_rec["samples"][1]["noise"])
            assert torch.equal(moved[1]["samples"], bilinear[1]["samples"])
            for later in moved_rec["samples"][2:]:
                assert later["sigmas"][0].item() <= release_sigma + 1e-6, later["sigmas"].tolist()
            summary[f"first_stage_start_sigma_{start}"] = {
                "first_stage_sigmas": [round(float(v), 6) for v in knots.tolist()],
                "downstream_sigmas": [[round(float(v), 6) for v in s["sigmas"].tolist()]
                                      for s in moved_rec["samples"][2:]]}

        # -- Rejections before any model evaluation -------------------------------------------------
        rejected("Euler", first_stage_steps=2, sampler_name="dpmpp_2m")
        rejected("trajectory regeneration mode", first_stage_steps=2, regeneration_mode="planner_final_img2img",
                 img2img_start_sigma=0.6)
        rejected("completed-planner", first_stage_steps=2, first_stage_start_sigma=0.5)
        rejected("first_stage_blend=1", first_stage_steps=2, first_stage_start_sigma=0.5,
                 first_stage_source="completed_planner_independent_noise", first_stage_blend=0.5)
        rejected("first_stage_steps > 0", first_stage_start_sigma=0.5,
                 first_stage_source="completed_planner_independent_noise")
        # One interval from an explicit start below the model minimum (an explicit start need not lie on a
        # valid schedule).
        rejected("below the model's minimum sigma", first_stage_steps=1, first_stage_start_sigma=0.0002,
                 first_stage_source="completed_planner_independent_noise")
        rejected("first_stage_steps", first_stage_steps=64, first_stage_start_sigma=0.001,
                 first_stage_source="completed_planner_independent_noise")
        rejected("compare_first_handoff", first_stage_steps=2, handoff_diagnostics="compare_first_handoff")
        summary["rejections"] = "before any model evaluation"

        # -- Diagnostics: the first stage's actual clean source is recorded --------------------------
        diag_out, diag_rec = run(handoff_diagnostics="log", first_stage_upscale="configured", **completed)
        summary["diagnostics_run_stages"] = len(diag_rec["samples"])

        # -- Trajectory reconstruction only where it is used ------------------------------------------
        # Blend 1 without diagnostics: no locked-prefix reconstruction (the source is the completed
        # planner alone); a blend, the trajectory source and diagnostics still reconstruct it. Outputs,
        # enlargement and noise construction counts are unchanged by skipping it.
        assert learned_rec["reconstructions"] == 0 and bil_rec["reconstructions"] == 0
        assert half_rec["reconstructions"] == 1 and zero_rec["reconstructions"] == 1
        assert base_rec["reconstructions"] == 1 and diag_rec["reconstructions"] == 1
        assert same(diag_out, learned_out), "the diagnostics comparison must not change the output"
        assert diag_rec["learned"] == learned_rec["learned"]
        for rec in (bil_rec, learned_rec, half_rec, zero_rec, diag_rec, base_rec):
            assert len(rec["noise"]) == 2, len(rec["noise"])  # first stage and final restart
        summary["reconstructions"] = {"blend1": 0, "blend0.5": 1, "blend0": 1, "trajectory": 1, "diagnostics": 1}

        # -- trajectory_auto + auto_two_passes: the controlled 2x2 regime -----------------------------
        # One planner interval after the release: the later adaptive restart keeps the release knot
        # (no_shorter_two_step_suffix) in every arm, so with restart_stage_steps=2 and independent
        # restart noise the final grid and final noise are the same in all four arms.
        auto = dict(stage_megapixels="", stage_planning="auto_two_passes", restart_stage_steps=2,
                    latent_upscale_method="sesqui_wan21",
                    first_stage_source="completed_planner_independent_noise")
        native = dict(auto, sampler_name="er_sde", er_sde_max_stage=1, composition_lock_sigma=.60,
                      steps=14, regeneration_mode="trajectory_auto_native")
        _, fresh = run(**native)
        _, replay = run(**dict(native, first_stage_source="trajectory"))
        assert fresh["reconstructions"] == replay["reconstructions"] == 0
        assert torch.equal(fresh["samples"][0]["out"], replay["samples"][0]["out"])
        assert len(fresh["samples"][1]["sigmas"]) < len(replay["samples"][1]["sigmas"])
        assert fresh["samples"][1]["forwards"] == replay["samples"][1]["forwards"]
        rejected("first_stage_blend=1", **native, first_stage_blend=.5)
        rejected("after the composition lock", **dict(native, composition_lock_sigma=0.))
        rejected("below the first schedule sigma", **dict(native, composition_lock_sigma=1.))
        arms = {}
        for name, extra in (("A0", {}), ("A1", dict(first_stage_steps=4)),
                            ("A2", dict(first_stage_upscale="configured")),
                            ("A3", dict(first_stage_upscale="configured", first_stage_steps=4))):
            out, rec = run(**auto, **extra)
            assert len(rec["samples"]) == 3, len(rec["samples"])  # planner, intermediate, final
            assert [d["reason"] for d in rec["decisions"]] == ["no_shorter_two_step_suffix"], rec["decisions"]
            assert rec["samples"][1]["forwards"] == extra.get("first_stage_steps", 1)
            assert rec["samples"][1]["sigmas"][0].item() == torch.tensor(release_sigma).item()
            assert len(rec["learned"]) == (2 if "first_stage_upscale" in extra else 1), rec["learned"]
            assert len(rec["noise"]) == 2 and rec["reconstructions"] == 0
            arms[name] = (out, rec)
        ref_out, ref_rec = arms["A0"]
        expected_final = runtime.restart_stage_sigmas(model, release_sigma, 2, dtype=torch.float32)
        for name, (out, rec) in arms.items():
            assert torch.equal(out[1]["samples"], ref_out[1]["samples"]), name  # planner
            assert torch.equal(rec["samples"][1]["noise"], ref_rec["samples"][1]["noise"]), name
            assert torch.equal(rec["samples"][2]["sigmas"], expected_final.to(rec["samples"][2]["sigmas"])), name
            assert torch.equal(rec["samples"][2]["noise"], ref_rec["samples"][2]["noise"]), name
            assert rec["samples"][2]["forwards"] == 2, name
        assert len({tuple(a[1]["samples"][1]["latent"].shape) for a in arms.values()}) == 1
        summary["auto_two_passes_2x2"] = {
            name: {"intermediate_hw": list(rec["samples"][1]["latent"].shape[-2:]),
                   "first_stage_sigmas": [round(float(v), 6) for v in rec["samples"][1]["sigmas"].tolist()],
                   "final_sigmas": [round(float(v), 6) for v in rec["samples"][2]["sigmas"].tolist()],
                   "learned_upscaler_calls": len(rec["learned"])}
            for name, (out, rec) in arms.items()}
    finally:
        hook.remove()
    print(json.dumps({"case": "first_stage", "release_sigma": release_sigma, "summary": summary}, default=str))
    print("krea2 first-stage smoke: ok")


if __name__ == "__main__":
    main()
