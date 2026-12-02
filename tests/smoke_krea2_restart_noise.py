"""Completed-latent restart noise contract with real ComfyUI (CPU).

Uses a tiny random native Krea 2 model. Establishes, for the resolution
ladder's completed-latent restarts, which noise and stochastic increments
each stage receives under ``restart_noise=coupled`` (legacy) and
``independent``, and compares the restart stage with a stock native
ComfyUI sampler call on the identical start latent, noise and sigmas.
These are execution and statistics checks; they say nothing about image
quality.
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
    torch, comfy, base, model, package, package_name, spectrum = harness.setup(args)
    import comfy.samplers
    runtime = sys.modules[package_name + ".slrd_runtime"]
    nodes_module = sys.modules[package_name + ".nodes"]
    node = package.NODE_CLASS_MAPPINGS["Krea2TurboFlowAlignedRegenerate"]()
    g = torch.Generator().manual_seed(23)
    positive = [[torch.randn(1, 3, 32, generator=g), {}]]
    negative = [[torch.randn(1, 5, 32, generator=g), {}]]
    summary = {}

    record = {}

    def run(selected=model, latent=None, **kwargs):
        """Run the node; record stage noises, sources, decisions, sampler calls and increments."""
        record.clear()
        record.update(noise=[], sources=[], decisions=[], samples=[], increments=[], guiders=[])
        saved = {name: getattr(runtime, name) for name in
                 ("_build_highres_noise", "_enlarge_stage_source", "apply_refinement_step_budget",
                  "create_cfg_guider")}
        saved_calls = {cls: cls.__call__ for cls in (runtime.Krea2PatchCoupledSANoise,
                                                    runtime.Krea2PatchCoupledERSDENoise)}

        def build_noise(*a, **k):
            out = saved["_build_highres_noise"](*a, **k)
            record["noise"].append({"root": k["lowres_noise"].detach().clone(), "seed": k["seed"],
                                    "noise": out.detach().clone()})
            return out

        def enlarge(model_, source, *a, **k):
            out = saved["_enlarge_stage_source"](model_, source, *a, **k)
            record["sources"].append((source.detach().clone(), out.detach().clone()))
            return out

        def budget(*a, **k):
            decision = saved["apply_refinement_step_budget"](*a, **k)
            record["decisions"].append(decision)
            return decision

        def guider_factory(model_, positive_, negative_, cfg_, **k):
            guider = saved["create_cfg_guider"](model_, positive_, negative_, cfg_, **k)
            record["guiders"].append(cfg_)
            sample = guider.sample

            def recording_sample(noise, latent_image, sampler, sigmas, **kw):
                entry = {"noise": noise.detach().clone(), "latent": latent_image.detach().clone(),
                         "sigmas": sigmas.detach().clone(), "sampler": sampler,
                         "options": {key: copy.deepcopy(value) for key, value in
                                     getattr(sampler, "extra_options", {}).items()},
                         "seed": kw.get("seed")}
                out = sample(noise, latent_image, sampler, sigmas, **kw)
                entry["out"] = out.detach().clone()
                record["samples"].append(entry)
                return out

            guider.sample = recording_sample
            return guider

        def make_recording(cls):
            original = saved_calls[cls]

            def call(self, sigma, sigma_next):
                result = original(self, sigma, sigma_next)
                record["increments"].append({"seed": self.seed, "stage": self.stage_index,
                                             "step": self.start_step + self.cursor - 1,
                                             "value": result.detach().clone()})
                return result
            return call

        runtime._build_highres_noise = build_noise
        runtime._enlarge_stage_source = enlarge
        runtime.apply_refinement_step_budget = budget
        runtime.create_cfg_guider = guider_factory
        for cls in saved_calls:
            cls.__call__ = make_recording(cls)
        try:
            with torch.inference_mode():
                result = node.sample(selected, positive, negative,
                                     latent if latent is not None else {"samples": torch.zeros(1, 4, 24, 28)},
                                     42, .01, 0.0, 0.0, **kwargs)
        finally:
            for name, value in saved.items():
                setattr(runtime, name, value)
            for cls, value in saved_calls.items():
                cls.__call__ = value
        return result, copy.copy(record)

    def same(a, b):
        return all(torch.equal(x["samples"], y["samples"]) for x, y in zip(a, b))

    def corr(a, b):
        a, b = a.flatten().double(), b.flatten().double()
        a, b = a - a.mean(), b - b.mean()
        return float((a @ b) / (a.norm() * b.norm()))

    ladder = dict(steps=8, stage_megapixels="0.02", sampler_name="sa_solver_pece")

    # 1. Legacy default is the explicit coupled mode; first stage and
    #    completed source are unchanged by independent restarts.
    legacy, legacy_rec = run(**ladder)
    coupled, coupled_rec = run(restart_noise="coupled", **ladder)
    independent, independent_rec = run(restart_noise="independent", **ladder)
    assert same(legacy, coupled)
    assert len(coupled_rec["noise"]) == len(independent_rec["noise"]) == 2
    assert torch.equal(coupled_rec["noise"][0]["noise"], independent_rec["noise"][0]["noise"])
    assert torch.equal(coupled_rec["sources"][0][0], independent_rec["sources"][0][0])  # completed intermediate
    assert torch.equal(coupled_rec["sources"][0][1], independent_rec["sources"][0][1])  # enlarged source
    assert torch.equal(legacy[1]["samples"], independent[1]["samples"])  # planner
    assert not same(coupled, independent)
    planner_noise = coupled_rec["noise"][0]["root"]
    stage0_noise = coupled_rec["noise"][0]["noise"]
    # Coupled restart lifts the first stage's noise; independent lifts a
    # fresh root drawn in the img2img restart seed domain.
    assert torch.equal(coupled_rec["noise"][1]["root"], stage0_noise)
    restart_root = independent_rec["noise"][1]["root"]
    expected_root = runtime.prepare_noise(torch.zeros(1, 16, 1, 12, 14), seed=runtime._img2img_root_seed(42, 1))
    assert torch.equal(restart_root, expected_root.to(restart_root.dtype)), (
        restart_root.shape, expected_root.shape, float((restart_root - expected_root).abs().max()))
    assert not torch.equal(restart_root, planner_noise)
    assert coupled_rec["noise"][1]["seed"] == independent_rec["noise"][1]["seed"]  # same spatial lift seed

    # 2. Cross-covariance with a source that depends on its generating noise.
    #    The completed source of a stage is produced from that stage's noise;
    #    a synthetic source equal to the enlarged stage noise is the extreme
    #    case. The coupled restart noise correlates with it; the independent
    #    one does not (construction: separate seed; measurement: one sample).
    restart_shape = tuple(coupled_rec["noise"][1]["noise"].shape)
    # (a) Source carrying the stage noise through the same patch-coupled
    #     parent structure (another innovation seed): it shares exactly the
    #     parent component with a coupled restart.
    patch_source = runtime.build_patch_coupled_noise(stage0_noise, restart_shape, seed=987654321)
    # (b) Source carrying the stage noise through bilinear enlargement.
    bilinear_source = runtime.resize_4d_tensor(stage0_noise, restart_shape[-2:])
    measured = {}
    for label, source in (("patch_structured_source", patch_source), ("bilinear_source", bilinear_source),
                          ("completed_source_tiny_model", coupled_rec["sources"][0][1])):
        measured[label] = {"coupled": corr(source, coupled_rec["noise"][1]["noise"]),
                           "independent": corr(source, independent_rec["noise"][1]["noise"])}
    assert measured["patch_structured_source"]["coupled"] > 0.3, measured
    assert measured["bilinear_source"]["coupled"] > 0.1, measured
    for label in ("patch_structured_source", "bilinear_source"):
        assert abs(measured[label]["independent"]) < 0.05, measured
    summary["cross_correlation"] = measured

    # 3. Gaussian marginal and spatial covariance of the restart noise, both
    #    modes (lag-1 correlation along each axis).
    stats = {}
    for label, rec in (("coupled", coupled_rec), ("independent", independent_rec)):
        n = rec["noise"][1]["noise"].double()
        lag_h = corr(n[..., 1:, :], n[..., :-1, :])
        lag_w = corr(n[..., :, 1:], n[..., :, :-1])
        stats[label] = {"mean": float(n.mean()), "var": float(n.var()), "lag_h": lag_h, "lag_w": lag_w}
        assert abs(stats[label]["mean"]) < 0.05 and abs(stats[label]["var"] - 1.0) < 0.06, stats
        assert abs(lag_h) < 0.05 and abs(lag_w) < 0.05, stats
    summary["restart_noise_stats"] = stats

    # 4. Deterministic and matched across final samplers; the final sampler
    #    changes neither the planner nor the intermediate stage.
    again, again_rec = run(restart_noise="independent", **ladder)
    assert same(independent, again)
    other_final, other_rec = run(restart_noise="independent", final_sampler_name="sa_solver", **ladder)
    assert torch.equal(other_rec["noise"][1]["noise"], independent_rec["noise"][1]["noise"])
    assert torch.equal(other_rec["sources"][0][0], independent_rec["sources"][0][0])
    assert torch.equal(other_final[1]["samples"], independent[1]["samples"])

    # 5. Every restart has its own forward noise and increment stream
    #    (several intermediate stages, stochastic SA increments enabled).
    stochastic = dict(sa_eta=1.0, sa_sde_start_percent=0.0, sa_sde_end_percent=1.0)
    multi = dict(steps=8, stage_megapixels="0.012, 0.02", sampler_name="sa_solver", **stochastic)
    _, multi_independent = run(restart_noise="independent", **multi)
    _, multi_coupled = run(restart_noise="coupled", **multi)
    roots = [entry["root"] for entry in multi_independent["noise"]]
    assert len(roots) == 3
    assert not torch.equal(roots[1], roots[2]) and not torch.equal(roots[1], planner_noise)
    for k, entry in enumerate(multi_independent["noise"][1:], start=1):
        expected = runtime.prepare_noise(torch.zeros(1, 16, 1, 12, 14), seed=runtime._img2img_root_seed(42, k))
        assert torch.equal(entry["root"], expected.to(entry["root"].dtype)), k
    seeds = {}
    for entry in multi_independent["increments"]:
        seeds.setdefault(entry["stage"], set()).add(entry["seed"])
    assert seeds[-1] == {42} and seeds[0] == {42}, seeds  # planner and first stage: the run's stream
    assert seeds[1] == {runtime._img2img_sde_seed(42, 1)} and seeds[2] == {runtime._img2img_sde_seed(42, 2)}, seeds
    coupled_seeds = {entry["stage"]: entry["seed"] for entry in multi_coupled["increments"]}
    assert set(coupled_seeds.values()) == {42}, coupled_seeds
    # Coupled restarts regenerate the first stage's coarse increments at the
    # same absolute steps; independent restarts do not.
    def coarse(rec, stage):
        return {entry["step"]: entry["value"] for entry in rec["increments"] if entry["stage"] == stage}
    shared_steps = set(coarse(multi_coupled, 0)) & set(coarse(multi_coupled, 1))
    assert shared_steps, "no common stochastic steps"
    step = min(shared_steps)
    down = lambda t, hw: runtime.resize_4d_tensor(t.float(), hw)
    hw0 = tuple(coarse(multi_coupled, 0)[step].shape[-2:])
    coupled_inc = corr(coarse(multi_coupled, 0)[step], down(coarse(multi_coupled, 1)[step], hw0))
    independent_inc = corr(coarse(multi_independent, 0)[step], down(coarse(multi_independent, 1)[step], hw0))
    # One sample of ~5k elements: chance correlation has std ~0.014.
    assert coupled_inc > 0.15 and abs(independent_inc) < 0.06, (coupled_inc, independent_inc)
    summary["increment_correlation_same_step"] = {"step": step, "coupled": coupled_inc,
                                                  "independent": independent_inc}

    # 6. Adaptive restart: same completed source and restart decision in both modes.
    adaptive = dict(steps=4, composition_lock_sigma=0.8, regeneration_mode="trajectory_auto_native",
                    stage_planning="auto_two_passes", sampler_name="sa_solver_pece")
    _, adaptive_coupled = run(restart_noise="coupled", **adaptive)
    _, adaptive_independent = run(restart_noise="independent", **adaptive)
    assert torch.equal(adaptive_coupled["sources"][0][0], adaptive_independent["sources"][0][0])
    assert adaptive_coupled["decisions"] == adaptive_independent["decisions"]
    summary["adaptive_decision"] = str(adaptive_independent["decisions"][-1])

    # 7. Solvers: deterministic and finite; first stage unchanged.
    for name in ("euler", "dpmpp_2m", "sa_solver", "sa_solver_pece", "er_sde"):
        first, first_rec = run(restart_noise="independent", **{**ladder, "sampler_name": name})
        second, _ = run(restart_noise="independent", **{**ladder, "sampler_name": name})
        _, reference_rec = run(restart_noise="coupled", **{**ladder, "sampler_name": name})
        assert same(first, second) and all(torch.isfinite(x["samples"]).all() for x in first), name
        assert torch.equal(first_rec["sources"][0][0], reference_rec["sources"][0][0]), name

    # 8. Batch indices and the native singleton temporal axis.
    batch_a, batch_a_rec = run(restart_noise="independent", latent={"samples": torch.zeros(2, 4, 24, 28),
                                                                    "batch_index": [5, 6]}, **ladder)
    _, batch_b_rec = run(restart_noise="independent", latent={"samples": torch.zeros(1, 4, 24, 28),
                                                              "batch_index": [6]}, **ladder)
    assert torch.equal(batch_a_rec["noise"][1]["root"][1], batch_b_rec["noise"][1]["root"][0])
    assert not torch.equal(batch_a_rec["noise"][1]["root"][0], batch_a_rec["noise"][1]["root"][1])
    flat, _ = run(restart_noise="independent", latent={"samples": torch.zeros(1, 16, 24, 28)}, **ladder)
    temporal, temporal_rec = run(restart_noise="independent",
                                 latent={"samples": torch.zeros(1, 16, 1, 24, 28)}, **ladder)
    assert temporal_rec["noise"][1]["noise"].ndim == 5
    # Both layouts run in the native singleton-temporal layout.
    assert temporal[0]["samples"].shape == flat[0]["samples"].shape == (1, 16, 1, 24, 28)
    assert torch.equal(temporal[0]["samples"], flat[0]["samples"])
    # Device and dtype follow the stage latent.
    assert independent_rec["noise"][1]["noise"].device == independent_rec["sources"][0][1].device

    # 9. Inactive outside trajectory ladders.
    for extra in (dict(steps=8), dict(steps=8, regeneration_mode="planner_final_img2img", img2img_start_sigma=0.6,
                                      stage_megapixels="0.02"),
                  dict(steps=8, regeneration_mode="spectral_progressive", progressive_transition_sigmas="0.8, 0.6",
                       stage_megapixels="0.02")):
        base_out, _ = run(sampler_name="sa_solver", **extra)
        off, _ = run(sampler_name="sa_solver", restart_noise="independent", **extra)
        assert same(base_out, off), extra

    # 10. Native reference control: the restart stage equals a stock native
    #     ComfyUI CFGGuider call on the identical start latent, noise, sigmas,
    #     solver options and stochastic increments.
    for name, extra in (("sa_solver", {}), ("sa_solver", stochastic), ("sa_solver_pece", stochastic), ("euler", {}),
                        ("er_sde", {})):
        _, rec = run(restart_noise="independent", **{**ladder, "sampler_name": name, **extra})
        entry = rec["samples"][-1]
        options = dict(entry["options"])
        native = comfy.samplers.CFGGuider(model)
        native.set_conds(positive, negative)
        native.set_cfg(rec["guiders"][-1])
        sampler = (comfy.samplers.ksampler(name, options) if options
                   else comfy.samplers.sampler_object(name))
        with torch.inference_mode():
            out = native.sample(entry["noise"], entry["latent"], sampler, entry["sigmas"], seed=entry["seed"])
        assert torch.equal(out, entry["out"]), (name, extra, float((out - entry["out"]).abs().max()))
    summary["native_reference_control"] = ("bitwise for sa_solver (deterministic, stochastic), sa_solver_pece "
                                           "(stochastic), euler, er_sde")

    # 10b. Saved diagnostics: per-evaluation states and predictions (PECE
    #      corrections included), unchanged results, and the restart noise is
    #      recoverable from the saved enlarged source and initialized state.
    import tempfile
    import folder_paths
    import safetensors.torch
    plain, _ = run(restart_noise="independent", **ladder)
    previous_output = folder_paths.get_output_directory()
    with tempfile.TemporaryDirectory() as output_dir:
        folder_paths.set_output_directory(output_dir)
        try:
            diagnosed, diagnosed_rec = run(restart_noise="independent", handoff_diagnostics="log_and_save_latents",
                                           **ladder)
        finally:
            folder_paths.set_output_directory(previous_output)
        files = {p.name[:-len(".latent")]: p for p in Path(output_dir).rglob("*.latent")}
        load = lambda name: safetensors.torch.load_file(str(files[name]))["latent_tensor"]
        evaluations = sorted(name for name in files if "_eval" in name)
        sig8 = runtime.calculate_sigmas(model, "simple", 8, 1.0).tolist()
        release8 = next(i for i, v in enumerate(sig8) if v <= 0.6)
        stage0 = [n for n in evaluations if n.startswith("stage0_")]
        assert any(f"locked_predictor_sigma{sig8[release8 - 1]:.6f}" in n for n in stage0), stage0
        assert any(f"locked_correction_sigma{sig8[release8 - 1]:.6f}" in n for n in stage0), stage0
        assert any(f"_predictor_sigma{sig8[release8]:.6f}_input" in n and "locked" not in n for n in stage0), stage0
        assert any(f"_correction_sigma{sig8[release8]:.6f}_input" in n and "locked" not in n for n in stage0), stage0
        stage1 = [n for n in evaluations if n.startswith("stage1_") and n.endswith("_prediction")]
        assert len(stage1) == 3, stage1  # fresh 2-step PECE restart: 2 predictions + 1 correction
        # The released predictor input at the release sigma is the saved release state.
        release_input = [n for n in stage0 if f"_predictor_sigma{sig8[release8]:.6f}_input" in n][0]
        assert torch.allclose(load(release_input), load(f"stage0_step{release8:03d}_state"), atol=1e-6)
        # Restart noise from the saved enlarged source and initialized state.
        inner_model = model.model
        source_in = inner_model.process_latent_in(load("stage1_source_resized"))
        state_in = inner_model.process_latent_in(load("stage1_step000_state"))
        sigma0 = float(diagnosed_rec["samples"][-1]["sigmas"][0])
        noise_scale = float(getattr(model.get_model_object("model_sampling"), "noise_scale", 1.0))
        recovered = (state_in - (1.0 - sigma0) * source_in) / (sigma0 * noise_scale)
        restart_noise_tensor = diagnosed_rec["noise"][1]["noise"].float()
        assert torch.allclose(recovered, restart_noise_tensor.reshape(recovered.shape), atol=1e-4), float(
            (recovered - restart_noise_tensor.reshape(recovered.shape)).abs().max())
    assert same(plain, diagnosed)
    summary["diagnostic_evaluations"] = evaluations

    # 11. Spectrum and NAG with independent restarts.
    if spectrum is not None:
        selected = spectrum.apply().apply(model, preset="turbo")[0]
        reports = []
        token = spectrum.reports.set(reports)
        try:
            run(selected, steps=12, composition_lock_sigma=0.9, stage_megapixels="0.02", sampler_name="sa_solver_pece",
                final_sampler_name="sa_solver", restart_noise="independent", restart_stage_steps=8, nag_enabled=True)
        finally:
            spectrum.reports.reset(token)
        assert [r["stage"] for r in reports] == ["planner", "highres", "highres"], reports
        assert all(r["fallback"] is None for r in reports), reports
        # The independent-noise final restart stage itself forecasts.
        assert reports[-1]["forecast"] > 0 and not reports[-1]["native_only"], reports[-1]
        summary["spectrum_nag"] = [{k: r[k] for k in ("stage", "actual", "forecast")} for r in reports]
    # 12. Programmatic add_noise=False: no forward noise in either mode; the
    #     independent mode still gives restart stages their own increment
    #     stream, and the log says so.
    import logging
    original_run = nodes_module.run_scale_locked_ksampler

    def without_noise(**kwargs):
        return original_run(**{**kwargs, "add_noise": False})
    lines = []

    class Capture(logging.Handler):
        def emit(self, record):
            lines.append(record.getMessage())
    handler = Capture(logging.INFO)
    runtime_logger = logging.getLogger(runtime.__name__)
    level = runtime_logger.level
    runtime_logger.addHandler(handler)
    runtime_logger.setLevel(logging.INFO)
    nodes_module.run_scale_locked_ksampler = without_noise
    try:
        silent_independent, silent_rec = run(restart_noise="independent", **multi)
        silent_coupled, silent_coupled_rec = run(restart_noise="coupled", **multi)
    finally:
        nodes_module.run_scale_locked_ksampler = original_run
        runtime_logger.removeHandler(handler)
        runtime_logger.setLevel(level)
    for rec in (silent_rec, silent_coupled_rec):
        assert all(int(torch.count_nonzero(entry["noise"])) == 0 for entry in rec["noise"]), "noise added"
    silent_seeds = {entry["stage"]: entry["seed"] for entry in silent_rec["increments"]}
    assert silent_seeds.get(1) == runtime._img2img_sde_seed(42, 1), silent_seeds
    assert {entry["seed"] for entry in silent_coupled_rec["increments"]} == {42}
    assert any("no forward noise (noise disabled for this run); stochastic increments independent" in line
               for line in lines), [line for line in lines if "restart stage" in line]
    assert not same(silent_independent, silent_coupled)  # increments differ
    del nodes_module
    print(json.dumps({"case": "restart_noise", "summary": summary}, default=str))
    print("krea2 restart noise smoke: ok")


if __name__ == "__main__":
    main()
