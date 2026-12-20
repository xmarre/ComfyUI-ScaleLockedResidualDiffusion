"""Compare complete first-stage model requests with an independent native CFGGuider call."""
import argparse
from pathlib import Path
import sys
from itertools import product
from unittest.mock import patch

import smoke_krea2_nag as harness


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy-root", type=Path, required=True)
    parser.add_argument("--spectrum-root", type=Path)
    torch, comfy, base, model, package, name, _ = harness.setup(parser.parse_args())
    rt = sys.modules[name + ".slrd_runtime"]
    node = package.NODE_CLASS_MAPPINGS["Krea2TurboFlowAlignedRegenerate"]()
    positive = [[torch.randn(1, 3, 32), {}]]
    negative = [[torch.zeros(1, 3, 32), {}]]
    seed = 421844967928815
    fresh = "completed_planner_independent_noise"
    coupled = "completed_planner_coupled_noise"
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        latent = torch.zeros(3, 16, 8, 8, dtype=dtype)
        rng = torch.get_rng_state()
        noise = rt.prepare_noise(latent, seed, [2, 0, 2])
        assert torch.equal(torch.get_rng_state(), rng)
        with torch.random.fork_rng():
            assert torch.equal(noise, comfy.sample.prepare_noise(latent, seed, [2, 0, 2]))

    def observe(guider, trace, interrupt=False):
        predict = guider.predict_noise

        def record(x, timestep, *a, **kw):
            if interrupt and len(trace) == 1:
                raise InterruptedError("second evaluation")
            state = x.clone()
            out = predict(x, timestep, *a, **kw)
            trace.append((state, timestep.clone(), out.clone()))
            return out
        guider.predict_noise = record

    @torch.inference_mode()
    def check(solver, order=3, source=fresh, steps=5, batch=1, interrupt=False, run_seed=seed,
              kind="ER-SDE", eta=1., amplitude=1., **extra):
        passes, trace, draws, callbacks = [], [], [], []
        factory = rt.create_cfg_guider

        def create(*a, **k):
            guider = factory(*a, **k)
            sample = guider.sample
            intermediate = k.get("nag_stage") == "intermediate"
            if intermediate:
                observe(guider, trace, interrupt)

            def capture(noise, latent_image, sampler, sigmas, **kw):
                opts = sampler.extra_options
                inc = opts.get("noise_sampler")
                if intermediate:
                    if inc:
                        def draw(s, t):
                            z = inc(s, t)
                            draws.append((float(s), float(t), z.clone()))
                            return z
                        opts["noise_sampler"] = draw
                    cb = kw["callback"]

                    def callback(i, denoised, x, total):
                        callbacks.append((i, total))
                        if cb:
                            cb(i, denoised, x, total)
                    kw["callback"] = callback
                out = sample(noise, latent_image, sampler, sigmas, **kw)
                passes.append((noise, latent_image, sigmas, kw["seed"], out, inc))
                return out
            guider.sample = capture
            return guider

        with patch.object(rt, "create_cfg_guider", create), patch.object(
                rt, "flow_euler_locked_clean_state", side_effect=AssertionError("unexpected reconstruction")):
            node.sample(model, positive, negative, {"samples": torch.zeros(batch, 4, 24, 28)},
                        run_seed, .01, 0., 0., steps=14, composition_lock_sigma=.60,
                        stage_megapixels="0.02", sampler_name="er_sde", highres_sampler_name=solver,
                        er_sde_max_stage=order, er_sde_solver_type=kind, er_sde_eta=eta,
                        sa_sde_end_percent=.95, er_sde_s_noise=amplitude, first_stage_source=source,
                        first_stage_steps=steps, restart_noise="independent", **extra)
        planner, stage, final = passes
        noise, clean, grid, detail_seed, result, inc = stage
        release = rt.full_lock_prefix_length(planner[2].tolist(), .60)
        if not steps:
            assert torch.equal(grid, planner[2][release:]) and len(grid) == 5
        else:
            assert len(grid) == steps + 1 and grid[0] == extra.get("first_stage_start_sigma", planner[2][release])
        n = len(grid) - 1
        assert callbacks == [(i, n) for i in range(n)]
        assert len(trace) == (2*n-1 if solver == "sa_solver_pece" else n), (solver, len(trace))
        target = rt.resize_4d_tensor(planner[4].float(), clean.shape[-2:])
        torch.testing.assert_close(clean, target, atol=2e-6, rtol=2e-6)
        start = (1-grid[0])*base.process_latent_in(clean) + grid[0]*noise
        torch.testing.assert_close(trace[0][0], start)
        if inc:
            assert inc.start_step == release and inc.stage_index == 0
            assert inc.seed == (rt._img2img_sde_seed(run_seed, 0) if source == fresh else run_seed)
            assert inc is not planner[5] and inc is not final[5]
            assert final[5].seed == rt._img2img_sde_seed(run_seed, 1)
        options = {}
        if solver == "er_sde":
            options = rt.krea2_er_sde_options(kind, order, eta, amplitude)
            assert len(draws) == (n-1 if options["s_noise"] else 0)
            if draws:
                s, t = grid[:2]
                u, v = s/(1-s), t/(1-t)
                phi = options["noise_scaler"]
                ratio = phi(v)/phi(u)
                expected = (1-t)*(ratio*start/(1-s) + (1-ratio)*trace[0][2]
                                  + amplitude*(v**2-u**2*ratio**2).sqrt()*draws[0][2])
                torch.testing.assert_close(trace[1][0], expected, atol=3e-6, rtol=3e-6)
        elif solver in rt.SA_SOLVER_NAMES:
            options = rt.krea2_sa_solver_options(model, sde_end_percent=.95)
            if steps == 5:
                assert len(draws) == 4
        stream = iter(draws)

        def replay(s, t):
            a, b, z = next(stream)
            assert (float(s), float(t)) == (a, b)
            return z.clone()

        if inc:
            options["noise_sampler"] = replay
        direct = comfy.samplers.CFGGuider(model)
        direct.set_conds(positive, negative)
        direct.set_cfg(1.)
        reference = []
        observe(direct, reference)
        native = comfy.samplers.ksampler(solver, options)
        out = direct.sample(noise, clean, native, grid, disable_pbar=True, seed=detail_seed)
        assert next(stream, None) is None
        for actual, expected in zip(trace, reference, strict=True):
            for x, y in zip(actual, expected):
                torch.testing.assert_close(x, y, rtol=0, atol=0)
        torch.testing.assert_close(result, out, rtol=0, atol=0)
        return result, noise, planner[4], final[4]

    @torch.inference_mode()
    def check_completed_source(planner):
        # CFGGuider.inner_sample skips process_latent_in for exact zero. Use
        # the native 5-D Wan21 layout to exercise that guard directly.
        hw = (8, 8)
        stage = torch.zeros(1, 16, 1, *hw, dtype=torch.float16)
        source = rt._completed_planner_first_source(
            None, None, planner, hw, 1.0, model, torch.float16, 0.5, fresh,
            method="interpolate", stage_samples=stage)
        target = rt.resize_4d_tensor(planner.float(), hw).to(dtype=torch.float16)
        assert torch.equal(source, target)
        noise = rt.prepare_noise(stage, seed, [0])
        grid = torch.tensor([0.5, 0.0])

        def native(latent):
            guider = comfy.samplers.CFGGuider(model)
            guider.set_conds(positive, negative)
            guider.set_cfg(1.)
            trace = []
            observe(guider, trace)
            sampler = comfy.samplers.ksampler(
                "er_sde", rt.krea2_er_sde_options("ODE", 1, 1., 1.))
            out = guider.sample(noise, latent, sampler, grid, disable_pbar=True, seed=seed)
            return trace, out

        expected = native(target)
        actual = native(source)
        assert len(actual[0]) == len(expected[0]) == 1
        for actual_step, expected_step in zip(actual[0], expected[0], strict=True):
            for a, e in zip(actual_step, expected_step, strict=True):
                torch.testing.assert_close(a, e, rtol=0, atol=0)
        torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)

    check_completed_source(torch.zeros(1, 16, 1, 4, 4))
    check_completed_source(torch.randn(1, 16, 1, 4, 4, generator=torch.Generator().manual_seed(37)))

    # Both grids must exercise history, including stochastic coupled restarts.
    cases = 0
    for solver, source, steps, batch in product(rt.KREA2_SAMPLERS, (fresh, coupled), (0, 5), (1, 2)):
        check(solver, source=source, steps=steps, batch=batch)
        cases += 1
    print(f"{cases} solver/source/grid/batch cases matched native ComfyUI")
    for solver in rt.KREA2_SAMPLERS:
        check(solver, source=coupled, steps=1)
    # Exercise complete runs under unrelated ambient streams. Compare the
    # planner, first solve, forward field and downstream output, bit for bit.
    for solver in ("er_sde", "sa_solver_pece", "euler"):
        runs = []
        with torch.random.fork_rng(devices=[]):
            for ambient in (23, 971):
                torch.random.default_generator.manual_seed(ambient)
                before = torch.get_rng_state()
                runs.append(check(solver, 1, steps=0))
                assert torch.equal(before, torch.get_rng_state()), solver
        assert all(torch.equal(a, b) for a, b in zip(*runs, strict=True)), solver
    first, z, *_ = check("er_sde", 1, steps=0, batch=2)
    try:
        check("er_sde", 1, steps=0, batch=2, interrupt=True)
    except InterruptedError:
        pass
    else:
        raise AssertionError("interruption missed")
    assert torch.equal(first, check("er_sde", 1, steps=0, batch=2)[0])
    assert not torch.equal(z, check("er_sde", 1, steps=0, batch=2, run_seed=seed+1)[1])
    results = [check("er_sde", i, first_stage_start_sigma=.72)[0] for i in (1, 2, 3)]
    assert not torch.equal(results[0], results[1]) and not torch.equal(results[1], results[2])
    check("er_sde", source=coupled, steps=0, kind="Reverse-time SDE", amplitude=.7)
    assert torch.equal(check("er_sde", eta=0.)[0], check("er_sde", kind="ODE")[0])
    check("er_sde", amplitude=0.)
    check("er_sde", handoff_diagnostics="log")
    check("sa_solver_pece", handoff_diagnostics="log")
    print("Native first-stage equivalence passed")


if __name__ == "__main__":
    main()
