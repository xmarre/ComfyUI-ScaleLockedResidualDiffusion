"""SA-Solver handoff numerics against the native ComfyUI implementation (CPU).

Diagnostic evidence, not a quality test:

1. Stochastic Adams coefficients and effective orders of the native solver
   on a Krea 2 schedule, including end-of-schedule order reduction.
2. First updates of a fresh restart: deterministic SA-Solver equals the flow
   Euler update; native ER-SDE (default and s_noise=0) coefficients.
3. A line-for-line replica of native ``sample_sa_solver`` is checked bitwise
   against the native function, then used only here to evaluate a history
   boundary at the composition-lock release (Experiment B): the exact
   predictor state is accepted, older predictions are discarded and the
   correction spanning the previous interval is skipped. The release state
   itself is unchanged by construction and checked.
4. A displaced-contour fixture (Experiment E): planner-derived predictions
   with a boundary at one position and native predictions with the boundary
   displaced. Reports how much of each boundary the integrated state and the
   output retain, with and without the history boundary.
5. Planner anchor audit: locked predictor and PECE correction requests
   receive the resized predictor and corrected-state anchors of the matching
   step; released steps receive none.
6. Spatial registration: bilinear anchor/source resizing preserves edge
   positions under non-integral ratios.
"""
import argparse
import copy
import json
from itertools import groupby
import math
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import smoke_krea2_nag as harness  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy-root", type=Path, required=True)
    parser.add_argument("--spectrum-root", type=Path)
    args = parser.parse_args()
    torch, comfy, base, model, package, package_name, spectrum = harness.setup(args)
    from comfy.k_diffusion import sampling as ks, sa_solver as sas
    runtime = sys.modules[package_name + ".slrd_runtime"]
    ms = model.get_model_object("model_sampling")
    summary = {}
    d64 = torch.float64
    inner = SimpleNamespace(model_patcher=SimpleNamespace(get_model_object=lambda name: ms))
    default_tau = sas.get_tau_interval_func(float(ms.percent_to_sigma(0.2)), float(ms.percent_to_sigma(0.35)), eta=1.0)
    sig7 = runtime.calculate_sigmas(model, "simple", 7, 1.0).to(d64)
    effective7 = ks.offset_first_sigma_for_snr(sig7, ms)
    assert abs(float(effective7[5]) - 0.558266342) < 1e-8 and abs(float(effective7[0]) - 0.999968334) < 1e-8

    class Scripted:
        """Native-sampler model callable with a scripted denoiser."""
        inner_model = inner

        def __init__(self, fn):
            self.fn, self.calls = fn, []

        def __call__(self, x, sigma, **kwargs):
            step = len(self.calls)
            self.calls.append((float(sigma.flatten()[0]), x.clone()))
            return self.fn(x, float(sigma.flatten()[0]), step)

    # 1. Coefficients and effective orders.
    original = sas.compute_stochastic_adams_b_coeffs
    table = {}
    for p, c in ((3, 4), (1, 4), (1, 0), (3, 0), (1, 1)):
        log = []

        def recording(sigma_next, curr_lambdas, lambda_s, lambda_t, tau_t, simple_order_2=False,
                      is_corrector_step=False):
            b = original(sigma_next, curr_lambdas, lambda_s, lambda_t, tau_t, simple_order_2, is_corrector_step)
            log.append(("C" if is_corrector_step else "P", round(float(sigma_next), 9), len(curr_lambdas),
                        [round(float(v), 9) for v in b]))
            return b

        sas.compute_stochastic_adams_b_coeffs = recording
        try:
            ks.sample_sa_solver(Scripted(lambda x, s, i: torch.zeros_like(x)), torch.zeros(1, 1, 1, 2, dtype=d64),
                                sig7, extra_args={"seed": 0}, disable=True, tau_func=default_tau,
                                predictor_order=p, corrector_order=c,
                                noise_sampler=lambda a, b: torch.zeros(1, 1, 1, 2, dtype=d64))
        finally:
            sas.compute_stochastic_adams_b_coeffs = original
        table[f"{p}/{c}"] = log
    release_p = [e for e in table["3/4"] if e[0] == "P" and e[1] == 0.558266342]
    release_c = [e for e in table["3/4"] if e[0] == "C" and e[1] == 0.558266342]
    assert release_p[0][3] == [-0.124183947, 0.330254886], release_p
    assert release_c[0][3] == [0.092316174, 0.113754766], release_c
    state_factor = float(effective7[5] / effective7[4])
    assert abs(state_factor - 0.793929061) < 1e-8
    summary["release_coefficients_3_4"] = {"state": state_factor, "predictor": release_p[0][3],
                                           "corrector": release_c[0][3]}
    summary["effective_orders"] = {k: [(e[0], e[1], e[2]) for e in v] for k, v in table.items()}

    # 2. First restart updates from 0.346275 to 0.180792.
    restart = torch.tensor([0.346275, 0.180792, 0.0], dtype=d64)

    def first_update(fn, **kwargs):
        def coefficient(x0, d, n):
            out = {}

            def cb(info):
                if info["i"] == 1:
                    out["x"] = float(info["x"].flatten()[0])
            fn(Scripted(lambda x, s, i: torch.full_like(x, d)), torch.full((1, 1, 1, 1), x0, dtype=d64), restart,
               extra_args={"seed": 0}, callback=cb, disable=True,
               noise_sampler=lambda a, b: torch.full((1, 1, 1, 1), n, dtype=d64), **kwargs)
            return out["x"]
        return [round(coefficient(1, 0, 0), 9), round(coefficient(0, 1, 0), 9), round(coefficient(0, 0, 1), 9)]

    sa_first = first_update(ks.sample_sa_solver, tau_func=lambda s: 0.0)
    er_first = first_update(ks.sample_er_sde)
    er_ode = first_update(ks.sample_er_sde, s_noise=0.0)
    euler = [round(0.180792 / 0.346275, 9), round(1 - 0.180792 / 0.346275, 9), 0.0]
    assert sa_first == euler, (sa_first, euler)
    assert er_first == [0.505227567, 0.488928109, 0.045596689], er_first
    assert er_ode[:2] == er_first[:2] and er_ode[2] == 0.0
    summary["restart_first_update"] = {"sa_solver": sa_first, "flow_euler": euler, "er_sde": er_first,
                                       "er_sde_s_noise_0": er_ode}

    # 3. Native-loop replica, bitwise against native, plus a history boundary.
    def sa_replica(model_fn, x, sigmas, *, tau_func, predictor_order, corrector_order, use_pece, noise_sampler,
                   history_boundary=None, trace=None):
        """Copy of native sample_sa_solver (pinned ComfyUI). ``history_boundary``
        (diagnostic only): at that step index accept the predictor state,
        discard older predictions and skip the correction spanning the
        previous interval."""
        s_noise = 1.0 * getattr(ms, "noise_scale", 1.0)
        sigmas = ks.offset_first_sigma_for_snr(sigmas, ms)
        lambdas = ks.sigma_to_half_log_snr(sigmas, model_sampling=ms)
        max_used_order = max(predictor_order, corrector_order)
        x_pred = x
        h = 0.0
        tau_t = 0.0
        noise = 0.0
        pred_list = []
        lower_order_to_end = sigmas[-1].item() == 0
        s_in = x.new_ones([x.shape[0]])
        for i in range(len(sigmas) - 1):
            denoised = model_fn(x_pred, sigmas[i] * s_in)
            if trace is not None:
                trace.append(("eval", i, x_pred.clone(), denoised.clone()))
            boundary = history_boundary is not None and i == history_boundary
            if boundary:
                pred_list = []
            pred_list.append(denoised)
            pred_list = pred_list[-max_used_order:]
            predictor_order_used = min(predictor_order, len(pred_list))
            if i == 0 or (sigmas[i + 1] == 0 and not use_pece) or boundary:
                corrector_order_used = 0
            else:
                corrector_order_used = min(corrector_order, len(pred_list))
            if lower_order_to_end:
                predictor_order_used = min(predictor_order_used, len(sigmas) - 2 - i)
                corrector_order_used = min(corrector_order_used, len(sigmas) - 1 - i)
            if corrector_order_used == 0:
                x = x_pred
            else:
                curr_lambdas = lambdas[i - corrector_order_used + 1:i + 1]
                b_coeffs = sas.compute_stochastic_adams_b_coeffs(
                    sigmas[i], curr_lambdas, lambdas[i - 1], lambdas[i], tau_t, False, is_corrector_step=True)
                pred_mat = torch.stack(pred_list[-corrector_order_used:], dim=1)
                corr_res = torch.tensordot(pred_mat, b_coeffs, dims=([1], [0]))
                x = sigmas[i] / sigmas[i - 1] * (-(tau_t ** 2) * h).exp() * x + corr_res
                if tau_t > 0 and s_noise > 0:
                    x = x + noise
                if use_pece:
                    denoised = model_fn(x, sigmas[i] * s_in)
                    pred_list[-1] = denoised
                    if trace is not None:
                        trace.append(("correct", i, x.clone(), denoised.clone()))
            if trace is not None:
                trace.append(("state", i, x.clone(), None))
            if sigmas[i + 1] == 0:
                x_pred = denoised
            else:
                tau_t = tau_func(sigmas[i + 1])
                curr_lambdas = lambdas[i - predictor_order_used + 1:i + 1]
                b_coeffs = sas.compute_stochastic_adams_b_coeffs(
                    sigmas[i + 1], curr_lambdas, lambdas[i], lambdas[i + 1], tau_t, False, is_corrector_step=False)
                pred_mat = torch.stack(pred_list[-predictor_order_used:], dim=1)
                pred_res = torch.tensordot(pred_mat, b_coeffs, dims=([1], [0]))
                h = lambdas[i + 1] - lambdas[i]
                x_pred = sigmas[i + 1] / sigmas[i] * (-(tau_t ** 2) * h).exp() * x + pred_res
                if tau_t > 0 and s_noise > 0:
                    noise = noise_sampler(sigmas[i], sigmas[i + 1]) * sigmas[i + 1] * (
                        -2 * tau_t ** 2 * h).expm1().neg().sqrt() * s_noise
                    x_pred = x_pred + noise
        return x_pred

    gen = torch.Generator().manual_seed(5)
    targets = torch.randn(8, 1, 2, 3, 5, generator=gen, dtype=d64)
    increments = torch.randn(8, 1, 2, 3, 5, generator=gen, dtype=d64)

    def denoiser(x, sigma, step):
        return targets[min(step, 7)] + 0.3 * torch.tanh(x)

    def stream():
        counter = iter(range(100))
        return lambda a, b: increments[next(counter)]

    x_init = torch.randn(1, 2, 3, 5, generator=gen, dtype=d64)
    for p, c, pece in ((3, 4, False), (1, 4, False), (1, 0, False), (3, 4, True), (1, 4, True)):
        native_model = Scripted(denoiser)
        native = ks.sample_sa_solver(native_model, x_init.clone(), sig7, extra_args={"seed": 0}, disable=True,
                                     tau_func=default_tau, predictor_order=p, corrector_order=c, use_pece=pece,
                                     noise_sampler=stream())
        counter = [0]

        def replica_model(x, sigma, _c=counter):
            step = _c[0]
            _c[0] += 1
            return denoiser(x, float(sigma.flatten()[0]), step)
        replica = sa_replica(replica_model, x_init.clone(), sig7, tau_func=default_tau, predictor_order=p,
                             corrector_order=c, use_pece=pece, noise_sampler=stream())
        assert torch.equal(native, replica), (p, c, pece, float((native - replica).abs().max()))
    summary["replica"] = "bitwise equal to native sample_sa_solver for 3/4, 1/4, 1/0 and PECE 3/4, 1/4"

    # 4. Displaced-contour fixture (Experiment E). 1-D boundaries on a 2-D
    #    latent row: planner-derived predictions (locked steps) put the
    #    boundary at p0; native predictions (released steps) at p1 = p0 + 6.
    #    The deterministic fixture starts from zero noise, so every state is a
    #    pure combination of predictions. A native denoiser that retains a
    #    fraction ``w`` of the state's clean estimate stands in for a trained
    #    model's dependence on its input; w=0 re-decides completely.
    # Edges centered between samples, so each boundary's finite difference
    # peaks at one index; 6 samples apart, their tails do not overlap.
    width, p0, shift = 64, 30.5, 6.0
    grid = torch.arange(width, dtype=d64)

    def edge(position):
        return torch.sigmoid((grid - position) / 0.4).view(1, 1, 1, width)

    planner_pred, native_pred = edge(p0), edge(p0 + shift)
    release = 5

    def boundary_strength(field):
        derivative = (field[..., 1:] - field[..., :-1]).flatten()
        return float(derivative[int(p0)].abs()), float(derivative[int(p0 + shift)].abs())

    fixture = {}
    for p, c, pece in ((3, 4, False), (1, 4, False), (1, 0, False), (3, 4, True)):
        for w in (0.0, 0.5):
            for boundary in (None, release):
                trace = []
                calls = [0]

                def fixture_model(x, sigma, _calls=calls, _w=w):
                    _calls[0] += 1
                    s = float(sigma.flatten()[0])
                    if s > 0.6:
                        return planner_pred.clone()
                    clean = x / (1.0 - s)
                    return _w * clean + (1.0 - _w) * native_pred
                out = sa_replica(fixture_model, torch.zeros(1, 1, 1, width, dtype=d64), sig7, tau_func=default_tau,
                                 predictor_order=p, corrector_order=c, use_pece=pece,
                                 noise_sampler=lambda a, b: torch.zeros(1, 1, 1, width, dtype=d64),
                                 history_boundary=boundary, trace=trace)
                release_eval = [t for t in trace if t[0] == "eval" and t[1] == release][0]
                after_release = [t for t in trace if t[0] == "state" and t[1] == release][0]
                key = f"{p}/{c}{' pece' if pece else ''} w={w} {'boundary' if boundary is not None else 'continuous'}"
                state_p0, state_p1 = boundary_strength(after_release[2])
                out_p0, out_p1 = boundary_strength(out)
                fixture[key] = {
                    "release_predictor_state": [round(v, 6) for v in boundary_strength(release_eval[2])],
                    "state_after_release_step": [round(state_p0, 6), round(state_p1, 6)],
                    "output": [round(out_p0, 6), round(out_p1, 6)],
                    "output_secondary_ratio": round(out_p0 / max(out_p1, 1e-12), 6),
                }
                fixture.setdefault("_release_states", {}).setdefault(f"{p}/{c}{pece}", []).append(release_eval[2])
    # The history boundary never changes the predictor state that reaches the release.
    for states in fixture.pop("_release_states").values():
        assert all(torch.equal(states[0], s) for s in states), "history boundary changed the release state"
    # The release state holds only the planner boundary; with a native
    # denoiser that keeps part of its input, the output keeps both boundaries.
    for key, row in fixture.items():
        assert row["release_predictor_state"][1] < 0.2 * row["release_predictor_state"][0], (key, row)
        if "w=0.5" in key:
            assert row["output"][0] > 0.05 * row["output"][1], (key, row)
        if "w=0.0" in key and "pece" not in key:
            assert row["output_secondary_ratio"] < 1e-4, (key, row)  # only the sigmoid tail
    summary["displaced_contour_fixture"] = fixture

    # 4b. ER-SDE: replica of native sample_er_sde (bitwise-checked), with the
    #     same diagnostic history boundary: at that step the stage count
    #     restarts at 1 and the stored prediction and divided difference from
    #     before the boundary are discarded. The state is untouched.
    def er_replica(model_fn, x, sigmas, *, max_stage, s_noise, noise_sampler, history_boundary=None, trace=None):
        s_noise = s_noise * getattr(ms, "noise_scale", 1.0)
        s_in = x.new_ones([x.shape[0]])
        noise_scaler = lambda v: v * ((v ** 0.3).exp() + 10.0)
        num_integration_points = 200.0
        point_indice = torch.arange(0, num_integration_points, dtype=torch.float32, device=x.device)
        sigmas = ks.offset_first_sigma_for_snr(sigmas, ms)
        half_log_snrs = ks.sigma_to_half_log_snr(sigmas, ms)
        er_lambdas = half_log_snrs.neg().exp()
        old_denoised = None
        old_denoised_d = None
        start = 0
        for i in range(len(sigmas) - 1):
            denoised = model_fn(x, sigmas[i] * s_in)
            if trace is not None:
                trace.append(("eval", i, x.clone(), denoised.clone()))
            if history_boundary is not None and i == history_boundary:
                start, old_denoised, old_denoised_d = i, None, None
            stage_used = min(max_stage, i - start + 1)
            if sigmas[i + 1] == 0:
                x = denoised
            else:
                er_lambda_s, er_lambda_t = er_lambdas[i], er_lambdas[i + 1]
                alpha_s = sigmas[i] / er_lambda_s
                alpha_t = sigmas[i + 1] / er_lambda_t
                r_alpha = alpha_t / alpha_s
                r = noise_scaler(er_lambda_t) / noise_scaler(er_lambda_s)
                x = r_alpha * r * x + alpha_t * (1 - r) * denoised
                if stage_used >= 2:
                    dt = er_lambda_t - er_lambda_s
                    lambda_step_size = -dt / num_integration_points
                    lambda_pos = er_lambda_t + point_indice * lambda_step_size
                    scaled_pos = noise_scaler(lambda_pos)
                    s = torch.sum(1 / scaled_pos) * lambda_step_size
                    denoised_d = (denoised - old_denoised) / (er_lambda_s - er_lambdas[i - 1])
                    x = x + alpha_t * (dt + s * noise_scaler(er_lambda_t)) * denoised_d
                    if stage_used >= 3:
                        s_u = torch.sum((lambda_pos - er_lambda_s) / scaled_pos) * lambda_step_size
                        denoised_u = (denoised_d - old_denoised_d) / ((er_lambda_s - er_lambdas[i - 2]) / 2)
                        x = x + alpha_t * ((dt ** 2) / 2 + s_u * noise_scaler(er_lambda_t)) * denoised_u
                    old_denoised_d = denoised_d
                if s_noise > 0:
                    x = x + alpha_t * noise_sampler(sigmas[i], sigmas[i + 1]) * s_noise * (
                        er_lambda_t ** 2 - er_lambda_s ** 2 * r ** 2).sqrt().nan_to_num(nan=0.0)
            if trace is not None:
                trace.append(("state", i, x.clone(), None))
            old_denoised = denoised
        return x

    for max_stage, s_noise in ((3, 1.0), (2, 1.0), (1, 1.0), (3, 0.0)):
        native = ks.sample_er_sde(Scripted(denoiser), x_init.clone(), sig7, extra_args={"seed": 0}, disable=True,
                                  max_stage=max_stage, s_noise=s_noise, noise_sampler=stream())
        counter = [0]

        def replica_model(x, sigma, _c=counter):
            step = _c[0]
            _c[0] += 1
            return denoiser(x, float(sigma.flatten()[0]), step)
        replica = er_replica(replica_model, x_init.clone(), sig7, max_stage=max_stage, s_noise=s_noise,
                             noise_sampler=stream())
        assert torch.equal(native, replica), (max_stage, s_noise, float((native - replica).abs().max()))
    er_fixture = {}
    for max_stage in (3, 1):
        for w in (0.0, 0.5):
            for boundary in (None, release):
                trace = []

                def fixture_model(x, sigma, _w=w):
                    s = float(sigma.flatten()[0])
                    if s > 0.6:
                        return planner_pred.clone()
                    return _w * (x / (1.0 - s)) + (1.0 - _w) * native_pred
                out = er_replica(fixture_model, torch.zeros(1, 1, 1, width, dtype=d64), sig7, max_stage=max_stage,
                                 s_noise=0.0, noise_sampler=None, history_boundary=boundary, trace=trace)
                release_eval = [t for t in trace if t[0] == "eval" and t[1] == release][0]
                after = [t for t in trace if t[0] == "state" and t[1] == release][0]
                out_p0, out_p1 = boundary_strength(out)
                er_fixture[f"er_sde max_stage={max_stage} w={w} "
                           f"{'boundary' if boundary is not None else 'continuous'}"] = {
                    "release_state": [round(v, 6) for v in boundary_strength(release_eval[2])],
                    "state_after_release_step": [round(v, 6) for v in boundary_strength(after[2])],
                    "output": [round(out_p0, 6), round(out_p1, 6)],
                    "output_secondary_ratio": round(out_p0 / max(out_p1, 1e-12), 6),
                }
    for key, row in er_fixture.items():
        if "w=0.0" in key:
            assert row["output_secondary_ratio"] < 1e-4, (key, row)
        else:
            assert row["output"][0] > 0.05 * row["output"][1], (key, row)
    summary["replica_er_sde"] = "bitwise equal to native sample_er_sde for max_stage 3/2/1, stochastic and s_noise=0"
    summary["displaced_contour_fixture_er_sde"] = er_fixture

    # 4c. The same release state over the 7-step and 14-step released grids
    #     (identical release sigma), native first-order SA-Solver and
    #     deterministic first-order ER-SDE with its native noise scaler. More
    #     intervals weaken the retained contour; the field disagreement the
    #     fixture assumes is unchanged. A synthetic field, not a trained model.
    sig14 = runtime.calculate_sigmas(model, "simple", 14, 1.0).to(d64)
    released7 = sig7[release:]
    released14 = sig14[int(torch.nonzero(sig14 <= sig7[release] + 1e-9)[0]):]
    assert torch.equal(released14[0], released7[0])
    release_sigma = float(sig7[release])
    fixed_release = (1.0 - release_sigma) * planner_pred  # first-order release state of a constant planner field

    def retaining(x, sigma, step=None):
        s = float(sigma.flatten()[0]) if isinstance(sigma, torch.Tensor) else float(sigma)
        return 0.5 * (x / (1.0 - s)) + 0.5 * native_pred

    grids = {}
    for label, released in (("7", released7), ("14", released14)):
        sa = ks.sample_sa_solver(Scripted(retaining), fixed_release.clone(), released, extra_args={"seed": 0},
                                 disable=True, tau_func=lambda s: 0.0, predictor_order=1, corrector_order=0)
        er = ks.sample_er_sde(Scripted(retaining), fixed_release.clone(), released, extra_args={"seed": 0},
                              disable=True, s_noise=0.0, max_stage=1)
        grids[label] = {}
        for solver, out in (("sa_first_order", sa), ("er_sde_first_order_s_noise_0", er)):
            a0, a1 = boundary_strength(out)
            grids[label][solver] = round(a0 / a1, 6)
    assert abs(grids["7"]["sa_first_order"] - 0.548370) < 2e-5 and abs(grids["14"]["sa_first_order"] - 0.329008) < 2e-5
    assert abs(grids["7"]["er_sde_first_order_s_noise_0"] - 0.536069) < 2e-5
    assert abs(grids["14"]["er_sde_first_order_s_noise_0"] - 0.316597) < 2e-5
    summary["released_grid_comparison"] = {"released_7": [round(float(v), 9) for v in released7],
                                           "released_14": [round(float(v), 9) for v in released14],
                                           "secondary_primary_ratio": grids}

    # 4d. Drifting planner contours: each locked prediction places the
    #     boundary at a different position. First-order integration (no
    #     multistep history) keeps every one of them in the release state,
    #     with weights fixed by the schedule.
    positions = [18.5, 22.5, 26.5, 30.5, 34.5]  # one per locked step 0..4
    peak = float(edge(0.5).flatten()[1] - edge(0.5).flatten()[0])  # finite-difference peak of one unit edge

    def drifting(x, sigma, step=None):
        s = float(sigma)  # Scripted passes the sigma as a float
        index = int(torch.argmin((effective7[:-1] - s).abs()))
        return edge(positions[index]) if index < release else native_pred

    drift = {}
    for solver, run_prefix in (
            ("sa_first_order", lambda m: ks.sample_sa_solver(m, torch.zeros(1, 1, 1, width, dtype=d64),
                                                             sig7[:release + 1], extra_args={"seed": 0}, disable=True,
                                                             tau_func=lambda s: 0.0, predictor_order=1,
                                                             corrector_order=0)),
            ("er_sde_first_order_s_noise_0", lambda m: ks.sample_er_sde(m, torch.zeros(1, 1, 1, width, dtype=d64),
                                                                        sig7[:release + 1], extra_args={"seed": 0},
                                                                        disable=True, s_noise=0.0, max_stage=1))):
        state = run_prefix(Scripted(drifting))
        derivative = (state[..., 1:] - state[..., :-1]).flatten()
        measured = [round(float(derivative[int(p)].abs()) / peak, 6) for p in positions]
        drift[solver] = measured
        assert all(m > 0.01 for m in measured), (solver, measured)
    # For first-order SA (flow Euler) the weight of locked prediction k in the
    # release state is sigma_r * (1/sigma_{k+1} - 1/sigma_k).
    euler_weights = [round(float(effective7[release] * (1 / effective7[k + 1] - 1 / effective7[k])), 6)
                     for k in range(release)]
    assert all(abs(a - b) < 1e-3 for a, b in zip(drift["sa_first_order"], euler_weights)), (drift, euler_weights)
    summary["drifting_planner_contours"] = {"positions": positions, "release_state_weights": drift,
                                            "flow_euler_weights": euler_weights}

    # 5. Planner anchor audit on the real runtime (PECE planner and target).
    node = package.NODE_CLASS_MAPPINGS["Krea2TurboFlowAlignedRegenerate"]()
    g = torch.Generator().manual_seed(23)
    positive = [[torch.randn(1, 3, 32, generator=g), {}]]
    negative = [[torch.randn(1, 5, 32, generator=g), {}]]
    answered = []
    captured = {}
    original_locked = runtime.locked_planner_prediction
    original_planner = runtime._run_lowres_planner

    def recording_locked(guider, x, timestep):
        out = original_locked(guider, x, timestep)
        answered.append((runtime.resolve_scale_lock_step_index(guider, timestep), None if out is None else out.clone()))
        return out

    def recording_planner(**kwargs):
        result = original_planner(**kwargs)
        captured["anchors"] = [a.clone() for a in result[1]]
        captured["corrected"] = [None if a is None else a.clone() for a in (result[4] or [])]
        return result
    runtime.locked_planner_prediction = recording_locked
    runtime._run_lowres_planner = recording_planner
    try:
        with torch.inference_mode():
            node.sample(model, positive, negative, {"samples": torch.zeros(1, 4, 24, 28)}, 42, .01, 0.0, 0.0,
                        sampler_name="sa_solver_pece", steps=8)
    finally:
        runtime.locked_planner_prediction = original_locked
        runtime._run_lowres_planner = original_planner
    seen = {}
    released = []
    for index, value in answered:
        if value is None:
            released.append(index)
            continue
        call = seen[index] = seen.get(index, 0) + 1
        source = captured["anchors"][index] if call == 1 else captured["corrected"][index]
        expected = runtime.resize_4d_tensor(source.to(value.device, torch.float32), tuple(value.shape[-2:]))
        assert torch.allclose(value.float(), expected.float(), atol=1e-6), (index, call)
    sig8 = runtime.calculate_sigmas(model, "simple", 8, 1.0).tolist()
    release8 = next(i for i, v in enumerate(sig8) if v <= 0.6)
    assert sorted(seen) == list(range(release8)), seen
    assert all(seen[i] == (1 if i == 0 else 2) for i in seen), seen  # PECE corrections from step 1
    assert set(released) == set(range(release8, 8)), released
    summary["anchor_audit"] = {"locked_steps": sorted(seen), "calls_per_locked_step": seen,
                               "released_steps": sorted(set(released))}

    # 6. Spatial registration of bilinear resizing under non-integral ratios.
    shifts = {}
    for src, dst in ((176, 318), (318, 572), (12, 16)):
        position = src * 0.37 + 0.5
        field = torch.sigmoid((torch.arange(src, dtype=d64) + 0.5 - position) / 0.8).view(1, 1, 1, src)
        resized = runtime.resize_4d_tensor(field.float(), (1, dst)).double().flatten()
        expected = position * dst / src
        # Sub-pixel edge location: where the resized profile crosses 0.5,
        # in pixel-edge coordinates (pixel k covers [k, k+1)).
        k = int(torch.nonzero(resized >= 0.5)[0])
        crossing = k - 1 + 0.5 + float((0.5 - resized[k - 1]) / (resized[k] - resized[k - 1]))
        shifts[f"{src}->{dst}"] = round(crossing - expected, 4)
        assert abs(crossing - expected) < 0.25, (src, dst, crossing, expected)
    summary["edge_registration_shift_px"] = shifts
    # 7. Solver-consistent release-state decomposition (diagnostics helper).
    #    Every native sampler call of a real run is recorded. Its states x_i
    #    are split with runtime._noise_only_replay into a noise part n_i and
    #    a signal part x_i - n_i; the signal part must equal an independent
    #    prediction-only replay (recorded predictions, zero initial noise,
    #    zero increments, same start latent).
    import inspect
    import logging
    import comfy.samplers as cs
    real_sample = cs.KSAMPLER.sample
    calls_recorded = []

    class Recording:
        def __init__(self, wrapped, predictions, states):
            self._wrapped, self._predictions, self._states = wrapped, predictions, states

        def __call__(self, x, sigma, **kwargs):
            self._states.append((float(sigma.flatten()[0]), x.detach().clone()))
            out = self._wrapped(x, sigma, **kwargs)
            self._predictions.append(out.detach().clone())
            return out

        def __getattr__(self, name):
            return getattr(self._wrapped, name)

    def recording_sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None,
                         disable_pbar=False):
        if isinstance(model_wrap, runtime._NoiseOnlyModel) or getattr(model_wrap, "_replay", False):
            return real_sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image, denoise_mask,
                               disable_pbar)
        entry = {"sampler": self, "sigmas": sigmas.clone(), "noise": noise.clone(),
                 "latent": None if latent_image is None else latent_image.clone(), "seed": extra_args.get("seed"),
                 "options": {k: (copy.deepcopy(v) if k == "noise_sampler" else v)
                             for k, v in self.extra_options.items()},
                 "predictions": [], "states": [], "callback_states": {}}

        def cb(step, x0, x, total):
            entry["callback_states"][int(step)] = x.detach().clone()
            if callback is not None:
                callback(step, x0, x, total)
        out = real_sample(self, Recording(model_wrap, entry["predictions"], entry["states"]), sigmas, extra_args, cb, noise,
                          latent_image, denoise_mask, disable_pbar)
        calls_recorded.append(entry)
        return out

    class PredictionReplay:
        _replay = True

        def __init__(self, predictions, states):
            self.states = states
            self.model_patcher, self.inner_model, self.cfg = model, model.model, 1.0
            self._iter = iter(predictions)

        def __call__(self, x, sigma, **kwargs):
            self.states.append((float(sigma.flatten()[0]), x.detach().clone()))
            return next(self._iter).to(x.dtype)

    def predictors(requests):
        # The real native PECE loop requests the corrected state immediately
        # after its predictor at the same sigma. Keep the first of each group.
        return [next(group)[1] for _, group in groupby(requests, key=lambda request: request[0])]

    decomposition = {}
    cases = (("sa_solver default SDE window", dict(sampler_name="sa_solver")),
             ("sa_solver deterministic (eta 0)", dict(sampler_name="sa_solver", sa_eta=0.0)),
             ("sa_solver stochastic", dict(sampler_name="sa_solver", sa_sde_start_percent=0.0, sa_sde_end_percent=1.0)),
             ("sa_solver_pece stochastic", dict(sampler_name="sa_solver_pece", sa_sde_start_percent=0.0,
                                                sa_sde_end_percent=1.0)),
             ("er_sde", dict(sampler_name="er_sde")),
             ("er_sde ODE", dict(sampler_name="er_sde", er_sde_solver_type="ODE")),
             ("euler ODE reference", dict(sampler_name="euler")),
             *((name, dict(sampler_name=name)) for name in
               ("deis", "dpmpp_2m", "res_multistep", "gradient_estimation", "ipndm", "ipndm_v")))
    for label, extra in cases:
        calls_recorded.clear()
        cs.KSAMPLER.sample = recording_sample
        try:
            with torch.inference_mode():
                node.sample(model, positive, negative, {"samples": torch.zeros(1, 4, 24, 28)}, 42, .01, 0.0, 0.0,
                            steps=8, stage_megapixels="0.02", restart_noise="independent", **extra)
        finally:
            cs.KSAMPLER.sample = real_sample
        worst = legacy_worst = 0.0
        noise_scale = float(getattr(ms, "noise_scale", 1.0))
        for entry in calls_recorded:
            replay_sampler = cs.KSAMPLER(entry["sampler"].sampler_function, extra_options=dict(entry["options"]),
                                         inpaint_options=entry["sampler"].inpaint_options)
            with torch.inference_mode():
                parts = runtime._noise_only_replay(model, replay_sampler, entry["sigmas"], entry["noise"], entry["seed"])
            options = dict(entry["options"])
            if "noise_sampler" in inspect.signature(entry["sampler"].sampler_function).parameters:
                options["noise_sampler"] = lambda a, b, _n=entry["noise"]: torch.zeros_like(_n, dtype=torch.float32)
            signals = []
            with torch.inference_mode():
                cs.KSAMPLER(entry["sampler"].sampler_function, extra_options=options,
                            inpaint_options=entry["sampler"].inpaint_options).sample(
                    PredictionReplay(entry["predictions"], signals), entry["sigmas"],
                    {"model_options": {}, "seed": entry["seed"]}, None,
                    torch.zeros_like(entry["noise"], dtype=torch.float32),
                    latent_image=(torch.zeros_like(entry["noise"], dtype=torch.float32) if entry["latent"] is None
                                  else entry["latent"].float()),
                    denoise_mask=None, disable_pbar=True)
            states = predictors(entry["states"])
            signals = predictors(signals)
            assert len(parts) == len(states) == len(signals), label
            assert all(part.device.type == "cpu" for part in parts.values())
            for step, state in enumerate(states):
                error = float((state.float() - parts[step] - signals[step]).abs().max())
                scale = float(state.float().abs().max())
                worst = max(worst, error / max(scale, 1e-12))
                if step > 0:
                    # Legacy approximation: subtract only sigma * noise_scale * initial noise.
                    sigma_i = float(entry["sigmas"][step])
                    legacy = state.float() - sigma_i * noise_scale * entry["noise"].float()
                    legacy_worst = max(legacy_worst, float((legacy - signals[step]).norm()
                                                           / signals[step].norm().clamp_min(1e-12)))
        assert worst < 1e-5, (label, worst)
        decomposition[label] = {"sampler_calls": len(calls_recorded), "max_relative_error": worst,
                                "legacy_initial_noise_subtraction_relative_error": legacy_worst}
    # The legacy subtraction is exact for the flow-Euler reference and not for
    # the stochastic or ER-SDE updates.
    assert decomposition["euler ODE reference"]["legacy_initial_noise_subtraction_relative_error"] < 1e-4
    assert decomposition["er_sde"]["legacy_initial_noise_subtraction_relative_error"] > 1e-3
    summary["release_state_decomposition"] = decomposition

    # 7b. Diagnostics report the exact decomposition at every step.
    lines = []

    class Capture(logging.Handler):
        def emit(self, record):
            lines.append(record.getMessage())
    handler = Capture(logging.INFO)
    logger = logging.getLogger(runtime.__name__)
    level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        with torch.inference_mode():
            node.sample(model, positive, negative, {"samples": torch.zeros(1, 4, 24, 28)}, 42, .01, 0.0, 0.0,
                        steps=8, stage_megapixels="0.02", sampler_name="er_sde", handoff_diagnostics="log")
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    records = [line for line in lines if line.startswith("Krea 2 handoff diagnostics:")]
    with_signal = [line for line in records if "state_signal_vs_planner_lowband" in line]
    assert records and len(with_signal) == len(records), (len(records), len(with_signal))
    # 8. Matched first-stage handoff experiment (compare_first_handoff).
    import tempfile
    import folder_paths
    import safetensors.torch
    experiment = {}
    previous_output = folder_paths.get_output_directory()
    for label, extra in (("euler", dict(sampler_name="euler")),
                         ("deis", dict(sampler_name="deis")),
                         ("sa_solver_pece", dict(sampler_name="sa_solver_pece")),
                         ("er_sde", dict(sampler_name="er_sde")),
                         ("sa_solver nag", dict(sampler_name="sa_solver", nag_enabled=True, nag_sigma_start=1.0,
                                                nag_sigma_end=0.6))):
        common = dict(steps=8, stage_megapixels="0.02", restart_noise="independent", **extra)
        with torch.inference_mode():
            plain = node.sample(model, positive, negative, {"samples": torch.zeros(1, 4, 24, 28)}, 42, .01, 0.0, 0.0,
                                **common)
        with tempfile.TemporaryDirectory() as output_dir:
            folder_paths.set_output_directory(output_dir)
            captured = {}
            original_experiment = runtime.run_first_handoff_experiment

            def recording_experiment(diagnostics, **kwargs):
                original_experiment(diagnostics, **kwargs)
                captured["results"] = diagnostics.handoff_experiment
                captured["extra_evaluations"] = diagnostics.extra_evaluations
                captured.update(kwargs)
            runtime.run_first_handoff_experiment = recording_experiment
            calls_recorded.clear()
            if label == "deis":
                cs.KSAMPLER.sample = recording_sample
            try:
                with torch.inference_mode():
                    compared = node.sample(model, positive, negative, {"samples": torch.zeros(1, 4, 24, 28)}, 42, .01,
                                           0.0, 0.0, handoff_diagnostics="compare_first_handoff", **common)
            finally:
                folder_paths.set_output_directory(previous_output)
                runtime.run_first_handoff_experiment = original_experiment
                cs.KSAMPLER.sample = real_sample
            files = {p.name[:-len(".latent")]: p for p in Path(output_dir).rglob("*.latent")}
            load = lambda name: safetensors.torch.load_file(str(files[name]))["latent_tensor"]
            # Sampling and outputs are unchanged by the experiment.
            assert all(torch.equal(a["samples"], b["samples"]) for a, b in zip(plain, compared)), label
            results = captured["results"]
            for arm in ("arm_a_trajectory_signal_fresh_history", "arm_b_completed_planner_signal_fresh_history"):
                assert results[arm]["entry_state_max_abs_error"] < 1e-5, (label, results)
            for name in ("stage0_handoff_release_signal_normalized", "stage0_handoff_planner_signal_normalized",
                         "stage0_handoff_arm_a_completed", "stage0_handoff_arm_b_completed",
                         "stage0_handoff_arm_a_first_prediction", "stage0_handoff_arm_b_first_prediction",
                         "stage0_handoff_first_prediction_nag_off"):
                assert name in files, (label, name, sorted(files))
            reference = load("stage0_completed")
            arm_a = load("stage0_handoff_arm_a_completed")
            if label == "euler":
                # Euler starts the stage at the release with no history: arm A
                # repeats the production continuation from the same state.
                assert torch.allclose(arm_a, reference, atol=1e-5), float((arm_a - reference).abs().max())
            costs = captured["extra_evaluations"]
            released_steps = len(results["released_sigmas"]) - 1
            arm_a_cost = costs["arm_a_trajectory_signal_fresh_history"]["denoiser_requests"]
            expected = 2 * released_steps - 1 if label == "sa_solver_pece" else released_steps
            assert arm_a_cost == expected, costs
            assert costs["arm_b_completed_planner_signal_fresh_history"]["denoiser_requests"] == expected, costs
            if label in ("euler", "deis"):
                assert costs["stock_planner"]["denoiser_requests"] == common["steps"]
            if label == "deis":
                first_stage = next(call for call in calls_recorded if tuple(call["noise"].shape[-2:]) == (16, 20))
                release = captured["release_step"]
                state = predictors(first_stage["states"])[release]
                assert torch.equal(state, captured["release_state"])
                # Pinned DEIS gives its callback the original input at every step.
                assert not torch.equal(state, first_stage["callback_states"][release])
                assert torch.allclose(model.model.process_latent_in(load(f"stage0_step{release:03d}_state")), state)
                saved_signal = model.model.process_latent_in(load("stage0_handoff_release_signal_normalized"))
                assert torch.allclose(state - saved_signal * (1.0 - results["release_sigma"]),
                                      captured["noise_part"], atol=1e-6)
                assert results["arm_a_trajectory_signal_fresh_history"]["entry_state_max_abs_error"] == 0.0
                suffix = next(call for call in calls_recorded if call["sampler"].sampler_function.__name__ == "sample_deis"
                              and len(call["sigmas"]) == len(results["released_sigmas"]))
                assert torch.equal(predictors(suffix["states"])[0], state)
            if "nag" in label:
                assert "stage0_handoff_first_prediction_nag_on" in files
                assert results["first_prediction_nag_on_vs_off"] > 0.0, results
            # Effective flow files match their own input/prediction pairs.
            flows = [n for n in files if n.endswith("_effective_flow_internal")]
            assert flows, label
            name = flows[0][:-len("_effective_flow_internal")]
            sigma_value = float(name.rsplit("_sigma", 1)[1])
            expected_flow = (model.model.process_latent_in(load(name + "_input"))
                             - model.model.process_latent_in(load(name + "_prediction"))) / sigma_value
            assert torch.allclose(load(flows[0]), expected_flow, atol=1e-3), label
            experiment[label] = {k: v for k, v in results.items() if k != "released_sigmas"}
    # 9. Forecast-positive production first-stage comparison with NAG.
    # Trace the actual outer reports and model schedule rather than inferring
    # either contract from the requested forecast flag or the solver options.
    if spectrum is not None:
        from dataclasses import asdict
        from unittest.mock import patch

        selected = spectrum.apply().apply(model, preset="turbo")[0]
        nodes = sys.modules[package_name + ".nodes"]
        stock_report_nag = nodes._report_krea2_nag
        nag_stats = []

        def capture_nag(request, context=None):
            stock_report_nag(request, context)
            nag_stats.append([asdict(owner.stats) for owner in request.owners])

        common = dict(steps=16, composition_lock_sigma=.90, stage_megapixels="0.02",
                      sampler_name="euler", highres_sampler_name="sa_solver",
                      final_sampler_name="sa_solver_pece", restart_noise="independent", nag_enabled=True)

        def sample(selected_model, *, coarse_lock_strength=0.0, mid_lock_strength=0.0, **extra):
            return node.sample(selected_model, positive, negative, {"samples": torch.zeros(1, 4, 24, 28)},
                               42, .01, coarse_lock_strength, mid_lock_strength, **{**common, **extra})

        def run(mode):
            reports = []
            token = spectrum.reports.set(reports)
            try:
                with torch.inference_mode(), patch.object(nodes, "_report_krea2_nag", capture_nag):
                    result = sample(selected, handoff_diagnostics=mode)
            finally:
                spectrum.reports.reset(token)
            return result, reports

        plain, reports = run("off")
        assert [report["stage"] for report in reports] == ["planner", "highres", "highres"], reports
        assert reports[0]["forecast"] > 0 and reports[1]["forecast"] > 0, reports
        assert reports[1]["nag"]["nag_forecast"] > 0, reports[1]
        created = []
        contexts = []
        original_diagnostics = runtime.Krea2HandoffDiagnostics
        sample_from_state = runtime._sample_from_exact_state

        class Diagnostics(original_diagnostics):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                created.append(self)

        def verify_model_schedule(*args, **kwargs):
            seen = []

            def record_schedule(module, args, kwargs):
                # Krea2.forward is entered with transformer_options; either
                # calling convention is accepted by the native wrapper.
                from inspect import signature
                arguments = signature(module.forward).bind(*args, **kwargs).arguments
                seen.append(arguments["transformer_options"]["sample_sigmas"].tolist())

            hook = base.diffusion_model.register_forward_pre_hook(record_schedule, with_kwargs=True)
            try:
                result = sample_from_state(*args, **kwargs)
            finally:
                hook.remove()
            assert seen and all(sigmas == kwargs["model_sigmas"].tolist() for sigmas in seen), seen
            contexts.append(seen[0])
            return result

        with tempfile.TemporaryDirectory() as output_dir:
            folder_paths.set_output_directory(output_dir)
            try:
                with (patch.object(runtime, "Krea2HandoffDiagnostics", Diagnostics),
                      patch.object(runtime, "_sample_from_exact_state", verify_model_schedule)):
                    compared, compared_reports = run("compare_first_handoff")
                    with torch.inference_mode():
                        sample(selected, stage_megapixels="", handoff_diagnostics="compare_first_handoff")
            finally:
                folder_paths.set_output_directory(previous_output)
            assert all(torch.equal(a["samples"], b["samples"]) for a, b in zip(plain, compared))
            assert reports == compared_reports, (reports, compared_reports)
            assert nag_stats[0] == nag_stats[1] and len(nag_stats[0]) == 3, nag_stats
            diagnostic = created[0]
            assert diagnostic.handoff_experiment["production_forecast_requests"] > 0
            assert diagnostic.handoff_experiment["reference_comparison"].startswith("descriptive")
            assert diagnostic.extra_evaluations["stock_planner"]["spectrum_forecast"] > 0
            assert all(cost["spectrum_forecast"] == 0 for name, cost in diagnostic.extra_evaluations.items()
                       if name != "stock_planner")
            assert len(contexts) == 4 and all(context == contexts[0] for context in contexts)
            stage_records = [record for record in diagnostic.records if record.get("stage") == 0]
            first_forecast = next(i for i, record in enumerate(stage_records)
                                  if "spectrum_forecast" in record["prediction_provenance"])
            assert "state_signal_vs_planner_lowband" in stage_records[first_forecast]
            assert stage_records[first_forecast + 1:]
            assert all("state_signal_vs_planner_lowband" not in record
                       for record in stage_records[first_forecast + 1:])
            provenance = set()
            for filename in diagnostic.saved:
                if "_eval" in filename and filename.endswith("_effective_flow_internal.latent"):
                    with safetensors.safe_open(filename, framework="pt") as saved:
                        provenance.add(saved.metadata()["prediction_provenance"])
            assert {"planner_substitution", "native_denoiser", "spectrum_forecast"} <= provenance, provenance
            assert not created[1].compare_first_handoff
            assert "stock_planner" in created[1].extra_evaluations
            assert not hasattr(created[1], "handoff_experiment")
        with torch.inference_mode(), patch.object(runtime, "_run_lowres_planner", side_effect=AssertionError):
            for coarse, mid in ((0.2, 0.0), (0.0, 0.2)):
                try:
                    sample(selected, handoff_diagnostics="compare_first_handoff",
                           coarse_lock_strength=coarse, mid_lock_strength=mid)
                except ValueError as exc:
                    assert "compare_first_handoff requires zero coarse and mid band lock" in str(exc)
                else:
                    raise AssertionError("an incompatible residual lock reached the experiment")
        summary["spectrum_nag_handoff"] = {
            "production_forecasts": [report["forecast"] for report in reports],
            "diagnostic_cost": diagnostic.extra_evaluations,
            "flow_provenance": sorted(provenance),
        }

    summary["first_handoff_experiment"] = experiment
    print(json.dumps({"case": "sa_handoff", "summary": summary}, default=str))
    print("krea2 SA handoff smoke: ok")


if __name__ == "__main__":
    main()
