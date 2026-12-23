#!/usr/bin/env python3
"""Exact CPU-only analytical simulator for Krea 2 / SLRD semantic guidance.

Reproduces ComfyUI ModelSamplingFlux(shift=1.15) + simple_scheduler,
SLRD full_lock_prefix_length / flow_euler_locked_clean_state weights,
ASAG/TokenGuidance sigma schedules, Spectrum Chebyshev gap/span ratios,
PR #31 seed-variance split knots, and selective_log_odds vs
independent_residual saturation curves in pure Python stdlib.
"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def flux_time_shift(mu: float, sigma_pow: float, t: float) -> float:
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    return math.exp(mu) / (math.exp(mu) + (1.0 / t - 1.0) ** sigma_pow)


def percent_to_sigma(percent: float, shift: float = 1.15) -> float:
    if percent <= 0.0:
        return 1.0
    if percent >= 1.0:
        return 0.0
    return flux_time_shift(shift, 1.0, 1.0 - percent)


def build_flux_sigmas(shift: float = 1.15, timesteps: int = 10000) -> list[float]:
    return [flux_time_shift(shift, 1.0, (i + 1) / timesteps) for i in range(timesteps)]


def simple_scheduler(steps: int, shift: float = 1.15) -> list[float]:
    s = build_flux_sigmas(shift=shift, timesteps=10000)
    ss = len(s) / steps
    return [f32(s[-(1 + int(x * ss))]) for x in range(steps)] + [0.0]


def restart_stage_sigmas(start_sigma: float, steps: int, shift: float = 1.15) -> list[float]:
    # Inverse of flux_time_shift(shift, 1.0, t) = exp(shift) / (exp(shift) + (1/t - 1))
    # => exp(shift) * (1 - sigma) / sigma = 1/t - 1
    # => t = 1 / (1 + exp(shift) * (1 - sigma) / sigma)
    e = math.exp(shift)
    start_t = 1.0 / (1.0 + e * (1.0 - start_sigma) / start_sigma)
    out = [f32(start_sigma)]
    for k in range(1, steps):
        t = start_t * (1.0 - k / steps)
        out.append(f32(flux_time_shift(shift, 1.0, t)))
    out.append(0.0)
    return out


def full_lock_prefix_length(sigmas: list[float], threshold: float) -> int:
    count = 0
    for sigma in sigmas[:-1]:
        if float(sigma) <= threshold:
            break
        count += 1
    return count


def euler_clean_weights(sigmas: list[float], release: int) -> list[float]:
    """Exact convex-combination weight of each planner prediction x0_k in C_release."""
    # Recurrence: C_{k+1} = (1 - keep_k) * x0_k + keep_k * C_k
    keeps = []
    for k in range(release):
        s, sn = float(sigmas[k]), float(sigmas[k + 1])
        keep = 0.0 if s >= 1.0 else sn * (1.0 - s) / (s * (1.0 - sn))
        keeps.append(keep)
    weights = [0.0] * release
    for k in range(release):
        w = 1.0 - keeps[k]
        for j in range(k + 1, release):
            w *= keeps[j]
        weights[k] = w
    return weights


def sigma_weight(schedule: str, sigma: float, start: float, end: float) -> float:
    s32, st32, en32 = f32(sigma), f32(start), f32(end)
    if not (en32 <= s32 <= st32):
        return 0.0
    if schedule == "constant":
        return 1.0
    span = st32 - en32
    u = 1.0 if span <= 0.0 else (s32 - en32) / span
    if schedule == "linear_decay":
        return u
    if schedule == "linear_rise":
        return 1.0 - u
    smooth = u * u * (3.0 - 2.0 * u)
    if schedule == "smooth_decay":
        return smooth
    if schedule == "smooth_rise":
        return 1.0 - smooth
    raise ValueError(schedule)


def spectrum_coords(sigmas: list[float]) -> list[dict]:
    # values[:-1] excluding terminal 0
    vals = sigmas[:-1]
    s0, send = sigmas[0], sigmas[-1]
    us = [2.0 * (s0 - s) / (s0 - send) - 1.0 for s in vals]
    rows = []
    for i, u in enumerate(us):
        gap_over_span = None
        if i >= 2:
            span = us[i - 1] - us[0]
            gap = u - us[i - 1]
            gap_over_span = gap / span if span >= 1e-10 else None
        rows.append({
            "step": i,
            "sigma": vals[i],
            "u": u,
            "gap_over_span_vs_prev_actual": gap_over_span,
            "passes_default_guard_0_5": (gap_over_span is not None and gap_over_span <= 0.5 + 1e-12),
        })
    return rows


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def selective_curves() -> list[dict]:
    rows = []
    for p0 in (0.05, 0.10, 0.20, 0.40):
        for rk in (0.01, 0.05, 0.10, 0.25, 0.50):
            for g in (1.0, 1.5, 2.0, 4.0, 8.0, 16.0, 64.0, 256.0):
                S = 1.0 + (g - 1.0) * rk
                log_S = math.log(S)
                rk_new = g * rk / S
                # preserve_text_mass: T' = (T + (g-1)r_k H_k)/S, p = p0
                # Displacement on (H_k - T): p0 * (r'_k - r_k) / (1 - r_k)
                # (since T = r_k H_k + (1-r_k) H_O, so T' - T = (r'_k - r_k)(H_k - H_O))
                delta_share = rk_new - rk
                disp_preserve_vs_HO = p0 * delta_share
                # coupled: p' = sigmoid(logit(p0) + log_S)
                p_coupled = sigmoid(logit(p0) + log_S)
                # B_coupled - B_native = p' T' - p0 T + (p0 - p') I
                # Coefficient on (H_k - I) minus native p0*r_k:
                delta_hk_coupled = p_coupled * rk_new - p0 * rk
                delta_hk_preserve = p0 * delta_share
                # independent_residual (gain parameterization c = g - 1) before L2 cap:
                # C = (g - 1) * r_k * p0 * (H_k - I)
                delta_hk_residual = (g - 1.0) * rk * p0
                rows.append({
                    "p0": p0,
                    "r_k": rk,
                    "gain": g,
                    "log_gain": math.log(g),
                    "S": S,
                    "log_S": log_S,
                    "r_k_prime": rk_new,
                    "p_preserve": p0,
                    "p_coupled": p_coupled,
                    "delta_p_coupled": p_coupled - p0,
                    "delta_hk_preserve": delta_hk_preserve,
                    "delta_hk_coupled": delta_hk_coupled,
                    "delta_hk_residual_uncapped": delta_hk_residual,
                    "preserve_sat_frac": delta_share / (1.0 - rk) if rk < 1.0 else 0.0,
                })
    return rows


def main() -> None:
    shift = 1.15
    snr_offset_sigma = percent_to_sigma(1e-4, shift=shift)
    sa_tau_start = percent_to_sigma(0.2, shift=shift)
    sa_tau_end_core = percent_to_sigma(0.8, shift=shift)
    sa_tau_end_slrd = percent_to_sigma(0.35, shift=shift)
    sv_split_25 = percent_to_sigma(0.25, shift=shift)

    schedules = {}
    for steps in (8, 10, 12, 20, 28, 30):
        sigs = simple_scheduler(steps, shift=shift)
        sigs_snr = [f32(snr_offset_sigma)] + sigs[1:]
        locks = {}
        for thr in (0.65, 0.60, 0.50, 0.40):
            rel = full_lock_prefix_length(sigs, thr)
            rel_snr = full_lock_prefix_length(sigs_snr, thr)
            locks[str(thr)] = {
                "release_index": rel,
                "release_sigma": sigs[rel],
                "euler_clean_weights_in_C_release": euler_clean_weights(sigs, rel),
                "snr_release_index": rel_snr,
                "first_stage_4step_grid": restart_stage_sigmas(sigs[rel], 4, shift) if 0 < rel < steps else None,
            }
        # Per-step weights under default ASAG [0.5, 1.0] and full [0.0, 1.0]
        sched_weights_half = {
            name: [round(sigma_weight(name, s, 1.0, 0.5), 6) for s in sigs[:-1]]
            for name in ("constant", "linear_decay", "linear_rise", "smooth_decay", "smooth_rise")
        }
        sched_weights_full = {
            name: [round(sigma_weight(name, s, 1.0, 0.0), 6) for s in sigs[:-1]]
            for name in ("constant", "linear_decay", "linear_rise", "smooth_decay", "smooth_rise")
        }
        # Step intervals dt = sigma_k - sigma_{k+1}
        dts = [sigs[k] - sigs[k + 1] for k in range(steps)]
        # Relative Euler clean-state step coefficient (1 - keep_k) at each k
        full_weights = euler_clean_weights(sigs, steps)
        # Spectrum coords
        spec = spectrum_coords(sigs)
        schedules[str(steps)] = {
            "sigmas": sigs,
            "dts": dts,
            "euler_clean_weights_full": full_weights,
            "locks": locks,
            "weights_window_1_to_0_5": sched_weights_half,
            "weights_window_1_to_0": sched_weights_full,
            "spectrum_coords": spec,
            "seed_variance_split_25pct": {
                "split_sigma": sv_split_25,
                "early_steps": [k for k, s in enumerate(sigs[:-1]) if s >= sv_split_25],
                "late_steps": [k for k, s in enumerate(sigs[:-1]) if s <= sv_split_25],
            },
        }

    # Length-confound calculation for L_T - L_R = log(N_T / N_R) when logits have equal mean
    len_confounds = []
    for n_r in (10, 15, 20, 30, 50):
        for removed in (1, 2, 3, 5):
            n_t = n_r + removed
            dlog = math.log(n_t / n_r)
            for p0 in (0.1, 0.25, 0.5):
                q = sigmoid(logit(p0) - dlog)
                len_confounds.append({
                    "N_T": n_t, "N_R": n_r, "removed": removed,
                    "log_NT_over_NR": dlog,
                    "p0": p0, "q_if_equal_lme": q, "p_minus_q": p0 - q,
                })

    # Also compute exact advanced workflow 4-step first stage grid & prompt-weighting 0.35 grid
    pw_first_stage = restart_stage_sigmas(0.35, 4, shift)
    adv_release_sigma = simple_scheduler(8, shift)[full_lock_prefix_length(simple_scheduler(8, shift), 0.60)]
    adv_first_stage = restart_stage_sigmas(adv_release_sigma, 4, shift)

    summary = {
        "constants": {
            "shift": shift,
            "sigma_min_10000": flux_time_shift(shift, 1.0, 1.0 / 10000.0),
            "offset_first_sigma_for_snr": snr_offset_sigma,
            "sa_tau_start_20pct": sa_tau_start,
            "sa_tau_end_core_80pct": sa_tau_end_core,
            "sa_tau_end_slrd_35pct": sa_tau_end_slrd,
            "seed_variance_split_25pct": sv_split_25,
            "krea2_advanced_first_stage_4step": adv_first_stage,
            "krea2_prompt_weighting_start_0_35_4step": pw_first_stage,
        },
        "schedules": schedules,
        "selective_curves": selective_curves(),
        "length_confounds": len_confounds,
    }
    out_path = OUT_DIR / "analytical_results.json"
    out_path.write_text(json.dumps(summary, indent=2))

    # Print readable tables
    print(f"=== CONSTANTS (shift={shift}) ===")
    for k, v in summary["constants"].items():
        if isinstance(v, list):
            print(f"  {k}: {[round(x, 6) for x in v]}")
        else:
            print(f"  {k}: {v:.9f}")

    for steps in ("8", "10", "12"):
        sc = schedules[steps]
        print(f"\n=== SIMPLE({steps}) ===")
        print("  k |   sigma   |   dt     | W_full_C | W_0.60_C | W_0.65_C | lin_dec[1,.5] | lin_rise[1,.5] | sm_rise[1,.5] | Spec gap/span")
        w60 = sc["locks"]["0.6"]["euler_clean_weights_in_C_release"]
        w65 = sc["locks"]["0.65"]["euler_clean_weights_in_C_release"]
        for k in range(int(steps)):
            s = sc["sigmas"][k]
            dt = sc["dts"][k]
            wf = sc["euler_clean_weights_full"][k]
            a60 = w60[k] if k < len(w60) else 0.0
            a65 = w65[k] if k < len(w65) else 0.0
            ld = sc["weights_window_1_to_0_5"]["linear_decay"][k]
            lr = sc["weights_window_1_to_0_5"]["linear_rise"][k]
            sr = sc["weights_window_1_to_0_5"]["smooth_rise"][k]
            gs = sc["spectrum_coords"][k]["gap_over_span_vs_prev_actual"]
            gs_str = f"{gs:.4f}" if gs is not None else "   -  "
            print(f"  {k:2d}| {s:9.6f} | {dt:8.6f} | {wf:8.5f} | {a60:8.5f} | {a65:8.5f} | {ld:13.4f} | {lr:14.4f} | {sr:13.4f} | {gs_str}")
        print(f"  Locks: 0.60 -> rel={sc['locks']['0.6']['release_index']} (s={sc['locks']['0.6']['release_sigma']:.6f}), "
              f"0.65 -> rel={sc['locks']['0.65']['release_index']} (s={sc['locks']['0.65']['release_sigma']:.6f}), "
              f"0.40 -> rel={sc['locks']['0.4']['release_index']} (s={sc['locks']['0.4']['release_sigma']:.6f})")
        print(f"  SeedVar 25% split (s={sv_split_25:.6f}): early={sc['seed_variance_split_25pct']['early_steps']}, "
              f"late={sc['seed_variance_split_25pct']['late_steps']}")

    print("\n=== SELECTIVE_LOG_ODDS vs COUPLED vs RESIDUAL (p0=0.20, r_k=0.05 and 0.10) ===")
    print("  p0  |  r_k |  gain |  r'_k  |  log_S | p_coup | d_hk_pres | d_hk_coup | d_hk_resid | sat%")
    for row in summary["selective_curves"]:
        if row["p0"] == 0.20 and row["r_k"] in (0.05, 0.10):
            print(f" {row['p0']:.2f} | {row['r_k']:.2f} | {row['gain']:5.1f} | {row['r_k_prime']:.4f} | "
                  f"{row['log_S']:.4f} | {row['p_coupled']:.4f} | {row['delta_hk_preserve']:9.5f} | "
                  f"{row['delta_hk_coupled']:9.5f} | {row['delta_hk_residual_uncapped']:10.5f} | "
                  f"{100*row['preserve_sat_frac']:5.1f}%")

    print("\n=== LENGTH CONFOUND (equal mean logit, p0=0.25) ===")
    for row in len_confounds:
        if row["p0"] == 0.25 and row["N_R"] in (10, 20, 30) and row["removed"] in (1, 2, 5):
            print(f"  N_T={row['N_T']:2d} N_R={row['N_R']:2d} (rem={row['removed']}): "
                  f"log(N_T/N_R)={row['log_NT_over_NR']:.4f} -> q={row['q_if_equal_lme']:.4f}, p-q={row['p_minus_q']:.4f}")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
