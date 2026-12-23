#!/usr/bin/env python3
"""Generate crisp SVG analytical plots from analytical_results.json."""
from __future__ import annotations

import json
import math
from pathlib import Path

SCRATCH = Path(__file__).resolve().parent
ARTIFACT = SCRATCH
DATA = json.loads((SCRATCH / "analytical_results.json").read_text())


def esc(s: str) -> str:
    return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace('"', "&quot;"))


def make_schedule_svg(out_path: Path) -> None:
    W, H = 1040, 470
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Inter, system-ui, -apple-system, sans-serif">',
        '<rect width="100%" height="100%" fill="#0f172a"/>',
        '<text x="32" y="34" fill="#f8fafc" font-size="17" font-weight="700">Krea 2 / SLRD Temporal Schedule Geometry (shift = 1.15, simple scheduler)</text>',
        '<text x="32" y="54" fill="#94a3b8" font-size="12">Analytical reconstruction from ComfyUI ModelSamplingFlux + SLRD flow_euler_locked_clean_state + Spectrum Chebyshev guard (r = 0.5)</text>',
    ]

    # --- Panel A: SIMPLE(8) knots, weights in C_release, Spectrum guard ---
    ax0, ay0, aw, ah = 62, 92, 430, 290
    sc8 = DATA["schedules"]["8"]
    sigs = sc8["sigmas"][:-1]
    w60 = sc8["locks"]["0.6"]["euler_clean_weights_in_C_release"]
    lin_dec = sc8["weights_window_1_to_0_5"]["linear_decay"]
    lin_rise = sc8["weights_window_1_to_0_5"]["linear_rise"]
    sm_rise = sc8["weights_window_1_to_0_5"]["smooth_rise"]
    spec8 = sc8["spectrum_coords"]

    lines.append(f'<text x="{ax0}" y="{ay0 - 12}" fill="#e2e8f0" font-size="13" font-weight="600">A. SIMPLE(8): Direct Linear Weight in C_release (lock = 0.60)</text>')
    lines.append(f'<rect x="{ax0}" y="{ay0}" width="{aw}" height="{ah}" fill="#1e293b" stroke="#334155" stroke-width="1"/>')

    # Horizontal gridlines (0..0.50)
    for yv in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        y = ay0 + ah - (yv / 0.50) * ah
        lines.append(f'<line x1="{ax0}" y1="{y:.1f}" x2="{ax0 + aw}" y2="{y:.1f}" stroke="#334155" stroke-dasharray="3,4" stroke-width="1"/>')
        lines.append(f'<text x="{ax0 - 8}" y="{y + 4:.1f}" fill="#94a3b8" font-size="10.5" text-anchor="end">{yv*100:.0f}%</text>')

    # Shaded post-release zone (k=6,7)
    slot_w = aw / 8.0
    rx = ax0 + 6 * slot_w
    lines.append(f'<rect x="{rx:.1f}" y="{ay0}" width="{2 * slot_w:.1f}" height="{ah}" fill="#7f1d1d" fill-opacity="0.28"/>')
    lines.append(f'<line x1="{rx:.1f}" y1="{ay0}" x2="{rx:.1f}" y2="{ay0 + ah}" stroke="#f87171" stroke-width="1.6" stroke-dasharray="5,4"/>')
    lines.append(f'<text x="{rx + slot_w:.1f}" y="{ay0 + 18}" fill="#fca5a5" font-size="10" text-anchor="middle" font-weight="600">Post-release</text>')
    lines.append(f'<text x="{rx + slot_w:.1f}" y="{ay0 + 31}" fill="#fca5a5" font-size="9.5" text-anchor="middle">(0% in C_rel)</text>')

    # PR #31 switchover line at k=2 (s=0.904531)
    sx = ax0 + 2.5 * slot_w
    lines.append(f'<line x1="{sx:.1f}" y1="{ay0}" x2="{sx:.1f}" y2="{ay0 + ah}" stroke="#c084fc" stroke-width="1.4" stroke-dasharray="3,3"/>')
    lines.append(f'<text x="{sx:.1f}" y="{ay0 + 15}" fill="#d8b4fe" font-size="9.5" text-anchor="middle">PR#31 25% split</text>')
    lines.append(f'<text x="{sx:.1f}" y="{ay0 + 27}" fill="#d8b4fe" font-size="9" text-anchor="middle">(shared knot k=2)</text>')

    # Bars for W_0.60_C
    for k in range(8):
        val = w60[k] if k < len(w60) else 0.0
        bx = ax0 + k * slot_w + 8
        bw = slot_w - 16
        bh = (val / 0.50) * ah
        by = ay0 + ah - bh
        is_spec_actual = (k <= 4)  # gap/span > 0.5 through k=4!
        fill = "#38bdf8" if k < 6 else "#475569"
        if val > 0:
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{fill}" rx="3"/>')
            lines.append(f'<text x="{bx + bw/2:.1f}" y="{by - 6:.1f}" fill="#e0f2fe" font-size="10" text-anchor="middle" font-weight="600">{val*100:.1f}%</text>')
        cx = ax0 + (k + 0.5) * slot_w
        lines.append(f'<text x="{cx:.1f}" y="{ay0 + ah + 15}" fill="#cbd5e1" font-size="10" text-anchor="middle">k={k}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{ay0 + ah + 28}" fill="#94a3b8" font-size="9.2" text-anchor="middle">{sigs[k]:.3f}</text>')
        # Spectrum status dot
        dot_color = "#22c55e" if is_spec_actual else "#f59e0b"
        label = "A" if is_spec_actual else "F"
        lines.append(f'<circle cx="{cx:.1f}" cy="{ay0 + ah + 42}" r="6.5" fill="{dot_color}" fill-opacity="0.25" stroke="{dot_color}" stroke-width="1.2"/>')
        lines.append(f'<text x="{cx:.1f}" y="{ay0 + ah + 45.5:.1f}" fill="{dot_color}" font-size="8.5" text-anchor="middle" font-weight="700">{label}</text>')

    lines.append(f'<text x="{ax0 + aw/2}" y="{ay0 + ah + 64}" fill="#94a3b8" font-size="10.5" text-anchor="middle">Step index k / sigma_k  (Green A = Spectrum forced actual, Amber F = first forecast-eligible)</text>')

    # --- Panel B: Schedule weights on [1.0, 0.5] ---
    bx0, by0, bw, bh_p = 560, 92, 448, 290
    lines.append(f'<text x="{bx0}" y="{by0 - 12}" fill="#e2e8f0" font-size="13" font-weight="600">B. ASAG / Token Guidance Weight w(sigma) on [1.0, 0.5] (SIMPLE(8))</text>')
    lines.append(f'<rect x="{bx0}" y="{by0}" width="{bw}" height="{bh_p}" fill="#1e293b" stroke="#334155" stroke-width="1"/>')

    for yv in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = by0 + bh_p - yv * bh_p
        lines.append(f'<line x1="{bx0}" y1="{y:.1f}" x2="{bx0 + bw}" y2="{y:.1f}" stroke="#334155" stroke-dasharray="3,4" stroke-width="1"/>')
        lines.append(f'<text x="{bx0 - 8}" y="{y + 4:.1f}" fill="#94a3b8" font-size="10.5" text-anchor="end">{yv:.2f}</text>')

    def plot_curve(vals: list[float], color: str, dash: str = "", label: str = "") -> None:
        pts = []
        for k, v in enumerate(vals):
            x = bx0 + 24 + (k / 7.0) * (bw - 48)
            y = by0 + bh_p - v * bh_p
            pts.append(f"{x:.1f},{y:.1f}")
        da = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.3"{da} points="{" ".join(pts)}"/>')
        for k, v in enumerate(vals):
            x = bx0 + 24 + (k / 7.0) * (bw - 48)
            y = by0 + bh_p - v * bh_p
            lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.4" fill="{color}"/>')

    plot_curve([1.0 if s >= 0.5 else 0.0 for s in sigs], "#34d399", "", "constant")
    plot_curve(lin_dec, "#38bdf8", "6,3", "linear_decay")
    plot_curve(lin_rise, "#f59e0b", "6,3", "linear_rise")
    plot_curve(sm_rise, "#f43f5e", "2,3", "smooth_rise")

    for k in range(8):
        x = bx0 + 24 + (k / 7.0) * (bw - 48)
        lines.append(f'<text x="{x:.1f}" y="{by0 + bh_p + 15}" fill="#cbd5e1" font-size="10" text-anchor="middle">k={k}</text>')
        lines.append(f'<text x="{x:.1f}" y="{by0 + bh_p + 28}" fill="#94a3b8" font-size="9.2" text-anchor="middle">{sigs[k]:.3f}</text>')

    lines.append(f'<text x="{bx0 + 28}" y="{by0 + bh_p - 12}" fill="#fca5a5" font-size="9.8" font-weight="600">k=0: rise = 0.000 (inert!)</text>')
    # Legend for Panel B
    leg = [
        ("#34d399", "", "constant [1.0, 0.5]"),
        ("#38bdf8", "6,3", "linear_decay"),
        ("#f59e0b", "6,3", "linear_rise"),
        ("#f43f5e", "2,3", "smooth_rise"),
    ]
    lx = bx0 + 18
    ly = by0 + bh_p + 56
    for i, (col, dash, lbl) in enumerate(leg):
        x = lx + i * 112
        da = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<line x1="{x}" y1="{ly}" x2="{x + 18}" y2="{ly}" stroke="{col}" stroke-width="2.4"{da}/>')
        lines.append(f'<text x="{x + 23}" y="{ly + 3.5}" fill="#e2e8f0" font-size="10">{esc(lbl)}</text>')

    lines.append(f'<text x="32" y="{H - 12}" fill="#64748b" font-size="10">Note: W_0.60_C shows direct linear weight in C_release (euler_clean_weights); causal Jacobian influence of early predictions x0_k via x_{"{k+1}"} is NOT captured by linear weight alone.</text>')
    lines.append('</svg>')
    out_path.write_text("\n".join(lines))


def make_saturation_svg(out_path: Path) -> None:
    W, H = 1040, 460
    rows = DATA["selective_curves"]
    gains = [1.0, 1.5, 2.0, 4.0, 8.0, 16.0, 64.0, 256.0]
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Inter, system-ui, -apple-system, sans-serif">',
        '<rect width="100%" height="100%" fill="#0f172a"/>',
        '<text x="32" y="34" fill="#f8fafc" font-size="17" font-weight="700">Semantic Enhancement Displacement &amp; Saturation Curves (Attention Space, p0 = 0.20)</text>',
        '<text x="32" y="54" fill="#94a3b8" font-size="12">Analytical coefficient change on target group value (H_k - I) vs gain g in [1, 256] (log2 axis); no GPU checkpoint assumptions</text>',
    ]

    def get_pts(rk: float, key: str) -> list[tuple[float, float]]:
        sub = [r for r in rows if r["p0"] == 0.20 and r["r_k"] == rk]
        sub.sort(key=lambda r: r["gain"])
        return [(math.log2(r["gain"]), r[key]) for r in sub]

    # Panel A: r_k = 0.05 (preserve vs coupled vs capped view 0..0.85)
    for idx, (rk, title) in enumerate(((0.05, "A. Small Concept Share (r_k = 5%, p0 = 0.20)"),
                                       (0.10, "B. Moderate Concept Share (r_k = 10%, p0 = 0.20)"))):
        px0 = 64 if idx == 0 else 564
        py0, pw, ph = 92, 420, 285
        ymax = 0.90
        lines.append(f'<text x="{px0}" y="{py0 - 12}" fill="#e2e8f0" font-size="13" font-weight="600">{esc(title)}</text>')
        lines.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#1e293b" stroke="#334155" stroke-width="1"/>')

        for yv in (0.0, 0.2, 0.4, 0.6, 0.8):
            y = py0 + ph - (yv / ymax) * ph
            lines.append(f'<line x1="{px0}" y1="{y:.1f}" x2="{px0 + pw}" y2="{y:.1f}" stroke="#334155" stroke-dasharray="3,4" stroke-width="1"/>')
            lines.append(f'<text x="{px0 - 8}" y="{y + 4:.1f}" fill="#94a3b8" font-size="10.5" text-anchor="end">{yv:.1f}</text>')

        # Ceiling line for preserve_text_mass: p0 * (1 - rk)
        ceil = 0.20 * (1.0 - rk)
        cy = py0 + ph - (ceil / ymax) * ph
        lines.append(f'<line x1="{px0}" y1="{cy:.1f}" x2="{px0 + pw}" y2="{cy:.1f}" stroke="#f87171" stroke-dasharray="4,3" stroke-width="1.3"/>')
        lines.append(f'<text x="{px0 + pw - 6}" y="{cy - 5:.1f}" fill="#fca5a5" font-size="9.5" text-anchor="end">preserve ceiling = {ceil:.2f}</text>')

        # X grid for log2(g) = 0..8
        for lg in (0, 1, 2, 3, 4, 6, 8):
            x = px0 + (lg / 8.0) * pw
            lines.append(f'<line x1="{x:.1f}" y1="{py0}" x2="{x:.1f}" y2="{py0 + ph}" stroke="#273449" stroke-width="1"/>')
            g_lbl = f"{2**lg:d}"
            lines.append(f'<text x="{x:.1f}" y="{py0 + ph + 16}" fill="#cbd5e1" font-size="10" text-anchor="middle">{g_lbl}x</text>')
            lines.append(f'<text x="{x:.1f}" y="{py0 + ph + 28}" fill="#64748b" font-size="9" text-anchor="middle">s=+{lg}</text>')

        # Highlight g=1.5 default (semantic-center / krea2-advanced)
        x15 = px0 + (math.log2(1.5) / 8.0) * pw
        lines.append(f'<line x1="{x15:.1f}" y1="{py0}" x2="{x15:.1f}" y2="{py0 + ph}" stroke="#a78bfa" stroke-dasharray="2,3" stroke-width="1.2"/>')
        lines.append(f'<text x="{x15 + 4:.1f}" y="{py0 + 14}" fill="#c4b5fd" font-size="9">g=1.5</text>')

        for key, col, dash in (
            ("delta_hk_preserve", "#f87171", ""),
            ("delta_hk_coupled", "#38bdf8", ""),
            ("delta_hk_residual_uncapped", "#f59e0b", "6,3"),
        ):
            pts_raw = get_pts(rk, key)
            svg_pts = []
            for lg, val in pts_raw:
                x = px0 + (lg / 8.0) * pw
                vc = min(ymax, val)
                y = py0 + ph - (vc / ymax) * ph
                svg_pts.append(f"{x:.1f},{y:.1f}")
                if val <= ymax:
                    lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.0" fill="{col}"/>')
            da = f' stroke-dasharray="{dash}"' if dash else ""
            lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.4"{da} points="{" ".join(svg_pts)}"/>')

    # Shared Legend
    leg = [
        ("#f87171", "", "selective_log_odds (preserve_text_mass): Δp = 0, hard-capped at p0(1−r_k)"),
        ("#38bdf8", "", "selective_log_odds (coupled): raises total text mass p' &amp; ASAG (p−q)"),
        ("#f59e0b", "6,3", "independent_residual (gain form, uncapped; clipped by correction_l2 at runtime)"),
    ]
    ly = 420
    for i, (col, dash, lbl) in enumerate(leg):
        lx = 64 + (i % 2) * 500
        y_row = ly - (14 if i < 2 else -8)
        da = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<line x1="{lx}" y1="{y_row}" x2="{lx + 22}" y2="{y_row}" stroke="{col}" stroke-width="2.6"{da}/>')
        lines.append(f'<text x="{lx + 28}" y="{y_row + 4}" fill="#e2e8f0" font-size="10.5">{lbl}</text>')

    lines.append('</svg>')
    out_path.write_text("\n".join(lines))


def main() -> None:
    make_schedule_svg(ARTIFACT / "sigma_schedules_and_locks.svg")
    make_saturation_svg(ARTIFACT / "semantic_saturation_curves.svg")
    print("Generated SVGs in", ARTIFACT)


if __name__ == "__main__":
    main()
