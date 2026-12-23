#!/usr/bin/env python3
"""Passive, opt-in GPU-friendly diagnostic probe for early-stage Krea 2 / SLRD semantic guidance.

Usable WITHOUT modifying any file in the local ComfyUI or SLRD checkout:
- Import from a standalone directory or pass via PYTHONPATH.
- For zero-touch in-process observation during ComfyUI/SLRD sampling, wrap
  `slrd_runtime.create_cfg_guider` using `patch_slrd_runtime(slrd_runtime, probe)`.
- For Sections 7A-7D HTTP API sweeps against a running ComfyUI server, use
  `build_experiment_workflows.py` instead (pure Python stdlib, zero repo edits).

Key design guarantees (avoiding prior ModeExplorer host-transfer bottlenecks):
- All norm, cosine, FFT radial-band energy, spatial quantile, and nonfinite
  reductions execute on-device in FP32/FP64.
- Exactly ONE compact `torch.stack(...).tolist()` transfer runs per model
  evaluation (zero per-step full-activation D2H copies unless explicit
  `save_sigmas` latent dumping is enabled for production VAE contact sheets).
- Consistent clean-latent parameterization throughout (`x0_hat = x_t - sigma * v`,
  verified to be the exact return value of ComfyUI `CFGGuider.outer_predict_noise`
  via `CONST.calculate_denoised` and `cfg_function` in `comfy/samplers.py:609,1221-1229`).
- Preserves CPU and CUDA RNG states around same-state counterfactual probes.

IMPORTANT: `--self-test` verifies schema/serialization ONLY on CPU without PyTorch.
It does NOT verify GPU execution, CUDA kernel parity, or Krea 2 checkpoint behavior.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
import argparse
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

try:
    import torch  # type: ignore
except ImportError:
    torch = None  # pragma: no cover


@dataclass
class EvaluationRecord:
    global_eval_index: int
    stage_eval_index: int
    solver_iteration: int
    eval_role: str  # "predictor" | "corrector" | "same_state_probe"
    stage_id: str  # "planner" | "intermediate" | "final" | "native"
    latent_hw: Tuple[int, int]
    sigma: float
    model_timestep: float  # Krea 2 native: 1000.0 * sigma
    configured_strength: Dict[str, Any]
    effective_strength: Dict[str, Any]
    semantic_active: bool
    activation_reason: str
    conditioning_id: str
    x0_rms: float
    x0_l2: float
    accepted_update_l2: Optional[float] = None
    low_freq_energy_frac: Optional[float] = None
    mid_freq_energy_frac: Optional[float] = None
    high_freq_energy_frac: Optional[float] = None
    nonfinite_count: int = 0
    wall_ms_host: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SameStateDeltaRecord:
    stage_id: str
    sigma: float
    model_timestep: float
    latent_hw: Tuple[int, int]
    label_a: str
    label_b: str
    x0_a_rms: float
    x0_b_rms: float
    delta_x0_rms: float
    delta_x0_l2: float
    rel_delta_x0: float  # ||x0_b - x0_a||_2 / max(||x0_a||_2, 1e-12)
    delta_v_rms: Optional[float]  # ||delta_x0|| / sigma (CONST flow velocity)
    cos_a_b: float
    cos_delta_to_a: float
    delta_low_freq_frac: float
    delta_mid_freq_frac: float
    delta_high_freq_frac: float
    retention_vs_locked: Optional[float] = None
    nonfinite_count: int = 0
    rng_preserved: bool = True
    spatial_q95_over_rms: Optional[float] = None


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError(
            "PyTorch is required for GPU/tensor probing; run with --self-test "
            "for CPU-only schema validation."
        )


def _fft_band_fractions(
    tensor: "torch.Tensor", low_cut: float = 0.15, mid_cut: float = 0.45
) -> Tuple[float, float, float]:
    """Compute (low, mid, high) radial FFT power fractions on-device; 1 compact D2H transfer."""
    _require_torch()
    plane = tensor.squeeze(2) if tensor.ndim == 5 else tensor
    f32 = plane.float()
    centered = f32 - f32.mean(dim=(-2, -1), keepdim=True)
    power = torch.fft.fft2(centered, norm="ortho").abs().square_().sum(dim=(0, 1))
    h, w = plane.shape[-2:]
    fy = torch.fft.fftfreq(h, device=power.device)[:, None]
    fx = torch.fft.fftfreq(w, device=power.device)[None, :]
    r = torch.sqrt(fy * fy + fx * fx) / 0.5  # normalized to Nyquist=0.5
    total = power.sum(dtype=torch.float64)
    low = power[r <= low_cut].sum(dtype=torch.float64)
    mid = power[(r > low_cut) & (r <= mid_cut)].sum(dtype=torch.float64)
    high = power[r > mid_cut].sum(dtype=torch.float64)
    packed = torch.stack([low, mid, high, total]).tolist()
    denom = packed[3] if packed[3] > 0.0 else 1.0
    return packed[0] / denom, packed[1] / denom, packed[2] / denom


def summarize_delta_on_device(
    x0_a: "torch.Tensor",
    x0_b: "torch.Tensor",
    sigma: float,
    *,
    stage_id: str,
    label_a: str,
    label_b: str,
    x0_post_lock: Optional["torch.Tensor"] = None,
    rng_preserved: bool = True,
) -> SameStateDeltaRecord:
    """Single-transfer FP64/FP32 summary between two clean-latent `x0_hat` predictions."""
    _require_torch()
    with torch.no_grad():
        a = x0_a.float()
        b = x0_b.float()
        d = b - a
        nonfinite = ((~torch.isfinite(a)).sum() + (~torch.isfinite(b)).sum()).to(torch.float64)
        a_sq = a.double().square().sum()
        b_sq = b.double().square().sum()
        d_sq = d.double().square().sum()
        ab = (a.double() * b.double()).sum()
        da = (d.double() * a.double()).sum()
        n = float(a.numel())
        sp_plane = d.squeeze(2) if d.ndim == 5 else d
        sp_norm = sp_plane.square().sum(dim=1).sqrt().flatten()
        if sp_norm.numel() > 0:
            sp_q95 = torch.quantile(sp_norm, 0.95).to(torch.float64)
            sp_rms = sp_norm.double().square().mean().sqrt()
        else:
            sp_q95 = torch.zeros((), dtype=torch.float64, device=d.device)
            sp_rms = torch.zeros((), dtype=torch.float64, device=d.device)
        scalars = [a_sq, b_sq, d_sq, ab, da, sp_q95, sp_rms, nonfinite]
        if x0_post_lock is not None:
            dl = x0_post_lock.float() - a
            scalars.append((dl.double() * d.double()).sum())
        # Single compact D2H transfer for all scalar reductions
        vals = torch.stack(scalars).tolist()
        a_l2 = math.sqrt(max(vals[0], 0.0))
        b_l2 = math.sqrt(max(vals[1], 0.0))
        d_l2 = math.sqrt(max(vals[2], 0.0))
        a_rms = math.sqrt(max(vals[0] / max(n, 1.0), 0.0))
        b_rms = math.sqrt(max(vals[1] / max(n, 1.0), 0.0))
        d_rms = math.sqrt(max(vals[2] / max(n, 1.0), 0.0))
        rel = d_l2 / max(a_l2, 1e-12)
        cos_ab = vals[3] / max(a_l2 * b_l2, 1e-12)
        cos_da = vals[4] / max(d_l2 * a_l2, 1e-12)
        sp_ratio = (vals[5] / max(vals[6], 1e-12)) if sp_norm.numel() > 0 else None
        nf_count = int(vals[7])
        retention = (vals[8] / max(vals[2], 1e-12)) if x0_post_lock is not None else None
        low_f, mid_f, high_f = _fft_band_fractions(d)
        hw = (int(a.shape[-2]), int(a.shape[-1]))
        return SameStateDeltaRecord(
            stage_id=stage_id,
            sigma=float(sigma),
            model_timestep=1000.0 * float(sigma),
            latent_hw=hw,
            label_a=label_a,
            label_b=label_b,
            x0_a_rms=a_rms,
            x0_b_rms=b_rms,
            delta_x0_rms=d_rms,
            delta_x0_l2=d_l2,
            rel_delta_x0=rel,
            delta_v_rms=(d_rms / float(sigma)) if sigma > 0.0 else None,
            cos_a_b=cos_ab,
            cos_delta_to_a=cos_da,
            delta_low_freq_frac=low_f,
            delta_mid_freq_frac=mid_f,
            delta_high_freq_frac=high_f,
            retention_vs_locked=retention,
            nonfinite_count=nf_count,
            rng_preserved=rng_preserved,
            spatial_q95_over_rms=sp_ratio,
        )


def _snapshot_rng() -> Dict[str, Any]:
    _require_torch()
    snap: Dict[str, Any] = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        snap["cuda"] = torch.cuda.get_rng_state_all()
    return snap


def _rng_equal(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    _require_torch()
    if not torch.equal(a["cpu"], b["cpu"]):
        return False
    if "cuda" in a:
        return all(torch.equal(x, y) for x, y in zip(a["cuda"], b["cuda"]))
    return True


def _restore_rng(snap: Dict[str, Any]) -> None:
    _require_torch()
    torch.set_rng_state(snap["cpu"])
    if "cuda" in snap:
        torch.cuda.set_rng_state_all(snap["cuda"])


def same_state_counterfactual(
    predict_a: Callable,
    predict_b: Callable,
    x_t: "torch.Tensor",
    sigma: float,
    *,
    stage_id: str = "planner",
    label_a: str = "neutral",
    label_b: str = "enhanced",
    model_options_a: Optional[Dict[str, Any]] = None,
    model_options_b: Optional[Dict[str, Any]] = None,
    seed: Optional[int] = None,
    post_lock_fn: Optional[Callable[["torch.Tensor"], "torch.Tensor"]] = None,
) -> Tuple[SameStateDeltaRecord, "torch.Tensor", "torch.Tensor"]:
    """Evaluate two semantic configurations at the exact same `(x_t, sigma)` with RNG isolation.

    Pass `guider.outer_predict_noise` as `predict_a` / `predict_b` along with
    `model_options` containing `transformer_options["sample_sigmas"]` when
    using `ramp_domain="pass"`. Returns `(record, x0_a, x0_b)` in clean-latent
    `x0_hat` space (`CONST.calculate_denoised`).
    """
    _require_torch()
    s_tensor = torch.full((x_t.shape[0],), float(sigma), device=x_t.device, dtype=torch.float32)
    kw_a: Dict[str, Any] = {}
    kw_b: Dict[str, Any] = {}
    if model_options_a is not None:
        kw_a["model_options"] = model_options_a
    if model_options_b is not None:
        kw_b["model_options"] = model_options_b
    if seed is not None:
        kw_a["seed"] = seed
        kw_b["seed"] = seed
    rng_before = _snapshot_rng()
    with torch.no_grad():
        x0_a = predict_a(x_t, s_tensor, **kw_a)
        _restore_rng(rng_before)
        x0_b = predict_b(x_t, s_tensor, **kw_b)
        rng_after = _snapshot_rng()
        _restore_rng(rng_before)
    x0_locked = post_lock_fn(x0_b) if post_lock_fn is not None else None
    rec = summarize_delta_on_device(
        x0_a, x0_b, sigma,
        stage_id=stage_id, label_a=label_a, label_b=label_b,
        x0_post_lock=x0_locked,
        rng_preserved=_rng_equal(rng_before, rng_after),
    )
    return rec, x0_a, x0_b


class EarlySemanticProbe:
    """Passive recorder tracking per-evaluation semantic activation and x0_hat metrics."""

    def __init__(
        self,
        save_dir: Optional[Path] = None,
        save_sigmas: Sequence[float] = (),
        track_update_l2: bool = True,
    ) -> None:
        self.records: List[EvaluationRecord] = []
        self.deltas: List[SameStateDeltaRecord] = []
        self.save_dir = Path(save_dir) if save_dir is not None else None
        self.save_sigmas = [float(s) for s in save_sigmas]
        self.track_update_l2 = bool(track_update_l2)
        self._global_idx = 0

    def save_latent(
        self,
        name: str,
        output_space_latent: "torch.Tensor",
        metadata: Optional[Dict[str, str]] = None,
    ) -> Optional[Path]:
        _require_torch()
        if self.save_dir is None:
            return None
        import safetensors.torch  # type: ignore

        self.save_dir.mkdir(parents=True, exist_ok=True)
        path = self.save_dir / f"{name}.latent"
        partial = self.save_dir / f"{name}.latent.partial"
        safetensors.torch.save_file(
            {
                "latent_tensor": output_space_latent.detach().to(device="cpu", dtype=torch.float32).contiguous(),
                "latent_format_version_0": torch.tensor([]),
            },
            str(partial),
            metadata=metadata,
        )
        partial.replace(path)
        return path

    def should_save_sigma(self, sigma: float, tol: float = 0.015) -> bool:
        return any(abs(sigma - target) <= tol for target in self.save_sigmas)

    def wrap_predict(
        self,
        predict_fn: Callable,
        *,
        stage_id: str,
        configured_strength: Dict[str, Any],
        effective_fn: Callable[..., Tuple[bool, str, Dict[str, Any]]],
        conditioning_id: str,
        eval_role: str = "predictor",
        process_latent_out: Optional[Callable[["torch.Tensor"], "torch.Tensor"]] = None,
    ) -> Callable:
        """Wrap `guider.outer_predict_noise` passively (zero modification to activations).

        Holds at most ONE latent copy `prev_x` on-device per stage (when
        `track_update_l2=True`, ~16 * 4 * H * W bytes) and transfers only compact
        scalars once per evaluation.
        """
        _require_torch()
        stage_idx = 0
        last_sigma: Optional[float] = None
        solver_iter = -1
        prev_x: Optional["torch.Tensor"] = None

        def wrapped(x, timestep, *args, **kwargs):
            nonlocal stage_idx, last_sigma, solver_iter, prev_x
            import time

            t0 = time.perf_counter()
            sigma = float(timestep.flatten()[0].item())
            role = "corrector" if (last_sigma is not None and abs(sigma - last_sigma) <= 1e-6) else eval_role
            if role != "corrector":
                solver_iter += 1
            call_opts = kwargs.get("model_options") if isinstance(kwargs.get("model_options"), dict) else {}
            active, reason, eff = effective_fn(sigma, call_opts)
            denoised = predict_fn(x, timestep, *args, **kwargs)
            with torch.no_grad():
                d_f = denoised.float()
                upd_sq = None
                if self.track_update_l2 and prev_x is not None and prev_x.shape == x.shape:
                    upd_sq = (x.float() - prev_x).double().square().sum()
                packed_list = [
                    d_f.double().square().sum(),
                    (~torch.isfinite(d_f)).sum().to(torch.float64),
                ]
                if upd_sq is not None:
                    packed_list.append(upd_sq)
                stats = torch.stack(packed_list).tolist()
                l2 = math.sqrt(max(stats[0], 0.0))
                rms = math.sqrt(max(stats[0] / max(float(d_f.numel()), 1.0), 0.0))
                upd_l2 = math.sqrt(max(stats[2], 0.0)) if upd_sq is not None else None
                low_f, mid_f, high_f = _fft_band_fractions(d_f)
                if self.track_update_l2 and role != "corrector":
                    prev_x = x.detach().float().clone()
                if self.save_dir is not None and self.should_save_sigma(sigma) and process_latent_out is not None:
                    self.save_latent(
                        f"{stage_id}_e{self._global_idx:02d}_{role}_s{sigma:.4f}_x0",
                        process_latent_out(denoised),
                        metadata={"stage": stage_id, "sigma": f"{sigma:.6f}", "role": role},
                    )
            self.records.append(EvaluationRecord(
                global_eval_index=self._global_idx,
                stage_eval_index=stage_idx,
                solver_iteration=solver_iter,
                eval_role=role,
                stage_id=stage_id,
                latent_hw=(int(denoised.shape[-2]), int(denoised.shape[-1])),
                sigma=sigma,
                model_timestep=1000.0 * sigma,
                configured_strength=dict(configured_strength),
                effective_strength=dict(eff),
                semantic_active=bool(active),
                activation_reason=reason,
                conditioning_id=conditioning_id,
                x0_rms=rms,
                x0_l2=l2,
                accepted_update_l2=upd_l2,
                low_freq_energy_frac=low_f,
                mid_freq_energy_frac=mid_f,
                high_freq_energy_frac=high_f,
                nonfinite_count=int(stats[1]),
                wall_ms_host=(time.perf_counter() - t0) * 1000.0,
            ))
            self._global_idx += 1
            stage_idx += 1
            last_sigma = sigma
            return denoised

        return wrapped

    def write_jsonl(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for rec in self.records:
                f.write(json.dumps({"kind": "eval", **asdict(rec)}, sort_keys=True) + "\n")
            for rec in self.deltas:
                f.write(json.dumps({"kind": "same_state_delta", **asdict(rec)}, sort_keys=True) + "\n")


@contextmanager
def patch_slrd_runtime(
    slrd_runtime_module: Any,
    probe: EarlySemanticProbe,
    *,
    configured_strength: Optional[Dict[str, Any]] = None,
) -> Iterator[EarlySemanticProbe]:
    """Zero-edit in-memory wrapper around `slrd_runtime.create_cfg_guider`.

    Restores the original function unconditionally on exit; modifies NO files
    in the local ComfyUI or SLRD checkout.

    Inspects `model.model_options["transformer_options"].get("krea2_nag_v1")`
    at each stage to report real `owner.active(options)` and `owner.regime(options)`
    without mutating model behavior, RNG state, or solver history.

    NOTE: Keep `diagnostics=False` and `resolution_diagnostics=False` when
    benchmarking wall-clock time; this wrapper adds 1 tiny `.tolist()` sync per
    model evaluation and is strictly for diagnostic runs.
    """
    _require_torch()
    original_create = slrd_runtime_module.create_cfg_guider

    def wrapped_create(model, positive, negative, cfg, *args, **kwargs):
        guider = original_create(model, positive, negative, cfg, *args, **kwargs)
        stage_id = str(kwargs.get("nag_stage") or kwargs.get("spectrum_stage") or "native")
        orig_predict = guider.outer_predict_noise
        nag_mod = getattr(slrd_runtime_module, "krea2_nag", None)
        if nag_mod is not None and hasattr(nag_mod, "installed"):
            nag_owner = nag_mod.installed(getattr(guider, "model_options", None) or {})
        else:
            to = ((getattr(guider, "model_options", None) or {}).get("transformer_options") or {})
            nag_owner = to.get("krea2_nag_v1")

        def effective_fn(sigma: float, call_opts: Optional[Dict[str, Any]] = None) -> Tuple[bool, str, Dict[str, Any]]:
            if nag_owner is None:
                return False, "no_krea2_nag_owner", {"sigma": sigma}
            # Read-only inspection using sigma tensor (never calls owner.stats mutators).
            s_tok = torch.tensor([sigma], dtype=torch.float32)
            fake_opts: Dict[str, Any] = {"sigmas": s_tok}
            call_to = (call_opts or {}).get("transformer_options") or {}
            if "sample_sigmas" in call_to:
                fake_opts["sample_sigmas"] = call_to["sample_sigmas"]
            try:
                reg = nag_owner.regime(fake_opts)
            except Exception as exc:
                return True, f"regime_unavailable:{type(exc).__name__}", {"sigma": sigma}
            if reg is False:
                return False, "outside_window_or_zero_weight", {"regime": None}
            return True, "nag_regime_active", {"regime": repr(reg)}

        out_fn = getattr(getattr(model, "model", None), "process_latent_out", None)
        cond_id = f"len_pos={len(positive) if positive is not None else 0}"
        guider.outer_predict_noise = probe.wrap_predict(
            orig_predict,
            stage_id=stage_id,
            configured_strength=configured_strength or {"cfg": float(cfg), "stage": stage_id},
            effective_fn=effective_fn,
            conditioning_id=cond_id,
            process_latent_out=out_fn,
        )
        return guider

    slrd_runtime_module.create_cfg_guider = wrapped_create
    try:
        yield probe
    finally:
        slrd_runtime_module.create_cfg_guider = original_create


MEASUREMENT_PROTOCOLS = {
    "dwarfism_structural": {
        "framing": "full_body_centered_eye_level",
        "required_landmarks": [
            "crown", "chin", "shoulder_mid", "hip_mid",
            "elbow_L/R", "wrist_L/R", "knee_L/R", "ankle_L/R",
        ],
        "scale_invariant_ratios": [
            "head_height / total_standing_height",
            "torso_length / leg_length",
            "upper_arm_length / torso_length",
            "forearm_length / upper_arm_length",
            "thigh_length / torso_length",
            "shin_length / thigh_length",
        ],
        "anti_confound": "Do NOT score apparent image-space height alone; control camera focal length, crop, and pose.",
        "coherence_checks": ["limb_count", "joint_orientation", "double_silhouette_or_ghosting"],
    },
    "fish_skin_appearance": {
        "anatomy_preservation": "Verify human skeletal proportions remain within baseline variance.",
        "metrics": [
            "scale_presence_and_coverage_over_skin_mask",
            "high_freq_periodic_texture_power_inside_vs_outside_skin_mask",
            "background_and_clothing_leakage_lpips_vs_neutral",
            "specular_iridescence_and_boundary_coherence",
        ],
        "validation": "Validate automated segmentation/texture metrics against blinded human rating on >=20 paired images.",
    },
}


def _self_test() -> None:
    """CPU-only schema and serialization check (NOT a GPU or production compatibility test)."""
    probe = EarlySemanticProbe()
    probe.records.append(EvaluationRecord(
        global_eval_index=0, stage_eval_index=0, solver_iteration=0, eval_role="predictor",
        stage_id="planner", latent_hw=(96, 64), sigma=1.0, model_timestep=1000.0,
        configured_strength={"mode": "selective_log_odds", "gain": 1.5, "mass_policy": "preserve_text_mass"},
        effective_strength={"sigma_weight": 1.0, "log_gain": math.log(1.5)},
        semantic_active=True, activation_reason="in_window_constant",
        conditioning_id="sha256:placeholder", x0_rms=0.0, x0_l2=0.0,
    ))
    serialized = json.dumps({"kind": "eval", **asdict(probe.records[0])}, sort_keys=True)
    parsed = json.loads(serialized)
    assert parsed["model_timestep"] == 1000.0
    assert "dwarfism_structural" in MEASUREMENT_PROTOCOLS
    assert "fish_skin_appearance" in MEASUREMENT_PROTOCOLS
    assert callable(patch_slrd_runtime)
    print(
        "SYNTHETIC SELF-TEST PASSED (schema/serialization only; "
        "does NOT establish GPU or production checkpoint compatibility). "
        f"torch_available={torch is not None}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run CPU-only schema self-test without PyTorch.")
    parser.add_argument("--print-protocols", action="store_true", help="Print structural and appearance protocols as JSON.")
    args = parser.parse_args()
    if args.self_test:
        _self_test()
    elif args.print_protocols:
        print(json.dumps(MEASUREMENT_PROTOCOLS, indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
