from __future__ import annotations

import contextvars
import copy
from contextlib import contextmanager, nullcontext
import logging
import math
import sys
import time
import types
from dataclasses import asdict, dataclass, field
import dataclasses
from functools import wraps
from typing import Any, Optional

import torch

import comfy.model_management
import comfy.model_sampling
import comfy.sample
import comfy.samplers
import comfy.utils
import latent_preview

from .auto_refinement import (
    RefinementRestart, choose_refinement_restart, apply_refinement_step_budget,
)
from .krea2_flow import build_patch_coupled_noise, patch_lattice_metrics, patch_lattice_modes
from .spectral_progressive import (
    describe_calibration,
    expand_flow_state,
    handoff_activation_sigma,
    spectral_transition_sigmas,
    transition_steps,
    validate_calibration,
)
from .latent_upscale import (
    LATENT_UPSCALE_METHODS,
    enlarge_completed_latent,
    ensure_latent_upscaler,
)

from . import krea2_nag
from .slrd_core import (
    TrajectoryRecorder,
    build_nested_noise,
    clone_latent,
    init_scale_lock_state,
    latent_manifold_compand,
    latent_target_hw_from_megapixels,
    intermediate_stage_hw,
    resolve_scale_lock_step_index,
    resize_4d_tensor,
    resize_latent_dict,
    resize_mask,
    residual_lock_multiband,
    scale_lock_anchor_for,
    scale_lock_full_lock_active,
    full_lock_prefix_length,
    flow_euler_locked_clean_state,
    scale_lock_manifold_mask_for,
    scale_lock_manifold_strength_for_step,
    scale_lock_mask_for,
    scale_lock_strengths_for_step,
)


_LOGGER = logging.getLogger(__name__)



_SPECTRUM_RUNTIME = "comfyui_spectrum_krea2.runtime"
_SPECTRUM_STAGE_OPTION = "spectrum_krea2_stage"


def _spectrum_runtime_modules():
    # ComfyUI imports custom nodes under path-derived module names.
    return [module for name, module in list(sys.modules.items()) if module is not None
            and (name == _SPECTRUM_RUNTIME or name.endswith("." + _SPECTRUM_RUNTIME))]


def _spectrum_force_native_vars(*, all_samplers: bool = False) -> list:
    """Locate the selected flag on the actual loaded Spectrum runtime."""
    selected = "FORCE_NATIVE_ALL_SAMPLERS" if all_samplers else "FORCE_NATIVE"
    found = []
    for module in _spectrum_runtime_modules():
        var = getattr(module, selected, None)
        if all_samplers and not isinstance(var, contextvars.ContextVar):
            raise RuntimeError(
                "Planner-native Spectrum control requires a Spectrum Krea 2 "
                "runtime with FORCE_NATIVE_ALL_SAMPLERS support (v0.2.0 or later)"
            )
        if isinstance(var, contextvars.ContextVar) and var not in found:
            found.append(var)
    return found


@contextmanager
def _diagnostic_spectrum_scope():
    """Give extra sampling calls their own sessions and report sink."""
    reports = []
    values = {}
    for module in _spectrum_runtime_modules():
        for name, value in (("CURRENT", None), ("REPORTS", reports)):
            var = getattr(module, name, None)
            if isinstance(var, contextvars.ContextVar):
                values[var] = value
    tokens = [(var, var.set(value)) for var, value in values.items()]
    try:
        yield reports
    finally:
        for var, token in reversed(tokens):
            var.reset(token)


@contextmanager
def sa_native_only_scope(enabled: bool, *, all_samplers: bool = False):
    """Suppress Spectrum forecasts in the selected invocation-local scope.

    The default retains SA-only behavior. The planner uses all_samplers=True,
    which resets before target stages; nested calls and exceptions are safe.
    Standalone Scale-Locked works when Spectrum is not installed.
    """
    if not enabled:
        yield
        return
    tokens = [(var, var.set(True)) for var in _spectrum_force_native_vars(
        all_samplers=all_samplers
    )]
    try:
        yield
    finally:
        for var, token in reversed(tokens):
            var.reset(token)


class _NullPreviewCallback:
    def __call__(self, step, x0, x, total_steps):
        del step, x0, x, total_steps


_CONSERVATIVE_SAFE_SAMPLERS = {
    "ddim",
    "euler",
    "euler_cfg_pp",
    "heun",
    "lcm",
    "dpmpp_2m",
    "dpmpp_2m_cfg_pp",
    # Deterministic, one denoiser evaluation per step, history built only
    # from (x, denoised) pairs: planner anchors map one-to-one onto steps.
    "deis",
    "gradient_estimation",
    "ipndm",
    "ipndm_v",
    "res_multistep",
}

# Native ComfyUI samplers offered by the Krea 2 node. All make exactly one
# denoiser evaluation per outer step, so native solver state survives the
# planner-prediction substitution on fully locked steps. ER-SDE is stochastic:
# its per-step noise is patch-coupled across planner and target canvases.
# CFG++ variants require side-channel unconditional predictions and are excluded.
# Euler alone permits the closed-form flow handoff.
KREA2_SAMPLERS = (
    "euler",
    "dpmpp_2m",
    "res_multistep",
    "deis",
    "ipndm",
    "ipndm_v",
    "gradient_estimation",
    "er_sde",
    "sa_solver",
    "sa_solver_pece",
)


def krea2_sampler_names() -> list[str]:
    """Krea 2 node solvers that the installed ComfyUI provides, Euler first."""
    available = set(compat_sampler_names())
    return [name for name in KREA2_SAMPLERS if name in available]


_ER_SDE_TYPES = ("ER-SDE", "Reverse-time SDE", "ODE")
_SEED_MASK = (1 << 64) - 1


@dataclass(frozen=True)
class Krea2ERSDENoiseScaler:
    """Same three scaler families as ComfyUI's SamplerER_SDE node."""

    solver_type: str
    eta: float

    def __call__(self, x):
        if self.solver_type == "ODE" or self.eta == 0.0:
            return x
        if self.solver_type == "Reverse-time SDE":
            return x ** (self.eta + 1.0)
        return x * ((x ** 0.3).exp() + 10.0) ** self.eta


def krea2_er_sde_options(solver_type="ER-SDE", max_stage=3, eta=1.0, s_noise=1.0) -> dict:
    """Validate parameters before sampling; ODE/eta=0 disables stochasticity."""
    if solver_type not in _ER_SDE_TYPES:
        raise ValueError("ER-SDE solver type must be ER-SDE, Reverse-time SDE or ODE")
    if isinstance(max_stage, bool) or not isinstance(max_stage, int) or not 1 <= max_stage <= 3:
        raise ValueError("ER-SDE max_stage must be an integer in [1, 3]")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or
           not math.isfinite(v) for v in (eta, s_noise)):
        raise ValueError("ER-SDE eta and s_noise must be finite numbers")
    if not (0.0 <= eta <= 10.0 and 0.0 <= s_noise <= 100.0):
        raise ValueError("ER-SDE eta or s_noise is outside its ComfyUI input range")
    if solver_type == "ODE" or eta == 0.0:
        solver_type, s_noise = "ODE", 0.0
    return {
        "max_stage": max_stage,
        "s_noise": float(s_noise),
        "noise_scaler": Krea2ERSDENoiseScaler(solver_type, float(eta)),
    }


def effective_er_sde_sigmas(sigmas: torch.Tensor, model) -> torch.Tensor:
    """Native SNR solver first-sigma correction shared by ER-SDE and SA-Solver."""
    from comfy.k_diffusion.sampling import offset_first_sigma_for_snr
    return offset_first_sigma_for_snr(sigmas, _model_sampling_obj(model))


SA_SOLVER_NAMES = frozenset(("sa_solver", "sa_solver_pece"))
SNR_SOLVER_NAMES = SA_SOLVER_NAMES | {"er_sde"}


def krea2_sa_solver_options(
    model, *, eta=1.0, sde_start_percent=0.2, sde_end_percent=0.8,
    s_noise=1.0, predictor_order=3, corrector_order=4, simple_order_2=False,
) -> dict:
    """ComfyUI SamplerSASolver options, using native model percent->sigma."""
    values = (eta, sde_start_percent, sde_end_percent, s_noise)
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
        raise ValueError("SA-Solver eta, SDE percentages and s_noise must be finite")
    if not (0 <= eta <= 10 and 0 <= s_noise <= 100 and
            0 <= sde_start_percent <= sde_end_percent <= 1):
        raise ValueError("SA-Solver SDE interval and noise values are invalid")
    if (type(predictor_order) is not int or not 1 <= predictor_order <= 6 or
            type(corrector_order) is not int or not 0 <= corrector_order <= 6 or
            type(simple_order_2) is not bool):
        raise ValueError("SA-Solver predictor/corrector order or simple_order_2 is invalid")
    from comfy.k_diffusion.sa_solver import get_tau_interval_func
    model_sampling = _model_sampling_obj(model)
    start_sigma = model_sampling.percent_to_sigma(sde_start_percent)
    end_sigma = model_sampling.percent_to_sigma(sde_end_percent)
    return {
        "tau_func": get_tau_interval_func(start_sigma, end_sigma, eta=float(eta)),
        "s_noise": float(s_noise),
        "predictor_order": predictor_order,
        "corrector_order": corrector_order,
        "simple_order_2": simple_order_2,
    }


def _er_sde_seed(seed: int, step: int, level: int) -> int:
    """Independent, reproducible Gaussian fields across steps and patch levels."""
    x = (int(seed) ^ 0xD1B54A32D192ED03 ^
         ((int(step) + 1) * 0x9E3779B97F4A7C15) ^
         ((int(level) + 2) * 0x94D049BB133111EB)) & _SEED_MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _SEED_MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _SEED_MASK
    return (x ^ (x >> 31)) & _SEED_MASK


class Krea2PatchCoupledERSDENoise:
    """One iid Gaussian increment per native ER-SDE noise step.

    Every pass regenerates the same coarse increment from the absolute outer
    step index. A retimed pass keeps the original two-step suffix's index
    as a common random number while taking its increment amplitude from
    the native solver on the retimed interval. Target increments are lifted
    through the resolution stages' patch-phase hierarchy, preserving a Gaussian marginal at
    every scale and coupling their coarse stochastic layout. No state escapes
    this sampler invocation.
    """

    def __init__(self, low_shape, stage_shapes, stage_index, seed, start_step, sigmas, device, dtype):
        self.low_shape = tuple(low_shape)
        self.stage_shapes = tuple(tuple(shape) for shape in stage_shapes)
        self.stage_index = int(stage_index)
        self.seed = int(seed)
        self.start_step = int(start_step)
        self.sigmas = tuple(float(s) for s in sigmas.detach().cpu().tolist())
        self.device = torch.device(device)
        self.dtype = dtype
        self.cursor = 0
        if not (-1 <= self.stage_index < len(self.stage_shapes)):
            raise ValueError("ER-SDE noise stage index is invalid")

    def __call__(self, sigma, sigma_next):
        i = self.cursor
        if i + 1 >= len(self.sigmas):
            raise RuntimeError("ER-SDE requested extra stochastic noise outside its sigma schedule")
        # The native solver offsets the first flow sigma to avoid infinite
        # log-SNR. The expected schedule was corrected before constructing us.
        if (not math.isclose(float(sigma), self.sigmas[i], rel_tol=1e-5, abs_tol=1e-6)
                or not math.isclose(float(sigma_next), self.sigmas[i + 1],
                                    rel_tol=1e-5, abs_tol=1e-6)):
            raise RuntimeError("ER-SDE noise request is out of native sigma order")
        self.cursor += 1
        step = self.start_step + i
        generator = torch.Generator(device="cpu")
        generator.manual_seed(_er_sde_seed(self.seed, step, -1))
        field = torch.randn(self.low_shape, generator=generator,
                            device="cpu", dtype=torch.float32).to(self.device)
        for level in range(self.stage_index + 1):
            field = build_patch_coupled_noise(
                field, self.stage_shapes[level], _er_sde_seed(self.seed, step, level)
            )
        return field.to(device=self.device, dtype=self.dtype)



class Krea2PatchCoupledSANoise(Krea2PatchCoupledERSDENoise):
    """Native SA-Solver may request stochastic increments only in its SDE window.

    Locate the actual sigma pair instead of advancing a dense step cursor;
    this preserves common coarse noise even when stochastic intervals skip
    steps, restart at release, or disable noise entirely.
    """

    def __call__(self, sigma, sigma_next):
        for i in range(self.cursor, len(self.sigmas) - 1):
            if (math.isclose(float(sigma), self.sigmas[i], rel_tol=1e-5, abs_tol=1e-6)
                    and math.isclose(float(sigma_next), self.sigmas[i + 1],
                                     rel_tol=1e-5, abs_tol=1e-6)):
                self.cursor = i
                return super().__call__(sigma, sigma_next)
        raise RuntimeError("SA-Solver stochastic increment was requested out of sigma order")


def _krea2_sampler_object(
    sampler_name: str, sampler_options: Optional[dict], *,
    model, low_shape: tuple, stage_shapes: tuple, stage_index: int,
    seed: int, start_step: int, sigmas: torch.Tensor, noise_like: torch.Tensor,
):
    # The generic SLRD node preserves its caller-selected native sampler.
    # Only the Krea 2 node passes validated options and enables patch coupling.
    if sampler_name not in SNR_SOLVER_NAMES or sampler_options is None:
        return comfy.samplers.sampler_object(sampler_name)
    options = dict(sampler_options)
    if sampler_name in SA_SOLVER_NAMES and sampler_name == "sa_solver":
        options["use_pece"] = False
    if options.get("s_noise", 1.0) > 0.0:
        noise_cls = (Krea2PatchCoupledSANoise if sampler_name in SA_SOLVER_NAMES
                     else Krea2PatchCoupledERSDENoise)
        options["noise_sampler"] = noise_cls(
            low_shape=low_shape, stage_shapes=stage_shapes, stage_index=stage_index,
            seed=seed, start_step=start_step,
            sigmas=effective_er_sde_sigmas(sigmas, model),
            device=_resolve_sampler_device(model, noise_like.device),
            dtype=noise_like.dtype,
        )
    # Keep ComfyUI's native stochastic Adams/ER-SDE integration and history.
    return comfy.samplers.ksampler(sampler_name, options)


LOCK_SCHEDULE_OPTIONS = [
    "linear",
    "cosine",
    "flat",
    "smoothstep",
    "smootherstep",
    "ease_in",
    "ease_out",
    "ease_in_out",
    "hold_then_drop",
    "fast_drop",
]

MID_SCHEDULE_OPTIONS = ["linked", *LOCK_SCHEDULE_OPTIONS]


@dataclass
class ScaleLockConfig:
    lock_strength: float
    lock_strength_start: float
    lock_strength_end: float
    cutoff: float
    mid_cutoff: float
    mid_strength: float
    schedule: str
    schedule_power: float
    schedule_hold: float
    mid_strength_start: float
    mid_strength_end: float
    mid_schedule: str
    mid_schedule_power: float
    mid_schedule_hold: float
    spatial_mask: Optional[torch.Tensor] = None
    manifold_enabled: bool = False
    manifold_strength: float = 0.0
    manifold_strength_start: float = 1.0
    manifold_strength_end: float = 0.0
    manifold_schedule: str = "ease_out"
    manifold_schedule_power: float = 2.0
    manifold_schedule_hold: float = 0.0
    manifold_cutoff: float = 0.18
    manifold_radial_strength: float = 1.0
    manifold_anisotropy: float = 0.15
    manifold_translation_strength: float = 1.0
    manifold_anchor_mix: float = 0.18
    manifold_mean_anchor_mix: float = 0.12
    manifold_contrast_restore: float = 0.10
    manifold_energy_tether: float = 0.0
    manifold_channel_tether: float = 0.0
    manifold_energy_gain_cap: float = 1.75
    manifold_max_shift_px: float = 3.0
    manifold_spatial_mask: Optional[torch.Tensor] = None
    # Target steps whose input sigma exceeds this value use the planner
    # prediction in every frequency band. None disables the full lock.
    full_lock_sigma: Optional[float] = None


@dataclass
class ScaleLockedRuntimeContext:
    model: Any
    highres_latent: dict
    lowres_latent: dict
    lowres_out: dict
    sigmas: torch.Tensor
    anchors_x0: list[torch.Tensor]
    planner_sigmas: list[float]
    highres_noise: torch.Tensor
    noise_seed: int
    pece_corrected_anchors: Optional[list[Optional[torch.Tensor]]] = None

    def prepared_noise(self) -> "ScaleLockedPreparedNoise":
        return ScaleLockedPreparedNoise(self.highres_noise, self.noise_seed)


@dataclass
class ScaleLockedSampleResult:
    output: dict
    lowres_planner: dict
    denoised_output: dict


class ScaleLockedPreparedNoise:
    def __init__(self, noise_tensor: torch.Tensor, seed: int):
        self._noise_tensor = noise_tensor.detach().to(device="cpu").contiguous().clone()
        self.seed = int(seed)

    def generate_noise(self, latent: dict) -> torch.Tensor:
        latent_samples = latent["samples"]
        if tuple(latent_samples.shape) != tuple(self._noise_tensor.shape):
            raise ValueError(
                "ScaleLockedPreparedNoise expected latent shape "
                f"{tuple(self._noise_tensor.shape)} but received {tuple(latent_samples.shape)}."
            )
        return self._noise_tensor.clone()


def _normalize_sampler_name(name: str) -> str:
    return str(name).strip().lower()


def guard_sampler_alignment(sampler_name: str, mode: str) -> None:
    mode = str(mode).strip().lower()
    if mode == "off":
        return

    normalized = _normalize_sampler_name(sampler_name)
    if normalized in _CONSERVATIVE_SAFE_SAMPLERS:
        return

    msg = (
        "ScaleLockedResidualKSampler: sampler "
        f"'{sampler_name}' is outside the conservative SLRD alignment-safe allowlist. "
        "The node will still work in many cases, but planner/high-res anchor matching is less trustworthy "
        "for samplers with more complex internal evaluation patterns."
    )
    if mode == "error":
        raise ValueError(msg)
    _LOGGER.warning(msg)


def compat_sampler_names():
    return getattr(comfy.samplers, "SAMPLER_NAMES", comfy.samplers.KSampler.SAMPLERS)


def compat_scheduler_names():
    return getattr(comfy.samplers, "SCHEDULER_NAMES", comfy.samplers.KSampler.SCHEDULERS)


def clean_latent(latent: dict) -> dict:
    out = clone_latent(latent)
    out.pop("downscale_ratio_spacial", None)
    return out


def _model_sampling_obj(model):
    if hasattr(model, "get_model_object"):
        return model.get_model_object("model_sampling")
    if hasattr(model, "model") and hasattr(model.model, "model_sampling"):
        return model.model.model_sampling
    raise AttributeError("Unable to resolve model_sampling from the ComfyUI model patcher.")


def calculate_sigmas(model, scheduler: str, steps: int, denoise: float) -> torch.Tensor:
    total_steps = int(steps)
    if denoise < 1.0:
        if denoise <= 0.0:
            return torch.FloatTensor([])
        total_steps = int(steps / denoise)
    sigmas = comfy.samplers.calculate_sigmas(_model_sampling_obj(model), scheduler, total_steps).cpu()
    if denoise < 1.0:
        sigmas = sigmas[-(steps + 1) :]
    return sigmas


def prepare_noise(latent_samples: torch.Tensor, seed: int, batch_inds=None, disable_noise: bool = False) -> torch.Tensor:
    if disable_noise:
        return torch.zeros(latent_samples.size(), dtype=latent_samples.dtype, layout=latent_samples.layout, device="cpu")
    # Use the same draws as prepare_noise without reseeding every device.
    generator = torch.Generator(device="cpu").manual_seed(seed)
    if latent_samples.is_nested:
        return comfy.nested_tensor.NestedTensor([
            comfy.sample.prepare_noise_inner(t, generator, batch_inds) for t in latent_samples.unbind()
        ])
    return comfy.sample.prepare_noise_inner(latent_samples, generator, batch_inds)


def _resolve_sampler_device(model_or_wrap, fallback: torch.device) -> torch.device:
    for obj in (
        model_or_wrap,
        getattr(model_or_wrap, "inner_model", None),
        getattr(model_or_wrap, "model", None),
        getattr(model_or_wrap, "model_patcher", None),
    ):
        if obj is None:
            continue
        device = getattr(obj, "load_device", None)
        if device is not None:
            return device
    return fallback


def fix_latent_channels(model, latent_dict: dict) -> dict:
    out = clone_latent(latent_dict)
    ratio = out.get("downscale_ratio_spacial", None)
    out["samples"] = comfy.sample.fix_empty_latent_channels(model, out["samples"], ratio)
    return out


def make_lowres_latent(latent: dict, target_megapixels: float) -> dict:
    low_hw = latent_target_hw_from_megapixels(latent["samples"], target_megapixels)
    return resize_latent_dict(latent, low_hw)


def _store_dtype_for(x: torch.Tensor) -> torch.dtype:
    if x.dtype in (torch.float32, torch.float16, torch.bfloat16):
        return x.dtype
    return torch.float32


def prepare_spatial_lock_mask(mask: Optional[torch.Tensor], latent_samples: torch.Tensor) -> Optional[torch.Tensor]:
    if mask is None:
        return None
    return resize_mask(mask, tuple(latent_samples.shape[-2:]), latent_samples.shape[0], latent_samples.shape[1])


def make_preview_callback(model, steps: int, x0_output: dict):
    try:
        return latent_preview.prepare_callback(model, max(0, steps), x0_output)
    except Exception:
        return _NullPreviewCallback()


def _planner_sigmas_for_recorded_steps(sigmas: torch.Tensor, recorded_steps: int) -> list[float]:
    if recorded_steps <= 0:
        return []

    sigma_values = [float(v) for v in sigmas.detach().flatten().cpu().tolist()]
    if not sigma_values:
        return []

    visible_sigmas = sigma_values[:-1] if len(sigma_values) > 1 else sigma_values
    if not visible_sigmas:
        visible_sigmas = sigma_values

    if recorded_steps <= len(visible_sigmas):
        return visible_sigmas[:recorded_steps]
    return visible_sigmas + [visible_sigmas[-1]] * (recorded_steps - len(visible_sigmas))


def noise_seed(noise) -> int:
    try:
        return int(getattr(noise, "seed", 0))
    except Exception:
        return 0


def generate_noise_for_latent(noise, latent: dict) -> torch.Tensor:
    generated = noise.generate_noise(latent)
    if not isinstance(generated, torch.Tensor):
        raise TypeError("ScaleLockedResidualSamplerCustomAdvanced currently supports tensor noise only.")
    return generated


def _apply_manifold_compand_to_noise_prediction(guider, working_noise: torch.Tensor, anchor: torch.Tensor, idx: int) -> torch.Tensor:
    manifold_strength = scale_lock_manifold_strength_for_step(guider, idx)
    if manifold_strength <= 0.0:
        return working_noise

    mask = scale_lock_manifold_mask_for(guider, working_noise)
    corrected = latent_manifold_compand(
        working_noise,
        anchor,
        mask=mask,
        strength=manifold_strength,
        cutoff=guider._slrd_manifold_cutoff,
        radial_strength=guider._slrd_manifold_radial_strength,
        anisotropy=guider._slrd_manifold_anisotropy,
        translation_strength=guider._slrd_manifold_translation_strength,
        anchor_mix=guider._slrd_manifold_anchor_mix,
        mean_anchor_mix=guider._slrd_manifold_mean_anchor_mix,
        contrast_restore=guider._slrd_manifold_contrast_restore,
        energy_tether=guider._slrd_manifold_energy_tether,
        channel_tether=guider._slrd_manifold_channel_tether,
        energy_gain_cap=guider._slrd_manifold_energy_gain_cap,
        max_shift_px=guider._slrd_manifold_max_shift_px,
    )
    if mask is not None:
        corrected = working_noise + mask * (corrected - working_noise)
    return corrected


def apply_scale_lock_to_noise_prediction(guider, base_noise: torch.Tensor, x, timestep):
    del x
    if not getattr(guider, "_slrd_anchors_x0_cpu", None):
        return base_noise

    idx = resolve_scale_lock_step_index(guider, timestep)
    anchor = scale_lock_anchor_for(guider, idx, base_noise)

    if scale_lock_full_lock_active(guider, timestep):
        mask = scale_lock_mask_for(guider, base_noise)
        if mask is None:
            # The anchor may alias stored planner state; never hand it out.
            return anchor.clone()
        return base_noise + mask * (anchor - base_noise)

    corrected = base_noise
    low_strength, mid_strength = scale_lock_strengths_for_step(guider, idx)
    if low_strength > 0.0 or mid_strength > 0.0:
        corrected = residual_lock_multiband(
            corrected,
            anchor,
            low_strength=low_strength,
            mid_strength=mid_strength,
            low_cutoff=guider._slrd_cutoff,
            mid_cutoff=guider._slrd_mid_cutoff,
        )

        mask = scale_lock_mask_for(guider, corrected)
        if mask is not None:
            corrected = base_noise + mask * (corrected - base_noise)

    corrected = _apply_manifold_compand_to_noise_prediction(guider, corrected, anchor, idx)
    return corrected


def locked_planner_prediction(guider, x: torch.Tensor, timestep) -> Optional[torch.Tensor]:
    """Planner prediction for a fully locked step, or None if the model must run.

    ``apply_scale_lock_to_noise_prediction`` discards the target prediction
    entirely during an unmasked full lock, so returning this directly yields
    the same denoised value without the target model evaluation. Masked locks
    blend the target prediction and return None.
    """
    if not getattr(guider, "_slrd_anchors_x0_cpu", None):
        return None
    if not scale_lock_full_lock_active(guider, timestep):
        return None
    if scale_lock_mask_for(guider, x) is not None:
        return None
    idx = resolve_scale_lock_step_index(guider, timestep)
    # The anchor may alias stored planner state; never hand it out.
    return scale_lock_anchor_for(guider, idx, x).clone()


@dataclass
class Krea2NAGRequest:
    """Invocation-local NAG configuration and the stage installations it made."""
    settings: krea2_nag.NAGSettings
    owners: list
    # Latent (h, w) of this invocation's planner: the reference grid of ASAG
    # resolution compensation with resolution_reference=planner.
    planner_latent_hw: Optional[tuple] = None
    # (number of installed owners before it, stage role) of each guider that got no installation
    # (outside every scope, or identity operators): passes without guidance in the provenance.
    skipped: list = field(default_factory=list)


_NAG_REQUEST = contextvars.ContextVar("slrd_krea2_nag_request", default=None)


@contextmanager
def krea2_nag_scope(settings: Optional[krea2_nag.NAGSettings]):
    """Scope NAG to the Krea 2 stage guiders created inside this invocation.

    A disabled invocation also sets its own (empty) request, so a nested
    invocation never inherits an enclosing invocation's NAG.
    """
    enclosing = _NAG_REQUEST.get()
    request = None if settings is None else Krea2NAGRequest(
        settings, [], None if enclosing is None else enclosing.planner_latent_hw)
    token = _NAG_REQUEST.set(request)
    try:
        yield request
    finally:
        _NAG_REQUEST.reset(token)


def note_planner_latent(lowres_latent: dict) -> None:
    """Record the planner grid of the active NAG/ASAG request (no-op without one)."""
    request = _NAG_REQUEST.get()
    if request is not None:
        request.planner_latent_hw = tuple(int(v) for v in lowres_latent["samples"].shape[-2:])


def _with_stage_nag(model, model_options: dict, negative, stage: str, positive=None) -> dict:
    """Return private model options with NAG for ``stage`` when requested."""
    request = _NAG_REQUEST.get()
    if request is None:
        return model_options
    import comfy.model_patcher
    options = comfy.model_patcher.create_model_options_clone(model_options)
    reference = None
    if request.planner_latent_hw is not None:
        reference = krea2_nag.image_tokens(krea2_nag._diffusion_model(model), request.planner_latent_hw)
    owner = krea2_nag.install(options, model, request.settings, negative, stage, positive=positive,
                              reference_tokens=reference)
    if owner is None:
        _LOGGER.info("Krea 2 NAG: stage=%s is outside nag_stage_scope=%s or its effective operator is an "
                     "identity; native attention", stage, request.settings.stage_scope)
        request.skipped.append((len(request.owners), stage))
        return model_options
    request.owners.append(owner)
    return options


def create_cfg_guider(model, positive, negative, cfg, *, spectrum_stage=None, nag_stage=None):
    guider = comfy.samplers.CFGGuider(model)
    if spectrum_stage is not None:
        # CFGGuider initially aliases the MODEL's options. Stage metadata
        # belongs to this sampler call, including when the MODEL is reused.
        guider.model_options = {**guider.model_options, _SPECTRUM_STAGE_OPTION: spectrum_stage}
        guider.model_options = _with_stage_nag(model, guider.model_options, negative,
                                               spectrum_stage if nag_stage is None else nag_stage,
                                               positive=positive)
        owner = krea2_nag.installed(guider.model_options)
        if owner is not None:
            # Count predictions the sampler requests from this pass. Scale-lock
            # wrappers installed later answer composition-locked steps before
            # this point, so a fully locked pass legitimately requests none.
            requested = guider.predict_noise

            def _nag_requested(self, x, timestep, model_options=None, seed=None):
                owner.stats.requests += 1
                with krea2_nag.profile_range(owner.stage_role, x.device, "model_prediction"):
                    return requested(x, timestep, model_options=model_options, seed=seed)

            guider.predict_noise = types.MethodType(_nag_requested, guider)
    guider.set_conds(positive, negative)
    guider.set_cfg(cfg)
    return guider


def clone_guider_for_scale_lock(guider):
    cloned = copy.copy(guider)
    if hasattr(guider, "__dict__"):
        cloned.__dict__ = dict(guider.__dict__)

    original_predict_noise = getattr(cloned, "_slrd_original_predict_noise", None)
    if original_predict_noise is not None:
        if isinstance(original_predict_noise, types.MethodType):
            cloned.predict_noise = types.MethodType(original_predict_noise.__func__, cloned)
        else:
            cloned.predict_noise = original_predict_noise

    stale_keys = [key for key in getattr(cloned, "__dict__", {}) if key.startswith("_slrd_")]
    for key in stale_keys:
        delattr(cloned, key)

    return cloned


def apply_scale_lock_to_guider(
    guider,
    runtime: ScaleLockedRuntimeContext,
    config: ScaleLockConfig,
    skip_locked_model_calls: bool = False,
):
    spatial_mask = prepare_spatial_lock_mask(config.spatial_mask, runtime.highres_latent["samples"])
    manifold_spatial_mask = prepare_spatial_lock_mask(
        config.manifold_spatial_mask if config.manifold_spatial_mask is not None else config.spatial_mask,
        runtime.highres_latent["samples"],
    )
    init_scale_lock_state(
        guider,
        model=runtime.model,
        anchors_x0_cpu=runtime.anchors_x0,
        planner_sigmas=runtime.planner_sigmas,
        lock_strength=config.lock_strength,
        lock_strength_start=config.lock_strength_start,
        lock_strength_end=config.lock_strength_end,
        cutoff=config.cutoff,
        mid_cutoff=config.mid_cutoff,
        mid_strength=config.mid_strength,
        schedule=config.schedule,
        schedule_power=config.schedule_power,
        schedule_hold=config.schedule_hold,
        mid_strength_start=config.mid_strength_start,
        mid_strength_end=config.mid_strength_end,
        mid_schedule=config.mid_schedule,
        mid_schedule_power=config.mid_schedule_power,
        mid_schedule_hold=config.mid_schedule_hold,
        spatial_mask=spatial_mask,
        manifold_enabled=config.manifold_enabled,
        manifold_strength=config.manifold_strength,
        manifold_strength_start=config.manifold_strength_start,
        manifold_strength_end=config.manifold_strength_end,
        manifold_schedule=config.manifold_schedule,
        manifold_schedule_power=config.manifold_schedule_power,
        manifold_schedule_hold=config.manifold_schedule_hold,
        manifold_cutoff=config.manifold_cutoff,
        manifold_radial_strength=config.manifold_radial_strength,
        manifold_anisotropy=config.manifold_anisotropy,
        manifold_translation_strength=config.manifold_translation_strength,
        manifold_anchor_mix=config.manifold_anchor_mix,
        manifold_mean_anchor_mix=config.manifold_mean_anchor_mix,
        manifold_contrast_restore=config.manifold_contrast_restore,
        manifold_energy_tether=config.manifold_energy_tether,
        manifold_channel_tether=config.manifold_channel_tether,
        manifold_energy_gain_cap=config.manifold_energy_gain_cap,
        manifold_max_shift_px=config.manifold_max_shift_px,
        manifold_spatial_mask=manifold_spatial_mask,
        full_lock_sigma=config.full_lock_sigma,
    )

    original_predict_noise = getattr(guider, "_slrd_original_predict_noise", guider.predict_noise)
    guider._slrd_original_predict_noise = original_predict_noise
    corrected = runtime.pece_corrected_anchors
    guider._slrd_pece_corrected_anchors = corrected
    guider._slrd_pece_counts = {} if corrected is not None else None
    # A sampler-side latent noise mask is distinct from the scale-lock's
    # spatial mask. Preserve the evaluated path for masked sampling even
    # when the full lock would otherwise discard the target prediction.
    guider._slrd_skip_locked_model_calls = (
        bool(skip_locked_model_calls)
        and not isinstance(runtime.highres_latent.get("noise_mask"), torch.Tensor)
    )

    def _wrapped_predict_noise(self, x, timestep, model_options=None, seed=None):
        if model_options is None:
            model_options = {}
        original_anchors = self._slrd_anchors_x0_cpu
        corrected = getattr(self, "_slrd_pece_corrected_anchors", None)
        if corrected is not None:
            index = resolve_scale_lock_step_index(self, timestep)
            counts = self._slrd_pece_counts
            calls = counts.get(index, 0) + 1
            if calls > 2:
                raise RuntimeError("SA-PECE target made more than two predictions at one sigma")
            counts[index] = calls
            if calls == 2:
                correction = corrected[index]
                if correction is None:
                    raise RuntimeError("SA-PECE corrected planner anchor missing for target")
                # This invocation sees the corrected planner prediction only
                # at the matching sigma. Restore the shared predictor anchors
                # even if CFG/transformer evaluation raises.
                revised = list(original_anchors)
                revised[index] = correction
                self._slrd_anchors_x0_cpu = revised
        try:
            if getattr(self, "_slrd_skip_locked_model_calls", False):
                locked = locked_planner_prediction(self, x, timestep)
                if locked is not None:
                    return locked
            base_noise = self._slrd_original_predict_noise(x, timestep, model_options=model_options, seed=seed)
            return apply_scale_lock_to_noise_prediction(self, base_noise, x, timestep)
        finally:
            self._slrd_anchors_x0_cpu = original_anchors

    guider.predict_noise = types.MethodType(_wrapped_predict_noise, guider)
    return guider


def restore_original_predict_noise(guider) -> None:
    original_predict_noise = getattr(guider, "_slrd_original_predict_noise", None)
    if original_predict_noise is not None:
        guider.predict_noise = original_predict_noise


def _planner_callback(model, recorder: TrajectoryRecorder, sigmas: torch.Tensor):
    """Record planner anchors and report progress like the other passes."""
    preview = make_preview_callback(model, max(0, len(sigmas) - 1), {})

    def callback(step, x0, x, total_steps):
        recorder.callback(step, x0, x, total_steps)
        preview(step, x0, x, total_steps)

    return callback


def _run_lowres_planner_advanced(
    *,
    guider,
    sampler,
    sigmas: torch.Tensor,
    lowres_latent: dict,
    noise,
    pin_anchors: bool,
) -> tuple[dict, list[torch.Tensor], list[float], torch.Tensor]:
    model = guider.model_patcher
    lowres_latent = fix_latent_channels(model, lowres_latent)
    latent_samples = lowres_latent["samples"]
    target_device = _resolve_sampler_device(model, latent_samples.device)
    target_dtype = latent_samples.dtype
    latent_samples = latent_samples.to(
        device=target_device,
        dtype=target_dtype,
        non_blocking=True,
    )
    lowres_latent["samples"] = latent_samples
    noise_tensor = generate_noise_for_latent(noise, lowres_latent).to(
        device=target_device,
        dtype=target_dtype,
        non_blocking=True,
    )

    noise_mask = lowres_latent.get("noise_mask", None)
    if isinstance(noise_mask, torch.Tensor):
        noise_mask = noise_mask.to(device=target_device, non_blocking=True)
    sigmas = sigmas.to(device=target_device, non_blocking=True)
    recorder = TrajectoryRecorder(
        store_dtype=_store_dtype_for(latent_samples),
        capture_noisy_xt=False,
        pin_memory=pin_anchors,
    )

    samples = guider.sample(
        noise_tensor,
        latent_samples,
        sampler,
        sigmas,
        denoise_mask=noise_mask,
        callback=_planner_callback(model, recorder, sigmas),
        disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED,
        seed=noise_seed(noise),
    )
    samples = samples.to(comfy.model_management.intermediate_device())

    out = clone_latent(lowres_latent)
    out.pop("downscale_ratio_spacial", None)
    out["samples"] = samples

    planner_sigmas = _planner_sigmas_for_recorded_steps(sigmas, len(recorder.x0_steps))
    recorder.step_sigmas = planner_sigmas
    return out, recorder.x0_steps, planner_sigmas, noise_tensor


def _run_lowres_planner(
    *,
    model,
    positive,
    negative,
    cfg: float,
    sampler_name: str,
    sigmas: torch.Tensor,
    lowres_latent: dict,
    seed: int,
    disable_noise: bool,
    pin_anchors: bool,
    sampler_options: Optional[dict] = None,
) -> tuple[dict, list[torch.Tensor], list[float], torch.Tensor,
           Optional[list[Optional[torch.Tensor]]]]:
    sampler_obj = None
    guider = create_cfg_guider(model, positive, negative, cfg, spectrum_stage="planner")

    lowres_latent = fix_latent_channels(model, lowres_latent)
    latent_samples = lowres_latent["samples"]
    target_device = _resolve_sampler_device(model, latent_samples.device)
    target_dtype = latent_samples.dtype
    latent_samples = latent_samples.to(
        device=target_device,
        dtype=target_dtype,
        non_blocking=True,
    )
    lowres_latent["samples"] = latent_samples
    batch_inds = lowres_latent.get("batch_index", None)
    planner_noise = prepare_noise(
        latent_samples,
        seed=seed,
        batch_inds=batch_inds,
        disable_noise=disable_noise,
    ).to(
        device=target_device,
        dtype=target_dtype,
        non_blocking=True,
    )

    noise_mask = lowres_latent.get("noise_mask", None)
    if isinstance(noise_mask, torch.Tensor):
        noise_mask = noise_mask.to(device=target_device, non_blocking=True)
    sigmas = sigmas.to(device=target_device, non_blocking=True)
    sampler_obj = _krea2_sampler_object(
        sampler_name, sampler_options, model=model, low_shape=tuple(planner_noise.shape),
        stage_shapes=(), stage_index=-1, seed=seed, start_step=0,
        sigmas=sigmas, noise_like=planner_noise,
    )
    recorder = TrajectoryRecorder(
        store_dtype=_store_dtype_for(latent_samples),
        capture_noisy_xt=False,
        pin_memory=pin_anchors,
    )


    pece_corrections = None
    if sampler_name == "sa_solver_pece":
        # Native SA-Solver emits its callback before the corrected-state
        # denoiser evaluation. Capture that separate prediction here; the
        # callback-only trajectory recorder intentionally stores predictors.
        pece_corrections = [None] * (len(sigmas) - 1)
        calls_per_step = [0] * len(pece_corrections)
        effective = effective_er_sde_sigmas(sigmas, model).detach().cpu().tolist()
        predict_native = guider.predict_noise

        def _capture_pece_predictor_and_corrector(self, x, timestep, model_options=None, seed=None):
            sigma = float(timestep.flatten()[0]) if torch.is_tensor(timestep) else float(timestep)
            matches = [i for i, expected in enumerate(effective[:-1])
                       if math.isclose(sigma, float(expected), rel_tol=1e-5, abs_tol=1e-6)]
            if len(matches) != 1:
                raise RuntimeError("SA-PECE planner evaluation did not match its sigma schedule")
            index = matches[0]
            calls_per_step[index] += 1
            if calls_per_step[index] > 2:
                raise RuntimeError("SA-PECE planner unexpectedly evaluated a step more than twice")
            result = predict_native(x, timestep, model_options=model_options, seed=seed)
            if calls_per_step[index] == 2:
                corrected = result
                if isinstance(noise_mask, torch.Tensor):
                    # Predictor anchors come from the sampler callback, after
                    # KSamplerX0Inpaint's mask blend. Apply the same blend so
                    # corrected anchors match them outside the denoised region.
                    corrected = _blend_like_inpaint(
                        self, corrected, timestep, noise_mask, latent_samples, sigmas, model_options or {}
                    )
                pece_corrections[index] = corrected.detach().to(
                    device="cpu", dtype=_store_dtype_for(latent_samples)
                ).contiguous().clone()
            return result

        guider.predict_noise = types.MethodType(_capture_pece_predictor_and_corrector, guider)

    samples = guider.sample(
        planner_noise,
        latent_samples,
        sampler_obj,
        sigmas,
        denoise_mask=noise_mask,
        callback=_planner_callback(model, recorder, sigmas),
        disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED,
        seed=seed,
    )
    samples = samples.to(comfy.model_management.intermediate_device())

    out = clone_latent(lowres_latent)
    out.pop("downscale_ratio_spacial", None)
    out["samples"] = samples

    recorded_sigmas = effective_er_sde_sigmas(sigmas, model) if sampler_name in SNR_SOLVER_NAMES else sigmas
    planner_sigmas = _planner_sigmas_for_recorded_steps(recorded_sigmas, len(recorder.x0_steps))
    recorder.step_sigmas = planner_sigmas
    if pece_corrections is not None:
        order = int((sampler_options or {}).get("corrector_order", 4))
        expected_counts = [1] + [2 if order > 0 else 1] * (len(sigmas) - 2)
        if calls_per_step != expected_counts:
            raise RuntimeError("SA-PECE planner correction evaluation count changed")
        if any((pece_corrections[i] is None) != (expected_counts[i] == 1)
               for i in range(len(calls_per_step))):
            raise RuntimeError("SA-PECE corrected planner prediction is missing")
    return out, recorder.x0_steps, planner_sigmas, planner_noise, pece_corrections


def _blend_like_inpaint(guider, denoised, timestep, noise_mask, latent_samples, sigmas, model_options):
    """Mirror KSamplerX0Inpaint's output blend for a denoised prediction.

    CFGGuider.sample prepares the mask for the latent shape and moves the
    latent through process_latent_in unless it is empty; KSamplerX0Inpaint
    then applies any denoise_mask_function and blends
    ``out * mask + latent_image * (1 - mask)``.
    """
    import comfy.sampler_helpers
    mask = comfy.sampler_helpers.prepare_mask(noise_mask, tuple(latent_samples.shape), denoised.device)
    if "denoise_mask_function" in model_options:
        mask = model_options["denoise_mask_function"](
            timestep, mask, extra_options={"model": guider, "sigmas": sigmas}
        )
    latent_image = latent_samples.to(device=denoised.device)
    if torch.count_nonzero(latent_image) > 0:
        latent_image = guider.inner_model.process_latent_in(latent_image)
    mask = mask.to(device=denoised.device, dtype=denoised.dtype)
    return denoised * mask + latent_image.to(dtype=denoised.dtype) * (1.0 - mask)


def _build_highres_noise(
    highres_latent: dict,
    lowres_noise: torch.Tensor,
    seed: int,
    hf_strength: float,
    mode: str = "legacy",
):
    highres_samples = highres_latent["samples"]
    target_device = highres_samples.device
    target_dtype = highres_samples.dtype
    if torch.count_nonzero(lowres_noise).item() == 0:
        return torch.zeros(
            highres_samples.size(),
            dtype=target_dtype,
            layout=highres_samples.layout,
            device=target_device,
        )

    if mode == "patch_coupled":
        return build_patch_coupled_noise(
            lowres_noise=lowres_noise,
            target_shape=tuple(highres_samples.shape),
            seed=seed,
        ).to(device=target_device, dtype=target_dtype, non_blocking=True)
    if mode != "legacy":
        raise ValueError(f"unsupported nested-noise mode: {mode}")

    return build_nested_noise(
        lowres_noise=lowres_noise,
        target_shape=tuple(highres_samples.shape),
        seed=seed,
        hf_strength=hf_strength,
    ).to(device=target_device, dtype=target_dtype, non_blocking=True)


def build_runtime_context_from_advanced(
    *,
    noise,
    guider,
    sampler,
    sigmas: torch.Tensor,
    latent_image,
    target_megapixels: float,
    nested_noise_strength: float,
    pin_anchors: bool,
) -> ScaleLockedRuntimeContext:
    model = guider.model_patcher
    highres_latent = fix_latent_channels(model, latent_image)
    target_device = _resolve_sampler_device(model, highres_latent["samples"].device)
    target_dtype = highres_latent["samples"].dtype
    highres_latent["samples"] = highres_latent["samples"].to(
        device=target_device,
        dtype=target_dtype,
        non_blocking=True,
    )
    if isinstance(highres_latent.get("noise_mask"), torch.Tensor):
        highres_latent["noise_mask"] = highres_latent["noise_mask"].to(
            device=target_device,
            non_blocking=True,
        )
    lowres_latent = make_lowres_latent(highres_latent, target_megapixels)
    note_planner_latent(lowres_latent)

    if sigmas.numel() == 0:
        return ScaleLockedRuntimeContext(
            model=model,
            highres_latent=highres_latent,
            lowres_latent=lowres_latent,
            lowres_out=clean_latent(lowres_latent),
            sigmas=sigmas.to(device=target_device, non_blocking=True),
            anchors_x0=[],
            planner_sigmas=[],
            highres_noise=torch.zeros_like(
                highres_latent["samples"],
                device=target_device,
            ),
            noise_seed=noise_seed(noise),
        )

    lowres_out, anchors_x0, planner_sigmas, lowres_noise = _run_lowres_planner_advanced(
        guider=guider,
        sampler=sampler,
        sigmas=sigmas,
        lowres_latent=lowres_latent,
        noise=noise,
        pin_anchors=pin_anchors,
    )
    if len(anchors_x0) == 0:
        raise RuntimeError("ScaleLockedResidualSamplerCustomAdvanced: planner pass did not record any x0 anchors.")

    highres_noise = _build_highres_noise(
        highres_latent=highres_latent,
        lowres_noise=lowres_noise,
        seed=noise_seed(noise) ^ 0x9E3779B97F4A7C15,
        hf_strength=nested_noise_strength,
    )
    return ScaleLockedRuntimeContext(
        model=model,
        highres_latent=highres_latent,
        lowres_latent=lowres_latent,
        lowres_out=lowres_out,
        sigmas=sigmas.to(device=target_device, non_blocking=True),
        anchors_x0=anchors_x0,
        planner_sigmas=planner_sigmas,
        highres_noise=highres_noise,
        noise_seed=noise_seed(noise),
    )


def _full_lock_handoff(runtime: ScaleLockedRuntimeContext, config: ScaleLockConfig):
    """Target state at the composition-lock release, without model calls.

    Locked steps discard the target prediction, so evaluating the model there
    is wasted work. For flow-matching Euler the state after those steps is
    ``sigma * noise + (1 - sigma) * clean`` with ``clean`` a fixed convex
    combination of the resized planner predictions. Returns
    ``(locked_steps, clean)`` in the model's internal latent space, or None
    when no step is locked or the masked fallback path must run instead.
    """
    sigma_values = [float(v) for v in runtime.sigmas.detach().cpu().tolist()]
    locked_steps = full_lock_prefix_length(sigma_values, config.full_lock_sigma)
    if locked_steps == 0:
        return None
    if config.spatial_mask is not None or isinstance(runtime.highres_latent.get("noise_mask"), torch.Tensor):
        # Masked locks blend with the target prediction; it must be evaluated.
        return None
    if config.manifold_enabled:
        return None
    if len(runtime.anchors_x0) < locked_steps:
        raise RuntimeError("planner recorded fewer anchors than locked target steps")

    target = runtime.highres_latent["samples"]
    initial = target
    if torch.count_nonzero(initial) > 0:
        # Mirrors CFGGuider.inner_sample, which leaves empty latents unshifted.
        initial = runtime.model.model.process_latent_in(initial)
    predictions = (
        resize_4d_tensor(
            runtime.anchors_x0[i].to(device=target.device, dtype=torch.float32, non_blocking=True),
            tuple(target.shape[-2:]),
        )
        for i in range(locked_steps)
    )
    clean = flow_euler_locked_clean_state(initial, predictions, sigma_values[: locked_steps + 1])
    return locked_steps, clean


def _record_fully_locked_diagnostics(diagnostics, runtime, sigmas, completed) -> None:
    """Handoff diagnostics for a target pass whose every step is locked.

    No callback runs, so record the step-0 prediction the lock consumed (the
    resized first planner anchor) and its noisy input, then the completed
    output. The sampled result is not touched.
    """
    target = runtime.highres_latent["samples"]
    hw = tuple(target.shape[-2:])
    diagnostics.set_planner(runtime.lowres_out["samples"])
    observe = diagnostics.stage_observer(
        stage=0, stage_hw=hw, sigmas=sigmas,
        noise=runtime.highres_noise, source=runtime.lowres_out["samples"],
        lock_sigma=None,
    )
    with torch.no_grad():
        initial = target.to(dtype=torch.float32)
        if torch.count_nonzero(initial) > 0:
            initial = runtime.model.model.process_latent_in(initial)
        sigma0 = float(sigmas[0])
        noise_scale = float(getattr(_model_sampling_obj(runtime.model), "noise_scale", 1.0))
        x = sigma0 * noise_scale * runtime.highres_noise.to(initial) + (1.0 - sigma0) * initial
        x0 = resize_4d_tensor(runtime.anchors_x0[0].to(device=initial.device, dtype=torch.float32), hw)
    observe(0, x0, x, len(sigmas) - 1, provenance="planner_substitution")
    diagnostics.save_completed(0, completed, final=True)


def sample_with_runtime(
    *,
    guider,
    sampler,
    runtime: ScaleLockedRuntimeContext,
    config: ScaleLockConfig,
    restore_after: bool = True,
    analytic_full_lock: bool = False,
    skip_locked_model_calls: bool = False,
    diagnostics: Optional["Krea2HandoffDiagnostics"] = None,
) -> ScaleLockedSampleResult:
    if runtime.sigmas.numel() == 0:
        out = clean_latent(runtime.highres_latent)
        return ScaleLockedSampleResult(output=out, lowres_planner=clean_latent(runtime.lowres_out), denoised_output=out)

    sigmas = runtime.sigmas
    latent_samples = runtime.highres_latent["samples"]
    handoff = _full_lock_handoff(runtime, config) if analytic_full_lock else None
    if handoff is not None:
        locked_steps, clean = handoff
        if locked_steps == len(sigmas) - 1:
            # Every step is locked: the result is the final clean state.
            out = clean_latent(runtime.highres_latent)
            out["samples"] = runtime.model.model.process_latent_out(clean).to(
                comfy.model_management.intermediate_device()
            )
            if diagnostics is not None:
                _record_fully_locked_diagnostics(diagnostics, runtime, sigmas, out["samples"])
            return ScaleLockedSampleResult(
                output=out, lowres_planner=clean_latent(runtime.lowres_out), denoised_output=out
            )
        # The sampler re-applies process_latent_in and the flow noise scaling,
        # reproducing sigma * noise + (1 - sigma) * clean at the release step.
        sigmas = sigmas[locked_steps:]
        latent_samples = runtime.model.model.process_latent_out(clean).to(dtype=latent_samples.dtype)

    apply_scale_lock_to_guider(guider, runtime, config, skip_locked_model_calls=skip_locked_model_calls)

    x0_output = {}
    callback = make_preview_callback(runtime.model, len(sigmas) - 1, x0_output)
    observer = nullcontext()
    if diagnostics is not None:
        diagnostics.set_planner(runtime.lowres_out["samples"])
        masked = isinstance(runtime.highres_latent.get("noise_mask"), torch.Tensor)
        observer = diagnostics.capture_evaluations(
            guider, sampler=sampler, stage=0, stage_hw=tuple(latent_samples.shape[-2:]), sigmas=sigmas,
            noise=runtime.highres_noise, seed=runtime.noise_seed, source=runtime.lowres_out["samples"],
            lock_sigma=config.full_lock_sigma, replay_noise=not masked,
        )
    noise_mask = runtime.highres_latent.get("noise_mask", None)
    disable_pbar = not comfy.utils.PROGRESS_BAR_ENABLED

    try:
        with observer:
            samples = guider.sample(
                runtime.highres_noise,
                latent_samples,
                sampler,
                sigmas,
                denoise_mask=noise_mask,
                callback=callback,
                disable_pbar=disable_pbar,
                seed=runtime.noise_seed,
            )
    finally:
        if restore_after:
            restore_original_predict_noise(guider)
    if diagnostics is not None:
        diagnostics.save_completed(0, samples, final=True)
    samples = samples.to(comfy.model_management.intermediate_device())

    out = clean_latent(runtime.highres_latent)
    out["samples"] = samples

    if "x0" in x0_output:
        try:
            x0_out = runtime.model.model.process_latent_out(x0_output["x0"].cpu())
        except Exception:
            x0_out = x0_output["x0"].detach().cpu()
        denoised = clean_latent(runtime.highres_latent)
        denoised["samples"] = x0_out
    else:
        denoised = out

    return ScaleLockedSampleResult(
        output=out,
        lowres_planner=clean_latent(runtime.lowres_out),
        denoised_output=denoised,
    )


def _profiling_device():
    """The CUDA device used for synchronized stage profiling, or None."""
    device = comfy.model_management.get_torch_device()
    return device if getattr(device, "type", None) == "cuda" and torch.cuda.is_available() else None


def _cuda_synchronize(device) -> None:
    torch.cuda.synchronize(device)


def _cuda_reset_peak(device) -> None:
    torch.cuda.reset_peak_memory_stats(device)


def _cuda_peak_gib(device) -> tuple[float, float]:
    return (torch.cuda.max_memory_allocated(device) / 2 ** 30,
            torch.cuda.max_memory_reserved(device) / 2 ** 30)


class _StageClock:
    """Per-stage timing for the log.

    By default only the host clock is read: no device synchronization and no
    CUDA statistics are touched, so asynchronous GPU work queued by a stage
    may finish after its reported time. With ``profile`` (opt-in
    ``stage_profiling``) on a CUDA device, every mark synchronizes the device
    and each stage resets and reads the process-wide CUDA peak allocation.

    ``sampling_call_seconds`` covers the native sampler call;
    ``stage_seconds`` also covers stage setup (noise, enlargement, restart
    policy, sampler construction) and diagnostics.
    """

    def __init__(self, profile: bool = False):
        self.device = _profiling_device() if profile else None

    def mark(self) -> float:
        if self.device is not None:
            _cuda_synchronize(self.device)
        return time.perf_counter()

    def begin_stage(self) -> float:
        start = self.mark()
        if self.device is not None:
            _cuda_reset_peak(self.device)
        return start

    def report(self, label: str, stage_start: float, call_start: float, call_end: float) -> None:
        end = self.mark()
        if self.device is not None:
            allocated, reserved = _cuda_peak_gib(self.device)
            clock = f"cuda_synchronized peak_allocated_gib={allocated:.2f} peak_reserved_gib={reserved:.2f}"
        else:
            clock = "host"
        _LOGGER.info("Scale-Locked stage timing: %s sampling_call_seconds=%.3f stage_seconds=%.3f clock=%s",
                     label, call_end - call_start, end - stage_start, clock)


_STAGE_CLOCK: contextvars.ContextVar[Optional[_StageClock]] = contextvars.ContextVar(
    "slrd_stage_clock", default=None)


def _stage_clock() -> _StageClock:
    clock = _STAGE_CLOCK.get()
    return clock if clock is not None else _StageClock()


def restart_stage_sigmas(model, start_sigma: float, steps: int, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """``steps`` intervals from ``start_sigma`` to 0, uniform in the model's flow time.

    For flow models the ``simple`` scheduler is uniform in flow time, so this
    is the spacing a ``simple`` schedule ending at zero would use over the
    same range. The first knot is ``start_sigma`` exactly (no extra noise);
    every knot lies at or below it.
    """
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("restart stage steps must be a positive integer")
    start_sigma = float(start_sigma)
    if not 0.0 < start_sigma < 1.0:
        raise ValueError("restart stage sigma must lie strictly between 0 and 1")
    model_sampling = _model_sampling_obj(model)
    if not isinstance(model_sampling, comfy.model_sampling.CONST):
        raise ValueError("restart stage steps require flow (CONST) model sampling")

    def sigma_at(time: float) -> float:
        # percent_to_sigma(p) maps flow time 1 - p through the model's shift.
        return float(model_sampling.percent_to_sigma(1.0 - time))

    low, high = 0.0, 1.0
    for _ in range(80):
        middle = 0.5 * (low + high)
        if sigma_at(middle) < start_sigma:
            low = middle
        else:
            high = middle
    start_time = 0.5 * (low + high)
    values = [start_sigma] + [sigma_at(start_time * (1.0 - k / steps)) for k in range(1, steps)] + [0.0]
    sigmas = torch.tensor(values, dtype=dtype)
    positive = sigmas[:-1]
    if not float(positive[0]) < 1.0:
        raise ValueError(f"restart stage sigma must remain below 1 in {dtype}")
    if bool((positive[1:] >= positive[:-1]).any()):
        raise ValueError(f"restart_stage_steps={steps} is too many for restart sigma {start_sigma:.9g} "
                         "(knots collapse)")
    sigma_min = float(getattr(model_sampling, "sigma_min", 0.0))
    # Every evaluated knot must be a positive sigma the model supports: the
    # knots strictly decrease, so the last positive knot is the smallest. This
    # holds for one interval too (an explicit start sigma need not come from a
    # valid schedule) and catches knots ``dtype`` rounds to zero. The relative
    # tolerance covers only the float rounding of a knot placed exactly at the
    # minimum (the knots are computed in float64 and cast to ``dtype``).
    last = float(positive[-1])
    if not last > 0.0 or last < sigma_min * (1.0 - 1e-6):
        raise ValueError(
            f"{steps} interval{'s' if steps > 1 else ''} from sigma {start_sigma:.9g}: the last positive knot is "
            f"{last:.9g} (in {dtype}), below the model's minimum sigma {sigma_min:.9g}; "
            "use fewer steps or a higher start sigma (or composition_lock_sigma)"
        )
    return sigmas


def _enlarge_stage_source(model, source: torch.Tensor, hw, stage_samples: torch.Tensor, method: str,
                          dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """Clean start latent for the next stage from a completed output-space latent.

    ``interpolate`` is the original expression, kept verbatim so it stays
    bitwise identical. ``sesqui_wan21`` runs the learned upscaler on the
    sampler's load device and leaves the result there for ``guider.sample``.
    ``dtype`` (default: the stage latent's dtype) is the returned dtype.
    """
    dtype = stage_samples.dtype if dtype is None else dtype
    if method == "interpolate":
        return resize_4d_tensor(
            source.to(device=stage_samples.device, dtype=torch.float32), hw
        ).to(dtype=dtype)
    device = _resolve_sampler_device(model, source.device)
    return enlarge_completed_latent(source, hw, method, device=device).to(dtype=dtype)


FIRST_STAGE_SOURCES = ("trajectory", "completed_planner_coupled_noise", "completed_planner_independent_noise")
# Enlargement of the completed planner for a completed-planner first-stage source:
# ``interpolate`` the planner predictions' interpolation (bilinear upsampling),
# ``configured`` the run's latent_upscale_method (the later stages' enlargement).
FIRST_STAGE_UPSCALES = ("interpolate", "configured")


def validate_first_stage_controls(*, source: str, blend, steps, upscale: str, start_sigma, euler: bool,
                                  band_locks: bool, compare_first_handoff: bool) -> None:
    """Reject unsupported first-stage source, grid, enlargement and start-sigma combinations."""
    if source not in FIRST_STAGE_SOURCES:
        raise ValueError(f"first_stage_source must be one of {', '.join(FIRST_STAGE_SOURCES)}")
    if (isinstance(blend, bool) or not isinstance(blend, (int, float))
            or not 0.0 <= blend <= 1.0):
        raise ValueError("first_stage_blend must lie in [0, 1]")
    if isinstance(steps, bool) or not isinstance(steps, int) or not 0 <= steps <= 64:
        raise ValueError("first_stage_steps must be an integer between 0 and 64")
    if upscale not in FIRST_STAGE_UPSCALES:
        raise ValueError(f"first_stage_upscale must be one of {', '.join(FIRST_STAGE_UPSCALES)}")
    if (isinstance(start_sigma, bool) or not isinstance(start_sigma, (int, float))
            or not math.isfinite(start_sigma) or not 0.0 <= start_sigma < 1.0):
        raise ValueError("first_stage_start_sigma must be 0 (inherit the release sigma) or lie in (0, 1)")
    if source != "trajectory" or steps:
        what = (f"first_stage_source={source}" if source != "trajectory" else f"first_stage_steps={steps}")
        if not euler and (source == "trajectory" or blend != 1.0):
            raise ValueError(f"{what} needs the Euler first-stage sampler to reconstruct the trajectory clean "
                             "component. For other samplers use a completed planner with first_stage_blend=1 "
                             "or trajectory with first_stage_steps=0.")
        if band_locks:
            raise ValueError(f"{what} requires coarse_lock_strength and mid_lock_strength of 0 (band locks pull "
                             "toward the planner trajectory at planner sigmas)")
        if compare_first_handoff:
            raise ValueError("compare_first_handoff measures the planner-aligned trajectory release; use "
                             "first_stage_source=trajectory and first_stage_steps=0 with it")
    if start_sigma:
        if source == "trajectory":
            raise ValueError("first_stage_start_sigma needs a completed-planner first_stage_source: the trajectory "
                             "source is the clean state at the release sigma and is not defined at another sigma")
        if blend != 1.0:
            raise ValueError("first_stage_start_sigma needs first_stage_blend=1: a blend contains the trajectory "
                             "clean state, which is defined only at the release sigma")
        if not steps:
            raise ValueError("first_stage_start_sigma needs first_stage_steps > 0 (the planner schedule has no "
                             "knots at an arbitrary start sigma)")


def _completed_planner_first_source(trajectory_out, trajectory_clean, planner_out, hw, blend, model, dtype,
                                    release_sigma, source, *, method: str = "interpolate",
                                    stage_samples: Optional[torch.Tensor] = None, diagnostics=None):
    """Output-space clean start of the first stage: ``C_r + blend * (C_planner - C_r)``.

    ``C_r`` is the composition-locked clean state at the release (FP32,
    internal space) and ``C_planner`` the completed planner latent (output
    space) enlarged to the stage grid. Both are clean components at the
    stage grid; the latent transform is affine per channel, so the blend is
    taken in the internal space and mapped out once. Noise is added later
    by the sampler's own noise scaling, exactly once.

    ``method`` ``interpolate`` resizes the planner with the planner
    predictions' interpolation; this is the original arithmetic, unchanged.
    Another ``method`` (a learned latent upscaler, via
    ``_enlarge_stage_source``) enlarges the output-space planner once: at
    blend 1 that enlarged latent is the clean source directly (no latent
    transform round trip), at blend 0 the trajectory source is returned
    without enlarging, and between them the blend is taken in the internal
    space as above (experimental: the two sources can differ in geometry
    and high-frequency content).

    At blend 1 the resized output-space tensor is returned directly. The
    native guider applies its empty-latent guard and one input transform;
    this avoids a redundant affine round trip and its zero residual.
    """
    learned = method != "interpolate"
    # ``trajectory_clean`` None (blend 1 with diagnostics off): the trajectory
    # state contributes nothing to the source, so it is neither reconstructed
    # by the caller nor compared here.
    compare = trajectory_clean is not None
    if not compare and blend != 1.0:
        raise ValueError("a partial first-stage blend needs the trajectory clean state")
    device = trajectory_clean.device if compare else stage_samples.device
    started = time.perf_counter()
    if learned and blend == 0.0:
        _LOGGER.info(
            "Krea 2 first-stage source: %s blend=0 enlargement=%s skipped (the source is the trajectory clean "
            "state) release_sigma=%.6f", source, method, release_sigma)
        return trajectory_out
    if learned:
        enlarged = _enlarge_stage_source(model, planner_out, hw, stage_samples, method, dtype=torch.float32)
        # At blend 1 without comparison the sampler receives ``enlarged`` itself.
        planner = model.model.process_latent_in(enlarged.to(device=device)) if compare else None
    else:
        enlarged = resize_4d_tensor(
            planner_out.to(device=device, dtype=torch.float32, non_blocking=True), hw)
        planner = (model.model.process_latent_in(enlarged) if compare or blend != 1.0
                   else None)
    seconds = time.perf_counter() - started
    if blend == 1.0:
        clean = planner
    else:
        clean = torch.lerp(trajectory_clean, planner, float(blend))
    rms_delta = None
    if compare:
        with torch.no_grad():
            delta = (planner - trajectory_clean).float()
            rms_delta = float(delta.pow(2).mean().sqrt())
            rms_traj = float(trajectory_clean.float().pow(2).mean().sqrt())
            del delta
        comparison = "completed_planner_minus_trajectory_rms=%.6g (relative %.6g, internal latent space at the " \
                     "stage grid)" % (rms_delta, rms_delta / rms_traj if rms_traj > 0 else float("nan"))
    else:
        comparison = ("completed_planner_minus_trajectory_rms not computed (blend 1 uses no trajectory state; "
                      "trajectory comparison is available with Euler diagnostics)")
    _LOGGER.info(
        "Krea 2 first-stage source: %s blend=%g enlargement=%s planner_hw=%s stage_hw=%s "
        "(output-space completed planner, enlargement host seconds %.3f, not synchronized) release_sigma=%.6f %s",
        source, blend, method, tuple(int(v) for v in planner_out.shape[-2:]), tuple(int(v) for v in hw), seconds,
        release_sigma, comparison)
    if diagnostics is not None:
        diagnostics.note_first_stage(enlargement=method, enlargement_host_seconds=seconds,
                                     completed_planner_minus_trajectory_rms=rms_delta)
    if blend == 1.0:
        # Both enlargement methods return output-space clean sources directly.
        # The native guider applies its empty-latent guard and input transform.
        del planner, clean
        return enlarged.to(dtype=dtype)
    del planner, enlarged
    return model.model.process_latent_out(clean).to(dtype=dtype)


def _stage_seed(detail_seed: int, stage_index: int) -> int:
    return (int(detail_seed) ^ ((stage_index + 1) * 0xD1B54A32D192ED03)) & 0xFFFFFFFFFFFFFFFF


def _run_resolution_ladder(
    *,
    model,
    positive,
    negative,
    cfg,
    sampler_name: str,
    sigmas: torch.Tensor,
    highres_latent: dict,
    lowres_latent: dict,
    lowres_out: dict,
    anchors_x0: list,
    planner_sigmas: list,
    lowres_noise: torch.Tensor,
    detail_seed: int,
    stochastic_seed: int,
    nested_noise_strength: float,
    noise_mode: str,
    config: ScaleLockConfig,
    stage_hw: tuple,
    sampler_options: Optional[dict] = None,
    pece_corrected_anchors: Optional[list] = None,
    diagnostics: Optional["Krea2HandoffDiagnostics"] = None,
    latent_upscale_method: str = "interpolate",
    auto_refinement: bool = False,
    retime_short_restarts: bool = False,
    highres_min_step_fraction: float = 0.25,
    final_sampler_name: Optional[str] = None,
    final_sampler_options: Optional[dict] = None,
    restart_stage_steps: int = 0,
    restart_noise: str = "coupled",
    first_stage_source: str = "trajectory",
    first_stage_blend: float = 1.0,
    first_stage_steps: int = 0,
    first_stage_upscale: str = "interpolate",
    first_stage_start_sigma: float = 0.0,
) -> ScaleLockedSampleResult:
    """Refine through increasing resolutions, each stage finishing its image.

    First-stage controls (Euler, zero band locks; every default reproduces
    the previous first stage exactly):

    * ``first_stage_steps`` N > 0 runs the first stage on N intervals from its
      start sigma to 0, uniform in flow time (``restart_stage_sigmas``),
      instead of the planner schedule's suffix after the release. The start
      sigma, clean source, noise and initial state are unchanged. The grid is
      not planner-aligned, so the planner-anchor (scale-lock) wrapper is not
      installed for the stage; with zero band locks and every evaluated sigma
      below the composition lock it returns the model prediction unchanged.
    * ``first_stage_upscale`` ``configured`` enlarges the completed planner
      of a completed-planner source with ``latent_upscale_method`` (once),
      ``interpolate`` with the planner predictions' interpolation.
    * ``first_stage_start_sigma`` s > 0 (completed-planner source, blend 1,
      ``first_stage_steps`` > 0) starts the first stage at s instead of the
      release knot. Later adaptive restarts keep their own domain: the
      planner schedule from the release knot, as before.

    ``first_stage_source`` selects the clean component of the first stage's
    start state at the composition-lock release sigma. Only Euler reconstructs a partial blend.
    ``trajectory`` (default) is the clean state of the composition-locked
    planner prefix: planner predictions after the release never reach it.
    ``completed_planner_coupled_noise`` and
    ``completed_planner_independent_noise`` replace it by
    ``C_r + first_stage_blend * (C_planner - C_r)``, ``C_planner`` the
    completed planner latent resized like the planner predictions, with the
    same release sigma by default. A completed source starts a new solver
    invocation on the suffix or an explicit grid. Later stages restart from the completed output of the stage below,
    so their input changes with the source; with ``auto_refinement`` their
    restart sigmas and evaluation counts are selected from that output and
    can change too (without it, every later stage restarts at the release
    sigma and the schedule is fixed). The coupled variant keeps the
    trajectory's planner-lifted noise, correlated with the noise that generated the
    completed planner; the independent variant draws fresh deterministic
    forward noise, the stochastic process of an ordinary completed-latent
    restart. That noise replaces the first stage's noise, so with
    ``restart_noise = coupled`` every later stage, which lifts the previous
    stage's noise, changes as well; with ``restart_noise = independent`` the
    later stages' noise roots do not depend on the first-stage source.

    ``restart_noise`` selects the forward noise of completed-latent restarts
    (every stage after the first). ``coupled`` (legacy) lifts the previous
    stage's noise, so the restart noise is statistically dependent on the
    noise that generated the completed source, and stochastic increments are
    regenerated from the run's stream at the same absolute steps.
    ``independent`` draws a fresh deterministic root per restart stage and a
    stage-local increment stream, so the restart is an ordinary forward
    corruption of the completed source. The first stage always keeps its
    planner-coupled noise.

    ``restart_stage_steps > 0`` gives every completed-latent restart stage
    (every stage after the first) that many intervals from its selected
    restart sigma to zero (``restart_stage_sigmas``). The restart sigma, the
    stage noise and the restart policy are unchanged; only the knots below
    the restart sigma are placed independently of the planner schedule.
    The first stage keeps the planner-aligned schedule.

    ``sampler_name`` runs every stage before the last; ``final_sampler_name``
    (default: ``sampler_name``) runs the last stage. The composition-lock
    release and the first stage's handoff are planned with the first stage's
    sampler (always ``sampler_name``: a ladder has at least one intermediate
    stage). Later stages restart from a completed latent at a schedule index
    at or after the release; since the release is at least one step, the SNR
    first-sigma offset never affects a restart sigma.

    The trajectory source reaches the composition-lock release exactly like the
    single-stage path: in closed form for Euler, and for other solvers by
    integrating the locked prefix natively with the planner predictions in
    place of target model calls, which preserves their multistep history.
    Every later stage re-noises the finished image of the stage below, resized to
    its own size, with its own patch-coupled noise, and runs a fresh native
    solver from the release sigma or a later automatically selected restart.
    Each stage therefore repeats the
    planner-to-2x handoff at a bounded scale ratio, starting from a sharp
    image rather than from mid-noise predictions, whose posterior-mean blur
    a late, low-noise start cannot remove. A later stage is a fresh solver
    start, so multistep solvers begin it at first order.

    """
    if config.full_lock_sigma is None:
        raise ValueError("resolution stages require the composition lock")
    if restart_stage_steps and (config.lock_strength != 0.0 or config.mid_strength != 0.0):
        # Band locks read planner predictions at planner sigmas; an independent
        # restart grid has no planner prediction at its off-grid knots.
        raise ValueError("restart_stage_steps requires coarse_lock_strength and mid_lock_strength of 0")
    model_sampling = _model_sampling_obj(model)
    if not isinstance(model_sampling, comfy.model_sampling.CONST):
        raise ValueError("resolution stages require flow model sampling")
    euler = _normalize_sampler_name(sampler_name) == "euler"
    validate_first_stage_controls(
        source=first_stage_source, blend=first_stage_blend, steps=first_stage_steps, upscale=first_stage_upscale,
        start_sigma=first_stage_start_sigma, euler=euler,
        band_locks=config.lock_strength != 0.0 or config.mid_strength != 0.0,
        compare_first_handoff=diagnostics is not None and diagnostics.compare_first_handoff)
    completed = first_stage_source != "trajectory"
    replay_prefix = not completed and not euler
    first_stage_method = (latent_upscale_method if first_stage_upscale == "configured" and
                          first_stage_source != "trajectory" else "interpolate")
    if (
        isinstance(highres_latent.get("noise_mask"), torch.Tensor)
        or config.spatial_mask is not None
        or config.manifold_enabled
    ):
        raise ValueError("resolution stages do not support latent noise masks, spatial lock masks or manifold correction")

    target = highres_latent["samples"]
    effective_sigmas = effective_er_sde_sigmas(sigmas, model) if sampler_name in SNR_SOLVER_NAMES else sigmas
    sigma_values = [float(v) for v in effective_sigmas.detach().cpu().tolist()]
    total_steps = len(sigma_values) - 1
    release = full_lock_prefix_length(sigma_values, config.full_lock_sigma)
    if release >= total_steps:
        raise ValueError("resolution stages need at least one step after the composition lock")
    if release == 0:
        # Later stages restart at sigma[release]; at the first schedule sigma
        # (pure noise) they would discard the enlarged previous stage.
        raise ValueError(
            "resolution stages need composition_lock_sigma below the first schedule sigma, "
            "so later stages re-noise the enlarged image instead of restarting from noise"
        )
    sizes = [tuple(map(int, hw)) for hw in stage_hw] + [tuple(map(int, target.shape[-2:]))]
    previous = tuple(map(int, lowres_latent["samples"].shape[-2:]))
    for hw in sizes:
        if hw[0] < previous[0] or hw[1] < previous[1] or hw == previous or hw[0] % 2 or hw[1] % 2:
            raise ValueError("resolution stages must grow monotonically in both dimensions on the 16-pixel grid")
        previous = hw

    stage_noise = lowres_noise
    shapes = tuple(tuple(lowres_noise.shape[:-2]) + tuple(hw) for hw in sizes)
    if final_sampler_name is None:
        final_sampler_name, final_sampler_options = sampler_name, sampler_options
    # Stateless native KSAMPLER objects, one per non-SNR solver name.
    native_samplers: dict = {}
    disable_pbar = not comfy.utils.PROGRESS_BAR_ENABLED
    x0_output: dict = {}
    finished = None
    if diagnostics is not None:
        diagnostics.set_planner(lowres_out["samples"])

    clock = _stage_clock()
    for index, hw in enumerate(sizes):
        stage_start_time = clock.begin_stage()
        final = index == len(sizes) - 1
        stage_sampler_name, stage_sampler_options = (
            (final_sampler_name, final_sampler_options) if final else (sampler_name, sampler_options)
        )
        stage_latent = highres_latent if final else resize_latent_dict(highres_latent, hw)
        stage_samples = stage_latent["samples"]
        seed = detail_seed if final else _stage_seed(detail_seed, index)
        # restart_noise=independent selects two things for every restart
        # stage: fresh forward noise (only when the run adds noise at all)
        # and a stage-local stochastic increment stream (whenever the stage's
        # solver draws increments, also with add_noise disabled).
        independent_increments = (first_stage_source == "completed_planner_independent_noise"
                                  if finished is None else restart_noise == "independent")
        independent_restart = (finished is not None and independent_increments
                               and torch.count_nonzero(lowres_noise).item() > 0)
        # completed_planner_independent_noise: the first stage's forward noise is drawn like an
        # independent restart root (img2img root seed domain, stage 0; later restart stages use
        # indices >= 1). The root is selected before the stage noise is built. Stochastic
        # increments use the distinct stage-zero SDE domain.
        independent_first = (finished is None and independent_increments
                             and torch.count_nonzero(lowres_noise).item() > 0)
        if independent_restart or independent_first:
            # A completed-latent restart is a new forward corruption
            # q(x_sigma | completed source). Its noise must not be lifted from
            # the field that generated that source, so draw a fresh
            # deterministic low-resolution root in the img2img restart seed
            # domain and lift it with the stage's own patch-coupled spatial
            # construction (the same construction planner_final_img2img uses).
            restart_root = prepare_noise(
                lowres_latent["samples"],
                seed=_img2img_root_seed(stochastic_seed, index),
                batch_inds=lowres_latent.get("batch_index"),
                disable_noise=False,
            ).to(device=stage_samples.device, dtype=stage_samples.dtype, non_blocking=True)
            stage_noise = _build_highres_noise(
                highres_latent=stage_latent,
                lowres_noise=restart_root,
                seed=seed,
                hf_strength=nested_noise_strength,
                mode=noise_mode,
            )
            del restart_root
        else:
            # First stage: the planner-coupled trajectory noise. Legacy
            # ("coupled") restarts lift the previous stage's noise.
            stage_noise = _build_highres_noise(
                highres_latent=stage_latent,
                lowres_noise=stage_noise,
                seed=seed,
                hf_strength=nested_noise_strength,
                mode=noise_mode,
            )
        if finished is not None:
            if independent_restart:
                provenance = (f"independent forward noise (root seed domain img2img_root[{index}]); "
                              f"stochastic increments independent (img2img_sde[{index}])")
            elif independent_increments:
                provenance = (f"no forward noise (noise disabled for this run); stochastic increments "
                              f"independent (img2img_sde[{index}])")
            else:
                provenance = ("coupled forward noise (lifted from the previous stage's noise; zero when noise "
                              "is disabled); stochastic increments share the run's stream")
            _LOGGER.info("Krea 2 restart stage %d noise: %s", index, provenance)
        elif first_stage_source != "trajectory":
            _LOGGER.info(
                "Krea 2 first stage noise (%s): %s", first_stage_source,
                "planner-coupled (lifted from the planner noise, as the trajectory source; correlated with the noise "
                "that generated the completed planner: an isolation arm, not an ordinary forward corruption)"
                if first_stage_source == "completed_planner_coupled_noise" else
                "independent forward noise (root seed domain img2img_root[0]); independent increment domain img2img_sde[0]; "
                "restart_noise=coupled restarts lift this noise, restart_noise=independent restarts draw their own")

        stage_start = release
        stage_sigmas = sigmas[stage_start:]
        retimed = None
        if finished is None:
            start_latent = stage_samples
            if replay_prefix:
                # Native solver over the full schedule; locked steps take the
                # planner prediction and cost no model evaluation.
                stage_sigmas = sigmas
            elif release > 0:
                # A full completed-planner transfer (blend 1) uses no trajectory
                # state; reconstruct it only for a blend or a diagnostics comparison.
                if euler and (not completed or first_stage_blend != 1.0 or diagnostics is not None):
                    initial = stage_samples
                    if torch.count_nonzero(initial) > 0:
                        initial = model.model.process_latent_in(initial)
                    predictions = (
                        resize_4d_tensor(
                            anchors_x0[k].to(device=stage_samples.device, dtype=torch.float32, non_blocking=True),
                            hw,
                        )
                        for k in range(release)
                    )
                    clean = flow_euler_locked_clean_state(initial, predictions, sigma_values[: release + 1])
                    start_latent = model.model.process_latent_out(clean).to(dtype=stage_samples.dtype)
                else:
                    clean = start_latent = None
                if first_stage_source != "trajectory":
                    start_latent = _completed_planner_first_source(
                        start_latent, clean, lowres_out["samples"], hw, first_stage_blend, model,
                        stage_samples.dtype, sigma_values[release], first_stage_source,
                        method=first_stage_method, stage_samples=stage_samples, diagnostics=diagnostics)
                del clean
            first_start = float(first_stage_start_sigma) if first_stage_start_sigma else sigma_values[release]
            if first_stage_steps:
                # Independent first-stage grid from the unchanged (or explicitly chosen) start sigma.
                grid = restart_stage_sigmas(model, first_start, int(first_stage_steps), dtype=sigmas.dtype)
                stage_sigmas = sigmas.new_tensor(grid.tolist())
                retimed = stage_sigmas.tolist()  # off the planner grid: no planner-anchor wrapper
            planned = len(sigma_values) - 1 - release
            # Only trajectory replay integrates the substituted prefix.
            solver_intervals = len(stage_sigmas) - 1
            substituted = release if replay_prefix else 0
            native_intervals = solver_intervals - substituted
            if euler:
                evaluations = f"model_evaluations={native_intervals}"
            else:
                evaluations = ("model_evaluations=solver-dependent (one or more per native interval; see the "
                               "pass's native_forwards)")
            if replay_prefix:
                start_text = "solver_start_sigma=%.6f (full schedule; native from the release knot)" % (
                    float(stage_sigmas[0]))
            else:
                start_text = "start_sigma=%.6f (%s)" % (
                    float(stage_sigmas[0]),
                    "explicit first_stage_start_sigma" if first_stage_start_sigma else "release knot")
            _LOGGER.info(
                "Krea 2 first stage: source=%s blend=%g enlargement=%s sampler=%s release_sigma=%.6f %s grid=%s "
                "solver_intervals=%d planner_substituted_intervals=%d native_intervals=%d %s "
                "(budget: %s; planner suffix after the release: %d) noise=%s",
                first_stage_source, first_stage_blend if first_stage_source != "trajectory" else 0.0,
                first_stage_method if first_stage_source != "trajectory" else "none (trajectory clean state)",
                stage_sampler_name, sigma_values[release], start_text,
                [round(float(v), 6) for v in stage_sigmas.tolist()], solver_intervals, substituted, native_intervals,
                evaluations,
                "explicit first_stage_steps" if first_stage_steps else "planner schedule suffix", planned,
                "independent (img2img_root[0])" if independent_first else "planner-coupled")
            if diagnostics is not None:
                diagnostics.note_first_stage(
                    source=first_stage_source, blend=float(first_stage_blend), sampler=stage_sampler_name,
                    release_sigma=sigma_values[release],
                    start_sigma=sigma_values[release] if replay_prefix else float(stage_sigmas[0]),
                    solver_start_sigma=float(stage_sigmas[0]),
                    start_sigma_origin=("first_stage_start_sigma" if first_stage_start_sigma else "release_knot"),
                    grid=[float(v) for v in stage_sigmas.tolist()], requested_steps=int(first_stage_steps),
                    solver_intervals=solver_intervals, planner_substituted_intervals=substituted,
                    native_intervals=native_intervals,
                    model_evaluations=native_intervals if euler else None, planner_suffix_steps=planned,
                    budget="first_stage_steps" if first_stage_steps else "planner_schedule_suffix",
                    enlargement=(first_stage_method if first_stage_source != "trajectory" else None),
                    noise="independent img2img_root[0]" if independent_first else "planner_coupled")
        else:
            # Output-space latent: CFGGuider.inner_sample applies process_latent_in
            # and flow noise scaling re-noises it to the selected start sigma.
            start_latent = _enlarge_stage_source(model, finished, hw, stage_samples, latent_upscale_method)
            if auto_refinement:
                source_hw = tuple(finished.shape[-2:])
                policy_start = time.perf_counter() if diagnostics is not None else None
                # The off-grid tail has no corresponding planner prediction.
                # Preserve the established anchor path when band locks are set.
                can_retime = (
                    retime_short_restarts
                    and config.lock_strength == 0.0 and config.mid_strength == 0.0
                    and stage_sampler_name in KREA2_SAMPLERS
                )
                if total_steps - release <= 2 and not (can_retime and total_steps - release == 2):
                    decision = RefinementRestart(release, "no_shorter_two_step_suffix")
                else:
                    with torch.no_grad():
                        # Measure on the smaller grid. For Wan 2.1 the latent
                        # transform is channelwise affine and commutes with area resize.
                        source = model.model.process_latent_in(finished.float())
                        roundtrip = resize_4d_tensor(start_latent.float(), source_hw).to(source.device)
                        roundtrip = model.model.process_latent_in(roundtrip)
                        retime_options = ({
                            "retime_sigma_min": float(model_sampling.sigma_min),
                            "schedule_dtype": sigmas.dtype,
                        } if can_retime else {})
                        decision = choose_refinement_restart(
                            sigma_values, release, source, roundtrip, hw,
                            float(getattr(model_sampling, "noise_scale", 1.0)), **retime_options,
                        )
                        if decision.reason == "invalid_spectral_measurement" and (
                            not bool(torch.isfinite(source).all()) or not bool(torch.isfinite(roundtrip).all())
                        ):
                            raise ValueError("trajectory_auto received a nonfinite completed or enlarged latent")
                        del source, roundtrip
                decision = apply_refinement_step_budget(
                    decision, total_steps, release, highres_min_step_fraction,
                )
                if highres_min_step_fraction > 0.0:
                    requested = max(2, math.ceil(total_steps * highres_min_step_fraction))
                    _LOGGER.info(
                        "Krea 2 high-res step budget: requested_steps=%d "
                        "available_after_release=%d selected_steps=%d "
                        "fraction=%.2f stage=%d sampler=%s",
                        requested, total_steps - release,
                        2 if decision.retimed_sigmas is not None else total_steps - decision.index,
                        highres_min_step_fraction, index, stage_sampler_name,
                    )
                stage_start = decision.index
                retimed = decision.retimed_sigmas
                stage_sigmas = sigmas[stage_start:] if retimed is None else sigmas.new_tensor(retimed)
                selected_sigma = sigma_values[stage_start] if retimed is None else retimed[0]
                if diagnostics is not None:
                    diagnostics.log_restart(
                        index, source_hw, hw, decision, sigma_values, release,
                        time.perf_counter() - policy_start,
                    )
                else:
                    # A default run must reveal whether automatic refinement
                    # actually shortened this stage or kept the legacy suffix.
                    _LOGGER.info(
                        "Krea 2 trajectory_auto restart: stage=%d source=%sx%s target=%sx%s "
                        "legacy_sigma=%.6f selected_sigma=%.6f legacy_steps=%d "
                        "selected_steps=%d reason=%s retimed_sigmas=%s",
                        index, source_hw[1] * 8, source_hw[0] * 8, hw[1] * 8, hw[0] * 8,
                        sigma_values[release], selected_sigma,
                        total_steps - release, len(stage_sigmas) - 1, decision.reason, retimed,
                    )
            if restart_stage_steps:
                # Same restart sigma and noise; independent knots below it.
                restart_sigma = float(stage_sigmas[0])
                planned = stage_sigmas
                retimed = restart_stage_sigmas(model, restart_sigma, int(restart_stage_steps),
                                               dtype=sigmas.dtype).tolist()
                stage_sigmas = sigmas.new_tensor(retimed)
                _LOGGER.info(
                    "Krea 2 restart stage %d: executed independent grid steps=%d sigmas=%s; "
                    "restart_stage_steps overrides the policy's interval count (policy grid: steps=%d sigmas=%s)",
                    index, int(restart_stage_steps), [round(v, 6) for v in retimed],
                    len(planned) - 1, [round(float(v), 6) for v in planned],
                )

        if stage_sampler_name in SNR_SOLVER_NAMES:
            sampler = _krea2_sampler_object(
                stage_sampler_name, stage_sampler_options, model=model, low_shape=tuple(lowres_noise.shape),
                stage_shapes=shapes, stage_index=index,
                # Independent restarts draw stage-local increments; they must
                # not regenerate increments consumed at the same absolute steps.
                seed=_img2img_sde_seed(stochastic_seed, index) if independent_increments else stochastic_seed,
                start_step=0 if finished is None and replay_prefix else stage_start,
                sigmas=stage_sigmas, noise_like=stage_noise,
            )
        else:
            sampler = native_samplers.get(stage_sampler_name)
            if sampler is None:
                sampler = native_samplers[stage_sampler_name] = comfy.samplers.sampler_object(stage_sampler_name)

        stage_steps = len(stage_sigmas) - 1
        locked = release if finished is None and replay_prefix else 0
        _LOGGER.info(
            "Krea 2 high-resolution stage %d/%d %sx%s (%s): sampler=%s steps=%d%s sigma %.6f -> %.6f",
            index + 1, len(sizes), hw[1] * 8, hw[0] * 8, "final" if final else "intermediate",
            stage_sampler_name, stage_steps,
            (" (%d composition-locked, answered by planner predictions)" % locked) if locked else "",
            float(stage_sigmas[0]), float(stage_sigmas[-1]),
        )
        stage_runtime = ScaleLockedRuntimeContext(
            model=model,
            highres_latent=stage_latent,
            lowres_latent=lowres_latent,
            lowres_out=lowres_out,
            sigmas=sigmas,
            anchors_x0=anchors_x0,
            planner_sigmas=planner_sigmas,
            highres_noise=stage_noise,
            noise_seed=seed,
            pece_corrected_anchors=pece_corrected_anchors,
        )
        guider = create_cfg_guider(model, positive, negative, cfg, spectrum_stage="highres",
                                   nag_stage="final" if final else "intermediate")
        if retimed is None and not (finished is None and completed):
            apply_scale_lock_to_guider(guider, stage_runtime, config, skip_locked_model_calls=True)
        stage_x0: dict = {}
        callback = make_preview_callback(model, len(stage_sigmas) - 1, stage_x0)
        observer = nullcontext()
        if diagnostics is not None:
            # First stage with a completed-planner source: its actual clean source (enlarged, blended) is
            # the stage source. An independent first-stage grid is never planner-locked.
            first_completed = finished is None and first_stage_source != "trajectory"
            if finished is None and not replay_prefix:
                diagnostics.save_first_stage_start(start_latent, hw)
            observer = diagnostics.capture_evaluations(
                guider, sampler=sampler, stage=index, stage_hw=hw, sigmas=stage_sigmas,
                noise=stage_noise, seed=seed, source=lowres_out["samples"] if finished is None else finished,
                lock_sigma=config.full_lock_sigma if finished is None and not completed and retimed is None else None,
                last_locked_step=release - 1 if finished is None and replay_prefix else None,
                enlarged_source=start_latent if finished is not None or first_completed else None,
                completed_source=finished,
                release_step=(0 if euler else release) if diagnostics.compare_first_handoff and index == 0 else None,
            )
        try:
            with observer as capture:
                call_start = clock.mark()
                finished = guider.sample(
                    stage_noise,
                    start_latent,
                    sampler,
                    stage_sigmas,
                    denoise_mask=None,
                    callback=callback,
                    disable_pbar=disable_pbar,
                    seed=seed,
                )
            call_end = clock.mark()
        finally:
            restore_original_predict_noise(guider)
        if diagnostics is not None:
            diagnostics.save_completed(index, finished, final=final)
            if diagnostics.compare_first_handoff and index == 0:
                release_step = 0 if euler else release
                if "state" not in capture:
                    raise RuntimeError("First-handoff diagnostics did not capture the release predictor state")
                run_first_handoff_experiment(
                    diagnostics, model=model, positive=positive, negative=negative, cfg=cfg,
                    sampler_name=stage_sampler_name, sampler_options=stage_sampler_options,
                    stage_sigmas=stage_sigmas, release_step=release_step,
                    release_state=capture["state"], noise_part=capture["noise_part"],
                    planner=lowres_out["samples"], hw=hw, reference=finished,
                    low_shape=tuple(lowres_noise.shape), stage_shapes=shapes, stochastic_seed=stochastic_seed,
                    start_step=release, seed=seed, noise_like=stage_noise, start_latent=start_latent,
                    production_forecasts=capture["forecast_requests"],
                    nag_stage="final" if final else "intermediate",
                )
        clock.report(f"stage {index + 1}/{len(sizes)} {hw[1] * 8}x{hw[0] * 8} "
                     f"({'final' if final else 'intermediate'}) sampler={stage_sampler_name}",
                     stage_start_time, call_start, call_end)
        if final:
            x0_output = stage_x0

    samples = finished.to(comfy.model_management.intermediate_device())
    out = clean_latent(highres_latent)
    out["samples"] = samples
    if "x0" in x0_output:
        try:
            x0_out = model.model.process_latent_out(x0_output["x0"].cpu())
        except Exception:
            x0_out = x0_output["x0"].detach().cpu()
        denoised = clean_latent(highres_latent)
        denoised["samples"] = x0_out
    else:
        denoised = out
    return ScaleLockedSampleResult(output=out, lowres_planner=clean_latent(lowres_out), denoised_output=denoised)


RESTART_NOISE_MODES = ("coupled", "independent")

REGENERATION_MODES = ("trajectory", "planner_final_img2img", "planner_final_upscale_only", "planner_final_native_refine",
                      "spectral_progressive", "trajectory_auto", "trajectory_auto_native")
HANDOFF_DIAGNOSTIC_MODES = ("off", "log", "log_and_save_latents", "compare_first_handoff")


def _img2img_root_seed(seed: int, stage_index: int) -> int:
    """Separate each img2img stage's fresh noise from planner and other stages."""
    return _stage_seed(int(seed) ^ 0xA24BAED4963EE407, stage_index)


def _img2img_sde_seed(seed: int, stage_index: int) -> int:
    """Separate each img2img stage's SDE increments from the planner's and its forward noise."""
    return _stage_seed(int(seed) ^ 0x3C6EF372FE94F82B, stage_index)


def img2img_start_index(sigma_values, start_sigma: float) -> int:
    """Index of the first native sigma at or below the requested img2img start.

    This selects the *number of remaining steps*, not the start noise level.
    The first sigma is replaced with the actual requested value by
    img2img_refinement_sigmas, retaining all later native schedule points.
    """
    values = [float(v) for v in sigma_values]
    if isinstance(start_sigma, bool) or not isinstance(start_sigma, (int, float)) \
            or not math.isfinite(start_sigma) or not 0.0 < float(start_sigma) < 1.0:
        raise ValueError("img2img_start_sigma must be a finite value strictly between 0 and 1")
    steps = len(values) - 1
    index = full_lock_prefix_length(values, float(start_sigma))
    if index == 0:
        raise ValueError(
            "img2img_start_sigma is at or above the first schedule sigma; that discards the planner "
            "image entirely. Lower img2img_start_sigma."
        )
    if index >= steps:
        raise ValueError(
            "img2img_start_sigma is below every nonzero schedule sigma, leaving no refinement step; "
            "raise img2img_start_sigma or steps"
        )
    return index


def img2img_refinement_sigmas(sigmas: torch.Tensor, start_sigma: float) -> tuple[int, torch.Tensor]:
    """Use the requested start noise, preserving the native remaining steps.

    Replace only the first sigma in the discrete suffix. Merely selecting the
    existing lower sigma makes distinct UI inputs (e.g. 0.30 and 0.35 at
    20 steps) silently produce identical images. Inserting an additional
    nearly coincident step would instead alter cost and potentially destabilize
    multistep solvers. Keep the native remainder and return a fresh tensor.
    """
    index = img2img_start_index(sigmas.detach().cpu().tolist(), start_sigma)
    tail = sigmas[index:].clone()
    tail[0] = float(start_sigma)
    if not bool(tail[0] > tail[1]):
        raise ValueError("img2img_start_sigma must exceed the next native schedule sigma")
    return index, tail


def img2img_ladder_sigmas(
    model, sigmas: torch.Tensor, start_sigma: float, intermediate_count: int, step_increment: int,
) -> tuple[int, tuple[torch.Tensor, ...]]:
    """Build descending intermediate interval counts without changing the final suffix."""
    start, tail = img2img_refinement_sigmas(sigmas, start_sigma)
    if not step_increment or not intermediate_count:
        return start, (tail,) * (intermediate_count + 1)
    final_steps = len(tail) - 1
    grids = []
    for remaining in range(intermediate_count, 0, -1):
        count = final_steps + remaining * step_increment
        try:
            grid = restart_stage_sigmas(model, float(tail[0]), count, dtype=sigmas.dtype)
        except ValueError as exc:
            raise ValueError(
                f"img2img_step_increment={step_increment} cannot fit {count} intervals "
                f"from img2img_start_sigma={start_sigma:.9g}; lower the increment or raise the start sigma"
            ) from exc
        grids.append(grid.to(device=sigmas.device))
    return start, (*grids, tail)


@contextmanager
def _observe_prediction_requests(guider, observe):
    previous = vars(guider).get("outer_predict_noise")
    guider.outer_predict_noise = observe
    try:
        yield
    finally:
        if previous is None:
            del guider.outer_predict_noise
        else:
            guider.outer_predict_noise = previous


def _sample_from_exact_state(guider, sampler, sigmas, state, *, model_sigmas, stage_noise, start_latent, seed):
    """Replace the native loop's initial state after ComfyUI prepares conditioning."""
    sampler = copy.copy(sampler)
    integrate = sampler.sampler_function

    @wraps(integrate)
    def integrate_from_state(model, x, sigmas, *, extra_args, **kwargs):
        options = extra_args["model_options"]
        transformer_options = {**options["transformer_options"], "sample_sigmas": model_sigmas.to(sigmas.device)}
        return integrate(model, state.to(x, copy=True), sigmas, **kwargs, extra_args={
            **extra_args, "model_options": {**options, "transformer_options": transformer_options},
        })

    sampler.sampler_function = integrate_from_state
    capture = {"requests": 0}
    predict = guider.outer_predict_noise

    def observe(x, timestep, **kwargs):
        first = capture["requests"] == 0
        if first:
            capture["state"] = x.detach().to(device="cpu", copy=True)
        capture["requests"] += 1
        prediction = predict(x, timestep, **kwargs)
        if first:
            capture["prediction"] = prediction.detach().to(device="cpu", copy=True)
        return prediction

    with _observe_prediction_requests(guider, observe):
        output = guider.sample(stage_noise, start_latent, sampler, sigmas, disable_pbar=True, seed=seed)
    return output, capture


def _spectrum_evaluation_counts(reports):
    if not reports:
        return {}
    return {f"spectrum_{key}": sum(report[key] for report in reports) for key in ("actual", "forecast")}


def _diagnostic_rng_scope(model):
    device = torch.device(_resolve_sampler_device(model, torch.device("cpu")))
    return torch.random.fork_rng(devices=[device] if device.type == "cuda" else [])


def run_first_handoff_experiment(diagnostics, *, model, positive, negative, cfg, sampler_name, sampler_options,
                                 stage_sigmas, release_step, release_state, noise_part, planner, hw, reference,
                                 low_shape, stage_shapes, stochastic_seed, start_step, seed, noise_like,
                                 start_latent, production_forecasts, nag_stage="highres") -> None:
    """Compare two native suffix runs that differ only in their starting signal."""
    released_sigmas = stage_sigmas[release_step:]
    sigma = float(released_sigmas[0])
    state_a = release_state
    planner_in = model.model.process_latent_in(
        resize_4d_tensor(planner.to(device="cpu", dtype=torch.float32), tuple(hw)))
    signal_a = state_a - noise_part
    signal_b = (1.0 - sigma) * planner_in
    state_b = signal_b + noise_part
    request = _NAG_REQUEST.get()
    settings = None if request is None else request.settings
    results = {}

    def fresh_sampler():
        return _krea2_sampler_object(
            sampler_name, sampler_options, model=model, low_shape=low_shape, stage_shapes=stage_shapes,
            stage_index=0, seed=stochastic_seed, start_step=start_step, sigmas=released_sigmas, noise_like=noise_like,
        )

    def run(label, state, sigmas, nag_settings, sampler):
        _LOGGER.info("Krea 2 diagnostic sampling: %s", label)
        with (_diagnostic_rng_scope(model), krea2_nag_scope(nag_settings) as diagnostic_nag,
              _diagnostic_spectrum_scope() as reports):
            guider = create_cfg_guider(model, positive, negative, cfg, spectrum_stage="highres",
                                       nag_stage=nag_stage)
            out, capture = _sample_from_exact_state(
                guider, sampler, sigmas, state, model_sigmas=stage_sigmas,
                stage_noise=noise_like, start_latent=start_latent, seed=seed,
            )
            if diagnostic_nag is not None:
                for owner in diagnostic_nag.owners:
                    owner.verify()
        entry = float((capture["state"] - state).abs().max())
        if entry != 0.0:
            raise RuntimeError(f"Krea 2 diagnostic {label} received a changed entry state (max abs error {entry:.3g})")
        diagnostics.extra_evaluations[label] = {
            "denoiser_requests": capture["requests"], **_spectrum_evaluation_counts(reports),
        }
        results[label] = {"entry_state_max_abs_error": entry}
        return out.detach().cpu(), capture["prediction"]

    with torch.no_grad(), sa_native_only_scope(True, all_samplers=True):
        out_a, pred_a = run("arm_a_trajectory_signal_fresh_history", state_a, released_sigmas, settings,
                            fresh_sampler())
        out_b, pred_b = run("arm_b_completed_planner_signal_fresh_history", state_b, released_sigmas, settings,
                            fresh_sampler())
        probe_sigmas = released_sigmas.new_tensor([sigma, 0.0])
        _, nag_off = run("first_prediction_nag_off", state_a, probe_sigmas, None,
                         comfy.samplers.sampler_object("euler"))
        nag_on = None
        if settings is not None:
            # Widen the settings this role actually runs with: a role's stage
            # override would otherwise restore its own window at install.
            widened = dataclasses.replace(settings.for_role(nag_stage), stage_scope="all", sigma_start=1.0,
                                          sigma_end=0.0)
            _, nag_on = run("first_prediction_nag_on", state_a, probe_sigmas, widened,
                            comfy.samplers.sampler_object("euler"))
        reference = reference.detach().cpu()
        results.update({
            "arm_a_vs_reference": diagnostics._rel(out_a, reference),
            "arm_b_vs_reference": diagnostics._rel(out_b, reference),
            "arm_b_vs_arm_a": diagnostics._rel(out_b, out_a),
            "signal_b_vs_signal_a": diagnostics._rel(signal_b, signal_a),
            "first_prediction_b_vs_a": diagnostics._rel(pred_b, pred_a),
        })
        if nag_on is not None:
            results["first_prediction_nag_on_vs_off"] = diagnostics._rel(nag_on, nag_off)
        out_space = model.model.process_latent_out
        diagnostics._save("stage0_handoff_release_signal_normalized", out_space(signal_a / (1.0 - sigma)))
        diagnostics._save("stage0_handoff_planner_signal_normalized", out_space(planner_in))
        diagnostics._save("stage0_handoff_arm_a_first_prediction", out_space(pred_a))
        diagnostics._save("stage0_handoff_arm_b_first_prediction", out_space(pred_b))
        diagnostics._save("stage0_handoff_arm_a_completed", out_a)
        diagnostics._save("stage0_handoff_arm_b_completed", out_b)
        diagnostics._save("stage0_handoff_first_prediction_nag_off", out_space(nag_off))
        if nag_on is not None:
            diagnostics._save("stage0_handoff_first_prediction_nag_on", out_space(nag_on))
    results.update({
        "release_sigma": sigma, "released_sigmas": released_sigmas.tolist(),
        "prediction_context_sigmas": stage_sigmas.tolist(), "sampler": sampler_name,
        "reference_comparison": ("descriptive comparison to production (configured Spectrum); "
                                 "arms are native-only and sampler wrappers see the suffix"),
        "production_forecast_requests": production_forecasts,
        "nag_probe_sampler_sigmas": probe_sigmas.tolist(),
    })
    diagnostics.handoff_experiment = results
    _LOGGER.info("Krea 2 first handoff experiment: %s", results)
    diagnostics.report_extra_evaluations()


def _diagnostic_sigmas(model, sampler, sigmas):
    if sampler.sampler_function.__name__ in {f"sample_{name}" for name in SNR_SOLVER_NAMES}:
        return effective_er_sde_sigmas(sigmas, model)
    return sigmas


class _PredictionOrder:
    """Index the predictor followed by an optional PECE request at the same sigma."""

    def __init__(self, sigmas, sampler):
        self.sigmas = sigmas.detach().to(device="cpu", dtype=torch.float32).tolist()[:-1]
        self.step = -1
        self.correction = False
        self.pece = (sampler.sampler_function.__name__ == "sample_sa_solver_pece"
                     or sampler.extra_options.get("use_pece", False))

    def advance(self, sigma):
        next_step = self.step + 1
        if next_step < len(self.sigmas) and sigma == self.sigmas[next_step]:
            self.step = next_step
            self.correction = False
        elif self.pece and self.step > 0 and not self.correction and sigma == self.sigmas[self.step]:
            self.correction = True
        else:
            raise RuntimeError(f"Unexpected Krea 2 diagnostic request at sigma {sigma:.9g} after step {self.step}")
        return self.step, self.correction


class _NoiseOnlyModel:
    """Record authoritative predictor inputs while returning zero predictions."""

    def __init__(self, model, order):
        self.model_patcher = model
        self.inner_model = model.model
        self.cfg = 1.0
        self.order = order
        self.states = {}

    def __call__(self, x, sigma, model_options=None, seed=None, **kwargs):
        step, correction = self.order.advance(float(sigma.flatten()[0]))
        if not correction:
            self.states[step] = x.detach().to(device="cpu", copy=True)
        return torch.zeros_like(x)


def _noise_only_replay(model, sampler, sigmas: torch.Tensor, noise: torch.Tensor, seed) -> dict:
    """Propagate only initial noise and increments through the affine native solver."""
    order = _PredictionOrder(_diagnostic_sigmas(model, sampler, sigmas), sampler)
    options = dict(sampler.extra_options)
    if "noise_sampler" in options:
        options["noise_sampler"] = copy.deepcopy(options["noise_sampler"])
    replay = comfy.samplers.KSAMPLER(sampler.sampler_function, extra_options=options,
                                     inpaint_options=sampler.inpaint_options)
    device = getattr(model, "load_device", noise.device)
    noise = noise.to(device=device, dtype=torch.float32)
    recorder = _NoiseOnlyModel(model, order)
    with torch.no_grad():
        replay.sample(recorder, sigmas.to(device), {"model_options": {}, "seed": seed}, None,
                      noise, latent_image=torch.zeros_like(noise), denoise_mask=None, disable_pbar=True)
    return recorder.states


class Krea2HandoffDiagnostics:
    """Opt-in observer for the planner-to-target handoff.

    It observes the predictor's actual input and prediction. PECE corrections
    are exported separately. The preview callback is unchanged. Metrics compare against
    the finished planner latent in the model's internal space:

    * ``x0_vs_planner_lowband``: the prediction area-reduced to the planner
      grid against the finished planner (structural drift).
    * ``state_clean_vs_planner_lowband``: the clean component
      ``(x - sigma * noise_scale * noise) / (1 - sigma)`` of the state against
      the finished planner. Exact for the injected start noise of
      deterministic solvers; stochastic steps add fresh noise.
    * ``state_clean_vs_stage_source``: the same clean component against the
      stage's resized source image. Planner-final img2img starts at ~0 by
      construction; trajectory mode shows how far its release state is
      from the finished planner.
    * ``x0_vs_stage_source``: the prediction against the stage's own resized
      source image at full resolution.
    * ``x0_patch_lattice_*``: strength of the period-2 pattern locked to the
      model's 2x2 patch grid in the prediction (see ``patch_lattice_metrics``).
      Separate ``Krea 2 patch lattice`` lines report the same for the finished
      planner, each enlarged stage source and each completed stage, so the
      first latent that carries the pattern can be read from one log. Those
      lines include the signed 48-value pattern (``modes``) for comparison
      between runs; ``cosine_vs_planner`` compares each pattern with the
      finished planner's.

    Optional ``.latent`` files (ComfyUI SaveLatent format, output space) hold
    the resized clean source for every high-resolution stage, each stage's
    starting noisy state, and every denoised prediction. LoadLatent + VAE
    Decode can therefore distinguish latent-resize artifacts from denoiser
    changes without rerunning the model. Nothing is decoded here.
    """

    def __init__(self, model, mode: str, regeneration_mode: str, seed: int):
        if mode not in HANDOFF_DIAGNOSTIC_MODES or mode == "off":
            raise ValueError(f"unsupported handoff diagnostics mode: {mode!r}")
        self.model = model
        self.regeneration_mode = regeneration_mode
        self.save = mode in ("log_and_save_latents", "compare_first_handoff")
        # Opt-in causal experiment at the first trajectory stage's lock release
        # (run_first_handoff_experiment); it adds model evaluations.
        self.compare_first_handoff = mode == "compare_first_handoff"
        self.seed = int(seed)
        self.reference = None
        self.first_stage = {}
        self.first_stage_record: Optional[dict] = None
        self.directory = None
        self.records: list[dict] = []
        self.saved: list[str] = []
        self.lattice_records: list[dict] = []
        self.planner_lattice: Optional[torch.Tensor] = None
        self.planner_check: Optional[dict] = None
        self.extra_evaluations: dict = {}

    def report_extra_evaluations(self):
        requests = sum(entry["denoiser_requests"] for entry in self.extra_evaluations.values())
        _LOGGER.info("Krea 2 diagnostic sampling cost: extra_denoiser_requests=%d breakdown=%s",
                     requests, self.extra_evaluations)

    @staticmethod
    def _signature(internal: torch.Tensor) -> torch.Tensor:
        """Signed batch-mean modes, flattened channel-major as [cols, rows, diag]."""
        modes = patch_lattice_modes(internal.float())
        return modes.reshape(internal.shape[0], -1).mean(dim=0)

    def _lattice(self, internal: torch.Tensor) -> Optional[dict]:
        """Period-2 patch-lattice strength; ``None`` off the 2x2 patch grid.

        ``cosine_vs_planner`` compares the signed per-channel pattern with the
        finished planner's: near 1 means the same offsets, whatever the grid size.
        """
        h, w = map(int, internal.shape[-2:])
        if min(h, w) < 2 or h % 2 or w % 2:
            return None
        metrics = patch_lattice_metrics(internal)
        reference = self.planner_lattice
        if reference is not None:
            signature = self._signature(internal)
            if signature.shape == reference.shape:
                metrics["cosine_vs_planner"] = float(
                    torch.nn.functional.cosine_similarity(signature, reference, dim=0, eps=1e-20)
                )
        return metrics

    def log_patch_lattice(self, label: str, internal: torch.Tensor) -> None:
        """Report where a patch-position offset first appears along the handoff.

        ``internal`` is a clean latent in the model's internal space.
        """
        metrics = self._lattice(internal)
        if metrics is None:
            return
        record = {"regeneration_mode": self.regeneration_mode, "latent": label,
                  "hw": [int(v) for v in internal.shape[-2:]], **metrics,
                  # Signed pattern, comparable between runs and model configurations.
                  "modes": [round(float(v), 6) for v in self._signature(internal).tolist()]}
        self.lattice_records.append(record)
        _LOGGER.info("Krea 2 patch lattice: %s", record)

    def set_planner(self, planner_out: torch.Tensor) -> None:
        with torch.no_grad():
            self.reference = self.model.model.process_latent_in(
                planner_out.detach().to(device="cpu", dtype=torch.float32)
            )
            self.planner_lattice = None  # the planner is its own reference
            self.log_patch_lattice("planner_final", self.reference)
            if self._lattice(self.reference) is not None:
                self.planner_lattice = self._signature(self.reference)
        if self.save:
            self._save("planner_final", planner_out)

    def _output_dir(self):
        if self.directory is None:
            import os
            import time
            import uuid
            import folder_paths
            name = (f"krea2_handoff_{time.strftime('%Y%m%d-%H%M%S')}_seed{self.seed}_"
                    f"{self.regeneration_mode}_{uuid.uuid4().hex[:8]}")
            self.directory = os.path.join(folder_paths.get_output_directory(), "scale_locked_diagnostics", name)
            os.makedirs(self.directory, exist_ok=True)
        return self.directory

    def _save(self, name: str, output_space: torch.Tensor, *, provenance: Optional[str] = None) -> None:
        import os
        import safetensors.torch
        path = os.path.join(self._output_dir(), name + ".latent")
        # Publish atomically: a loader sharing this output directory must
        # never select a partially written file.
        partial = path + ".partial"
        safetensors.torch.save_file({
            "latent_tensor": output_space.detach().to(device="cpu", dtype=torch.float32).contiguous(),
            "latent_format_version_0": torch.tensor([]),
        }, partial, metadata={"prediction_provenance": provenance} if provenance is not None else None)
        os.replace(partial, path)
        self.saved.append(path)

    def save_completed(self, stage: int, output_space: torch.Tensor, *, final: bool) -> None:
        """Capture native completed stage output, not the last x0 callback.

        These tensors match the latents returned by CFGGuider.sample, which
        may differ from the last predicted x0 in multistep solvers. Persist
        only when explicit diagnostic saving is enabled.
        """
        with torch.no_grad():
            self.log_patch_lattice(
                f"stage{stage}_completed",
                self.model.model.process_latent_in(output_space.detach().to(device="cpu", dtype=torch.float32)),
            )
        if self.save:
            self._save(f"stage{stage}_completed", output_space)
            if final:
                self._save("final_output", output_space)

    def note_first_stage(self, **fields) -> None:
        """Accumulate the first stage's provenance; logged by ``save_first_stage_start``."""
        self.first_stage.update(fields)

    def save_first_stage_start(self, start_latent: torch.Tensor, stage_hw) -> None:
        """Record the clean source the first stage actually noises at its start sigma.

        ``stage0_clean_start`` (output space) is exactly the latent passed to
        the sampler, which adds noise once at the first-stage start sigma: the
        trajectory release clean state, or the enlarged and blended completed
        planner. ``source_beyond_planner_band_power_fraction`` is the share of
        its (mean-removed, internal-space) spectral power at frequencies the
        planner grid cannot represent: a measure of what the enlargement
        added above the planner's resolution.
        """
        record = dict(getattr(self, "first_stage", {}))
        with torch.no_grad():
            internal = self.model.model.process_latent_in(
                start_latent.detach().to(device="cpu", dtype=torch.float32))
            plane = internal.squeeze(2) if internal.ndim == 5 else internal
            centered = plane - plane.mean(dim=(-2, -1), keepdim=True)
            power = torch.fft.fft2(centered, norm="ortho").abs().square_().sum(dim=(0, 1))
            h, w = plane.shape[-2:]
            reference = self.reference if self.reference is not None else plane
            ph, pw = (int(v) for v in reference.shape[-2:])
            fy = torch.fft.fftfreq(h).abs()[:, None]
            fx = torch.fft.fftfreq(w).abs()[None, :]
            beyond = (fy > 0.5 * ph / h) | (fx > 0.5 * pw / w)
            total = float(power.sum())
            record.update(
                stage_hw=[int(v) for v in stage_hw], planner_hw=[ph, pw],
                clean_start_rms=float(internal.pow(2).mean().sqrt()),
                source_beyond_planner_band_power_fraction=(float(power[beyond].sum()) / total if total > 0
                                                            else float("nan")))
            self.log_patch_lattice("stage0_clean_start", internal)
        # Kept apart from ``records`` (per-step stage records).
        self.first_stage_record = record
        _LOGGER.info("Krea 2 first-stage diagnostics: %s", record)
        if self.save:
            self._save("stage0_clean_start", start_latent)

    def log_restart(self, stage, source_hw, target_hw, decision, sigmas, release, elapsed):
        record = {
            **asdict(decision), "stage": stage, "source_hw": source_hw, "target_hw": target_hw,
            "legacy_sigma": sigmas[release],
            "selected_sigma": sigmas[decision.index] if decision.retimed_sigmas is None else decision.retimed_sigmas[0],
            "legacy_steps": len(sigmas) - 1 - release,
            "selected_steps": len(sigmas) - 1 - decision.index, "policy_seconds": elapsed,
        }
        self.records.append(record)
        _LOGGER.info("Krea 2 trajectory_auto restart: %s", record)

    @contextmanager
    def capture_evaluations(self, guider, *, sampler, stage, stage_hw, sigmas, noise, seed, source,
                            lock_sigma, last_locked_step=None, enlarged_source=None, completed_source=None,
                            replay_noise=True, release_step=None):
        """Observe outer denoiser requests before Spectrum or scale-lock wrappers."""
        effective_sigmas = _diagnostic_sigmas(self.model, sampler, sigmas)
        order = _PredictionOrder(effective_sigmas, sampler)
        noise_parts = _noise_only_replay(self.model, sampler, sigmas, noise, seed) if replay_noise else {}
        observe = self.stage_observer(
            stage=stage, stage_hw=stage_hw, sigmas=effective_sigmas, noise=noise, source=source,
            lock_sigma=lock_sigma, enlarged_source=enlarged_source, completed_source=completed_source,
        )
        spectrum_vars = {module.CURRENT for module in _spectrum_runtime_modules() if hasattr(module, "CURRENT")}
        predict = guider.outer_predict_noise
        capture = {"forecast_requests": 0}
        sequence = 0

        def request(x, timestep, **kwargs):
            nonlocal sequence
            sigma = float(timestep.flatten()[0])
            step, correction = order.advance(sigma)
            locked = lock_sigma is not None and sigma > lock_sigma
            keep = self.save and (not locked or step == last_locked_step)
            state = (x.detach().to(device="cpu", dtype=torch.float32, copy=True)
                     if keep or not correction else None)
            session = next((var.get() for var in spectrum_vars if var.get() is not None), None)
            forecast_before = session.counts["forecast"] if session is not None else 0
            skips_before = session.counts["pece_solver_skip"] if session is not None else 0
            actual_before = session.counts["actual"] if session is not None else 0
            denoised = predict(x, timestep, **kwargs)
            forecast = session is not None and session.counts["forecast"] > forecast_before
            planner = locked and getattr(guider, "_slrd_spatial_mask", None) is None
            if planner:
                provenance = "planner_substitution"
            elif forecast:
                if session.counts["pece_solver_skip"] > skips_before:
                    provenance = "spectrum_pece_solver_skip"
                elif session.counts["actual"] > actual_before:
                    provenance = "spectrum_forecast_and_native"
                else:
                    provenance = "spectrum_forecast"
            else:
                provenance = "native_denoiser"
            if not correction:
                noise_part = noise_parts.pop(step, None)
                observe(step, denoised, state, len(order.sigmas), provenance=provenance, noise_part=noise_part)
                if step == release_step and noise_part is not None:
                    capture.update(state=state, noise_part=noise_part)
            if forecast:
                capture["forecast_requests"] += 1
                if sampler.sampler_function.__name__ in ("sample_sa_solver", "sample_sa_solver_pece"):
                    # Spectrum can switch to a different Adams stencil after a
                    # forecast. The native replay is no longer a matched path.
                    noise_parts.clear()
            if keep:
                phase = "correction" if correction else "predictor"
                name = f"stage{stage}_eval{sequence:02d}_{'locked_' if locked else ''}{phase}_sigma{sigma:.6f}"
                prediction = denoised.detach().float().cpu()
                out_space = self.model.model.process_latent_out
                self._save(name + "_input", out_space(state))
                self._save(name + "_prediction", out_space(prediction), provenance=provenance)
                if sigma > 0.0:
                    self._save(name + "_effective_flow_internal", (state - prediction) / sigma,
                               provenance=provenance)
            sequence += 1
            return denoised

        with _observe_prediction_requests(guider, request):
            yield capture
        if order.step + 1 != len(order.sigmas):
            raise RuntimeError("Krea 2 diagnostic capture observed an incomplete native predictor schedule")

    @staticmethod
    def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
        return float((a - b).norm() / b.norm().clamp_min(1e-12))

    def stage_observer(self, *, stage: int, stage_hw, sigmas: torch.Tensor, noise: torch.Tensor,
                       source: Optional[torch.Tensor], lock_sigma: Optional[float],
                       enlarged_source: Optional[torch.Tensor] = None,
                       completed_source: Optional[torch.Tensor] = None):
        if self.reference is None:
            raise RuntimeError("handoff diagnostics need the finished planner first")
        sigma_values = [float(v) for v in sigmas.detach().cpu().tolist()]
        planner_hw = tuple(self.reference.shape[-2:])
        noise_scale = float(getattr(_model_sampling_obj(self.model), "noise_scale", 1.0))
        source_in = None
        completed_source_in = None
        if source is not None:
            with torch.no_grad():
                # Compare against the stage's actual clean start latent when the
                # handoff enlarged it (interpolation or a learned upscaler).
                resized_source = (
                    enlarged_source.detach().to(device="cpu", dtype=torch.float32)
                    if enlarged_source is not None else
                    resize_4d_tensor(source.detach().to(device="cpu", dtype=torch.float32), tuple(stage_hw))
                )
                source_in = self.model.model.process_latent_in(resized_source)
                if enlarged_source is not None:
                    self.log_patch_lattice(f"stage{stage}_source_enlarged", source_in)
                if self.save:
                    self._save(f"stage{stage}_source_resized", resized_source)
        if completed_source is not None:
            completed_source_in = self.model.model.process_latent_in(
                completed_source.detach().to(device="cpu", dtype=torch.float32)
            )
            completed_source_hw = tuple(completed_source_in.shape[-2:])
        noise_cpu = noise.detach().to(device="cpu", dtype=torch.float32)
        state = {"previous_locked": None}

        def observe(step, x0, x, total_steps, *, provenance=None, noise_part=None):
            sigma = sigma_values[step] if 0 <= step < len(sigma_values) else float("nan")
            locked = lock_sigma is not None and sigma > lock_sigma
            with torch.no_grad():
                pred = x0.detach().to(device="cpu", dtype=torch.float32)
                record = {
                    "regeneration_mode": self.regeneration_mode, "stage": stage,
                    "stage_hw": list(stage_hw), "step": int(step), "total_steps": int(total_steps),
                    "sigma": sigma, "locked": bool(locked),
                    "x0_vs_planner_lowband": self._rel(resize_4d_tensor(pred, planner_hw), self.reference),
                }
                if provenance is not None:
                    record["prediction_provenance"] = provenance
                if noise_part is not None and 0.0 < sigma < 1.0:
                    # Exact, solver-consistent decomposition x = signal + noise
                    # part (see _noise_only_replay); normalized by (1 - sigma).
                    signal = x.detach().to(device="cpu", dtype=torch.float32) - noise_part
                    normalized = signal / (1.0 - sigma)
                    record["state_signal_vs_planner_lowband"] = self._rel(
                        resize_4d_tensor(normalized, planner_hw), self.reference)
                    if source_in is not None:
                        record["state_signal_vs_stage_source"] = self._rel(normalized, source_in)
                    if self.save and (step == 0 or (state["previous_locked"] is True and not locked)):
                        self._save(f"stage{stage}_step{step:03d}_signal_normalized",
                                   self.model.model.process_latent_out(normalized))
                if 0.0 < sigma < 0.99:
                    # Legacy approximation: subtracts only the initial noise
                    # field. Exact only when the state's noise part stays
                    # sigma * noise_scale * initial_noise (deterministic
                    # flow-Euler-type updates); see state_signal_*.
                    clean = (x.detach().to(device="cpu", dtype=torch.float32)
                             - sigma * noise_scale * noise_cpu
                             ) / (1.0 - sigma)
                    record["state_clean_vs_planner_lowband"] = self._rel(
                        resize_4d_tensor(clean, planner_hw), self.reference)
                    if source_in is not None:
                        record["state_clean_vs_stage_source"] = self._rel(clean, source_in)
                if source_in is not None:
                    record["x0_vs_stage_source"] = self._rel(pred, source_in)
                if completed_source_in is not None:
                    record["x0_vs_previous_stage_lowband"] = self._rel(
                        resize_4d_tensor(pred, completed_source_hw), completed_source_in
                    )
                lattice = self._lattice(pred)
                if lattice is not None:
                    record.update({f"x0_patch_lattice_{key}": value for key, value in lattice.items()})
                self.records.append(record)
                _LOGGER.info("Krea 2 handoff diagnostics: %s", record)
                if self.save:
                    released = state["previous_locked"] is True and not locked
                    if step == 0 or released:
                        self._save(f"stage{stage}_step{step:03d}_state",
                                   self.model.model.process_latent_out(x.detach().float().cpu()))
                    self._save(f"stage{stage}_step{step:03d}_x0", self.model.model.process_latent_out(pred),
                               provenance=provenance)
            state["previous_locked"] = locked

        return observe



def _compare_planner_with_stock_ksampler(
    *, model, positive, negative, cfg, sampler_name, scheduler, steps, denoise,
    lowres_latent: dict, planner_out: torch.Tensor, seed: int, disable_noise: bool,
    diagnostics: Krea2HandoffDiagnostics,
) -> Optional[dict]:
    """Rerun the planner canvas through ComfyUI's own KSampler path and compare.

    Mirrors ComfyUI's ``common_ksampler``: its latent preparation, noise,
    ``comfy.sample.sample`` and schedule, sharing nothing with the planner
    implementation. Diagnostic only; the planner result is not altered. The
    reference is saved next to ``planner_final`` for decoding.
    """
    if sampler_name in SNR_SOLVER_NAMES:
        # KSampler cannot receive the configured solver options or the same
        # stochastic increments, so no like-for-like reference exists.
        _LOGGER.info(
            "Krea 2 planner check skipped: sampler %s runs with node-configured options that the stock "
            "KSampler does not accept. Select a solver without such options (for example euler) to compare.",
            sampler_name,
        )
        return None
    latent_image = comfy.sample.fix_empty_latent_channels(
        model, lowres_latent["samples"].detach().cpu(), lowres_latent.get("downscale_ratio_spacial", None))
    if disable_noise:
        noise = torch.zeros(latent_image.size(), dtype=latent_image.dtype, layout=latent_image.layout, device="cpu")
    else:
        # Match stock CPU noise without reseeding production RNGs.
        generator = torch.Generator(device="cpu").manual_seed(seed)
        noise = comfy.sample.prepare_noise_inner(latent_image, generator, lowres_latent.get("batch_index", None))
    # Keep the reference on the stock sampling entry point with the same
    # Spectrum guard as the planner. Never tag the shared MODEL.
    reference_model = model.clone()
    reference_model.model_options[_SPECTRUM_STAGE_OPTION] = "planner"
    # The reference is the stock sampler with the planner's NAG installation.
    request = _NAG_REQUEST.get()
    settings = None if request is None else request.settings
    # All stock comparators here use one request per outer step. Configured
    # SNR solvers, including multi-request PECE, are skipped above.
    requests = 0

    def count_step(*args):
        nonlocal requests
        requests += 1

    _LOGGER.info("Krea 2 diagnostic sampling: stock_planner")
    with (_diagnostic_rng_scope(model), _diagnostic_spectrum_scope() as reports,
          krea2_nag_scope(settings)):
        reference_model.model_options = _with_stage_nag(
            reference_model, reference_model.model_options, negative, "planner", positive=positive)
        reference = comfy.sample.sample(
            reference_model, noise, steps, cfg, sampler_name, scheduler, positive, negative, latent_image,
            denoise=denoise, disable_noise=disable_noise, noise_mask=lowres_latent.get("noise_mask", None),
            callback=count_step, disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED, seed=seed,
        )
    diagnostics.extra_evaluations["stock_planner"] = {
        "denoiser_requests": requests, **_spectrum_evaluation_counts(reports),
    }
    reference = reference.detach().to(device="cpu", dtype=torch.float32)
    planner = planner_out.detach().to(device="cpu", dtype=torch.float32)
    if planner.shape != reference.shape:
        raise RuntimeError("Krea 2 planner check: stock KSampler returned a different latent shape")
    delta = planner - reference
    record = {
        "max_abs": float(delta.abs().max()),
        "relative_rms": float(delta.norm() / reference.norm().clamp_min(1e-12)),
        "identical": bool(torch.equal(planner, reference)),
    }
    _LOGGER.info(
        "Krea 2 planner check: LOWRES_PLANNER vs stock ComfyUI KSampler at %dx%d (%s/%s, %d steps, cfg %g, "
        "seed %d): %s; max abs difference %.3e, relative RMS difference %.3e. Bit-identical or a difference "
        "at floating-point rounding level means the planner is the stock sampler result for this MODEL "
        "and conditioning.",
        planner.shape[-1] * 8, planner.shape[-2] * 8, sampler_name, scheduler, int(steps), float(cfg), int(seed),
        "bit-identical" if record["identical"] else "not bit-identical",
        record["max_abs"], record["relative_rms"],
    )
    diagnostics.planner_check = record
    diagnostics._save("planner_stock_ksampler", reference)
    return record


def _run_planner_final_upscale_only(
    *, model, highres_latent: dict, lowres_out: dict, stage_hw: tuple,
    latent_upscale_method: str, diagnostics: Optional[Krea2HandoffDiagnostics] = None,
) -> ScaleLockedSampleResult:
    """Deliver the completed planner through latent-only enlargement.

    This is a preservation comparator and a usable alternative when target
    denoising hallucinates geometry. No target noise, sigmas, solver calls,
    Spectrum sessions, or denoised predictions are created. It does not
    synthesize the extra high-resolution texture a target diffusion pass can.
    """
    source = lowres_out["samples"]
    target = highres_latent["samples"]
    sizes = [tuple(map(int, hw)) for hw in stage_hw] + [tuple(map(int, target.shape[-2:]))]
    previous = tuple(map(int, source.shape[-2:]))
    for hw in sizes:
        if hw[0] < previous[0] or hw[1] < previous[1] or hw == previous or hw[0] % 2 or hw[1] % 2:
            raise ValueError("resolution stages must grow monotonically on the 16-pixel output grid")
        previous = hw
    if diagnostics is not None:
        diagnostics.set_planner(source)
    for index, hw in enumerate(sizes):
        final = index == len(sizes) - 1
        stage_latent = highres_latent if final else resize_latent_dict(highres_latent, hw)
        source = _enlarge_stage_source(
            model, source, hw, stage_latent["samples"], latent_upscale_method
        )
        if diagnostics is not None:
            if diagnostics.save:
                diagnostics._save(f"stage{index}_source_resized", source)
                # No denoiser runs: the stage's only prediction is the enlarged
                # latent itself, as for the denoised_output port below. Saving
                # it keeps the run loadable by the five-panel viewer.
                diagnostics._save(f"stage{index}_step000_x0", source)
            diagnostics.save_completed(index, source, final=final)
    _LOGGER.info(
        "Krea 2 planner_final_upscale_only: completed planner enlarged through %d latent-only "
        "stage(s) with %s; target denoiser evaluations=0",
        len(sizes), latent_upscale_method,
    )
    out = clean_latent(highres_latent)
    out["samples"] = source.to(comfy.model_management.intermediate_device())
    # No target denoiser runs, so the denoised_output port is the exact final
    # enlarged latent rather than an undefined last-x0 estimate.
    return ScaleLockedSampleResult(
        output=out, lowres_planner=clean_latent(lowres_out), denoised_output=out
    )


def _run_planner_final_native_refine(
    *, model, positive, negative, cfg, sampler_name, sigmas,
    highres_latent: dict, lowres_latent: dict, lowres_out: dict,
    lowres_noise: torch.Tensor, detail_seed: int, stochastic_seed: int,
    nested_noise_strength: float, noise_mode: str, start_sigma: float,
    planner_fidelity_strength: float, planner_detail_strength: float,
    sampler_options: Optional[dict], diagnostics: Optional[Krea2HandoffDiagnostics],
) -> ScaleLockedSampleResult:
    """Intermediate img2img refinement followed by SesquiLSR-only enlargement.

    The intermediate-resolution img2img pass is the only, and therefore the
    final, diffusion stage; the caller passes the final-stage sampler. The
    output-resolution enlargement is learned only and runs no sampler."""
    final_hw = tuple(map(int, highres_latent["samples"].shape[-2:]))
    native_hw = intermediate_stage_hw(lowres_out["samples"].shape[-2:], final_hw)
    _LOGGER.info(
        "Krea 2 intermediate refine: planner %sx%s -> img2img %sx%s "
        "-> SesquiLSR-only output %sx%s (no final-resolution diffusion)",
        lowres_out["samples"].shape[-1] * 8, lowres_out["samples"].shape[-2] * 8,
        native_hw[1] * 8, native_hw[0] * 8, final_hw[1] * 8, final_hw[0] * 8,
    )
    native_target = resize_latent_dict(highres_latent, native_hw)
    refined = _run_planner_final_img2img(
        model=model, positive=positive, negative=negative, cfg=cfg,
        sampler_name=sampler_name, sigmas=sigmas,
        highres_latent=native_target, lowres_latent=lowres_latent,
        lowres_out=lowres_out, lowres_noise=lowres_noise,
        detail_seed=detail_seed, stochastic_seed=stochastic_seed,
        nested_noise_strength=nested_noise_strength, noise_mode=noise_mode,
        stage_hw=(), start_sigma=start_sigma,
        planner_fidelity_strength=planner_fidelity_strength,
        planner_detail_strength=planner_detail_strength,
        sampler_options=sampler_options, diagnostics=diagnostics,
        latent_upscale_method="sesqui_wan21", diagnostics_final_stage=False,
        final_nag_stage="intermediate",
    )
    final_latent = _enlarge_stage_source(
        model, refined.output["samples"], final_hw, highres_latent["samples"],
        "sesqui_wan21",
    )
    if diagnostics is not None:
        if diagnostics.save:
            diagnostics._save("stage1_source_resized", final_latent)
        diagnostics.save_completed(1, final_latent, final=True)
    out = clean_latent(highres_latent)
    out["samples"] = final_latent.to(comfy.model_management.intermediate_device())
    return ScaleLockedSampleResult(
        output=out, lowres_planner=refined.lowres_planner, denoised_output=out
    )


def _run_planner_final_img2img(
    *,
    model,
    positive,
    negative,
    cfg,
    sampler_name: str,
    sigmas: torch.Tensor,
    highres_latent: dict,
    lowres_latent: dict,
    lowres_out: dict,
    lowres_noise: torch.Tensor,
    detail_seed: int,
    stochastic_seed: int,
    nested_noise_strength: float,
    noise_mode: str,
    stage_hw: tuple,
    start_sigma: float,
    planner_fidelity_strength: float = 0.0,
    planner_detail_strength: float = 0.20,
    sampler_options: Optional[dict] = None,
    diagnostics: Optional[Krea2HandoffDiagnostics] = None,
    latent_upscale_method: str = "interpolate",
    diagnostics_final_stage: bool = True,
    final_nag_stage: str = "final",
    final_sampler_name: Optional[str] = None,
    final_sampler_options: Optional[dict] = None,
    refinement_schedule: Optional[tuple[int, tuple[torch.Tensor, ...]]] = None,
) -> ScaleLockedSampleResult:
    """Img2img refinement of the finished planner image at each stage.

    ``sampler_name`` runs every stage before the last and
    ``final_sampler_name`` (default: ``sampler_name``) the last stage.

    Every stage resizes the finished latent of the stage below (the planner
    for the first one), and the native sampler adds fresh stage-specific noise
    independent of the source image, at the requested start sigma through
    ``CFGGuider.inner_sample`` and the model's ``noise_scaling``:
    ``x = start_sigma * noise_scale * noise + (1 - start_sigma) * clean``,
    where ``clean = process_latent_in(resized)``. The first native suffix
    sigma is replaced by the requested value; later sigmas are unchanged in
    the final stage and all stages when the step ladder is disabled.
    An opt-in ladder supplies prevalidated independent intermediate grids
    with the same start sigma. The native solver runs each grid
    from a fresh start, so no multistep history, PECE correction or planner
    trajectory anchor carries into it. Composition-lock settings are unused.
    """
    if not isinstance(_model_sampling_obj(model), comfy.model_sampling.CONST):
        raise ValueError("planner_final_img2img requires flow model sampling")
    if planner_fidelity_strength != 0.0:
        raise ValueError(
            "planner_fidelity_strength was disabled after real Krea 2 checkpoint "
            "tests showed severe duplicated anatomy. Set it to 0; the former "
            "lowband-only projection did not preserve decoded image fidelity."
        )
    if not 0.0 <= planner_detail_strength <= 1.0 or not math.isfinite(planner_detail_strength):
        raise ValueError("planner_detail_strength must be finite and within [0, 1]")
    if isinstance(highres_latent.get("noise_mask"), torch.Tensor):
        raise ValueError("planner_final_img2img does not support latent noise masks")
    if torch.count_nonzero(lowres_noise).item() == 0:
        raise ValueError("planner_final_img2img requires Gaussian noise (add_noise)")
    sigma_values = [float(v) for v in sigmas.detach().cpu().tolist()]
    start, stage_grids = (
        img2img_ladder_sigmas(model, sigmas, start_sigma, len(stage_hw), 0)
        if refinement_schedule is None else refinement_schedule
    )
    target = highres_latent["samples"]
    sizes = [tuple(map(int, hw)) for hw in stage_hw] + [tuple(map(int, target.shape[-2:]))]
    previous = tuple(map(int, lowres_latent["samples"].shape[-2:]))
    for hw in sizes:
        if hw[0] < previous[0] or hw[1] < previous[1] or hw == previous or hw[0] % 2 or hw[1] % 2:
            raise ValueError("resolution stages must grow monotonically in both dimensions on the 16-pixel grid")
        previous = hw

    if refinement_schedule is None:
        _LOGGER.info(
            "Krea 2 planner_final_img2img: requested start sigma %.4f -> effective sigma %.6f "
            "(native suffix step %d of %d, %d refinement steps per stage, %d stage(s)); "
            "first suffix sigma replaced, later sigmas unchanged",
            float(start_sigma), float(stage_grids[-1][0]), start, len(sigma_values) - 1,
            len(stage_grids[-1]) - 1, len(sizes),
        )
    else:
        _LOGGER.info(
            "Krea 2 planner_final_img2img: requested start sigma %.4f -> effective sigma %.6f "
            "refinement step ladder %s; final native suffix unchanged: %s",
            float(start_sigma), float(stage_grids[-1][0]),
            [len(grid) - 1 for grid in stage_grids], stage_grids[-1].tolist(),
        )
    shapes = tuple(tuple(lowres_noise.shape[:-2]) + tuple(hw) for hw in sizes)
    disable_pbar = not comfy.utils.PROGRESS_BAR_ENABLED
    source = lowres_out["samples"]  # finished planner, output latent space
    x0_output: dict = {}
    if diagnostics is not None:
        diagnostics.set_planner(source)

    if final_sampler_name is None:
        final_sampler_name, final_sampler_options = sampler_name, sampler_options
    clock = _stage_clock()
    for index, hw in enumerate(sizes):
        stage_sigmas = stage_grids[index]
        stage_start_time = clock.begin_stage()
        final = index == len(sizes) - 1
        stage_sampler_name, stage_sampler_options = (
            (final_sampler_name, final_sampler_options) if final else (sampler_name, sampler_options)
        )
        stage_latent = highres_latent if final else resize_latent_dict(highres_latent, hw)
        stage_samples = stage_latent["samples"]
        seed = detail_seed if final else _stage_seed(detail_seed, index)
        # Img2img forward noise must not be the Gaussian field that generated
        # the clean source. The planner and preceding stage outputs depend on
        # their earlier noise, so reusing it would not sample independent
        # q(x_sigma | clean) noise. Give every stage a fresh deterministic
        # low-resolution root while retaining the patch-coupled spatial lift.
        fresh_root = prepare_noise(
            lowres_latent["samples"],
            seed=_img2img_root_seed(stochastic_seed, index),
            batch_inds=lowres_latent.get("batch_index"),
            disable_noise=False,
        ).to(device=stage_samples.device, dtype=stage_samples.dtype, non_blocking=True)
        stage_noise = _build_highres_noise(
            highres_latent=stage_latent,
            lowres_noise=fresh_root,
            seed=seed,
            hf_strength=nested_noise_strength,
            mode=noise_mode,
        )
        # Completed output-space latent; CFGGuider.inner_sample applies
        # process_latent_in and re-noises it to the start sigma.
        start_latent = _enlarge_stage_source(model, source, hw, stage_samples, latent_upscale_method)
        if stage_sampler_name in SNR_SOLVER_NAMES:
            # Stochastic increments must also be independent of the noise
            # that produced the clean source: the planner (or previous stage)
            # consumed the increments keyed by stochastic_seed at these steps.
            sampler = _krea2_sampler_object(
                stage_sampler_name, stage_sampler_options, model=model, low_shape=tuple(lowres_noise.shape),
                stage_shapes=shapes, stage_index=index, seed=_img2img_sde_seed(stochastic_seed, index),
                start_step=start, sigmas=stage_sigmas, noise_like=stage_noise,
            )
        else:
            sampler = comfy.samplers.sampler_object(stage_sampler_name)
        guider = create_cfg_guider(model, positive, negative, cfg, spectrum_stage="highres",
                                   nag_stage=final_nag_stage if final else "intermediate")
        _LOGGER.info("Krea 2 img2img stage %d/%d %sx%s (%s): sampler=%s steps=%d sigma %.6f -> %.6f",
                     index + 1, len(sizes), hw[1] * 8, hw[0] * 8,
                     "final" if final else "intermediate", stage_sampler_name,
                     len(stage_sigmas) - 1, float(stage_sigmas[0]), float(stage_sigmas[-1]))
        stage_x0: dict = {}
        callback = make_preview_callback(model, len(stage_sigmas) - 1, stage_x0)
        observer = nullcontext()
        if diagnostics is not None:
            observer = diagnostics.capture_evaluations(
                guider, sampler=sampler, stage=index, stage_hw=hw, sigmas=stage_sigmas,
                noise=stage_noise, seed=seed, source=source, lock_sigma=None, enlarged_source=start_latent,
            )
        with observer:
            call_start = clock.mark()
            source = guider.sample(
                stage_noise,
                start_latent,
                sampler,
                stage_sigmas,
                denoise_mask=None,
                callback=callback,
                disable_pbar=disable_pbar,
                seed=seed,
            )
        call_end = clock.mark()
        if diagnostics is not None:
            diagnostics.save_completed(index, source, final=final and diagnostics_final_stage)
        clock.report(f"img2img stage {index + 1}/{len(sizes)} {hw[1] * 8}x{hw[0] * 8} "
                     f"({'final' if final else 'intermediate'}) sampler={stage_sampler_name}",
                     stage_start_time, call_start, call_end)
        if final:
            x0_output = stage_x0

    samples = source.to(comfy.model_management.intermediate_device())
    out = clean_latent(highres_latent)
    out["samples"] = samples
    if "x0" in x0_output:
        try:
            x0_out = model.model.process_latent_out(x0_output["x0"].cpu())
        except Exception:
            x0_out = x0_output["x0"].detach().cpu()
        denoised = clean_latent(highres_latent)
        denoised["samples"] = x0_out
    else:
        denoised = out
    return ScaleLockedSampleResult(output=out, lowres_planner=clean_latent(lowres_out), denoised_output=denoised)


_PROGRESSIVE_EXPANSION_SEED = 0x5BD1E9955BD1E995


def _progressive_expansion_seed(seed: int, transition_index: int) -> int:
    """New high-frequency coefficients of each transition, separate from the
    initial noise, stochastic solver increments and every other stage seed."""
    return _stage_seed(int(seed) ^ _PROGRESSIVE_EXPANSION_SEED, transition_index)


def _latent_format_identity(model) -> tuple[str, int]:
    latent_format = getattr(getattr(model, "model", None), "latent_format", None)
    return type(latent_format).__name__, int(getattr(latent_format, "latent_channels", 0) or 0)


def plan_spectral_progressive(
    *, schedule, sizes, transition_sigmas, calibration, delta: float,
    composition_lock_sigma: Optional[float], latent_format: Optional[str] = None,
    channels: Optional[int] = None,
) -> tuple[list[float], list[int], str]:
    """Transition thresholds and step indices, decided before any model call.

    Exactly one source is used, and it is reported:

    * ``manual``: explicit ``progressive_transition_sigmas``;
    * ``spectral``: thresholds from a validated measured calibration (Eq. 9-10);
    * ``composition_lock``: a single transition at the composition-lock release
      (only for one transition; otherwise a source must be given).
    """
    sizes = [tuple(map(int, hw)) for hw in sizes]
    if transition_sigmas and calibration is not None:
        raise ValueError(
            "spectral_progressive received both progressive_transition_sigmas and a "
            "spectral_calibration; clear one of them"
        )
    if transition_sigmas:
        thresholds, source = [float(v) for v in transition_sigmas], "manual"
    elif calibration is not None:
        validate_calibration(calibration, latent_format=latent_format, channels=channels)
        thresholds, source = spectral_transition_sigmas(sizes, calibration, delta), "spectral"
    else:
        if len(sizes) != 2:
            raise ValueError(
                f"spectral_progressive with {len(sizes) - 2} intermediate stage(s) needs one transition "
                "per resolution change: set progressive_transition_sigmas or connect a spectral_calibration"
            )
        if composition_lock_sigma is None or not 0.0 < float(composition_lock_sigma) < 1.0:
            raise ValueError(
                "spectral_progressive transitions at composition_lock_sigma when no other schedule is "
                "given; it must lie strictly between 0 and 1"
            )
        thresholds, source = [float(composition_lock_sigma)], "composition_lock"
    return thresholds, transition_steps(schedule, thresholds, sizes), source


def _run_spectral_progressive(
    *, model, positive, negative, cfg, sampler_name: str, sigmas: torch.Tensor,
    highres_latent: dict, lowres_latent: dict, stage_hw: tuple, seed: int,
    sampler_options: Optional[dict], steps_at: list[int], thresholds: list[float], source: str,
    sa_planner_native_only: bool = False,
    highres_sampler_name: Optional[str] = None, highres_sampler_options: Optional[dict] = None,
    final_sampler_name: Optional[str] = None, final_sampler_options: Optional[dict] = None,
) -> ScaleLockedSampleResult:
    """One denoising trajectory that grows its grid at the planned steps.

    The first segment uses ``sampler_name`` (it is the planner), the last
    segment ``final_sampler_name`` and the segments between them
    ``highres_sampler_name``; ``None`` inherits the previous level.

    The first segment is exactly the planner's prefix (same noise, sampler and
    stochastic seeds). At each transition the *noisy state* is spectrally
    expanded, rescaled and moved to its aligned sigma; no denoised prediction
    is used as a start image and no earlier image is re-noised. Each segment
    is a separate native sampler call at its own shape, so ComfyUI loads the
    model for the true latent size, Spectrum forecasts never cross a
    resolution change, and multistep or PECE history restarts at first order
    (it cannot be carried across a change of grid). Stochastic increments
    keep the patch-coupled per-step seeds of the other modes.
    """
    target = highres_latent["samples"]
    sizes = ([tuple(map(int, lowres_latent["samples"].shape[-2:]))]
             + [tuple(map(int, hw)) for hw in stage_hw] + [tuple(map(int, target.shape[-2:]))])
    device = _resolve_sampler_device(model, target.device)
    low = lowres_latent["samples"].to(device=device, dtype=target.dtype, non_blocking=True)
    noise = prepare_noise(low, seed=int(seed), batch_inds=lowres_latent.get("batch_index", None)).to(
        device=device, dtype=target.dtype, non_blocking=True
    )
    noise_scale = float(getattr(_model_sampling_obj(model), "noise_scale", 1.0))
    total = len(sigmas) - 1
    bounds = [0] + list(steps_at) + [total]
    shapes = tuple(tuple(noise.shape[:-2]) + hw for hw in sizes[1:])
    disable_pbar = not comfy.utils.PROGRESS_BAR_ENABLED
    state = None
    lowres_x0 = None
    final_x0: dict = {}
    calls = []
    out = None
    clock = _stage_clock()
    for index, hw in enumerate(sizes):
        stage_start_time = clock.begin_stage()
        start, end = bounds[index], bounds[index + 1]
        final = index == len(sizes) - 1
        segment = sigmas[start:end + 1].clone()
        if index == 0:
            segment_noise, segment_latent = noise, low
        else:
            sigma = float(sigmas[start])
            state, aligned = expand_flow_state(
                state, hw, sigma, seed=_progressive_expansion_seed(seed, index - 1),
                noise_scale=noise_scale, batch_inds=lowres_latent.get("batch_index"),
            )
            segment[0] = aligned
            _LOGGER.info(
                "Krea 2 spectral_progressive transition %d at step %d: %sx%s -> %sx%s, "
                "sigma %.6f -> aligned %.6f (threshold %.6f, %s schedule)",
                index, start, sizes[index - 1][1] * 8, sizes[index - 1][0] * 8, hw[1] * 8, hw[0] * 8,
                sigma, aligned, thresholds[index - 1], source,
            )
            # Empty latent plus noise = state / (sigma * s) makes ComfyUI's
            # flow noise scaling reproduce the expanded state exactly.
            segment_noise = state.to(torch.float32) / (aligned * noise_scale)
            state = None
            segment_latent = torch.zeros_like(segment_noise)
        # The first segment is the planner; later segments are high-resolution
        # passes. Each segment is a fresh native sampler call.
        if index == 0:
            segment_sampler, segment_options = sampler_name, sampler_options
        elif final and final_sampler_name is not None:
            segment_sampler, segment_options = final_sampler_name, final_sampler_options
        elif highres_sampler_name is not None:
            segment_sampler, segment_options = highres_sampler_name, highres_sampler_options
        else:
            segment_sampler, segment_options = sampler_name, sampler_options
        sampler = _krea2_sampler_object(
            segment_sampler, segment_options, model=model, low_shape=tuple(noise.shape),
            stage_shapes=shapes, stage_index=index - 1, seed=int(seed), start_step=start,
            sigmas=segment, noise_like=segment_noise,
        )
        guider = create_cfg_guider(
            model, positive, negative, cfg, spectrum_stage="planner" if index == 0 else "highres",
            nag_stage="planner" if index == 0 else ("final" if final else "intermediate"),
        )
        counter = [0]
        predict_native = guider.predict_noise

        def _counted(self, x, timestep, model_options=None, seed=None, _native=predict_native, _counter=counter):
            _counter[0] += 1
            return _native(x, timestep, model_options=model_options, seed=seed)

        guider.predict_noise = types.MethodType(_counted, guider)
        x0_holder: dict = {}
        callback = make_preview_callback(model, len(segment) - 1, x0_holder)
        with sa_native_only_scope(index == 0 and sa_planner_native_only, all_samplers=True):
            call_start = clock.mark()
            out = guider.sample(
                segment_noise, segment_latent, sampler, segment, denoise_mask=None,
                callback=callback, disable_pbar=disable_pbar, seed=int(seed),
            )
            call_end = clock.mark()
        clock.report(f"progressive segment {index + 1}/{len(sizes)} {hw[1] * 8}x{hw[0] * 8} "
                     f"sampler={segment_sampler}", stage_start_time, call_start, call_end)
        calls.append((hw, end - start, counter[0], segment_sampler))
        del segment_noise, segment_latent
        if index == 0 and "x0" in x0_holder:
            lowres_x0 = x0_holder["x0"]
        if final:
            final_x0 = x0_holder
        else:
            # ComfyUI returns process_latent_out(x / (1 - sigma_end)); invert the
            # affine latent format to recover the internal noisy state exactly.
            sigma_end = float(sigmas[end])
            state = (1.0 - sigma_end) * model.model.process_latent_in(
                out.to(device=device, dtype=torch.float32)
            )
            out = None
    _LOGGER.info(
        "Krea 2 spectral_progressive: %s",
        "; ".join(f"{w * 8}x{h * 8}: sampler={name}, {n} steps, {c} denoiser calls"
                  for (h, w), n, c, name in calls),
    )
    samples = out.to(comfy.model_management.intermediate_device())
    result = clean_latent(highres_latent)
    result["samples"] = samples
    planner = clean_latent(lowres_latent)
    if lowres_x0 is not None:
        planner["samples"] = model.model.process_latent_out(lowres_x0.detach().to(torch.float32)).cpu()
    denoised = result
    if "x0" in final_x0:
        denoised = clean_latent(highres_latent)
        denoised["samples"] = model.model.process_latent_out(final_x0["x0"].detach().to(torch.float32)).cpu()
    return ScaleLockedSampleResult(output=result, lowres_planner=planner, denoised_output=denoised)


def _log_trajectory_spectral_advisory(calibration, delta, lock_sigma, sizes) -> None:
    """Report, without changing sampling, the lowest release sigma at which the
    frequencies each trajectory handoff cannot carry are still noise dominated."""
    for src, dst in zip(sizes[:-1], sizes[1:]):
        bound = handoff_activation_sigma(src, dst, calibration, delta)
        message = (
            "Krea 2 trajectory spectral check %sx%s -> %sx%s: frequencies above the source grid become "
            "informative below sigma %.4f (delta %.3g); composition_lock_sigma is %.4f"
        )
        args = (src[1] * 8, src[0] * 8, dst[1] * 8, dst[0] * 8, bound, delta, lock_sigma)
        if lock_sigma < bound:
            _LOGGER.warning(message + ", so the target starts after detail it cannot recover has formed "
                            "(risk of defocus); sampling is unchanged", *args)
        else:
            _LOGGER.info(message, *args)


def run_scale_locked_ksampler(*, stage_profiling: bool = False, **kwargs) -> ScaleLockedSampleResult:
    """Run the Scale-Locked sampler. ``stage_profiling`` (opt-in) synchronizes
    the CUDA device at every stage timing mark and reports per-stage CUDA peak
    allocation; by default stage timings use the host clock only."""
    if type(stage_profiling) is not bool:
        raise ValueError("stage_profiling must be a boolean")
    token = _STAGE_CLOCK.set(_StageClock(stage_profiling))
    try:
        return _run_scale_locked_ksampler(**kwargs)
    finally:
        _STAGE_CLOCK.reset(token)


def _run_scale_locked_ksampler(
    *,
    model,
    positive,
    negative,
    latent_image,
    seed,
    steps,
    cfg,
    sampler_name,
    scheduler,
    denoise,
    target_megapixels,
    nested_noise_strength,
    add_noise,
    pin_anchors,
    sampler_guard,
    config: ScaleLockConfig,
    noise_mode: str = "legacy",
    stage_hw: tuple = (),
    sampler_options: Optional[dict] = None,
    sa_planner_native_only: bool = False,
    regeneration_mode: str = "trajectory",
    img2img_start_sigma: Optional[float] = None,
    handoff_diagnostics: str = "off",
    planner_fidelity_strength: float = 0.0,
    planner_detail_strength: float = 0.20,
    latent_upscale_method: str = "interpolate",
    progressive_transition_sigmas: Optional[list] = None,
    spectral_calibration: Optional[dict] = None,
    spectral_tolerance: float = 0.01,
    highres_min_step_fraction: float = 0.25,
    highres_sampler_name: Optional[str] = None,
    highres_sampler_options: Optional[dict] = None,
    final_sampler_name: Optional[str] = None,
    final_sampler_options: Optional[dict] = None,
    restart_stage_steps: int = 0,
    restart_noise: str = "coupled",
    img2img_step_increment: int = 0,
    first_stage_source: str = "trajectory",
    first_stage_blend: float = 1.0,
    first_stage_steps: int = 0,
    first_stage_upscale: str = "interpolate",
    first_stage_start_sigma: float = 0.0,
) -> ScaleLockedSampleResult:
    if steps < 1:
        raise ValueError("steps must be >= 1")
    # The planner sampler drives composition formation (planner pass and the
    # first spectral-progressive segment). Higher-resolution diffusion stages
    # before the last one use highres_sampler_name; the last diffusion stage
    # uses final_sampler_name. Each stage constructs a fresh native sampler.
    # None inherits the previous level (final -> high resolution -> planner)
    # with its options unchanged.
    inherited = highres_sampler_name is None
    if inherited:
        highres_sampler_name, highres_sampler_options = sampler_name, sampler_options
    final_inherited = final_sampler_name is None
    if final_inherited:
        final_sampler_name, final_sampler_options = highres_sampler_name, highres_sampler_options
    if latent_upscale_method not in LATENT_UPSCALE_METHODS:
        raise ValueError(f"latent_upscale_method must be one of {', '.join(LATENT_UPSCALE_METHODS)}")
    if regeneration_mode == "planner_final_native_refine" and latent_upscale_method != "sesqui_wan21":
        raise ValueError("planner_final_native_refine requires latent_upscale_method=sesqui_wan21")
    if regeneration_mode not in REGENERATION_MODES:
        raise ValueError(f"regeneration_mode must be one of {', '.join(REGENERATION_MODES)}")
    auto_refinement = regeneration_mode in ("trajectory_auto", "trajectory_auto_native")
    if auto_refinement and stage_hw and (not add_noise or noise_mode != "patch_coupled"):
        raise ValueError("trajectory_auto requires added patch-coupled noise for completed-latent handoffs")
    progressive = regeneration_mode == "spectral_progressive"
    if (isinstance(spectral_tolerance, bool) or not isinstance(spectral_tolerance, (int, float))
            or not math.isfinite(spectral_tolerance) or not 0.0 < spectral_tolerance < 1.0):
        raise ValueError("spectral_tolerance must lie strictly between 0 and 1")
    if handoff_diagnostics not in HANDOFF_DIAGNOSTIC_MODES:
        raise ValueError(f"handoff_diagnostics must be one of {', '.join(HANDOFF_DIAGNOSTIC_MODES)}")
    if progressive:
        # Spectral progressive expands a noisy state and never passes completed
        # latents between stages. Keep the user's learned-upscaler selection
        # dormant, so switching from trajectory requires no widget cleanup.
        latent_upscale_method = "interpolate"
        if handoff_diagnostics in ("log_and_save_latents", "compare_first_handoff"):
            raise ValueError("spectral_progressive has no planner handoff latents to save; "
                             "use handoff_diagnostics=off or log")
        if (config.lock_strength != 0.0 or config.mid_strength != 0.0 or config.spatial_mask is not None
                or config.manifold_enabled):
            raise ValueError("spectral_progressive does not use planner trajectory anchors; "
                             "set coarse_lock_strength and mid_lock_strength to 0")
        if denoise != 1.0 or not add_noise:
            raise ValueError("spectral_progressive requires a full denoising pass with added noise")
        if isinstance(latent_image.get("noise_mask"), torch.Tensor):
            raise ValueError("spectral_progressive does not support latent noise masks")
        if not isinstance(_model_sampling_obj(model), comfy.model_sampling.CONST):
            raise ValueError("spectral_progressive requires flow-matching (CONST) model sampling")
    else:
        # Direct runtime callers may also retain spectral-only inputs between
        # mode switches. Do not interpret or reject inactive transition sigmas.
        progressive_transition_sigmas = ()
    # A trajectory's first target stage is driven by intermediate planner x0
    # predictions, not an enlarged completed latent. In a one-stage trajectory
    # there is no clean-latent handoff for SesquiLSR. Preserve the original
    # sampler execution rather than rejecting an otherwise valid saved graph
    # or forcing an extra diffusion stage. The selected method is explicitly
    # reported as inactive for this invocation.
    trajectory = regeneration_mode == "trajectory" or auto_refinement
    if handoff_diagnostics == "compare_first_handoff":
        if denoise <= 0.0:
            _LOGGER.info("Krea 2 compare_first_handoff is inactive with denoise=0")
        elif not (trajectory and stage_hw):
            _LOGGER.info("Krea 2 compare_first_handoff is inactive: %s requires a trajectory resolution ladder "
                         "with an intermediate stage for comparison; saving ordinary diagnostics", regeneration_mode)
            handoff_diagnostics = "log_and_save_latents"
        elif (config.lock_strength != 0.0 or config.mid_strength != 0.0 or config.manifold_enabled
              or config.spatial_mask is not None or isinstance(latent_image.get("noise_mask"), torch.Tensor)):
            raise ValueError("compare_first_handoff requires zero coarse and mid band lock strengths, "
                             "no spatial or latent noise mask, and no manifold correction")
        elif highres_sampler_name in SNR_SOLVER_NAMES and highres_sampler_options is None:
            raise ValueError("compare_first_handoff requires configured stage-local sampler options for SNR solvers")
    learned_handoff_unused = (
        trajectory
        and not stage_hw
        and latent_upscale_method != "interpolate"
    )
    if auto_refinement and not stage_hw:
        _LOGGER.info("Krea 2 trajectory_auto: no completed-latent handoff; using the first trajectory refinement")
    if learned_handoff_unused:
        _LOGGER.warning(
            "Krea 2 trajectory: latent_upscale_method=%s is inactive for a "
            "single-stage trajectory (no completed-latent handoff). Running "
            "the unchanged trajectory sampler. To use SesquiLSR in trajectory, "
            "configure an intermediate resolution stage; this adds a "
            "diffusion stage.",
            latent_upscale_method,
        )
    elif latent_upscale_method != "interpolate":
        # Only load and verify weights when an actual learned handoff exists.
        ensure_latent_upscaler(latent_upscale_method)
    img2img = regeneration_mode in ("planner_final_img2img", "planner_final_native_refine")
    upscale_only = regeneration_mode == "planner_final_upscale_only"
    native_refine = regeneration_mode == "planner_final_native_refine"
    # Which selections run a diffusion stage in this mode. upscale_only runs no
    # high-resolution diffusion; native_refine's one img2img stage is the final
    # diffusion stage (its output enlargement is learned only).
    intermediate_active = bool(stage_hw) and not upscale_only and not native_refine
    if isinstance(restart_stage_steps, bool) or not isinstance(restart_stage_steps, int) or restart_stage_steps < 0:
        raise ValueError("restart_stage_steps must be a non-negative integer")
    if restart_stage_steps and not (trajectory and stage_hw):
        _LOGGER.info("Scale-Locked restart_stage_steps=%d is inactive: %s has no completed-latent "
                     "trajectory restart stage", restart_stage_steps, regeneration_mode)
        restart_stage_steps = 0
    if restart_stage_steps and (config.lock_strength != 0.0 or config.mid_strength != 0.0):
        raise ValueError("restart_stage_steps requires coarse_lock_strength and mid_lock_strength of 0")
    if restart_noise not in RESTART_NOISE_MODES:
        raise ValueError(f"restart_noise must be one of {', '.join(RESTART_NOISE_MODES)}")
    if first_stage_source != "trajectory" and not (trajectory and stage_hw):
        raise ValueError(f"first_stage_source={first_stage_source} needs a trajectory regeneration mode with an "
                         f"intermediate resolution stage ({regeneration_mode} has no trajectory first stage)")
    if isinstance(first_stage_steps, bool) or not isinstance(first_stage_steps, int) or first_stage_steps < 0:
        raise ValueError("first_stage_steps must be a non-negative integer")
    if first_stage_upscale not in FIRST_STAGE_UPSCALES:
        raise ValueError(f"first_stage_upscale must be one of {', '.join(FIRST_STAGE_UPSCALES)}")
    if (first_stage_steps or first_stage_start_sigma) and not (trajectory and stage_hw):
        raise ValueError(f"first_stage_steps and first_stage_start_sigma need a trajectory regeneration mode with an "
                         f"intermediate resolution stage ({regeneration_mode} has no trajectory first stage)")
    if first_stage_upscale != "interpolate" and (
            first_stage_source == "trajectory" or first_stage_blend == 0.0
            or latent_upscale_method == "interpolate"):
        # Nothing to enlarge with the configured method: the trajectory source
        # interpolates planner predictions, blend 0 uses no planner, and an
        # interpolate latent_upscale_method is the default enlargement.
        _LOGGER.info("Scale-Locked first_stage_upscale=%s is inactive (first_stage_source=%s first_stage_blend=%g "
                     "latent_upscale_method=%s)", first_stage_upscale, first_stage_source, first_stage_blend,
                     latent_upscale_method)
        first_stage_upscale = "interpolate"
    if first_stage_steps or first_stage_source != "trajectory" or first_stage_start_sigma:
        if config.full_lock_sigma is None:
            raise ValueError("first-stage controls require a composition lock")
        if highres_sampler_name not in krea2_sampler_names():
            raise ValueError("first-stage source and grid controls require a supported Krea 2 sampler")
        if highres_sampler_name in SNR_SOLVER_NAMES and highres_sampler_options is None:
            raise ValueError("completed-planner SNR sampling requires native Krea 2 sampler options")
        if not isinstance(_model_sampling_obj(model), comfy.model_sampling.CONST):
            raise ValueError("first-stage controls require flow model sampling")
        if (isinstance(latent_image.get("noise_mask"), torch.Tensor)
                or config.spatial_mask is not None or config.manifold_enabled):
            raise ValueError("resolution stages do not support latent noise masks, spatial lock masks or manifold correction")
        validate_first_stage_controls(
            source=first_stage_source, blend=first_stage_blend, steps=first_stage_steps,
            upscale=first_stage_upscale, start_sigma=first_stage_start_sigma,
            euler=_normalize_sampler_name(highres_sampler_name) == "euler",
            band_locks=config.lock_strength != 0.0 or config.mid_strength != 0.0,
            compare_first_handoff=handoff_diagnostics == "compare_first_handoff" and denoise > 0.0)
    if restart_noise != "coupled" and not (trajectory and stage_hw):
        _LOGGER.info("Scale-Locked restart_noise=%s is inactive: %s has no completed-latent trajectory "
                     "restart stage", restart_noise, regeneration_mode)
        restart_noise = "coupled"
    _LOGGER.info(
        "Scale-Locked samplers: planner_sampler=%s intermediate_sampler=%s final_sampler=%s",
        sampler_name,
        (f"{highres_sampler_name} ({'inherited from planner' if inherited else 'explicit'})"
         if intermediate_active else "inactive (no intermediate diffusion stage)"),
        (f"{final_sampler_name} ({'inherited from high resolution' if final_inherited else 'explicit'})"
         if not upscale_only else "inactive (no high-resolution diffusion)"),
    )
    if (isinstance(planner_fidelity_strength, bool)
            or not isinstance(planner_fidelity_strength, (int, float))
            or not math.isfinite(planner_fidelity_strength)
            or not 0.0 <= planner_fidelity_strength <= 1.0):
        raise ValueError("planner_fidelity_strength must be finite and within [0, 1]")
    if planner_fidelity_strength != 0.0:
        raise ValueError(
            "planner_fidelity_strength was disabled after real Krea 2 checkpoint "
            "tests showed severe duplicated anatomy. Set it to 0; the former "
            "latent projection did not preserve decoded image fidelity."
        )
    if (isinstance(planner_detail_strength, bool)
            or not isinstance(planner_detail_strength, (int, float))
            or not math.isfinite(planner_detail_strength)
            or not 0.0 <= planner_detail_strength <= 1.0):
        raise ValueError("planner_detail_strength must be finite and within [0, 1]")
    if img2img or upscale_only:
        if (config.lock_strength != 0.0 or config.mid_strength != 0.0 or config.spatial_mask is not None
                or config.manifold_enabled):
            raise ValueError(
                "planner-final regeneration does not use trajectory anchors; "
                "set coarse_lock_strength and mid_lock_strength to 0"
            )
        if denoise != 1.0 or not add_noise:
            raise ValueError("planner-final regeneration requires a full planner pass with added noise")
        if upscale_only and isinstance(latent_image.get("noise_mask"), torch.Tensor):
            raise ValueError("planner_final_upscale_only does not support latent noise masks")

    highres_latent = fix_latent_channels(model, latent_image)
    lowres_latent = make_lowres_latent(highres_latent, target_megapixels)
    note_planner_latent(lowres_latent)
    if denoise <= 0.0:
        out = clean_latent(highres_latent)
        return ScaleLockedSampleResult(output=out, lowres_planner=clean_latent(lowres_latent), denoised_output=out)

    # The Krea 2 ER-SDE node injects a verified single-prediction native
    # sampler and patch-coupled stochastic increments. The generic SLRD
    # alignment guard remains conservative for arbitrary ER-SDE samplers.
    if not (sampler_name in SNR_SOLVER_NAMES and sampler_options is not None):
        guard_sampler_alignment(sampler_name, sampler_guard)
    # Only selections that run a diffusion stage in this mode are checked;
    # inactive selections never construct a sampler.
    active_roles = (([(highres_sampler_name, highres_sampler_options)] if intermediate_active else [])
                    + ([(final_sampler_name, final_sampler_options)] if not upscale_only else []))
    if handoff_diagnostics != "off" and not progressive:
        diagnostic_samplers = {sampler_name, *(stage_name for stage_name, _ in active_roles)}
        unsupported = diagnostic_samplers.difference(KREA2_SAMPLERS)
        if unsupported:
            raise ValueError(f"Krea 2 handoff diagnostics require native Krea 2 samplers: {', '.join(sorted(unsupported))}")
    for stage_name, stage_options in active_roles:
        if (stage_name != sampler_name
                and not (stage_name in SNR_SOLVER_NAMES and stage_options is not None)):
            guard_sampler_alignment(stage_name, sampler_guard)
    sigmas = calculate_sigmas(model, scheduler=scheduler, steps=steps, denoise=denoise)
    if sigmas.numel() == 0:
        out = clean_latent(highres_latent)
        return ScaleLockedSampleResult(output=out, lowres_planner=clean_latent(lowres_latent), denoised_output=out)
    if restart_stage_steps and config.full_lock_sigma is not None:
        # Validate the independent restart grid before any model evaluation.
        # In trajectory the restart sigma is the release sigma. The adaptive
        # modes restart at or below it, and a lower restart sigma only moves
        # every knot lower, so a grid infeasible at the release sigma is
        # infeasible for every decision; the selected grid is validated again
        # as soon as the restart decision is made, before that stage samples.
        first_effective = (effective_er_sde_sigmas(sigmas, model) if highres_sampler_name in SNR_SOLVER_NAMES
                           else sigmas)
        values = [float(v) for v in first_effective.detach().cpu().tolist()]
        release = full_lock_prefix_length(values, config.full_lock_sigma)
        if 0 < release < len(values) - 1:
            try:
                restart_stage_sigmas(model, values[release], int(restart_stage_steps), dtype=sigmas.dtype)
            except ValueError as exc:
                bound = "restart sigma" if not auto_refinement else "largest possible adaptive restart sigma"
                raise ValueError(f"{exc} ({bound} {values[release]:.9g}, checked before sampling)") from exc
    if ((first_stage_steps or first_stage_source != "trajectory") and trajectory and stage_hw
            and config.full_lock_sigma is not None):
        # The first stage's clean source exists only after at least one locked
        # planner interval; validate the independent first-stage grid before
        # any model evaluation.
        effective = (effective_er_sde_sigmas(sigmas, model) if highres_sampler_name in SNR_SOLVER_NAMES
                     else sigmas)
        values = effective.detach().cpu().tolist()
        release = full_lock_prefix_length(values, config.full_lock_sigma)
        if release >= len(values) - 1:
            raise ValueError("resolution stages need at least one step after the composition lock")
        if release == 0:
            raise ValueError("first_stage_source and first_stage_steps need a composition lock that covers at "
                             "least one planner interval (the first stage has no clean source at release index 0)")
        if first_stage_steps:
            start = float(first_stage_start_sigma) if first_stage_start_sigma else values[release]
            try:
                restart_stage_sigmas(model, start, int(first_stage_steps), dtype=sigmas.dtype)
            except ValueError as exc:
                raise ValueError(f"first_stage_steps: {exc} (first-stage start sigma {start:.9g}, checked before "
                                 f"sampling)") from exc

    if progressive:
        latent_format, channels = _latent_format_identity(model)
        plan_schedule = (effective_er_sde_sigmas(sigmas, model) if sampler_name in SNR_SOLVER_NAMES else sigmas)
        sizes = ([tuple(map(int, lowres_latent["samples"].shape[-2:]))] + [tuple(map(int, hw)) for hw in stage_hw]
                 + [tuple(map(int, highres_latent["samples"].shape[-2:]))])
        thresholds, steps_at, source = plan_spectral_progressive(
            schedule=[float(v) for v in plan_schedule.tolist()], sizes=sizes,
            transition_sigmas=progressive_transition_sigmas, calibration=spectral_calibration,
            delta=float(spectral_tolerance), composition_lock_sigma=config.full_lock_sigma,
            latent_format=latent_format, channels=channels,
        )
        if source == "spectral":
            _LOGGER.info("Krea 2 spectral calibration: %s; tolerance %.3g; thresholds %s",
                         describe_calibration(spectral_calibration), float(spectral_tolerance),
                         ", ".join(f"{v:.4f}" for v in thresholds))
        return _run_spectral_progressive(
            model=model, positive=positive, negative=negative, cfg=cfg, sampler_name=sampler_name,
            sigmas=sigmas, highres_latent=highres_latent, lowres_latent=lowres_latent,
            stage_hw=tuple(stage_hw), seed=int(seed), sampler_options=sampler_options,
            highres_sampler_name=highres_sampler_name, highres_sampler_options=highres_sampler_options,
            final_sampler_name=final_sampler_name, final_sampler_options=final_sampler_options,
            steps_at=steps_at, thresholds=thresholds, source=source,
            sa_planner_native_only=sa_planner_native_only,
        )
    if spectral_calibration is not None:
        # Outside spectral_progressive the calibration is advisory only: an
        # unusable calibration is reported but never alters or blocks sampling.
        if trajectory and config.full_lock_sigma is not None:
            sizes = ([tuple(map(int, lowres_latent["samples"].shape[-2:]))] + [tuple(map(int, hw)) for hw in stage_hw]
                     + [tuple(map(int, highres_latent["samples"].shape[-2:]))])
            try:
                latent_format, channels = _latent_format_identity(model)
                validate_calibration(spectral_calibration, latent_format=latent_format, channels=channels)
                _log_trajectory_spectral_advisory(spectral_calibration, float(spectral_tolerance),
                                                  float(config.full_lock_sigma), sizes)
            except ValueError as exc:
                _LOGGER.warning("Krea 2 trajectory spectral check skipped: %s", exc)
        else:
            _LOGGER.info("Krea 2 %s: spectral_calibration is not used by this mode", regeneration_mode)

    refinement_schedule = None
    if (isinstance(img2img_step_increment, bool) or not isinstance(img2img_step_increment, int)
            or not 0 <= img2img_step_increment <= 64):
        raise ValueError("img2img_step_increment must be an integer between 0 and 64")
    if img2img_step_increment:
        if regeneration_mode == "planner_final_img2img" and stage_hw:
            # Build every intermediate grid before the first model evaluation.
            refinement_schedule = img2img_ladder_sigmas(
                model, sigmas, img2img_start_sigma, len(stage_hw), img2img_step_increment,
            )
        else:
            _LOGGER.info("Krea 2 img2img_step_increment=%d is inactive: %s has no intermediate img2img stage",
                         img2img_step_increment, regeneration_mode)
    if img2img:
        # Reject unusable configurations before spending the planner pass.
        img2img_start_index(sigmas.tolist(), img2img_start_sigma)
        if isinstance(highres_latent.get("noise_mask"), torch.Tensor):
            raise ValueError("planner-final img2img does not support latent noise masks")
        if native_refine:
            if stage_hw:
                raise ValueError("planner_final_native_refine computes its intermediate "
                                 "refinement stage automatically; clear stage_megapixels")
            intermediate_stage_hw(lowres_latent["samples"].shape[-2:],
                                  highres_latent["samples"].shape[-2:])
    disable_noise = not bool(add_noise)
    planner_seed = int(seed)
    detail_seed = int(seed) ^ 0x9E3779B97F4A7C15

    # A native-only planner is an invocation-scoped quality comparator.
    # Reset the context before either target stage: target Spectrum forecasts
    # remain enabled, and no sampler or MODEL wrapper is modified.
    clock = _stage_clock()
    planner_start = clock.begin_stage()
    with sa_native_only_scope(bool(sa_planner_native_only), all_samplers=True):
        lowres_out, anchors_x0, planner_sigmas, lowres_noise, pece_corrections = _run_lowres_planner(
            model=model,
            positive=positive,
            negative=negative,
            cfg=cfg,
            sampler_name=sampler_name,
            sigmas=sigmas,
            lowres_latent=lowres_latent,
            seed=planner_seed,
            disable_noise=disable_noise,
            pin_anchors=pin_anchors,
            sampler_options=sampler_options,
        )
    planner_end = clock.mark()
    clock.report(f"planner {lowres_latent['samples'].shape[-1] * 8}x{lowres_latent['samples'].shape[-2] * 8} "
                 f"sampler={sampler_name}", planner_start, planner_start, planner_end)
    if len(anchors_x0) == 0:
        raise RuntimeError("ScaleLockedResidualKSampler: planner pass did not record any x0 anchors.")

    diagnostics = (None if handoff_diagnostics == "off" else
                   Krea2HandoffDiagnostics(model, handoff_diagnostics, regeneration_mode, int(seed)))
    if diagnostics is not None and diagnostics.save:
        with sa_native_only_scope(sa_planner_native_only, all_samplers=True):
            _compare_planner_with_stock_ksampler(
                model=model, positive=positive, negative=negative, cfg=cfg, sampler_name=sampler_name,
                scheduler=scheduler, steps=steps, denoise=denoise, lowres_latent=lowres_latent,
                planner_out=lowres_out["samples"], seed=planner_seed, disable_noise=disable_noise,
                diagnostics=diagnostics,
            )
        if not diagnostics.compare_first_handoff:
            diagnostics.report_extra_evaluations()
    if upscale_only:
        return _run_planner_final_upscale_only(
            model=model, highres_latent=highres_latent, lowres_out=lowres_out,
            stage_hw=tuple(stage_hw), latent_upscale_method=latent_upscale_method,
            diagnostics=diagnostics,
        )
    if native_refine:
        return _run_planner_final_native_refine(
            model=model, positive=positive, negative=negative, cfg=cfg,
            sampler_name=final_sampler_name, sigmas=sigmas, highres_latent=highres_latent,
            lowres_latent=lowres_latent, lowres_out=lowres_out, lowres_noise=lowres_noise,
            detail_seed=detail_seed, stochastic_seed=planner_seed,
            nested_noise_strength=nested_noise_strength, noise_mode=noise_mode,
            start_sigma=img2img_start_sigma,
            planner_fidelity_strength=planner_fidelity_strength,
            planner_detail_strength=planner_detail_strength,
            sampler_options=final_sampler_options, diagnostics=diagnostics,
        )
    if img2img:
        return _run_planner_final_img2img(
            model=model, positive=positive, negative=negative, cfg=cfg,
            sampler_name=highres_sampler_name, sigmas=sigmas, highres_latent=highres_latent,
            lowres_latent=lowres_latent, lowres_out=lowres_out, lowres_noise=lowres_noise,
            detail_seed=detail_seed, stochastic_seed=planner_seed,
            nested_noise_strength=nested_noise_strength, noise_mode=noise_mode,
            stage_hw=tuple(stage_hw), start_sigma=img2img_start_sigma,
            planner_fidelity_strength=planner_fidelity_strength,
            planner_detail_strength=planner_detail_strength,
            sampler_options=highres_sampler_options, diagnostics=diagnostics,
            latent_upscale_method=latent_upscale_method,
            final_sampler_name=final_sampler_name, final_sampler_options=final_sampler_options,
            refinement_schedule=refinement_schedule,
        )

    if stage_hw:
        return _run_resolution_ladder(
            model=model, positive=positive, negative=negative, cfg=cfg,
            sampler_name=highres_sampler_name, sigmas=sigmas, highres_latent=highres_latent,
            lowres_latent=lowres_latent, lowres_out=lowres_out, anchors_x0=anchors_x0,
            planner_sigmas=planner_sigmas, lowres_noise=lowres_noise, detail_seed=detail_seed,
            stochastic_seed=planner_seed, nested_noise_strength=nested_noise_strength, noise_mode=noise_mode,
            config=config, stage_hw=tuple(stage_hw), sampler_options=highres_sampler_options,
            pece_corrected_anchors=pece_corrections, diagnostics=diagnostics,
            latent_upscale_method=latent_upscale_method,
            auto_refinement=auto_refinement,
            retime_short_restarts=regeneration_mode == "trajectory_auto_native",
            highres_min_step_fraction=highres_min_step_fraction,
            final_sampler_name=final_sampler_name, final_sampler_options=final_sampler_options,
            restart_stage_steps=restart_stage_steps,
            restart_noise=restart_noise,
            first_stage_source=first_stage_source,
            first_stage_blend=first_stage_blend,
            first_stage_steps=first_stage_steps,
            first_stage_upscale=first_stage_upscale,
            first_stage_start_sigma=first_stage_start_sigma,
        )

    single_stage_start = clock.begin_stage()
    runtime = ScaleLockedRuntimeContext(
        model=model,
        highres_latent=highres_latent,
        lowres_latent=lowres_latent,
        lowres_out=lowres_out,
        sigmas=sigmas,
        anchors_x0=anchors_x0,
        planner_sigmas=planner_sigmas,
        highres_noise=_build_highres_noise(
            highres_latent=highres_latent,
            lowres_noise=lowres_noise,
            seed=detail_seed,
            hf_strength=nested_noise_strength,
            mode=noise_mode,
        ),
        noise_seed=detail_seed,
        pece_corrected_anchors=pece_corrections,
    )
    guider = create_cfg_guider(model, positive, negative, cfg, spectrum_stage="highres", nag_stage="final")
    # A single refinement stage is the final diffusion stage.
    sampler = _krea2_sampler_object(
        final_sampler_name, final_sampler_options, model=model, low_shape=tuple(lowres_noise.shape),
        stage_shapes=(tuple(runtime.highres_noise.shape),), stage_index=0,
        seed=planner_seed, start_step=0, sigmas=sigmas, noise_like=runtime.highres_noise,
    )
    _LOGGER.info("Scale-Locked high-resolution pass %sx%s (final): sampler=%s steps=%d",
                 highres_latent["samples"].shape[-1] * 8, highres_latent["samples"].shape[-2] * 8,
                 final_sampler_name, len(sigmas) - 1)
    # The closed-form lock handoff is exact only for the flow-matching Euler update.
    analytic_full_lock = (
        config.full_lock_sigma is not None
        and _normalize_sampler_name(final_sampler_name) == "euler"
        and isinstance(_model_sampling_obj(model), comfy.model_sampling.CONST)
    )
    # Other solvers integrate the locked prefix natively; answering those steps
    # with the planner prediction skips only target evaluations whose output the
    # full lock would discard, so solver history and the result are unchanged.
    call_start = clock.mark()
    result = sample_with_runtime(
        guider=guider, sampler=sampler, runtime=runtime, config=config,
        analytic_full_lock=analytic_full_lock,
        skip_locked_model_calls=config.full_lock_sigma is not None,
        diagnostics=diagnostics,
    )
    call_end = clock.mark()
    clock.report(f"stage 1/1 {highres_latent['samples'].shape[-1] * 8}x{highres_latent['samples'].shape[-2] * 8} "
                 f"(final) sampler={final_sampler_name}", single_stage_start, call_start, call_end)
    return result

