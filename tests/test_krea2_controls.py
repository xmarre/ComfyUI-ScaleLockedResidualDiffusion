"""Krea 2 node widget migration and sampler routing contracts.

Runs without a ComfyUI installation. It evaluates the production node class
with strict stubs, so legacy workflow inputs and fail-before-work behavior are
verified without introducing a second implementation of the node.
"""
from __future__ import annotations

import ast
import importlib.util
from contextlib import nullcontext
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
_SPECTRAL_SPEC = importlib.util.spec_from_file_location("slrd_controls_spectral", ROOT / "spectral_progressive.py")
spectral = importlib.util.module_from_spec(_SPECTRAL_SPEC)
_SPECTRAL_SPEC.loader.exec_module(spectral)
_FLOW_SPEC = importlib.util.spec_from_file_location("slrd_controls_krea2_flow", ROOT / "krea2_flow.py")
krea2_flow = importlib.util.module_from_spec(_FLOW_SPEC)
_FLOW_SPEC.loader.exec_module(krea2_flow)
_NAG_SPEC = importlib.util.spec_from_file_location("slrd_controls_krea2_nag", ROOT / "krea2_nag.py")
krea2_nag = importlib.util.module_from_spec(_NAG_SPEC)
sys.modules[_NAG_SPEC.name] = krea2_nag  # dataclasses resolve their defining module
_NAG_SPEC.loader.exec_module(krea2_nag)
NAG_WIDGETS = ["nag_enabled", "nag_scale", "nag_tau", "nag_alpha", "nag_stage_scope",
               "nag_sigma_start", "nag_sigma_end"]
REGENERATION_MODES = ("trajectory", "planner_final_img2img", "planner_final_upscale_only",
                      "planner_final_native_refine", "spectral_progressive", "trajectory_auto", "trajectory_auto_native")
SAMPLERS = ("euler", "dpmpp_2m", "res_multistep", "deis", "ipndm", "ipndm_v", "gradient_estimation", "er_sde", "sa_solver", "sa_solver_pece")


def _node(planned=()):
    source = ast.parse((ROOT / "nodes.py").read_text())
    cls = next(n for n in source.body if isinstance(n, ast.ClassDef)
               and n.name == "Krea2TurboFlowAlignedRegenerate")
    # Module-level definitions the production class reads at call time.
    support = [
        n for n in source.body
        if (isinstance(n, ast.FunctionDef) and n.name in (
            "_without_patch_lattice", "_prepare_krea2_nag", "_report_krea2_nag"))
        or (isinstance(n, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "PATCH_LATTICE_CORRECTIONS" for t in n.targets))
    ]
    assert len(support) == 4

    class Krea2:
        pass

    calls = []
    results = []
    log_lines = []
    planning = []
    native_only = []
    model = SimpleNamespace(
        model=Krea2(),
        get_model_object=lambda name: SimpleNamespace(shift=1.15),
    )

    # Use the actual geometry helpers, including the aspect-ratio rounding.
    import slrd_core as _slrd_core
    core_source = ast.parse((ROOT / "slrd_core.py").read_text())
    geometry = {"math": math, "torch": torch}
    core_helpers = [n for n in core_source.body if isinstance(n, ast.FunctionDef)
                    and n.name in ("_round_to_multiple", "latent_target_hw_from_megapixels", "intermediate_stage_hw")]
    exec(compile(ast.Module(body=core_helpers, type_ignores=[]), str(ROOT / "slrd_core.py"),
                 "exec"), geometry)

    def calculate_sigmas(model, scheduler, steps, denoise):
        del model, denoise
        if scheduler == "sgm_uniform":
            return torch.tensor([1., .8, .9, 0.])  # invalid: must fail before sampling
        return torch.linspace(1., 0., steps + 1)

    def prefix(values, threshold):
        return sum(1 for v in values[:-1] if v > threshold)

    def run(**kwargs):
        calls.append(kwargs)
        if results:
            return results[-1]
        return SimpleNamespace(output="target", lowres_planner="planner",
                               denoised_output="denoised")

    namespace = {
        "math": math, "torch": torch,
        "comfy": SimpleNamespace(model_base=SimpleNamespace(Krea2=Krea2)),
        "compat_scheduler_names": lambda: ["simple", "normal", "sgm_uniform"],
        "krea2_sampler_names": lambda: list(SAMPLERS),
        "REGENERATION_MODES": REGENERATION_MODES,
        "fix_latent_channels": lambda model, latent: latent,
        "latent_target_hw_from_megapixels": geometry["latent_target_hw_from_megapixels"],
        "intermediate_stage_hw": geometry["intermediate_stage_hw"],
        "parse_stage_megapixels": lambda text: (
            [float(x) for x in text.split(",") if x.strip()] if text else []
        ),
        "plan_stage_megapixels": lambda *args: (planning.append(args), list(planned))[1],
        "plan_stage_aware_planner_hw": _slrd_core.plan_stage_aware_planner_hw,
        "full_lock_prefix_length": prefix,
        "calculate_sigmas": calculate_sigmas,
        "effective_er_sde_sigmas": lambda sigmas, model: sigmas,
        "krea2_er_sde_options": lambda mode, order, eta, noise: {
            "max_stage": order,
            "s_noise": 0.0 if mode == "ODE" or eta == 0 else float(noise),
            "noise_scaler": SimpleNamespace(
                solver_type="ODE" if mode == "ODE" or eta == 0 else mode,
                eta=float(eta),
            ),
        },
        "krea2_sa_solver_options": lambda model, **kwargs: kwargs,
        "sa_native_only_scope": lambda enabled: (native_only.append(enabled), nullcontext())[1],
        "krea2_nag": krea2_nag,
        "ASAG_TYPE": "KREA2_ASAG",
        "krea2_nag_scope": lambda settings: nullcontext(None),
        "SNR_SOLVER_NAMES": frozenset({"er_sde", "sa_solver", "sa_solver_pece"}),
        "ScaleLockConfig": SimpleNamespace,
        "run_scale_locked_ksampler": run,
        "parse_transition_sigmas": spectral.parse_transition_sigmas,
        "logger": SimpleNamespace(info=lambda *args: log_lines.append(args), warning=lambda *args: None),
        "patch_lattice_metrics": krea2_flow.patch_lattice_metrics,
        "remove_patch_lattice": krea2_flow.remove_patch_lattice,
        # resolution.MAX_MEGAPIXELS on the native 16384-pixel canvas.
        "MAX_MEGAPIXELS": 256.0,
    }
    exec(compile(ast.Module(body=support + [cls], type_ignores=[]), str(ROOT / "nodes.py"),
                 "exec"), namespace)
    node = namespace[cls.name]()
    node.results = results
    node.log_lines = log_lines
    latent = {"samples": torch.zeros(1, 16, 200, 200)}
    base_args = (model, "positive", "negative", latent, 42, 1.0, 0.0, 0.0)
    node.planning = planning
    node.native_only = native_only
    return node, calls, base_args


def _calibration_node():
    # Run the production calibration node with a strict model-format stub.
    # Invalid inputs must fail before process_latent_in or the spectral fit.
    source = ast.parse((ROOT / "nodes.py").read_text())
    cls = next(n for n in source.body if isinstance(n, ast.ClassDef)
               and n.name == "Krea2SpectralCalibration")

    def unexpected(*args, **kwargs):
        raise AssertionError("invalid calibration input reached model processing")

    namespace = {
        "torch": torch,
        "CALIBRATION_TYPE": spectral.CALIBRATION_TYPE,
        "build_calibration": unexpected,
        "describe_calibration": unexpected,
        "logger": SimpleNamespace(info=unexpected),
    }
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(ROOT / "nodes.py"),
                 "exec"), namespace)
    model = SimpleNamespace(model=SimpleNamespace(
        latent_format=SimpleNamespace(latent_channels=16),
        process_latent_in=unexpected,
    ))
    return namespace[cls.name](), model


@pytest.mark.parametrize("channels", [4, 16])
def test_spectral_calibration_rejects_empty_generation_canvas(channels):
    node, model = _calibration_node()
    with pytest.raises(ValueError, match="empty latent canvas.*VAE Encode"):
        node.calibrate(model, {"samples": torch.zeros(1, channels, 64, 80)})


def test_spectral_calibration_reports_actual_and_expected_channels():
    node, model = _calibration_node()
    with pytest.raises(ValueError, match="expected 16 latent channels, received 4.*VAE Encode"):
        node.calibrate(model, {"samples": torch.ones(1, 4, 64, 80)})


def test_existing_widget_slots_and_explicit_defaults():
    node, calls, args = _node()
    schema = node.INPUT_TYPES()
    optional = list(schema["optional"])
    assert optional == [
        "steps", "composition_lock_sigma", "max_stage_upscale",
        "stage_megapixels", "cfg", "sampler_name", "scheduler",
        "er_sde_solver_type", "er_sde_max_stage", "er_sde_eta", "er_sde_s_noise",
        "sa_eta", "sa_sde_start_percent", "sa_sde_end_percent", "sa_s_noise",
        "sa_predictor_order", "sa_corrector_order", "sa_simple_order_2",
        "sa_spectrum_forecasts", "sa_planner_spectrum_forecasts",
        "regeneration_mode", "img2img_start_sigma", "handoff_diagnostics",
        "planner_fidelity_strength", "planner_detail_strength",
        "latent_upscale_method",
        "progressive_transition_sigmas", "spectral_tolerance", "spectral_calibration",
        "stage_planning", "highres_min_step_fraction",
        "patch_lattice_correction",
        # Appended: every earlier saved widget keeps its slot.
        *NAG_WIDGETS,
        "highres_sampler_name",
        "final_sampler_name",
        "restart_stage_steps",
        "stage_profiling",
        "restart_noise",
        "img2img_step_increment",
        # Socket-only input (no widget slot): saved widget values keep their positions.
        "asag",
        # Appended after every earlier widget.
        "first_stage_source",
        "first_stage_blend",
        "first_stage_steps",
        "first_stage_upscale",
        "first_stage_start_sigma",
        "stage_aware_planner",
        "stage_aware_max_area_increase",
    ]
    assert schema["optional"]["asag"][0] == "KREA2_ASAG"
    assert schema["optional"]["first_stage_source"][1]["default"] == "trajectory"
    assert schema["optional"]["first_stage_blend"][1]["default"] == 1.0
    assert schema["optional"]["first_stage_steps"][1]["default"] == 0
    assert schema["optional"]["first_stage_upscale"][0] == ["interpolate", "configured"]
    assert schema["optional"]["first_stage_upscale"][1]["default"] == "interpolate"
    assert schema["optional"]["first_stage_start_sigma"][1]["default"] == 0.0
    assert schema["optional"]["highres_sampler_name"][0] == ["same_as_planner", *SAMPLERS]
    assert schema["optional"]["highres_sampler_name"][1]["default"] == "same_as_planner"
    assert schema["optional"]["final_sampler_name"][0] == ["same_as_highres", *SAMPLERS]
    assert schema["optional"]["final_sampler_name"][1]["default"] == "same_as_highres"
    assert schema["optional"]["restart_stage_steps"][1]["default"] == 0
    assert schema["optional"]["stage_profiling"][1]["default"] is False
    assert schema["optional"]["restart_noise"][0] == ["coupled", "independent"]
    assert schema["optional"]["restart_noise"][1]["default"] == "coupled"
    assert schema["optional"]["img2img_step_increment"][1]["default"] == 0
    assert schema["optional"]["nag_enabled"][1]["default"] is False
    assert [schema["optional"][k][1]["default"] for k in NAG_WIDGETS[1:]] == [3.0, 2.5, 0.25, "all", 1.0, 0.0]
    assert schema["optional"]["nag_stage_scope"][0] == [
        "all", "planner_only", "refinement_only", "intermediate_only", "planner_and_intermediate", "final_only"
    ]
    assert schema["optional"]["nag_tau"][1]["min"] == 1.0
    assert schema["optional"]["patch_lattice_correction"][0] == ["off", "final_latent"]
    assert schema["optional"]["patch_lattice_correction"][1]["default"] == "off"
    assert schema["optional"]["latent_upscale_method"][0] == ["interpolate", "sesqui_wan21"]
    assert schema["optional"]["latent_upscale_method"][1]["default"] == "interpolate"
    assert schema["optional"]["regeneration_mode"][0] == list(REGENERATION_MODES)
    assert schema["optional"]["progressive_transition_sigmas"][1]["default"] == ""
    assert schema["optional"]["spectral_tolerance"][1]["default"] == 0.01
    assert schema["optional"]["spectral_calibration"][0] == "SLRD_SPECTRUM"
    assert schema["optional"]["stage_planning"][0] == ["manual", "auto_two_passes"]
    assert schema["optional"]["stage_planning"][1]["default"] == "manual"
    assert schema["optional"]["highres_min_step_fraction"][1]["default"] == 0.25
    assert schema["optional"]["regeneration_mode"][1]["default"] == "trajectory"
    assert schema["optional"]["steps"][1]["default"] == 12
    assert schema["optional"]["composition_lock_sigma"][1]["default"] == 0.65
    assert schema["optional"]["max_stage_upscale"][1]["default"] == 4.0
    assert schema["required"]["planner_megapixels"][1]["default"] == 1.0
    assert schema["required"]["planner_megapixels"][1]["max"] == 256.0
    assert "4096x4096" in schema["required"]["planner_megapixels"][1]["tooltip"]
    assert schema["optional"]["img2img_start_sigma"][1]["default"] == 0.65
    assert schema["optional"]["handoff_diagnostics"][0] == ["off", "log", "log_and_save_latents",
                                                            "compare_first_handoff"]
    assert schema["optional"]["handoff_diagnostics"][1]["default"] == "off"
    assert schema["optional"]["planner_fidelity_strength"][1]["default"] == 0.0
    assert schema["optional"]["planner_detail_strength"][1]["default"] == 0.20
    assert schema["optional"]["cfg"][1]["default"] == 1.0
    assert schema["optional"]["sampler_name"][0] == list(SAMPLERS)
    assert schema["optional"]["sampler_name"][1]["default"] == "euler"
    assert schema["optional"]["scheduler"][1]["default"] == "simple"
    assert schema["optional"]["er_sde_solver_type"][1]["default"] == "ER-SDE"
    assert schema["optional"]["er_sde_max_stage"][1]["default"] == 3
    assert schema["optional"]["er_sde_eta"][1]["default"] == 1.0
    assert schema["optional"]["er_sde_s_noise"][1]["default"] == 1.0
    assert schema["optional"]["sa_eta"][1]["default"] == 1.0
    assert schema["optional"]["sa_sde_start_percent"][1]["default"] == 0.2
    assert schema["optional"]["sa_sde_end_percent"][1]["default"] == 0.35
    assert schema["optional"]["sa_predictor_order"][1]["default"] == 3
    assert schema["optional"]["sa_corrector_order"][1]["default"] == 4
    assert schema["optional"]["sa_simple_order_2"][1]["default"] is False
    assert schema["optional"]["sa_spectrum_forecasts"][1]["default"] is True
    assert schema["optional"]["sa_planner_spectrum_forecasts"][1]["default"] is True
    assert node.sample(*args) == ("target", "planner", "denoised")
    assert (calls[-1]["cfg"], calls[-1]["sampler_name"],
            calls[-1]["scheduler"]) == (1.0, "euler", "simple")
    assert calls[-1]["stage_hw"] == ()
    assert calls[-1]["regeneration_mode"] == "trajectory"
    assert calls[-1]["img2img_start_sigma"] is None
    assert calls[-1]["handoff_diagnostics"] == "off"
    assert calls[-1]["planner_fidelity_strength"] == 0.0
    assert calls[-1]["planner_detail_strength"] == 0.20


def test_configured_cfg_sampler_scheduler_route_to_both_passes():
    node, calls, args = _node()
    node.sample(*args, cfg=2.5, sampler_name="dpmpp_2m", scheduler="normal")
    assert (calls[-1]["cfg"], calls[-1]["sampler_name"],
            calls[-1]["scheduler"]) == (2.5, "dpmpp_2m", "normal")
    node.sample(*args, cfg=0.0, sampler_name="euler", scheduler="normal",
                stage_megapixels="2")
    assert calls[-1]["stage_hw"]
    assert calls[-1]["cfg"] == 0.0


@pytest.mark.parametrize("sampler_name", SAMPLERS)
def test_every_offered_solver_routes_single_stage_and_resolution_ladders(sampler_name):
    node, calls, args = _node()
    node.sample(*args, sampler_name=sampler_name, max_stage_upscale=0.0)
    assert calls[-1]["sampler_name"] == sampler_name and calls[-1]["stage_hw"] == ()
    node.sample(*args, sampler_name=sampler_name, stage_megapixels="2")
    assert calls[-1]["sampler_name"] == sampler_name and calls[-1]["stage_hw"]


@pytest.mark.parametrize("extra, message", [
    ({"cfg": float("nan")}, "CFG must be finite"),
    ({"cfg": float("inf")}, "CFG must be finite"),
    ({"cfg": -1.0}, "CFG must be finite"),
    ({"cfg": 101.0}, "CFG must be finite"),
    ({"sampler_name": "heun"}, "Unsupported Krea 2 sampler"),
    ({"sampler_name": "dpmpp_2m_cfg_pp"}, "Unsupported Krea 2 sampler"),
    ({"scheduler": "not_a_scheduler"}, "Unsupported Krea 2 scheduler"),
    ({"scheduler": "sgm_uniform"}, "strictly decreasing"),
])
def test_invalid_selection_rejected_before_any_sampling(extra, message):
    node, calls, args = _node()
    with pytest.raises(ValueError, match=message):
        node.sample(*args, **extra)
    assert not calls


def test_er_sde_options_are_routed_without_changing_other_solvers():
    node, calls, args = _node()
    node.sample(*args, sampler_name="er_sde", er_sde_solver_type="Reverse-time SDE",
                er_sde_max_stage=2, er_sde_eta=.7, er_sde_s_noise=.8,
                stage_megapixels="2")
    assert calls[-1]["sampler_options"] == {
        "max_stage": 2, "s_noise": .8,
        "noise_scaler": SimpleNamespace(solver_type="Reverse-time SDE", eta=.7),
    }
    assert calls[-1]["stage_hw"]
    node.sample(*args, sampler_name="euler")
    assert calls[-1]["sampler_options"] is None



@pytest.mark.parametrize("sampler_name", ["sa_solver", "sa_solver_pece"])
def test_sa_solver_optional_controls_are_routed_to_native_sampler(sampler_name):
    node, calls, args = _node()
    node.sample(
        *args, sampler_name=sampler_name, sa_eta=.45,
        sa_sde_start_percent=.1, sa_sde_end_percent=.9,
        sa_s_noise=.75, sa_predictor_order=5, sa_corrector_order=2,
        sa_simple_order_2=True,
    )
    assert calls[-1]["sampler_name"] == sampler_name
    assert calls[-1]["sampler_options"] == {
        "eta": .45, "sde_start_percent": .1, "sde_end_percent": .9,
        "s_noise": .75, "predictor_order": 5, "corrector_order": 2,
        "simple_order_2": True,
    }
    node.sample(*args, sampler_name="euler")
    assert calls[-1]["sampler_options"] is None



@pytest.mark.parametrize("sampler_name", ["sa_solver", "sa_solver_pece"])
@pytest.mark.parametrize("forecasts", [False, True])
def test_sa_forecast_option_is_local_to_selected_sampler(sampler_name, forecasts):
    node, calls, args = _node()
    node.sample(*args, sampler_name=sampler_name, sa_spectrum_forecasts=forecasts)
    assert calls[-1]["sampler_name"] == sampler_name
    assert "sa_spectrum_forecasts" not in calls[-1]["sampler_options"]
    # A future model path must never inherit the previous SA runtime toggle.
    node.sample(*args, sampler_name="euler", sa_spectrum_forecasts=forecasts)
    assert calls[-1]["sampler_name"] == "euler"
    assert calls[-1]["sampler_options"] is None


def test_sa_invalid_forecast_control_fails_before_sampling():
    node, calls, args = _node()
    with pytest.raises(ValueError, match="sa_spectrum_forecasts must be a boolean"):
        node.sample(*args, sampler_name="sa_solver", sa_spectrum_forecasts=1)
    assert not calls



@pytest.mark.parametrize("sampler_name", SAMPLERS)
@pytest.mark.parametrize("planner_forecasts", [False, True])
def test_planner_native_control_applies_to_every_sampler(sampler_name, planner_forecasts):
    node, calls, args = _node()
    node.sample(*args, sampler_name=sampler_name, sa_planner_spectrum_forecasts=planner_forecasts)
    assert calls[-1]["sa_planner_native_only"] is not planner_forecasts
    assert "sa_planner_spectrum_forecasts" not in (calls[-1]["sampler_options"] or {})
    assert "sa_planner_native_only" not in (calls[-1]["sampler_options"] or {})
    assert "All Spectrum-supported samplers" in (
        node.INPUT_TYPES()["optional"]["sa_planner_spectrum_forecasts"][1]["tooltip"]
    )
    # A following invocation with the default enabled policy must not
    # retain the previous planner's native-only selection.
    node.sample(*args, sampler_name=sampler_name)
    assert calls[-1]["sa_planner_native_only"] is False


@pytest.mark.parametrize("sampler_name", ["sa_solver", "sa_solver_pece"])
def test_sa_full_invocation_native_control_remains_independent_of_planner(sampler_name):
    node, calls, args = _node()
    node.sample(*args, sampler_name=sampler_name, sa_spectrum_forecasts=False,
                sa_planner_spectrum_forecasts=True)
    assert calls[-1]["sa_planner_native_only"] is False




@pytest.mark.parametrize("mode", ["log_and_save_latents", "compare_first_handoff"])
def test_spectral_progressive_rejects_saved_handoff_modes_before_sampling(mode):
    node, calls, args = _node()
    with pytest.raises(ValueError, match="spectral_progressive has no planner handoff latents"):
        node.sample(*args,
                    regeneration_mode="spectral_progressive", handoff_diagnostics=mode)
    assert not calls


def test_native_spectrum_scopes_preserve_sa_only_and_planner_all_sampler_separation(monkeypatch):
    import contextvars
    import sys
    from contextlib import contextmanager

    source = ast.parse((ROOT / "slrd_runtime.py").read_text())
    functions = [
        n for n in source.body
        if isinstance(n, ast.FunctionDef)
        and n.name in ("_spectrum_runtime_modules", "_spectrum_force_native_vars", "sa_native_only_scope")
    ]
    assert len(functions) == 3
    env = {
        "contextvars": contextvars, "sys": sys,
        "contextmanager": contextmanager,
        "_SPECTRUM_RUNTIME": "comfyui_spectrum_krea2.runtime",
    }
    exec(compile(ast.Module(body=functions, type_ignores=[]),
                 str(ROOT / "slrd_runtime.py"), "exec"), env)
    native_scope = env["sa_native_only_scope"]
    sa_flag = contextvars.ContextVar("test_sa_native_only", default=False)
    planner_flag = contextvars.ContextVar("test_all_sampler_native_only", default=False)
    monkeypatch.setitem(
        sys.modules, "test_loaded.comfyui_spectrum_krea2.runtime",
        SimpleNamespace(FORCE_NATIVE=sa_flag, FORCE_NATIVE_ALL_SAMPLERS=planner_flag)
    )

    with native_scope(True, all_samplers=True):
        assert planner_flag.get() is True and sa_flag.get() is False
        with native_scope(True):
            assert planner_flag.get() is True and sa_flag.get() is True
        assert planner_flag.get() is True and sa_flag.get() is False
    assert planner_flag.get() is False and sa_flag.get() is False

    with pytest.raises(RuntimeError, match="interrupted"):
        with native_scope(True, all_samplers=True):
            assert planner_flag.get() is True
            raise RuntimeError("interrupted")
    assert planner_flag.get() is False and sa_flag.get() is False


def test_planner_native_scope_rejects_stale_spectrum_runtime(monkeypatch):
    import contextvars
    import sys
    from contextlib import contextmanager

    source = ast.parse((ROOT / "slrd_runtime.py").read_text())
    functions = [
        n for n in source.body if isinstance(n, ast.FunctionDef)
        and n.name in ("_spectrum_runtime_modules", "_spectrum_force_native_vars", "sa_native_only_scope")
    ]
    env = {
        "contextvars": contextvars, "sys": sys,
        "contextmanager": contextmanager,
        "_SPECTRUM_RUNTIME": "comfyui_spectrum_krea2.runtime",
    }
    exec(compile(ast.Module(body=functions, type_ignores=[]),
                 str(ROOT / "slrd_runtime.py"), "exec"), env)
    monkeypatch.setitem(
        sys.modules, "test_legacy.comfyui_spectrum_krea2.runtime",
        SimpleNamespace(FORCE_NATIVE=contextvars.ContextVar("old_sa_only", default=False))
    )
    with pytest.raises(RuntimeError, match="FORCE_NATIVE_ALL_SAMPLERS"):
        with env["sa_native_only_scope"](True, all_samplers=True):
            raise AssertionError("stale Spectrum runtime must be rejected")


def test_sa_invalid_planner_forecast_control_rejected_before_any_sampling():
    node, calls, args = _node()
    with pytest.raises(ValueError, match="sa_planner_spectrum_forecasts must be a boolean"):
        node.sample(*args, sampler_name="sa_solver", sa_planner_spectrum_forecasts=1)
    assert not calls



@pytest.mark.parametrize("sampler_name", SAMPLERS)
def test_planner_final_img2img_routes_with_every_solver_and_ignores_lock_sigma(sampler_name):
    node, calls, args = _node()
    node.sample(*args, sampler_name=sampler_name, regeneration_mode="planner_final_img2img",
                img2img_start_sigma=0.4, stage_megapixels="2")
    call = calls[-1]
    assert call["regeneration_mode"] == "planner_final_img2img"
    assert call["img2img_start_sigma"] == 0.4
    assert call["sampler_name"] == sampler_name and call["stage_hw"]
    # A composition lock that would leave no trajectory step is irrelevant here.
    node.sample(*args, sampler_name=sampler_name, regeneration_mode="planner_final_img2img",
                composition_lock_sigma=0.0, steps=2, img2img_start_sigma=0.6, stage_megapixels="2")
    assert calls[-1]["regeneration_mode"] == "planner_final_img2img"


def test_trajectory_mode_ignores_img2img_sigma():
    node, calls, args = _node()
    node.sample(*args, img2img_start_sigma=0.3)
    first = dict(calls[-1])
    node.sample(*args, img2img_start_sigma=0.9)
    assert calls[-1] == first
    assert first["img2img_start_sigma"] is None and first["regeneration_mode"] == "trajectory"


@pytest.mark.parametrize("extra, message", [
    ({"regeneration_mode": "img2img"}, "regeneration_mode must be one of"),
    ({"handoff_diagnostics": "verbose"}, "handoff_diagnostics must be"),
    ({"regeneration_mode": "planner_final_img2img", "img2img_start_sigma": 0.0}, "strictly between"),
    ({"regeneration_mode": "planner_final_img2img", "img2img_start_sigma": 1.0}, "strictly between"),
    ({"regeneration_mode": "planner_final_img2img", "img2img_start_sigma": float("nan")}, "strictly between"),
    ({"regeneration_mode": "planner_final_img2img", "img2img_start_sigma": True}, "strictly between"),
    # linspace(1, 0, 9): 0.05 lies below the last nonzero sigma 0.125.
    ({"regeneration_mode": "planner_final_img2img", "img2img_start_sigma": 0.05}, "no usable refinement"),
])
def test_invalid_img2img_configuration_rejected_before_sampling(extra, message):
    node, calls, args = _node()
    with pytest.raises(ValueError, match=message):
        node.sample(*args, **extra)
    assert not calls


@pytest.mark.parametrize("index", [6, 7])
def test_img2img_rejects_nonzero_trajectory_lock_strengths(index):
    node, calls, args = _node()
    args = list(args)
    args[index] = 0.25
    with pytest.raises(ValueError, match="coarse_lock_strength and mid_lock_strength to 0"):
        node.sample(*args, regeneration_mode="planner_final_img2img")
    assert not calls
    node.sample(*args)  # trajectory mode keeps its existing lock-strength behavior
    assert calls[-1]["regeneration_mode"] == "trajectory"


@pytest.mark.parametrize("strength", [0.25, 0.6, 1.0])
def test_disabled_planner_fidelity_rejected_before_sampling(strength):
    node, calls, args = _node()
    with pytest.raises(ValueError, match="disabled after real Krea 2 checkpoint"):
        node.sample(*args, regeneration_mode="planner_final_img2img",
                    planner_fidelity_strength=strength)
    assert not calls


@pytest.mark.parametrize("strength", [-1.0, 1.1, float("nan"), True])
def test_planner_fidelity_invalid_rejected_before_sampling(strength):
    node, calls, args = _node()
    with pytest.raises(ValueError, match="planner_fidelity_strength"):
        node.sample(*args, regeneration_mode="planner_final_img2img",
                    planner_fidelity_strength=strength)
    assert not calls


def test_planner_fidelity_nonzero_rejected_in_trajectory():
    node, calls, args = _node()
    with pytest.raises(ValueError, match="disabled after real Krea 2 checkpoint"):
        node.sample(*args, planner_fidelity_strength=0.5)
    assert not calls


@pytest.mark.parametrize("detail", [0.0, 0.2, 0.5, 1.0])
def test_planner_detail_strength_routes_without_modifying_other_controls(detail):
    node, calls, args = _node()
    node.sample(*args, regeneration_mode="planner_final_img2img",
                planner_fidelity_strength=0.0, planner_detail_strength=detail)
    assert calls[-1]["planner_detail_strength"] == detail
    assert calls[-1]["planner_fidelity_strength"] == 0.0


@pytest.mark.parametrize("detail", [-0.1, 1.1, float("nan"), True])
def test_invalid_planner_detail_rejected_before_sampling(detail):
    node, calls, args = _node()
    with pytest.raises(ValueError, match="planner_detail_strength"):
        node.sample(*args, regeneration_mode="planner_final_img2img",
                    planner_fidelity_strength=0.0, planner_detail_strength=detail)
    assert not calls



def test_latent_upscale_method_defaults_to_interpolate_and_routes():
    node, calls, args = _node()
    node.sample(*args)
    assert calls[-1]["latent_upscale_method"] == "interpolate"
    node.sample(*args, regeneration_mode="planner_final_img2img", latent_upscale_method="sesqui_wan21",
                stage_megapixels="2")
    assert calls[-1]["latent_upscale_method"] == "sesqui_wan21"
    assert calls[-1]["regeneration_mode"] == "planner_final_img2img"


def test_invalid_latent_upscale_method_rejected_before_sampling():
    node, calls, args = _node()
    with pytest.raises(ValueError, match="latent_upscale_method must be"):
        node.sample(*args, latent_upscale_method="bicubic")
    assert not calls


@pytest.mark.parametrize("method", ["interpolate", "sesqui_wan21"])
def test_upscale_only_node_routes_without_target_refinement(method):
    node, calls, args = _node()
    node.sample(*args, regeneration_mode="planner_final_upscale_only",
                latent_upscale_method=method, img2img_start_sigma=0.0)
    assert calls[-1]["regeneration_mode"] == "planner_final_upscale_only"
    assert calls[-1]["latent_upscale_method"] == method
    assert calls[-1]["img2img_start_sigma"] is None


@pytest.mark.parametrize("mode", ["planner_final_img2img", "planner_final_upscale_only"])
def test_planner_final_modes_reject_nonzero_trajectory_band_strengths(mode):
    node, calls, args = _node()
    with pytest.raises(ValueError, match="set coarse_lock_strength and mid_lock_strength to 0"):
        modified = args[:6] + (0.5,) + args[7:]
        node.sample(*modified, regeneration_mode=mode)
    assert not calls


def test_native_refine_mode_uses_one_internal_stage_and_preserves_saved_widget_order():
    node, calls, args = _node()
    args = list(args)
    args[3] = {"samples": torch.zeros(1, 16, 444, 444)}
    node.sample(*args, regeneration_mode="planner_final_native_refine",
                latent_upscale_method="sesqui_wan21", img2img_start_sigma=0.4,
                max_stage_upscale=1.2)
    call = calls[-1]
    assert call["stage_hw"] == ()
    assert call["img2img_start_sigma"] == 0.4
    assert call["regeneration_mode"] == "planner_final_native_refine"
    assert call["latent_upscale_method"] == "sesqui_wan21"


def test_native_refine_rejects_manual_stage_or_wrong_backend_before_sampling():
    node, calls, args = _node()
    args = list(args)
    args[3] = {"samples": torch.zeros(1, 16, 444, 444)}
    with pytest.raises(ValueError, match="requires latent_upscale_method=sesqui_wan21"):
        node.sample(*args, regeneration_mode="planner_final_native_refine")
    with pytest.raises(ValueError, match="clear stage_megapixels"):
        node.sample(*args, regeneration_mode="planner_final_native_refine",
                    latent_upscale_method="sesqui_wan21", stage_megapixels="4")
    assert not calls


@pytest.mark.parametrize("index", [6, 7])
def test_native_refine_rejects_trajectory_band_locks(index):
    node, calls, args = _node()
    args = list(args)
    args[index] = 0.4
    with pytest.raises(ValueError, match="set coarse_lock_strength and mid_lock_strength to 0"):
        node.sample(*args, regeneration_mode="planner_final_native_refine",
                    latent_upscale_method="sesqui_wan21")
    assert not calls


def test_staged_upscale_only_ignores_composition_lock():
    # planner_final_upscale_only never uses the composition lock, so a lock
    # value that would leave no released step must not reject staged runs.
    node, calls, args = _node()
    node.sample(*args, regeneration_mode="planner_final_upscale_only",
                composition_lock_sigma=0.0, stage_megapixels="2")
    assert calls[-1]["regeneration_mode"] == "planner_final_upscale_only"
    assert calls[-1]["stage_hw"]


def test_staged_trajectory_rejects_lock_without_a_locked_prefix():
    # At composition_lock_sigma=1.0 later stages would restart at sigma 1
    # and discard the enlarged previous stage.
    node, calls, args = _node()
    with pytest.raises(ValueError, match="below the first schedule sigma"):
        node.sample(*args, composition_lock_sigma=1.0, stage_megapixels="2")
    assert not calls
    node.sample(*args, composition_lock_sigma=1.0, max_stage_upscale=0.0)
    assert calls[-1]["stage_hw"] == ()


def test_saved_workflows_keep_defaults_and_disable_progressive_inputs():
    node, calls, args = _node()
    node.sample(*args)
    call = calls[-1]
    assert call["regeneration_mode"] == "trajectory"
    assert call["steps"] == 12
    assert call["config"].full_lock_sigma == 0.65
    assert call["progressive_transition_sigmas"] == []
    assert call["spectral_calibration"] is None
    assert call["spectral_tolerance"] == 0.01



@pytest.mark.parametrize("mode", [
    "trajectory", "planner_final_img2img", "planner_final_upscale_only",
    "planner_final_native_refine",
])
@pytest.mark.parametrize("saved_text", ["0.80, 0.65", "0.50, 0.70", "not-a-schedule"])
def test_other_modes_ignore_stored_spectral_transition_values(mode, saved_text):
    node, calls, args = _node()
    args = list(args)
    kwargs = {"regeneration_mode": mode, "progressive_transition_sigmas": saved_text}
    if mode == "planner_final_native_refine":
        args[3] = {"samples": torch.zeros(1, 16, 444, 444)}
        kwargs["latent_upscale_method"] = "sesqui_wan21"
    node.sample(*args, **kwargs)
    assert calls[-1]["regeneration_mode"] == mode
    assert calls[-1]["progressive_transition_sigmas"] == []


def test_saved_spectral_transition_schedule_reactivates_when_mode_changes_back():
    node, calls, args = _node()
    saved_text = "0.80, 0.65"
    node.sample(*args, regeneration_mode="trajectory", progressive_transition_sigmas=saved_text)
    assert calls[-1]["progressive_transition_sigmas"] == []
    node.sample(*args, regeneration_mode="spectral_progressive",
                stage_megapixels="2", progressive_transition_sigmas=saved_text)
    assert calls[-1]["progressive_transition_sigmas"] == [0.8, 0.65]


def test_spectral_progressive_routes_parsed_sigmas_and_calibration():
    node, calls, args = _node()
    calibration = {"type": "SLRD_SPECTRUM"}
    node.sample(*args, regeneration_mode="spectral_progressive", stage_megapixels="2",
                progressive_transition_sigmas="0.9, 0.6", spectral_tolerance=0.02)
    assert calls[-1]["regeneration_mode"] == "spectral_progressive"
    assert calls[-1]["progressive_transition_sigmas"] == [0.9, 0.6]
    assert calls[-1]["spectral_tolerance"] == 0.02
    node.sample(*args, regeneration_mode="spectral_progressive", spectral_calibration=calibration)
    assert calls[-1]["spectral_calibration"] is calibration
    assert calls[-1]["progressive_transition_sigmas"] == []


def test_spectral_progressive_staged_run_skips_trajectory_release_validation():
    # Staged trajectory runs require a locked prefix; progressive runs plan
    # their own transitions and must not inherit that rejection.
    node, calls, args = _node()
    node.sample(*args, regeneration_mode="spectral_progressive", stage_megapixels="2",
                composition_lock_sigma=1.0, progressive_transition_sigmas="0.9, 0.6")
    assert calls[-1]["regeneration_mode"] == "spectral_progressive"


@pytest.mark.parametrize("text", ["0.5, 0.7", "1.2", "x"])
def test_invalid_progressive_transition_sigmas_rejected_before_sampling(text):
    node, calls, args = _node()
    with pytest.raises(ValueError, match="progressive_transition_sigmas"):
        node.sample(*args, regeneration_mode="spectral_progressive", progressive_transition_sigmas=text)
    assert not calls


def test_trajectory_auto_uses_existing_widgets_without_manual_refinement_sigmas():
    node, calls, args = _node()
    node.sample(*args, regeneration_mode="trajectory_auto", stage_megapixels="2",
                img2img_start_sigma=0.0, progressive_transition_sigmas="invalid inactive setting")
    call = calls[-1]
    assert call["regeneration_mode"] == "trajectory_auto"
    assert call["stage_hw"]
    assert call["img2img_start_sigma"] is None
    assert call["progressive_transition_sigmas"] == []


@pytest.mark.parametrize("mode", ["trajectory_auto", "trajectory_auto_native"])
@pytest.mark.parametrize("target,planner,expected", [
    ((572, 572), 4.0, (378, 378)),
    ((702, 468), 4.0, (464, 308)),
    ((468, 702), 4.0, (308, 464)),
])
def test_auto_two_passes_is_aspect_ratio_independent(mode, target, planner, expected):
    node, calls, args = _node()
    args = list(args)
    args[3] = {"samples": torch.empty(1, 16, *target, device="meta")}
    args[5] = planner
    for cap in (0.0, 2.0, 4.0, 64.0):
        node.sample(*args, regeneration_mode=mode, stage_planning="auto_two_passes",
                    max_stage_upscale=cap)
        assert calls[-1]["stage_hw"] == (expected,)
        assert calls[-1]["regeneration_mode"] == mode
    assert not node.planning
    assert any("high_resolution_passes=2" in line[0] for line in node.log_lines)


def test_auto_two_passes_respects_explicit_stages_and_other_modes():
    node, calls, args = _node(planned=(2.0,))
    node.sample(*args, regeneration_mode="trajectory_auto_native",
                stage_planning="auto_two_passes", stage_megapixels="2")
    assert calls[-1]["stage_hw"] == ((176, 176),)
    assert not node.planning

    node.sample(*args, regeneration_mode="trajectory",
                stage_planning="auto_two_passes")
    assert node.planning[-1][2] == 4.0
    with pytest.raises(ValueError, match="stage_planning"):
        node.sample(*args, stage_planning="invalid")


@pytest.mark.parametrize("mode", ["trajectory_auto", "trajectory_auto_native"])
def test_manual_auto_modes_respect_user_area_cap_and_explicit_sizes(mode):
    node, calls, args = _node(planned=(2.0,))
    node.sample(*args, regeneration_mode=mode)
    assert calls[-1]["stage_hw"] == ((176, 176),)
    assert node.planning[-1] == (124 * 124 * 64.0, 200 * 200 * 64.0, 4.0)
    node.sample(*args, regeneration_mode=mode, stage_megapixels="2", max_stage_upscale=0.)
    assert calls[-1]["stage_hw"] == ((176, 176),)
    node, calls, args = _node()
    node.sample(*args, regeneration_mode=mode, max_stage_upscale=0.)
    assert calls[-1]["stage_hw"] == ()
    assert node.planning[-1][2] == 0.0


def test_auto_two_passes_rejects_impossible_intermediate_before_sampling():
    node, calls, args = _node()
    args = list(args)
    args[3] = {"samples": torch.empty(1, 16, 124, 126)}
    args[5] = 0.99  # Rounds the planner to (124, 124); only one grid increment fits.
    with pytest.raises(ValueError, match="distinct intermediate"):
        node.sample(*args, regeneration_mode="trajectory_auto_native", stage_planning="auto_two_passes")
    assert not calls


def test_highres_step_budget_reaches_runtime_and_rejects_invalid_values():
    node, calls, args = _node()
    node.sample(*args, steps=20, regeneration_mode="trajectory_auto_native")
    assert calls[-1]["highres_min_step_fraction"] == 0.25
    assert calls[-1]["steps"] == 20
    node.sample(*args, steps=20, regeneration_mode="trajectory_auto_native",
                highres_min_step_fraction=0.0)
    assert calls[-1]["highres_min_step_fraction"] == 0.0
    for bad in (-0.01, 1.01, float("nan"), float("inf"), True, "0.25"):
        with pytest.raises(ValueError, match="highres_min_step_fraction"):
            node.sample(*args, highres_min_step_fraction=bad)


def _lattice_latent(seed, shape=(1, 16, 24, 28)):
    g = torch.Generator().manual_seed(seed)
    content = torch.randn(shape, generator=g)
    offsets = 0.2 * torch.randn(shape[:-2] + (2, 2), generator=g)
    offsets = offsets - offsets.mean(dim=(-2, -1), keepdim=True)
    lattice = offsets.repeat(*([1] * (len(shape) - 2)), shape[-2] // 2, shape[-1] // 2)
    return content, content + lattice


def test_patch_lattice_correction_is_off_by_default_and_returns_sampler_objects_untouched():
    node, calls, args = _node()
    _, corrupted = _lattice_latent(0)
    output = {"samples": corrupted.clone(), "batch_index": [3]}
    node.results.append(SimpleNamespace(output=output, lowres_planner="planner", denoised_output=output))
    out, planner, denoised = node.sample(*args)
    assert out is output and denoised is output and planner == "planner"
    assert torch.equal(out["samples"], corrupted)
    assert "patch_lattice_correction" not in calls[-1]  # sampling never sees the option
    out, _, _ = node.sample(*args, patch_lattice_correction="off")
    assert out is output and torch.equal(out["samples"], corrupted)


def test_patch_lattice_correction_removes_the_offset_from_both_final_latents_only():
    node, calls, args = _node()
    clean, corrupted = _lattice_latent(1)
    _, corrupted_denoised = _lattice_latent(2)
    output = {"samples": corrupted.clone(), "batch_index": [3]}
    denoised = {"samples": corrupted_denoised.clone()}
    planner = {"samples": corrupted.clone()}
    node.results.append(SimpleNamespace(output=output, lowres_planner=planner, denoised_output=denoised))
    out, planner_out, denoised_out = node.sample(*args, patch_lattice_correction="final_latent")
    # Inputs from the sampler are not mutated; metadata is carried over.
    assert torch.equal(output["samples"], corrupted) and torch.equal(denoised["samples"], corrupted_denoised)
    assert out is not output and out["batch_index"] == [3]
    assert planner_out is planner and torch.equal(planner_out["samples"], corrupted)
    for result in (out, denoised_out):
        assert krea2_flow.patch_lattice_modes(result["samples"]).abs().max() < 1e-6
    # The injected offset is recovered up to the content's own chance-level modes.
    assert (out["samples"] - krea2_flow.remove_patch_lattice(clean)).abs().max() < 1e-5
    assert sum("patch lattice correction" in line[0] for line in node.log_lines) == 2
    assert "patch_lattice_correction" not in calls[-1]

    # A shared output/denoised dictionary stays shared and is corrected once.
    node.log_lines.clear()
    node.results.append(SimpleNamespace(output=output, lowres_planner=planner, denoised_output=output))
    out, _, denoised_out = node.sample(*args, patch_lattice_correction="final_latent")
    assert denoised_out is out and len(node.log_lines) == 1


def test_patch_lattice_correction_rejects_unknown_values_before_sampling():
    node, calls, args = _node()
    for bad in ("on", "", None, True):
        with pytest.raises(ValueError, match="patch_lattice_correction must be one of off, final_latent"):
            node.sample(*args, patch_lattice_correction=bad)
    assert not calls


@pytest.mark.parametrize("kwargs, message", [
    (dict(cfg=2.0), "requires cfg 1.0"),
    (dict(nag_tau=0.5), "nag_tau"),
    (dict(nag_alpha=1.5), "nag_alpha"),
    (dict(nag_sigma_start=0.2, nag_sigma_end=0.3), "sigma window"),
    (dict(nag_sigma_start=0.004, nag_sigma_end=0.001, nag_stage_scope="planner_only"), "planner_only has no effect"),
    (dict(nag_stage_scope="refinement_only", regeneration_mode="planner_final_upscale_only"),
     "refinement_only has no effect"),
    (dict(nag_stage_scope="highres"), "nag_stage_scope"),
    (dict(nag_enabled=1), "nag_enabled must be a boolean"),
])
def test_invalid_nag_configuration_fails_before_sampling(kwargs, message):
    node, calls, args = _node()
    kwargs = {"nag_enabled": True, **kwargs}
    with pytest.raises(ValueError, match=message):
        node.sample(*args, **kwargs)
    assert calls == []


@pytest.mark.parametrize("kwargs", [dict(nag_enabled=False, nag_scale=9.0, cfg=3.0),
                                    dict(nag_enabled=True, nag_scale=0.0, cfg=3.0),
                                    dict(nag_enabled=True, nag_alpha=0.0)])
def test_disabled_or_identity_nag_keeps_the_existing_sampler_call(kwargs):
    node, calls, args = _node()
    node.sample(*args, **kwargs)
    reference, reference_calls, reference_args = _node()
    reference.sample(*reference_args, **{k: v for k, v in kwargs.items() if not k.startswith("nag_")})
    assert len(calls) == len(reference_calls) == 1
    assert calls[0].keys() == reference_calls[0].keys()


@pytest.mark.parametrize("kwargs", [
    # Refinement sigmas are determined during sampling (retiming, exact img2img
    # starts, spectral-progressive alignment): only the run can decide.
    dict(regeneration_mode="trajectory_auto_native", nag_stage_scope="refinement_only"),
    dict(regeneration_mode="trajectory_auto_native", nag_stage_scope="all"),
    dict(regeneration_mode="planner_final_img2img", img2img_start_sigma=0.62, nag_stage_scope="refinement_only"),
    dict(regeneration_mode="spectral_progressive", progressive_transition_sigmas="0.7",
         nag_stage_scope="refinement_only"),
    dict(nag_stage_scope="refinement_only"),
    dict(nag_stage_scope="all"),
])
def test_nag_window_outside_base_knots_is_not_rejected_for_refinement_scopes(kwargs, monkeypatch):
    node, calls, args = _node()
    checked = []
    monkeypatch.setattr(krea2_nag, "preflight", lambda *a, **k: checked.append(True))
    monkeypatch.setattr(krea2_nag, "describe_backend", lambda model: "stub")
    # The 12-step linear test schedule has knots at k/12; [0.6, 0.65] holds none.
    node.sample(*args, nag_enabled=True, nag_sigma_start=0.65, nag_sigma_end=0.6, **kwargs)
    assert checked and len(calls) == 1


@pytest.mark.parametrize("kwargs, message", [
    (dict(nag_stage_scope="planner_only", nag_sigma_start=0.65, nag_sigma_end=0.6), "planner_only has no effect"),
    (dict(regeneration_mode="trajectory_auto_native", nag_stage_scope="planner_only",
          nag_sigma_start=0.65, nag_sigma_end=0.6), "planner_only has no effect"),
    (dict(composition_lock_sigma=0.0, nag_stage_scope="refinement_only"),
     "fully locks every target step.*raise composition_lock_sigma"),
    # upscale_only denoises only the planner: a wider scope guides only the planner too.
    (dict(regeneration_mode="planner_final_upscale_only", nag_stage_scope="all",
          nag_sigma_start=0.65, nag_sigma_end=0.6), r"all has no effect \(the planner is its only active stage\)"),
])
def test_conclusively_ineffective_nag_is_rejected_before_sampling(kwargs, message):
    node, calls, args = _node()
    with pytest.raises(ValueError, match=message):
        node.sample(*args, nag_enabled=True, **kwargs)
    assert calls == []


def test_nag_example_workflow_uses_valid_node_inputs(monkeypatch):
    import json
    workflow = json.loads((ROOT / "workflows" / "krea2-nag.api.json").read_text())
    nodes = [n for n in workflow.values() if n["class_type"] == "Krea2TurboFlowAlignedRegenerate"]
    assert len(nodes) == 1
    inputs = nodes[0]["inputs"]
    node, calls, args = _node()
    schema = node.INPUT_TYPES()
    declared = {**schema["required"], **schema["optional"]}
    widgets = {k: v for k, v in inputs.items() if not isinstance(v, list)}
    assert set(widgets) <= set(declared)
    for name, value in widgets.items():
        spec = declared[name]
        if isinstance(spec[0], list):
            assert value in spec[0], name
        elif len(spec) > 1 and "min" in spec[1]:
            assert spec[1]["min"] <= value <= spec[1]["max"], name
    assert inputs["nag_enabled"] is True and inputs["cfg"] == 1.0
    monkeypatch.setattr(krea2_nag, "preflight", lambda *a, **k: None)
    monkeypatch.setattr(krea2_nag, "describe_backend", lambda model: "stub")
    model, positive, negative, latent = args[:4]
    widgets.pop("seed"); widgets.pop("planner_megapixels")
    widgets.pop("coarse_lock_strength"); widgets.pop("mid_lock_strength")
    node.sample(model, positive, negative, latent, inputs["seed"], inputs["planner_megapixels"],
                inputs["coarse_lock_strength"], inputs["mid_lock_strength"], **widgets)
    assert len(calls) == 1



def test_legacy_and_inherited_high_resolution_sampler_keep_the_single_sampler_call():
    legacy, legacy_calls, args = _node()
    legacy.sample(*args, sampler_name="sa_solver_pece")
    inherited, inherited_calls, args2 = _node()
    inherited.sample(*args2, sampler_name="sa_solver_pece", highres_sampler_name="same_as_planner")
    for calls in (legacy_calls, inherited_calls):
        assert len(calls) == 1
        assert "highres_sampler_name" not in calls[0] and "highres_sampler_options" not in calls[0]
        assert calls[0]["sampler_name"] == "sa_solver_pece"
    assert legacy_calls[0].keys() == inherited_calls[0].keys()


@pytest.mark.parametrize("planner, highres", [
    ("sa_solver_pece", "sa_solver"), ("sa_solver", "sa_solver_pece"), ("euler", "er_sde"),
    ("er_sde", "sa_solver"), ("sa_solver_pece", "euler"), ("dpmpp_2m", "dpmpp_2m"),
])
def test_explicit_high_resolution_sampler_gets_its_own_validated_options(planner, highres):
    node, calls, args = _node()
    node.sample(*args, sampler_name=planner, highres_sampler_name=highres)
    call = calls[0]
    assert call["sampler_name"] == planner and call["highres_sampler_name"] == highres
    family = lambda name: ("sa" if name.startswith("sa_solver") else "er" if name == "er_sde" else None)
    for name, options in ((planner, call["sampler_options"]), (highres, call["highres_sampler_options"])):
        if family(name) == "sa":
            assert options["predictor_order"] == 3 and options["corrector_order"] == 4
        elif family(name) == "er":
            assert options["max_stage"] == 3 and "noise_scaler" in options
        else:
            assert options is None
    # Same-family samplers receive the same validated widget values.
    if family(planner) == family(highres) and family(planner) is not None:
        assert call["sampler_options"] == call["highres_sampler_options"]


@pytest.mark.parametrize("planner, highres, forecasts, expected", [
    ("euler", "sa_solver", False, True),       # SA-only native scope covers an SA high-res pass
    ("sa_solver_pece", "euler", False, True),
    ("euler", "er_sde", False, False),
    ("sa_solver_pece", "sa_solver", True, False),
])
def test_sa_native_only_scope_covers_either_sampler(planner, highres, forecasts, expected):
    node, calls, args = _node()
    node.sample(*args, sampler_name=planner, highres_sampler_name=highres, sa_spectrum_forecasts=forecasts)
    assert node.native_only == [expected]


@pytest.mark.parametrize("value", ["sa_solver_pecee", "", None, 3, "same-as-planner"])
def test_invalid_high_resolution_sampler_is_rejected_before_sampling(value):
    node, calls, args = _node()
    with pytest.raises(ValueError, match="high-resolution sampler"):
        node.sample(*args, highres_sampler_name=value)
    assert calls == []


def test_legacy_and_inherited_final_sampler_keep_the_previous_call():
    legacy, legacy_calls, args = _node()
    legacy.sample(*args, sampler_name="sa_solver_pece", highres_sampler_name="sa_solver")
    inherited, inherited_calls, args2 = _node()
    inherited.sample(*args2, sampler_name="sa_solver_pece", highres_sampler_name="sa_solver",
                     final_sampler_name="same_as_highres")
    for calls in (legacy_calls, inherited_calls):
        assert len(calls) == 1
        assert "final_sampler_name" not in calls[0] and "final_sampler_options" not in calls[0]
        assert calls[0]["highres_sampler_name"] == "sa_solver"
    assert legacy_calls[0].keys() == inherited_calls[0].keys()


@pytest.mark.parametrize("highres, final", [
    ("same_as_planner", "sa_solver"), ("sa_solver_pece", "sa_solver"), ("sa_solver", "sa_solver_pece"),
    ("sa_solver", "sa_solver"), ("euler", "er_sde"), ("er_sde", "dpmpp_2m"),
])
def test_explicit_final_sampler_gets_its_own_validated_options(highres, final):
    node, calls, args = _node()
    node.sample(*args, sampler_name="sa_solver_pece", highres_sampler_name=highres, final_sampler_name=final)
    call = calls[0]
    assert call["final_sampler_name"] == final
    if highres == "same_as_planner":
        assert "highres_sampler_name" not in call
    else:
        assert call["highres_sampler_name"] == highres
    family = lambda name: ("sa" if name.startswith("sa_solver") else "er" if name == "er_sde" else None)
    options = call["final_sampler_options"]
    if family(final) == "sa":
        assert options["predictor_order"] == 3 and options["corrector_order"] == 4
        assert options == call["sampler_options"]
    elif family(final) == "er":
        assert options["max_stage"] == 3 and "noise_scaler" in options
    else:
        assert options is None


@pytest.mark.parametrize("planner, highres, final, forecasts, expected", [
    ("euler", "euler", "sa_solver", False, True),   # SA-only native scope covers an SA final pass
    ("euler", "dpmpp_2m", "er_sde", False, False),
    ("euler", "euler", "sa_solver_pece", True, False),
])
def test_sa_native_only_scope_covers_the_final_sampler(planner, highres, final, forecasts, expected):
    node, calls, args = _node()
    node.sample(*args, sampler_name=planner, highres_sampler_name=highres, final_sampler_name=final,
                sa_spectrum_forecasts=forecasts)
    assert node.native_only == [expected]


@pytest.mark.parametrize("value", ["sa_solver_pecee", "", None, 3, "same_as_planner", "same-as-highres"])
def test_invalid_final_sampler_is_rejected_before_sampling(value):
    node, calls, args = _node()
    with pytest.raises(ValueError, match="final sampler"):
        node.sample(*args, final_sampler_name=value)
    assert calls == []


def test_restart_stage_steps_is_forwarded_only_when_enabled():
    node, calls, args = _node()
    node.sample(*args, restart_stage_steps=0)
    assert "restart_stage_steps" not in calls[0]
    node, calls, args = _node()
    node.sample(*args, restart_stage_steps=3)
    assert calls[0]["restart_stage_steps"] == 3


@pytest.mark.parametrize("value", [-1, 65, 2.0, True, None])
def test_invalid_restart_stage_steps_is_rejected_before_sampling(value):
    node, calls, args = _node()
    with pytest.raises(ValueError, match="restart_stage_steps"):
        node.sample(*args, restart_stage_steps=value)
    assert calls == []


def test_stage_profiling_is_opt_in_and_forwarded_only_when_enabled():
    node, calls, args = _node()
    node.sample(*args)
    assert "stage_profiling" not in calls[0]
    node, calls, args = _node()
    node.sample(*args, stage_profiling=True)
    assert calls[0]["stage_profiling"] is True
    for value in (1, "true", None):
        node, calls, args = _node()
        with pytest.raises(ValueError, match="stage_profiling"):
            node.sample(*args, stage_profiling=value)
        assert calls == []


def _rejecting(family):
    def build(*args, **kwargs):
        raise ValueError(f"invalid {family} options")
    return build


def test_dormant_selections_do_not_build_solver_options():
    # Single refinement pass: the intermediate selection never runs.
    node, calls, args = _node()
    type(node).sample.__globals__["krea2_sa_solver_options"] = _rejecting("SA")
    node.sample(*args, sampler_name="euler", highres_sampler_name="sa_solver", final_sampler_name="euler",
                sa_spectrum_forecasts=False)
    call = calls[0]
    assert call["highres_sampler_name"] == "sa_solver" and call["highres_sampler_options"] is None
    assert call["final_sampler_name"] == "euler" and call["final_sampler_options"] is None
    assert node.native_only == [False]  # no SA pass runs
    # The same selection is validated when it runs: as the inherited final sampler ...
    node, calls, args = _node()
    type(node).sample.__globals__["krea2_sa_solver_options"] = _rejecting("SA")
    with pytest.raises(ValueError, match="invalid SA options"):
        node.sample(*args, sampler_name="euler", highres_sampler_name="sa_solver")
    assert calls == []
    # ... or as an intermediate stage.
    node, calls, args = _node(planned=(2.0,))
    type(node).sample.__globals__["krea2_sa_solver_options"] = _rejecting("SA")
    with pytest.raises(ValueError, match="invalid SA options"):
        node.sample(*args, sampler_name="euler", highres_sampler_name="sa_solver", final_sampler_name="euler",
                    max_stage_upscale=2.0)
    assert calls == []


def test_learned_upscale_only_builds_no_high_resolution_solver_options():
    node, calls, args = _node()
    globals_ = type(node).sample.__globals__
    globals_["krea2_er_sde_options"] = _rejecting("ER-SDE")
    globals_["krea2_sa_solver_options"] = _rejecting("SA")
    node.sample(*args, sampler_name="euler", highres_sampler_name="er_sde", final_sampler_name="sa_solver",
                regeneration_mode="planner_final_upscale_only")
    call = calls[0]
    assert call["highres_sampler_options"] is None and call["final_sampler_options"] is None
    # The planner sampler's options are always validated.
    node, calls, args = _node()
    type(node).sample.__globals__["krea2_er_sde_options"] = _rejecting("ER-SDE")
    with pytest.raises(ValueError, match="invalid ER-SDE options"):
        node.sample(*args, sampler_name="er_sde", regeneration_mode="planner_final_upscale_only")
    assert calls == []


def test_restart_noise_defaults_to_coupled_and_is_forwarded_only_when_independent():
    node, calls, args = _node()
    node.sample(*args)
    assert "restart_noise" not in calls[0]
    node, calls, args = _node()
    node.sample(*args, restart_noise="independent")
    assert calls[0]["restart_noise"] == "independent"
    for value in ("Independent", "", None, True):
        node, calls, args = _node()
        with pytest.raises(ValueError, match="restart_noise"):
            node.sample(*args, restart_noise=value)
        assert calls == []



def test_img2img_step_increment_is_opt_in():
    node, calls, args = _node()
    options = dict(regeneration_mode="planner_final_img2img", img2img_start_sigma=0.4,
                   stage_megapixels="2")
    node.sample(*args, **options)
    assert "img2img_step_increment" not in calls[-1]
    node.sample(*args, img2img_step_increment=1, **options)
    assert calls[-1]["img2img_step_increment"] == 1
    assert {k: v for k, v in calls[-1].items() if k != "img2img_step_increment"} == calls[-2]


@pytest.mark.parametrize("value", [-1, 65, 1.0, True, None])
def test_invalid_img2img_step_increment_is_rejected_before_sampling(value):
    node, calls, args = _node()
    with pytest.raises(ValueError, match="img2img_step_increment"):
        node.sample(*args, img2img_step_increment=value)
    assert not calls


def _asag_settings_node():
    # Production ASAG settings node and builder on the standalone runtime modules.
    source = ast.parse((ROOT / "asag_nodes.py").read_text())
    body = [n for n in source.body if (isinstance(n, ast.ClassDef) and n.name == "Krea2ASAGSettings")
            or (isinstance(n, ast.FunctionDef) and n.name == "build_settings")]
    assert len(body) == 2
    namespace = {"krea2_asag": krea2_nag.asag_config, "krea2_nag": krea2_nag, "ops": krea2_nag.ops,
                 "ASAG_TYPE": "KREA2_ASAG"}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(ROOT / "asag_nodes.py"), "exec"), namespace)
    return namespace["Krea2ASAGSettings"]()


def test_asag_example_workflow_uses_valid_node_inputs(monkeypatch):
    import json
    workflow = json.loads((ROOT / "workflows" / "krea2-asag.api.json").read_text())
    samplers = [n for n in workflow.values() if n["class_type"] == "Krea2TurboFlowAlignedRegenerate"]
    settings_nodes = {k: n for k, n in workflow.items() if n["class_type"] == "Krea2ASAGSettings"}
    assert len(samplers) == 1 and len(settings_nodes) == 1
    inputs = samplers[0]["inputs"]
    (settings_id, settings_node), = settings_nodes.items()
    assert inputs["asag"] == [settings_id, 0]
    assert inputs["nag_enabled"] is False and inputs["cfg"] == 1.0

    asag_node = _asag_settings_node()
    asag_schema = asag_node.INPUT_TYPES()
    asag_declared = {**asag_schema["required"], **asag_schema.get("optional", {})}
    asag_inputs = settings_node["inputs"]
    assert set(asag_inputs) == set(asag_schema["required"])
    for name, value in asag_inputs.items():
        spec = asag_declared[name]
        if isinstance(spec[0], list):
            assert value in spec[0], name
        elif len(spec) > 1 and "min" in spec[1]:
            assert spec[1]["min"] <= value <= spec[1]["max"], name
    settings, = asag_node.build(**asag_inputs)
    assert settings.asag is not None and settings.asag.preset == "direct_semantic"
    assert settings.stage_scope == "planner_only"

    node, calls, args = _node()
    schema = node.INPUT_TYPES()
    declared = {**schema["required"], **schema["optional"]}
    widgets = {k: v for k, v in inputs.items() if not isinstance(v, list)}
    assert set(widgets) <= set(declared)
    for name, value in widgets.items():
        spec = declared[name]
        if isinstance(spec[0], list):
            assert value in spec[0], name
        elif len(spec) > 1 and "min" in spec[1]:
            assert spec[1]["min"] <= value <= spec[1]["max"], name
    monkeypatch.setattr(krea2_nag, "preflight", lambda *a, **k: None)
    # The stub model has no Krea 2 blocks; every scoped stage is active.
    monkeypatch.setattr(krea2_nag, "active_stages", lambda model, settings, stages=None:
                        krea2_nag.scoped_stages(settings, stages))
    monkeypatch.setattr(krea2_nag, "describe_backend", lambda model: "stub")
    scoped = []
    type(node).sample.__globals__["krea2_nag_scope"] = lambda value: (scoped.append(value), nullcontext(None))[1]
    model, positive, negative, latent = args[:4]
    for name in ("seed", "planner_megapixels", "coarse_lock_strength", "mid_lock_strength"):
        widgets.pop(name)
    node.sample(model, positive, negative, latent, inputs["seed"], inputs["planner_megapixels"],
                inputs["coarse_lock_strength"], inputs["mid_lock_strength"], asag=settings, **widgets)
    assert len(calls) == 1
    assert scoped == [settings]


@pytest.mark.parametrize("scope, mode", [("planner_only", None), ("all", "planner_final_upscale_only")])
@pytest.mark.parametrize("schedule, rejected", [("linear_rise", True), ("smooth_rise", True),
                                                ("linear_decay", False), ("constant", False)])
def test_planner_only_window_whose_only_planner_sigma_has_zero_ramp_weight_is_rejected(
        schedule, rejected, scope, mode, monkeypatch):
    # The 12-step linear test schedule has knots at k/12; [0.55, 7/12] holds only 7/12, the window's
    # high-noise edge, where a *_rise schedule has weight 0 (a native evaluation).
    settings = krea2_nag.NAGSettings(
        sigma_start=7.0 / 12.0, sigma_end=0.55, stage_scope=scope,
        asag=krea2_nag.asag_config.ASAGConfig(sigma_schedule=schedule))
    assert settings.contains(7.0 / 12.0) and not settings.contains(0.5)
    assert (settings.schedule_weight(7.0 / 12.0) == 0.0) == rejected
    monkeypatch.setattr(krea2_nag, "preflight", lambda *a, **k: ("planner",))
    monkeypatch.setattr(krea2_nag, "active_stages", lambda model, settings, stages=None:
                        krea2_nag.scoped_stages(settings, stages))
    monkeypatch.setattr(krea2_nag, "describe_backend", lambda model: "stub")
    node, calls, args = _node()
    monkeypatch.setitem(type(node).sample.__globals__, "krea2_nag_scope", lambda value: nullcontext(None))
    extra = {} if mode is None else {"regeneration_mode": mode}
    if rejected:
        with pytest.raises(ValueError, match=f"weight 0.*{scope} has no effect"):
            node.sample(*args, asag=settings, **extra)
        assert calls == []
    else:
        node.sample(*args, asag=settings, **extra)
        assert len(calls) == 1


@pytest.mark.parametrize("scope, mode, stages, expected", [
    ("intermediate_only", "planner_final_img2img", "2", ("intermediate",)),
    ("planner_and_intermediate", "planner_final_img2img", "2", ("planner", "intermediate")),
    ("final_only", "planner_final_img2img", "2", ("final",)),
    ("final_only", "trajectory", "", ("final",)),
    ("planner_and_intermediate", "trajectory", "", ("planner",)),
    ("intermediate_only", "planner_final_native_refine", "", ("intermediate",)),
    ("intermediate_only", "trajectory", "", None),
    ("final_only", "planner_final_native_refine", "", None),
    ("intermediate_only", "planner_final_upscale_only", "2", None),
    ("final_only", "planner_final_upscale_only", "", None),
])
def test_resolution_role_preflight(scope, mode, stages, expected, monkeypatch):
    node, calls, args = _node()
    seen = []
    def preflight(*a, **k):
        seen.append(k["stages"])
    monkeypatch.setattr(krea2_nag, "preflight", preflight)
    monkeypatch.setattr(krea2_nag, "describe_backend", lambda model: "stub")
    kwargs = dict(nag_enabled=True, nag_stage_scope=scope, regeneration_mode=mode,
                  stage_megapixels=stages, max_stage_upscale=0.0, composition_lock_sigma=0.7,
                  img2img_start_sigma=0.6)
    if mode == "planner_final_native_refine":
        kwargs["latent_upscale_method"] = "sesqui_wan21"
    if expected is None:
        with pytest.raises(ValueError, match="no matching diffusion stage"):
            node.sample(*args, **kwargs)
        assert not calls and not seen
    else:
        node.sample(*args, **kwargs)
        assert len(calls) == 1 and seen == [expected]


def test_first_stage_source_is_forwarded_only_when_not_the_trajectory():
    node, calls, args = _node()
    node.sample(*args)
    assert "first_stage_source" not in calls[0] and "first_stage_blend" not in calls[0]
    node, calls, args = _node()
    node.sample(*args, first_stage_source="completed_planner_independent_noise", first_stage_blend=0.5)
    assert calls[0]["first_stage_source"] == "completed_planner_independent_noise"
    assert calls[0]["first_stage_blend"] == 0.5


def test_first_stage_controls_are_forwarded_only_when_not_default():
    node, calls, args = _node()
    node.sample(*args)
    assert not {"first_stage_steps", "first_stage_upscale", "first_stage_start_sigma"} & set(calls[0])
    node, calls, args = _node()
    node.sample(*args, first_stage_source="completed_planner_independent_noise", first_stage_steps=4,
                first_stage_upscale="configured", first_stage_start_sigma=0.4)
    assert calls[0]["first_stage_steps"] == 4
    assert calls[0]["first_stage_upscale"] == "configured"
    assert calls[0]["first_stage_start_sigma"] == 0.4


@pytest.mark.parametrize("kwargs, message", [
    ({"first_stage_steps": -1}, "first_stage_steps"),
    ({"first_stage_steps": 65}, "first_stage_steps"),
    ({"first_stage_steps": True}, "first_stage_steps"),
    ({"first_stage_upscale": "learned"}, "first_stage_upscale"),
    ({"first_stage_start_sigma": 1.0}, "first_stage_start_sigma"),
    ({"first_stage_start_sigma": float("nan")}, "first_stage_start_sigma"),
])
def test_first_stage_controls_reject_invalid_widget_values(kwargs, message):
    node, calls, args = _node()
    with pytest.raises(ValueError, match=message):
        node.sample(*args, **kwargs)
    assert not calls


def _first_stage_helpers(**extra_env):
    import logging
    import time
    source = ast.parse((ROOT / "slrd_runtime.py").read_text())
    nodes = [n for n in source.body
             if (isinstance(n, ast.FunctionDef)
                 and n.name in ("validate_first_stage_controls", "_completed_planner_first_source"))
             or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in ("FIRST_STAGE_SOURCES",
                                                                              "FIRST_STAGE_UPSCALES")
                                                   for t in n.targets))]
    assert len(nodes) == 4
    env = {"math": math, "torch": torch, "time": time, "Optional": object,
           "_LOGGER": logging.getLogger("test_first_stage"), **extra_env}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(ROOT / "slrd_runtime.py"), "exec"), env)
    return env


_VALID_FIRST_STAGE = dict(source="completed_planner_independent_noise", blend=1.0, steps=4,
                          upscale="configured", start_sigma=0.3, euler=True, band_locks=False,
                          compare_first_handoff=False)


@pytest.mark.parametrize("changes, message", [
    ({"steps": 65}, "first_stage_steps"),
    ({"steps": 1.0}, "first_stage_steps"),
    ({"upscale": "bicubic"}, "first_stage_upscale"),
    ({"start_sigma": 1.0}, "first_stage_start_sigma"),
    ({"start_sigma": -0.1}, "first_stage_start_sigma"),
    ({"euler": False, "blend": 0.5}, "Euler"),
    ({"band_locks": True}, "coarse_lock_strength"),
    ({"compare_first_handoff": True}, "compare_first_handoff"),
    ({"source": "trajectory"}, "completed-planner"),
    ({"blend": 0.5}, "first_stage_blend=1"),
    ({"steps": 0}, "first_stage_steps > 0"),
    ({"source": "trajectory", "start_sigma": 0.0, "euler": False}, "first_stage_steps=4 needs the Euler"),
])
def test_first_stage_controls_reject_unsupported_combinations(changes, message):
    validate = _first_stage_helpers()["validate_first_stage_controls"]
    validate(**_VALID_FIRST_STAGE)
    with pytest.raises(ValueError, match=message):
        validate(**dict(_VALID_FIRST_STAGE, **changes))


def test_first_stage_controls_defaults_accept_every_sampler_and_lock():
    validate = _first_stage_helpers()["validate_first_stage_controls"]
    validate(source="trajectory", blend=1.0, steps=0, upscale="interpolate", start_sigma=0.0, euler=False,
             band_locks=True, compare_first_handoff=True)


class _AffineLatent:
    """Channelwise-affine latent transform, as for the Wan 2.1 latent format."""
    def process_latent_in(self, x):
        return (x - 0.25) * 2.0

    def process_latent_out(self, x):
        return x / 2.0 + 0.25


def _completed_source(env, method, blend, planner, trajectory_out, hw):
    model = SimpleNamespace(model=_AffineLatent())
    trajectory_clean = model.model.process_latent_in(trajectory_out.float())
    return env["_completed_planner_first_source"](
        trajectory_out, trajectory_clean, planner, hw, blend, model, torch.float16, 0.26,
        "completed_planner_independent_noise", method=method, stage_samples=torch.zeros(1, 4, *hw))


@pytest.mark.parametrize("blend", [0.0, 0.5, 1.0])
def test_completed_planner_learned_enlargement_runs_once_and_never_when_unused(blend):
    calls = []

    def enlarge(model, source, hw, stage_samples, method, *, dtype=None):
        calls.append((method, tuple(hw), dtype))
        return torch.nn.functional.interpolate(source.float(), size=hw, mode="nearest") + 1.0

    def resize(x, hw):
        return torch.nn.functional.interpolate(x, size=hw, mode="bilinear", align_corners=False)

    env = _first_stage_helpers(_enlarge_stage_source=enlarge, resize_4d_tensor=resize)
    g = torch.Generator().manual_seed(3)
    planner = torch.randn(1, 4, 6, 7, generator=g)
    trajectory_out = torch.randn(1, 4, 12, 14, generator=g).half()
    out = _completed_source(env, "sesqui_wan21", blend, planner, trajectory_out, (12, 14))
    assert calls == ([] if blend == 0.0 else [("sesqui_wan21", (12, 14), torch.float32)])
    expected_learned = torch.nn.functional.interpolate(planner, size=(12, 14), mode="nearest") + 1.0
    assert out.dtype == torch.float16 and out.shape == trajectory_out.shape
    if blend == 0.0:
        assert out is trajectory_out
    elif blend == 1.0:
        assert torch.equal(out, expected_learned.half())  # the enlargement itself, no transform round trip
    else:
        model = _AffineLatent()
        mixed = torch.lerp(model.process_latent_in(trajectory_out.float()),
                           model.process_latent_in(expected_learned), 0.5)
        assert torch.equal(out, model.process_latent_out(mixed).half())


def test_completed_planner_interpolate_source_is_the_bilinear_blend():
    def enlarge(*a, **k):
        raise AssertionError("interpolate must not dispatch to the configured enlargement")

    def resize(x, hw):
        return torch.nn.functional.interpolate(x, size=hw, mode="bilinear", align_corners=False)

    env = _first_stage_helpers(_enlarge_stage_source=enlarge, resize_4d_tensor=resize)
    g = torch.Generator().manual_seed(4)
    planner = torch.randn(1, 4, 6, 7, generator=g)
    trajectory_out = torch.randn(1, 4, 12, 14, generator=g)
    model = _AffineLatent()
    for blend in (0.0, 0.3, 1.0):
        out = _completed_source(env, "interpolate", blend, planner, trajectory_out, (12, 14))
        if blend == 1.0:
            # The full transfer is already output-space; the native guider
            # applies its input transform after the empty-latent guard.
            expected = resize(planner.float(), (12, 14)).half()
        else:
            clean = torch.lerp(model.process_latent_in(trajectory_out.float()),
                               model.process_latent_in(resize(planner.float(), (12, 14))), blend)
            expected = model.process_latent_out(clean).half()
        assert torch.equal(out, expected)


class _NativeGuardAffineLatent:
    """Affine transform with a nonzero round-trip residual at exact zero."""
    def process_latent_in(self, x):
        return (x - 0.1) / 3.0

    def process_latent_out(self, x):
        return x * 3.0 + 0.1


def test_completed_planner_full_transfer_preserves_native_empty_latent_guard():
    def resize(x, hw):
        return torch.nn.functional.interpolate(x, size=hw, mode="bilinear", align_corners=False)

    env = _first_stage_helpers(_enlarge_stage_source=None, resize_4d_tensor=resize)
    helper = env["_completed_planner_first_source"]
    model = SimpleNamespace(model=_NativeGuardAffineLatent())
    hw = (4, 6)
    stage_samples = torch.zeros(1, 4, *hw)

    def native_input(source):
        # CFGGuider.inner_sample skips process_latent_in for an exact zero.
        source = source.float()
        return (model.model.process_latent_in(source)
                if torch.count_nonzero(source) > 0 else source)

    for planner in (torch.zeros(1, 4, 2, 3), torch.randn(1, 4, 2, 3, generator=torch.Generator().manual_seed(19))):
        out = helper(None, None, planner, hw, 1.0, model, torch.float32, 0.26,
                     "completed_planner_independent_noise", method="interpolate",
                     stage_samples=stage_samples)
        expected = resize(planner.float(), hw)
        assert torch.equal(out, expected)
        assert torch.equal(native_input(out), native_input(expected))


class _FlowSampling:
    """Shifted flow sampling (CONST stand-in): sigma(t) = s t / (1 + (s - 1) t)."""
    shift = 1.15
    sigma_min = 0.00031575115281157196

    def percent_to_sigma(self, percent):
        t = 1.0 - percent
        return self.shift * t / (1.0 + (self.shift - 1.0) * t)


def _restart_stage_sigmas():
    source = ast.parse((ROOT / "slrd_runtime.py").read_text())
    nodes = [n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == "restart_stage_sigmas"]
    env = {"torch": torch, "_model_sampling_obj": lambda model: model,
           "comfy": SimpleNamespace(model_sampling=SimpleNamespace(CONST=_FlowSampling))}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(ROOT / "slrd_runtime.py"), "exec"), env)
    return env["restart_stage_sigmas"]


@pytest.mark.parametrize("start, steps", [
    (0.259758, 1), (0.259758, 2), (0.259758, 4), (0.346275, 3), (0.9, 12),
    (_FlowSampling.sigma_min, 1),  # one interval exactly at the minimum
])
def test_restart_stage_sigmas_keeps_valid_grids(start, steps):
    grid = _restart_stage_sigmas()(_FlowSampling(), start, steps)
    knots = grid.tolist()
    assert len(knots) == steps + 1 and knots[-1] == 0.0
    assert knots[0] == torch.tensor(start, dtype=torch.float32).item()
    assert all(a > b for a, b in zip(knots, knots[1:]))
    # Uniform in flow time: invert the stand-in's shift.
    s = _FlowSampling.shift
    times = [k / (s - (s - 1.0) * k) for k in knots]
    assert [times[0] * (1 - i / steps) for i in range(steps + 1)] == pytest.approx(times, abs=1e-6)


@pytest.mark.parametrize("start, steps, dtype", [
    (0.0002, 1, torch.float32),   # one interval starting below the model minimum
    (1e-5, 1, torch.float32),
    (0.0005, 2, torch.float32),   # the second knot falls below the minimum
    (0.001, 64, torch.float32),
    (1e-8, 1, torch.float16),     # the start knot rounds to zero in the stage dtype
])
def test_restart_stage_sigmas_rejects_knots_below_the_model_minimum(start, steps, dtype):
    with pytest.raises(ValueError, match="below the model's minimum sigma"):
        _restart_stage_sigmas()(_FlowSampling(), start, steps, dtype=dtype)


def test_restart_stage_sigmas_rejects_collapsed_knots():
    with pytest.raises(ValueError, match="knots collapse|minimum sigma"):
        _restart_stage_sigmas()(_FlowSampling(), 0.01, 64, dtype=torch.float16)


class _CountingLatent(_AffineLatent):
    def __init__(self):
        self.calls = 0

    def process_latent_in(self, x):
        self.calls += 1
        return super().process_latent_in(x)


@pytest.mark.parametrize("method", ["interpolate", "sesqui_wan21"])
def test_full_transfer_without_comparison_matches_and_skips_trajectory_work(method):
    def enlarge(model, source, hw, stage_samples, method_, *, dtype=None):
        return torch.nn.functional.interpolate(source.float(), size=hw, mode="nearest") + 1.0

    def resize(x, hw):
        return torch.nn.functional.interpolate(x, size=hw, mode="bilinear", align_corners=False)

    env = _first_stage_helpers(_enlarge_stage_source=enlarge, resize_4d_tensor=resize)
    helper = env["_completed_planner_first_source"]
    g = torch.Generator().manual_seed(5)
    planner = torch.randn(1, 4, 6, 7, generator=g)
    trajectory_out = torch.randn(1, 4, 12, 14, generator=g)
    stage_samples = torch.zeros(1, 4, 12, 14)
    compared_model = SimpleNamespace(model=_CountingLatent())
    compared = helper(trajectory_out, compared_model.model.process_latent_in(trajectory_out), planner, (12, 14),
                      1.0, compared_model, torch.float16, 0.26, "completed_planner_independent_noise",
                      method=method, stage_samples=stage_samples)
    skipped_model = SimpleNamespace(model=_CountingLatent())
    skipped = helper(None, None, planner, (12, 14), 1.0, skipped_model, torch.float16, 0.26,
                     "completed_planner_independent_noise", method=method, stage_samples=stage_samples)
    assert torch.equal(compared, skipped)
    # Both methods return the enlarged output-space source without a transform pass.
    assert skipped_model.model.calls == 0
    with pytest.raises(ValueError, match="partial first-stage blend"):
        helper(None, None, planner, (12, 14), 0.5, skipped_model, torch.float16, 0.26,
               "completed_planner_independent_noise", method=method, stage_samples=stage_samples)
