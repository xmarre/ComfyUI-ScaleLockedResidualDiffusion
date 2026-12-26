"""Unit tests for optional stage-aware planner sizing (slrd_core + node guards)."""
import math
import sys
from pathlib import Path
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import slrd_core
from test_krea2_controls import _node


@pytest.mark.parametrize("w,h,pmp,max_u,max_inc,exp_applied,exp_hw_px,exp_stages", [
    # Real user workflows (from 27-workflow audit)
    (4096, 4096, 3.5, 4.0, 0.20, True, (2048, 2048), 1),   # HDR_25LoRAs: 1872^2 -> 2048^2 (+19.7%, uniform {4:1.0})
    (3552, 5328, 2.0, 3.0, 0.20, True, (1200, 1792), 2),
    (4352, 4352, 2.0, 3.0, 0.20, True, (1472, 1472), 2),
    (3744, 5616, 2.0, 3.0, 0.20, True, (1248, 1888), 2),
    (4576, 4576, 2.0, 3.0, 0.20, True, (1536, 1536), 2),   # ReDiverse_FT_AB: +19.0%, 3 -> 2 stg
    # Near-threshold square / portrait / landscape (decimal vs binary 1.0 MP cliff)
    (2048, 2048, 1.0, 4.0, 0.20, True, (1024, 1024), 1),   # 992^2 (2 stg) -> 1024^2 (1 stg)
    (2496, 1664, 1.0, 4.0, 0.20, True, (1248, 832), 1),    # 1216x816 -> 1248x832
    (1664, 2496, 1.0, 4.0, 0.20, True, (832, 1248), 1),    # 816x1216 -> 832x1248
    (2496, 1664, 1.3, 3.0, 0.20, True, (1456, 976), 1),    # 1408x928 (2 stg) -> 1456x976 (1 stg)
    (4096, 4096, 1.0, 4.0, 0.20, True, (1024, 1024), 2),   # 992^2 (3 stg) -> 1024^2 (2 stg)
    # Needs > +50% area -> stays unchanged within +20%
    (4800, 4800, 4.0, 3.0, 0.20, False, (2000, 2000), 2),
    (5616, 3744, 1.3, 3.0, 0.20, False, (1408, 928), 3),
    # Ultrawide near threshold
    (3840, 1600, 1.5, 4.0, 0.20, True, (1920, 800), 1),
])
def test_stage_aware_planner_geometry_and_roundtrip(w, h, pmp, max_u, max_inc, exp_applied, exp_hw_px, exp_stages):
    dummy = torch.zeros(1, 16, h // 8, w // 8)
    base_hw = slrd_core.latent_target_hw_from_megapixels(dummy, pmp)
    plan = slrd_core.plan_stage_aware_planner_hw(dummy, base_hw, (h // 8, w // 8), max_u, max_inc)
    assert plan.applied is exp_applied, plan
    assert (plan.selected_hw[1] * 8, plan.selected_hw[0] * 8) == exp_hw_px, plan
    assert plan.selected_stages == exp_stages, plan
    assert slrd_core.latent_target_hw_from_megapixels(dummy, plan.selected_megapixels) == plan.selected_hw
    if exp_applied:
        assert 0.0 < plan.area_increase_fraction <= max_inc + 1e-9
        assert plan.selected_stages < plan.original_stages
        path = (plan.selected_hw, *plan.selected_stage_hw, (h // 8, w // 8))
        for src, dst in zip(path, path[1:]):
            assert math.prod(dst) <= max_u * math.prod(src) + 1e-9
        assert (h * w) / (plan.selected_hw[0] * plan.selected_hw[1] * 64.0) <= (max_u ** plan.selected_stages) + 1e-9
    else:
        assert plan.selected_hw == plan.original_hw
    assert slrd_core.plan_stage_aware_planner_hw(dummy, base_hw, (h // 8, w // 8), max_u, max_inc) == plan


def test_stage_aware_planner_blocks_single_stage_when_intermediate_controls_active():
    dummy = torch.zeros(1, 16, 4096 // 8, 4096 // 8)
    base_hw = slrd_core.latent_target_hw_from_megapixels(dummy, 3.5)
    plan = slrd_core.plan_stage_aware_planner_hw(dummy, base_hw, (512, 512), 4.0, 0.20, allow_single_stage=False)
    assert not plan.applied and plan.reason == "blocked_by_explicit_stage_controls"
    assert plan.selected_hw == base_hw and plan.selected_stages == 2

    d4352 = torch.zeros(1, 16, 4352 // 8, 4352 // 8)
    b4352 = slrd_core.latent_target_hw_from_megapixels(d4352, 2.0)
    p4352 = slrd_core.plan_stage_aware_planner_hw(d4352, b4352, (4352 // 8, 4352 // 8), 3.0, 0.20, allow_single_stage=False)
    assert p4352.applied and p4352.selected_stages == 2


def test_patch_group_uniformity():
    assert slrd_core.patch_group_uniformity((256, 256), (512, 512)) == 1.0
    assert slrd_core.patch_group_uniformity((128, 128), (256, 256)) == 1.0
    u_nonunif = slrd_core.patch_group_uniformity((234, 234), (346, 346))
    assert 0.3 < u_nonunif < 0.6


def _real_node():
    node, calls, args = _node()
    node.sample.__globals__["plan_stage_megapixels"] = slrd_core.plan_stage_megapixels
    return node, calls, args


def test_node_stage_aware_planner_default_off_and_explicit_guards():
    node, calls, args = _real_node()
    model, pos, neg, _lat, seed, _pmp, c_lock, m_lock = args
    lat4k = {"samples": torch.zeros(1, 16, 512, 512)}
    node.sample(model, pos, neg, lat4k, seed, 3.5, c_lock, m_lock, steps=12, composition_lock_sigma=0.6, max_stage_upscale=4.0)
    assert calls[0]["target_megapixels"] == 3.5 and len(calls[0]["stage_hw"]) == 1

    node, calls, args = _real_node()
    model, pos, neg, _lat, seed, _pmp, c_lock, m_lock = args
    node.sample(model, pos, neg, lat4k, seed, 3.5, c_lock, m_lock, steps=12, composition_lock_sigma=0.6,
                max_stage_upscale=4.0, stage_aware_planner="min_area_drop_stage", stage_aware_max_area_increase=0.20)
    assert math.isclose(calls[0]["target_megapixels"], 2048 * 2048 / 1_000_000.0, rel_tol=1e-9)
    assert calls[0]["stage_hw"] == ()

    node, calls, args = _real_node()
    model, pos, neg, _lat, seed, _pmp, c_lock, m_lock = args
    node.sample(model, pos, neg, lat4k, seed, 3.5, c_lock, m_lock, steps=12, composition_lock_sigma=0.6,
                max_stage_upscale=4.0, first_stage_steps=4,
                stage_aware_planner="min_area_drop_stage", stage_aware_max_area_increase=0.20)
    assert calls[0]["target_megapixels"] == 3.5 and len(calls[0]["stage_hw"]) == 1

    node, calls, args = _real_node()
    model, pos, neg, _lat, seed, _pmp, c_lock, m_lock = args
    lat4352 = {"samples": torch.zeros(1, 16, 4352 // 8, 4352 // 8)}
    node.sample(model, pos, neg, lat4352, seed, 2.0, c_lock, m_lock, steps=12, composition_lock_sigma=0.4,
                max_stage_upscale=3.0, first_stage_steps=4, restart_stage_steps=2,
                stage_aware_planner="min_area_drop_stage", stage_aware_max_area_increase=0.20)
    assert len(calls[0]["stage_hw"]) == 1
    assert math.isclose(calls[0]["target_megapixels"], 1472 * 1472 / 1_000_000.0, rel_tol=1e-9)

    node, calls, args = _real_node()
    model, pos, neg, _lat, seed, _pmp, c_lock, m_lock = args
    node.sample(model, pos, neg, lat4k, seed, 3.5, c_lock, m_lock, steps=12, composition_lock_sigma=0.6,
                max_stage_upscale=4.0, stage_megapixels="8",
                stage_aware_planner="min_area_drop_stage", stage_aware_max_area_increase=0.20)
    assert calls[0]["target_megapixels"] == 3.5 and len(calls[0]["stage_hw"]) == 1

    with pytest.raises(ValueError, match="stage_aware_planner"):
        node.sample(model, pos, neg, lat4k, seed, 3.5, c_lock, m_lock, stage_aware_planner="bogus")
    with pytest.raises(ValueError, match="stage_aware_max_area_increase"):
        node.sample(model, pos, neg, lat4k, seed, 3.5, c_lock, m_lock, stage_aware_max_area_increase=1.5)
