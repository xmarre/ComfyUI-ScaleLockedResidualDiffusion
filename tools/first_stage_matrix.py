"""Generate ComfyUI API comparisons locally without submitting jobs."""
import argparse
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 421844967928815
FRESH = "completed_planner_independent_noise"
CASES = (
    # name, intermediate solver, ER order, first-stage source
    ("euler", "euler", 1, FRESH),
    ("replay", "er_sde", 1, "trajectory"),
    ("fresh", "er_sde", 1, FRESH),
    ("replay3", "er_sde", 3, "trajectory"),
    ("order3", "er_sde", 3, FRESH),
    ("pece", "sa_solver_pece", 1, FRESH),
    ("isolated1", "er_sde", 1, FRESH),
    ("isolated3", "er_sde", 3, FRESH),
)
# Guided profiles only: the same fresh arm with the configured enlargement.
LEARNED = ("fresh_learned", "er_sde", 1, FRESH)


def inputs(graph, name):
    node, = [v["inputs"] for v in graph.values() if v["class_type"] == name]
    return node


def reference(guided):
    variant = "advanced" if guided else "basic"
    graph = json.loads((ROOT / "workflows" / f"krea2-{variant}.api.json").read_text(encoding="utf-8"))
    # The comparison bundle uses fixed stage geometry and inherits the disabled planner defaults.
    sampler = inputs(graph, "Krea2TurboFlowAlignedRegenerate")
    for field, default in (("stage_aware_planner", "off"), ("stage_aware_max_area_increase", 0.2)):
        if sampler[field] == default:
            del sampler[field]
    # The guided reference may also expose optional semantic expansion widgets.
    # Preserve the fixed fixture only for the disabled, default configuration.
    if guided:
        encoder = inputs(graph, "Krea2SemanticTextEncode")
        defaults = dict(semantic_expand=False, semantic_seed=0, expand_pool_mode="fixed_8",
                        expand_reject_duplicates=False, expand_member_check=False)
        if all(encoder.get(key, value) == value for key, value in defaults.items()):
            for key in defaults:
                encoder.pop(key, None)
        inputs(graph, "Krea2ASAGSettings").update(strength=2.1, text_attention_gain=.75, fusion_policy="full")
        token = inputs(graph, "Krea2TokenGuidance")
        key = str(max(map(int, graph)) + 1)
        graph[key] = {"class_type": "Krea2ASAGStageOverride", "inputs": dict(
            asag=token["asag"], enabled=True, role="refinement", sigma_start=1., sigma_end=0.,
            strength_scale=-1., resolution_compensation=-1., sigma_window="inherit", strength=1.)}
        token["asag"] = [key, 0]
    return graph


def matrix(template, production, seed, prefix="first_stage"):
    side, middle, planner = (3968, 2144, 1152) if production else (1024, 720, 512)
    learned = inputs(template, "Krea2TurboFlowAlignedRegenerate").get("latent_upscale_method") != "interpolate"
    for label, solver, order, source in CASES + ((LEARNED,) if learned else ()):
        graph = copy.deepcopy(template)
        sampler = inputs(graph, "Krea2TurboFlowAlignedRegenerate")
        latent = graph[str(sampler["latent_image"][0])]
        if latent["class_type"] not in ("EmptySD3LatentImage", "EmptyLatentImage"):
            raise ValueError("Connect an empty image latent directly to the sampler")
        saves = [v["inputs"] for v in graph.values() if v["class_type"] == "SaveImage"]
        if not saves or isinstance(sampler["seed"], list):
            raise ValueError("Use a literal sampler seed and a SaveImage output")
        latent["inputs"].update(width=side, height=side, batch_size=1)
        sampler.update(seed=seed, steps=14, scheduler="simple", sampler_name="er_sde",
                       highres_sampler_name=solver, final_sampler_name="er_sde", er_sde_solver_type="ER-SDE",
                       er_sde_max_stage=order, er_sde_eta=1., er_sde_s_noise=1.,
                       planner_megapixels=round(planner**2 / 1e6, 2), stage_megapixels="", max_stage_upscale=4.,
                       composition_lock_sigma=.60, coarse_lock_strength=0., mid_lock_strength=0.,
                       regeneration_mode="trajectory_auto_native", stage_planning="auto_two_passes",
                       first_stage_source=source, first_stage_blend=1., first_stage_steps=0, first_stage_start_sigma=0.,
                       first_stage_upscale="configured" if label == "fresh_learned" else "interpolate",
                       restart_noise="independent", restart_stage_steps=0, stage_profiling=True,
                       handoff_diagnostics="log")
        if label.startswith("isolated"):
            # Only the intermediate sampler reads the shared ER order. Fix
            # the last grid too, so adaptive choices cannot change its budget.
            sampler.update(sampler_name="euler", final_sampler_name="euler", regeneration_mode="trajectory",
                           stage_planning="manual", stage_megapixels=str(middle**2 / 1e6))
        for i, save in enumerate(saves):
            save["filename_prefix"] = f"{prefix}/{side}_{seed}_{label}_{i}"
        yield f"{label}.api.json", graph


def bundle(seed=SEED):
    for production in (False, True):
        for guided in (False, True):
            folder = f"{'guided' if guided else 'basic'}-{'3968' if production else '1024'}"
            for filename, graph in matrix(reference(guided), production, seed, f"first_stage/{folder}"):
                yield f"{folder}/{filename}", graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", type=Path)
    parser.add_argument("--production", action="store_true")
    parser.add_argument("--bundle", action="store_true", help="Generate both reference profiles at both sizes")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.bundle:
        if args.api or args.production:
            parser.error("--bundle includes both reference graphs and both sizes")
        graphs = bundle(args.seed)
    else:
        graph = json.loads(args.api.read_text(encoding="utf-8")) if args.api else reference(False)
        graphs = matrix(graph, args.production, args.seed)
    files = list(graphs)
    args.out.mkdir(parents=True, exist_ok=False)
    for filename, graph in files:
        path = args.out / filename
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(graph, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
