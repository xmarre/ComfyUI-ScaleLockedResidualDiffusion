"""Generate matched ComfyUI API graphs without submitting jobs or modifying the input."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", type=Path, default=Path(__file__).resolve().parents[1] /
                        "workflows/krea2-basic.api.json")
    parser.add_argument("--production", action="store_true")
    parser.add_argument("--seed", type=int, default=421844967928815)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    graph = json.loads(args.api.read_text(encoding="utf-8"))
    sampler, = [v["inputs"] for v in graph.values() if v["class_type"] == "Krea2TurboFlowAlignedRegenerate"]
    latent = graph[str(sampler["latent_image"][0])]
    if latent["class_type"] not in ("EmptySD3LatentImage", "EmptyLatentImage"):
        parser.error("Connect a single empty image latent directly to the sampler")
    saves = [v["inputs"] for v in graph.values() if v["class_type"] == "SaveImage"]
    if not saves or isinstance(sampler["seed"], list):
        parser.error("Use a literal sampler seed and a SaveImage output")
    side, planner = (3968, 1152) if args.production else (1024, 512)
    latent["inputs"].update(width=side, height=side, batch_size=1)
    sampler.update(seed=args.seed, steps=14, scheduler="simple", sampler_name="er_sde",
                   final_sampler_name="er_sde", er_sde_solver_type="ER-SDE", er_sde_eta=1., er_sde_s_noise=1.,
                   planner_megapixels=round(planner**2 / 1e6, 2), stage_megapixels="", max_stage_upscale=4.,
                   composition_lock_sigma=.60, coarse_lock_strength=0., mid_lock_strength=0.,
                   regeneration_mode="trajectory_auto_native", stage_planning="auto_two_passes",
                   first_stage_blend=1., first_stage_steps=0, first_stage_start_sigma=0.,
                   restart_noise="independent", restart_stage_steps=0, stage_profiling=True,
                   handoff_diagnostics="log")
    args.out.mkdir(parents=True, exist_ok=False)
    for label, solver, order in (("euler", "euler", 1), ("replay", "er_sde", 1),
                                 ("fresh", "er_sde", 1), ("order3", "er_sde", 3),
                                 ("pece", "sa_solver_pece", 1)):
        source = "trajectory" if label == "replay" else "completed_planner_independent_noise"
        sampler.update(highres_sampler_name=solver, er_sde_max_stage=order, first_stage_source=source)
        for i, save in enumerate(saves):
            save["filename_prefix"] = f"first_stage/{side}_{args.seed}_{label}_{i}"
        (args.out / f"{label}.api.json").write_text(json.dumps(graph, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
