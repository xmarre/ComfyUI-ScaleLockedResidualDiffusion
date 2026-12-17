"""Check the shipped comparisons and actual latent sizes without evaluating a large model."""
import argparse
import copy
import json
from pathlib import Path
import sys
from unittest.mock import patch

import smoke_krea2_nag as harness

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import first_stage_matrix as matrix  # noqa: E402

SAMPLER = "Krea2TurboFlowAlignedRegenerate"


def compare(left, right, field, values):
    a, b = copy.deepcopy(left), copy.deepcopy(right)
    assert tuple(matrix.inputs(g, SAMPLER).pop(field) for g in (a, b)) == values
    for g in (a, b):
        matrix.inputs(g, "SaveImage").pop("filename_prefix")
    assert a == b, field


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy-root", type=Path, required=True)
    parser.set_defaults(spectrum_root=None)
    torch, comfy, _, model, package, name, _ = harness.setup(parser.parse_args())
    node = package.NODE_CLASS_MAPPINGS[SAMPLER]()
    directory = ROOT / "workflows" / "first-stage"
    files = {f.relative_to(directory).as_posix(): json.loads(f.read_text(encoding="utf-8"))
             for f in directory.rglob("*.api.json")}
    assert files == dict(matrix.bundle()) and len(files) == 34
    prefixes = set()
    for path, graph in files.items():
        for item in graph.values():
            for value in item["inputs"].values():
                if isinstance(value, list):
                    assert value[0] in graph, (path, value)
        prefixes.add(matrix.inputs(graph, "SaveImage")["filename_prefix"])
        options = matrix.inputs(graph, SAMPLER)
        assert options["first_stage_steps"] == 0 and options["composition_lock_sigma"] == .60
        assert options["first_stage_upscale"] == ("configured" if path.endswith("/fresh_learned.api.json")
                                                  else "interpolate"), path
        if path.startswith("guided"):
            settings = matrix.inputs(graph, "Krea2ASAGSettings").copy()
            settings["reference_conditioning"] = [[torch.zeros(1, 3, 32), {}]]
            asag, = package.NODE_CLASS_MAPPINGS["Krea2ASAGSettings"]().build(**settings)
            override = matrix.inputs(graph, "Krea2ASAGStageOverride").copy()
            override["asag"] = asag
            result, = package.NODE_CLASS_MAPPINGS["Krea2ASAGStageOverride"]().apply(**override)
            nag = sys.modules[name + ".krea2_nag"]
            assert [nag.role_settings(result, role).asag.strength
                    for role in ("planner", "intermediate", "final")] == [2.1, 1., 1.]
    assert len(prefixes) == len(files)
    for folder in {p.split("/")[0] for p in files}:
        def case(label):
            return files[f"{folder}/{label}.api.json"]

        for order, replay, fresh in ((1, "replay", "fresh"), (3, "replay3", "order3")):
            compare(case(replay), case(fresh), "first_stage_source", ("trajectory", matrix.FRESH))
            assert matrix.inputs(case(fresh), SAMPLER)["er_sde_max_stage"] == order
        compare(case("isolated1"), case("isolated3"), "er_sde_max_stage", (1, 3))
        if folder.startswith("guided"):
            assert matrix.inputs(case("fresh"), SAMPLER)["latent_upscale_method"] != "interpolate"
            compare(case("fresh"), case("fresh_learned"), "first_stage_upscale", ("interpolate", "configured"))
        else:
            assert f"{folder}/fresh_learned.api.json" not in files
        fixed = matrix.inputs(case("isolated1"), SAMPLER)
        assert fixed["sampler_name"] == fixed["final_sampler_name"] == "euler"
        assert fixed["highres_sampler_name"] == "er_sde" and fixed["regeneration_mode"] == "trajectory"

    # Replace only the denoising call. The native node still selects the grids,
    # allocates the latents, constructs the forward noise and dispatches passes.
    def sample(self, noise, latent_image, sampler, sigmas, **kwargs):
        assert latent_image.shape == noise.shape
        sizes.append(tuple(d * 8 for d in noise.shape[-2:]))
        if len(sizes) == 1:
            for i in range(len(sigmas) - 1):
                kwargs["callback"](i, latent_image, noise, len(sigmas) - 1)
        return latent_image

    with torch.inference_mode(), patch.object(comfy.samplers.CFGGuider, "sample", sample):
        for side, expected in ((1024, (512, 720, 1024)), (3968, (1152, 2144, 3968))):
            for label in ("fresh", "isolated1"):
                graph = files[f"basic-{side}/{label}.api.json"]
                options = matrix.inputs(graph, SAMPLER).copy()
                latent = graph[options["latent_image"][0]]["inputs"]
                options.update(model=model, positive=[[torch.ones(1, 3, 32), {}]],
                               negative=[[torch.zeros(1, 3, 32), {}]], handoff_diagnostics="off",
                               latent_image={"samples": torch.zeros(1, 16, latent["height"]//8, latent["width"]//8)})
                sizes = []
                node.sample(**options)
                assert sizes == [(d, d) for d in expected], sizes
                print(label, sizes)

    # Run both order controls through the native tiny model. Only dimensions
    # and diagnostics change from the Basic graphs. Observe the actual passes.
    original = comfy.samplers.CFGGuider.sample

    def capture(self, noise, latent_image, sampler, sigmas, **kwargs):
        out = original(self, noise, latent_image, sampler, sigmas, **kwargs)
        passes.append((noise.clone(), latent_image.clone(), sigmas.clone(), out.clone()))
        return out

    pairs = {}
    with torch.inference_mode(), patch.object(comfy.samplers.CFGGuider, "sample", capture):
        for label in ("isolated1", "isolated3", "replay", "fresh", "replay3", "order3"):
            options = matrix.inputs(files[f"basic-1024/{label}.api.json"], SAMPLER).copy()
            options.update(model=model, positive=[[torch.ones(1, 3, 32), {}]],
                           negative=[[torch.zeros(1, 3, 32), {}]], handoff_diagnostics="off",
                           planner_megapixels=.01, latent_image={"samples": torch.zeros(1, 16, 24, 28)})
            if options["stage_planning"] == "manual":
                options["stage_megapixels"] = "0.02"
            passes = []
            node.sample(**options)
            assert len(passes) == 3
            pairs[label] = passes
    for a, b in (("isolated1", "isolated3"), ("replay", "fresh"), ("replay3", "order3")):
        assert torch.equal(pairs[a][0][-1], pairs[b][0][-1]), (a, b)
    low, high = pairs["isolated1"], pairs["isolated3"]
    assert all(torch.equal(x, y) for x, y in zip(low[1][:3], high[1][:3], strict=True))
    assert not torch.equal(low[1][-1], high[1][-1])
    assert torch.equal(low[2][0], high[2][0]) and torch.equal(low[2][2], high[2][2])


if __name__ == "__main__":
    main()
