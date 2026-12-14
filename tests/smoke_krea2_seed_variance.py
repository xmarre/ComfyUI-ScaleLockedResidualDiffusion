"""Seed variance with semantic and matched-counterfactual verification (real ComfyUI CPU)."""
import argparse
from dataclasses import replace
from pathlib import Path
import sys

from smoke_krea2_nag import setup
from smoke_krea2_semantic import FakeKrea2Clip, _token_defaults


def checks(torch, model, package, name):
    import comfy.samplers
    sem = sys.modules[name + ".krea2_semantic"]
    nag = sys.modules[name + ".krea2_nag"]
    nodes = package.NODE_CLASS_MAPPINGS
    inner = model.get_model_object("diffusion_model")
    clip = FakeKrea2Clip(torch, inner.txtlayers * inner.txtdim)
    clip.package = name
    encode = nodes["Krea2SemanticTextEncode"]()
    variance = nodes["Krea2SemanticSeedVariance"]()
    token = nodes["Krea2TokenGuidance"]()
    asag = nodes["Krea2ASAGSettings"]()
    cond, reference, _ = encode.encode(clip, "photo of a red car in soft light", "subject: red car",
                                       True, True, "all", "remove", "", counterfactual_groups="subject")
    source = cond[0][0].clone()
    meta = sem.metadata_of(cond)
    options = dict(randomize_percent=50, auto_strength_factor=1, strength=20,
                   noise_insert="noise on beginning steps", steps_switchover_percent=25,
                   seed=123, mask_starts_at="beginning", mask_percent=0,
                   log_to_console=False, noise_distribution="uniform", granularity="values")

    def apply(**kwargs):
        return variance.apply(cond, **dict(options, **kwargs), matched_counterfactual=reference)

    def rejected(call, error):
        try:
            call()
        except error:
            return
        raise AssertionError("invalid conditioning accepted")

    state = torch.get_rng_state().clone()
    positive, _, matched = apply()
    assert torch.equal(state, torch.get_rng_state())
    assert torch.equal(cond[0][0], source)
    assert sem.metadata_of(cond) == meta
    derived = sem.metadata_of(positive)
    assert replace(derived, fingerprints=meta.fingerprints) == meta
    assert len(derived.fingerprints) == 2
    sem.verify_conditioning(positive, derived)
    rejected(lambda: sem.verify_conditioning(positive, meta), sem.SemanticUnsupported)
    assert torch.equal(positive[1][0], source) and not torch.equal(positive[0][0], source)
    assert positive[0][1]["end_percent"] == positive[1][1]["start_percent"] == .25
    assert torch.equal(apply()[0][0][0], positive[0][0])
    assert not torch.equal(apply(seed=124)[0][0][0], positive[0][0])
    assert apply(noise_insert="disabled")[0] is cond
    assert apply(auto_strength_factor=0, strength=0)[0] is cond
    assert apply(noise_insert="noise on ending steps")[0][0][0] is cond[0][0]
    assert len(apply(noise_insert="noise on all steps")[0]) == 1
    assert torch.equal(matched[0][0], reference[0][0])
    p = sem.counterfactual_provenance(matched[0][1])
    sem.verify_counterfactual_source(p, [t for t, _ in positive])
    sem.verify_counterfactual(matched[0][0], p)
    rejected(lambda: sem.verify_counterfactual_source(sem.counterfactual_provenance(reference[0][1]),
             [t for t, _ in positive]), sem.SemanticUnsupported)
    rejected(lambda: variance.apply([[source + 1, cond[0][1]]], **options), sem.SemanticUnsupported)
    rejected(lambda: variance.apply(cond, **options, matched_counterfactual=
             [[reference[0][0] + 1, reference[0][1]]]), sem.SemanticUnsupported)
    rejected(lambda: variance.apply(positive, **options), ValueError)
    rejected(lambda: sem.verify_conditioning([[positive[0][0].roll(1, 1), positive[0][1]]], derived),
             sem.SemanticUnsupported)

    # Protected and null rows, whole-token selection, bf16 and maximum seed.
    emb = torch.arange(8 * 32, dtype=torch.float32).reshape(1, 8, 32).to(torch.bfloat16)
    emb[:, 3] = 0
    emb[:, -1] = 0
    perturb, _, _ = variance.apply([[emb, {}]], **dict(options, seed=(1 << 64) - 1,
        randomize_percent=100, noise_distribution="gaussian", granularity="tokens", mask_percent=30,
        noise_insert="noise on all steps"))
    assert perturb[0][0].dtype == emb.dtype
    assert torch.equal(perturb[0][0][:, [0, 1, 3, 7]], emb[:, [0, 1, 3, 7]])
    assert not torch.equal(perturb[0][0][:, 2], emb[:, 2])
    assert torch.equal(state, torch.get_rng_state())

    def build(positive, ref):
        defaults = {k: v[1]["default"] for k, v in asag.INPUT_TYPES()["required"].items()}
        settings = asag.build(**dict(defaults, preset="advanced", strength=1.0,
                            reference_mode="provided_conditioning", execution="partitioned",
                            stage_scope="all"), reference_conditioning=ref)[0]
        return token.apply(positive, **dict(_token_defaults(package), gain=2.0,
                            mode="selective_log_odds", execution="partitioned",
                            stage_scope="all"), asag=settings)[0]

    settings = build(positive, matched)
    original_settings = build(cond, reference)
    nag.preflight(model, settings, None, positive, stages=("planner", "intermediate", "final"))
    rejected(lambda: nag.preflight(model, original_settings, None, positive), nag.Krea2NAGUnsupported)
    # Test the actual core interval selector with both derived fingerprints.
    # A one-step run at either side of the transition must equal the corresponding
    # unconditional-in-time entry, with exactly the same guider, seed and guidance.
    negative = [[torch.zeros_like(source), {}]]
    sampling = model.get_model_object("model_sampling")
    patched = nodes["Krea2ASAGApply"]().apply(model, settings)[0]
    latent = torch.zeros(1, 16, 1, 8, 8)
    noise = torch.randn(latent.shape, generator=torch.Generator().manual_seed(7))

    def native(pos, percent):
        guider = comfy.samplers.CFGGuider(patched)
        guider.set_conds(pos, negative)
        guider.set_cfg(1.0)
        sigma = float(sampling.percent_to_sigma(percent))
        with torch.inference_mode():
            return guider.sample(noise.clone(), latent.clone(), comfy.samplers.sampler_object("euler"),
                                 torch.tensor([sigma, 0.0]), seed=7)

    for index, percent in ((0, .1), (1, .6)):
        tensor, entry = positive[index]
        forced = [[tensor, {k: v for k, v in entry.items() if k not in ("start_percent", "end_percent")}]]
        got = native(positive, percent)
        expected = native(forced, percent)
        torch.testing.assert_close(got, expected)
        assert torch.isfinite(got).all()

    # Real SLRD stage setup, installation and guider execution, not only preflight.
    def slrd(pos, guidance):
        with torch.inference_mode():
            return nodes["Krea2TurboFlowAlignedRegenerate"]().sample(
                model, pos, negative, {"samples": torch.zeros(1, 4, 24, 28)}, 42, .01, 0.0, 0.0,
                steps=6, regeneration_mode="trajectory_auto", stage_planning="auto_two_passes",
                composition_lock_sigma=.4, latent_upscale_method="interpolate", asag=guidance)[0]["samples"]

    clean = slrd(cond, original_settings)
    diverse = slrd(positive, settings)
    assert torch.isfinite(diverse).all() and diverse.shape == clean.shape
    assert not torch.equal(diverse, clean)
    print("semantic seed variance: provenance, RNG, interval selection and SLRD sampling passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy-root", type=Path, required=True)
    parser.add_argument("--spectrum-root", type=Path)
    args = parser.parse_args()
    torch, comfy, base, model, package, name, spectrum = setup(args)
    checks(torch, model, package, name)
