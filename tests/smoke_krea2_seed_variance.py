"""Seed variance with semantic and matched-counterfactual verification (real ComfyUI CPU)."""
import argparse
from contextlib import contextmanager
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
    shared = positive[0][1]["end_percent"]
    assert shared == positive[1][1]["start_percent"] and 0 < .25 - shared < 1e-4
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


_OPTIONS = dict(randomize_percent=50, auto_strength_factor=1, strength=20, noise_insert="noise on beginning steps",
                steps_switchover_percent=25, seed=123, mask_starts_at="beginning", mask_percent=0,
                log_to_console=False, noise_distribution="uniform", granularity="values")
_BEGINNING, _ENDING = "noise on beginning steps", "noise on ending steps"


def _timed(positive, percent):
    """The same two entries with their common end moved to ``percent``."""
    (first, a), (second, b) = positive
    return [[first, dict(a, end_percent=percent)], [second, dict(b, start_percent=percent)]]


def _native_owners(torch, sampling, positive, sigmas):
    """Entries that ComfyUI's own interval test selects for every sigma."""
    import comfy.samplers
    conds = [dict(options, model_conds={}, uuid=index) for index, (_, options) in enumerate(positive)]
    comfy.samplers.calculate_start_end_timesteps(type("Model", (), {"model_sampling": sampling})(), conds)
    x = torch.zeros(1, 1, 1, 1)
    return [tuple(c["uuid"] for c in conds if comfy.samplers.get_area_and_mult(c, x, sigma[None]) is not None)
            for sigma in sigmas]


def schedule_checks(torch, model, package):
    """Exactly one entry owns every sigma, and a knot at the split belongs to the second one."""
    import comfy.samplers
    sampling = model.get_model_object("model_sampling")
    node = package.NODE_CLASS_MAPPINGS["Krea2SemanticSeedVariance"]()
    emb = torch.randn(1, 4, 32, generator=torch.Generator().manual_seed(5))
    overlaps = 0
    for mode in (_BEGINNING, _ENDING):
        for percent in (1, 5, 10, 20, 25, 30, 35, 50, 65, 75, 90, 99):
            positive, _, _ = node.apply([[emb, {}]], **dict(_OPTIONS, noise_insert=mode,
                                                         steps_switchover_percent=percent))
            assert torch.equal(positive[1 if mode == _BEGINNING else 0][0], emb)
            for steps in range(6, 21):
                sigmas = comfy.samplers.calculate_sigmas(sampling, "simple", steps)[:-1]
                got = _native_owners(torch, sampling, positive, sigmas)
                assert got == [(int(100 * k >= percent * steps),) for k in range(steps)], (mode, percent, steps, got)
                # Control: intervals that meet at the split itself share the knot.
                overlaps += sum(len(o) == 2 for o in _native_owners(
                    torch, sampling, _timed(positive, percent / 100), sigmas))
    assert overlaps > 0
    # A high shift flattens the sigma curve, so the common end comes closest to the knot in FP32.
    import comfy.model_sampling
    shifted = type("Shifted", (comfy.model_sampling.ModelSamplingFlux, comfy.model_sampling.CONST), {})()
    for shift in (.5, 3.15, 4.1, 5.0):
        shifted.set_parameters(shift=shift)
        for percent in (5, 10, 15, 25, 50):
            positive, _, _ = node.apply([[emb, {}]], **dict(_OPTIONS, steps_switchover_percent=percent))
            for steps in range(6, 21):
                got = _native_owners(torch, shifted, positive,
                                     comfy.samplers.calculate_sigmas(shifted, "simple", steps)[:-1])
                assert got == [(int(100 * k >= percent * steps),) for k in range(steps)], (shift, percent, steps, got)
    # Other schedulers, and the arithmetic and geometric midpoints that multi-evaluation solvers use.
    positive, _, _ = node.apply([[emb, {}]], **_OPTIONS)
    for scheduler in comfy.samplers.SCHEDULER_NAMES:
        for steps in range(6, 21):
            sigmas = comfy.samplers.calculate_sigmas(sampling, scheduler, steps)[:-1]
            sigmas = torch.cat((sigmas, (sigmas[1:] + sigmas[:-1]) / 2, (sigmas[1:] * sigmas[:-1]).sqrt()))
            assert all(len(o) == 1 for o in _native_owners(torch, sampling, positive, sigmas)), (scheduler, steps)
    # Every FP32 sigma around the common end is covered: a gap would remove the conditioning.
    end = torch.tensor([sampling.percent_to_sigma(positive[0][1]["end_percent"])], dtype=torch.float32)
    near = (end.view(torch.int32) + torch.arange(-8, 9, dtype=torch.int32)).view(torch.float32)
    owners = _native_owners(torch, sampling, positive, near)
    assert all(owners) and sum(len(o) == 2 for o in owners) == 1
    # Documented limits: a fractional split can put the common end on a knot, and half-precision sigmas
    # can round onto it. Both entries are then active, but no sigma is left without conditioning.
    fractional, _, _ = node.apply([[emb, {}]], **dict(_OPTIONS, steps_switchover_percent=25.002))
    sigmas = comfy.samplers.calculate_sigmas(sampling, "simple", 8)[:-1]
    assert _native_owners(torch, sampling, fractional, sigmas) == [(0,), (0,), (0, 1)] + [(1,)] * 5
    for dtype in (torch.float64, torch.float16, torch.bfloat16):
        for steps in range(6, 21):
            sigmas = comfy.samplers.calculate_sigmas(sampling, "simple", steps)[:-1].to(dtype)
            assert all(_native_owners(torch, sampling, positive, sigmas)), (dtype, steps)
    print("semantic seed variance: interval ownership passed")


def _identity(torch, named, tensor):
    """Name of the encoding whose values ``tensor`` holds; anything else is an error."""
    found = [name for name, reference in named.items() if torch.equal(tensor, reference)]
    assert len(found) == 1, found
    return found[0]


@contextmanager
def _dispatch(torch, named, inner, log, evaluated):
    """Record which encodings are selected and which ones the transformer evaluates.

    ``log`` gets ``(sigma, names of the active entries of each cond group)`` for every native
    conditioning dispatch. ``evaluated`` gets the name of every context row that reaches the
    transformer; ``inner=None`` skips it, because Spectrum does not forecast a hooked transformer.
    Names come from the tensor values, not from the interval options.
    """
    import comfy.samplers
    original = comfy.samplers._calc_cond_batch

    def spy(model, conds, x, timestep, options):
        groups = tuple(tuple(_identity(torch, named, c["cross_attn"]) for c in group
                             if comfy.samplers.get_area_and_mult(c, x, timestep) is not None)
                       for group in conds if group is not None)
        if groups:
            log.append((float(timestep[0]), groups))
        return original(model, conds, x, timestep, options)

    def forward(module, args, kwargs):
        context = kwargs["context"] if "context" in kwargs else args[2]
        evaluated.extend(_identity(torch, named, row[None]) for row in context)

    comfy.samplers._calc_cond_batch = spy
    handle = None if inner is None else inner.register_forward_pre_hook(forward, with_kwargs=True)
    try:
        yield
    finally:
        if handle is not None:
            handle.remove()
        comfy.samplers._calc_cond_batch = original


def _assert_switch(log, order, boundary, where):
    """One entry per evaluation: ``order[0]`` above the ``boundary`` sigma, ``order[1]`` from there on."""
    assert {name for _, ((name, *_),) in log} == set(order), (where, log)
    for sigma, groups in log:
        assert groups == ((order[0] if sigma > boundary else order[1],),), (where, sigma, groups)


def solver_checks(torch, model, package):
    """Real guider runs: evaluation counts, solver state, stochastic parity and multistage sampling."""
    import comfy.samplers
    nodes = package.NODE_CLASS_MAPPINGS
    node = nodes["Krea2SemanticSeedVariance"]()
    inner, sampling = model.get_model_object("diffusion_model"), model.get_model_object("model_sampling")
    emb = torch.randn(1, 6, inner.txtlayers * inner.txtdim, generator=torch.Generator().manual_seed(5))
    negative = [[torch.zeros_like(emb), {}]]
    latent = torch.zeros(1, 16, 1, 8, 8)
    noise = torch.randn(latent.shape, generator=torch.Generator().manual_seed(7))

    def names(pos):
        (noisy, _), = [entry for entry in pos if entry[1].get("SVH_tag") == "noisy"]
        return {"noisy": noisy, "clean": emb, "negative": negative[0][0]}

    def run(pos, solver, steps):
        log, evaluated = [], []
        guider = comfy.samplers.CFGGuider(model)
        guider.set_conds(pos, negative)
        guider.set_cfg(1.0)
        torch.manual_seed(3)
        with torch.inference_mode(), _dispatch(torch, names(pos), inner, log, evaluated):
            out = guider.sample(noise.clone(), latent.clone(), comfy.samplers.sampler_object(solver),
                                comfy.samplers.calculate_sigmas(sampling, "simple", steps), seed=7)
        assert torch.isfinite(out).all()
        return out, log, evaluated, torch.get_rng_state()

    # Between the last knot before the split and the split itself.
    boundary = sampling.percent_to_sigma(.249)
    for mode in (_BEGINNING, _ENDING):
        positive, _, _ = node.apply([[emb, {}]], **dict(_OPTIONS, noise_insert=mode))
        closed = _timed(positive, .25)
        order = ("noisy", "clean") if mode == _BEGINNING else ("clean", "noisy")
        for solver in ("euler", "heun", "dpm_2", "dpmpp_2m", "dpmpp_2s_ancestral", "dpmpp_sde",
                       "er_sde", "sa_solver", "sa_solver_pece", "uni_pc"):
            # Eight steps put a knot on the split. Oracle: the same entries, meeting between two knots.
            out, log, evaluated, rng = run(positive, solver, 8)
            want, reference, expected, want_rng = run(_timed(positive, .249), solver, 8)
            _assert_switch(log, order, boundary, (mode, solver))
            # The transformer evaluated the selected encoding, once per dispatch.
            assert evaluated == [group[0] for _, (group,) in log], (mode, solver, evaluated)
            assert log == reference and evaluated == expected, (mode, solver)
            assert torch.equal(out, want) and torch.equal(rng, want_rng), (mode, solver)
            # Control: meeting at the split evaluates and averages both entries there.
            old, old_log, old_evaluated, _ = run(closed, solver, 8)
            double = [group for _, (group,) in old_log if len(group) != 1]
            assert double and all(sorted(group) == ["clean", "noisy"] for group in double), (mode, solver, old_log)
            assert len(old_evaluated) == len(old_log) + len(double) and not torch.equal(old, out), (mode, solver)
            # No knot on the split: bit-identical to intervals that meet at the split.
            for steps in (6, 7, 9, 10):
                a, b = run(positive, solver, steps), run(closed, solver, steps)
                assert torch.equal(a[0], b[0]) and a[1:3] == b[1:3] and torch.equal(a[3], b[3]), (mode, solver, steps)

    # All Scale-Locked stages, with the stochastic planner and refinement solvers.
    positive, _, _ = node.apply([[emb, {}]], **_OPTIONS)

    def staged(pos, solver):
        log, evaluated = [], []
        with torch.inference_mode(), _dispatch(torch, names(pos), inner, log, evaluated):
            out = nodes["Krea2TurboFlowAlignedRegenerate"]().sample(
                model, pos, negative, {"samples": torch.zeros(1, 4, 24, 28)}, 42, .01, 0.0, 0.0, steps=8,
                sampler_name=solver, regeneration_mode="trajectory_auto", stage_planning="auto_two_passes",
                composition_lock_sigma=.6, latent_upscale_method="interpolate")[0]["samples"]
        return out, log, evaluated

    for solver in ("euler", "er_sde", "sa_solver_pece"):
        out, log, evaluated = staged(positive, solver)
        want, reference, expected = staged(_timed(positive, .249), solver)
        assert torch.equal(out, want) and log == reference and evaluated == expected, solver
        _assert_switch(log, ("noisy", "clean"), boundary, solver)
        assert evaluated == [group[0] for _, (group,) in log], (solver, evaluated)
        # Control: one extra forward for each evaluation at the split; PECE predicts and corrects there.
        closed = staged(_timed(positive, .25), solver)[2]
        assert len(closed) == len(evaluated) + (2 if solver == "sa_solver_pece" else 1), solver
    print("semantic seed variance: solver and multistage evaluation counts passed")


def forecast_checks(torch, model, package, spectrum):
    """Spectrum forecasting across the switch: qualified, exclusive and independent of the shared end."""
    import comfy.samplers
    node = package.NODE_CLASS_MAPPINGS["Krea2SemanticSeedVariance"]()
    inner, sampling = model.get_model_object("diffusion_model"), model.get_model_object("model_sampling")
    emb = torch.randn(1, 6, inner.txtlayers * inner.txtdim, generator=torch.Generator().manual_seed(5))
    positive, _, _ = node.apply([[emb, {}]], **_OPTIONS)
    latent = torch.zeros(1, 16, 1, 8, 8)
    noise = torch.randn(latent.shape, generator=torch.Generator().manual_seed(7))
    patched = spectrum.apply().apply(model)[0]
    named = {"noisy": positive[0][0], "clean": emb, "negative": torch.zeros_like(emb)}
    boundary = sampling.percent_to_sigma(.249)

    def run(pos, solver, steps):
        reports, log = [], []
        guider = comfy.samplers.CFGGuider(patched)
        guider.set_conds(pos, [[torch.zeros_like(emb), {}]])
        guider.set_cfg(1.0)
        token = spectrum.reports.set(reports)
        torch.manual_seed(3)
        try:
            with torch.inference_mode(), _dispatch(torch, named, None, log, []):
                out = guider.sample(noise.clone(), latent.clone(), comfy.samplers.sampler_object(solver),
                                    comfy.samplers.calculate_sigmas(sampling, "simple", steps), seed=7)
        finally:
            spectrum.reports.reset(token)
        assert torch.isfinite(out).all() and len(reports) == 1
        return out, log, reports[0]

    for solver in ("euler", "er_sde", "sa_solver", "sa_solver_pece"):
        for steps in (8, 12, 16):
            out, log, report = run(positive, solver, steps)
            want, reference, expected = run(_timed(positive, .249), solver, steps)
            assert torch.equal(out, want) and log == reference and report == expected, (solver, steps)
            _assert_switch(log, ("noisy", "clean"), boundary, (solver, steps))
            if solver.startswith("sa_"):
                # Spectrum refuses timed conditioning with the SA solvers; the pair must stay recognizable.
                assert report["forecast"] == 0 and "timestep-ranged" in report["fallback"], report
            else:
                assert report["fallback"] is None and (report["forecast"] > 0) == (steps > 8), (solver, steps, report)
    print("semantic seed variance: Spectrum forecasting across the switch passed")


def protection_checks(torch, model, package, name):
    """Opt-in clean rows for semantic groups; the default is the unprotected result."""
    sem = sys.modules[name + ".krea2_semantic"]
    nodes = package.NODE_CLASS_MAPPINGS
    inner = model.get_model_object("diffusion_model")
    clip = FakeKrea2Clip(torch, inner.txtlayers * inner.txtdim)
    clip.package = name
    cond, reference, _ = nodes["Krea2SemanticTextEncode"]().encode(
        clip, "photo of a red car in soft light", "subject: red car\nlight: soft light",
        True, True, "all", "remove", "", counterfactual_groups="subject")
    source, meta = cond[0][0], sem.metadata_of(cond)
    node = nodes["Krea2SemanticSeedVariance"]()

    def apply(**kwargs):
        return node.apply(cond, **dict(_OPTIONS, **kwargs), matched_counterfactual=reference)

    plain, message, _ = apply()
    assert torch.equal(apply(protected_groups=" ")[0][0][0], plain[0][0]) and "protected" not in message
    schema = node.INPUT_TYPES()
    assert schema["optional"]["protected_groups"][1]["default"] == "" and list(schema["optional"])[-1] == "protected_groups"
    everything = sorted({row for g in meta.groups for row in g.rows})
    for value, rows in (("subject", list(meta.group("subject").rows)), ("subject, light", everything), ("*", everything)):
        for granularity in ("values", "tokens"):
            free = apply(granularity=granularity)[0][0][0]
            positive, message, matched = apply(protected_groups=value, granularity=granularity)
            keep = torch.zeros(source.shape[1], dtype=torch.bool)
            keep[rows] = True
            assert torch.equal(positive[0][0][:, keep], source[:, keep])
            assert torch.equal(positive[0][0][:, ~keep], free[:, ~keep]) and not torch.equal(positive[0][0], source)
            assert f"protected_semantic_rows={len(rows)}" in message
            derived = sem.metadata_of(positive)
            sem.verify_conditioning(positive, derived)
            assert replace(derived, fingerprints=meta.fingerprints) == meta
            sem.verify_counterfactual_source(sem.counterfactual_provenance(matched[0][1]), [t for t, _ in positive])

    def rejected(call, error):
        try:
            call()
        except error:
            return
        raise AssertionError("invalid protection accepted")

    rejected(lambda: apply(protected_groups="missing"), sem.SemanticUnsupported)
    rejected(lambda: node.apply([[source, {}]], **_OPTIONS, protected_groups="*"), ValueError)
    # Edited rows under valid-looking metadata are rejected before any row is trusted.
    rejected(lambda: node.apply([[source + 1, cond[0][1]]], **_OPTIONS, protected_groups="*"), sem.SemanticUnsupported)

    # Overlapping groups, Gaussian noise on the ending steps and two conditioning rows per batch.
    overlap, _, _ = nodes["Krea2SemanticTextEncode"]().encode(
        clip, "photo of a red car in soft light", "subject: red car\ncolor: red", True, True, "all", "remove", "")
    meta = sem.metadata_of(overlap)
    subject, color = (set(meta.group(group).rows) for group in ("subject", "color"))
    assert color and color < subject
    # attach() is the package's own way to issue provenance for a tensor it produced.
    batch = torch.cat((overlap[0][0], overlap[0][0].flip(-1)))
    pair, meta = sem.attach([[batch, overlap[0][1]]], meta)
    settings = dict(_OPTIONS, noise_insert=_ENDING, noise_distribution="gaussian")
    state = torch.get_rng_state()
    free = node.apply(pair, **settings)[0]
    for value, rows in (("color", color), ("subject", subject), ("color, subject", subject), ("*", subject)):
        positive, message, _ = node.apply(pair, **settings, protected_groups=value)
        clean, noisy = positive[0][0], positive[1][0]
        assert "SVH_tag" not in positive[0][1] and positive[1][1]["SVH_tag"] == "noisy"
        keep = torch.zeros(batch.shape[1], dtype=torch.bool)
        keep[sorted(rows)] = True
        assert torch.equal(clean, batch) and torch.equal(noisy[:, keep], batch[:, keep]), value
        assert f"protected_semantic_rows={len(rows)}" in message, (value, message)
        # The unprotected rows follow the two documented streams, seed and seed + 1.
        real = batch.abs().amax((0, 2)) >= 1e-6
        std = batch[:, :int(real.nonzero()[-1]) + 1].std().item()
        draw = torch.randn(batch.shape, generator=torch.Generator().manual_seed(123)) * (std / 3 ** .5)
        pick = torch.bernoulli(torch.full(batch.shape, .5), generator=torch.Generator().manual_seed(124)).bool()
        expected = torch.where(pick & (real & ~keep).view(1, -1, 1), batch + draw, batch)
        assert torch.equal(noisy, expected) and torch.equal(noisy[:, ~keep], free[1][0][:, ~keep]), value
        change = noisy - batch
        assert change[0].any() and change[1].any() and not torch.equal(change[0], change[1])
        derived = sem.metadata_of(positive)
        sem.verify_conditioning(positive, derived)
        assert replace(derived, fingerprints=meta.fingerprints) == meta
        assert set(derived.fingerprints) == {sem.fingerprint(clean), sem.fingerprint(noisy)}
    assert torch.equal(torch.get_rng_state(), state)

    # Every row that could receive noise is protected: the original conditioning returns, with the reason.
    whole = replace(meta.group("subject"), name="whole", rows=tuple(range(meta.rows)))
    covered, _ = sem.attach(pair, replace(meta, groups=meta.groups + (whole,)))
    for mode in (_BEGINNING, _ENDING, "noise on all steps"):
        positive, message, matched = node.apply(covered, **dict(settings, noise_insert=mode), protected_groups="whole")
        assert positive is covered and matched is None and "no row outside protected_groups" in message, message
    # Other empty results keep their message, and a disabled node ignores the setting.
    assert node.apply(covered, **dict(settings, strength=0, auto_strength_factor=0),
                      protected_groups="missing")[1] == "Disabled; conditioning unchanged."
    tiny = dict(settings, auto_strength_factor=0, strength=1e-30)
    assert node.apply(covered, **tiny)[1] == "No effective tensor change; conditioning unchanged."
    assert "no row outside" not in node.apply(covered, **tiny, protected_groups="color")[1]
    print("semantic seed variance: opt-in group protection passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy-root", type=Path, required=True)
    parser.add_argument("--spectrum-root", type=Path)
    args = parser.parse_args()
    torch, comfy, base, model, package, name, spectrum = setup(args)
    checks(torch, model, package, name)
    schedule_checks(torch, model, package)
    solver_checks(torch, model, package)
    if spectrum is not None:
        forecast_checks(torch, model, package, spectrum)
    protection_checks(torch, model, package, name)
