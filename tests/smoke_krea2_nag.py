"""Krea 2 NAG with real ComfyUI and a tiny random native Krea 2 model (CPU).

Checks the transformer-level contract against an independent, straightforward
reference implementation, and the Scale-Locked sampler integration (stage
scope, sigma window, locked-step skipping, cleanup and optional Spectrum).
These are execution and numerical checks; they do not establish real-checkpoint
image quality, GPU backends or speed.
"""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys
import types


def setup(args):
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(args.comfy_root.resolve()))
    sys.argv = [sys.argv[0], "--cpu", "--use-pytorch-cross-attention", "--preview-method", "none"]
    import comfy.options
    comfy.options.enable_args_parsing()
    import torch
    import comfy.supported_models
    import comfy.model_patcher
    import comfy.model_base
    torch.set_num_threads(1)
    torch.manual_seed(91)
    config = comfy.supported_models.Krea2(dict(
        image_model="krea2", features=32, tdim=8, txtdim=16, heads=2, kvheads=1,
        multiplier=1, layers=3, patch=2, channels=16, txtlayers=2,
        txtheads=2, txtkvheads=1,
    ))
    config.set_inference_dtype(torch.float32, None)
    base = comfy.model_base.Krea2(config, device=torch.device("cpu"))
    with torch.no_grad():
        for param in base.diffusion_model.parameters():
            param.copy_(torch.randn_like(param) * .25)
    model = comfy.model_patcher.ModelPatcher(base, torch.device("cpu"), torch.device("cpu"))
    core_nodes = types.ModuleType("nodes")
    core_nodes.MAX_RESOLUTION = 16384
    sys.modules.setdefault("nodes", core_nodes)
    spec = importlib.util.spec_from_file_location("slrd_nag_smoke", root / "__init__.py",
                                                  submodule_search_locations=[str(root)])
    package = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)
    spectrum = None
    if args.spectrum_root:
        spectrum_dir = args.spectrum_root.resolve()
        name = str(spectrum_dir).replace(".", "_x_")
        sspec = importlib.util.spec_from_file_location(name, spectrum_dir / "__init__.py",
                                                       submodule_search_locations=[str(spectrum_dir)])
        spackage = importlib.util.module_from_spec(sspec)
        sys.modules[name] = spackage
        sspec.loader.exec_module(spackage)
        spectrum = types.SimpleNamespace(
            apply=sys.modules[name + ".comfyui_spectrum_krea2.nodes"].SpectrumApplyKrea2,
            reports=sys.modules[name + ".comfyui_spectrum_krea2.runtime"].REPORTS)
    return torch, comfy, base, model, package, spec.name, spectrum


def reference_forward(torch, inner, x, timesteps, positive, negative, phi, tau, alpha):
    """Two text streams and one image stream, written out block by block."""
    import torch.nn.functional as F
    from einops import rearrange
    from comfy.ldm.flux.layers import timestep_embedding
    from comfy.ldm.flux.math import apply_rope

    def nag(z_pos, z_neg):
        z_pos, z_neg = z_pos.double(), z_neg.double()
        guided = z_pos + phi * (z_pos - z_neg)
        eps = torch.finfo(torch.float32).eps
        ratio = (guided.abs().sum(-1, keepdim=True).clamp_min(eps)
                 / z_pos.abs().sum(-1, keepdim=True).clamp_min(eps))
        normalized = guided * torch.minimum(ratio, torch.full_like(ratio, tau)) / ratio
        return (alpha * normalized + (1 - alpha) * z_pos).float()

    def attention(attn, h, freqs):
        q = rearrange(attn.wq(h), "B L (H D) -> B H L D", H=attn.heads)
        k = rearrange(attn.wk(h), "B L (H D) -> B H L D", H=attn.kvheads)
        v = rearrange(attn.wv(h), "B L (H D) -> B H L D", H=attn.kvheads)
        gate = attn.gate(h)
        q, k = attn.qknorm(q, k)
        q, k = apply_rope(q, k, freqs)
        rep = attn.heads // attn.kvheads
        k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v)
        return rearrange(out, "B H L D -> B L (H D)"), gate

    img, imgpos, h, w = inner.process_img(x)
    tokens = img.shape[1]
    img = inner.first(img)
    t = inner.tmlp(timestep_embedding(timesteps, inner.tdim).unsqueeze(1).to(img.dtype))
    tvec = inner.tproj(t)
    pt = inner.txtmlp(inner.txtfusion(inner._unpack_context(positive), mask=None, transformer_options={}))
    nt = inner.txtmlp(inner.txtfusion(inner._unpack_context(negative), mask=None, transformer_options={}))
    b, p, n = img.shape[0], pt.shape[1], nt.shape[1]
    pfreqs = inner.pe_embedder(torch.cat((torch.zeros(b, p, 3), imgpos), dim=1))
    nfreqs = inner.pe_embedder(torch.cat((torch.zeros(b, n, 3), imgpos), dim=1))
    for block in inner.blocks:
        prescale, preshift, pregate, postscale, postshift, postgate = block.mod(tvec)
        pos, neg = torch.cat((pt, img), dim=1), torch.cat((nt, img), dim=1)
        praw, pgate = attention(block.attn, (1 + prescale) * block.prenorm(pos) + preshift, pfreqs)
        nraw, ngate = attention(block.attn, (1 + prescale) * block.prenorm(neg) + preshift, nfreqs)
        praw = torch.cat((praw[:, :p], nag(praw[:, p:], nraw[:, n:])), dim=1)
        pos = pos + pregate * block.attn.wo(praw * torch.sigmoid(pgate))
        nt = nt + pregate * block.attn.wo(nraw[:, :n] * torch.sigmoid(ngate[:, :n]))
        pos = pos + postgate * block.mlp((1 + postscale) * block.postnorm(pos) + postshift)
        nt = nt + postgate * block.mlp((1 + postscale) * block.postnorm(nt) + postshift)
        pt, img = pos[:, :p], pos[:, p:]
    out = inner.last(torch.cat((pt, img), dim=1), t)[:, p:p + tokens]
    out = rearrange(out, "b (h w) (c ph pw) -> b c (h ph) (w pw)", h=h, w=w, ph=inner.patch,
                    pw=inner.patch, c=inner.channels)
    return out[:, :, :x.shape[-2], :x.shape[-1]]


def transformer_checks(torch, comfy, base, model, nag):
    inner = base.diffusion_model
    g = torch.Generator().manual_seed(5)
    x = torch.randn(2, 16, 6, 10, generator=g)
    timesteps = torch.tensor([700.0, 700.0])
    positive = torch.randn(2, 3, 32, generator=g)
    negative_entry = torch.randn(1, 7, 32, generator=g)
    negative = [[negative_entry, {"pooled_output": None}]]

    def run(settings, context=positive, latent=x, extra=None, model_options=None, stage="planner"):
        options = {} if model_options is None else model_options
        owner = nag.install(options, model, settings, negative, stage)
        trans = dict(options.get("transformer_options", {}))
        trans.update({"sigmas": torch.full((latent.shape[0],), 0.7), "cond_or_uncond": [0]})
        trans.update(extra or {})
        with torch.no_grad():
            return inner(latent, timesteps[:latent.shape[0]], context, transformer_options=trans), owner

    with torch.no_grad():
        native = inner(x, timesteps, positive, transformer_options={"sigmas": torch.full((2,), .7)})
    results = {}
    for phi, tau, alpha in ((3.0, 2.5, 0.25), (12.0, 1.2, 1.0), (1.0, 10.0, 0.5)):
        settings = nag.NAGSettings(scale=phi, tau=tau, alpha=alpha)
        ours, owner = run(settings)
        with torch.no_grad():
            expected = reference_forward(torch, inner, x, timesteps, positive,
                                         negative_entry.expand(2, -1, -1), phi, tau, alpha)
        error = float((ours - expected).abs().max())
        scale = float(expected.abs().max())
        assert error <= 2e-5 * max(1.0, scale), (phi, tau, alpha, error, scale)
        assert float((ours - native).abs().max()) > 1e-3 * scale, "NAG had no effect"
        assert owner.stats.forwards == owner.stats.active_forwards == 1
        assert owner.stats.guided_attention_calls == len(inner.blocks)
        owner.verify()
        results[f"phi{phi}_tau{tau}_alpha{alpha}"] = {"max_abs_vs_reference": error, "output_scale": scale}

    settings = nag.NAGSettings()
    # One block execution per block, one final layer; image Q/K/V once per block.
    seen = {"block": 0, "last": 0, "wq_rows": []}
    hooks = [blk.register_forward_pre_hook(lambda m, a: seen.__setitem__("block", seen["block"] + 1))
             for blk in inner.blocks]
    hooks.append(inner.last.register_forward_pre_hook(lambda m, a: seen.__setitem__("last", seen["last"] + 1)))
    hooks.append(inner.blocks[0].attn.wq.register_forward_pre_hook(
        lambda m, a: seen["wq_rows"].append(a[0].shape[1])))
    try:
        run(settings)
    finally:
        for hook in hooks:
            hook.remove()
    assert seen["block"] == len(inner.blocks) and seen["last"] == 1, seen
    image_tokens = (6 // 2) * (10 // 2)
    assert seen["wq_rows"] == [3 + image_tokens + 7], seen

    # Both contexts see byte-identical image Q/K/V and the block's own backend.
    import comfy.ldm.modules.attention as attention_module
    import comfy.ldm.krea2.model as krea2_model
    captured = []
    pytorch_attention = attention_module.attention_pytorch

    def spy(q, k, v, heads, **kwargs):
        img_slice = (kwargs.get("transformer_options") or {}).get("img_slice")
        if img_slice is not None:  # native block calls (text fusion has none)
            captured.append((q, k, v, list(img_slice)))
        return pytorch_attention(q, k, v, heads, **kwargs)

    # Global dense PyTorch route (order-insensitive): the negative context is
    # the zero-copy [image | text] suffix.
    wrapped = attention_module.wrap_attn(spy)
    saved = (attention_module.attention_pytorch, krea2_model.optimized_attention_masked)
    attention_module.attention_pytorch = krea2_model.optimized_attention_masked = wrapped
    try:
        run(settings)
    finally:
        attention_module.attention_pytorch, krea2_model.optimized_attention_masked = saved
    p, n, i = 3, 7, image_tokens
    assert len(captured) == 2 * len(inner.blocks), len(captured)
    (qp, kp, vp, sp), (qn, kn, vn, sn) = captured[:2]
    # Native dispatch: positive [text | image] prefix and negative
    # [image | text] suffix are both views of the joint Q/K/V (no copies).
    assert sp == [p, p + i] and sn == [0, i]
    for a, b_ in ((qp[:, :, p:], qn[:, :, :i]), (kp[:, :, p:], kn[:, :, :i]), (vp[:, :, p:], vn[:, :, :i])):
        assert torch.equal(a, b_)
        assert a.data_ptr() == b_.data_ptr(), "image Q/K/V were copied"

    # A per-block preference (Comfy Kitchen INT8 / Sol: order-sensitive) is
    # used for both contexts, and the negative context keeps [text | image].
    captured.clear()
    block = inner.blocks[1].attn
    had = "comfy_attention" in block.__dict__ or hasattr(block, "comfy_attention")
    previous_pref = getattr(block, "comfy_attention", None)
    object.__setattr__(block, "comfy_attention",
                       types.SimpleNamespace(function=spy, method="comfy_kitchen_int8"))
    try:
        spied, _ = run(settings)
    finally:
        if had:
            object.__setattr__(block, "comfy_attention", previous_pref)
        else:
            object.__delattr__(block, "comfy_attention")
    assert len(captured) == 2, len(captured)
    (qp, kp, vp, sp), (qn, kn, vn, sn) = captured
    assert sp == [p, p + i] and sn == [n, n + i]
    for a, b_ in ((qp[:, :, p:], qn[:, :, n:]), (kp[:, :, p:], kn[:, :, n:]), (vp[:, :, p:], vn[:, :, n:])):
        assert torch.equal(a, b_)

    # The actual core selector must be retained for both NAG contexts.
    if hasattr(model, "set_model_optimized_attention"):
        selected = model.clone()
        selected.set_model_optimized_attention(attention_module.attention_pytorch)
        override = selected.model_options["transformer_options"]["optimized_attention_override"]
        assert nag.attention_override_supported(override)
        selected_out, selected_owner = run(settings, model_options={
            "transformer_options": {"optimized_attention_override": override}})
        exact, _ = run(settings)
        torch.testing.assert_close(selected_out, exact, atol=2e-5, rtol=2e-5)
        selected_owner.verify()

    # A Sol-style previous override receives canonical [text | image] calls.
    sol_calls = []

    class FakeSol:
        _sol_krea2_owner = object()

        def __call__(self, func, q, k, v, heads, **kwargs):
            image = kwargs["transformer_options"].get("img_slice")
            sol_calls.append((q.shape[2], None if image is None else list(image)))
            return func(q, k, v, heads, **kwargs)

    sol_out, _ = run(settings, model_options={"transformer_options": {"optimized_attention_override": FakeSol()}})
    main_calls = [c for c in sol_calls if c[1] is not None]
    assert main_calls == [(p + i, [p, p + i]), (n + i, [n, n + i])] * len(inner.blocks), main_calls
    # Positive and negative text fusion (4 blocks each) also reach the override.
    assert len(sol_calls) - len(main_calls) == 2 * 4, sol_calls
    ours, _ = run(settings)
    # Key order differs between the two layouts: same attention, other reduction order.
    layout_error = float((sol_out - ours).abs().max())
    assert layout_error <= 2e-6 * float(ours.abs().max()), layout_error

    # Identical positive and negative contexts make NAG an identity.
    identical_negative = [[positive[:1].clone(), {}]]
    options = {}
    owner = nag.install(options, model, settings, identical_negative, "planner")
    trans = dict(options["transformer_options"], sigmas=torch.full((1,), .7), cond_or_uncond=[0])
    with torch.no_grad():
        same = inner(x[:1], timesteps[:1], positive[:1], transformer_options=trans)
        reference_native = inner(x[:1], timesteps[:1], positive[:1], transformer_options={})
    assert float((same - reference_native).abs().max()) <= 2e-5 * float(reference_native.abs().max())

    # No cross-sample contamination: row 0 of a batch equals row 0 alone.
    batched, _ = run(settings)
    single, _ = run(settings, context=positive[:1], latent=x[:1])
    assert float((batched[:1] - single).abs().max()) <= 1e-5 * float(single.abs().max())

    # Outside the window the native path runs unchanged and nothing is armed.
    window = nag.NAGSettings(sigma_start=0.5, sigma_end=0.1)
    outside, owner = run(window)
    assert torch.equal(outside, native)
    assert owner.stats.forwards == 1 and owner.stats.active_forwards == 0
    inside, owner = run(window, extra={"sigmas": torch.full((2,), .3)})
    assert owner.stats.active_forwards == 1 and owner.stats.active_sigma_max == owner.stats.active_sigma_min
    try:
        run(window, extra={"sigmas": torch.tensor([.3, .7])})
    except RuntimeError as exc:
        assert "straddle" in str(exc)
    else:
        raise AssertionError("mixed-window batch accepted")

    # CFG branches and references are rejected, never silently unguided.
    for extra, text in (({"cond_or_uncond": [0, 1]}, "CFG 1.0"),):
        try:
            run(settings, extra=extra)
        except RuntimeError as exc:
            assert text in str(exc)
        else:
            raise AssertionError("uncond accepted")
    try:
        with torch.no_grad():
            options = {}
            nag.install(options, model, settings, negative, "planner")
            trans = dict(options["transformer_options"], sigmas=torch.full((1,), .7), cond_or_uncond=[0])
            inner(x[:1], timesteps[:1], positive[:1], ref_latents=[torch.randn(1, 16, 6, 10)],
                  ref_latents_method="index", transformer_options=trans)
    except RuntimeError as exc:
        assert "reference latents" in str(exc)
    else:
        raise AssertionError("reference latents accepted")

    # Active weight patches (LoRA-style diffs) reach both text paths and the image path.
    key = "diffusion_model.blocks.0.attn.wk.weight"
    weight = base.state_dict()[key]
    patched_model = model.clone()
    patched_model.add_patches({key: (torch.randn_like(weight) * .5,),
                               "diffusion_model.txtfusion.refiner_blocks.0.attn.wv.weight":
                                   (torch.randn_like(base.state_dict()[
                                       "diffusion_model.txtfusion.refiner_blocks.0.attn.wv.weight"]) * .5,)}, 1.0)
    unpatched, _ = run(settings)
    patched_model.patch_model()
    try:
        options = {}
        nag.install(options, patched_model, settings, negative, "planner")
        trans = dict(options["transformer_options"], sigmas=torch.full((2,), .7), cond_or_uncond=[0])
        with torch.no_grad():
            patched = inner(x, timesteps, positive, transformer_options=trans)
            expected = reference_forward(torch, inner, x, timesteps, positive,
                                         negative_entry.expand(2, -1, -1), 3.0, 2.5, 0.25)
    finally:
        patched_model.unpatch_model()
    assert float((patched - expected).abs().max()) <= 2e-5 * float(expected.abs().max())
    assert float((patched - unpatched).abs().max()) > 1e-4

    for bad_negative in ([], [[negative_entry, {"area": (1, 1, 0, 0)}]], [[negative_entry, {}], [negative_entry, {}]],
                         [[torch.randn(1, 3, 31), {}]]):
        try:
            nag.install({}, model, settings, bad_negative, "planner")
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted negative {bad_negative!r}")
    for patches in ({"attn1_output_patch": [lambda o, e: o]}, {"attn1_patch": [lambda *a, **k: {}]},
                    {"post_input": [lambda d: d]}):
        try:
            nag.install({"transformer_options": {"patches": patches}}, model, settings, negative, "planner")
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted patches {sorted(patches)}")
    try:
        nag.install({"transformer_options": {"optimized_attention_override": lambda f, *a, **k: f(*a, **k)}},
                    model, settings, negative, "planner")
    except ValueError:
        pass
    else:
        raise AssertionError("accepted an unknown attention override")
    assert nag.install({}, model, nag.NAGSettings(scale=0.0), negative, "planner") is None
    assert nag.install({}, model, nag.NAGSettings(stage_scope="refinement_only"), negative, "planner") is None
    print(json.dumps({"case": "transformer", "results": results}))


def node_checks(torch, comfy, base, model, package, package_name, spectrum):
    node = package.NODE_CLASS_MAPPINGS["Krea2TurboFlowAlignedRegenerate"]()
    nodes_module = sys.modules[package_name + ".nodes"]
    runtime = sys.modules[package_name + ".slrd_runtime"]
    nag = sys.modules[package_name + ".krea2_nag"]
    optional = list(node.INPUT_TYPES()["optional"])
    nag_keys = ["nag_enabled", "nag_scale", "nag_tau", "nag_alpha", "nag_stage_scope",
                "nag_sigma_start", "nag_sigma_end"]
    # Appended after every pre-existing widget: saved widget order is unchanged.
    # Appended after every earlier widget; later additions follow them.
    start = optional.index("patch_lattice_correction") + 1
    assert optional[start:start + len(nag_keys)] == nag_keys, optional
    assert node.INPUT_TYPES()["optional"]["nag_enabled"][1]["default"] is False
    g = torch.Generator().manual_seed(11)
    positive = [[torch.randn(1, 3, 32, generator=g), {}]]
    negative = [[torch.randn(1, 5, 32, generator=g), {}]]
    requests = []
    original_report = nodes_module._report_krea2_nag

    def capture(request, context=None):
        requests.append(request)
        return original_report(request, context)

    nodes_module._report_krea2_nag = capture
    calls = []

    def sample(selected, latent=(1, 4, 24, 28), count=True, mask=None, **kwargs):
        requests.clear()
        calls.clear()
        # Spectrum declines hooked models, so only count calls without it.
        hook = base.diffusion_model.register_forward_pre_hook(
            lambda module, args: calls.append(tuple(args[0].shape[-2:]))) if count else None
        try:
            with torch.inference_mode():
                latent_dict = {"samples": torch.zeros(*latent)}
                if mask is not None:
                    latent_dict["noise_mask"] = mask
                result = node.sample(selected, positive, negative, latent_dict, 42, .01, 0.0, 0.0, **kwargs)
        finally:
            if hook is not None:
                hook.remove()
        request = requests[-1] if requests else None
        counts = {shape: calls.count(shape) for shape in set(calls)}
        return result, request, counts

    def stage_summary(request):
        if request is None:
            return []
        return [(o.stage, o.stats.forwards, o.stats.active_forwards, o.stats.guided_attention_calls)
                for o in request.owners]

    blocks = len(base.diffusion_model.blocks)
    summary = {}
    base_kwargs = dict(steps=8, stage_megapixels="0.02")
    baseline, request, base_counts = sample(model, **base_kwargs)
    assert request is None
    off, _, _ = sample(model, nag_enabled=False, nag_scale=7.0, **base_kwargs)
    assert all(torch.equal(a["samples"], b["samples"]) for a, b in zip(baseline, off))
    identity, request, _ = sample(model, nag_enabled=True, nag_scale=0.0, **base_kwargs)
    assert request is None and all(torch.equal(a["samples"], b["samples"]) for a, b in zip(baseline, identity))

    for scope in ("all", "planner_only", "refinement_only", "intermediate_only",
                  "planner_and_intermediate", "final_only"):
        result, request, counts = sample(model, nag_enabled=True, nag_stage_scope=scope, **base_kwargs)
        # Fully locked target steps still skip the model: identical call counts.
        assert counts == base_counts, (scope, counts, base_counts)
        stages = stage_summary(request)
        roles = {"all": ["planner", "intermediate", "final"], "planner_only": ["planner"],
                 "refinement_only": ["intermediate", "final"], "intermediate_only": ["intermediate"],
                 "planner_and_intermediate": ["planner", "intermediate"], "final_only": ["final"]}[scope]
        assert [o.stage_role for o in request.owners] == roles
        assert [s[0] for s in stages] == ["planner" if r == "planner" else "highres" for r in roles], stages
        by_shape = sorted(counts.items(), key=lambda kv: kv[0][0] * kv[0][1])
        observed = [s[1] for s in stages]
        expected_forwards = [by_shape[("planner", "intermediate", "final").index(r)][1] for r in roles]
        assert observed == expected_forwards, (scope, observed, expected_forwards)
        assert all(s[1] == s[2] and s[3] == s[2] * blocks for s in stages), stages
        planner_same = torch.equal(result[1]["samples"], baseline[1]["samples"])
        assert planner_same == ("planner" not in roles), scope
        assert not torch.equal(result[0]["samples"], baseline[0]["samples"])
        assert all(torch.isfinite(r["samples"]).all() for r in result)
        summary[scope] = {"stages": stages, "model_calls": {f"{h}x{w}": c for (h, w), c in counts.items()}}

    # Partial window: some planner evaluations are unguided; ranges stay inside.
    result, request, counts = sample(model, nag_enabled=True, nag_sigma_start=0.6, nag_sigma_end=0.2,
                                     **base_kwargs)
    for owner in request.owners:
        s = owner.stats
        assert s.active_forwards < s.forwards or owner.stage == "highres"
        if s.active_forwards:
            assert 0.2 <= s.active_sigma_min <= s.active_sigma_max <= 0.6
    summary["window_0.2_0.6"] = stage_summary(request)

    # Other regeneration modes and solvers evaluate NAG wherever the model runs.
    for label, kwargs in (
            ("img2img", dict(steps=8, regeneration_mode="planner_final_img2img", img2img_start_sigma=0.6)),
            ("progressive", dict(steps=8, regeneration_mode="spectral_progressive",
                                 progressive_transition_sigmas="0.8, 0.6", stage_megapixels="0.02")),
            ("auto_native", dict(steps=8, regeneration_mode="trajectory_auto_native",
                                 stage_planning="auto_two_passes")),
            ("upscale_only_planner", dict(steps=8, regeneration_mode="planner_final_upscale_only",
                                          latent_upscale_method="interpolate", nag_stage_scope="planner_only")),
            ("er_sde", dict(steps=8, sampler_name="er_sde", stage_megapixels="0.02")),
            ("sa_pece", dict(steps=8, sampler_name="sa_solver_pece", stage_megapixels="0.02")),
            ("batch2", dict(steps=8, stage_megapixels="0.02")),
            ("auto", dict(steps=8, regeneration_mode="trajectory_auto", stage_planning="auto_two_passes")),
            ("native_refine", dict(steps=8, regeneration_mode="planner_final_native_refine",
                                   img2img_start_sigma=0.6, latent_upscale_method="sesqui_wan21")),
    ):
        latent = (2, 4, 24, 28) if label == "batch2" else (1, 4, 24, 28)
        kwargs = dict(kwargs)
        kwargs.setdefault("nag_enabled", True)
        result, request, counts = sample(model, latent=latent, **kwargs)
        stages = stage_summary(request)
        assert stages and all(s[3] == s[2] * blocks for s in stages), (label, stages)
        assert sum(s[1] for s in stages) == sum(counts.values()), (label, stages, counts)
        assert all(torch.isfinite(r["samples"]).all() for r in result)
        if label == "native_refine":
            assert [o.stage_role for o in request.owners] == ["planner", "intermediate"]
        elif label == "progressive":
            assert [o.stage_role for o in request.owners] == ["planner", "intermediate", "final"]
        summary[label] = stages

    # NAG enabled with every Krea 2 node sampler on a two-stage ladder.
    for sampler_name in nodes_module.krea2_sampler_names():
        result, request, counts = sample(model, steps=8, stage_megapixels="0.02", sampler_name=sampler_name,
                                         nag_enabled=True)
        stages = stage_summary(request)
        assert [s[0] for s in stages] == ["planner", "highres", "highres"], (sampler_name, stages)
        assert all(s[1] == s[2] > 0 and s[3] == s[2] * blocks for s in stages), (sampler_name, stages)
        assert sum(s[1] for s in stages) == sum(counts.values()), (sampler_name, stages, counts)
        assert all(o.stats.requests >= o.stats.forwards for o in request.owners), sampler_name
        assert all(torch.isfinite(r["samples"]).all() for r in result), sampler_name
        summary["sampler_" + sampler_name] = stages

    # Off-grid refinement sigmas: NAG windows that contain no knot of the base
    # schedule are accepted and guide the sigma actually evaluated.
    evaluated = []
    sigma_hook = base.diffusion_model.register_forward_pre_hook(
        lambda m, a, k: evaluated.append((tuple(a[0].shape[-2:]), float(k["transformer_options"]["sigmas"][0]))),
        with_kwargs=True)
    try:
        for label, steps, window, kwargs in (
                # Restart retiming of the completed-latent hand-off (4 steps, lock 0.8).
                ("retimed", 4, (0.72, 0.65), dict(regeneration_mode="trajectory_auto_native",
                                                  stage_planning="auto_two_passes", composition_lock_sigma=0.8)),
                # Spectral-progressive alignment of a new segment's first sigma.
                ("progressive_aligned", 8, (0.62, 0.6), dict(regeneration_mode="spectral_progressive",
                                                             progressive_transition_sigmas="0.8, 0.6",
                                                             stage_megapixels="0.02")),
        ):
            knots = runtime.calculate_sigmas(model, "simple", steps, 1.0).tolist()
            assert not any(window[1] <= k <= window[0] for k in knots), (label, knots)
            evaluated.clear()
            result, request, _ = sample(model, steps=steps, nag_enabled=True, nag_stage_scope="refinement_only",
                                        nag_sigma_start=window[0], nag_sigma_end=window[1], **kwargs)
            inside = [(shape, sigma) for shape, sigma in evaluated if window[1] <= sigma <= window[0]]
            assert inside and all(min(abs(sigma - k) for k in knots) > 1e-4 for _, sigma in inside), (label, evaluated)
            guided = [o for o in request.owners if o.stats.active_forwards]
            assert sum(o.stats.active_forwards for o in request.owners) == len(inside), (label, inside)
            assert all(o.stage == "highres" for o in request.owners)
            for owner in guided:
                assert any(abs(owner.stats.active_sigma_min - sigma) < 1e-5 for _, sigma in inside)
            summary["offgrid_" + label] = {"evaluated_in_window": inside, "knots": knots}
    finally:
        sigma_hook.remove()

    # Masked full lock: the target model runs (the skip is disabled by the
    # noise mask) but every prediction is replaced by the planner's.
    mask = torch.ones(1, 24, 28)
    masked_locked, request, counts = sample(model, steps=8, mask=mask, max_stage_upscale=0.0,
                                            composition_lock_sigma=0.0, nag_enabled=True)
    planner, target = request.owners
    assert target.stats.requests > 0 and target.stats.forwards == target.stats.active_forwards > 0
    try:
        sample(model, steps=8, mask=mask, max_stage_upscale=0.0, composition_lock_sigma=0.0,
               nag_enabled=True, nag_stage_scope="refinement_only")
    except ValueError as exc:
        assert "output is discarded" in str(exc)
    else:
        raise AssertionError("refinement-only NAG on fully locked masked target accepted")
    summary["masked_fully_locked"] = stage_summary(request)

    # Fully composition-locked target pass: no target model call, no error.
    for sampler_name in ("euler", "dpmpp_2m", "sa_solver_pece"):
        locked, request, counts = sample(model, steps=8, sampler_name=sampler_name, max_stage_upscale=0.0,
                                         composition_lock_sigma=0.0, nag_enabled=True)
        planner, target = request.owners
        assert planner.stage == "planner" and planner.stats.active_forwards > 0
        assert target.stage == "highres" and target.stats.requests == target.stats.forwards == 0, sampler_name
        assert list(counts) == [(12, 14)], counts
        summary["fully_locked_" + sampler_name] = stage_summary(request)
    try:
        sample(model, steps=8, max_stage_upscale=0.0, composition_lock_sigma=0.0, nag_enabled=True,
               nag_stage_scope="refinement_only")
    except ValueError as exc:
        assert "fully locks every target step" in str(exc)
    else:
        raise AssertionError("ineffective refinement-only NAG accepted")
    assert calls == []

    # A disabled nested invocation never inherits an enclosing NAG request.
    with runtime.krea2_nag_scope(nag.NAGSettings()) as outer:
        assert runtime._NAG_REQUEST.get() is outer
        with runtime.krea2_nag_scope(None) as inner:
            assert inner is None and runtime._NAG_REQUEST.get() is None
            guider = runtime.create_cfg_guider(model, positive, negative, 1.0, spectrum_stage="planner")
            assert nag.installed(guider.model_options) is None and not outer.owners
        assert runtime._NAG_REQUEST.get() is outer
    assert runtime._NAG_REQUEST.get() is None

    # The installation snapshots the negative conditioning and freezes its identity.
    source = torch.randn(1, 5, 32, generator=g)
    snapshot_guider = None
    with runtime.krea2_nag_scope(nag.NAGSettings()) as request:
        snapshot_guider = runtime.create_cfg_guider(model, positive, [[source, {}]], 1.0, spectrum_stage="planner")
    owner = nag.installed(snapshot_guider.model_options)
    assert owner.negative is not source and torch.equal(owner.negative, source)
    source.add_(1.0)
    assert not torch.equal(owner.negative, source)
    for name in ("negative", "settings", "inner", "stage", "post_input"):
        try:
            setattr(owner, name, None)
        except AttributeError:
            pass
        else:
            raise AssertionError(f"Krea2NAG.{name} is mutable")

    # Masked sampling: the full-lock skip is disabled by the noise mask, so
    # every target step evaluates the model, each with NAG.
    mask = torch.zeros(1, 24, 28)
    mask[:, 6:18, 8:20] = 1.0
    masked_base, _, masked_counts = sample(model, mask=mask, steps=8)
    masked, request, counts = sample(model, mask=mask, steps=8, nag_enabled=True)
    assert counts == masked_counts, (counts, masked_counts)
    stages = stage_summary(request)
    assert [s[1] for s in stages] == [c for _, c in sorted(counts.items(), key=lambda kv: kv[0][0] * kv[0][1])]
    assert all(s[1] == s[2] and s[3] == s[2] * blocks for s in stages), stages
    outside = (mask[0] == 0)
    # Unmasked latent cells are preserved by the sampler, guided or not.
    assert torch.equal(masked[0]["samples"][..., outside], masked_base[0]["samples"][..., outside])
    assert not torch.equal(masked[0]["samples"], masked_base[0]["samples"])
    summary["masked"] = stages

    # Invalid configurations fail before sampling.
    for kwargs, text in ((dict(cfg=2.0), "cfg 1.0"),
                         (dict(nag_sigma_start=0.01, nag_sigma_end=0.005, nag_stage_scope="planner_only"),
                          "planner_only has no effect"),
                         (dict(regeneration_mode="planner_final_upscale_only", latent_upscale_method="interpolate",
                               nag_stage_scope="refinement_only"), "refinement_only"),
                         (dict(nag_tau=0.5), "nag_tau"),
                         (dict(reference=True), "reference latents")):
        reference = kwargs.pop("reference", False)
        saved = positive[0][1]
        if reference:
            positive[0][1] = {"reference_latents": [torch.zeros(1, 16, 1, 12, 14)]}
        try:
            sample(model, nag_enabled=True, steps=8, stage_megapixels="0.02", **kwargs)
        except ValueError as exc:
            assert text in str(exc), (text, str(exc))
        else:
            raise AssertionError(f"accepted {kwargs}")
        finally:
            positive[0][1] = saved
        assert calls == [], "sampling started before validation"

    # A failing evaluation leaves no NAG state behind; the next run is clean.
    original_forward = base.diffusion_model._forward
    state = {"n": 0}

    def failing(*args, **kwargs):
        state["n"] += 1
        if state["n"] == 3:
            raise KeyboardInterrupt("interrupt")
        return original_forward(*args, **kwargs)

    base.diffusion_model._forward = failing
    try:
        sample(model, nag_enabled=True, **base_kwargs)
    except KeyboardInterrupt:
        pass
    else:
        raise AssertionError("interrupt swallowed")
    finally:
        del base.diffusion_model._forward
    assert runtime._NAG_REQUEST.get() is None
    assert nag.OPTIONS_KEY not in model.model_options.get("transformer_options", {})
    assert "post_input" not in model.model_options.get("transformer_options", {}).get("patches", {})
    again, request, _ = sample(model, nag_enabled=True, **base_kwargs)
    first, _, _ = sample(model, nag_enabled=True, **base_kwargs)
    assert all(torch.equal(a["samples"], b["samples"]) for a, b in zip(again, first)), "not repeatable"

    if spectrum is not None:
        selected = spectrum.apply().apply(model, preset="turbo")[0]
        reports = []
        token = spectrum.reports.set(reports)
        try:
            result, request, counts = sample(selected, count=False, nag_enabled=True, steps=12,
                                             stage_megapixels="0.02")
        finally:
            spectrum.reports.reset(token)
        assert all(r["fallback"] is None for r in reports), reports
        assert all(r.get("nag", {}).get("qualified") for r in reports), reports
        assert reports[0]["forecast"] > 0, reports
        # The planner's forecasts are served from NAG-conditioned actual anchors.
        assert reports[0]["nag"]["nag_forecast"] == reports[0]["forecast"], reports[0]["nag"]
        stages = stage_summary(request)
        assert [s[1] for s in stages] == [r["actual"] for r in reports], (stages, reports)
        native_result, _, _ = sample(model, nag_enabled=True, steps=12, stage_megapixels="0.02")
        drift = float((native_result[0]["samples"] - result[0]["samples"]).abs().max())
        summary["spectrum"] = {"stages": stages, "reports": [{k: r[k] for k in ("actual", "forecast", "stage")}
                                                             for r in reports],
                               "max_abs_vs_native_nag": drift}
        # Partial window: forecast history never spans the NAG on/off boundary.
        reports = []
        token = spectrum.reports.set(reports)
        try:
            sample(selected, count=False, nag_enabled=True, nag_sigma_start=0.75, nag_sigma_end=0.0,
                   steps=12, stage_megapixels="0.02")
        finally:
            spectrum.reports.reset(token)
        assert all(r["fallback"] is None for r in reports), reports
        planner = reports[0]
        assert planner["nag"]["regime_resets"] >= 1, planner
        summary["spectrum_window"] = [r["nag"] for r in reports]
    nodes_module._report_krea2_nag = original_report
    print(json.dumps({"case": "node", "summary": summary}, default=str))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy-root", type=Path, required=True)
    parser.add_argument("--spectrum-root", type=Path)
    args = parser.parse_args()
    torch, comfy, base, model, package, package_name, spectrum = setup(args)
    nag = sys.modules[package_name + ".krea2_nag"]
    transformer_checks(torch, comfy, base, model, nag)
    node_checks(torch, comfy, base, model, package, package_name, spectrum)
    print("krea2 NAG smoke: ok")


if __name__ == "__main__":
    main()
