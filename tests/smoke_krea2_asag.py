"""Krea 2 ASAG with real ComfyUI and a tiny random native Krea 2 model (CPU).

Checks the ASAG operator inside the native transformer against an
independent, dense, block-by-block reference (every reference mode, both
execution strategies, text-attention rebalancing, projection, concept
guidance, block selection and text residual guidance), exact legacy NAG
reproduction, identities, the FP32 sigma boundary, the Scale-Locked sampler
and native-sampling integration, Spectrum regime handling and cleanup.
These are execution and numerical checks; they do not establish image quality,
GPU backends or speed.
"""
import argparse
import importlib.util
import inspect
import json
import math
from pathlib import Path
import logging
import sys

HERE = Path(__file__).resolve().parent


def _nag_smoke():
    spec = importlib.util.spec_from_file_location("smoke_krea2_nag_shared", HERE / "smoke_krea2_nag.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dense_reference(torch, inner, x, timesteps, positive, refs, cfg, weight=1.0):
    """Dense FP64-softmax ASAG, written out block by block.

    ``refs`` maps "global"/"concept" to raw conditioning tensors (batch
    expanded). Image-only references use no text stream.
    """
    import torch.nn.functional as F
    from einops import rearrange
    from comfy.ldm.flux.layers import timestep_embedding
    from comfy.ldm.flux.math import apply_rope
    blocks = len(inner.blocks)
    bw = parse(cfg.block_selection, blocks)
    rw = parse(cfg.text_residual_blocks, blocks)

    def project(attn, h, freqs):
        q = rearrange(attn.wq(h), "B L (H D) -> B H L D", H=attn.heads)
        k = rearrange(attn.wk(h), "B L (H D) -> B H L D", H=attn.kvheads)
        v = rearrange(attn.wv(h), "B L (H D) -> B H L D", H=attn.kvheads)
        q, k = attn.qknorm(q, k)
        q, k = apply_rope(q, k, freqs)
        rep = attn.heads // attn.kvheads
        return q.double(), k.repeat_interleave(rep, 1).double(), v.repeat_interleave(rep, 1).double(), attn.gate(h)

    def attend(q, keys, values, bias=None):
        logits = torch.matmul(q, keys.transpose(-1, -2)) * q.shape[-1] ** -0.5
        if bias is not None:
            logits = logits + bias
        return torch.matmul(torch.softmax(logits, -1), values)

    def heads_last(t):
        return rearrange(t, "B H L D -> B L (H D)")

    def lse(q, keys):
        return torch.logsumexp(torch.matmul(q, keys.transpose(-1, -2)) * q.shape[-1] ** -0.5, -1)

    def split(q, kt, vt, ki, vi, lg):
        """(I, T, rebalanced text mass) per head."""
        mass = torch.sigmoid(lse(q, kt) - lse(q, ki) + lg).unsqueeze(-1)
        return attend(q, ki, vi), attend(q, kt, vt), mass

    # Each text reference's decomposition, read from the raw fields (not the
    # production resolution): the concept inherits the global one unless
    # concept_decomposition is independent.
    global_op = (cfg.competition_basis, cfg.content_strength, cfg.competition_strength, cfg.competition_anchor)
    operators = {"global": global_op,
                 "concept": global_op if cfg.concept_decomposition == "inherit" else
                 (cfg.concept_competition_basis, cfg.concept_content_strength, cfg.concept_competition_strength,
                  cfg.concept_competition_anchor)}

    def bound(B, C):
        if cfg.projection_enabled:
            coef = (C * B).sum(-1, keepdim=True) / (B * B).sum(-1, keepdim=True)
            par = coef * B
            side = torch.where(coef > 0, torch.full_like(coef, cfg.expansive_retention),
                               torch.full_like(coef, cfg.contractive_retention))
            C = cfg.orthogonal_retention * (C - par) + cfg.parallel_retention * side * par
        if cfg.normalization == "none":
            return B + C
        if cfg.normalization == "legacy_nag":
            g = B + C
            r = torch.clamp(cfg.nag_tau * B.abs().sum(-1, keepdim=True) / g.abs().sum(-1, keepdim=True), max=1.0)
            return (1 - cfg.nag_alpha) * B + cfg.nag_alpha * r * g
        order = 1 if cfg.normalization == "correction_l1" else 2
        n = lambda t: torch.linalg.vector_norm(t, ord=order, dim=-1, keepdim=True)  # noqa: E731
        r = torch.clamp(cfg.correction_limit * n(B) / n(C), max=1.0)
        return B + r * C

    img, imgpos, h, w = inner.process_img(x)
    tokens = img.shape[1]
    img = inner.first(img)
    t = inner.tmlp(timestep_embedding(timesteps, inner.tdim).unsqueeze(1).to(img.dtype))
    tvec = inner.tproj(t)

    def encode(c):
        return inner.txtmlp(inner.txtfusion(inner._unpack_context(c), mask=None, transformer_options={}))

    pt = encode(positive)
    streams = {kind: encode(c) for kind, c in refs.items()}
    b, p = img.shape[0], pt.shape[1]
    pfreqs = inner.pe_embedder(torch.cat((torch.zeros(b, p, 3), imgpos), dim=1))
    for index, block in enumerate(inner.blocks):
        prescale, preshift, pregate, postscale, postshift, postgate = block.mod(tvec)
        attn = block.attn
        pos = torch.cat((pt, img), dim=1)
        qp, kp, vp, gp = project(attn, (1 + prescale) * block.prenorm(pos) + preshift, pfreqs)
        qi, ki, vi = qp[:, :, p:], kp[:, :, p:], vp[:, :, p:]
        wgt = weight * bw[index]
        log_gain = math.log(cfg.text_attention_gain) * wgt

        def text_bias(n):
            bias = torch.zeros(n + tokens, dtype=torch.float64)
            bias[:n] = log_gain
            return bias

        B = heads_last(attend(qi, kp, vp, text_bias(p)))
        I_, T_, mass_p = split(qi, kp[:, :, :p], vp[:, :, :p], ki, vi, log_gain)
        text_rows = heads_last(attend(qp[:, :, :p], kp, vp))
        new_streams, refs_out = {}, {}
        for kind, rt in streams.items():
            n = rt.shape[1]
            rfreqs = inner.pe_embedder(torch.zeros(b, n, 3))
            qr, kr, vr, gr = project(attn, (1 + prescale) * block.prenorm(rt) + preshift, rfreqs)
            keys, values = torch.cat((kr, ki), 2), torch.cat((vr, vi), 2)
            refs_out[kind] = heads_last(attend(qi, keys, values, text_bias(n)))
            basis, content_w, competition_w, a = operators[kind]
            if (content_w, competition_w) != (1.0, 1.0):
                _, R_, mass_q = split(qi, kr, vr, ki, vi, log_gain)
                if basis == "continuous":
                    # Generalized split: content mass (1-a)p + a q, competition feature aT + (1-a)R - I.
                    content = ((1 - a) * mass_p + a * mass_q) * (T_ - R_)
                    competition = (mass_p - mass_q) * (a * T_ + (1 - a) * R_ - I_)
                elif basis == "positive_anchored":
                    content = mass_q * (T_ - R_)
                    competition = (mass_p - mass_q) * (T_ - I_)
                else:
                    content = (mass_p + mass_q) / 2 * (T_ - R_)
                    competition = (mass_p - mass_q) * ((T_ + R_) / 2 - I_)
                refs_out[kind] = B - heads_last(content_w * content + competition_w * competition)
            rows = heads_last(attend(qr, keys, values))
            rt = rt + pregate * attn.wo((rows * torch.sigmoid(gr.double())).float())
            rt = rt + postgate * block.mlp((1 + postscale) * block.postnorm(rt) + postshift)
            new_streams[kind] = rt
        streams = new_streams
        corr = None
        if cfg.strength > 0 and wgt > 0:
            R = heads_last(attend(qi, ki, vi)) if cfg.reference_mode == "image_only" else refs_out["global"]
            corr = cfg.strength * wgt * (B - R)
        if cfg.concept_strength > 0 and wgt > 0:
            term = cfg.concept_strength * wgt * (B - refs_out["concept"])
            corr = term if corr is None else corr + term
        out_img = B if corr is None else bound(B, corr)
        residual = cfg.text_residual_strength * weight * rw[index]
        text_rows = text_rows * (1 + residual)
        attn_out = torch.cat((text_rows, out_img), dim=1)
        pos = pos + pregate * attn.wo((attn_out * torch.sigmoid(gp.double())).float())
        pos = pos + postgate * block.mlp((1 + postscale) * block.postnorm(pos) + postshift)
        pt, img = pos[:, :p], pos[:, p:]
    out = inner.last(torch.cat((pt, img), dim=1), t)[:, p:p + tokens]
    out = rearrange(out, "b (h w) (c ph pw) -> b c (h ph) (w pw)", h=h, w=w, ph=inner.patch,
                    pw=inner.patch, c=inner.channels)
    return out[:, :, :x.shape[-2], :x.shape[-1]]


def parse(spec, blocks):
    return OPS.parse_block_spec(spec, blocks)


OPS = None
_MISSING = object()


def transformer_checks(torch, comfy, base, model, nag, asag):
    ops = nag.ops
    inner = base.diffusion_model
    blocks = len(inner.blocks)
    g = torch.Generator().manual_seed(5)
    x = torch.randn(2, 16, 6, 10, generator=g)
    timesteps = torch.tensor([700.0, 700.0])
    pos_entry = torch.randn(1, 3, 32, generator=g)
    positive = pos_entry.expand(2, -1, -1).contiguous()
    provided = torch.randn(1, 5, 32, generator=g)
    concept = torch.randn(1, 4, 32, generator=g)
    results = {}

    def settings_for(**kwargs):
        window = {k: kwargs.pop(k) for k in ("sigma_start", "sigma_end", "stage_scope") if k in kwargs}
        cfg = asag.ASAGConfig(**kwargs)
        return nag.NAGSettings(scale=cfg.strength, tau=cfg.nag_tau, alpha=cfg.nag_alpha, asag=cfg, **window)

    def run(settings, sigma=0.7, extra=None, stage="planner", with_positive=True, model_options=None,
            latent=x, context=positive):
        options = {} if model_options is None else model_options
        owner = nag.install(options, model, settings, None, stage,
                            positive=[[pos_entry, {}]] if with_positive else None)
        trans = dict(options.get("transformer_options", {}))
        trans.update({"sigmas": torch.full((latent.shape[0],), sigma), "cond_or_uncond": [0]})
        trans.update(extra or {})
        with torch.no_grad():
            return inner(latent, timesteps[:latent.shape[0]], context, transformer_options=trans), owner

    with torch.no_grad():
        native = inner(x, timesteps, positive, transformer_options={"sigmas": torch.full((2,), .7)})

    cases = {
        "image_only_backend_l1": dict(reference_mode="image_only", strength=2.0, correction_limit=0.5,
                                      execution="backend"),
        "image_only_partitioned_l1": dict(reference_mode="image_only", strength=2.0, correction_limit=0.5,
                                          execution="partitioned"),
        "zero_partitioned_gain_projection_l2": dict(reference_mode="zero_conditioning", strength=1.5,
                                                    normalization="correction_l2", correction_limit=0.8,
                                                    text_attention_gain=1.7, execution="partitioned",
                                                    projection_enabled=True, orthogonal_retention=1.0,
                                                    parallel_retention=0.3),
        "provided_concept_backend_none_blocks": dict(reference_mode="provided_conditioning", strength=0.7,
                                                     normalization="none", concept_strength=0.9,
                                                     execution="backend", block_selection="0,2:0.5",
                                                     reference=provided, concept=concept),
        "concept_image_only_partitioned_legacy_residual": dict(
            reference_mode="image_only", strength=1.0, normalization="legacy_nag", nag_tau=2.0, nag_alpha=0.5,
            concept_strength=1.2, concept=concept, execution="partitioned", text_residual_strength=0.3,
            text_residual_blocks="1-2", block_selection="1-2"),
        "rebalance_only": dict(strength=0.0, text_attention_gain=2.5, execution="partitioned"),
        "zero_backend_l1_blocks_weighted": dict(reference_mode="zero_conditioning", strength=1.0,
                                                execution="backend", block_selection="0:2,1:0,2:0.5"),
        "provided_partitioned_gain_concept_l1": dict(reference_mode="provided_conditioning", strength=0.8,
                                                     reference=provided, concept=concept, concept_strength=0.5,
                                                     text_attention_gain=0.6, execution="partitioned",
                                                     block_selection="1"),
        "zero_content_only_auto": dict(reference_mode="zero_conditioning", strength=1.5, content_strength=1.0,
                                       competition_strength=0.0, execution="auto"),
        "zero_competition_only": dict(reference_mode="zero_conditioning", strength=1.5, content_strength=0.0,
                                      competition_strength=1.0, execution="partitioned"),
        "provided_concept_decomposed_gain": dict(reference_mode="provided_conditioning", strength=0.8,
                                                 reference=provided, concept=concept, concept_strength=0.6,
                                                 content_strength=0.5, competition_strength=2.0,
                                                 text_attention_gain=1.3, execution="partitioned"),
        "image_only_with_decomposed_concept": dict(reference_mode="image_only", strength=0.7, concept=concept,
                                                   concept_strength=0.9, content_strength=0.0,
                                                   competition_strength=1.5, execution="partitioned"),
        "one_sided_projection_backend": dict(reference_mode="image_only", strength=2.0, projection_enabled=True,
                                             orthogonal_retention=0.6, parallel_retention=0.8,
                                             expansive_retention=1.5, contractive_retention=0.2,
                                             execution="backend"),
        "provided_unguided_first_partitioned": dict(reference_mode="provided_conditioning", strength=1.0,
                                                    reference=provided, execution="partitioned",
                                                    block_selection="1-2"),
        # Positive-anchored basis and independent concept operators.
        "provided_anchored_competition_only_l2": dict(
            reference_mode="provided_conditioning", strength=1.0, reference=provided,
            normalization="correction_l2", correction_limit=1.0, execution="partitioned",
            competition_basis="positive_anchored", content_strength=0.0, competition_strength=1.0),
        "zero_anchored_mixed_gain_projection": dict(
            reference_mode="zero_conditioning", strength=1.2, competition_basis="positive_anchored",
            content_strength=0.5, competition_strength=1.5, text_attention_gain=1.3, execution="partitioned",
            projection_enabled=True, parallel_retention=0.4, expansive_retention=1.5, contractive_retention=0.3),
        "anchored_competition_with_independent_concept_content": dict(
            reference_mode="provided_conditioning", strength=1.0, reference=provided,
            competition_basis="positive_anchored", content_strength=0.0, competition_strength=1.0,
            concept=concept, concept_strength=0.25, concept_decomposition="independent",
            concept_competition_basis="symmetric", concept_content_strength=1.0,
            concept_competition_strength=0.0, normalization="correction_l2", execution="partitioned"),
        "image_only_with_independent_anchored_concept_l1": dict(
            reference_mode="image_only", strength=0.7, concept=concept, concept_strength=0.9,
            concept_decomposition="independent", concept_competition_basis="positive_anchored",
            concept_content_strength=0.7, concept_competition_strength=1.2, execution="partitioned",
            block_selection="0,2:0.5"),
        "decomposed_global_with_neutral_independent_concept": dict(
            reference_mode="zero_conditioning", strength=1.1, content_strength=0.0, competition_strength=1.0,
            concept=concept, concept_strength=0.8, concept_decomposition="independent",
            concept_competition_basis="positive_anchored", execution="partitioned",
            normalization="legacy_nag", nag_tau=2.0, nag_alpha=0.5),
        "neutral_global_with_decomposed_independent_concept_auto": dict(
            reference_mode="provided_conditioning", strength=0.6, reference=provided, concept=concept,
            concept_strength=0.7, concept_decomposition="independent",
            concept_competition_basis="positive_anchored", concept_content_strength=0.0,
            concept_competition_strength=2.0, execution="auto", text_attention_gain=0.8),
        # Continuous competition basis (interior anchors; the endpoints dispatch to the bases above).
        "provided_continuous_single_stream_l2_projection": dict(
            reference_mode="provided_conditioning", strength=2.0, reference=provided,
            normalization="correction_l2", correction_limit=1.0, execution="partitioned",
            projection_enabled=True, competition_basis="continuous", competition_anchor=0.75,
            content_strength=0.0, competition_strength=1.0),
        "zero_continuous_mixed_gain_one_sided_projection": dict(
            reference_mode="zero_conditioning", strength=1.2, competition_basis="continuous",
            competition_anchor=0.625, content_strength=0.5, competition_strength=1.5, text_attention_gain=1.3,
            execution="partitioned", projection_enabled=True, parallel_retention=0.4, expansive_retention=1.5,
            contractive_retention=0.3),
        "zero_continuous_inherited_concept_l1": dict(
            reference_mode="zero_conditioning", strength=0.9, competition_basis="continuous",
            competition_anchor=0.875, content_strength=0.0, competition_strength=1.2, concept=concept,
            concept_strength=0.6, concept_competition_basis="positive_anchored", concept_competition_anchor=0.6,
            execution="partitioned", block_selection="0,2:0.5"),
        "image_only_with_independent_continuous_concept_legacy": dict(
            reference_mode="image_only", strength=0.7, concept=concept, concept_strength=0.9,
            concept_decomposition="independent", concept_competition_basis="continuous",
            concept_competition_anchor=0.7, concept_content_strength=0.3, concept_competition_strength=1.4,
            normalization="legacy_nag", nag_tau=2.0, nag_alpha=0.5, execution="partitioned"),
        "anchored_global_with_independent_continuous_concept_none": dict(
            reference_mode="provided_conditioning", strength=1.0, reference=provided,
            competition_basis="positive_anchored", content_strength=0.0, competition_strength=1.0,
            concept=concept, concept_strength=0.5, concept_decomposition="independent",
            concept_competition_basis="continuous", concept_competition_anchor=0.55,
            concept_content_strength=0.0, concept_competition_strength=1.0, normalization="none",
            execution="auto", text_attention_gain=0.8),
    }
    for name, kwargs in cases.items():
        settings = settings_for(**kwargs)
        ours, owner = run(settings)
        refs = {}
        if settings.asag.global_contrast and settings.asag.reference_mode != "image_only":
            refs["global"] = (torch.zeros_like(positive) if settings.asag.reference_mode == "zero_conditioning"
                              else provided.expand(2, -1, -1))
        if settings.asag.concept_contrast:
            refs["concept"] = concept.expand(2, -1, -1)
        with torch.no_grad():
            expected = dense_reference(torch, inner, x, timesteps, positive, refs, settings.asag)
        error = float((ours - expected).abs().max())
        scale = float(expected.abs().max())
        assert error <= 5e-5 * max(1.0, scale), (name, error, scale)
        assert float((ours - native).abs().max()) > 1e-4 * scale, (name, "ASAG had no effect")
        owner.verify()
        s = owner.stats
        assert s.forwards == s.active_forwards == 1 and s.guided_attention_calls == blocks, (name, s)
        results[name] = {"max_abs_vs_dense_reference": error, "output_scale": scale,
                         "execution": s.executions, "corrected": s.image_correction_calls,
                         "reference_calls": s.reference_attention_calls,
                         "partition_calls": s.partition_attention_calls}
    assert results["image_only_backend_l1"]["execution"] == ("backend",)
    assert results["image_only_partitioned_l1"]["execution"] == ("partitioned",)
    # Backend image_only: one positive and one image-only call per block, nothing appended.
    assert results["image_only_backend_l1"]["reference_calls"] == blocks
    assert results["image_only_backend_l1"]["partition_calls"] == 0

    # Reference operators: runtime equivalences of the basis and concept controls.
    anchored = dict(competition_basis="positive_anchored", content_strength=0.0, competition_strength=1.0)
    provided_ref = dict(reference_mode="provided_conditioning", reference=provided)
    # (a) The basis changes the competition-only operator (it is not a relabeling).
    sym_out, _ = run(settings_for(strength=1.0, execution="partitioned", content_strength=0.0, **provided_ref))
    anc_out, anc_owner = run(settings_for(strength=1.0, execution="partitioned", **provided_ref, **anchored))
    assert float((sym_out - anc_out).abs().max()) > 1e-4 * float(sym_out.abs().max())
    # (b) Neutral weights: both bases are the undecomposed contrast, bitwise.
    for kwargs in (dict(strength=1.0, **provided_ref), dict(reference_mode="zero_conditioning", strength=1.4,
                                                            concept=concept, concept_strength=0.6)):
        neutral_sym, so = run(settings_for(execution="partitioned", **kwargs))
        neutral_anc, ao = run(settings_for(execution="partitioned", competition_basis="positive_anchored",
                                           concept_decomposition="independent",
                                           concept_competition_basis="positive_anchored", **kwargs))
        assert torch.equal(neutral_sym, neutral_anc), kwargs
        assert so.plan.global_operator is None and ao.plan.global_operator is None
    # (c) Independent concept fields equal to the inherited ones reproduce inherit, bitwise.
    shared = dict(reference_mode="zero_conditioning", strength=1.0, concept=concept, concept_strength=0.7,
                  competition_basis="positive_anchored", content_strength=0.4, competition_strength=1.3,
                  execution="partitioned")
    inherited, _ = run(settings_for(**shared))
    independent, _ = run(settings_for(concept_decomposition="independent",
                                      concept_competition_basis="positive_anchored", concept_content_strength=0.4,
                                      concept_competition_strength=1.3, **shared))
    assert torch.equal(inherited, independent)
    # (d) A provided global reference alone equals the same conditioning as the concept alone at equal
    # strength and operator (the empirical witness, here as an exact runtime identity).
    for operator in (dict(), anchored, dict(competition_basis="symmetric", content_strength=0.6,
                                            competition_strength=1.4)):
        global_alone, _ = run(settings_for(strength=0.9, execution="partitioned", **provided_ref, **operator))
        concept_operator = {("concept_" + k if k != "competition_basis" else "concept_competition_basis"): v
                            for k, v in operator.items()}
        concept_alone, _ = run(settings_for(reference_mode="image_only", strength=0.0, concept=provided,
                                            concept_strength=0.9, execution="partitioned",
                                            concept_decomposition="independent", **concept_operator))
        assert torch.equal(global_alone, concept_alone), operator
    # (e) Identical positive and reference conditioning: zero contrast up to partition rounding.
    for operator in (dict(), anchored, dict(content_strength=1.0, competition_strength=0.0,
                                            competition_basis="positive_anchored")):
        same_out, same_owner = run(settings_for(reference_mode="provided_conditioning", reference=pos_entry,
                                                strength=1.0, execution="partitioned", normalization="none",
                                                diagnostics=True, **operator))
        baseline_out, _ = run(settings_for(strength=0.0, text_attention_gain=1.0 + 1e-6, execution="partitioned"))
        d = dict(zip(ops.DIAG_FIELDS, same_owner.stats.diagnostics.cpu().tolist()))
        correction = math.sqrt(d["correction_sq"] / d["correction_elements"])
        assert correction <= 1e-5 * math.sqrt(d["base_sq"] / d["elements"]), (operator, correction)
        assert float((same_out - native).abs().max()) <= 1e-4 * float(native.abs().max()), operator
    # (f) Diagnostics never change the new operators' outputs; reports are reference-specific.
    for name in ("anchored_competition_with_independent_concept_content",
                 "image_only_with_independent_anchored_concept_l1", "provided_anchored_competition_only_l2"):
        plain, _ = run(settings_for(**cases[name]))
        traced, owner = run(settings_for(**dict(cases[name], diagnostics=True)))
        assert torch.equal(plain, traced), name
        report = owner.describe_diagnostics()
        d = dict(zip(ops.DIAG_FIELDS, owner.stats.diagnostics.cpu().tolist()))
        cfg = owner.asag
        for kind, active in (("global", cfg.global_contrast), ("concept", cfg.concept_contrast)):
            prefix = kind + "_ref_"
            assert (d[prefix + "contributions"] > 0) == active, (name, kind)
            assert (f"{kind}_reference[" in report) == active, report
            if active and (kind == "concept" or cfg.reference_mode != "image_only"):
                assert d[prefix + "mass_samples"] > 0 and d[prefix + "weighted_elements"] > 0
                total = d[prefix + "diff_positive"] + d[prefix + "diff_negative"] + d[prefix + "diff_zero"]
                assert total == d[prefix + "mass_samples"]
        assert (d["joint_elements"] > 0) == (cfg.global_contrast and cfg.concept_contrast), name
        if "basis=positive_anchored content=0 competition=1" in report:
            assert "extrapolated_coefficient" in report and "symmetric_competition_rms" in report, report
        results.setdefault("reference_diagnostics", []).append(report)
    # (g) Inactive references and dormant settings add no streams, calls or partition requirements.
    dormant, dormant_owner = run(settings_for(reference_mode="zero_conditioning", strength=1.0, execution="auto",
                                              competition_basis="positive_anchored",
                                              concept_decomposition="independent",
                                              concept_competition_basis="positive_anchored",
                                              concept_content_strength=0.0, concept_competition_strength=2.0))
    plain_zero, plain_owner = run(settings_for(reference_mode="zero_conditioning", strength=1.0, execution="auto"))
    assert torch.equal(dormant, plain_zero)
    assert dormant_owner.stats.executions == plain_owner.stats.executions
    assert dormant_owner.plan.global_operator is None and dormant_owner.plan.concept_operator is None
    assert not dormant_owner.plan.needs_partitions
    assert [k for k, _ in dormant_owner.references] == ["global"]
    assert dormant_owner.stats.reference_attention_calls == plain_owner.stats.reference_attention_calls
    zero_global, zg_owner = run(settings_for(reference_mode="zero_conditioning", strength=1.0, content_strength=0.0,
                                             competition_strength=0.0, concept=concept, concept_strength=0.8,
                                             concept_decomposition="independent", execution="partitioned"))
    assert [k for k, _ in zg_owner.references] == ["concept"]
    # (h) Mixed requirements: a decomposed independent concept alone makes auto partitioned; backend rejects it.
    mixed = dict(reference_mode="zero_conditioning", strength=1.0, concept=concept, concept_strength=0.5,
                 concept_decomposition="independent", concept_content_strength=0.0)
    _, mixed_owner = run(settings_for(execution="auto", **mixed))
    assert mixed_owner.stats.executions == ("partitioned",) and mixed_owner.plan.global_operator is None
    assert mixed_owner.plan.needs_partitions and mixed_owner.plan.concept_operator is not None
    try:
        settings_for(execution="backend", **mixed)
    except asag.ASAGUnsupported as exc:
        assert "concept content/competition weights" in str(exc), exc
    else:
        raise AssertionError("backend execution accepted a decomposed concept contrast")
    # (i) Continuous basis: endpoints run the existing bases bitwise (outputs, diagnostics, call counts).
    for endpoint, basis in ((0.5, "symmetric"), (1.0, "positive_anchored")):
        for weights in (dict(content_strength=0.0, competition_strength=1.0),
                        dict(content_strength=0.6, competition_strength=1.4)):
            common = dict(strength=1.0, execution="partitioned", diagnostics=True, concept=concept,
                          concept_strength=0.5, concept_decomposition="independent",
                          concept_content_strength=0.0, **provided_ref, **weights)
            old_out, old_owner = run(settings_for(competition_basis=basis, concept_competition_basis=basis, **common))
            new_out, new_owner = run(settings_for(competition_basis="continuous", competition_anchor=endpoint,
                                                  concept_competition_basis="continuous",
                                                  concept_competition_anchor=endpoint, **common))
            assert torch.equal(old_out, new_out), (basis, weights)
            assert torch.equal(old_owner.stats.diagnostics, new_owner.stats.diagnostics), (basis, weights)
            assert old_owner.stats.partition_attention_calls == new_owner.stats.partition_attention_calls
            assert new_owner.plan.global_operator.basis == basis and new_owner.plan.global_operator.anchor is None
    # (j) Diagnostics never change continuous outputs; the report labels the generalized coefficients.
    for name in ("provided_continuous_single_stream_l2_projection",
                 "image_only_with_independent_continuous_concept_legacy"):
        plain, _ = run(settings_for(**cases[name]))
        traced, owner = run(settings_for(**dict(cases[name], diagnostics=True)))
        assert torch.equal(plain, traced), name
        report = owner.describe_diagnostics()
        assert "basis=continuous" in report and "anchor=" in report, report
        assert "mixture_coefficients(this_reference" in report and "extrapolated_coefficient" not in report, report
        assert "symmetric_competition_rms" in report and "positive_anchored_competition_rms" in report, report
        results.setdefault("continuous_diagnostics", []).append(report)
    # (k) Dual-stream hybrid (the same conditioning as an anchored global reference plus an independent
    # symmetric concept, competition-only, u = v = 1) versus one continuous reference at strength u + v = 2 and
    # anchor (u + v/2)/(u + v) = 0.75, after the shared projection and bound. The two reference streams are
    # identical tensors, so the summed corrections agree algebraically; the paths are not bitwise identical
    # (different summation order), and the single stream halves the reference work.
    hybrid_counts = {}
    for label, extra in (("l2_projection", dict(normalization="correction_l2", correction_limit=1.0,
                                                projection_enabled=True)),
                         ("l2_clipped_one_sided", dict(normalization="correction_l2", correction_limit=0.05,
                                                       projection_enabled=True, parallel_retention=0.5,
                                                       expansive_retention=1.5, contractive_retention=0.3)),
                         ("l1_blocks", dict(normalization="correction_l1", correction_limit=0.1,
                                            block_selection="0,2:0.5")),
                         ("legacy_nag", dict(normalization="legacy_nag", nag_tau=1.5, nag_alpha=0.5)),
                         ("none", dict(normalization="none")),
                         ("linear_decay_schedule", dict(normalization="correction_l2", correction_limit=0.1,
                                                        sigma_schedule="linear_decay", sigma_start=0.9,
                                                        sigma_end=0.5))):
        arm_a = settings_for(reference_mode="provided_conditioning", reference=provided, strength=1.0,
                             competition_basis="positive_anchored", content_strength=0.0, competition_strength=1.0,
                             concept=provided, concept_strength=1.0, concept_decomposition="independent",
                             concept_competition_basis="symmetric", concept_content_strength=0.0,
                             concept_competition_strength=1.0, execution="partitioned", **extra)
        arm_b = settings_for(reference_mode="provided_conditioning", reference=provided, strength=2.0,
                             competition_basis="continuous", competition_anchor=0.75, content_strength=0.0,
                             competition_strength=1.0, execution="partitioned", **extra)
        out_a, owner_a = run(arm_a)
        out_b, owner_b = run(arm_b)
        refs = {"global": provided.expand(2, -1, -1)}
        with torch.no_grad():
            expected = dense_reference(torch, inner, x, timesteps, positive, refs, arm_b.asag,
                                       weight=owner_b.stats.weight_max)
            expected_a = dense_reference(torch, inner, x, timesteps, positive,
                                         dict(refs, concept=provided.expand(2, -1, -1)), arm_a.asag,
                                         weight=owner_a.stats.weight_max)
        assert owner_a.stats.weight_max == owner_b.stats.weight_max
        scale = float(expected.abs().max())
        assert float((expected - expected_a).abs().max()) <= 1e-9 * scale, label  # FP64: algebraic identity
        diff = float((out_a - out_b).abs().max())
        assert diff <= 5e-5 * scale and float((out_b - expected).abs().max()) <= 5e-5 * scale, (label, diff)
        assert float((out_b - native).abs().max()) > 1e-4 * scale, label
        sa, sb = owner_a.stats, owner_b.stats
        assert [k for k, _ in owner_a.references] == ["global", "concept"]
        assert [k for k, _ in owner_b.references] == ["global"]
        guided = sum(1 for v in parse(arm_b.asag.block_selection, blocks) if v > 0)
        assert (sa.reference_propagations, sb.reference_propagations) == (2 * blocks, blocks), (sa, sb)
        assert (sa.reference_attention_calls, sb.reference_attention_calls) == (2 * guided, guided), (sa, sb)
        # Guided block: image + positive text + 3 per reference; unguided block: the 2 reference-row
        # partitions that advance each stream.
        partitions = [(2 + 3 * r) * guided + 2 * r * (blocks - guided) for r in (2, 1)]
        assert [sa.partition_attention_calls, sb.partition_attention_calls] == partitions, (sa, sb)
        hybrid_counts[label] = {"max_abs_dual_vs_single": diff, "output_scale": scale,
                                "reference_propagations": (sa.reference_propagations, sb.reference_propagations),
                                "partition_attention_calls": (sa.partition_attention_calls,
                                                              sb.partition_attention_calls)}
    results["dual_hybrid_vs_continuous"] = hybrid_counts
    # (l) anchored_fast_path arms on the same operator and conditioning. A: off (original); B: lse_only
    # (value-free reference LSE); C: arithmetic_only (shared T - I direction); D: auto (both).
    # C is bitwise A and D bitwise B (the shared direction holds the same values); B and D change only the
    # kernel that computes the reference LSE, so they agree with A and the dense reference within FP32 rounding.
    anchored_competition = dict(content_strength=0.0, competition_strength=1.0)
    fast_cases = {
        "production_continuous_anchor_1_l2_projection": (dict(
            reference_mode="provided_conditioning", reference=provided, strength=2.0, normalization="correction_l2",
            correction_limit=1.0, projection_enabled=True, competition_basis="continuous", competition_anchor=1.0,
            **anchored_competition), ("global",)),
        "anchored_clipped_l1_blocks_gain": (dict(
            reference_mode="zero_conditioning", strength=1.5, normalization="correction_l1", correction_limit=0.05,
            text_attention_gain=1.3, block_selection="0,2:0.5", competition_basis="positive_anchored",
            competition_strength=1.7, content_strength=0.0), ("global",)),
        "two_anchored_references_legacy": (dict(
            reference_mode="provided_conditioning", reference=provided, strength=1.0, concept=concept,
            concept_strength=0.8, competition_basis="positive_anchored", normalization="legacy_nag", nag_tau=1.5,
            nag_alpha=0.5, **anchored_competition), ("global", "concept")),
        "anchored_global_with_symmetric_concept_none": (dict(
            reference_mode="provided_conditioning", reference=provided, strength=1.0, concept=concept,
            concept_strength=0.6, concept_decomposition="independent", concept_competition_basis="symmetric",
            concept_content_strength=0.0, competition_basis="positive_anchored", normalization="none",
            one_sided=None, **anchored_competition), ("global",)),
        "image_only_with_anchored_concept_one_sided": (dict(
            reference_mode="image_only", strength=0.7, concept=concept, concept_strength=0.9,
            concept_decomposition="independent", concept_competition_basis="positive_anchored",
            concept_content_strength=0.0, concept_competition_strength=1.2, projection_enabled=True,
            parallel_retention=0.5, expansive_retention=1.5, contractive_retention=0.3), ("concept",)),
    }
    fast_results = {}
    for name, (kwargs, eligible) in fast_cases.items():
        kwargs = {k: v for k, v in kwargs.items() if k != "one_sided"}
        arms = {}
        for arm, mode in (("A", "off"), ("B", "lse_only"), ("C", "arithmetic_only"), ("D", "auto")):
            out, owner = run(settings_for(execution="partitioned", anchored_fast_path=mode, **kwargs))
            owner.verify()
            arms[arm] = (out, owner.stats)
        (a_out, sa), (b_out, sb), (c_out, sc), (d_out, sd) = (arms[k] for k in "ABCD")
        assert torch.equal(a_out, c_out), name
        assert torch.equal(b_out, d_out), name
        cfg = settings_for(execution="partitioned", **kwargs).asag
        refs = {}
        if cfg.global_contrast and cfg.reference_mode != "image_only":
            refs["global"] = (torch.zeros_like(positive) if cfg.reference_mode == "zero_conditioning"
                              else provided.expand(2, -1, -1))
        if cfg.concept_contrast:
            refs["concept"] = concept.expand(2, -1, -1)
        with torch.no_grad():
            expected = dense_reference(torch, inner, x, timesteps, positive, refs, cfg)
        scale = float(expected.abs().max())
        a_err = float((a_out - expected).abs().max())
        b_err = float((b_out - expected).abs().max())
        ab = float((a_out - b_out).abs().max())
        assert a_err <= 5e-5 * scale and b_err <= 5e-5 * scale and ab <= 5e-5 * scale, (name, a_err, b_err, ab)
        guided = [w > 0 for w in parse(cfg.block_selection, blocks)]
        text_refs = len(refs)
        calls = {k: sum(guided) for k in eligible}
        lse_calls = sum(calls.values())
        for st in (sa, sb, sc, sd):
            assert (st.reference_propagations, st.reference_attention_calls, st.partition_attention_calls) == (
                sa.reference_propagations, sa.reference_attention_calls, sa.partition_attention_calls), name
        assert (sa.reference_lse_only_calls, sa.reference_full_output_calls, sa.shared_direction_terms) == (0, 0, 0)
        text_calls = text_refs * sum(guided)
        assert (sb.reference_lse_only_calls, sb.reference_full_output_calls, sb.shared_direction_terms) == (
            lse_calls, text_calls - lse_calls, 0), (name, sb)
        assert (sc.reference_lse_only_calls, sc.reference_full_output_calls, sc.shared_direction_terms) == (
            0, text_calls, lse_calls), (name, sc)
        assert (sd.reference_lse_only_calls, sd.reference_full_output_calls, sd.shared_direction_terms) == (
            lse_calls, text_calls - lse_calls, lse_calls), (name, sd)
        fast_results[name] = {"max_abs_off_vs_lse_only": ab, "off_vs_dense": a_err, "lse_only_vs_dense": b_err,
                              "output_scale": scale, "lse_only_calls": sd.reference_lse_only_calls,
                              "full_output_calls": sd.reference_full_output_calls}
    # Ineligible operators: auto changes nothing (bitwise) and computes every reference with its value output.
    for kwargs in (dict(competition_basis="symmetric", **anchored_competition),
                   dict(competition_basis="continuous", competition_anchor=0.875, **anchored_competition),
                   dict(competition_basis="positive_anchored", content_strength=0.4, competition_strength=1.0),
                   dict(competition_basis="positive_anchored", diagnostics=True, **anchored_competition),
                   dict()):
        common = dict(reference_mode="provided_conditioning", reference=provided, strength=1.0,
                      execution="partitioned", **kwargs)
        off_out, _ = run(settings_for(**common))
        auto_out, auto_owner = run(settings_for(anchored_fast_path="auto", **common))
        assert torch.equal(off_out, auto_out), kwargs
        st = auto_owner.stats
        assert st.reference_lse_only_calls == st.shared_direction_terms == 0, kwargs
        assert st.reference_full_output_calls == st.reference_attention_calls == blocks, kwargs
        for strict in ("required", "lse_only", "arithmetic_only"):
            try:
                settings_for(anchored_fast_path=strict, **common)
            except asag.ASAGUnsupported as exc:
                assert "anchored_fast_path=" + strict in str(exc), exc
            else:
                raise AssertionError(f"{strict} accepted an ineligible operator {kwargs}")
    # Without a qualified LSE-only kernel: auto falls back to the full-output partition (bitwise the
    # arithmetic_only arm), and the strict modes raise before any output.
    production = fast_cases["production_continuous_anchor_1_l2_projection"][0]
    original_lse_only = ops.lse_only_kernel
    ops.lse_only_kernel = lambda *a, **k: (None, ("stand-in: no LSE-only kernel",))
    try:
        fallback, fb_owner = run(settings_for(execution="partitioned", anchored_fast_path="auto", **production))
        arithmetic, _ = run(settings_for(execution="partitioned", anchored_fast_path="arithmetic_only", **production))
        assert torch.equal(fallback, arithmetic)
        assert (fb_owner.stats.reference_lse_only_calls, fb_owner.stats.reference_full_output_calls) == (0, blocks)
        for strict in ("required", "lse_only"):
            try:
                run(settings_for(execution="partitioned", anchored_fast_path=strict, **production))
            except nag.Krea2NAGUnsupported as exc:
                assert "no qualified LSE-only reference kernel" in str(exc) and "stand-in" in str(exc), exc
            else:
                raise AssertionError(f"{strict} ran without an LSE-only kernel")
    finally:
        ops.lse_only_kernel = original_lse_only
    results["anchored_fast_path"] = fast_results
    results["reference_operator_equivalences"] = "ok"

    # Lazy zero reference (no positive at installation) equals the snapshotted one.
    zero = settings_for(reference_mode="zero_conditioning", strength=1.0, execution="partitioned")
    eager, eager_owner = run(zero)
    lazy, lazy_owner = run(zero, with_positive=False)
    assert eager_owner.negative_tokens == 3 and lazy_owner.negative_tokens == 0
    assert torch.equal(eager, lazy)

    # Backend and partitioned execution agree (exact recombination, other reduction order).
    for kwargs in (dict(reference_mode="zero_conditioning", strength=1.3),
                   dict(reference_mode="image_only", strength=1.3, projection_enabled=True, parallel_retention=0.2)):
        a, _ = run(settings_for(execution="backend", **kwargs))
        b_, _ = run(settings_for(execution="partitioned", **kwargs))
        assert float((a - b_).abs().max()) <= 2e-5 * float(a.abs().max()), kwargs

    # partitioned_int8: only the image-key partition changes kernel. Stand-ins
    # replace Comfy Kitchen (no CUDA here): (1) the exact CPU kernel under
    # another name must reproduce partitioned bitwise and see only square
    # image x image problems; (2) an INT8-like kernel (per-row INT8 Q/K/V,
    # u8 probabilities) stays close to partitioned; (3) without a qualified
    # INT8 kernel the explicit mode is an error, never a silent fallback.
    exact_kernel = ops.lse_kernel(x.device, x.dtype, inner.blocks[0].attn.headdim)[0]
    image_tokens_now = (x.shape[-2] // inner.patch) * (x.shape[-1] // inner.patch)
    seen = []

    def spy(q, k, v, scale):
        seen.append((q.shape[2], k.shape[2]))
        return exact_kernel.function(q, k, v, scale)

    def quantize_rows(t):
        step = t.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127.0
        return (t / step).round().clamp(-127, 127) * step

    def int8_like(q, k, v, scale):
        logits = torch.matmul(quantize_rows(q.float()), quantize_rows(k.float()).transpose(-1, -2)) * scale
        m = logits.amax(-1, keepdim=True)
        probs = ((logits - m).exp() * 255.0).round() / 255.0
        d = probs.sum(-1)
        vq = quantize_rows(v.float().transpose(-1, -2)).transpose(-1, -2)
        return (torch.matmul(probs, vq) / d.unsqueeze(-1)).to(q.dtype), d.log() + m.squeeze(-1)

    int8_cases = (dict(reference_mode="zero_conditioning", strength=1.5, content_strength=0.5,
                       competition_strength=2.0, text_attention_gain=1.3),
                  dict(reference_mode="provided_conditioning", strength=0.8, reference=provided, concept=concept,
                       concept_strength=0.6, competition_strength=1.5, projection_enabled=True,
                       parallel_retention=0.4),
                  dict(reference_mode="image_only", strength=2.0, correction_limit=0.5),
                  # Reference operators: anchored competition-only (production-like
                  # L2 bound), and anchored global with an independent concept content.
                  dict(reference_mode="provided_conditioning", strength=1.0, reference=provided,
                       normalization="correction_l2", content_strength=0.0, competition_strength=1.0,
                       competition_basis="positive_anchored"),
                  dict(reference_mode="zero_conditioning", strength=1.0, normalization="correction_l2",
                       content_strength=0.0, competition_basis="positive_anchored", concept=concept,
                       concept_strength=0.7, concept_decomposition="independent",
                       concept_competition_basis="symmetric", concept_content_strength=1.0,
                       concept_competition_strength=0.0),
                  # Continuous basis: the single-stream production configuration, and an
                  # anchored global with an independent continuous concept.
                  dict(reference_mode="provided_conditioning", strength=2.0, reference=provided,
                       normalization="correction_l2", projection_enabled=True, content_strength=0.0,
                       competition_basis="continuous", competition_anchor=0.75),
                  dict(reference_mode="zero_conditioning", strength=1.0, content_strength=0.0,
                       competition_basis="positive_anchored", concept=concept, concept_strength=0.7,
                       concept_decomposition="independent", concept_competition_basis="continuous",
                       concept_competition_anchor=0.625, concept_content_strength=0.5,
                       concept_competition_strength=1.5))
    original_int8_kernel = ops.int8_lse_kernel
    try:
        for kwargs in int8_cases:
            reference_out, _ = run(settings_for(execution="partitioned", **kwargs))
            ops.int8_lse_kernel = lambda *a, **k: (ops.LSEKernel("spy_exact", spy), ())
            seen.clear()
            same, owner = run(settings_for(execution="partitioned_int8", **kwargs))
            assert torch.equal(same, reference_out), kwargs
            s = owner.stats
            assert s.executions == ("partitioned_int8",) and s.quantized_partition_calls == blocks, s
            assert seen and all(lq == lk == image_tokens_now for lq, lk in seen), seen
            ops.int8_lse_kernel = lambda *a, **k: (ops.LSEKernel("int8_like", int8_like), ())
            approx, _ = run(settings_for(execution="partitioned_int8", **kwargs))
            scale = float(reference_out.abs().max())
            deviation = float((approx - reference_out).abs().max())
            effect = float((reference_out - native).abs().max())
            assert 0.0 < deviation <= 0.05 * scale and deviation < effect, (kwargs, deviation, effect, scale)
            results.setdefault("partitioned_int8_like_rel_max_dev", []).append(deviation / scale)
        # Dual-stream hybrid versus single continuous stream with both arms on partitioned_int8 (the
        # production route), with the exact and the quantizing INT8-like image-key kernels.
        hybrid_common = dict(reference_mode="provided_conditioning", reference=provided, content_strength=0.0,
                             competition_strength=1.0, normalization="correction_l2", correction_limit=1.0,
                             projection_enabled=True, execution="partitioned_int8")
        dual_int8 = dict(hybrid_common, strength=1.0, competition_basis="positive_anchored", concept=provided,
                         concept_strength=1.0, concept_decomposition="independent",
                         concept_competition_basis="symmetric", concept_content_strength=0.0,
                         concept_competition_strength=1.0)
        single_int8 = dict(hybrid_common, strength=2.0, competition_basis="continuous", competition_anchor=0.75)
        exact_single, _ = run(settings_for(**dict(single_int8, execution="partitioned")))
        for label, kernel in (("exact", ops.LSEKernel("spy_exact", spy)), ("int8_like", ops.LSEKernel("int8_like", int8_like))):
            ops.int8_lse_kernel = lambda *a, k_=kernel, **kw: (k_, ())
            out_a, owner_a = run(settings_for(**dual_int8))
            out_b, owner_b = run(settings_for(**single_int8))
            sa, sb = owner_a.stats, owner_b.stats
            assert sa.executions == sb.executions == ("partitioned_int8",), (sa, sb)
            assert sa.quantized_partition_calls == sb.quantized_partition_calls == blocks, (sa, sb)
            assert (sa.reference_propagations, sb.reference_propagations) == (2 * blocks, blocks), (sa, sb)
            assert (sa.reference_attention_calls, sb.reference_attention_calls) == (2 * blocks, blocks), (sa, sb)
            assert (sa.partition_attention_calls, sb.partition_attention_calls) == (8 * blocks, 5 * blocks), (sa, sb)
            scale = float(exact_single.abs().max())
            diff = float((out_a - out_b).abs().max())
            assert diff <= 5e-5 * scale, (label, diff, scale)
            if label == "exact":
                assert torch.equal(out_b, exact_single)
            else:
                assert float((out_b - exact_single).abs().max()) > 10 * diff, (label, diff)
            results.setdefault("int8_dual_vs_single_max_abs", {})[label] = diff
        # anchored_fast_path arms on partitioned_int8 (production operator: continuous anchor 1,
        # competition only, L2, neutral projection). The INT8 image-key partition is unchanged by the arms:
        # same quantized call count, and with the exact stand-in C == A and D == B bitwise.
        production_int8 = dict(reference_mode="provided_conditioning", reference=provided, strength=2.0,
                               content_strength=0.0, competition_strength=1.0, competition_basis="continuous",
                               competition_anchor=1.0, normalization="correction_l2", correction_limit=1.0,
                               projection_enabled=True, execution="partitioned_int8")
        for label, kernel in (("exact", ops.LSEKernel("spy_exact", spy)),
                              ("int8_like", ops.LSEKernel("int8_like", int8_like))):
            ops.int8_lse_kernel = lambda *a, k_=kernel, **kw: (k_, ())
            arm_out = {}
            for arm, mode in (("A", "off"), ("B", "lse_only"), ("C", "arithmetic_only"), ("D", "auto")):
                seen.clear()
                out, owner = run(settings_for(anchored_fast_path=mode, **production_int8))
                st = owner.stats
                assert st.executions == ("partitioned_int8",) and st.quantized_partition_calls == blocks, (arm, st)
                assert st.partition_attention_calls == 5 * blocks and st.reference_propagations == blocks, (arm, st)
                lse_calls = blocks if arm in "BD" else 0
                assert st.reference_lse_only_calls == lse_calls, (arm, st)
                assert st.shared_direction_terms == (blocks if arm in "CD" else 0), (arm, st)
                if label == "exact":
                    assert seen and all(lq == lk == image_tokens_now for lq, lk in seen), seen
                arm_out[arm] = out
            assert torch.equal(arm_out["A"], arm_out["C"]) and torch.equal(arm_out["B"], arm_out["D"]), label
            difference = float((arm_out["A"] - arm_out["B"]).abs().max())
            assert difference <= 5e-5 * float(arm_out["A"].abs().max()), (label, difference)
            results.setdefault("int8_fast_path_off_vs_lse_only_max_abs", {})[label] = difference
        ops.int8_lse_kernel = lambda *a, **k: (None, ("stand-in: no LSE-capable Comfy Kitchen",))
        try:
            run(settings_for(execution="partitioned_int8", **int8_cases[0]))
        except nag.Krea2NAGUnsupported as exc:
            assert "partitioned_int8 is unavailable" in str(exc) and "stand-in" in str(exc), exc
        else:
            raise AssertionError("partitioned_int8 ran without a qualified INT8 kernel")
    finally:
        ops.int8_lse_kernel = original_int8_kernel

    # legacy_nag preset == legacy NAG with a ConditioningZeroOut negative, bitwise.
    for phi, tau, alpha in ((2.0, 3.0, 0.25), (6.0, 1.2, 1.0)):
        legacy_settings = nag.NAGSettings(scale=phi, tau=tau, alpha=alpha)
        options = {}
        legacy_owner = nag.install(options, model, legacy_settings, [[torch.zeros_like(pos_entry), {}]], "planner")
        trans = dict(options["transformer_options"], sigmas=torch.full((2,), .7), cond_or_uncond=[0])
        with torch.no_grad():
            legacy_out = inner(x, timesteps, positive, transformer_options=trans)
        cfg = asag.build_config("legacy_nag", strength=phi, nag_tau=tau, nag_alpha=alpha,
                                correction_limit=1.0, orthogonal_retention=1.0, parallel_retention=1.0,
                                text_residual_blocks="all", diagnostics=False)
        preset_out, preset_owner = run(nag.NAGSettings(scale=phi, tau=tau, alpha=alpha, asag=cfg))
        assert torch.equal(preset_out, legacy_out), (phi, tau, alpha)
        diag_cfg = asag.build_config("legacy_nag", strength=phi, nag_tau=tau, nag_alpha=alpha, diagnostics=True)
        diag_out, diag_owner = run(nag.NAGSettings(asag=diag_cfg))
        assert torch.equal(diag_out, legacy_out), "diagnostics changed the output"
        assert "baseline_rms" in diag_owner.describe_diagnostics()
        assert preset_owner.stats.guided_attention_calls == legacy_owner.stats.guided_attention_calls == blocks
    results["legacy_preset_bitwise"] = True

    # Diagnostics never change outputs; report fields come from the executed partitions.
    for kwargs in (dict(reference_mode="image_only", strength=1.0, text_attention_gain=1.4, execution="partitioned",
                        projection_enabled=True, parallel_retention=0.5),
                   dict(reference_mode="zero_conditioning", strength=1.0, execution="backend")):
        plain, _ = run(settings_for(**kwargs))
        traced, owner = run(settings_for(diagnostics=True, **kwargs))
        assert torch.equal(plain, traced), kwargs
        report = owner.describe_diagnostics()
        assert "pooled_correction_rms" in report and "clip_fraction" in report
        assert ("text_mass_native" in report) == (kwargs["execution"] == "partitioned"), report
        d = dict(zip(ops.DIAG_FIELDS, owner.stats.diagnostics.cpu().tolist()))
        # Every guided element here is corrected and has a measured native baseline.
        assert d["correction_elements"] == d["total_elements"] == d["global_elements"] == d["elements"] > 0, d
        assert d["rebalanced_elements"] == (d["elements"] if kwargs.get("text_attention_gain") else 0), d
        assert d["unmeasured_native_elements"] == 0, d
        results.setdefault("diagnostics", []).append(report)

    # Native text rows: block 0 sees identical positive text rows; text residual scales them exactly.
    captured = []
    hook = inner.blocks[0].attn.wo.register_forward_pre_hook(lambda m, a: captured.append(a[0].clone()))
    try:
        with torch.no_grad():
            inner(x, timesteps, positive, transformer_options={"sigmas": torch.full((2,), .7)})
        run(settings_for(reference_mode="image_only", strength=3.0, execution="backend"))
        run(settings_for(reference_mode="image_only", strength=3.0, execution="partitioned"))
        run(settings_for(reference_mode="zero_conditioning", strength=3.0, execution="partitioned"))
        run(settings_for(strength=0.0, text_residual_strength=0.4, execution="backend"))
        run(settings_for(reference_mode="image_only", strength=3.0, execution="backend", block_selection="1-2"))
    finally:
        hook.remove()
    p = 3
    native0 = captured[0]
    assert torch.equal(captured[1][:, :p], native0[:, :p])
    for other in captured[2:4]:
        torch.testing.assert_close(other[:, :p], native0[:, :p], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(captured[4][:, :p], native0[:, :p] * 1.4, rtol=1e-6, atol=1e-7)
    assert torch.equal(captured[4][:, p:], native0[:, p:])  # image rows untouched by text residual
    assert torch.equal(captured[5], native0)  # block 0 unselected: native attention exactly
    assert not torch.equal(captured[1][:, p:], native0[:, p:])

    # A selected per-block backend is kept by auto; partitioned uses it only for positive text rows.
    import comfy.ldm.modules.attention as attention_module
    import types as _types
    spied = []

    def spy(q, k, v, heads, **kwargs):
        spied.append((q.shape[2], k.shape[2]))
        return attention_module.attention_pytorch(q, k, v, heads, **kwargs)

    block = inner.blocks[1].attn
    # A rectangular, order-sensitive per-block route (Comfy Kitchen INT8 capabilities).
    object.__setattr__(block, "comfy_attention", _types.SimpleNamespace(function=spy, method="comfy_kitchen_int8"))
    try:
        image_tokens = (6 // 2) * (10 // 2)
        _, owner = run(settings_for(reference_mode="image_only", strength=1.0, execution="auto"))
        assert owner.stats.executions == ("backend",), owner.stats.executions
        assert spied == [(3 + image_tokens, 3 + image_tokens), (image_tokens, image_tokens)], spied
        spied.clear()
        _, owner = run(settings_for(reference_mode="image_only", strength=1.0, execution="partitioned"))
        assert owner.stats.executions == ("partitioned",) and spied == [(3, 3 + image_tokens)], spied
        spied.clear()
        _, owner = run(settings_for(reference_mode="image_only", strength=1.0, text_attention_gain=1.2))
        assert owner.stats.executions == ("partitioned",), owner.stats.executions
    finally:
        object.__delattr__(block, "comfy_attention")

    # Route fixtures on every block. A square-only backend (Comfy Kitchen Sol
    # capabilities) rejects unequal query/key lengths and masks; a rectangular
    # order-sensitive backend (Comfy Kitchen INT8 capabilities) records context
    # layouts and applies additive key biases with SDPA semantics.
    pytorch_attention = attention_module.attention_pytorch
    log = []

    def square_only(q, k, v, heads, **kwargs):
        if q.shape[2] != k.shape[2] or kwargs.get("mask") is not None:
            raise AssertionError(f"square-only backend received {tuple(q.shape)} x {tuple(k.shape)}")
        log.append(("square", q.shape[2]))
        return pytorch_attention(q, k, v, heads, **kwargs)

    def kitchen_like(q, k, v, heads, **kwargs):
        opts = kwargs.get("transformer_options") or {}
        log.append((q.shape[2], k.shape[2], tuple(opts.get("img_slice", ())), kwargs.get("mask") is not None))
        return pytorch_attention(q, k, v, heads, **kwargs)

    def with_routes(method, fn, body):
        saved = [b.attn.__dict__.get("comfy_attention", _MISSING) for b in inner.blocks]
        for b in inner.blocks:
            object.__setattr__(b.attn, "comfy_attention", _types.SimpleNamespace(function=fn, method=method))
        try:
            return body()
        finally:
            for b, old in zip(inner.blocks, saved):
                if old is _MISSING:
                    object.__delattr__(b.attn, "comfy_attention")
                else:
                    object.__setattr__(b.attn, "comfy_attention", old)

    def check_dense(name, kwargs, out):
        cfg = settings_for(**kwargs).asag
        refs = {}
        if cfg.global_contrast and cfg.reference_mode != "image_only":
            refs["global"] = (torch.zeros_like(positive) if cfg.reference_mode == "zero_conditioning"
                              else provided.expand(2, -1, -1))
        if cfg.concept_contrast:
            refs["concept"] = concept.expand(2, -1, -1)
        with torch.no_grad():
            expected = dense_reference(torch, inner, x, timesteps, positive, refs, cfg)
        error = float((out - expected).abs().max())
        assert error <= 5e-5 * max(1.0, float(expected.abs().max())), (name, error)
        return error

    image_tokens = (6 // 2) * (10 // 2)
    route_results = {}
    square_cases = {
        "square_zero_unguided_first": dict(reference_mode="zero_conditioning", strength=1.2, execution="backend",
                                           block_selection="1-2"),
        "square_provided_unequal_length": dict(reference_mode="provided_conditioning", strength=0.9,
                                               reference=provided, execution="backend"),
        "square_image_only": dict(reference_mode="image_only", strength=1.5, execution="auto"),
        "square_partitioned_gain": dict(reference_mode="zero_conditioning", strength=1.0, text_attention_gain=1.4,
                                        execution="auto"),
        "square_continuous_auto": dict(reference_mode="provided_conditioning", strength=2.0, reference=provided,
                                       content_strength=0.0, competition_basis="continuous",
                                       competition_anchor=0.75, normalization="correction_l2", execution="auto"),
    }
    for name, kwargs in square_cases.items():
        log.clear()
        out, owner = with_routes("comfy_kitchen_sol", square_only, lambda: run(settings_for(**kwargs)))
        owner.verify()
        route_results[name] = {"error": check_dense(name, kwargs, out), "execution": owner.stats.executions,
                               "square_calls": len(log), "routes": owner.stats.routes}
    # Partitioned on a square-only route: positive text rows come from the
    # partition kernel, so the backend is never called with text queries only.
    assert route_results["square_partitioned_gain"]["execution"] == ("partitioned",)
    assert route_results["square_image_only"]["execution"] == ("backend",)
    assert route_results["square_continuous_auto"]["execution"] == ("partitioned",)
    # Legacy NAG on a square-only route: both contexts are square.
    log.clear()
    legacy_options = {}
    legacy_owner = nag.install(legacy_options, model, nag.NAGSettings(scale=2.0, tau=3.0, alpha=0.5),
                               [[torch.zeros_like(pos_entry), {}]], "planner")
    trans = dict(legacy_options["transformer_options"], sigmas=torch.full((2,), .7), cond_or_uncond=[0])

    def legacy_run():
        with torch.no_grad():
            return inner(x, timesteps, positive, transformer_options=dict(trans))

    with_routes("comfy_kitchen_sol", square_only, legacy_run)
    legacy_owner.verify()
    assert len(log) == 2 * blocks

    # Identical positive and reference conditioning on a quantizing block route.
    # On a rectangular route the positive text rows keep the block's own
    # backend while reference text rows continue on exact partitions, so the
    # two streams match bitwise only up to the first guided block. The
    # contrast is exactly zero there and non-zero in later blocks (backend
    # divergence, not a reference contrast).
    def quantize_rows(t):
        step = t.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127.0
        return (t / step).round().clamp(-127, 127) * step

    def int8_route(q, k, v, heads, **kwargs):
        return pytorch_attention(quantize_rows(q), quantize_rows(k), quantize_rows(v), heads, **kwargs)

    def identity_rms(blocks_spec, route):
        kwargs = dict(reference_mode="provided_conditioning", reference=pos_entry, strength=1.0,
                      execution="partitioned", normalization="none", diagnostics=True,
                      block_selection=blocks_spec, content_strength=0.0, competition_strength=1.0)
        body = lambda: run(settings_for(**kwargs))  # noqa: E731
        _, owner = with_routes("comfy_kitchen_int8", int8_route, body) if route else body()
        d = dict(zip(ops.DIAG_FIELDS, owner.stats.diagnostics.cpu().tolist()))
        return math.sqrt(d["correction_sq"] / d["correction_elements"]), math.sqrt(d["base_sq"] / d["elements"])

    first, _ = identity_rms("0", route=True)
    assert first == 0.0, first
    exact_later, base_rms = identity_rms("1-2", route=False)
    routed_later, _ = identity_rms("1-2", route=True)
    assert exact_later <= 1e-5 * base_rms, exact_later
    assert routed_later > 100.0 * max(exact_later, 1e-12 * base_rms), (routed_later, exact_later)
    route_results["identical_reference_divergence"] = {
        "first_block_rms": first, "exact_route_later_rms": exact_later,
        "quantized_route_later_rms": routed_later, "baseline_rms": base_rms}

    # Order-sensitive rectangular route: every context keeps [text | image].
    log.clear()
    with_routes("comfy_kitchen_int8", kitchen_like,
                lambda: run(settings_for(reference_mode="zero_conditioning", strength=1.0, execution="backend")))
    for q_len, k_len, img_slice, masked in log:
        if img_slice and img_slice[0] == 0:
            assert k_len == image_tokens, ("image-first context on an order-sensitive route", log)
    # A continuous decomposition on the order-sensitive rectangular route (exact backend stand-in).
    continuous_route = dict(reference_mode="zero_conditioning", strength=1.0, content_strength=0.3,
                            competition_basis="continuous", competition_anchor=0.875, concept=concept,
                            concept_strength=0.5, execution="auto")
    log.clear()
    out, owner = with_routes("comfy_kitchen_int8", kitchen_like, lambda: run(settings_for(**continuous_route)))
    owner.verify()
    assert owner.stats.executions == ("partitioned",), owner.stats.executions
    route_results["order_sensitive_continuous"] = {"error": check_dense("order_sensitive_continuous",
                                                                        continuous_route, out),
                                                   "calls": len(log)}
    # Key-bias execution: matches the exact dense rebalanced operator.
    key_bias_cases = {
        "key_bias_image_only": dict(reference_mode="image_only", strength=1.0, text_attention_gain=1.6,
                                    execution="backend_key_bias"),
        "key_bias_zero_blocks": dict(reference_mode="zero_conditioning", strength=0.8, text_attention_gain=0.7,
                                     execution="backend_key_bias", block_selection="1"),
        "key_bias_rebalance_only": dict(strength=0.0, text_attention_gain=2.0, execution="backend_key_bias"),
    }
    for name, kwargs in key_bias_cases.items():
        log.clear()
        out, owner = with_routes("comfy_kitchen_int8", kitchen_like, lambda: run(settings_for(**kwargs)))
        owner.verify()
        assert owner.stats.executions == ("key_bias",), owner.stats.executions
        assert all(q_len == image_tokens for q_len, _, _, masked in log if masked), log
        assert any(masked for *_, masked in log)
        route_results[name] = {"error": check_dense(name, kwargs, out), "masked_calls":
                               sum(1 for *_, m in log if m), "calls": len(log)}
        # Diagnostics: no output change; the native baseline and text mass are reported unmeasured.
        traced, diag_owner = with_routes("comfy_kitchen_int8", kitchen_like,
                                         lambda: run(settings_for(diagnostics=True, **kwargs)))
        assert torch.equal(traced, out), name
        report = diag_owner.describe_diagnostics()
        d = dict(zip(ops.DIAG_FIELDS, diag_owner.stats.diagnostics.cpu().tolist()))
        assert d["unmeasured_native_elements"] == d["elements"] > 0, (name, d)
        assert d["rebalanced_elements"] == d["mass_samples"] == d["total_elements"] == 0, (name, d)
        assert "unmeasured(backend_key_bias)" in report and "native_attention_rms" not in report, report
        assert ("pooled_correction_rms" in report) == (kwargs["strength"] > 0), report
        route_results[name]["diagnostics"] = report
    try:
        nag.install({}, model, settings_for(strength=0.0, text_attention_gain=2.0, execution="backend_key_bias"),
                    None, "planner")
    except nag.Krea2NAGUnsupported as exc:
        assert "key bias" in str(exc)
    else:
        raise AssertionError("backend_key_bias accepted a route without a key bias")
    results["routes"] = route_results

    # Identities: zero strength installs nothing; a zero schedule weight runs the native path.
    assert nag.install({}, model, settings_for(strength=0.0), None, "planner") is None
    ramp = settings_for(reference_mode="image_only", strength=2.0, sigma_schedule="linear_decay",
                        sigma_start=0.9, sigma_end=0.5)
    edge, owner = run(ramp, sigma=0.5)
    with torch.no_grad():
        native_edge = inner(x, timesteps, positive, transformer_options={"sigmas": torch.full((2,), .5)})
    assert torch.equal(edge, native_edge) and owner.stats.active_forwards == 0
    mid, owner = run(ramp, sigma=0.7)
    assert owner.stats.active_forwards == 1 and abs(owner.stats.weight_max - 0.5) < 1e-6
    with torch.no_grad():
        expected = dense_reference(torch, inner, x, timesteps, positive, {}, ramp.asag, weight=owner.stats.weight_max)
    assert float((mid - expected).abs().max()) <= 5e-5 * float(expected.abs().max())
    # Regime: constant -> bool; ramp -> weighted tuple; outside -> False.
    assert ramp.asag.sigma_schedule != "constant"
    assert owner.regime({"sigmas": torch.full((2,), .7)}) == ("asag", owner.stats.weight_max)
    assert owner.regime({"sigmas": torch.full((2,), .3)}) is False
    _, constant_owner = run(settings_for(strength=1.0, sigma_start=0.9, sigma_end=0.5))
    assert constant_owner.regime({"sigmas": torch.full((2,), .7)}) is True
    _, full_owner = run(settings_for(strength=1.0))
    assert full_owner.regime({"sigmas": torch.full((2,), .7)}) is None

    # Batch independence.
    batched, _ = run(settings_for(reference_mode="zero_conditioning", strength=1.5, text_attention_gain=1.3,
                                  execution="partitioned"))
    single, _ = run(settings_for(reference_mode="zero_conditioning", strength=1.5, text_attention_gain=1.3,
                                 execution="partitioned"), latent=x[:1], context=positive[:1])
    assert float((batched[:1] - single).abs().max()) <= 1e-5 * float(single.abs().max())

    # Rejections.
    rejections = (
        (lambda: run(settings_for(text_attention_gain=1.5, execution="backend")), "partitioned"),
        (lambda: run(settings_for(strength=1.0), extra={"cond_or_uncond": [0, 1]}), "CFG 1.0"),
    )
    for action, text in rejections:
        try:
            action()
        except (RuntimeError, ValueError) as exc:
            assert text in str(exc), (text, str(exc))
        else:
            raise AssertionError(f"accepted ({text})")

    class FakeSol:
        _sol_krea2_owner = object()

        def __call__(self, func, q, k, v, heads, **kwargs):
            return func(q, k, v, heads, **kwargs)

    sol_options = {"transformer_options": {"optimized_attention_override": FakeSol()}}
    for kwargs in (dict(reference_mode="image_only", strength=1.0, execution="backend"),
                   dict(reference_mode="zero_conditioning", strength=1.0, execution="partitioned")):
        try:
            run(settings_for(**kwargs), model_options={"transformer_options": dict(sol_options["transformer_options"])})
        except ValueError as exc:
            assert "Sol" in str(exc) or "partitioned" in str(exc), str(exc)
        else:
            raise AssertionError(f"Sol accepted {kwargs}")
    # The legacy-layout configuration routes through Sol exactly like NAG.
    sol_out, _ = run(settings_for(reference_mode="zero_conditioning", strength=1.0, execution="backend"),
                     model_options={"transformer_options": dict(sol_options["transformer_options"])})
    plain, _ = run(settings_for(reference_mode="zero_conditioning", strength=1.0, execution="backend"))
    assert float((sol_out - plain).abs().max()) <= 2e-6 * float(plain.abs().max())
    return results


def node_checks(torch, comfy, base, model, package, package_name, spectrum):
    node = package.NODE_CLASS_MAPPINGS["Krea2TurboFlowAlignedRegenerate"]()
    settings_node = package.NODE_CLASS_MAPPINGS["Krea2ASAGSettings"]()
    apply_node = package.NODE_CLASS_MAPPINGS["Krea2ASAGApply"]()
    nodes_module = sys.modules[package_name + ".nodes"]
    runtime = sys.modules[package_name + ".slrd_runtime"]
    nag = sys.modules[package_name + ".krea2_nag"]
    optional = list(node.INPUT_TYPES()["optional"])
    # The asag socket occupies no widget slot; widgets added after it are appended, so every earlier
    # widget keeps its saved position.
    assert optional[optional.index("img2img_step_increment") + 1] == "asag"
    assert optional[optional.index("asag") + 1:] == ["first_stage_source", "first_stage_blend", "first_stage_steps",
                                                       "first_stage_upscale", "first_stage_start_sigma",
                                                       "stage_aware_planner", "stage_aware_max_area_increase"], optional
    widget_defaults = {name: spec[1]["default"] for name, spec in settings_node.INPUT_TYPES()["required"].items()}
    g = torch.Generator().manual_seed(11)
    pos_tensor = torch.randn(1, 3, 32, generator=g)
    positive = [[pos_tensor, {}]]
    negative = [[torch.zeros_like(pos_tensor), {}]]
    requests = []
    original_report = nodes_module._report_krea2_nag

    def capture(request, context=None):
        requests.append(request)
        return original_report(request, context)

    nodes_module._report_krea2_nag = capture
    calls = []

    def build(**changes):
        values = dict(widget_defaults, **changes)
        return settings_node.build(**values)[0]

    def sample(selected, latent=(1, 4, 24, 28), count=True, neg=None, **kwargs):
        requests.clear()
        calls.clear()
        hook = base.diffusion_model.register_forward_pre_hook(
            lambda module, args: calls.append(tuple(args[0].shape[-2:]))) if count else None
        try:
            with torch.inference_mode():
                result = node.sample(selected, positive, negative if neg is None else neg,
                                     {"samples": torch.zeros(*latent)}, 42, .01, 0.0, 0.0, **kwargs)
        finally:
            if hook is not None:
                hook.remove()
        request = requests[-1] if requests else None
        return result, request, {shape: calls.count(shape) for shape in set(calls)}

    def stages(request):
        return [] if request is None else [
            (o.stage, o.stats.forwards, o.stats.active_forwards, o.stats.guided_attention_calls)
            for o in request.owners]

    blocks = len(base.diffusion_model.blocks)
    summary = {}
    base_kwargs = dict(steps=8, stage_megapixels="0.02")
    baseline, request, base_counts = sample(model, **base_kwargs)
    assert request is None
    assert build(enabled=False) is None
    disabled, request, _ = sample(model, asag=build(enabled=False), **base_kwargs)
    assert request is None and all(torch.equal(a["samples"], b["samples"]) for a, b in zip(baseline, disabled))
    identity, request, _ = sample(model, asag=build(strength=0.0), **base_kwargs)
    assert request is None and all(torch.equal(a["samples"], b["samples"]) for a, b in zip(baseline, identity))

    for preset in ("direct_semantic", "semantic_rebalance", "projected_semantic"):
        for scope in ("planner_only", "all"):
            asag_settings = build(preset=preset, stage_scope=scope, sigma_end=0.0,
                                  parallel_retention=0.5 if preset == "projected_semantic" else 1.0)
            result, request, counts = sample(model, asag=asag_settings, **base_kwargs)
            assert counts == base_counts, (preset, scope, counts, base_counts)
            st = stages(request)
            assert [s[0] for s in st] == (["planner"] if scope == "planner_only" else
                                          ["planner", "highres", "highres"]), st
            assert all(s[1] == s[2] and s[3] == s[2] * blocks for s in st), st
            assert not torch.equal(result[1]["samples"], baseline[1]["samples"])
            assert all(torch.isfinite(r["samples"]).all() for r in result)
            summary[f"{preset}_{scope}"] = {"stages": st, "executions": [o.stats.executions for o in request.owners]}

    # The legacy_nag preset reproduces the legacy NAG widgets with a zero negative, bitwise.
    legacy, _, _ = sample(model, nag_enabled=True, nag_scale=2.0, nag_tau=3.0, nag_alpha=0.25, **base_kwargs)
    preset, request, _ = sample(model, asag=build(preset="legacy_nag", strength=2.0, nag_tau=3.0, nag_alpha=0.25,
                                                  stage_scope="all", sigma_end=0.0), **base_kwargs)
    assert all(torch.equal(a["samples"], b["samples"]) for a, b in zip(legacy, preset)), "legacy preset differs"
    summary["legacy_preset_bitwise"] = stages(request)

    # Mutually exclusive with the legacy widgets; CFG must be 1.
    for kwargs, text in ((dict(nag_enabled=True, asag=build()), "mutually exclusive"),
                         (dict(cfg=2.0, asag=build()), "cfg 1.0"),
                         (dict(asag=build(preset="advanced", block_selection="0-9")), "names block")):
        try:
            sample(model, **base_kwargs, **kwargs)
        except ValueError as exc:
            assert text in str(exc), (text, str(exc))
        else:
            raise AssertionError(f"accepted {kwargs}")
        assert calls == [], "sampling started before validation"
    for changes, text in ((dict(reference_mode="provided_conditioning", preset="advanced"), "reference_conditioning"),
                          (dict(concept_strength=1.0, preset="advanced"), "concept_conditioning"),
                          (dict(preset="advanced", text_attention_gain=1.5, execution="backend"), "partitioned")):
        try:
            build(**changes)
        except ValueError as exc:
            assert text in str(exc), (text, str(exc))
        else:
            raise AssertionError(f"accepted {changes}")

    # Saved-workflow sigma boundary: img2img starts at FP32 sigma 0.5 and is guided.
    boundary = build(preset="direct_semantic", stage_scope="all", sigma_start=1.0, sigma_end=0.5000000000000001)
    result, request, _ = sample(model, asag=boundary, steps=8, regeneration_mode="planner_final_img2img",
                                img2img_start_sigma=0.5000000000000002)
    highres = [o for o in request.owners if o.stage == "highres"]
    assert highres and all(o.stats.active_forwards >= 1 and o.stats.active_sigma_min == 0.5
                           and o.stats.active_sigma_max == 0.5 for o in highres), \
        [(o.stats.active_forwards, o.stats.active_sigma_min, o.stats.active_sigma_max) for o in highres]
    planner_only = build(preset="direct_semantic", stage_scope="planner_only", sigma_end=0.5000000000000001)
    _, request, _ = sample(model, asag=planner_only, steps=8, regeneration_mode="planner_final_img2img",
                           img2img_start_sigma=0.5000000000000002)
    assert [o.stage for o in request.owners] == ["planner"]
    summary["img2img_boundary"] = [(o.stage, o.stats.active_forwards, o.stats.active_sigma_min) for o in highres]

    # Intermediate-only and planner+intermediate guidance leave the largest
    # stage native. Two intermediate passes exercise role selection rather
    # than a hard-coded stage index. The final sampler/sigma grid is unchanged.
    ladder_kwargs = dict(steps=8, regeneration_mode="planner_final_img2img",
                         img2img_start_sigma=0.6, stage_megapixels="0.012, 0.02", img2img_step_increment=1)
    native, _, native_counts = sample(model, **ladder_kwargs)
    for scope, roles in (("intermediate_only", ["intermediate", "intermediate"]),
                         ("planner_and_intermediate", ["planner", "intermediate", "intermediate"]),
                         ("final_only", ["final"])):
        settings = build(preset="advanced", reference_mode="zero_conditioning",
                         content_strength=0.0, competition_strength=1.0, strength=1.0,
                         stage_scope=scope, sigma_end=0.0, execution="partitioned",
                         refinement_strength_scale=0.5)
        result, request, counts = sample(model, asag=settings, **ladder_kwargs)
        assert counts == native_counts, (scope, counts, native_counts)
        assert [o.stage_role for o in request.owners] == roles
        assert [o.stage for o in request.owners] == ["planner" if r == "planner" else "highres" for r in roles]
        assert all(o.plan.stage_scale == (1.0 if o.stage == "planner" else 0.5) for o in request.owners)
        assert all(o.stats.forwards == o.stats.active_forwards > 0 for o in request.owners)
        assert all(o.stats.guided_attention_calls == o.stats.active_forwards * blocks for o in request.owners)
        assert torch.equal(result[1]["samples"], native[1]["samples"]) == ("planner" not in roles)
        assert all(torch.isfinite(r["samples"]).all() for r in result)
        summary[scope] = [(o.stage_role, o.stats.active_forwards) for o in request.owners]

    # Concept and provided references through the node inputs.
    concept_settings = build(preset="advanced", reference_mode="provided_conditioning", strength=0.5,
                             concept_strength=0.8, block_selection="early,late:0.5",
                             reference_conditioning=[[torch.randn(1, 2, 32, generator=g), {}]],
                             concept_conditioning=[[torch.randn(1, 6, 32, generator=g), {}]],
                             text_residual_enabled=True, text_residual_strength=0.2, diagnostics=True)
    result, request, counts = sample(model, asag=concept_settings, **base_kwargs)
    assert counts == base_counts
    assert request.owners[0].negative_tokens == 8
    assert request.owners[0].describe_diagnostics() is not None
    summary["concept_diagnostics"] = request.owners[0].describe_diagnostics()

    # Appended reference-operator widgets: the required widget order is the
    # saved order (new controls are optional and follow the two sockets), and
    # their defaults reproduce the earlier node output bitwise.
    inputs = settings_node.INPUT_TYPES()
    assert list(inputs["required"]) == [
        "preset", "enabled", "strength", "reference_mode", "normalization", "correction_limit", "nag_tau",
        "nag_alpha", "text_attention_gain", "execution", "projection_enabled", "orthogonal_retention",
        "parallel_retention", "concept_strength", "text_residual_enabled", "text_residual_strength",
        "text_residual_blocks", "sigma_start", "sigma_end", "sigma_schedule", "stage_scope",
        "refinement_strength_scale", "block_selection", "diagnostics", "expansive_retention",
        "contractive_retention", "content_strength", "competition_strength"], list(inputs["required"])
    assert list(inputs["optional"]) == ["reference_conditioning", "concept_conditioning", "competition_basis",
                                        "concept_decomposition", "concept_competition_basis",
                                        "concept_content_strength", "concept_competition_strength",
                                        "competition_anchor", "concept_competition_anchor",
                                        "anchored_fast_path", "resolution_compensation",
                                        "resolution_reference", "resolution_reference_tokens",
                                        "resolution_diagnostics", "resolution_diagnostics_path",
                                        "correction_budget", "fusion_policy"]
    operator_kwargs = dict(preset="advanced", reference_mode="zero_conditioning", content_strength=0.0,
                           competition_strength=1.0, strength=1.0, stage_scope="all", sigma_end=0.0,
                           execution="partitioned")
    implicit, _, _ = sample(model, asag=build(**operator_kwargs), **base_kwargs)
    explicit, _, _ = sample(model, asag=build(**operator_kwargs, competition_basis="symmetric",
                                              concept_decomposition="inherit",
                                              concept_competition_basis="symmetric",
                                              concept_content_strength=1.0,
                                              concept_competition_strength=1.0), **base_kwargs)
    assert all(torch.equal(a["samples"], b["samples"]) for a, b in zip(implicit, explicit))
    anchored_cfg = dict(operator_kwargs, competition_basis="positive_anchored")
    anchored, request, counts = sample(model, asag=build(**anchored_cfg), **base_kwargs)
    assert counts == base_counts
    assert all(o.plan.global_operator.basis == "positive_anchored" for o in request.owners)
    assert not torch.equal(anchored[1]["samples"], implicit[1]["samples"])
    assert all(torch.isfinite(r["samples"]).all() for r in anchored)
    concept_ref = [[torch.randn(1, 4, 32, generator=g), {}]]
    independent = build(**anchored_cfg, concept_strength=1.0, concept_conditioning=concept_ref,
                        concept_decomposition="independent", concept_competition_basis="symmetric",
                        concept_content_strength=1.0, concept_competition_strength=0.0, diagnostics=True)
    result, request, counts = sample(model, asag=independent, **base_kwargs)
    assert counts == base_counts
    owner0 = request.owners[0]
    assert owner0.plan.global_operator.basis == "positive_anchored"
    assert (owner0.plan.concept_operator.content, owner0.plan.concept_operator.competition) == (1.0, 0.0)
    report = owner0.describe_diagnostics()
    assert "global_reference[basis=positive_anchored" in report and "concept_reference[independent basis=symmetric" in report, report
    assert "extrapolated_coefficient" in report and "joint_references(pre_projection,pre_bound)" in report, report
    assert all(torch.isfinite(r["samples"]).all() for r in result)
    summary["independent_concept_diagnostics"] = report
    import comfy.sample
    native_anchored = apply_node.apply(model, independent)[0]
    native_owner = native_anchored.model_options["transformer_options"][nag.OPTIONS_KEY]
    assert native_owner.plan.concept_operator.basis == "symmetric"
    with torch.inference_mode():
        n1 = comfy.sample.sample(native_anchored, torch.randn(1, 16, 12, 14, generator=torch.Generator().manual_seed(3)),
                                 4, 1.0, "euler", "simple", positive, negative, torch.zeros(1, 16, 12, 14),
                                 seed=1, disable_pbar=True)
    assert torch.isfinite(n1).all()
    # Continuous basis through the Scale-Locked sampler and native Apply: endpoint 1.0 reproduces the
    # anchored samples bitwise; an interior anchor is a distinct operator; diagnostics do not change samples.
    endpoint, request, counts = sample(model, asag=build(**dict(anchored_cfg, competition_basis="continuous",
                                                              competition_anchor=1.0)), **base_kwargs)
    assert counts == base_counts
    assert all(torch.equal(a["samples"], b["samples"]) for a, b in zip(endpoint, anchored))
    assert all((o.plan.global_operator.basis, o.plan.global_operator.anchor) == ("positive_anchored", None)
               for o in request.owners)
    continuous_cfg = dict(operator_kwargs, reference_mode="provided_conditioning", reference_conditioning=concept_ref,
                          strength=2.0, normalization="correction_l2", projection_enabled=True,
                          competition_basis="continuous", competition_anchor=0.75)
    single, request, counts = sample(model, asag=build(**continuous_cfg), **base_kwargs)
    assert counts == base_counts
    assert all((o.plan.global_operator.basis, o.plan.global_operator.content, o.plan.global_operator.competition,
                o.plan.global_operator.anchor) == ("continuous", 0.0, 1.0, 0.75) for o in request.owners)
    assert [k for k, _ in request.owners[0].references] == ["global"]
    traced, request, _ = sample(model, asag=build(**continuous_cfg, diagnostics=True), **base_kwargs)
    assert all(torch.equal(a["samples"], b["samples"]) for a, b in zip(single, traced))
    report = request.owners[0].describe_diagnostics()
    assert "global_reference[basis=continuous anchor=0.75 content=0 competition=1 strength=2]" in report, report
    assert "mixture_coefficients(this_reference" in report, report
    summary["continuous_diagnostics"] = report
    native_continuous = apply_node.apply(model, build(**continuous_cfg))[0]
    native_owner = native_continuous.model_options["transformer_options"][nag.OPTIONS_KEY]
    assert native_owner.plan.global_operator.anchor == 0.75
    continuous_logger = logging.getLogger(package_name + ".asag_nodes")
    continuous_records, saved_level = [], continuous_logger.level

    class _ContinuousCapture(logging.Handler):
        def emit(self, record):
            continuous_records.append(record.getMessage())

    continuous_handler = _ContinuousCapture(level=logging.INFO)
    continuous_logger.addHandler(continuous_handler)
    continuous_logger.setLevel(logging.INFO)
    try:
        with torch.inference_mode():
            n2 = comfy.sample.sample(native_continuous,
                                     torch.randn(1, 16, 12, 14, generator=torch.Generator().manual_seed(3)),
                                     4, 1.0, "euler", "simple", positive, negative, torch.zeros(1, 16, 12, 14),
                                     seed=1, disable_pbar=True)
    finally:
        continuous_logger.removeHandler(continuous_handler)
        continuous_logger.setLevel(saved_level)
    assert torch.isfinite(n2).all() and not torch.equal(n1, n2)
    (native_stats,) = [r for r in continuous_records if r.startswith("Krea 2 ASAG (native sampling)")]
    native_blocks = len(base.diffusion_model.blocks)
    # One reference stream: 4 forwards x blocks propagations, 5 partitions per guided block.
    assert f"reference_propagations={4 * native_blocks} " in native_stats, native_stats
    assert f"partition_attention_calls={5 * 4 * native_blocks} " in native_stats, native_stats

    # A failing evaluation leaves no ASAG state behind; the next run is clean and repeatable.
    original_forward = base.diffusion_model._forward
    state = {"n": 0}

    def failing(*args, **kwargs):
        state["n"] += 1
        if state["n"] == 3:
            raise KeyboardInterrupt("interrupt")
        return original_forward(*args, **kwargs)

    base.diffusion_model._forward = failing
    try:
        sample(model, asag=build(stage_scope="all"), **base_kwargs)
    except KeyboardInterrupt:
        pass
    else:
        raise AssertionError("interrupt swallowed")
    finally:
        del base.diffusion_model._forward
    assert runtime._NAG_REQUEST.get() is None
    assert nag.OPTIONS_KEY not in model.model_options.get("transformer_options", {})
    first, _, _ = sample(model, asag=build(stage_scope="all"), **base_kwargs)
    again, _, _ = sample(model, asag=build(stage_scope="all"), **base_kwargs)
    assert all(torch.equal(a["samples"], b["samples"]) for a, b in zip(first, again)), "not repeatable"

    # Native sampling node on a stock sampler.
    import comfy.sample
    patched = apply_node.apply(model, build(preset="direct_semantic", sigma_end=0.0))[0]
    assert patched is not model and nag.OPTIONS_KEY not in model.model_options.get("transformer_options", {})
    owner = patched.model_options["transformer_options"][nag.OPTIONS_KEY]
    assert owner.stage == "native"
    noise = torch.randn(1, 16, 12, 14, generator=g)
    latent = torch.zeros(1, 16, 12, 14)
    native_logger = logging.getLogger(package_name + ".asag_nodes")
    records = []

    class _Capture(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    capture_handler = _Capture(level=logging.INFO)
    native_logger.addHandler(capture_handler)
    previous_level = native_logger.level
    native_logger.setLevel(logging.INFO)
    try:
        with torch.inference_mode():
            native_out = comfy.sample.sample(model, noise, 4, 1.0, "euler", "simple", positive, negative, latent,
                                             seed=1, disable_pbar=True)
            guided_out = comfy.sample.sample(patched, noise, 4, 1.0, "euler", "simple", positive, negative,
                                             latent, seed=1, disable_pbar=True)
            guided_again = comfy.sample.sample(patched, noise, 4, 1.0, "euler", "simple", positive, negative,
                                               latent, seed=1, disable_pbar=True)
    finally:
        native_logger.removeHandler(capture_handler)
        native_logger.setLevel(previous_level)
    assert not torch.equal(native_out, guided_out) and torch.equal(guided_out, guided_again)
    # Each invocation reports its own witnesses (the run log line is the report, not owner state).
    run_lines = [r for r in records if r.startswith("Krea 2 ASAG (native sampling): ")]
    assert len(run_lines) == 2, records
    assert all("native_forwards=4 nag_forwards=4 " in line for line in run_lines), run_lines
    assert not hasattr(owner, "last_run_stats")
    # Invocation-local: the owner-level counters never advance in native runs.
    assert owner._stats.forwards == 0
    summary["native_node"] = run_lines[0].split(": ", 1)[1]

    # Unsupported patches added through ModelPatcher methods after Apply are
    # rejected at sample start, before any model evaluation; a verified
    # installation on a plain clone still samples.
    def attn1(q, k, v, extra_options):
        return q, k, v

    def post_input(data):
        return data

    def late_patch(kind):
        late = patched.clone()
        if kind == "attn1_patch":
            late.set_model_attn1_patch(attn1)
        elif kind == "post_input":
            late.set_model_post_input_patch(post_input)
        elif kind == "replaced_post_input":
            late.model_options["transformer_options"]["patches"]["post_input"] = [post_input]
        elif kind == "second_owner":
            other = patched.clone()
            options = other.model_options
            options["transformer_options"] = dict(options["transformer_options"])
            del options["transformer_options"][nag.OPTIONS_KEY]
            options["transformer_options"]["patches"] = {}
            nag.install(options, other, owner.settings, None, "native")
            late.model_options["transformer_options"][nag.OPTIONS_KEY] = \
                options["transformer_options"][nag.OPTIONS_KEY]
        return late

    late_rejections = {}
    forwards = []
    hook = base.diffusion_model.register_forward_pre_hook(lambda module, args: forwards.append(1))
    try:
        for kind in ("attn1_patch", "post_input", "replaced_post_input", "second_owner"):
            forwards.clear()
            try:
                with torch.inference_mode():
                    comfy.sample.sample(late_patch(kind), noise, 2, 1.0, "euler", "simple", positive, negative,
                                        latent, seed=1, disable_pbar=True)
            except nag.Krea2NAGUnsupported as exc:
                late_rejections[kind] = str(exc)
            else:
                raise AssertionError(f"{kind} added after ASAG Apply was accepted")
            assert forwards == [], (kind, "sampling started before the rejection")
        with torch.inference_mode():
            clean = comfy.sample.sample(patched.clone(), noise, 4, 1.0, "euler", "simple", positive, negative,
                                        latent, seed=1, disable_pbar=True)
        assert torch.equal(clean, guided_out)
    finally:
        hook.remove()
    assert "attn1_patch" in late_rejections["attn1_patch"], late_rejections
    assert "post_input" in late_rejections["post_input"], late_rejections
    assert "missing or duplicated" in late_rejections["replaced_post_input"], late_rejections
    assert "does not carry this installation" in late_rejections["second_owner"], late_rejections
    summary["late_patch_rejections"] = sorted(late_rejections)

    # Core Model Sparse Attention (BlockSparseAttention) is rejected before
    # sampling, with dense and sparse token thresholds, in either order.
    import comfy_extras.nodes_sparse_attention as sparse_nodes

    def sparse(source, min_tokens):
        apply_sparse = sparse_nodes.apply_block_sparse_attention
        kwargs = {"spark_attn": False} if "spark_attn" in inspect.signature(apply_sparse).parameters else {}
        return apply_sparse(
            source, tau=1.3, topk_ratio=0.0, vsa=False, start_percent=0.2, end_percent=1.0,
            min_tokens=min_tokens, dense_blocks=set(), sink_conditioning="off", extra_tokens=0,
            verbose=False, **kwargs)

    direct = build(preset="direct_semantic", sigma_end=0.0)
    legacy_settings = nag.NAGSettings(scale=2.0, tau=3.0, alpha=0.25)
    sparse_rejections = []
    for min_tokens in (0, 10 ** 9):  # threshold below / above every sequence length
        sparse_model = sparse(model, min_tokens)
        for settings_, negative_ in ((direct, None), (legacy_settings, negative)):
            for call in (lambda: nag.preflight(sparse_model, settings_, negative_, positive),
                         lambda: apply_node.apply(sparse_model, direct),
                         lambda: sample(sparse_model, asag=direct, **base_kwargs)):
                calls.clear()
                try:
                    call()
                except ValueError as exc:
                    assert "BlockSparseAttention" in str(exc), str(exc)
                    sparse_rejections.append(min_tokens)
                else:
                    raise AssertionError("BlockSparseAttention composition accepted")
                assert calls == [], "sampling started before the sparse rejection"
    # Sparse applied after ASAG Apply: rejected at sample start, before any evaluation.
    applied = apply_node.apply(model, direct)[0]
    late = sparse(applied, 10 ** 9)
    try:
        with torch.inference_mode():
            comfy.sample.sample(late, torch.zeros(1, 16, 12, 14), 2, 1.0, "euler", "simple", positive, negative,
                                torch.zeros(1, 16, 12, 14), seed=1, disable_pbar=True)
    except ValueError as exc:
        assert "BlockSparseAttention" in str(exc)
    else:
        raise AssertionError("sparse attention added after ASAG Apply was accepted")
    summary["sparse_rejections"] = len(sparse_rejections)

    # The explicit Comfy Kitchen INT8 model attention selector (the dense
    # production route): accepted, reported, and kept by auto unless the
    # operator needs partition statistics. (Route resolution only: the INT8
    # kernels are not executed on CPU.)
    import comfy.ldm.modules.attention as attention_module
    kitchen_fn = getattr(attention_module, "attention_comfy_kitchen_int8", None)
    if kitchen_fn is not None and hasattr(model, "set_model_optimized_attention"):
        kitchen = model.clone()
        kitchen.set_model_optimized_attention(kitchen_fn)
        assert nag.describe_backend(kitchen) == "model attention selector: Comfy Kitchen INT8"
        resolved = {}
        for label, settings_ in (("direct_auto", direct),
                                 ("rebalance_auto", build(preset="semantic_rebalance", execution="auto")),
                                 ("rebalance_key_bias", build(preset="advanced", strength=0.0,
                                                              text_attention_gain=1.5,
                                                              execution="backend_key_bias")),
                                 ("legacy", nag.NAGSettings(scale=2.0, tau=3.0, alpha=0.25))):
            assert "planner" in nag.preflight(kitchen, settings_, negative, positive)
            options = comfy.model_patcher.create_model_options_clone(kitchen.model_options)
            owner = nag.install(options, kitchen, settings_, negative, "planner", positive=positive)
            routes = nag.block_routes(base.diffusion_model, options["transformer_options"]
                                      ["optimized_attention_override"])
            assert {r.kind for r in routes} == {"kitchen_int8"}
            if settings_.asag is not None:
                resolved[label] = nag._resolve_execution(owner, routes, torch.device("cpu"), torch.float32)[0]
        # semantic_rebalance fixes execution=partitioned; auto with a gain also resolves to partitioned.
        assert resolved == {"direct_auto": "backend", "rebalance_auto": "partitioned",
                            "rebalance_key_bias": "key_bias"}, resolved
        summary["kitchen_selector"] = resolved

    # Sol-Krea2 (stand-in override): the planner's restrictions are checked
    # before sampling, including native Apply's deferred zero reference.
    def sol_override(func, *args, **kwargs):
        return func(*args, **kwargs)

    sol_override._sol_krea2_owner = object()
    sol_model = model.clone()
    sol_model.model_options["transformer_options"]["optimized_attention_override"] = sol_override
    for settings_, text in ((direct, "image_only"),
                            (build(preset="advanced", reference_mode="zero_conditioning", execution="auto"),
                             "snapshotted length"),
                            (build(preset="advanced", reference_mode="zero_conditioning",
                                   text_attention_gain=1.5), "partition statistics")):
        try:
            apply_node.apply(sol_model, settings_)
        except ValueError as exc:
            assert text in str(exc), (text, str(exc))
        else:
            raise AssertionError(f"Sol composition accepted ({text})")
    provided_ref = [[torch.randn(1, 4, 32, generator=g), {}]]
    accepted = apply_node.apply(sol_model, build(preset="matched_prompt", reference_conditioning=provided_ref,
                                                 execution="backend"))[0]
    assert nag.OPTIONS_KEY in accepted.model_options["transformer_options"]
    # Neutral Apply returns the input model: no clone, no preflight.
    assert apply_node.apply(sol_model, build(preset="advanced", block_selection="all:0")) == (sol_model,)
    assert apply_node.apply(model, build(strength=0.0)) == (model,)

    if spectrum is not None:
        selected = spectrum.apply().apply(model, preset="turbo")[0]
        reports = []
        token = spectrum.reports.set(reports)
        try:
            result, request, _ = sample(selected, count=False, asag=build(stage_scope="all", sigma_end=0.0),
                                        steps=12, stage_megapixels="0.02")
        finally:
            spectrum.reports.reset(token)
        assert all(r["fallback"] is None for r in reports), reports
        assert all(r.get("nag", {}).get("qualified") for r in reports), reports
        assert reports[0]["forecast"] > 0, reports
        assert "ASAG" in reports[0]["nag"]["configuration"]
        summary["spectrum_constant"] = [{k: r[k] for k in ("actual", "forecast", "stage")} for r in reports]
        # A ramp of an operator that acts in no block (here the gain ramp with gain 1) is dormant: the
        # operator stays constant, so forecasts, regimes and output equal the run without the ramp.
        from dataclasses import replace as _replace
        plain = build(stage_scope="all", sigma_end=0.0)
        assert plain.asag.text_attention_gain == 1.0
        dormant = _replace(plain, asag=_replace(plain.asag, gain_ramp=(1.0, 0.0)))
        assert dormant.asag.ramped and not dormant.constant_operator
        dormant_reports = []
        token = spectrum.reports.set(dormant_reports)
        try:
            dormant_result, dormant_request, _ = sample(selected, count=False, asag=dormant, steps=12,
                                                        stage_megapixels="0.02")
        finally:
            spectrum.reports.reset(token)
        assert [{k: r[k] for k in ("actual", "forecast", "stage")} for r in dormant_reports] \
            == summary["spectrum_constant"], dormant_reports
        assert all(o.settings.constant_operator and not o.asag.ramped for o in dormant_request.owners)
        assert torch.equal(dormant_result[0]["samples"], result[0]["samples"])
        summary["spectrum_dormant_ramp_parity"] = True
        # An active ramp changes the operator with sigma: no forecast crosses it.
        active = _replace(plain, stage_scope="planner_only",
                          asag=_replace(plain.asag, global_ramp=(1.0, 0.5), ramp_domain="window"))
        reports = []
        token = spectrum.reports.set(reports)
        try:
            sample(selected, count=False, asag=active, steps=12, stage_megapixels="0.02")
        finally:
            spectrum.reports.reset(token)
        assert reports[0]["fallback"] is None and reports[0]["nag"]["qualified"], reports[0]
        assert reports[0]["nag"]["nag_forecast"] == 0, reports[0]["nag"]
        summary["spectrum_active_ramp"] = {k: reports[0]["nag"][k] for k in ("nag_actual", "nag_forecast")}
        # A sigma-varying schedule changes the operator at every evaluation: no forecast crosses it.
        reports = []
        token = spectrum.reports.set(reports)
        try:
            sample(selected, count=False, asag=build(stage_scope="planner_only", sigma_schedule="linear_decay",
                                                    sigma_start=1.0, sigma_end=0.3), steps=12,
                   stage_megapixels="0.02")
        finally:
            spectrum.reports.reset(token)
        planner = reports[0]
        assert planner["fallback"] is None and planner["nag"]["qualified"], planner
        assert planner["nag"]["nag_forecast"] == 0, planner["nag"]
        summary["spectrum_ramp"] = planner["nag"]
    nodes_module._report_krea2_nag = original_report
    return summary


def main():
    global OPS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy-root", type=Path, required=True)
    parser.add_argument("--spectrum-root", type=Path)
    args = parser.parse_args()
    shared = _nag_smoke()
    torch, comfy, base, model, package, package_name, spectrum = shared.setup(args)
    nag = sys.modules[package_name + ".krea2_nag"]
    asag = sys.modules[package_name + ".krea2_asag"]
    OPS = sys.modules[package_name + ".krea2_guidance_ops"]
    transformer = transformer_checks(torch, comfy, base, model, nag, asag)
    print(json.dumps({"case": "transformer", "results": transformer}, default=str))
    nodes = node_checks(torch, comfy, base, model, package, package_name, spectrum)
    print(json.dumps({"case": "node", "summary": nodes}, default=str))
    print("krea2 ASAG smoke: ok")


if __name__ == "__main__":
    main()
