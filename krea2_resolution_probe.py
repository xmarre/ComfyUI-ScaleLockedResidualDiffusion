"""Matched-state cross-resolution attention measurement for Krea 2 (research tool).

``Krea 2 ASAG Resolution Probe`` resizes one completed source latent to
several grid sizes, forward-noises each to chosen flow sigmas with seeded
noise, and runs exactly one native model evaluation per (size, sigma, seed)
with ASAG resolution diagnostics (and, optionally, the configured ASAG
operator). The model, its patches and LoRAs, the conditioning and the
attention route are those connected to the node; only the grid size, the
sigma and the noise realization vary. ``analyze`` fits, per block, head and
sigma, the slopes of the measured partition statistics against log(N).

Differently resized and independently noised states are not semantically
identical; repeated noise realizations bound the noise contribution, and the
resize itself is a stated part of each experiment.
"""
from __future__ import annotations

import json
import logging
import math
import os
import time
from dataclasses import replace
from typing import Optional

import torch

try:
    from . import krea2_guidance_ops as ops
except ImportError:  # standalone (tests)
    import krea2_guidance_ops as ops  # type: ignore

_LOGGER = logging.getLogger(__name__)

PREDICTIONS = {
    # Pure cardinality with unchanged score distributions.
    "lse_image": 1.0, "lme_image": 0.0, "lse_text": 0.0, "logit": -1.0,
}


def _parse_floats(text: str, name: str, lo: float, hi: float) -> list:
    try:
        values = [float(v) for v in str(text).replace(";", ",").split(",") if v.strip()]
    except ValueError:
        raise ValueError(f"{name} must be a comma-separated list of numbers") from None
    if not values or any(not math.isfinite(v) or not lo <= v <= hi for v in values):
        raise ValueError(f"{name} values must be finite numbers in [{lo:g}, {hi:g}]")
    return values


def resized_grid(hw, scale: float) -> tuple:
    """Latent grid scaled by ``scale`` per axis (area factor scale^2), rounded to even sizes."""
    h, w = hw
    return max(2, 2 * round(h * scale / 2)), max(2, 2 * round(w * scale / 2))


# ---------------------------------------------------------------------------
# Analysis (pure torch; works on records from the probe or the sampler)
# ---------------------------------------------------------------------------
MEASUREMENT_MODES = ("native_attention", "production_asag")
# Record fields that must agree for records to be compared across sizes.
# ``experiment_id`` identifies one probe invocation (or one sampler installation): records of
# separate runs are never pooled, even with identical settings and token counts, because prompts,
# references, checkpoints, LoRAs and source latents can differ without changing any other field.
# The conditioning and source fingerprints are recorded for audit.
PROVENANCE_FIELDS = ("experiment_id", "measurement_mode", "operator", "stage_role", "stage_scale", "execution",
                     "unmeasured_execution", "image_kernel", "text_tokens", "reference_streams", "batch",
                     "compensation_reference_tokens", "source_hw", "upscale_method")


def _nan_div(num: torch.Tensor, den: torch.Tensor) -> torch.Tensor:
    """num / den, NaN where den == 0 (an empty population is not a zero observation)."""
    return torch.where(den > 0, num / den.clamp_min(1e-300), torch.full_like(num, float("nan")))


def record_means(record: dict) -> dict:
    """Means of one record over their own populations (NaN where a population is empty).

    (blocks, heads) partition statistics; ``spatial_logit`` (blocks, cells);
    per text reference ``ref:<kind>:logit_ref`` / ``ref:<kind>:diff_eff``
    (blocks, heads); ``correction_rms`` (realized displacement), ``correction_bounded_rms``
    (bounded correction) and ``base_rms`` (blocks,).
    """
    if record.get("version") != ops.RESOLUTION_RECORD_VERSION:
        raise ValueError(f"resolution record version {record.get('version')!r} is not "
                         f"{ops.RESOLUTION_RECORD_VERSION}; re-measure with this version")
    st = record["stats"].double()
    f = ops.RES
    count = st[..., f["count"]]
    n_img, n_txt = record["meta"]["image_tokens"], record["meta"]["text_tokens"]
    out = {name: _nan_div(st[..., f[name]], count) for name in ("lse_image", "lse_text", "logit", "mass",
                                                                 "logit_eff")}
    out["lme_image"] = out["lse_image"] - math.log(n_img)
    out["lme_text"] = out["lse_text"] - math.log(n_txt)
    sp = record["spatial"].double()
    out["spatial_logit"] = _nan_div(sp[..., 1], sp[..., 0])  # (blocks, cells), head-averaged
    refs = record["refs"].double()
    for index, kind in enumerate(record["meta"].get("references") or ()):
        rc = refs[..., index, ops.REF["count"]]
        out[f"ref:{kind}:logit_ref"] = _nan_div(refs[..., index, ops.REF["logit_ref"]], rc)
        out[f"ref:{kind}:diff_eff"] = _nan_div(refs[..., index, ops.REF["diff_eff"]], rc)
    c = record["correction"].double()
    d = ops.DIAG
    out["base_rms"] = _nan_div(c[:, d["base_sq"]], c[:, d["elements"]]).sqrt()
    out["correction_rms"] = _nan_div(c[:, d["correction_sq"]], c[:, d["correction_elements"]]).sqrt()
    out["correction_bounded_rms"] = _nan_div(c[:, d["bounded_sq"]], c[:, d["correction_elements"]]).sqrt()
    return out


def _slope(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Least-squares slope of y (..., n) on x (n,), over the finite entries of each series.

    A series with fewer than two finite points (e.g. an empty spatial cell) is NaN.
    """
    finite = torch.isfinite(y)
    weight = finite.to(y.dtype)
    n = weight.sum(-1)
    yv = torch.where(finite, y, torch.zeros_like(y))
    xm = (weight * x).sum(-1) / n.clamp_min(1.0)
    ym = yv.sum(-1) / n.clamp_min(1.0)
    xc = (x - xm.unsqueeze(-1)) * weight
    den = xc.square().sum(-1)
    slope = (xc * (yv - ym.unsqueeze(-1))).sum(-1) / den.clamp_min(1e-300)
    return torch.where((n >= 2) & (den > 0), slope, torch.full_like(slope, float("nan")))


def _quantiles(values: torch.Tensor) -> dict:
    """mean, q10, q50, q90 over the finite entries (NaN when none)."""
    flat = values.flatten()
    flat = flat[torch.isfinite(flat)]
    if flat.numel() == 0:
        return {"mean": None, "q10": None, "q50": None, "q90": None}
    q = torch.quantile(flat, torch.tensor([0.1, 0.5, 0.9], dtype=flat.dtype))
    return {"mean": flat.mean().item(), "q10": q[0].item(), "q50": q[1].item(), "q90": q[2].item()}


def _json_number(value):
    return None if value is None or not math.isfinite(value) else value


def fingerprint(value) -> Optional[str]:
    """SHA-256 of the tensors in ``value`` (nested lists, tuples and dicts), or None without tensors.

    Covers dtype, shape and bytes, so equal token counts with different
    content give different fingerprints.
    """
    import hashlib
    digest = hashlib.sha256()
    found = False

    def visit(item):
        nonlocal found
        if torch.is_tensor(item):
            found = True
            t = item.detach().to("cpu").contiguous()
            digest.update(f"{t.dtype}{tuple(t.shape)}".encode())
            digest.update(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"")
        elif isinstance(item, dict):
            for key in sorted(item, key=str):
                digest.update(str(key).encode())
                visit(item[key])
        elif isinstance(item, (list, tuple)):
            for entry in item:
                visit(entry)

    visit(value)
    return digest.hexdigest()[:16] if found else None


def _provenance(meta: dict) -> tuple:
    def frozen(value):
        if isinstance(value, (list, tuple)):
            return tuple(frozen(v) for v in value)
        return value
    return tuple((name, frozen(meta.get(name))) for name in PROVENANCE_FIELDS)


def analyze(records: list) -> dict:
    """Slopes of partition statistics against log(N), per population and sigma (seeds averaged).

    Records are first separated into populations whose provenance
    (``PROVENANCE_FIELDS``: measurement mode, operator, stage role, route,
    text and reference streams, batch, reference tokens, source latent) is
    identical; sizes are compared only within one population.

    Under pure image-key cardinality with unchanged score distributions the
    slopes are lse_image 1, lme_image 0, lse_text 0 and logit -1, so
    beta = -slope(logit) estimates the cardinality exponent; its quantiles
    are taken over the per-(block, head) beta values themselves. Departures
    name candidate mechanisms: a non-zero lme_image or lse_text slope is a
    change of the score distributions; spatially varying logit slopes are
    consistent with position-dependent text logits (Krea 2 places text keys
    at RoPE position 0) but also with spatially varying content, so they do
    not isolate the positional encoding.
    """
    populations = {}
    for record in records:
        populations.setdefault(_provenance(record["meta"]), []).append(record)
    result = {"predictions_pure_cardinality": dict(PREDICTIONS), "populations": []}
    for provenance, members in populations.items():
        groups = {}
        for record in members:
            meta = record["meta"]
            key = round(float(meta["sigma"]), 4)
            groups.setdefault(key, {}).setdefault(int(meta["image_tokens"]), []).append(record_means(record))
        aspects = [meta_hw[0] / meta_hw[1] for meta_hw in
                   (record["meta"].get("grid_hw") for record in members) if meta_hw]
        population = {"provenance": {k: (list(v) if isinstance(v, tuple) else v) for k, v in provenance},
                      "aspect_range": [min(aspects), max(aspects)] if aspects else None, "sigmas": {}}
        for sigma, by_size in sorted(groups.items(), reverse=True):
            if len(by_size) < 2:
                continue
            sizes = sorted(by_size)
            x = torch.tensor([math.log(n) for n in sizes], dtype=torch.float64)
            entry = {"image_tokens": sizes, "realizations": [len(by_size[n]) for n in sizes]}

            def series(name):
                if not all(name in m for n in sizes for m in by_size[n]):
                    return None
                return torch.stack([torch.stack([m[name] for m in by_size[n]]).mean(0) for n in sizes], -1)

            for name in ("lse_image", "lme_image", "lse_text", "lme_text", "logit"):
                slope = _slope(x, series(name))
                entry[f"{name}_slope"] = {**_quantiles(slope),
                                          "per_block_mean": [_json_number(v) for v in
                                                             torch.nanmean(slope, -1).tolist()]}
            beta = -_slope(x, series("logit"))
            entry["beta"] = {**_quantiles(beta),
                             "per_block": [_json_number(v) for v in torch.nanmean(beta, -1).tolist()]}
            spatial = -_slope(x, series("spatial_logit"))  # (blocks, cells)
            grid = torch.nanmean(spatial, 0)
            entry["beta_spatial_grid"] = [[_json_number(v) for v in row]
                                          for row in grid.reshape(ops.RES_GRID, ops.RES_GRID).tolist()]
            references = sorted({name.split(":")[1] for n in sizes for m in by_size[n] for name in m
                                 if name.startswith("ref:")})
            for kind in references:
                for field in ("logit_ref", "diff_eff"):
                    values = series(f"ref:{kind}:{field}")
                    quantiles = None if values is None else _quantiles(_slope(x, values))
                    if quantiles is not None and quantiles["mean"] is not None:
                        entry[f"{kind}_{field}_slope"] = quantiles
            for name in ("base_rms", "correction_rms"):
                values = series(name)
                # d log(RMS) / d log(N) per block: 0 = magnitude unchanged with resolution.
                quantiles = None if values is None else _quantiles(_slope(x, values.log()))
                if quantiles is not None and quantiles["mean"] is not None:
                    entry[f"{name}_log_slope"] = quantiles
            # Seed spread of the mean log-odds at each size (noise contribution).
            entry["logit_seed_std"] = [
                torch.stack([torch.nanmean(m["logit"]) for m in by_size[n]]).std().item()
                if len(by_size[n]) > 1 else None for n in sizes]
            population["sigmas"][str(sigma)] = entry
        result["populations"].append(population)
    return _finite(result)


def _finite(value):
    """JSON-safe copy: non-finite floats become None."""
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def probe_settings(asag, mode: str):
    """The settings one probe evaluation runs with.

    ``native_attention``: ASAG with every operator neutral (strength 0,
    concept strength 0, gain 1, no text residual, no compensation, fast path
    off): native attention statistics; no reference stream exists.
    ``production_asag``: the connected operator unchanged (stage multiplier
    1, full window), so its reference streams are evaluated and measured.
    Both: resolution diagnostics on, full sigma window, every role.

    Operator ramps: ``native_attention`` makes every ramp neutral. In
    ``production_asag`` each measurement is its own one-evaluation pass over
    the probe's full window [0, 1] (see ``ramp_semantics``), so it measures
    the operator at those ramp multipliers, not a production pass schedule.
    """
    try:
        from . import krea2_nag
    except ImportError:  # standalone (tests)
        import krea2_nag  # type: ignore
    if mode not in MEASUREMENT_MODES:
        raise ValueError(f"measurement must be one of {', '.join(MEASUREMENT_MODES)}")
    cfg = asag.asag
    changes = dict(resolution_diagnostics=True, refinement_strength_scale=1.0,
                   execution=("auto" if cfg.execution in ("backend", "backend_key_bias") else cfg.execution))
    if mode == "native_attention":
        neutral = {f"{kind}_ramp": krea2_nag.asag_config.NEUTRAL_RAMP for kind in krea2_nag.asag_config.RAMP_OPERATORS}
        changes.update(strength=0.0, concept_strength=0.0, text_attention_gain=1.0, text_residual_strength=0.0,
                       resolution_compensation=0.0, anchored_fast_path="off", ramp_domain="pass", **neutral)
    try:
        return replace(asag, stage_scope="all", sigma_start=1.0, sigma_end=0.0, stage_overrides=(),
                       asag=replace(cfg, **changes))
    except krea2_nag.Krea2NAGUnsupported as exc:
        raise ValueError(f"Krea 2 ASAG Resolution Probe ({mode}): {exc}") from None


def ramp_semantics(cfg) -> Optional[str]:
    """How the probe evaluates ``cfg``'s non-constant operator ramps (None: every ramp constant)."""
    if not cfg.ramped:
        return None
    if cfg.ramp_domain == "pass":
        return ("pass-domain ramps: every probe measurement is a one-evaluation pass, so each ramp is at its "
                "start multiplier (u = 1) at every sigma; later evaluations of a multi-step production pass "
                "are not represented")
    return ("window-domain ramps: evaluated over the probe's full sigma window [0, 1] (u = sigma), not over "
            "the configured sigma window")


# ---------------------------------------------------------------------------
# ComfyUI node
# ---------------------------------------------------------------------------
class Krea2ASAGResolutionProbe:
    """One measured model evaluation per (grid size, sigma, noise seed) of a shared source latent."""

    CATEGORY = "sampling/scale_locked"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("analysis_json",)
    FUNCTION = "probe"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "Krea 2 model with the production patches and LoRAs."}),
            "positive": ("CONDITIONING", {"tooltip": "Production positive conditioning."}),
            "source_latent": ("LATENT", {"tooltip": "Completed (clean) latent, e.g. a saved planner or stage "
                                                    "latent from handoff diagnostics."}),
            "asag": ("KREA2_ASAG", {"tooltip": "Krea 2 ASAG Settings (see measurement). Compensation needs "
                                               "resolution_reference=fixed_tokens here."}),
            "scales": ("STRING", {"default": "1.0,1.778,3.162",
                "tooltip": "Per-axis grid scales of the source latent (token count scales with the square)."}),
            "sigmas": ("STRING", {"default": "0.6123,0.3872",
                "tooltip": "Flow sigmas of the single measured evaluation; use sigmas the refinement passes "
                           "actually evaluate (their log)."}),
            "seeds": ("INT", {"default": 1, "min": 1, "max": 64, "tooltip": "Noise realizations per (scale, sigma)."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
            "upscale_method": (["bicubic", "bilinear", "area", "nearest-exact", "bislerp"], {"default": "bicubic"}),
            "output_path": ("STRING", {"default": "", "tooltip": "Directory for records and analysis (.pt/.json); "
                                                                 "empty returns the analysis only."}),
            "measurement": (list(MEASUREMENT_MODES), {"default": "native_attention",
                "tooltip": "native_attention: every ASAG operator neutral (native text/image competition; no "
                           "reference stream). production_asag: the connected operator as configured (its "
                           "reference streams and corrections are measured; stage multiplier 1). Each "
                           "measurement is a one-evaluation pass: pass-domain operator ramps are at their start "
                           "multiplier, window-domain ramps at u = sigma (the analysis states which)."}),
        }}

    def probe(self, model, positive, source_latent, asag, scales, sigmas, seeds, seed, upscale_method,
              output_path, measurement="native_attention"):
        import comfy.samplers
        import comfy.utils
        from . import krea2_nag
        if not isinstance(asag, krea2_nag.NAGSettings) or asag.asag is None:
            raise ValueError("Krea 2 ASAG Resolution Probe needs the output of Krea 2 ASAG Settings")
        scale_values = _parse_floats(scales, "scales", 0.125, 8.0)
        sigma_values = _parse_floats(sigmas, "sigmas", 1e-4, 1.0)
        settings = probe_settings(asag, measurement)
        source = source_latent["samples"].float()
        if source.ndim == 5 and source.shape[2] == 1:
            source = source[:, :, 0]
        if source.ndim != 4:
            raise ValueError("the source latent must be a (batch, channels, height, width) or "
                             "(batch, channels, 1, height, width) image latent")
        source = source[:1]
        source_hw = tuple(int(v) for v in source.shape[-2:])
        import uuid
        identity = dict(experiment_id=uuid.uuid4().hex, positive_fingerprint=fingerprint(positive),
                        reference_fingerprint=fingerprint([settings.asag.reference, settings.asag.concept]),
                        source_fingerprint=fingerprint(source))
        sampler = comfy.samplers.sampler_object("euler")
        records = []
        semantics = None
        started = time.perf_counter()
        for scale in scale_values:
            h, w = resized_grid(source.shape[-2:], scale)
            latent = comfy.utils.common_upscale(source, w, h, upscale_method, "disabled") if (h, w) != tuple(
                source.shape[-2:]) else source.clone()
            for sigma in sigma_values:
                for k in range(seeds):
                    patched = model.clone()
                    owner = krea2_nag.install(patched.model_options, patched, settings, None, "native",
                                              positive=positive)
                    if owner is None:
                        raise RuntimeError("Krea 2 ASAG Resolution Probe: nothing was installed")
                    # The installed operator (dormant ramps neutral) is the same for every measurement.
                    semantics = ramp_semantics(owner.asag)
                    guider = comfy.samplers.CFGGuider(patched)
                    guider.set_conds(positive, positive)
                    guider.set_cfg(1.0)
                    generator = torch.Generator().manual_seed(int(seed) + 1000003 * k)
                    # Krea 2 uses the Wan 2.1 latent format, whose per-channel statistics are
                    # 5D: sample the single-frame (B, C, 1, H, W) layout, as native ComfyUI does.
                    state = latent.unsqueeze(2)
                    noise = torch.randn(state.shape, generator=generator, dtype=torch.float32)
                    with owner.run_scope() as stats, torch.inference_mode():
                        guider.sample(noise, state, sampler, torch.tensor([sigma, 0.0]), seed=int(seed) + k)
                        owner.verify()
                    host = owner.resolution_report(stats)
                    if len(host) != 1:
                        raise RuntimeError(f"expected one measured evaluation, got {len(host)}")
                    host[0]["meta"].update(scale=scale, noise_index=k, latent_hw=(h, w), source_hw=source_hw,
                                           upscale_method=upscale_method, measurement_mode=measurement,
                                           **identity)
                    records.extend(host)
                    del patched, owner, guider
        analysis = analyze(records)
        analysis["measurement"] = measurement
        analysis["configuration"] = settings.describe()
        if semantics is not None:
            analysis["ramp_semantics"] = semantics
            _LOGGER.warning("Krea 2 ASAG resolution probe: %s", semantics)
        analysis["elapsed_seconds"] = time.perf_counter() - started
        text = json.dumps(analysis, indent=1, allow_nan=False)
        if output_path:
            stem = "asag_resolution_probe_" + measurement
            saved = krea2_nag.save_records(output_path, stem, {"version": ops.RESOLUTION_RECORD_VERSION,
                                                               "records": records, "analysis": analysis})
            krea2_nag.save_records(output_path, stem, None, suffix=".json", text=text)
            _LOGGER.info("Krea 2 ASAG resolution probe: %d evaluations saved (%s and its .json analysis)",
                         len(records), saved)
        for population in analysis["populations"]:
            for sigma, entry in population["sigmas"].items():
                beta = entry["beta"]
                _LOGGER.info("Krea 2 ASAG resolution probe %s sigma=%s tokens=%s beta(q10/q50/q90)=%s/%s/%s "
                             "lme_image_slope=%s lse_text_slope=%s", measurement, sigma, entry["image_tokens"],
                             beta["q10"], beta["q50"], beta["q90"], entry["lme_image_slope"]["mean"],
                             entry["lse_text_slope"]["mean"])
        return {"ui": {"text": [text]}, "result": (text,)}


NODE_CLASS_MAPPINGS = {"Krea2ASAGResolutionProbe": Krea2ASAGResolutionProbe}
NODE_DISPLAY_NAME_MAPPINGS = {"Krea2ASAGResolutionProbe": "Krea 2 ASAG Resolution Probe (research)"}
