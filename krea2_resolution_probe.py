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
def record_means(record: dict) -> dict:
    """(blocks, heads) means of one record over its own populations."""
    st = record["stats"].double()
    f = ops.RES
    count = st[..., f["count"]].clamp_min(1.0)
    n_img, n_txt = record["meta"]["image_tokens"], record["meta"]["text_tokens"]
    out = {name: st[..., f[name]] / count for name in ("lse_image", "lse_text", "logit", "mass", "logit_eff")}
    out["lme_image"] = out["lse_image"] - math.log(n_img)
    out["lme_text"] = out["lse_text"] - math.log(n_txt)
    sp = record["spatial"].double()
    samples = sp[..., 0].clamp_min(1.0)
    out["spatial_logit"] = sp[..., 1] / samples  # (blocks, bins), head-averaged
    return out


def _slope(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Least-squares slope of y (..., n) on x (n,)."""
    xc = x - x.mean()
    return (y - y.mean(-1, keepdim=True)).mul(xc).sum(-1) / xc.square().sum()


def analyze(records: list) -> dict:
    """Slopes of partition statistics against log(N), per sigma (seeds averaged).

    Under pure image-key cardinality with unchanged score distributions the
    slopes are lse_image 1, lme_image 0, lse_text 0 and logit -1, so
    beta = -slope(logit) estimates the cardinality exponent. Departures name
    the mechanism: a non-zero lme_image or lse_text slope is a change of the
    score distributions; spatially varying logit slopes point to
    position-dependent text logits (Krea 2 places text keys at RoPE position
    0, so an image query's text offset grows with its grid coordinate).
    """
    groups = {}
    for record in records:
        meta = record["meta"]
        key = round(float(meta["sigma"]), 4)
        groups.setdefault(key, {}).setdefault(int(meta["image_tokens"]), []).append(record_means(record))
    result = {"predictions_pure_cardinality": dict(PREDICTIONS), "sigmas": {}}
    for sigma, by_size in sorted(groups.items(), reverse=True):
        if len(by_size) < 2:
            continue
        sizes = sorted(by_size)
        x = torch.tensor([math.log(n) for n in sizes], dtype=torch.float64)
        entry = {"image_tokens": sizes, "realizations": [len(by_size[n]) for n in sizes]}
        for name in ("lse_image", "lme_image", "lse_text", "lme_text", "logit", "spatial_logit"):
            stacked = torch.stack([torch.stack([m[name] for m in by_size[n]]).mean(0) for n in sizes], -1)
            slope = _slope(x, stacked)
            if name == "spatial_logit":
                # (blocks, bins): beta per spatial bin, averaged over blocks.
                entry["beta_spatial_grid"] = (-slope.mean(0)).reshape(ops.RES_GRID, ops.RES_GRID).tolist()
                continue
            flat = slope.flatten()
            q = torch.quantile(flat, torch.tensor([0.1, 0.5, 0.9], dtype=torch.float64))
            entry[f"{name}_slope"] = {"mean": flat.mean().item(), "q10": q[0].item(), "q50": q[1].item(),
                                      "q90": q[2].item(),
                                      "per_block_mean": slope.mean(-1).tolist()}
        logit = entry["logit_slope"]
        entry["beta"] = {k: -v for k, v in logit.items() if k != "per_block_mean"}
        entry["beta"]["per_block"] = [-v for v in logit["per_block_mean"]]
        # Seed spread of the mean log-odds at each size (noise contribution).
        entry["logit_seed_std"] = [
            torch.stack([m["logit"].mean() for m in by_size[n]]).std().item() if len(by_size[n]) > 1 else None
            for n in sizes]
        result["sigmas"][str(sigma)] = entry
    return result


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
            "asag": ("KREA2_ASAG", {"tooltip": "Krea 2 ASAG Settings. The probe enables resolution diagnostics; "
                                               "strength 0 measures native attention. Compensation needs "
                                               "resolution_reference=fixed_tokens here."}),
            "scales": ("STRING", {"default": "1.0,1.5,2.0,3.162",
                "tooltip": "Per-axis grid scales of the source latent (token count scales with the square)."}),
            "sigmas": ("STRING", {"default": "0.9,0.75,0.6,0.5",
                "tooltip": "Flow sigmas of the single measured evaluation."}),
            "seeds": ("INT", {"default": 3, "min": 1, "max": 64, "tooltip": "Noise realizations per (scale, sigma)."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
            "upscale_method": (["bicubic", "bilinear", "area", "nearest-exact", "bislerp"], {"default": "bicubic"}),
            "output_path": ("STRING", {"default": "", "tooltip": "Directory for records and analysis (.pt/.json); "
                                                                 "empty returns the analysis only."}),
        }}

    def probe(self, model, positive, source_latent, asag, scales, sigmas, seeds, seed, upscale_method,
              output_path):
        import comfy.samplers
        import comfy.utils
        from . import krea2_nag
        if not isinstance(asag, krea2_nag.NAGSettings) or asag.asag is None:
            raise ValueError("Krea 2 ASAG Resolution Probe needs the output of Krea 2 ASAG Settings")
        scale_values = _parse_floats(scales, "scales", 0.125, 8.0)
        sigma_values = _parse_floats(sigmas, "sigmas", 1e-4, 1.0)
        settings = replace(asag, stage_scope="all", sigma_start=1.0, sigma_end=0.0, stage_overrides=(),
                           asag=replace(asag.asag, resolution_diagnostics=True, refinement_strength_scale=1.0,
                                        execution=("auto" if asag.asag.execution in ("backend", "backend_key_bias")
                                                   else asag.asag.execution)))
        source = source_latent["samples"].float()
        if source.ndim == 5 and source.shape[2] == 1:
            source = source[:, :, 0]
        if source.ndim != 4:
            raise ValueError("the source latent must be a (batch, channels, height, width) or "
                             "(batch, channels, 1, height, width) image latent")
        source = source[:1]
        sampler = comfy.samplers.sampler_object("euler")
        records = []
        started = time.perf_counter()
        for scale in scale_values:
            h, w = resized_grid(source.shape[-2:], scale)
            latent = comfy.utils.common_upscale(source, w, h, upscale_method, "disabled") if (h, w) != tuple(
                source.shape[-2:]) else source.clone()
            for sigma in sigma_values:
                for k in range(seeds):
                    patched = model.clone()
                    owner = krea2_nag.install(patched.model_options, patched, settings, None, "native")
                    if owner is None:
                        raise RuntimeError("Krea 2 ASAG Resolution Probe: nothing was installed")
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
                    host[0]["meta"].update(scale=scale, noise_index=k, latent_hw=(h, w),
                                           upscale_method=upscale_method)
                    records.extend(host)
                    del patched, owner, guider
        analysis = analyze(records)
        analysis["configuration"] = settings.describe()
        analysis["elapsed_seconds"] = time.perf_counter() - started
        text = json.dumps(analysis, indent=1)
        if output_path:
            os.makedirs(output_path, exist_ok=True)
            stem = os.path.join(output_path, "asag_resolution_probe_" + time.strftime("%Y%m%d-%H%M%S"))
            torch.save({"version": 1, "records": records, "analysis": analysis}, stem + ".pt")
            with open(stem + ".json", "w") as handle:
                handle.write(text)
            _LOGGER.info("Krea 2 ASAG resolution probe: %d evaluations saved to %s.{pt,json}", len(records), stem)
        for sigma, entry in analysis["sigmas"].items():
            _LOGGER.info("Krea 2 ASAG resolution probe sigma=%s tokens=%s beta(q10/q50/q90)=%.3g/%.3g/%.3g "
                         "lme_image_slope=%.3g lse_text_slope=%.3g", sigma, entry["image_tokens"],
                         entry["beta"]["q10"], entry["beta"]["q50"], entry["beta"]["q90"],
                         entry["lme_image_slope"]["mean"], entry["lse_text_slope"]["mean"])
        return {"ui": {"text": [text]}, "result": (text,)}


NODE_CLASS_MAPPINGS = {"Krea2ASAGResolutionProbe": Krea2ASAGResolutionProbe}
NODE_DISPLAY_NAME_MAPPINGS = {"Krea2ASAGResolutionProbe": "Krea 2 ASAG Resolution Probe (research)"}
