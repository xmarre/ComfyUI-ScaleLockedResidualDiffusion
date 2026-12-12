"""Research probes for semantic guidance on Krea 2 (frozen states; no sampling trajectories).

``Krea 2 LoRA Response Probe`` measures how a guidance configuration changes
the velocity response to one LoRA. For a clean latent ``x0``, a flow sigma
and seeded noise, the frozen state is ``x_t = sigma * noise + (1 - sigma) x0``
(the noise scaling of the Krea 2 flow model). Each arm runs exactly one model
evaluation at ``x_t``::

    dv_N = v(L, native) - v(0, native)          response without guidance
    dv_A = v(L, guided) - v(0, guided)          response with the guidance configuration
    R = ||dv_A|| / ||dv_N||                     response magnitude ratio
    P = <dv_A, dv_N> / ||dv_N||^2               projection of the guided response on the native one
    J = dv_A - dv_N                             interaction of guidance and LoRA

``v(L, .)`` uses ``model`` (with the LoRA) and ``v(0, .)`` uses
``model_without_lora`` (the same chain with that LoRA removed or at strength
0; every other patch and LoRA unchanged). R < 1 or P < 1 state that the
guidance attenuates the LoRA's response at this state; they do not measure
likeness. ``v_LA - lambda J`` (``lambda = 1`` restores the native response
direction) is reported as a research oracle magnitude only.

``Krea 2 Contextual Localization Probe`` measures how far the effect of
removing or replacing the targets spreads through the text stream: per
conditioning row, the relative difference between the semantic prompt and
its counterfactual, in the text encoder output and after the DiT's
``txtfusion``/``txtmlp`` text adapter. Rows are aligned by the longest common
token prefix and suffix of the two sequences; edited rows have no counterpart.
"""
from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import replace

import torch

from . import krea2_nag
from . import krea2_semantic as semantic

_LOGGER = logging.getLogger(__name__)


def _floats(text: str, name: str, lo: float, hi: float) -> list:
    try:
        values = [float(v) for v in str(text).replace(";", ",").split(",") if v.strip()]
    except ValueError:
        raise ValueError(f"{name} must be a comma-separated list of numbers") from None
    if not values or any(not math.isfinite(v) or not lo <= v <= hi for v in values):
        raise ValueError(f"{name} values must be finite numbers in [{lo:g}, {hi:g}]")
    return values


def response_metrics(dv_native: torch.Tensor, dv_guided: torch.Tensor) -> dict:
    """R, P, cosine, RMS, orthogonal part and interaction J of two LoRA responses (FP64)."""
    n = dv_native.double().reshape(-1)
    a = dv_guided.double().reshape(-1)
    nn, aa = float(n @ n), float(a @ a)
    dot = float(a @ n)
    size = n.numel()
    out = {"rms_native": math.sqrt(nn / size), "rms_guided": math.sqrt(aa / size)}
    if nn > 0.0:
        p = dot / nn
        ortho = a - p * n
        j = a - n
        out.update(R=math.sqrt(aa / nn), P=p, orthogonal_ratio=math.sqrt(float(ortho @ ortho) / nn),
                   interaction_ratio=math.sqrt(float(j @ j) / nn),
                   cosine=dot / math.sqrt(nn * aa) if aa > 0.0 else float("nan"))
    return out


def _probe_settings(settings, role: str):
    """Settings of ``role`` for a one-evaluation native install (every scope opened)."""
    role_settings = krea2_nag.role_settings(settings, role)
    if role_settings is None:
        raise ValueError(f"the guidance configuration does not act in the {role} role")
    cfg = role_settings.asag
    if cfg is not None and cfg.token_guidance is not None:
        cfg = replace(cfg, token_guidance=replace(cfg.token_guidance, stage_scope="all"))
    return replace(role_settings, stage_scope="all", asag=cfg)


def _evaluate(model, positive, settings, state, noise, sigma, seed, role="native", reference_tokens=None):
    """Denoised prediction of one evaluation at the frozen state; (D, owner stats or None).

    The guidance is installed for resolution ``role`` (its refinement strength scale and, with
    ``reference_tokens``, resolution compensation relative to the planner), as the Scale-Locked
    sampler installs it.
    """
    import comfy.samplers
    patched = model.clone()
    owner = None
    if settings is not None:
        owner = krea2_nag.install(patched.model_options, patched, settings, None, role, positive=positive,
                                  reference_tokens=reference_tokens)
        if owner is None:
            raise RuntimeError("Krea 2 LoRA Response Probe: the guidance configuration installed nothing")
    guider = comfy.samplers.CFGGuider(patched)
    guider.set_conds(positive, positive)
    guider.set_cfg(1.0)
    sigmas = torch.tensor([sigma, 0.0])
    with torch.inference_mode():
        if owner is None:
            return guider.sample(noise, state, comfy.samplers.sampler_object("euler"), sigmas, seed=seed).float(), None
        with owner.run_scope() as stats:
            out = guider.sample(noise, state, comfy.samplers.sampler_object("euler"), sigmas, seed=seed)
            owner.verify()
    return out.float(), stats


class Krea2LoRAResponseProbe:
    """Frozen-state LoRA response with and without a guidance configuration (research)."""

    CATEGORY = "sampling/scale_locked"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report_json",)
    FUNCTION = "probe"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "Krea 2 model with the LoRA under test (and every other patch)."}),
            "model_without_lora": ("MODEL", {"tooltip": "The same model chain without that LoRA (or at strength 0)."}),
            "positive": ("CONDITIONING", {"tooltip": "Production positive (the Semantic Text Encode output when "
                                                     "a configuration uses token guidance)."}),
            "source_latent": ("LATENT", {"tooltip": "Clean latent the frozen states are formed from, e.g. a "
                                                    "completed planner latent."}),
            "guidance": ("KREA2_ASAG", {"tooltip": "Guidance configuration A (ASAG, optionally with token "
                                                   "guidance)."}),
            "role": (["planner", "intermediate", "final"], {"default": "planner",
                "tooltip": "Resolution role whose effective settings (stage overrides, scopes) are measured."}),
            "sigmas": ("STRING", {"default": "0.9,0.7,0.5",
                "tooltip": "Flow sigmas of the frozen states."}),
            "seeds": ("INT", {"default": 2, "min": 1, "max": 16, "tooltip": "Noise realizations per sigma."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
            "output_path": ("STRING", {"default": "", "tooltip": "Directory for the JSON report; empty returns it only."}),
        }, "optional": {
            "planner_tokens": ("INT", {"default": 0, "min": 0, "max": 1 << 24,
                "tooltip": "Planner image-token count of the run, for resolution compensation with "
                           "resolution_reference=planner. 0: the source latent's own count for role=planner; "
                           "required for refinement roles when compensation acts."}),
            "guidance_b": ("KREA2_ASAG", {"tooltip": "Optional configuration B, measured on the same states "
                                                     "(e.g. A plus token guidance)."}),
        }}

    def probe(self, model, model_without_lora, positive, source_latent, guidance, role, sigmas, seeds, seed,
              output_path, guidance_b=None, planner_tokens=0):
        sigma_values = _floats(sigmas, "sigmas", 1e-3, 1.0)
        arms = {"A": guidance}
        if guidance_b is not None:
            arms["B"] = guidance_b
        settings = {}
        for name, value in arms.items():
            if not isinstance(value, krea2_nag.NAGSettings) or value.asag is None:
                raise ValueError(f"guidance {name} must come from Krea 2 ASAG Settings or Token Guidance")
            settings[name] = _probe_settings(value, role)
        source = source_latent["samples"].float()
        if source.ndim == 4:
            source = source.unsqueeze(2)
        if source.ndim != 5 or source.shape[2] != 1:
            raise ValueError("the source latent must be a single-frame Krea 2 image latent")
        source = source[:1]
        inner = krea2_nag._diffusion_model(model)
        own_tokens = krea2_nag.image_tokens(inner, tuple(int(v) for v in source.shape[-2:]))
        reference_tokens = int(planner_tokens) or (own_tokens if role == "planner" else None)
        for name, arm in settings.items():
            cfg = arm.asag
            plan = cfg.plan(len(inner.blocks), "highres" if role != "planner" else "planner")
            if plan.compensation and cfg.resolution_reference == "planner" and reference_tokens is None:
                raise ValueError(f"guidance {name} uses resolution compensation relative to the planner: set "
                                 "planner_tokens to the planner image-token count of the run")
        started = time.perf_counter()
        rows = []
        for sigma in sigma_values:
            for k in range(seeds):
                generator = torch.Generator().manual_seed(int(seed) + 1000003 * k)
                noise = torch.randn(source.shape, generator=generator, dtype=torch.float32)
                run_seed = int(seed) + k
                # The sampler forms x_t = sigma * noise + (1 - sigma) * source (flow noise scaling).
                base_native, _ = _evaluate(model_without_lora, positive, None, source, noise, sigma, run_seed)
                lora_native, _ = _evaluate(model, positive, None, source, noise, sigma, run_seed)
                # v = (x_t - D) / sigma at the same x_t: dv = -(D_L - D_0) / sigma.
                dv_native = (base_native - lora_native) / sigma
                row = {"sigma": sigma, "noise_index": k}
                for name, arm in settings.items():
                    base_guided, _ = _evaluate(model_without_lora, positive, arm, source, noise, sigma, run_seed,
                                               role, reference_tokens)
                    lora_guided, stats = _evaluate(model, positive, arm, source, noise, sigma, run_seed, role,
                                                   reference_tokens)
                    dv_guided = (base_guided - lora_guided) / sigma
                    metrics = response_metrics(dv_native, dv_guided)
                    # Guidance displacement at this state with and without the LoRA.
                    metrics["guidance_rms_without_lora"] = float(((base_guided - base_native) / sigma).double()
                                                                 .pow(2).mean().sqrt())
                    metrics["guidance_rms_with_lora"] = float(((lora_guided - lora_native) / sigma).double()
                                                              .pow(2).mean().sqrt())
                    metrics["token_guided_calls"] = stats.token_guided_calls
                    metrics["image_correction_calls"] = stats.image_correction_calls
                    row[name] = metrics
                rows.append(row)
        summary = {}
        for name in settings:
            for key in ("R", "P", "cosine", "orthogonal_ratio", "interaction_ratio"):
                values = [r[name][key] for r in rows if key in r[name]]
                if values:
                    mean = sum(values) / len(values)
                    std = math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))
                    summary.setdefault(name, {})[key] = {"mean": mean, "std": std, "min": min(values),
                                                         "max": max(values)}
        report = {"role": role, "image_tokens": own_tokens, "planner_tokens": reference_tokens,
                  "configurations": {n: s.describe() for n, s in settings.items()},
                  "states": rows, "summary": summary, "model_evaluations": len(rows) * (2 + 2 * len(settings)),
                  "elapsed_seconds": time.perf_counter() - started,
                  "note": "R and P compare LoRA velocity responses at frozen states; they do not measure likeness."}
        text = json.dumps(report, indent=1, allow_nan=True, default=str)
        if output_path:
            name = krea2_nag.save_records(output_path, "krea2_lora_response", None, suffix=".json", text=text)
            _LOGGER.info("Krea 2 LoRA response probe: saved %s", name)
        for name, values in summary.items():
            _LOGGER.info("Krea 2 LoRA response probe %s: %s", name,
                         {k: round(v["mean"], 4) for k, v in values.items()})
        return {"ui": {"text": [text]}, "result": (text,)}


def align_pairs(ids_a, ids_b) -> list:
    """Row pairs ``(i, j)`` of identical tokens in unchanged spans of two token sequences.

    Matching blocks of a longest-matching-subsequence alignment (``difflib``, no junk heuristic):
    unchanged text between several edits stays aligned, edited tokens have no counterpart.
    """
    import difflib
    matcher = difflib.SequenceMatcher(a=list(ids_a), b=list(ids_b), autojunk=False)
    return [(blk.a + t, blk.b + t) for blk in matcher.get_matching_blocks() for t in range(blk.size)]


def row_differences(a: torch.Tensor, b: torch.Tensor, pairs) -> list:
    """Per-row relative difference ||a_i - b_j|| / ||a_i|| for aligned pairs (None for unaligned rows of a)."""
    a, b = a.double()[0], b.double()[0]
    out = [None] * a.shape[0]
    for i, j in pairs:
        norm = float(a[i].norm())
        out[i] = float((a[i] - b[j]).norm()) / norm if norm > 0.0 else float("nan")
    return out


def row_regions(rows: int, pairs) -> list:
    """Per row of the first sequence: before_first_edit, between_edits, after_last_edit or edited."""
    aligned = {i for i, _ in pairs}
    edited = [r for r in range(rows) if r not in aligned]
    if not edited:
        return ["unchanged"] * rows
    first, last = edited[0], edited[-1]
    return ["edited" if r not in aligned else "before_first_edit" if r < first
            else "after_last_edit" if r > last else "between_edits" for r in range(rows)]


class Krea2ContextualLocalizationProbe:
    """Per-row spread of a target edit through the text encoder and the DiT text adapter (research)."""

    CATEGORY = "sampling/scale_locked"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report_json",)
    FUNCTION = "probe"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "Krea 2 model (its txtfusion/txtmlp text adapter, with patches)."}),
            "semantic_conditioning": ("CONDITIONING", {"tooltip": "Krea 2 Semantic Text Encode conditioning."}),
            "counterfactual": ("CONDITIONING", {"tooltip": "Its counterfactual output."}),
        }}

    def probe(self, model, semantic_conditioning, counterfactual):
        import comfy.model_management
        meta = semantic.metadata_of(semantic_conditioning)
        if meta is None or not meta.ids:
            raise ValueError("semantic_conditioning carries no semantic metadata with token ids")
        if not counterfactual or len(counterfactual) != 1:
            raise ValueError("counterfactual must be the counterfactual output of Krea 2 Semantic Text Encode")
        positive, other = semantic_conditioning[0][0], counterfactual[0][0]
        try:
            provenance = semantic.counterfactual_provenance(counterfactual[0][1])
            if provenance is None:
                raise semantic.SemanticUnsupported(
                    "counterfactual must be the counterfactual output of Krea 2 Semantic Text Encode")
            if provenance.get("source_prompt_sha256") != meta.prompt_sha256:
                raise semantic.SemanticUnsupported("the counterfactual was not produced from this prompt")
            semantic.verify_tensors([positive], meta, "semantic")
            semantic.verify_counterfactual(other, provenance)
            semantic.verify_counterfactual_source(provenance, [positive])
        except semantic.SemanticUnsupported as exc:
            raise ValueError(f"Krea 2 Contextual Localization Probe: {exc}") from None
        ids_b = provenance["ids"]
        if len(ids_b) != other.shape[1]:
            raise ValueError("the counterfactual conditioning does not match its recorded tokens")
        pairs = align_pairs(meta.ids, ids_b)
        regions = row_regions(meta.rows, pairs)
        comfy.model_management.load_models_gpu([model])
        inner = krea2_nag._diffusion_model(model)
        device = model.load_device
        dtype = model.model.get_dtype()
        if getattr(model.model, "manual_cast_dtype", None) is not None:
            dtype = model.model.manual_cast_dtype

        def fused(tensor):
            context = comfy.model_management.cast_to_device(tensor, device, dtype)
            with torch.inference_mode():
                return inner.txtmlp(inner.txtfusion(inner._unpack_context(context), mask=None,
                                                    transformer_options={})).float().cpu()

        encoder = row_differences(positive, other, pairs)
        adapter = row_differences(fused(positive), fused(other), pairs)
        targets = {r: g.name for g in meta.groups for r in g.rows}
        rows = [{"row": r, "token_id": meta.ids[r], "target": targets.get(r), "region": regions[r],
                 "encoder_rel_diff": encoder[r], "adapter_rel_diff": adapter[r]} for r in range(meta.rows)]

        def mean(key, select):
            values = [row[key] for row in rows if select(row) and row[key] is not None]
            return sum(values) / len(values) if values else None

        names = ("before_first_edit", "between_edits", "after_last_edit")
        report = {"alignment": {"positive_rows": meta.rows, "counterfactual_rows": len(ids_b),
                                "aligned_rows": len(pairs),
                                **{f"{n}_rows": regions.count(n) for n in names + ("edited",)}},
                  "edits": provenance.get("edits"),
                  "summary": {f"{key}_{where}": mean(key, lambda r, w=where: r["region"] == w)
                              for key in ("encoder_rel_diff", "adapter_rel_diff") for where in names},
                  "rows": rows,
                  "note": "Representation differences between the prompt and its counterfactual per aligned "
                          "row; they measure where the edit changes the text stream, not causal importance. "
                          "Causal text attention leaves rows before the first edit unchanged in the encoder "
                          "output; differences after txtfusion (bidirectional) include spread to earlier rows."}
        text = json.dumps(report, indent=1, default=str)
        _LOGGER.info("Krea 2 contextual localization probe: %s", report["summary"])
        return {"ui": {"text": [text]}, "result": (text,)}


NODE_CLASS_MAPPINGS = {
    "Krea2LoRAResponseProbe": Krea2LoRAResponseProbe,
    "Krea2ContextualLocalizationProbe": Krea2ContextualLocalizationProbe,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "Krea2LoRAResponseProbe": "Krea 2 LoRA Response Probe (research)",
    "Krea2ContextualLocalizationProbe": "Krea 2 Contextual Localization Probe (research)",
}
