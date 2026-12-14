"""Row-preserving Krea 2 conditioning variance with semantic provenance."""
from __future__ import annotations

import json
import logging
import math

import torch

from . import krea2_semantic as semantic

_LOG = logging.getLogger(__name__)
_MODES = ("noise on beginning steps", "noise on ending steps", "noise on all steps", "disabled")
_MAX_SEED = (1 << 64) - 1
# ComfyUI includes both ends of a conditioning interval and compares them with the
# sampler sigma in its FP32 dtype. Two intervals that meet at the split percent are
# therefore both active on a scheduler knot at that percent, or either one alone when
# the knot is rounded away from it. The common end lies this far (sampling percent)
# before the split instead. A high sampling shift flattens the sigma curve, so the lead
# must be well above the FP32 rounding of a knot; it must also stay well below the 1e-4
# spacing of the native Flux sigma table. A knot at the split then normally belongs to
# the second interval only. The end stays shared, so no sigma is left without conditioning,
# but a sigma that equals it still selects both (see docs/krea2-seed-variance.md).
_SWITCH_LEAD = 2e-5


def _protected_rows(metadata, names):
    """Conditioning rows of the listed semantic groups (``*``: every resolved group)."""
    names = [name.strip() for name in names.split(",") if name.strip()]
    if not names:
        return ()
    if metadata is None:
        raise ValueError("Krea 2 Semantic Seed Variance: protected_groups needs semantic conditioning "
                         "(Krea 2 Semantic Text Encode or Krea 2 Weighted Prompt Encode)")
    groups = metadata.groups if names == ["*"] else [metadata.group(name) for name in names]
    if not groups:
        raise ValueError("Krea 2 Semantic Seed Variance: the conditioning has no semantic group to protect")
    return sorted({row for group in groups for row in group.rows})


def _reference_for(source, metadata, reference):
    """Validate a matched counterfactual before changing its source binding."""
    if reference is None:
        return None
    if metadata is None or not reference:
        raise semantic.SemanticUnsupported("a matched counterfactual requires semantic source conditioning")
    records = []
    for tensor, options in reference:
        record = semantic.counterfactual_provenance(options)
        if record is None or record.get("source_prompt_sha256") != metadata.prompt_sha256:
            raise semantic.SemanticUnsupported("counterfactual does not match the source semantic prompt")
        semantic.verify_counterfactual(tensor, record)
        semantic.verify_counterfactual_source(record, [entry[0] for entry in source])
        records.append(record)
    return records


def _bind_reference(reference, records, metadata):
    if reference is None:
        return None
    return [[tensor, {**options, semantic.COUNTERFACTUAL_KEY: json.dumps(
        {**record, "source_fingerprints": list(metadata.fingerprints)}, sort_keys=True)}]
        for (tensor, options), record in zip(reference, records)]


class Krea2SemanticSeedVariance:
    """Perturb embedding values without changing token identity or row order."""

    CATEGORY = "conditioning/scale_locked"
    RETURN_TYPES = ("CONDITIONING", "STRING", "CONDITIONING")
    RETURN_NAMES = ("conditioning", "diagnostics", "counterfactual")
    FUNCTION = "apply"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "conditioning": ("CONDITIONING", {"tooltip": "Clean Krea 2 encoded conditioning. Connect this node's output to both positive sampling and semantic guidance."}),
                "randomize_percent": ("FLOAT", {"default": 50.0, "min": 1.0, "max": 100.0, "step": 1}),
                "auto_strength_factor": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.05}),
                "strength": ("FLOAT", {"default": 20.0, "min": -0xFFFFFFFF, "max": 0xFFFFFFFF, "step": 0.00001}),
                "noise_insert": (list(_MODES),),
                "steps_switchover_percent": ("FLOAT", {"default": 25.0, "min": 1.0, "max": 99.0, "step": 1}),
                "seed": ("INT", {"default": 0, "min": 0, "max": _MAX_SEED, "control_after_generate": True}),
                "mask_starts_at": (["beginning", "end"],),
                "mask_percent": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 99.0, "step": 1}),
                "log_to_console": ("BOOLEAN", {"default": False}),
                "noise_distribution": (["uniform", "gaussian"],),
                "granularity": (["values", "tokens"],),
            },
            "optional": {
                "matched_counterfactual": ("CONDITIONING", {"tooltip": "Optional counterfactual from the same semantic encoder. Use this node's counterfactual output for ASAG reference/concept inputs; its tensor stays clean."}),
                "protected_groups": ("STRING", {"default": "", "tooltip": "Semantic groups whose conditioning rows stay clean: comma-separated group names, or * for every group. Empty protects none. The noise of all other rows is unchanged."}),
            },
        }

    @torch.no_grad()
    def apply(self, conditioning, randomize_percent, auto_strength_factor, strength,
              noise_insert, steps_switchover_percent, seed, mask_starts_at, mask_percent,
              log_to_console, noise_distribution="uniform", granularity="values",
              matched_counterfactual=None, protected_groups=""):
        def finish(positive, message, reference):
            if log_to_console:
                _LOG.info("Krea 2 Semantic Seed Variance: %s", message)
            return positive, message, reference

        if noise_insert not in _MODES:
            raise ValueError("Krea 2 Semantic Seed Variance: unknown noise insertion mode")
        if not conditioning:
            raise ValueError("Krea 2 Semantic Seed Variance: conditioning is empty")
        metadata = semantic.metadata_of(conditioning)
        if metadata is not None:
            semantic.verify_conditioning(conditioning, metadata)
        records = _reference_for(conditioning, metadata, matched_counterfactual)

        if noise_insert == "disabled" or (auto_strength_factor == 0 and strength == 0):
            return finish(conditioning, "Disabled; conditioning unchanged.", matched_counterfactual)

        if len(conditioning) != 1:
            raise ValueError("Krea 2 Semantic Seed Variance: expected one unscheduled encoded conditioning entry")
        emb, options = conditioning[0]
        if (options.get("start_percent", 0.0) != 0.0 or options.get("end_percent", 1.0) != 1.0
                or options.get("SVH_tag") is not None or options.get(semantic.COUNTERFACTUAL_KEY) is not None):
            raise ValueError("Krea 2 Semantic Seed Variance: connect the original unscheduled positive encoding")
        if (not torch.is_tensor(emb) or emb.ndim != 3 or not emb.is_floating_point()
                or not emb.numel() or not torch.isfinite(emb).all().item()):
            raise ValueError("Krea 2 Semantic Seed Variance: expected finite (batch, tokens, features) conditioning")
        for value, lower, upper in ((randomize_percent, 1, 100), (auto_strength_factor, 0, 100),
                                    (steps_switchover_percent, 1, 99), (mask_percent, 0, 99),
                                    (strength, -0xFFFFFFFF, 0xFFFFFFFF)):
            if not math.isfinite(value) or not lower <= value <= upper:
                raise ValueError("Krea 2 Semantic Seed Variance: parameter out of range")
        if not isinstance(seed, int) or not 0 <= seed <= _MAX_SEED:
            raise ValueError("Krea 2 Semantic Seed Variance: invalid seed")
        if (mask_starts_at not in ("beginning", "end") or noise_distribution not in ("uniform", "gaussian")
                or granularity not in ("values", "tokens")):
            raise ValueError("Krea 2 Semantic Seed Variance: invalid mask, distribution or granularity")

        semantic_rows = _protected_rows(metadata, protected_groups)

        # Match the variance controls of Krea Seed Variance Enhancer: protect
        # null rows, calibrate against the real-token embedding std, and use
        # independent seed and seed+1 streams for noise and Bernoulli selection.
        # Local generators never modify another node's RNG state.
        nonnull = (emb.abs() >= 1e-6).any(dim=-1).any(dim=0)
        real_indices = torch.nonzero(nonnull).flatten()
        if not real_indices.numel():
            return finish(conditioning, "No non-null token rows; conditioning unchanged.", matched_counterfactual)
        real_tokens = int(real_indices[-1].item()) + 1
        real = emb[:, :real_tokens, :].float()
        measured_std = float(real.std().item()) if real.numel() > 1 else 0.0
        effective = measured_std * auto_strength_factor if auto_strength_factor > 0 else strength
        if not math.isfinite(effective):
            raise ValueError("Krea 2 Semantic Seed Variance: non-finite noise scale")
        if effective == 0:
            return finish(conditioning, "Zero effective strength; conditioning unchanged.", matched_counterfactual)
        rng = torch.Generator(device=emb.device).manual_seed(seed)
        mask_rng = torch.Generator(device=emb.device).manual_seed((seed + 1) & _MAX_SEED)
        kw = {"dtype": emb.dtype, "device": emb.device, "generator": rng}
        if noise_distribution == "gaussian":
            noise = torch.randn(emb.shape, **kw) * (effective / math.sqrt(3.0))
        else:
            noise = torch.rand(emb.shape, **kw) * 2 * effective - effective
        pick_shape = (emb.shape[0], emb.shape[1], 1) if granularity == "tokens" else emb.shape
        probabilities = torch.full(pick_shape, randomize_percent / 100.0, dtype=emb.dtype, device=emb.device)
        pick = torch.bernoulli(probabilities, generator=mask_rng).bool()
        row = torch.arange(emb.shape[1], device=emb.device)
        protected = int(real_tokens * mask_percent / 100.0)
        eligible = nonnull & (row >= protected if mask_starts_at == "beginning" else row < real_tokens - protected)
        if semantic_rows:
            # Applied after both random draws: the noise of the other rows does not depend on it.
            eligible = eligible.index_fill(0, torch.tensor(semantic_rows, device=emb.device), False)
        pick = pick & eligible.view(1, -1, 1)
        # where preserves the exact clean values of protected rows (including signed zeros).
        noisy = torch.where(pick, emb + noise, emb)
        if not torch.isfinite(noisy).all().item():
            raise ValueError("Krea 2 Semantic Seed Variance: perturbation overflowed the conditioning dtype")
        if torch.equal(noisy, emb):
            message = "No effective tensor change; conditioning unchanged."
            if semantic_rows and not eligible.any().item():
                message += " There is no row outside protected_groups, the masked range and the null rows."
            return finish(conditioning, message, matched_counterfactual)

        switch = steps_switchover_percent / 100.0 - _SWITCH_LEAD
        if noise_insert == "noise on all steps":
            noisy_options = dict(options)
            noisy_options.pop("start_percent", None)
            noisy_options.pop("end_percent", None)
            positive = [[noisy, {**noisy_options, "SVH_tag": "noisy"}]]
        elif noise_insert == "noise on beginning steps":
            positive = [[noisy, {**options, "start_percent": 0.0, "end_percent": switch, "SVH_tag": "noisy"}],
                        [emb, {**options, "start_percent": switch, "end_percent": 1.0}]]
        else:
            positive = [[emb, {**options, "start_percent": 0.0, "end_percent": switch}],
                        [noisy, {**options, "start_percent": switch, "end_percent": 1.0, "SVH_tag": "noisy"}]]

        reference = matched_counterfactual
        if metadata is not None:
            # Only this known row-preserving transformation can issue these
            # derived fingerprints. Never trust arbitrary external SVH_tag values.
            positive, derived = semantic.attach(positive, metadata)
            reference = _bind_reference(matched_counterfactual, records, derived)
        delta = (noisy[:, :real_tokens, :].float() - real).norm().item()
        norm = real.norm().item()
        fraction = pick.expand_as(emb)[:, :real_tokens, :].float().mean().item()
        message = (f"seed={seed} distribution={noise_distribution} granularity={granularity} "
                   f"embedding_std={measured_std:.6g} effective_strength={effective:.6g} "
                   f"values_selected={fraction:.2%} L2_perturbation={delta / norm if norm else 0:.2%} "
                   f"semantic_provenance={'verified' if metadata is not None else 'absent'}")
        if semantic_rows:
            message += f" protected_semantic_rows={len(semantic_rows)}"
        return finish(positive, message, reference)
