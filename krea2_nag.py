"""Normalized Attention Guidance (NAG) for ComfyUI's native Krea 2 DiT.

NAG (Chen et al., "Normalized Attention Guidance: Universal Negative Guidance
for Diffusion Models") extrapolates attention outputs away from a negative
text context, bounds the result with an L1 norm ratio and blends it with the
positive attention output:

    guided     = A_pos + phi * (A_pos - A_neg)      = (1 + phi) A_pos - phi A_neg
    ratio      = ||guided||_1 / ||A_pos||_1          (per token, over all heads)
    normalized = guided * min(1, tau / ratio)
    output     = (1 - alpha) * A_pos + alpha * normalized

``phi`` is the extrapolation amount. Implementations that expose the positive
coefficient directly (the official NAG pipelines and ComfyUI's
``NAGuidance`` node call it ``nag_scale``) use ``nag_scale = phi + 1``.

Krea 2 is a single-stream DiT: text and image tokens share every block. This
module keeps ONE image stream. Per block, positive and negative attention use
the same image queries, keys and values, differing only in their text keys and
values; both text streams evolve independently through the native blocks;
only the guided image attention output continues. Implementation:

* A ``post_input`` patch, which native Krea 2 runs after positive text fusion
  and before the block stack, encodes the negative conditioning with the same
  native ``txtfusion``/``txtmlp`` modules and appends the negative text rows
  after the image rows (``[positive text | image | negative text]``). Native
  output selection uses the precomputed positive text length and image token
  count, so it still returns exactly the image rows.
* For that call only, the patch installs an attention override. Every native
  block computes Q/K/V, QK-norm, RoPE, gate, output projection, modulation and
  MLP once for the whole sequence (image work is shared). The override splits
  the attention call into the positive context ``[positive text | image]`` and
  the negative context ``[negative text | image]``, evaluates both with the
  block's own attention backend, applies NAG to the image rows and returns
  ``[positive text | guided image | negative text]`` to the native sigmoid gate
  and output projection.

No transformer code is copied and no forward is replaced. Inactive calls (NAG
outside its sigma window) execute the unmodified native path.

The same owner, input patch and attention override also execute Adaptive
Semantic Attention Guidance (ASAG, ``krea2_asag``) when ``NAGSettings.asag``
is set. Without it every code path below is the legacy NAG implementation.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from types import FunctionType
import sys
import logging
import math
from typing import Any, Optional

import torch


def _sibling(name):
    """Import a sibling module in package and standalone (test) loading."""
    package = __name__.rpartition(".")[0]
    if package:
        import importlib
        return importlib.import_module(f"{package}.{name}")
    from importlib import util
    from pathlib import Path
    module = sys.modules.get(name)
    if module is None:
        spec = util.spec_from_file_location(name, Path(__file__).with_name(name + ".py"))
        module = util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return module


ops = _sibling("krea2_guidance_ops")
asag_config = _sibling("krea2_asag")

API_VERSION = 1
MODE_EXPLORER_NAG_API = 1
OPTIONS_KEY = "krea2_nag_v1"
STAGE_SCOPES = ("all", "planner_only", "refinement_only")
STAGES = ("planner", "highres", "native")
# Conditioning keys whose native Krea 2 meaning is preserved when the
# negative text conditioning is used as the NAG context. Krea 2 ignores the
# pooled output and the text attention mask (text fusion runs unmasked).
_BENIGN_COND_KEYS = frozenset({"pooled_output", "attention_mask"})
# FP32 elements per NAG temporary. A few such temporaries exist at once.
_CHUNK_ELEMENTS = 1 << 24

_LOGGER = logging.getLogger(__name__)


class Krea2NAGUnsupported(ValueError):
    """A configuration that this NAG implementation cannot execute correctly."""


def _finite_number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise Krea2NAGUnsupported(f"{name} must be a finite number")
    return float(value)


@dataclass(frozen=True)
class NAGSettings:
    """Immutable public NAG configuration.

    ``scale`` is phi in ``guided = A_pos + phi * (A_pos - A_neg)``.
    ``tau >= 1`` makes ``scale == 0`` and ``alpha == 0`` exact identities.
    The sigma window is inclusive and uses the denoiser sigma of each model
    evaluation (the flow sigma in [0, 1] that ComfyUI passes to Krea 2).
    Boundaries are compared in FP32, the precision of the evaluated sigma
    (``krea2_guidance_ops.f32``).

    ``asag`` selects the ASAG operator (``krea2_asag.ASAGConfig``). When it is
    None the configuration is legacy NAG and ``scale``/``tau``/``alpha`` define
    the operator; with ASAG they are informational only.
    """
    scale: float = 3.0
    tau: float = 2.5
    alpha: float = 0.25
    stage_scope: str = "all"
    sigma_start: float = 1.0
    sigma_end: float = 0.0
    asag: Any = None

    def __post_init__(self):
        scale = _finite_number(self.scale, "nag_scale")
        tau = _finite_number(self.tau, "nag_tau")
        alpha = _finite_number(self.alpha, "nag_alpha")
        start = _finite_number(self.sigma_start, "nag_sigma_start")
        end = _finite_number(self.sigma_end, "nag_sigma_end")
        if scale < 0.0:
            raise Krea2NAGUnsupported("nag_scale must be >= 0 (0 disables the extrapolation)")
        if tau < 1.0:
            raise Krea2NAGUnsupported(
                "nag_tau must be >= 1: a smaller bound would also shrink unguided attention outputs"
            )
        if not 0.0 <= alpha <= 1.0:
            raise Krea2NAGUnsupported("nag_alpha must be within [0, 1]")
        if self.stage_scope not in STAGE_SCOPES:
            raise Krea2NAGUnsupported(f"nag_stage_scope must be one of {', '.join(STAGE_SCOPES)}")
        if not 0.0 <= end < start <= 1.0:
            raise Krea2NAGUnsupported(
                "the NAG sigma window needs 0 <= nag_sigma_end < nag_sigma_start <= 1"
            )
        if self.asag is not None and type(self.asag) is not asag_config.ASAGConfig:
            raise Krea2NAGUnsupported("asag must be a krea2_asag.ASAGConfig")
        for name, value in (("scale", scale), ("tau", tau), ("alpha", alpha),
                            ("sigma_start", start), ("sigma_end", end)):
            object.__setattr__(self, name, value)
        # FP32 boundaries: the representation of every evaluated sigma.
        object.__setattr__(self, "_start32", ops.f32(start))
        object.__setattr__(self, "_end32", ops.f32(end))

    @property
    def identity(self) -> bool:
        """True when NAG cannot change any attention output."""
        if self.asag is not None:
            return self.asag.identity
        return self.scale == 0.0 or self.alpha == 0.0

    @property
    def full_window(self) -> bool:
        """Every flow sigma in [0, 1] is inside the window."""
        return self.sigma_start >= 1.0 and self.sigma_end <= 0.0

    def stage_enabled(self, stage: str) -> bool:
        if stage not in STAGES:
            raise Krea2NAGUnsupported(f"unknown Krea 2 sampling stage {stage!r}")
        if self.stage_scope == "all":
            return True
        if stage == "native":
            # Stock samplers have no planner/refinement passes.
            return False
        return (self.stage_scope == "planner_only") == (stage == "planner")

    def contains(self, sigma: float) -> bool:
        """Inclusive window membership of a sigma, compared in FP32."""
        value = ops.f32(sigma)
        return self._end32 <= value <= self._start32

    def schedule_weight(self, sigma: float) -> float:
        """ASAG sigma-schedule weight of a sigma inside the window (1 for NAG)."""
        if self.asag is None:
            return 1.0
        return ops.sigma_weight(self.asag.sigma_schedule, ops.f32(sigma), self._start32, self._end32)

    @property
    def constant_operator(self) -> bool:
        """Whether the guided operator is the same at every sigma in the window."""
        return self.asag is None or self.asag.sigma_schedule == "constant"

    def describe(self) -> str:
        window = (f"stage_scope={self.stage_scope} "
                  f"sigma_window=[{self.sigma_end:g}, {self.sigma_start:g}]")
        if self.asag is not None:
            return f"{self.asag.describe()} {window}"
        return (f"scale(phi)={self.scale:g} (positive coefficient {self.scale + 1.0:g}) "
                f"tau={self.tau:g} alpha={self.alpha:g} {window}")


def normalized_attention_guidance(positive: torch.Tensor, negative: torch.Tensor,
                                  scale: float, tau: float, alpha: float,
                                  out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """NAG of attention outputs ``(..., tokens, features)``.

    The L1 norms run over the last (feature = heads * head_dim) axis only, so
    every token of every batch row is normalized independently. Arithmetic is
    FP32 in bounded token chunks; the result has ``positive``'s dtype. A
    nonfinite input row produces a nonfinite output row and nothing else.
    """
    if positive.shape != negative.shape:
        raise ValueError(
            f"NAG attention shapes must match, got {tuple(positive.shape)} and {tuple(negative.shape)}"
        )
    if positive.ndim < 2:
        raise ValueError("NAG attention outputs need token and feature axes")
    if out is None:
        out = torch.empty_like(positive)
    elif out.shape != positive.shape:
        raise ValueError("NAG output buffer has the wrong shape")
    scale, tau, alpha = float(scale), float(tau), float(alpha)
    eps = torch.finfo(torch.float32).eps
    tokens = positive.shape[-2]
    per_token = max(1, positive.numel() // max(1, tokens))
    step = max(1, _CHUNK_ELEMENTS // per_token)
    for start in range(0, tokens, step):
        stop = min(tokens, start + step)
        z_pos = positive[..., start:stop, :].float()
        # guided = z_pos + phi * (z_pos - z_neg); exact when z_neg == z_pos.
        guided = z_pos - negative[..., start:stop, :].float()
        guided.mul_(scale).add_(z_pos)
        pos_norm = torch.linalg.vector_norm(z_pos, ord=1, dim=-1, keepdim=True).clamp_min_(eps)
        guided_norm = torch.linalg.vector_norm(guided, ord=1, dim=-1, keepdim=True).clamp_min_(eps)
        # min(ratio, tau) / ratio == min(1, tau / ratio), ratio = |g|_1 / |p|_1.
        factor = pos_norm.mul_(tau).div_(guided_norm).clamp_max_(1.0)
        del guided_norm
        # (1 - alpha) * z_pos + alpha * factor * guided, written so that an
        # unchanged guided term (or alpha = 0) returns z_pos exactly.
        result = guided.mul_(factor).sub_(z_pos).mul_(alpha).add_(z_pos)
        out[..., start:stop, :] = result.to(out.dtype)
        del z_pos, guided, factor, result
    return out


@dataclass
class NAGStats:
    """Invocation-local counters. Counting needs no device synchronization.

    ``requests`` counts denoiser predictions the sampler actually requested
    from this pass's guider (composition-locked predictions answered from the
    planner are not requests). ``forwards`` counts native Krea 2 forwards
    that reached the NAG input patch; Spectrum forecasts are requests without
    forwards.
    """
    requests: int = 0
    forwards: int = 0
    # Sol-Krea2 sparse attention calls per NAG context, read from Sol's own
    # runtime counter around each context call (no device synchronization).
    sol_positive_sparse: int = 0
    sol_negative_sparse: int = 0
    sol_unwitnessed: int = 0
    active_forwards: int = 0
    guided_attention_calls: int = 0
    passthrough_attention_calls: int = 0
    active_sigma_min: Optional[float] = None
    active_sigma_max: Optional[float] = None
    # ASAG only (zero for legacy NAG).
    corrected_attention_calls: int = 0
    reference_attention_calls: int = 0
    partition_attention_calls: int = 0
    text_residual_calls: int = 0
    weight_min: Optional[float] = None
    weight_max: Optional[float] = None
    executions: tuple = ()
    # On-device FP64 accumulator (krea2_guidance_ops.DIAG_FIELDS) when ASAG diagnostics are on.
    diagnostics: Optional[torch.Tensor] = None

    def note_sigma(self, sigma: float) -> None:
        self.active_sigma_min = sigma if self.active_sigma_min is None else min(self.active_sigma_min, sigma)
        self.active_sigma_max = sigma if self.active_sigma_max is None else max(self.active_sigma_max, sigma)

    def note_weight(self, weight: float) -> None:
        self.weight_min = weight if self.weight_min is None else min(self.weight_min, weight)
        self.weight_max = weight if self.weight_max is None else max(self.weight_max, weight)

    def note_execution(self, name: str) -> None:
        if name not in self.executions:
            self.executions = self.executions + (name,)


def _diffusion_model(model_patcher):
    from comfy.ldm.krea2.model import SingleStreamDiT
    get = getattr(model_patcher, "get_model_object", None)
    inner = get("diffusion_model") if callable(get) else None
    if not isinstance(inner, SingleStreamDiT) or not len(inner.blocks):
        raise Krea2NAGUnsupported("Krea 2 NAG requires the native ComfyUI Krea 2 SingleStreamDiT")
    return inner


def extract_negative_context(negative, inner) -> torch.Tensor:
    """The negative CONDITIONING tensor used as the NAG text context.

    Exactly one plain text entry is supported. Area, mask, timestep-range,
    hook, control and reference entries change which model evaluations a
    condition applies to and have no defined single-context NAG meaning.
    """
    if not isinstance(negative, (list, tuple)) or len(negative) != 1:
        raise Krea2NAGUnsupported(
            "Krea 2 NAG uses the negative CONDITIONING as its text context and needs exactly one "
            "conditioning entry; combine or encode a single negative prompt"
        )
    entry = negative[0]
    if not isinstance(entry, (list, tuple)) or len(entry) != 2 or not isinstance(entry[1], dict):
        raise Krea2NAGUnsupported("negative CONDITIONING entry is malformed")
    tensor, options = entry
    unknown = sorted(str(k) for k in options if k not in _BENIGN_COND_KEYS)
    if unknown:
        raise Krea2NAGUnsupported(
            "Krea 2 NAG cannot use a negative CONDITIONING with " + ", ".join(unknown) +
            "; connect a plain text-encoded negative prompt"
        )
    expected = inner.txtlayers * inner.txtdim
    if (not torch.is_tensor(tensor) or tensor.ndim != 3 or tensor.shape[1] < 1
            or tensor.shape[2] != expected or not tensor.is_floating_point()):
        raise Krea2NAGUnsupported(
            f"Krea 2 NAG needs negative conditioning of shape (batch, tokens, {expected}) from the "
            "Krea 2 text encoder (CLIPLoader type 'krea2')"
        )
    return tensor


def is_kj_loader_sage(override):
    """Recognize KJ diffusion loader and Sage patch node dispatchers."""
    if not isinstance(override, FunctionType):
        return False
    module = sys.modules.get(override.__module__)
    if (module is None or not module.__name__.endswith(".nodes.model_optimization_nodes")
            or override.__globals__ is not vars(module)):
        return False
    loads = (getattr(getattr(module, "DiffusionModelLoaderKJ", None), "patch_and_load", None),
             getattr(getattr(module, "PathchSageAttentionKJ", None), "patch", None))
    factory = getattr(module, "get_sage_func", None)
    if (not isinstance(factory, FunctionType)
            or not any(isinstance(load, FunctionType)
                       and any(code is override.__code__ for code in load.__code__.co_consts)
                       for load in loads)
            or override.__name__ != "attention_override_sage"
            or override.__code__.co_freevars != ("new_attention",)):
        return False
    try:
        attention = getattr(override.__closure__[0].cell_contents, "__wrapped__", None)
    except ValueError:  # empty closure cell
        return False
    return (isinstance(attention, FunctionType) and attention.__globals__ is vars(module)
            and any(code is attention.__code__ for code in factory.__code__.co_consts))


def is_core_attention_backend(override):
    """Recognize the built-in selector's dense PyTorch or Kitchen override."""
    if not isinstance(override, FunctionType):
        return False

    from comfy.ldm.modules import attention
    from comfy.model_patcher import ModelPatcher

    setter = getattr(ModelPatcher, "set_model_optimized_attention", None)
    if (not isinstance(setter, FunctionType) or override.__globals__ is not setter.__globals__
            or not any(code is override.__code__ for code in setter.__code__.co_consts)
            or override.__code__.co_freevars != ("optimized_attention",)):
        return False
    try:
        backend = override.__closure__[0].cell_contents
    except ValueError:  # empty closure cell
        return False
    if backend is not attention.attention_pytorch:
        kitchen = getattr(attention, "attention_comfy_kitchen_int8", None)
        if kitchen is None or backend is not kitchen:
            return False
    return getattr(override, "container_function", None) is getattr(backend, "container_function", None)


def attention_override_supported(override):
    return (override is None or getattr(override, "_sol_krea2_owner", None) is not None
            or is_core_attention_backend(override) or is_kj_loader_sage(override))


def _verified_mode_explorer(model_options, registered=None):
    patches = model_options.get("transformer_options", {}).get("patches", {})
    hooks = patches.get("attn1_output_patch", ())
    if len(hooks) != 1:
        return False
    hook = hooks[0]
    module = sys.modules.get(getattr(hook, "__module__", None))
    return (module is not None and module.__name__.endswith("mode_explorer.runtime")
            and getattr(module, "NAG_COMPOSITION_API", None) == MODE_EXPLORER_NAG_API
            and hook is getattr(module, "attention_feature", None)
            and callable(getattr(module, "supports_nag_composition", None))
            and module.supports_nag_composition(model_options, registered))


def _check_transformer_options(model_options: dict, registered=None) -> None:
    trans = model_options.get("transformer_options", {}) or {}
    if not isinstance(trans, dict):
        raise Krea2NAGUnsupported("malformed transformer options")
    if OPTIONS_KEY in trans:
        raise Krea2NAGUnsupported("Krea 2 NAG is already installed on this model branch")
    patches = trans.get("patches", {}) or {}
    blocked = sorted(k for k in ("attn1_patch", "attn1_output_patch", "post_input") if patches.get(k))
    if "attn1_output_patch" in blocked and _verified_mode_explorer(model_options, registered):
        blocked.remove("attn1_output_patch")
    if blocked:
        # These patches address [text | image] by position or append inputs;
        # the appended negative text rows would be treated as image tokens.
        raise Krea2NAGUnsupported(
            "Krea 2 NAG cannot be combined with attention or input patches (" + ", ".join(blocked) +
            "); production ModeExplorer requires its NAG composition update; other attention edits are not qualified"
        )
    if trans.get("patches_replace"):
        raise Krea2NAGUnsupported("Krea 2 NAG cannot be combined with block replacement patches")
    wrappers = trans.get("wrappers", {}) or {}
    if isinstance(wrappers, dict):
        for kind, owners in wrappers.items():
            if isinstance(owners, dict) and "diffaid_krea2_text_residual" in owners:
                raise Krea2NAGUnsupported("Krea 2 NAG cannot be combined with Diff-Aid text residual patches")
    override = trans.get("optimized_attention_override")
    if not attention_override_supported(override):
        raise Krea2NAGUnsupported(
            "Krea 2 NAG cannot verify attention override "
            + getattr(override, "__module__", type(override).__module__) + "."
            + getattr(override, "__qualname__", type(override).__qualname__)
            + "; supported overrides: ComfyUI PyTorch/Comfy Kitchen INT8, KJ Sage and Sol-Krea2"
        )


class Krea2NAG:
    """One immutable NAG (or ASAG) configuration bound to one Krea 2 model and stage.

    The negative conditioning is snapshotted into a private copy at
    installation, so later replacement or in-place modification of the source
    CONDITIONING cannot change this pass, and the device copies cached from
    the snapshot cannot become stale. Identity attributes cannot be
    reassigned. (Inference-mode tensors carry no version counter, so the
    snapshot's privacy, not a version check, provides the guarantee.)

    With ASAG, ``negative`` is the global text reference (zero or provided
    conditioning) when one is used, and ``references`` lists every appended
    reference text stream in sequence order. ``negative_tokens`` is the total
    number of appended text rows.
    """

    api = API_VERSION
    _FROZEN = ("settings", "negative", "inner", "stage", "blocks", "post_input", "asag", "references")

    def __init__(self, settings: NAGSettings, negative: torch.Tensor, inner, stage: str, *,
                 references=None):
        if not isinstance(settings, NAGSettings):
            raise TypeError("settings must be NAGSettings")
        snapshot = negative.detach().clone()
        set_ = object.__setattr__
        set_(self, "settings", settings)
        set_(self, "negative", snapshot)
        set_(self, "inner", inner)
        set_(self, "stage", stage)
        set_(self, "blocks", len(inner.blocks))
        set_(self, "asag", settings.asag)
        set_(self, "_stats", NAGStats())
        set_(self, "_auxiliary_stats", ContextVar("krea2_nag_auxiliary_stats", default=None))
        set_(self, "post_input", _PostInput(self))
        set_(self, "_device_context", {})
        streams = ()
        if settings.asag is not None:
            # (kind, private snapshot or None for zeros of the positive length)
            streams = tuple((kind, None if tensor is None else
                             (snapshot if tensor is negative else tensor.detach().clone()))
                            for kind, tensor in (references or ()))
            cfg = settings.asag
            try:
                set_(self, "_block_weights", ops.parse_block_spec(cfg.block_selection, len(inner.blocks)))
                set_(self, "_residual_weights", ops.parse_block_spec(cfg.text_residual_blocks, len(inner.blocks)))
            except ValueError as exc:
                raise Krea2NAGUnsupported(str(exc)) from None
            set_(self, "_stage_scale", cfg.stage_scale(stage))
            set_(self, "_spec", cfg.correction_spec)
        set_(self, "references", streams)

    def __setattr__(self, name, value):
        if name in self._FROZEN:
            raise AttributeError(f"Krea2NAG.{name} is fixed at installation")
        object.__setattr__(self, name, value)

    @property
    def stats(self) -> NAGStats:
        auxiliary = self._auxiliary_stats.get()
        return self._stats if auxiliary is None else auxiliary

    @contextmanager
    def auxiliary_scope(self):
        """Use the same guided operator, without advancing main-run witnesses."""
        token = self._auxiliary_stats.set(NAGStats())
        try:
            yield
            self.verify()
        finally:
            self._auxiliary_stats.reset(token)

    def image_slice(self, options, total, count):
        """Exact generated-image rows for a verified post-attention consumer."""
        start, end = options["img_slice"]
        override = options.get("optimized_attention_override")
        if type(override) is _AttentionOverride:
            call = override._krea2_nag_call
            if (call.owner is self and call.total == total == end
                    and call.positive_tokens == start and call.image_tokens == count
                    and not options.get("reference_image_num_tokens")):
                return start, start + count
        elif (0 <= start < end == total and start + count == end
              and not options.get("reference_image_num_tokens")):
            return start, end
        raise RuntimeError("Krea 2 NAG could not verify the generated-image token slice")

    @property
    def negative_tokens(self) -> int:
        """Appended text rows (text fusion preserves the token count).

        Legacy NAG: the negative text length. ASAG: all appended reference
        streams; a zero reference without a snapshot contributes its runtime
        length, unknown before the first evaluation and counted as 0 here.
        """
        if self.asag is None:
            return int(self.negative.shape[1])
        return sum(int(t.shape[1]) for _, t in self.references if t is not None)

    # -- regime --------------------------------------------------------------
    def _window(self, options: dict):
        """(inside, sigma) for a partial window. One host transfer per evaluation."""
        sigmas = options.get("sigmas")
        if not torch.is_tensor(sigmas) or sigmas.numel() < 1:
            raise RuntimeError("Krea 2 NAG needs the denoiser sigma of each evaluation for its sigma window")
        values = ops.sigma_values(sigmas)
        inside = {self.settings.contains(v) for v in values}
        if len(inside) != 1:
            raise RuntimeError("Krea 2 NAG: batch rows straddle the sigma window in one evaluation")
        return inside.pop(), values[0]

    def _evaluation(self, options: dict):
        """(active, sigma or None, weight) of one model evaluation.

        ``weight`` is the ASAG sigma-schedule weight times the stage
        multiplier (1 for legacy NAG). A zero weight is inactive, so the
        evaluation runs the native path.
        """
        settings = self.settings
        if settings.full_window and settings.constant_operator:
            return True, None, (1.0 if self.asag is None else self._stage_scale)
        inside, sigma = self._window(options)
        if not inside:
            return False, sigma, 0.0
        if self.asag is None:
            return True, sigma, 1.0
        sigmas = options["sigmas"]
        rows = ops.sigma_values(sigmas) if sigmas.numel() > 1 else [sigma]
        weights = {settings.schedule_weight(v) for v in rows}
        if len(weights) != 1:
            raise RuntimeError("Krea 2 ASAG: batch rows have different sigma-schedule weights in one evaluation")
        weight = weights.pop() * self._stage_scale
        return weight > 0.0, sigma, weight

    def active(self, options: dict) -> bool:
        """Whether NAG modifies the model evaluation described by ``options``.

        A full window needs no sigma read; a partial window reads the per-row
        denoiser sigma once per model evaluation, never per block.
        """
        if self.settings.full_window and self.settings.constant_operator:
            return True
        inside, sigma, _ = self._evaluation(options)
        if inside:
            self.stats.note_sigma(sigma)
        return inside

    def regime(self, options: dict):
        """Guidance regime of an evaluation (no side effects): None if it never changes.

        Legacy NAG and constant ASAG schedules report window membership
        (True/False). A sigma-varying ASAG schedule reports ``("asag",
        weight)`` inside the window, so a forecaster never shares history
        between evaluations whose effective operator differs.
        """
        settings = self.settings
        if settings.full_window and settings.constant_operator:
            return None
        active, _, weight = self._evaluation(options)
        if not active:
            return False
        if settings.constant_operator:
            return True
        return ("asag", weight)

    # -- execution -----------------------------------------------------------
    def _encode(self, key, tensor: torch.Tensor, batch: int, device, dtype, options: dict) -> torch.Tensor:
        cache_key = (key, device, dtype)
        context = self._device_context.get(cache_key)
        if context is None:
            # Same cast as BaseModel._apply_model applies to the positive context.
            import comfy.model_management
            context = comfy.model_management.cast_to_device(tensor, device, dtype)
            self._device_context[cache_key] = context
        import comfy.utils
        context = comfy.utils.repeat_to_batch_size(context, batch)
        inner = self.inner
        # Native unmasked text fusion with the active (patched) weights.
        text = inner.txtfusion(inner._unpack_context(context), mask=None, transformer_options=options)
        return inner.txtmlp(text)

    def negative_text(self, batch: int, device, dtype, options: dict) -> torch.Tensor:
        return self._encode("negative", self.negative, batch, device, dtype, options)

    def reference_texts(self, txt: torch.Tensor, options: dict):
        """Fused text rows of every ASAG reference stream, in sequence order."""
        batch, length = txt.shape[0], txt.shape[1]
        inner = self.inner
        out = []
        for kind, tensor in self.references:
            if tensor is None:
                # ConditioningZeroOut of the positive prompt: zeros of its length.
                context = torch.zeros((batch, length, inner.txtlayers * inner.txtdim),
                                      device=txt.device, dtype=txt.dtype)
                text = inner.txtmlp(inner.txtfusion(inner._unpack_context(context), mask=None,
                                                    transformer_options=options))
            else:
                text = self._encode(kind, tensor, batch, txt.device, txt.dtype, options)
            out.append((kind, text))
        return out

    def block_weight(self, block: int) -> float:
        return self._block_weights[block]

    def residual_weight(self, block: int) -> float:
        return self._residual_weights[block]

    def describe_stats(self) -> str:
        s = self.stats
        window = ""
        if s.active_sigma_max is not None:
            window = f" guided_sigma_range=[{s.active_sigma_min:.4g}, {s.active_sigma_max:.4g}]"
        text = (f"native_forwards={s.forwards} nag_forwards={s.active_forwards} "
                f"unguided_forwards={s.forwards - s.active_forwards} "
                f"guided_attention_calls={s.guided_attention_calls}{window}")
        if self.asag is not None:
            weights = ""
            if s.weight_max is not None:
                weights = f" schedule_weight_range=[{s.weight_min:.4g}, {s.weight_max:.4g}]"
            text += (f" corrected_attention_calls={s.corrected_attention_calls}"
                     f" reference_attention_calls={s.reference_attention_calls}"
                     f" partition_attention_calls={s.partition_attention_calls}"
                     f" text_residual_calls={s.text_residual_calls}"
                     f" execution={'+'.join(s.executions) or 'none'}{weights}")
        return text

    def describe_diagnostics(self) -> Optional[str]:
        """Compact ASAG diagnostics (one device-to-host transfer), or None."""
        acc = self.stats.diagnostics
        if acc is None:
            return None
        d = dict(zip(ops.DIAG_FIELDS, acc.cpu().tolist()))
        elements, tokens = d["elements"], d["tokens"]
        if elements <= 0:
            return "no corrected image tokens"

        def rms(key):
            return math.sqrt(max(d[key], 0.0) / elements)

        parts = [f"native_rms={rms('base_sq'):.4g}"]
        if d["reference_sq"] > 0:
            parts.append(f"reference_rms={rms('reference_sq'):.4g} raw_contrast_rms={rms('raw_sq'):.4g}")
        if d["concept_sq"] > 0:
            parts.append(f"concept_contrast_rms={rms('concept_sq'):.4g}")
        parts.append(f"effective_correction_rms={rms('correction_sq'):.4g}")
        parts.append(f"clip_fraction={d['clipped'] / tokens:.4g} mean_bound_factor={d['factor_sum'] / tokens:.4g}")
        if d["parallel_sq"] > 0 or d["orthogonal_sq"] > 0:
            parts.append(f"pre_bound_parallel_rms={rms('parallel_sq'):.4g} "
                         f"pre_bound_orthogonal_rms={rms('orthogonal_sq'):.4g}")
        if d["mass_samples"] > 0:
            parts.append(f"text_mass_native={d['text_mass_native'] / d['mass_samples']:.4g} "
                         f"text_mass_adjusted={d['text_mass_adjusted'] / d['mass_samples']:.4g} "
                         f"rebalance_rms={rms('rebalance_sq'):.4g}")
        return " ".join(parts)

    def verify(self) -> None:
        """Fail if a guided forward did not reach every native block."""
        s = self.stats
        if s.guided_attention_calls != s.active_forwards * self.blocks:
            raise RuntimeError(
                "Krea 2 NAG guided %d block attention calls for %d NAG evaluations of a %d-block model; "
                "an incompatible patch or wrapper bypassed native Krea 2 blocks"
                % (s.guided_attention_calls, s.active_forwards, self.blocks)
            )


class _PostInput:
    """Native ``post_input`` patch; appends negative text and arms the override."""

    def __init__(self, owner: Krea2NAG):
        self.owner = owner

    def __call__(self, data: dict) -> dict:
        owner = self.owner
        options = data["transformer_options"]
        owner.stats.forwards += 1
        if owner.asag is not None:
            return self._asag(data, options)
        if not owner.active(options):
            return data
        branches = options.get("cond_or_uncond")
        if branches is not None and any(b != 0 for b in branches):
            raise RuntimeError(
                "Krea 2 NAG requires CFG 1.0: an unconditional branch was evaluated together with NAG"
            )
        if options.get("reference_image_num_tokens"):
            raise RuntimeError(
                "Krea 2 NAG does not support reference latents (Krea 2 edit / reference conditioning); "
                "remove the references or disable NAG"
            )
        if "optimized_attention_override" in options and getattr(
                options["optimized_attention_override"], "_krea2_nag_call", None) is not None:
            raise RuntimeError("Krea 2 NAG was re-entered within one model evaluation")
        img, txt = data["img"], data["txt"]
        if img.ndim != 3 or txt.ndim != 3 or img.shape[0] != txt.shape[0]:
            raise RuntimeError("Krea 2 NAG received an unexpected native input layout")
        negative = owner.negative_text(txt.shape[0], txt.device, txt.dtype, options)
        if negative.shape[0] != txt.shape[0] or negative.shape[2] != img.shape[2]:
            raise RuntimeError("Krea 2 NAG negative text features do not match the image stream")
        call = _Call(owner, txt.shape[1], img.shape[1], negative.shape[1])
        previous = options.get("optimized_attention_override")
        if not attention_override_supported(previous):
            raise Krea2NAGUnsupported("Krea 2 NAG attention override changed to an unverified dispatcher")
        options["optimized_attention_override"] = _AttentionOverride(call, previous)
        out = dict(data)
        out["img"] = torch.cat((img, negative), dim=1)
        img_ids = data["img_ids"]
        out["img_ids"] = torch.cat((img_ids, img_ids.new_zeros(
            (img_ids.shape[0], negative.shape[1], img_ids.shape[2]))), dim=1)
        owner.stats.active_forwards += 1
        return out

    def _asag(self, data: dict, options: dict) -> dict:
        owner = self.owner
        cfg = owner.asag
        active, sigma, weight = owner._evaluation(options)
        if not active:
            return data
        if sigma is not None:
            owner.stats.note_sigma(sigma)
        owner.stats.note_weight(weight)
        branches = options.get("cond_or_uncond")
        if branches is not None and any(b != 0 for b in branches):
            raise RuntimeError(
                "Krea 2 ASAG requires CFG 1.0: an unconditional branch was evaluated together with ASAG"
            )
        if options.get("reference_image_num_tokens"):
            raise RuntimeError(
                "Krea 2 ASAG does not support reference latents (Krea 2 edit / reference conditioning)"
            )
        if "optimized_attention_override" in options and getattr(
                options["optimized_attention_override"], "_krea2_nag_call", None) is not None:
            raise RuntimeError("Krea 2 ASAG was re-entered within one model evaluation")
        img, txt = data["img"], data["txt"]
        if img.ndim != 3 or txt.ndim != 3 or img.shape[0] != txt.shape[0]:
            raise RuntimeError("Krea 2 ASAG received an unexpected native input layout")
        previous = options.get("optimized_attention_override")
        if not attention_override_supported(previous):
            raise Krea2NAGUnsupported("Krea 2 ASAG attention override changed to an unverified dispatcher")
        sol = previous is not None and getattr(previous, "_sol_krea2_owner", None) is not None
        if sol and (cfg.reference_mode == "image_only" or cfg.uses_concept or len(owner.references) != 1
                    or owner.references[0][1] is None):
            raise Krea2NAGUnsupported(
                "Krea 2 ASAG with the Sol-Krea2 attention override supports only one snapshotted text "
                "reference (zero or provided conditioning) without concept guidance"
            )
        execution, kernel = _resolve_execution(owner, txt.device, txt.dtype, previous)
        owner.stats.note_execution(execution)
        streams = owner.reference_texts(txt, options)
        rows, start = [], txt.shape[1] + img.shape[1]
        for kind, text in streams:
            if text.shape[0] != txt.shape[0] or text.shape[2] != img.shape[2]:
                raise RuntimeError("Krea 2 ASAG reference text features do not match the image stream")
            rows.append((kind, start, int(text.shape[1])))
            start += int(text.shape[1])
        call = _Call(owner, txt.shape[1], img.shape[1], sum(r[2] for r in rows),
                     streams=tuple(rows), weight=weight, execution=execution, kernel=kernel)
        options["optimized_attention_override"] = _AttentionOverride(call, previous)
        out = dict(data)
        if streams:
            out["img"] = torch.cat((img,) + tuple(text for _, text in streams), dim=1)
            img_ids = data["img_ids"]
            out["img_ids"] = torch.cat((img_ids, img_ids.new_zeros(
                (img_ids.shape[0], call.negative_tokens, img_ids.shape[2]))), dim=1)
        owner.stats.active_forwards += 1
        return out


def _selected_backend(owner: Krea2NAG, previous) -> Optional[str]:
    """Name of a selected non-default attention backend, or None for plain PyTorch/global dispatch."""
    if previous is not None:
        if is_core_attention_backend(previous):
            from comfy.ldm.modules import attention
            backend = previous.__closure__[0].cell_contents
            return None if backend is attention.attention_pytorch else "Comfy Kitchen INT8 (model selector)"
        return "Sol-Krea2" if getattr(previous, "_sol_krea2_owner", None) is not None else "KJ Sage"
    methods = sorted({str(getattr(getattr(b.attn, "comfy_attention", None), "method", None))
                      for b in owner.inner.blocks
                      if getattr(getattr(b.attn, "comfy_attention", None), "function", None) is not None})
    return ("per-block ComfyAttention " + ",".join(methods)) if methods else None


def _resolve_execution(owner: Krea2NAG, device, dtype, previous):
    """('backend' | 'partitioned', kernel) for an ASAG evaluation on ``device``.

    ``auto`` keeps a selected quantized or approximate attention backend
    (backend execution) unless rebalancing needs partition statistics.
    """
    cfg = owner.asag
    if cfg.execution == "backend":
        if cfg.needs_partitions:
            raise Krea2NAGUnsupported(
                "text_attention_gain != 1 needs execution=partitioned (exact text-mass rebalancing needs "
                "attention log-sum-exp statistics, which the block attention backends do not return)"
            )
        return "backend", None
    selected = _selected_backend(owner, previous)
    if cfg.execution == "auto" and selected is not None and not cfg.needs_partitions:
        _log_once(owner, ("auto", selected),
                  "Krea 2 ASAG execution=auto keeps the selected attention backend (%s): backend execution", selected)
        return "backend", None
    eligible = previous is None or is_core_attention_backend(previous) or is_kj_loader_sage(previous)
    if not eligible:
        failures = ("the active attention override (Sol-Krea2) is a sparse approximation without "
                    "partition statistics",)
        kernel = None
    else:
        head_dim = owner.inner.blocks[0].attn.headdim
        kernel, failures = ops.lse_kernel(device, dtype, head_dim)
    if kernel is not None:
        _log_once(owner, ("partitioned", kernel.name, str(device), str(dtype)),
                  "Krea 2 ASAG partitioned execution: guided blocks compute image-row attention with %s on %s %s "
                  "(exact log-sum-exp recombination)%s", kernel.name, device, dtype,
                  "" if selected is None else "; positive text rows keep " + selected)
        return "partitioned", kernel
    if cfg.execution == "partitioned" or cfg.needs_partitions:
        raise Krea2NAGUnsupported(
            "Krea 2 ASAG partitioned execution is unavailable on %s %s (%s); use execution=backend and "
            "text_attention_gain=1" % (device, dtype, "; ".join(failures) or "no fused LSE kernel")
        )
    _log_once(owner, ("fallback", str(device), str(dtype)),
              "Krea 2 ASAG execution=auto: no verified partition kernel on %s %s (%s); backend execution",
              device, dtype, "; ".join(failures))
    return "backend", None


def _log_once(owner, key, message, *args):
    seen = owner.__dict__.setdefault("_logged", set())
    if key not in seen:
        seen.add(key)
        _LOGGER.info(message, *args)


@dataclass
class _Call:
    owner: Krea2NAG
    positive_tokens: int
    image_tokens: int
    negative_tokens: int
    # ASAG: (kind, first row, tokens) of every appended reference text stream.
    streams: tuple = ()
    weight: float = 1.0
    execution: Optional[str] = None
    kernel: Any = None

    @property
    def total(self) -> int:
        return self.positive_tokens + self.image_tokens + self.negative_tokens


def _backend(owner: Krea2NAG, block: int, func):
    """The attention function this block would use without an override.

    Current ComfyUI lets each Attention carry a ``comfy_attention`` preference
    (e.g. Comfy Kitchen INT8 or Sol attention). An override hides it from the
    call, so recover the block's own preference explicitly.
    """
    attn = getattr(owner.inner.blocks[block], "attn", None)
    preferred = getattr(getattr(attn, "comfy_attention", None), "function", None)
    return preferred if preferred is not None else func


def _heads_last(x: torch.Tensor) -> torch.Tensor:
    """(B, H, L, D) -> (B, L, H*D)."""
    b, h, l, d = x.shape
    return x.permute(0, 2, 1, 3).reshape(b, l, h * d)


class _AttentionOverride:
    """Per-evaluation dual-context attention with NAG on the image rows."""

    def __init__(self, call: _Call, previous):
        self._krea2_nag_call = call
        self.previous = previous
        self._sol_status = None
        if previous is not None and getattr(previous, "_sol_krea2_owner", None) is not None:
            import sys
            module = sys.modules.get(getattr(previous, "__module__", None))
            status = getattr(module, "spectrum_runtime_status", None)
            self._sol_status = status if callable(status) else None

    def _sol_sparse_calls(self):
        if self._sol_status is None:
            return None
        status = self._sol_status(self.previous)
        return None if status is None else status.get("sparse_calls")

    def _counted(self, context, *args, **kwargs):
        """Delegate one context call; attribute Sol sparse calls to the context."""
        before = self._sol_sparse_calls()
        out = self._delegate(*args, **kwargs)
        if self._sol_status is not None:
            after = self._sol_sparse_calls()
            stats = self._krea2_nag_call.owner.stats
            if before is None or after is None:
                stats.sol_unwitnessed += 1
            elif context == "positive":
                stats.sol_positive_sparse += after - before
            else:
                stats.sol_negative_sparse += after - before
        return out

    def _delegate(self, func, q, k, v, heads, options, **kwargs):
        if self.previous is not None:
            return self.previous(func, q, k, v, heads, transformer_options=options, **kwargs)
        block = options.get("block_index") if isinstance(options, dict) else None
        owner = self._krea2_nag_call.owner
        fn = _backend(owner, block, func) if type(block) is int and 0 <= block < owner.blocks else func
        return fn(q, k, v, heads, transformer_options=options, **kwargs)

    def __call__(self, func, q, k, v, heads, mask=None, attn_precision=None,
                 skip_reshape=False, skip_output_reshape=False, **kwargs):
        call = self._krea2_nag_call
        owner = call.owner
        options = kwargs.pop("transformer_options", None)
        block = options.get("block_index") if isinstance(options, dict) else None
        main = (isinstance(options, dict) and options.get("block_type") == "single"
                and options.get("total_blocks") == owner.blocks
                and type(block) is int and 0 <= block < owner.blocks
                and torch.is_tensor(q) and q.ndim == 4 and q.shape[2] == call.total)
        common = dict(mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape,
                      skip_output_reshape=skip_output_reshape, **kwargs)
        if not main:
            owner.stats.passthrough_attention_calls += 1
            return self._delegate(func, q, k, v, heads, options, **common)
        if (mask is not None or not skip_reshape or skip_output_reshape
                or k.shape[:3] != q.shape[:3] or v.shape[:3] != q.shape[:3]):
            raise RuntimeError(
                "Krea 2 NAG: unexpected attention format in block %d (mask or layout changed by "
                "another patch)" % block
            )
        if owner.asag is not None:
            return self._asag(func, q, k, v, heads, options, common, block)
        p, i, n = call.positive_tokens, call.image_tokens, call.negative_tokens
        positive_options = dict(options)
        positive_options["img_slice"] = [p, p + i]
        # The positive context [positive text | image] is a zero-copy prefix.
        positive = self._counted("positive", func, q[:, :, :p + i], k[:, :, :p + i], v[:, :, :p + i], heads,
                                 positive_options, **common)
        negative_options = dict(options)
        if self.previous is None:
            # Native dispatch: [image | negative text] is the zero-copy suffix
            # of the joint sequence. RoPE is already applied, and attention is
            # equivariant to permuting query, key and value rows together, so
            # this is the same attention as [negative text | image] without
            # copying the image Q/K/V.
            negative_options["img_slice"] = [0, i]
            negative = self._delegate(func, q[:, :, p:], k[:, :, p:], v[:, :, p:], heads,
                                      negative_options, **common)
            negative_image, negative_text = slice(0, i), slice(i, i + n)
        else:
            # Preserve [text | image] ordering for explicit overrides, including
            # approximate attention backends with token-block statistics.
            negative_options["img_slice"] = [n, n + i]
            qn = torch.cat((q[:, :, p + i:], q[:, :, p:p + i]), dim=2)
            kn = torch.cat((k[:, :, p + i:], k[:, :, p:p + i]), dim=2)
            vn = torch.cat((v[:, :, p + i:], v[:, :, p:p + i]), dim=2)
            negative = self._counted("negative", func, qn, kn, vn, heads, negative_options, **common)
            del qn, kn, vn
            negative_image, negative_text = slice(n, n + i), slice(0, n)
        if (positive.ndim != 3 or positive.shape[1] != p + i or negative.shape[1] != n + i
                or negative.shape[2] != positive.shape[2]):
            raise RuntimeError("Krea 2 NAG: attention backend returned an unexpected layout")
        # Guide in place (chunked FP32), keep only the small negative text rows,
        # and release the negative attention output before assembling.
        normalized_attention_guidance(positive[:, p:], negative[:, negative_image], owner.settings.scale,
                                      owner.settings.tau, owner.settings.alpha, out=positive[:, p:])
        negative = negative[:, negative_text].clone()
        out = torch.cat((positive, negative), dim=1)
        owner.stats.guided_attention_calls += 1
        return out

    # -- ASAG ------------------------------------------------------------------
    def _asag(self, func, q, k, v, heads, options, common, block):
        call = self._krea2_nag_call
        owner = call.owner
        cfg = owner.asag
        stats = owner.stats
        w = call.weight * owner.block_weight(block)
        global_coef = cfg.strength * w
        concept_coef = cfg.concept_strength * w
        log_gain = cfg.log_gain * w if cfg.rebalances else 0.0
        corrects = cfg.corrects and w > 0.0
        residual = cfg.text_residual_strength * call.weight * owner.residual_weight(block)
        if call.execution == "partitioned" and (corrects or log_gain):
            out = self._asag_partitioned(func, q, k, v, heads, options, common, global_coef, concept_coef,
                                         log_gain, corrects)
        else:
            out = self._asag_backend(func, q, k, v, heads, options, common, global_coef, concept_coef, corrects)
        if corrects or log_gain:
            stats.corrected_attention_calls += 1
        if residual > 0.0:
            # Scale this block's attention residual update of the positive text
            # rows: wo has no bias and the sigmoid gate is elementwise, so
            # pregate * wo((s * a) * gate) == s * (pregate * wo(a * gate)).
            out[:, :call.positive_tokens].mul_(1.0 + residual)
            stats.text_residual_calls += 1
        stats.guided_attention_calls += 1
        return out

    def _context_qkv(self, x, p, i, start, n):
        """Q/K/V rows of the reference context [image | text] (native) or [text | image]."""
        if self.previous is None:
            if start == p + i:
                return x[:, :, p:start + n], (0, i), (i, i + n)
            return torch.cat((x[:, :, p:p + i], x[:, :, start:start + n]), dim=2), (0, i), (i, i + n)
        return torch.cat((x[:, :, start:start + n], x[:, :, p:p + i]), dim=2), (n, n + i), (0, n)

    def _asag_backend(self, func, q, k, v, heads, options, common, global_coef, concept_coef, corrects):
        """Every context through the block's own attention backend."""
        call = self._krea2_nag_call
        owner = call.owner
        cfg = owner.asag
        stats = owner.stats
        p, i = call.positive_tokens, call.image_tokens
        positive_options = dict(options)
        positive_options["img_slice"] = [p, p + i]
        positive = self._counted("positive", func, q[:, :, :p + i], k[:, :, :p + i], v[:, :, :p + i], heads,
                                 positive_options, **common)
        if positive.ndim != 3 or positive.shape[1] != p + i:
            raise RuntimeError("Krea 2 ASAG: attention backend returned an unexpected layout")
        references, texts = [], []
        for kind, start, n in call.streams:
            coef = global_coef if kind == "global" else concept_coef
            ctx_options = dict(options)
            if not (corrects and coef > 0.0):
                # The reference image rows are unused in this block; only the
                # reference text stream must advance (its later blocks depend on it).
                if call.kernel is not None:
                    texts.append(_heads_last(self._partition_rows(q, k, v, p, i, start, n, common))
                                 .to(positive.dtype))
                    continue
                if self.previous is None:
                    kc, image_rows, _ = self._context_qkv(k, p, i, start, n)
                    vc, _, _ = self._context_qkv(v, p, i, start, n)
                    ctx_options["img_slice"] = list(image_rows)
                    rows = self._delegate(func, q[:, :, start:start + n], kc, vc, heads, ctx_options, **common)
                    del kc, vc
                    if rows.ndim != 3 or rows.shape[1] != n or rows.shape[2] != positive.shape[2]:
                        raise RuntimeError("Krea 2 ASAG: attention backend returned an unexpected layout")
                    texts.append(rows)
                    continue
            qc, image_rows, text_rows = self._context_qkv(q, p, i, start, n)
            kc, _, _ = self._context_qkv(k, p, i, start, n)
            vc, _, _ = self._context_qkv(v, p, i, start, n)
            ctx_options["img_slice"] = list(image_rows)
            result = self._counted("negative", func, qc, kc, vc, heads, ctx_options, **common)
            del qc, kc, vc
            stats.reference_attention_calls += 1
            if result.ndim != 3 or result.shape[1] != n + i or result.shape[2] != positive.shape[2]:
                raise RuntimeError("Krea 2 ASAG: attention backend returned an unexpected layout")
            if corrects and coef > 0.0:
                references.append((kind, coef, result[:, image_rows[0]:image_rows[1]]))
            texts.append(result[:, text_rows[0]:text_rows[1]].clone())
            del result
        if corrects and cfg.uses_image_only and global_coef > 0.0:
            image_options = dict(options)
            image_options["img_slice"] = [0, i]
            image = self._delegate(func, q[:, :, p:p + i], k[:, :, p:p + i], v[:, :, p:p + i], heads,
                                   image_options, **common)
            stats.reference_attention_calls += 1
            if image.ndim != 3 or image.shape[1] != i or image.shape[2] != positive.shape[2]:
                raise RuntimeError("Krea 2 ASAG: attention backend returned an unexpected layout")
            references.insert(0, ("global", global_coef, image))
        if references:
            self._correct_rows(positive[:, p:], references, owner)
        del references
        if not texts:
            return positive
        return torch.cat((positive,) + tuple(texts), dim=1)

    def _correct_rows(self, base_rows, references, owner):
        """In place: base_rows <- bound(sum coef * (base - reference)), chunked FP32."""
        spec = owner._spec
        diag = self._diagnostics(base_rows.device) if owner.asag.diagnostics else None
        tokens = base_rows.shape[1]
        step = ops.token_step(base_rows.shape[0] * base_rows.shape[2])
        for s in range(0, tokens, step):
            e = min(tokens, s + step)
            base = base_rows[:, s:e].float()
            correction = None
            for kind, coef, ref in references:
                term = base - ref[:, s:e].float()
                if diag is not None:
                    slot = "raw_sq" if kind == "global" else "concept_sq"
                    diag[ops.DIAG[slot]] += term.double().square().sum()
                    if kind == "global":
                        diag[ops.DIAG["reference_sq"]] += ref[:, s:e].double().square().sum()
                term.mul_(coef)
                correction = term if correction is None else correction.add_(term)
            result = ops.apply_correction(base, correction, spec, diag)
            base_rows[:, s:e] = result.to(base_rows.dtype)
            del base, correction, result

    def _partition_rows(self, q, k, v, p, i, start, n, common):
        """Exact (B, H, n, D) rows of reference text queries over [reference text | image]."""
        call = self._krea2_nag_call
        kernel, scale = call.kernel, common.get("scale")
        qr = q[:, :, start:start + n]
        rows, _ = ops.combine_partitions((
            ops.attention_lse(kernel, qr, k[:, :, start:start + n], v[:, :, start:start + n], scale),
            ops.attention_lse(kernel, qr, k[:, :, p:p + i], v[:, :, p:p + i], scale)))
        call.owner.stats.partition_attention_calls += 2
        return rows

    def _diagnostics(self, device):
        stats = self._krea2_nag_call.owner.stats
        if stats.diagnostics is None:
            stats.diagnostics = ops.new_diagnostics(device)
        return stats.diagnostics

    def _asag_partitioned(self, func, q, k, v, heads, options, common, global_coef, concept_coef,
                          log_gain, corrects):
        """Image rows from exact key partitions with log-sum-exp statistics.

        One image-key attention (I, lse_I) per block replaces the native joint
        image-row attention and every reference context's image-key work;
        text-key partitions are small. All joint quantities are exact
        recombinations (``krea2_guidance_ops.combine_partitions``).
        """
        call = self._krea2_nag_call
        owner = call.owner
        cfg = owner.asag
        stats = owner.stats
        kernel = call.kernel
        scale = common.get("scale")
        p, i = call.positive_tokens, call.image_tokens
        qi, ki, vi = q[:, :, p:p + i], k[:, :, p:p + i], v[:, :, p:p + i]
        # Positive text rows keep the block's own backend (text queries only).
        text_options = dict(options)
        text_options["img_slice"] = [p, p + i]
        positive_text = self._delegate(func, q[:, :, :p], k[:, :, :p + i], v[:, :, :p + i], heads,
                                       text_options, **common)
        if positive_text.ndim != 3 or positive_text.shape[1] != p:
            raise RuntimeError("Krea 2 ASAG: attention backend returned an unexpected layout")
        image, lse_image = ops.attention_lse(kernel, qi, ki, vi, scale)
        text, lse_text = ops.attention_lse(kernel, qi, k[:, :, :p], v[:, :, :p], scale)
        stats.partition_attention_calls += 2
        b, h, _, d = image.shape
        out = torch.empty((b, call.total, h * d), dtype=positive_text.dtype, device=positive_text.device)
        out[:, :p] = positive_text
        del positive_text
        references = []
        if corrects and cfg.uses_image_only and global_coef > 0.0:
            references.append(("global", global_coef, None, None))
        for kind, start, n in call.streams:
            kr, vr = k[:, :, start:start + n], v[:, :, start:start + n]
            # Reference text rows: queries over [reference text | image].
            out[:, start:start + n] = _heads_last(self._partition_rows(q, k, v, p, i, start, n, common))
            coef = global_coef if kind == "global" else concept_coef
            if corrects and coef > 0.0:
                ref, lse_ref = ops.attention_lse(kernel, qi, kr, vr, scale)
                stats.partition_attention_calls += 1
                references.append((kind, coef, ref, lse_ref))
        stats.reference_attention_calls += len(references)
        diag = self._diagnostics(out.device) if cfg.diagnostics else None
        spec = owner._spec
        step = ops.token_step(b * h * d * 4)
        for s in range(0, i, step):
            e = min(i, s + step)
            img_c = image[:, :, s:e].float()
            lse_i = lse_image[:, :, s:e]
            txt_c = text[:, :, s:e].float()
            mass = ops.text_mass(lse_text[:, :, s:e], lse_i, log_gain).unsqueeze(-1)
            base = torch.addcmul(img_c, mass, txt_c - img_c)
            if diag is not None:
                native = ops.text_mass(lse_text[:, :, s:e], lse_i)
                diag[ops.DIAG["text_mass_native"]] += native.double().sum()
                diag[ops.DIAG["text_mass_adjusted"]] += mass.double().sum()
                diag[ops.DIAG["mass_samples"]] += native.numel()
                if log_gain:
                    native_base = torch.addcmul(img_c, native.unsqueeze(-1), txt_c - img_c)
                    diag[ops.DIAG["rebalance_sq"]] += (base - native_base).double().square().sum()
                    del native_base
                del native
            del txt_c, mass
            correction = None
            for kind, coef, ref, lse_ref in references:
                if ref is None:
                    reference = img_c
                else:
                    ref_c = ref[:, :, s:e].float()
                    ref_mass = ops.text_mass(lse_ref[:, :, s:e], lse_i, log_gain).unsqueeze(-1)
                    reference = torch.addcmul(img_c, ref_mass, ref_c - img_c)
                    del ref_c, ref_mass
                term = _heads_last(base - reference)
                if diag is not None:
                    slot = "raw_sq" if kind == "global" else "concept_sq"
                    diag[ops.DIAG[slot]] += term.double().square().sum()
                    if kind == "global":
                        diag[ops.DIAG["reference_sq"]] += reference.double().square().sum()
                del reference
                term.mul_(coef)
                correction = term if correction is None else correction.add_(term)
            del img_c
            base = _heads_last(base)
            if correction is not None:
                result = ops.apply_correction(base, correction, spec, diag)
            else:
                result = base
                if diag is not None:
                    diag[ops.DIAG["tokens"]] += base.numel() // base.shape[-1]
                    diag[ops.DIAG["elements"]] += base.numel()
                    diag[ops.DIAG["base_sq"]] += base.double().square().sum()
                    diag[ops.DIAG["factor_sum"]] += base.numel() // base.shape[-1]
            out[:, p + s:p + e] = result.to(out.dtype)
            del base, correction, result
        return out


def install(model_options: dict, model_patcher, settings: NAGSettings, negative, stage: str,
            positive=None) -> Optional[Krea2NAG]:
    """Install NAG into ``model_options`` (mutated; pass a private clone).

    Returns the installed owner, or None when this stage is out of scope or the
    settings are an exact identity, in which case nothing is installed.
    ``positive`` is used only by ASAG's zero_conditioning reference (its
    ConditioningZeroOut snapshot); without it the zero reference is built at
    the positive prompt's runtime length.
    """
    if not isinstance(settings, NAGSettings):
        raise TypeError("settings must be NAGSettings")
    if not settings.stage_enabled(stage) or settings.identity:
        return None
    inner = _diffusion_model(model_patcher)
    if settings.asag is not None:
        cfg = settings.asag
        if cfg.stage_scale(stage) == 0.0:
            return None
        references, snapshot = _asag_references(cfg, inner, positive)
        _check_transformer_options(model_options, getattr(model_patcher, "wrappers", None))
        _check_asag_model(cfg, inner)
        owner = Krea2NAG(settings, snapshot, inner, stage, references=references)
    else:
        context = extract_negative_context(negative, inner)
        _check_transformer_options(model_options, getattr(model_patcher, "wrappers", None))
        owner = Krea2NAG(settings, context, inner, stage)
    trans = model_options.setdefault("transformer_options", {})
    patches = dict(trans.get("patches", {}) or {})
    patches["post_input"] = [owner.post_input]
    trans["patches"] = patches
    trans[OPTIONS_KEY] = owner
    return owner


def _check_text_tensor(tensor, inner, name):
    expected = inner.txtlayers * inner.txtdim
    if (not torch.is_tensor(tensor) or tensor.ndim != 3 or tensor.shape[1] < 1
            or tensor.shape[2] != expected or not tensor.is_floating_point()):
        raise Krea2NAGUnsupported(
            f"Krea 2 ASAG needs {name} of shape (batch, tokens, {expected}) from the Krea 2 text encoder "
            "(CLIPLoader type 'krea2')"
        )
    return tensor


def _asag_references(cfg, inner, positive):
    """((kind, tensor or None), ...) and the ``negative`` snapshot of an ASAG owner."""
    references = []
    snapshot = None
    if cfg.uses_global_text_reference:
        if cfg.reference_mode == "provided_conditioning":
            tensor = _check_text_tensor(cfg.reference, inner, "reference_conditioning")
        else:
            tensor = None
            if positive is not None:
                try:
                    tensor = torch.zeros_like(extract_negative_context(positive, inner))
                except Krea2NAGUnsupported:
                    tensor = None  # multi-entry positive: zeros at its runtime length
        references.append(("global", tensor))
        snapshot = tensor
    if cfg.uses_concept:
        references.append(("concept", _check_text_tensor(cfg.concept, inner, "concept_conditioning")))
    if snapshot is None:
        # Spectrum and ModeExplorer read ``negative``; an empty text stream
        # states that no snapshotted global text reference exists.
        snapshot = torch.zeros((1, 0, inner.txtlayers * inner.txtdim))
    return references, snapshot


def _check_asag_model(cfg, inner):
    if cfg.text_residual_strength > 0.0:
        for index, block in enumerate(inner.blocks):
            if getattr(block.attn.wo, "bias", None) is not None:
                raise Krea2NAGUnsupported(
                    f"ASAG text residual guidance needs bias-free attention output projections "
                    f"(block {index} has a bias), so that scaling the attention output scales the residual update"
                )


def installed(model_options: dict) -> Optional[Krea2NAG]:
    trans = (model_options or {}).get("transformer_options", {}) or {}
    owner = trans.get(OPTIONS_KEY)
    return owner if isinstance(owner, Krea2NAG) else None


def preflight(model_patcher, settings: NAGSettings, negative, positive=None) -> None:
    """Reject an unsupported NAG configuration before any sampling work."""
    inner = _diffusion_model(model_patcher)
    if settings.asag is None:
        extract_negative_context(negative, inner)
    else:
        cfg = settings.asag
        try:
            ops.parse_block_spec(cfg.block_selection, len(inner.blocks))
            ops.parse_block_spec(cfg.text_residual_blocks, len(inner.blocks))
        except ValueError as exc:
            raise Krea2NAGUnsupported(str(exc)) from None
        _asag_references(cfg, inner, positive)
        _check_asag_model(cfg, inner)
        override = ((getattr(model_patcher, "model_options", {}) or {}).get("transformer_options", {})
                    or {}).get("optimized_attention_override")
        if (cfg.execution == "backend" and cfg.needs_partitions):
            raise Krea2NAGUnsupported("text_attention_gain != 1 needs execution=partitioned or auto")
        if (override is not None and getattr(override, "_sol_krea2_owner", None) is not None
                and (cfg.execution == "partitioned" or cfg.needs_partitions)):
            raise Krea2NAGUnsupported(
                "Krea 2 ASAG partitioned execution and text attention rebalancing are unavailable with the "
                "Sol-Krea2 sparse attention override"
            )
    for entry in positive or ():
        if (isinstance(entry, (list, tuple)) and len(entry) == 2 and isinstance(entry[1], dict)
                and entry[1].get("reference_latents")):
            raise Krea2NAGUnsupported(
                "Krea 2 NAG does not support reference latents (Krea 2 edit / reference conditioning); "
                "remove the references from the positive conditioning or disable NAG"
            )
    _check_transformer_options(getattr(model_patcher, "model_options", {}) or {},
                               getattr(model_patcher, "wrappers", None))


def describe_backend(model_patcher) -> str:
    """The attention dispatch both NAG contexts use (diagnostic only)."""
    inner = _diffusion_model(model_patcher)
    trans = (getattr(model_patcher, "model_options", {}) or {}).get("transformer_options", {}) or {}
    override = trans.get("optimized_attention_override")
    if override is not None:
        return "Sol-Krea2 attention override" if getattr(override, "_sol_krea2_owner", None) is not None \
            else getattr(override, "__qualname__", type(override).__name__)
    methods = sorted({str(getattr(getattr(b.attn, "comfy_attention", None), "method", None))
                      for b in inner.blocks
                      if getattr(getattr(b.attn, "comfy_attention", None), "function", None) is not None})
    if methods:
        return "per-block ComfyAttention " + ",".join(methods)
    import comfy.ldm.krea2.model as krea2_model
    fn = getattr(krea2_model, "optimized_attention_masked", None)
    return "global " + getattr(fn, "__name__", type(fn).__name__)
