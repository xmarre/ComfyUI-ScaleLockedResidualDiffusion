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

API_VERSION = 1
MODE_EXPLORER_NAG_API = 1
OPTIONS_KEY = "krea2_nag_v1"
STAGE_SCOPES = ("all", "planner_only", "refinement_only")
STAGES = ("planner", "highres")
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
    """
    scale: float = 3.0
    tau: float = 2.5
    alpha: float = 0.25
    stage_scope: str = "all"
    sigma_start: float = 1.0
    sigma_end: float = 0.0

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
        for name, value in (("scale", scale), ("tau", tau), ("alpha", alpha),
                            ("sigma_start", start), ("sigma_end", end)):
            object.__setattr__(self, name, value)

    @property
    def identity(self) -> bool:
        """True when NAG cannot change any attention output."""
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
        return (self.stage_scope == "planner_only") == (stage == "planner")

    def contains(self, sigma: float) -> bool:
        return self.sigma_end <= sigma <= self.sigma_start

    def describe(self) -> str:
        return (f"scale(phi)={self.scale:g} (positive coefficient {self.scale + 1.0:g}) "
                f"tau={self.tau:g} alpha={self.alpha:g} stage_scope={self.stage_scope} "
                f"sigma_window=[{self.sigma_end:g}, {self.sigma_start:g}]")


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

    def note_sigma(self, sigma: float) -> None:
        self.active_sigma_min = sigma if self.active_sigma_min is None else min(self.active_sigma_min, sigma)
        self.active_sigma_max = sigma if self.active_sigma_max is None else max(self.active_sigma_max, sigma)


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
    """One immutable NAG configuration bound to one Krea 2 model and stage.

    The negative conditioning is snapshotted into a private copy at
    installation, so later replacement or in-place modification of the source
    CONDITIONING cannot change this pass, and the device copies cached from
    the snapshot cannot become stale. Identity attributes cannot be
    reassigned. (Inference-mode tensors carry no version counter, so the
    snapshot's privacy, not a version check, provides the guarantee.)
    """

    api = API_VERSION
    _FROZEN = ("settings", "negative", "inner", "stage", "blocks", "post_input")

    def __init__(self, settings: NAGSettings, negative: torch.Tensor, inner, stage: str):
        if not isinstance(settings, NAGSettings):
            raise TypeError("settings must be NAGSettings")
        snapshot = negative.detach().clone()
        set_ = object.__setattr__
        set_(self, "settings", settings)
        set_(self, "negative", snapshot)
        set_(self, "inner", inner)
        set_(self, "stage", stage)
        set_(self, "blocks", len(inner.blocks))
        set_(self, "_stats", NAGStats())
        set_(self, "_auxiliary_stats", ContextVar("krea2_nag_auxiliary_stats", default=None))
        set_(self, "post_input", _PostInput(self))
        set_(self, "_device_context", {})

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
        """Negative text length (text fusion preserves the token count)."""
        return int(self.negative.shape[1])

    # -- regime --------------------------------------------------------------
    def _window(self, options: dict):
        """(inside, sigma) for a partial window. One host transfer per evaluation."""
        sigmas = options.get("sigmas")
        if not torch.is_tensor(sigmas) or sigmas.numel() < 1:
            raise RuntimeError("Krea 2 NAG needs the denoiser sigma of each evaluation for its sigma window")
        values = [float(v) for v in sigmas.detach().reshape(-1).float().cpu().tolist()]
        inside = {self.settings.contains(v) for v in values}
        if len(inside) != 1:
            raise RuntimeError("Krea 2 NAG: batch rows straddle the sigma window in one evaluation")
        return inside.pop(), values[0]

    def active(self, options: dict) -> bool:
        """Whether NAG modifies the model evaluation described by ``options``.

        A full window needs no sigma read; a partial window reads the per-row
        denoiser sigma once per model evaluation, never per block.
        """
        if self.settings.full_window:
            return True
        inside, sigma = self._window(options)
        if inside:
            self.stats.note_sigma(sigma)
        return inside

    def regime(self, options: dict):
        """Guidance regime of an evaluation (no side effects): None if it never changes."""
        if self.settings.full_window:
            return None
        return self._window(options)[0]

    # -- execution -----------------------------------------------------------
    def negative_text(self, batch: int, device, dtype, options: dict) -> torch.Tensor:
        key = (device, dtype)
        context = self._device_context.get(key)
        if context is None:
            # Same cast as BaseModel._apply_model applies to the positive context.
            import comfy.model_management
            context = comfy.model_management.cast_to_device(self.negative, device, dtype)
            self._device_context[key] = context
        import comfy.utils
        context = comfy.utils.repeat_to_batch_size(context, batch)
        inner = self.inner
        # Native unmasked text fusion with the active (patched) weights.
        text = inner.txtfusion(inner._unpack_context(context), mask=None, transformer_options=options)
        return inner.txtmlp(text)

    def describe_stats(self) -> str:
        s = self.stats
        window = ""
        if s.active_sigma_max is not None:
            window = f" guided_sigma_range=[{s.active_sigma_min:.4g}, {s.active_sigma_max:.4g}]"
        return (f"native_forwards={s.forwards} nag_forwards={s.active_forwards} "
                f"unguided_forwards={s.forwards - s.active_forwards} "
                f"guided_attention_calls={s.guided_attention_calls}{window}")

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


@dataclass
class _Call:
    owner: Krea2NAG
    positive_tokens: int
    image_tokens: int
    negative_tokens: int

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


def install(model_options: dict, model_patcher, settings: NAGSettings, negative, stage: str) -> Optional[Krea2NAG]:
    """Install NAG into ``model_options`` (mutated; pass a private clone).

    Returns the installed owner, or None when this stage is out of scope or the
    settings are an exact identity, in which case nothing is installed.
    """
    if not isinstance(settings, NAGSettings):
        raise TypeError("settings must be NAGSettings")
    if not settings.stage_enabled(stage) or settings.identity:
        return None
    inner = _diffusion_model(model_patcher)
    context = extract_negative_context(negative, inner)
    _check_transformer_options(model_options, getattr(model_patcher, "wrappers", None))
    owner = Krea2NAG(settings, context, inner, stage)
    trans = model_options.setdefault("transformer_options", {})
    patches = dict(trans.get("patches", {}) or {})
    patches["post_input"] = [owner.post_input]
    trans["patches"] = patches
    trans[OPTIONS_KEY] = owner
    return owner


def installed(model_options: dict) -> Optional[Krea2NAG]:
    trans = (model_options or {}).get("transformer_options", {}) or {}
    owner = trans.get(OPTIONS_KEY)
    return owner if isinstance(owner, Krea2NAG) else None


def preflight(model_patcher, settings: NAGSettings, negative, positive=None) -> None:
    """Reject an unsupported NAG configuration before any sampling work."""
    inner = _diffusion_model(model_patcher)
    extract_negative_context(negative, inner)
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
