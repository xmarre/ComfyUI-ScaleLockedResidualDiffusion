"""Text generation with any autoregressive language model that ComfyUI loads as a CLIP.

The semantic prompt resolver needs four things from a model: a tokenizer, a decoder that returns normalized hidden
states, an output projection to the vocabulary and a KV state. :func:`open_resolver` looks for these parts and names
the one that is missing. It does not look at the model's name.

Two engines run the decoder:

- ``batched``: groups of rows behind a shared, cached prefix. It calls the decoder layers directly, so it needs the
  layer contract and the tuple KV state of ``comfy.text_encoders.llama.Llama2_``.
- ``sequential``: the calls of ComfyUI's own ``BaseGenerate.generate``, one row after another. It works for every
  decoder that supports ``CLIP.generate``, for example with recurrent or shared layer states, and it shares no prefix.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import functools
import logging
import re
import threading
from typing import Any
import weakref

import torch

from . import krea2_semantic_expand as exp

logger = logging.getLogger(__name__)


class ResolverUnsupported(ValueError):
    """The selected CLIP lacks a part that text generation needs."""


# ---------------------------------------------------------------------------
# Chat formats
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ChatFormat:
    """Text around a request. ``markers`` are the control tokens by which a tokenizer is known to use the format."""

    name: str
    markers: tuple[str, ...]
    bos: str
    head: str  # {system} is replaced; the user text follows
    tail: str
    ends: tuple[str, ...]

    def frame(self, system: str) -> tuple[str, str]:
        return self.bos + self.head.replace("{system}", system), self.tail


CHAT_FORMATS = (
    ChatFormat("chatml", ("<|im_start|>", "<|im_end|>"), "",
               "<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n",
               ("<|im_end|>", "<|endoftext|>")),
    ChatFormat("gemma", ("<start_of_turn>", "<end_of_turn>"), "<bos>",
               "<start_of_turn>user\n{system}\n\n", "<end_of_turn>\n<start_of_turn>model\n", ("<end_of_turn>", "<eos>")),
    ChatFormat("gemma4", ("<|turn>", "<turn|>"), "<bos>",
               "<|turn>system\n{system}<turn|>\n<|turn>user\n", "<turn|>\n<|turn>model\n", ("<turn|>", "<eos>")),
    ChatFormat("llama3", ("<|start_header_id|>", "<|eot_id|>"), "<|begin_of_text|>",
               "<|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n",
               "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n", ("<|eot_id|>", "<|end_of_text|>")),
    ChatFormat("mistral", ("[INST]", "[/INST]", "[SYSTEM_PROMPT]"), "<s>",
               "[SYSTEM_PROMPT]{system}[/SYSTEM_PROMPT][INST]", "[/INST]", ("</s>",)),
    ChatFormat("mistral_v3", ("[INST]", "[/INST]"), "<s>", "[INST]{system}\n\n", "[/INST]", ("</s>",)),
)
# For tokenizers without a known chat format, such as those of base models.
PLAIN_FORMAT = ChatFormat("plain", (), "", "{system}\n\n", "\nAnswer:", ("</s>", "<eos>", "<|endoftext|>"))
# A model that starts to reason gets the closed, empty block of its own format.
CLOSED_REASONING = {"<think>": "<think>\n\n</think>\n\n", "<|channel>": "<|channel>thought\n<channel|>"}

# The system text of Krea 2's own template. Every model gets it for names, so a model answers alike in every wrapper.
NAME_SYSTEM = ("Describe the image by detailing the color, shape, size, texture, quantity, text, "
               "spatial relationships of the objects and background:")
MEMBER_QUESTION = ("Subject: {subject}. Proposed answer: {answer}. "
                   "Does the answer belong to the subject and fit every condition in it? Answer yes or no.")

# Self-check: every working language model copies a short list from its own context almost with certainty.
CHECK_SYSTEM = "You repeat text."


def joined_system(custom: str, built_in: str) -> str:
    """The user's system prompt before the built-in one, which defines the answer format that the node reads."""
    return f"{custom}\n\n{built_in}" if custom else built_in


CHECK_ANSWER = "river, candle, window, garden, silver, mountain, button, paper"
CHECK_MIN_LOG_PROB = -2.5
# Logits of trained models spread by a few units. A projection without its quantization scale gives hundreds to thousands,
# which still copies the list but removes all variation from the answers.
CHECK_MAX_SPREAD = 50.0


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

class TokenizerView:
    """The few calls that the resolver makes, for ComfyUI tokenizers without the Hugging Face interface.

    ComfyUI's ``SDTokenizer`` stores how many tokens its tokenizer adds at each end. Control tokens are looked up in
    the vocabulary, because such tokenizers can read them as ordinary text.
    """

    def __init__(self, inner):
        self._tok = inner.tokenizer
        self._start = int(getattr(inner, "tokens_start", 0) or 0)
        self._end = -1 if getattr(inner, "tokenizer_adds_end_token", False) else None
        inv = getattr(inner, "inv_vocab", None) or {}
        vocab = {piece: int(i) for i, piece in inv.items()}
        names = {t for f in (*CHAT_FORMATS, PLAIN_FORMAT) for t in
                 (*f.markers, *f.ends, f.bos, *re.findall(r"<\|?\w+\|?>|\[/?[A-Z_]+\]", f.head + f.tail)) if t}
        names |= {"<think>", "</think>", "<|channel>", "<channel|>"}
        self._control = {t: vocab[t] for t in names if t in vocab}
        self._split = re.compile("(" + "|".join(map(re.escape, sorted(self._control, key=len, reverse=True))) + ")") \
            if self._control else None
        self.added_tokens_decoder = {i: t for t, i in self._control.items()}
        self.vocab_len = max(vocab.values(), default=-1) + 1

    def __call__(self, text, add_special_tokens=False):
        ids: list[int] = []
        for part in self._split.split(text) if self._split else [text]:
            if part in self._control:
                ids.append(self._control[part])
            elif part:
                ids.extend(int(t) for t in self._tok(part)["input_ids"][self._start: self._end])
        return {"input_ids": ids}

    def decode(self, ids, **kwargs):
        return self._tok.decode(list(ids))

    def __len__(self):
        return self.vocab_len


_VIEW_LOCK = threading.RLock()
_VIEWS: "weakref.WeakKeyDictionary[Any, TokenizerView]" = weakref.WeakKeyDictionary()


def _tokenizer_of(inner):
    """The Hugging Face tokenizer itself where possible, else a cached :class:`TokenizerView`."""
    tok = inner.tokenizer
    if isinstance(getattr(tok, "added_tokens_decoder", None), Mapping):
        return tok
    with _VIEW_LOCK:
        view = _VIEWS.get(inner)
        if view is None:
            view = _VIEWS[inner] = TokenizerView(inner)
        return view


def _single_id(tok, text: str) -> int | None:
    ids = exp._raw_encode_ids(tok, text) if text else []
    return ids[0] if len(ids) == 1 else None


def chat_format_of(tok) -> ChatFormat:
    for fmt in CHAT_FORMATS:
        if all(_single_id(tok, m) is not None for m in fmt.markers):
            if fmt.bos and _single_id(tok, fmt.bos) is None:
                fmt = ChatFormat(fmt.name, fmt.markers, "", fmt.head, fmt.tail, fmt.ends)
            return fmt
    return PLAIN_FORMAT


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LanguageModel:
    """The parts of a loaded CLIP that generate text."""

    name: str
    clip_model: Any
    transformer: Any
    core: Any
    tokenizer: Any  # ComfyUI's ``SDTokenizer``

    @property
    def model_class(self) -> str:
        return type(self.transformer).__name__


def _decoder(module):
    """``(transformer, core)`` of an ``SDClipModel`` around a causal decoder, else ``None``."""
    transformer = getattr(module, "transformer", None)
    core = getattr(transformer, "model", None)
    if core is None or not hasattr(core, "embed_tokens") or not hasattr(core, "layers"):
        return None
    return transformer, core


def _projection_weight(core):
    head = getattr(core, "lm_head", None)
    return None if head is None else getattr(head, "weight", None)


def _missing_part(name, transformer, core) -> str:
    """Why this decoder cannot generate text, or an empty string."""
    label = f"{type(transformer).__name__} ({name})"
    if getattr(core, "norm", None) is None:
        return (f"{label} has no final normalization layer. This checkpoint holds only the first layers of its language "
                "model, which is enough for conditioning but not for text")
    if not callable(getattr(transformer, "logits", None)):
        return f"{label} has no output projection in ComfyUI: its class does not define logits()"
    if getattr(core.config, "lm_head", False) and _projection_weight(core) is None:
        return (f"{label} needs its own output projection, but the checkpoint does not contain lm_head.weight. The input "
                "embedding cannot replace it, because this architecture trains the two separately. Load the same file with "
                "'Load Resolver CLIP (Output Projection)' and select a file that has lm_head.weight of this model or of "
                "the model it was derived from, or use a complete checkpoint")
    return ""


def find_language_model(clip) -> LanguageModel:
    """The generating decoder of ``clip`` and its tokenizer. Raises :class:`ResolverUnsupported` when a part is missing."""
    te, tokenizer = getattr(clip, "cond_stage_model", None), getattr(clip, "tokenizer", None)
    if te is None or tokenizer is None:
        raise ResolverUnsupported("Semantic prompt: resolver_clip is not a loaded ComfyUI CLIP.")
    modules = [("", te), *(te.named_children() if isinstance(te, torch.nn.Module) else vars(te).items())]
    problems = []
    for name, module in modules:
        found = _decoder(module)
        if found is None:
            continue
        inner = getattr(tokenizer, name, None) if name else tokenizer
        problem = _missing_part(name or type(module).__name__, *found)
        if not problem and getattr(inner, "tokenizer", None) is None:
            problem = f"{type(found[0]).__name__} ({name}) has no tokenizer of the same name in this CLIP"
        if not problem:
            return LanguageModel(name, module, *found, inner)
        problems.append(problem)
    raise ResolverUnsupported("Semantic prompt: the resolver CLIP cannot generate text. " + (
        "; ".join(problems) if problems else
        f"{type(te).__name__} contains no causal decoder with token embeddings. T5 and CLIP encoders cannot write text") + ".")


def _function(method):
    return getattr(method, "__func__", method)


def supports_batched_engine(core) -> bool:
    """True when the decoder still has the forward pass that the batched engine reproduces layer by layer."""
    from comfy.text_encoders import llama

    past = getattr(llama.Llama2_, "get_past_len", None)
    known = {llama.TransformerBlock.forward, llama.TransformerBlockGemma2.forward}
    return (_function(core.forward) is llama.Llama2_.forward
            and (past is None or _function(core.get_past_len) is past)
            and all(_function(layer.forward) in known for layer in core.layers))


def _attention_window(core) -> int | None:
    sizes = [int(s) for s in (getattr(layer, "sliding_attention", None) for layer in core.layers) if s]
    return min(sizes, default=None)


# ---------------------------------------------------------------------------
# Engines
# ---------------------------------------------------------------------------

class BatchedBackend(exp.ComfyQwen3VLBackend):
    """Rows of a group in one batch behind a cached prefix."""

    engine = "batched"

    def __init__(self, resolver: "Resolver"):
        lm = resolver.lm
        self.resolver = resolver
        self.clip, self.te = resolver.clip, resolver.clip.cond_stage_model
        self.clip_model, self.transformer, self.llama = lm.clip_model, lm.transformer, lm.core
        self.hf_tok = resolver.tok
        self.device, self.dtype = resolver.device, resolver.dtype
        self.te_precision = resolver.precision[1]
        self.vocab_size = int(self.llama.config.vocab_size)
        self.use, self.ends, self.breaks, self._stop_set, self._break_set = exp._cached_vocab_masks(
            self.hf_tok, self.vocab_size, self.device, inner=lm.tokenizer, end_ids=resolver.end_ids)
        self._yes_no_ids = None

    @property
    def cache_tag(self) -> str:
        """Part of the prefix cache key: the engines store different prefix states."""
        return f"{self.device}|{self.engine}"

    def member_prompt(self, subject: str, answer: str) -> str:
        return self.resolver.member_prompt(subject, answer)


class SequentialBackend(BatchedBackend):
    """One row after another through the forward pass and the KV state of the model's own ``generate``."""

    engine = "sequential"

    def __init__(self, resolver: "Resolver"):
        super().__init__(resolver)
        self._owners: list[Any] = []

    def build_prefix(self, head_ids):
        # Recurrent states cannot be rewound, so the prefix stays a list of tokens.
        return tuple(int(t) for t in head_ids)

    def extend_prefix(self, prefix_kv, ids):
        return (*prefix_kv, *(int(t) for t in ids))

    def _step(self, ids: Sequence[int], state):
        x = torch.tensor([list(ids)], device=self.device, dtype=torch.long)
        embeds = self.llama.embed_tokens(x, out_dtype=self.dtype).to(self.dtype)
        hidden, _, state = self.llama.forward(None, embeds=embeds, attention_mask=None, past_key_values=state, input_ids=x)
        return hidden[:, -1:], state

    def _new_state(self, capacity):
        """An empty KV state for one row, and the object that owns its memory or ``None``."""
        state = self.transformer.init_kv_cache(1, capacity, self.device, self.dtype)
        if not (hasattr(state, "load") and hasattr(state, "caches")):
            return state, None
        # Newer ComfyUI versions return a state without memory. ModelState allocates it as ``CLIP.generate`` does.
        from comfy.model_state import ModelState

        owner = ModelState()
        return state.load(owner, self.device).caches, owner

    def _release(self):
        owners, self._owners = self._owners, []
        for owner in owners:
            owner.release()
        from comfy import model_prefetch

        cleanup = getattr(model_prefetch, "cleanup_prefetch_queues", None)
        if cleanup is not None:
            cleanup()

    def generate_rows(self, prefix_kv, rows, cfg):
        try:
            return super().generate_rows(prefix_kv, rows, cfg)
        finally:
            self._release()

    def member_score_rows(self, pairs):
        try:
            return super().member_score_rows(pairs)
        finally:
            self._release()

    def _rows_prefill(self, prefix_kv, rows, steps):
        hidden, states = [], []
        for row in rows:
            exp._check_interrupt()
            ids = [*prefix_kv, *row]
            state, owner = self._new_state(len(ids) + steps)
            if owner is not None:
                self._owners.append(owner)
            last, state = self._step(ids, state)
            hidden.append(last)
            states.append(state)

        def feed(tokens, done=None):
            for i, token in enumerate(tokens.view(-1).tolist()):
                if done is None or not done[i]:
                    hidden[i], states[i] = self._step([token], states[i])
            return torch.cat(hidden)

        return torch.cat(hidden), feed

    def generate(self, prefix_kv, tail_ids, phrase, slot_idx, draw_seed, cfg):
        return self.generate_rows(prefix_kv, [(tail_ids, phrase, slot_idx, draw_seed)], cfg)[0]

    def member_score(self, phrase, answer):
        return self.member_score_rows([(phrase, answer)])[0]


# ---------------------------------------------------------------------------
# Resolver
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelCheck:
    log_prob: float  # mean log probability of the copied list
    reasoning: str  # closed reasoning block that the model needs before an answer
    spread: float = 0.0  # standard deviation of the logits


class _CheckCache:
    """Results of the self-check for each model and patch state."""

    def __init__(self, max_entries: int = 32):
        self._items: OrderedDict[tuple, ModelCheck] = OrderedDict()
        self._lock = threading.RLock()
        self.max_entries = max_entries

    def get(self, key):
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
            return self._items.get(key)

    def put(self, key, value):
        with self._lock:
            self._items[key] = value
            while len(self._items) > self.max_entries:
                self._items.popitem(last=False)

    def clear(self):
        with self._lock:
            self._items.clear()


_CHECKS = _CheckCache()
exp._CLEAR_HOOKS.append(_CHECKS.clear)


class Resolver:
    """One loaded language model as the shared generation pipeline sees it.

    The object belongs to one run. Everything that outlives the run is stored under the lifetime-safe model identity of
    :func:`krea2_semantic_expand._model_identity`.
    """

    system_prompt = ""  # of the user; requests for names and inserts have it, the self-check does not

    def __init__(self, clip, lm: LanguageModel):
        self.clip, self.lm = clip, lm
        self.tok = _tokenizer_of(lm.tokenizer)
        self.chat = chat_format_of(self.tok)
        self.device = clip.patcher.load_device
        dtype = getattr(lm.clip_model, "dtype", None) or getattr(lm.transformer, "dtype", None)
        # As ComfyUI's text generation, which never runs in float16: hidden states of language models can exceed its range.
        self.dtype = dtype if dtype in (torch.bfloat16, torch.float32) else torch.bfloat16
        self.precision = (str(self.dtype), str(getattr(lm.core.embed_tokens.weight, "dtype", self.dtype)))
        self._loaded = False
        self._window = _attention_window(lm.core)
        vocab = int(lm.core.config.vocab_size)
        ends = {i for i in map(functools.partial(_single_id, self.tok), self.chat.ends) if i is not None}
        ends |= {int(t) for t in getattr(lm.core.config, "stop_tokens", None) or ()}
        ends |= set(exp._raw_encode_ids(self.tok, "\n")[-1:])
        self.end_ids = tuple(sorted(t for t in ends if t < vocab))
        self.control_ids = frozenset(int(t) for t in self.tok.added_tokens_decoder)
        known = max((int(i) for i in getattr(lm.tokenizer, "inv_vocab", None) or ()), default=-1) + 1
        if self.chat.markers and max(_single_id(self.tok, m) for m in self.chat.markers) >= vocab:
            raise ResolverUnsupported(f"Semantic prompt: the tokenizer of {lm.model_class} has {known} tokens, but the "
                                      f"model has only {vocab}. The checkpoint and its tokenizer do not belong together.")

    # -- execution ---------------------------------------------------------

    def load(self) -> None:
        if not self._loaded:
            self.clip.load_model(self.clip.tokenize("text"))
            self._loaded = True

    def engine_class(self, text: str = ""):
        """The fastest engine that is exact for requests around ``text``."""
        batched = supports_batched_engine(self.lm.core)
        if batched and self._window is not None:
            # The batched engine has no sliding mask. Leave room for the instructions, the answer and the row padding.
            batched = len(exp._raw_encode_ids(self.tok, self.system_prompt + text)) + 512 <= self._window
        if batched:
            return BatchedBackend
        if not callable(getattr(self.lm.transformer, "init_kv_cache", None)):
            raise ResolverUnsupported(f"Semantic prompt: {self.lm.model_class} has no KV state for text generation in "
                                      "ComfyUI: its class does not define init_kv_cache().")
        return SequentialBackend

    def backend(self, text: str = ""):
        engine = self.engine_class(text)
        self.load()
        return engine(self)

    # -- requests ----------------------------------------------------------

    def frame(self, system: str) -> tuple[str, str]:
        head, tail = self.chat.frame(joined_system(self.system_prompt, system))
        return head, tail + self.check.reasoning

    def name_frame(self) -> tuple[str, str]:
        return self.frame(NAME_SYSTEM)

    def member_prompt(self, subject: str, answer: str) -> str:
        head = "<|im_start|>user\n" if self.chat.name == "chatml" else self.chat.frame("Answer the question.")[0]
        return head + MEMBER_QUESTION.format(subject=subject, answer=answer) + self.chat.tail + self.check.reasoning

    def refuse_control_text(self, text: str) -> None:
        marks = [m for m in (*self.chat.markers, *self.chat.ends) if m and m in text]
        if "<|" in text or marks:
            raise ValueError(f"Semantic prompt: the text contains control tokens of the resolver ({(marks or ['<|'])[0]}).")

    def identity(self, prefix: str, suffix: str, **kwargs):
        return exp._model_identity(self.clip, prefix, suffix, *self.precision, **kwargs)

    def script_writer(self, head: str, tail: str, identity, text: str):
        """A function that answers rows of ``(request, phrase, slot, draw seed)`` behind the shared prefix ``head``."""
        backend, te = self.backend(text), self.clip.cond_stage_model
        prefix = exp._raw_encode_ids(self.tok, head)
        key = exp.prefix_cache_key(te, identity, prefix, str(getattr(backend, "cache_tag", self.device)))
        kv = exp._DEFAULT_PREFIX_CACHE.get(key) if identity.in_memory_cacheable else None
        if kv is None:
            kv = backend.build_prefix(prefix)
            if identity.in_memory_cacheable:
                exp._DEFAULT_PREFIX_CACHE.put(key, kv, te)

        def write(rows, settings):
            return backend.generate_rows(
                kv, [(exp._raw_encode_ids(self.tok, request + tail), *row) for request, *row in rows], settings)

        return write

    # -- self-check --------------------------------------------------------

    @functools.cached_property
    def check(self) -> ModelCheck:
        """Prove that the loaded weights work as a language model and see whether it reasons before it answers.

        A wrong, missing or wrongly tied output projection, a foreign tokenizer and corrupt weights all load without an
        error. One forward pass for each loaded model finds them.
        """
        identity = self.identity(*self.chat.frame(CHECK_SYSTEM))
        key = (identity.model_scope, identity.patch_in_memory_key, *self.precision, str(self.device))
        found = _CHECKS.get(key) if identity.in_memory_cacheable else None
        if found is None:
            found = self._run_check()
            if identity.in_memory_cacheable:
                _CHECKS.put(key, found)
        if not found.log_prob >= CHECK_MIN_LOG_PROB:
            raise ResolverUnsupported(
                f"Semantic prompt: {self.lm.model_class} is loaded but does not work as a language model: it copies a short "
                f"list with a mean log probability of {found.log_prob:.1f}, and a working model stays near 0. The usual "
                "cause is an output projection that does not belong to this model, or weights that the loading log reports "
                "as missing.")
        if not found.spread <= CHECK_MAX_SPREAD:
            raise ResolverUnsupported(
                f"Semantic prompt: the logits of {self.lm.model_class} are too large (standard deviation {found.spread:.0f}). "
                "Its output projection is quantized and was loaded without its scale. Select this file as both inputs of "
                "'Load Resolver CLIP (Output Projection)'.")
        return found

    @torch.inference_mode()
    def _run_check(self) -> ModelCheck:
        backend = self.backend()
        head, tail = self.chat.frame(CHECK_SYSTEM)
        ask = exp._raw_encode_ids(self.tok, f"{head}Repeat this list: {CHECK_ANSWER}{tail}")
        answer = exp._raw_encode_ids(self.tok, CHECK_ANSWER)
        ids = torch.tensor([ask + answer], device=self.device, dtype=torch.long)
        with exp._device_ctx(self.device), exp._quantized_ctx(backend.te, self.device):
            embeds = backend.llama.embed_tokens(ids, out_dtype=self.dtype).to(self.dtype)
            hidden = backend.llama.forward(None, embeds=embeds, attention_mask=None, input_ids=ids)[0]
            # ``logits`` reads the last position of a sequence, so every position becomes a sequence of its own.
            rows = hidden[0, len(ask) - 1: -1].unsqueeze(1)
            logits = self.lm.transformer.logits(rows)[:, -1].float()
        scores = logits.log_softmax(-1).gather(1, ids[0, len(ask):, None])[:, 0]
        # The first item can also follow a remark or a reasoning block.
        log_prob, first = float(scores[1:].mean()), int(logits[0].argmax())
        reasoning = next((block for mark, block in CLOSED_REASONING.items() if _single_id(self.tok, mark) == first), "")
        logger.info("Semantic resolver %s: chat=%s engine=%s closed_reasoning=%s self_check=%.3f", self.lm.model_class,
                    self.chat.name, backend.engine, bool(reasoning), log_prob)
        if backend.engine == "sequential":
            logger.warning("Semantic resolver %s: this decoder does not support the batched engine. Markers are resolved one "
                           "after another, which takes longer.", self.lm.model_class)
        return ModelCheck(log_prob, reasoning, float(logits.std()))

    def describe(self, text: str = "") -> dict[str, Any]:
        head = getattr(self.lm.core.config, "lm_head", False)
        return {
            "model": self.lm.model_class,
            "name": self.lm.name,
            "layers": len(self.lm.core.layers),
            "hidden_size": int(self.lm.core.config.hidden_size),
            "output_projection": "lm_head" if head else "tied_embedding",
            "chat_format": self.chat.name,
            "closed_reasoning": bool(self.check.reasoning),
            "self_check_log_prob": round(self.check.log_prob, 4),
            "engine": self.engine_class(text).engine,
        }


def open_resolver(clip) -> Resolver:
    """A :class:`Resolver` for ``clip``. Raises :class:`ResolverUnsupported` with the missing part."""
    if exp._has_scheduled_hooks(clip):
        raise ValueError("Semantic prompt: the resolver CLIP has scheduled hooks, so its weights change during a run.")
    return Resolver(clip, find_language_model(clip))


# ---------------------------------------------------------------------------
# Checkpoints without their output projection
# ---------------------------------------------------------------------------

def _read_state(path):
    import comfy.utils

    sd, metadata = comfy.utils.load_torch_file(path, safe_load=True, return_metadata=True)
    return comfy.utils.convert_old_quants(sd, model_prefix="", metadata=metadata)[0]


def _tensor_named(sd, ending):
    return next((v for k, v in sd.items() if k == ending or k.endswith("." + ending)), None)


def load_with_projection(model_path, projection_path, embedding_directory=None, clip_type=None, model_options=None,
                         disable_dynamic=False):
    """Load a text encoder together with the ``lm_head`` tensors of another file.

    ComfyUI then owns one ordinary model, so residency, offloading, quantized operations and patches work as usual.
    """
    import comfy.sd

    clip_type = comfy.sd.CLIPType.STABLE_DIFFUSION if clip_type is None else clip_type
    model_options = dict(model_options or {})
    # Scales and quantization records of a quantized projection move together with its weight.
    head = {k.rsplit("lm_head.", 1)[1]: v for k, v in _read_state(projection_path).items()
            if k.startswith("lm_head.") or ".lm_head." in k}
    if "weight" not in head:
        raise ValueError(f"Load Resolver CLIP: {projection_path} contains no lm_head.weight.")
    sd = _read_state(model_path)
    embed = _tensor_named(sd, "embed_tokens.weight")
    if embed is None:
        raise ValueError(f"Load Resolver CLIP: {model_path} contains no embed_tokens.weight, so it is not a language model.")
    if "comfy_quant" not in head and head["weight"].shape != embed.shape:
        raise ValueError(f"Load Resolver CLIP: lm_head.weight has shape {tuple(head['weight'].shape)}, but the language model "
                         f"needs {tuple(embed.shape)}. The two files belong to different architectures.")
    for key in [k for k in sd if k.startswith("lm_head.") or ".lm_head." in k]:
        del sd[key]
    sd.update({f"model.lm_head.{k}": v for k, v in head.items()})
    clip = comfy.sd.load_text_encoder_state_dicts([sd], embedding_directory=embedding_directory, clip_type=clip_type,
                                                  model_options=model_options, disable_dynamic=disable_dynamic)
    # ComfyUI calls this again when it needs a second instance of the model.
    clip.patcher.cached_patcher_init = (_load_patcher, (model_path, projection_path, embedding_directory, clip_type,
                                                        model_options))
    lm = find_language_model(clip)
    if not getattr(lm.core.config, "lm_head", False):
        raise ValueError(f"Load Resolver CLIP: {lm.model_class} has no separate output projection in ComfyUI, so lm_head.weight "
                         "would not be used. Load this checkpoint with the ordinary CLIP loader.")
    return clip


def _load_patcher(*args, disable_dynamic=False):
    return load_with_projection(*args, disable_dynamic=disable_dynamic).patcher
