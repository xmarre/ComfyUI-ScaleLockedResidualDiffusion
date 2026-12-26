# Krea 2 Semantic Expansion

Opt-in marked-phrase semantic expansion inside `Krea 2 Semantic Text Encode` for **Krea 2 Turbo**. Wrap an underspecified concept in `[[...]]` to vary its specific visual identity with an independent `semantic_seed` while keeping the diffusion seed, unmarked prompt text, category attention, and surrounding conditions intact.

> This feature performs training-free, discrete vocabulary-dependent token selection inside the frozen Krea 2 Qwen3-VL-4B text encoder. No external LLM, network call, download, training step, or external category inventory is used.

## Quick start

1. Use `Krea 2 Semantic Text Encode` with a Krea 2 Turbo `CLIP` (`qwen3vl_4b`).
2. Wrap one or more expandable phrases in double brackets:
   - `Soft natural daylight inside a modern conservatory filled with lush [[tropical plants]] beside a terracotta pot and one wooden bench.`
3. Enable `semantic_expand`.
4. Adjust `semantic_seed` independently of your sampler seed.
5. Inspect `targets_json` (`semantic_expansion.entries`) to see the chosen identity, token rows, cache hit status, and fallback flag.

When `semantic_expand` is `False`, execution takes the existing encoding path unchanged with zero candidate-generation overhead. When `semantic_expand` is `True` and a prompt contains no `[[...]]` markers, encoding passes through unchanged (`bypassed_reason: "no_markers"`).

## Node inputs

Four optional inputs are appended at the end of `Krea 2 Semantic Text Encode` to preserve positional widget compatibility with existing saved workflows:

| Input | Default | Advanced | Purpose |
| --- | --- | --- | --- |
| `semantic_expand` | `False` | No | Enables parsing and expansion of `[[phrase]]` markers. |
| `semantic_seed` | `0` | No | Independent 64-bit seed selecting the candidate identity without changing diffusion noise. |
| `expand_pool_mode` | `fixed_8` | Yes | `fixed_8`: single deterministic 8-entry pool (`seed mod 8`). `independent_blocks`: deterministic `O(1)` 8-entry blocks indexed by `seed // 8` to avoid permanent modulo-8 repetition for arbitrary 64-bit seeds. |
| `expand_reject_duplicates` | `False` | Yes | When `True`, retries with distinct derived seeds (up to 2 retries) when a candidate is a duplicate, unfinished, empty, or contains unsafe escape/template syntax. Exhausted duplicate retries keep the last duplicate with a warning (`duplicate_status: "exhausted_kept_duplicate"`); unresolved unfinished or unsafe attempts fall back to the unmarked phrase (`falls_back: true`, `duplicate_status: "fallback_unfinished"`). `False` matches the validated reference configuration. |

## Syntax and escaping

- Mark expandable phrases with `[[phrase]]` (up to 4 markers per prompt).
- Escape literal double brackets as `\[[` and `\]]`.
- Multiple markers resolve left-to-right; each subsequent marker sees previously appended identities in its full-prompt context.
- Repeated occurrences of the same words resolve strictly at the marked occurrence (for example, `A coat beside [[a coat]].`).
- Malformed markers (empty `[[]]`, unbalanced `[[` / `]]`, nested `[[a [[b]]]]`, markers overlapping verified wildcard spans, or markers beyond the 4-marker limit) emit a warning and pass through without partial expansion.
- Generated candidate text is spliced directly as token IDs after `", "` (keeping the original category tokens unmodified) and is never re-parsed as `[[...]]` markers or inline attention weights.

## Direct token-ID splicing

The encoder splices the chosen candidate's raw token IDs directly into the tokenized sequence instead of reconstructing text and re-tokenizing. Text re-tokenization merges BPE tokens across the `", "` boundary, changing row counts and conditioning vectors on common names, capitalization, punctuation, and multi-byte Unicode. Direct splicing preserves exact token sequences, template rows, and byte-aligned `krea2_semantic` row indices.

## Inspecting resolved identities

When `semantic_expand` is enabled, `targets_json` preserves `original_prompt` and adds `semantic_expansion`:

- `algo_version`, `pool_mode`, `semantic_seed`, `reject_duplicates`, `bypassed_reason`
- `token_spliced`, `cache_hits`, `total_candidate_seconds`, `warnings`
- `entries[]`: `index`, `phrase`, `block_id`, `slot`, `answer`, `raw_answer`, `answer_ids`, `falls_back`, `duplicate_rejected`, `duplicate_status`, `duplicate_rejection_attempted`, `duplicate_rejection_succeeded`, `unfinished_retry_attempted`, `retries_exhausted`, `attempts`, `cache_hit`, `seconds`, `phrase_span`, `candidate_span`, `phrase_rows`, `candidate_rows`
  - `duplicate_status`: `"not_checked"` (`expand_reject_duplicates=False`), `"unique"`, `"replaced_duplicate"`, `"recovered_from_unfinished"`, `"exhausted_kept_duplicate"` (keeps last duplicate with a warning; `duplicate_rejected` is `false`), or `"fallback_unfinished"` (`falls_back` is `true`, pool not cached). `duplicate_rejected` equals `duplicate_rejection_succeeded` (true only when a duplicate triggered a retry and was replaced by a usable non-duplicate candidate).

If generation returns an unfinished answer, no tokens, or escape/template syntax (`\(`, `\)`, `<|`), that marker falls back cleanly to the unmarked phrase and the incomplete pool is not cached.

## Example prompts

- **Single broad concept:**
  `Soft natural daylight inside a modern conservatory filled with lush [[tropical plants]] beside a terracotta pot and one wooden bench.`
- **Multiple expandable subjects:**
  `On a weathered wooden table sits [[a ceramic vessel]] beside [[a piece of fruit]], next to a folded blue linen napkin and a brass spoon.`
- **With inline attention weights (`inline_weights=True`):**
  `On green grass sits ([[a baby animal]]:1.4) beside a yellow bucket.`
- **With verified wildcard provenance:**
  Wildcard expansions are protected so literal `[[...]]` emitted by a wildcard never triggers semantic expansion; downstream spans are remapped after insertion.

## Compatibility and lifecycle

- **Structured semantic selection (`SEMANTIC_SELECTION_V1`):** Stacked on PR #30 (`work/semantic-control-v1`). When `semantic_selection` is connected, the node's `semantic_expand`, `semantic_seed`, `expand_pool_mode`, and `expand_reject_duplicates` widget values are forwarded into `encode_semantic` rather than silently bypassed. Group spans are remapped across marker removal and candidate insertion, `selection_key` stays bound to the authored selection document, and `Krea 2 Token Guidance` (`semantic_policy`) targets the post-expansion category rows.
- **Scale-Locked & refinement stages:** Expansion runs once during text encoding. Passing the resulting `CONDITIONING` into `Krea 2 Turbo Flow-Aligned Regenerate` (planner + upscale/refinement stages) reuses the encoded conditioning with zero reselection.
- **Token Guidance:** `Krea 2 Token Guidance` targets the exact byte-aligned rows after expansion. Category target groups keep their original phrase rows; candidate tokens occupy separate `candidate_rows`.
- **Caching and LoRA isolation:**
  - In-memory caches key on lifetime-safe per-instance tokens (`cond_stage_model` and `patcher.model`), `layer_idx`, execution dtype, tokenizer options, and a zero-copy patch state signature (`patches_uuid` plus structural metadata including `object_patches`, `weight_wrapper_patches`, `hook_patches`, `current_hooks`, `WeightAdapterBase` attributes/weights, `transformer_options`, monotonic `weakref`-backed tensor/adapter tokens preventing `id()`-reuse collisions, and tensor `_version` counters). Inference tensors created inside `torch.inference_mode()` have no `_version` counter and use sentinel `-1`; supported ComfyUI mutation paths (`add_patches`, `add_object_patch`, `add_weight_wrapper`, `set_model_compute_dtype`, `set_model_patch`, `patch_hooks`, `clip_layer`, `set_tokenizer_option`) replace objects or bump `patches_uuid` rather than mutating inference tensors in place. Distinct checkpoints with identical class and precision never collide; unchanged patched models incur zero CPU tensor copies or byte hashing on cache hits.
  - Persistent cross-session disk caching is enabled only when a verified 64-hex checkpoint SHA-256 is explicitly attached (`model_options["semantic_expand_checkpoint_sha256"]` or `tokenizer_metadata["checkpoint_sha256"]`) and all active patches are deterministically hashable. Standard loaders without a content digest run in-memory only and never risk cross-checkpoint stale candidates.
  - Non-weakrefable model objects fail closed (`in_memory_cacheable=False`).
  - `PrefixKVCache(max_entries=8)`, `_VOCAB_MASK_CACHE(max_entries=4)`, `_PATCH_DIGEST_CACHE(max_entries=32)`, and in-memory `PoolCache(max_entries=256)` scopes evict entries via `weakref.finalize` when encoders are collected.
  - Distinct `CLIP.clone()` LoRA patch stacks never share prefix KV states or candidate pools.
  - With `expand_pool_mode="fixed_8"` and `semantic_seed` set to randomize, seeds wrap modulo 8 into one pool per prompt; switch to `independent_blocks` for non-repeating random 64-bit seeds with bounded `O(1)` cost per block.
- **Safe bypasses:** Scheduled CLIP hooks (`use_clip_schedule` with `forced_hooks`) and multimodal image inputs (`<|image_pad|>`, `<|vision_start|>`, or image `tokenizer_options`) bypass expansion safely and pass the prompt through unchanged.
- **Execution mode & KV mask:** `build_prefix`, `forward_tail_with_kv`, and `generate` run under `@torch.inference_mode()` to avoid autograd graph retention outside ComfyUI's `PromptExecutor`. Multi-token tail prefills behind cached tuple KV states supply an explicit `(1, 1, seq_len, past_len + seq_len)` causal mask via the transformer layers directly, avoiding ComfyUI's square mask mismatch in `Llama2_.forward` without modifying ComfyUI core.

## Requirements and known limits

- **Target model:** Krea 2 Turbo (`qwen3vl_4b`).
- **PR topology:** Stacked on PR #30 (`work/semantic-control-v1`). On ComfyUI builds using the native `Qwen2Tokenizer`, `krea2_semantic._Alignment` additionally requires PR #33 (`fix/krea2-native-untokenize`, commit `123b631`).
- **FP8 vs BF16 sampling ties:** Exact candidate sampling uses `temperature=2.0`, `gate=0.01`, `top_k=1024`, and `enumeration.noise` (`float32`, `seed * 1000 + slot` masked to signed int64, clamped to `[1e-7, 1 - 1e-7]`). Small logit rounding differences between native FP8-scaled execution and dequantized BF16 can flip close ties and alter downstream exclusion history.
- **Counterfactuals:** `counterfactual="drop"` removes only the targeted category phrase, leaving any appended candidate text intact.
- **Neutral insertion:** Kept separate as a future research direction and not integrated into this feature.

## Performance and recommended settings

Measured with Krea 2 Turbo (`krea2_turbo_bf16.safetensors` + `qwen3vl_4b_fp8_scaled.safetensors` + `qwen_image_vae.safetensors`) on RTX PRO 6000 Blackwell:

- **Incremental VRAM:** `~7.9 MB` for the cached instruction-prefix KV state; `0.0 MB` allocated VRAM growth across 27 consecutive `1024x1024` generations (`35.7 GB` allocated steady state, `41.1 GB` peak).
- **Encoding latency:** `~1.6–2.9 s` cold first-use (prefix + pool), `~0.22–0.35 s` to extend an existing pool by one candidate, `~1.8–2.7 s` per new `independent_blocks` 64-bit block, `~65 ms` warm full encode (matching ordinary unexpanded encoding), `<0.1 ms` patch-state key check with zero CPU tensor copies.
- **Recommended initial workflow settings:**
  - Leave `semantic_expand=False` on prompts without `[[...]]` markers (zero extra work).
  - Start with `semantic_expand=True`, `expand_pool_mode="fixed_8"`, `expand_reject_duplicates=False`, and vary `semantic_seed` across `0..7` while holding the sampler seed fixed to preview variation within one prompt.
  - Switch to `expand_pool_mode="independent_blocks"` for long random-seed runs that should not repeat modulo 8.
  - Enable `expand_reject_duplicates=True` only if a prompt produces repeated or unfinished candidates (slightly higher worst-case latency when retries fire).
