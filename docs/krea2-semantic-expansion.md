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
| `expand_reject_duplicates` | `False` | Yes | When `True`, retries with distinct derived seeds (up to 2 retries) if iterative exclusion produces a duplicate or unfinished answer. `False` matches the validated reference configuration. |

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
- `entries[]`: `index`, `phrase`, `block_id`, `slot`, `answer`, `raw_answer`, `answer_ids`, `falls_back`, `duplicate_rejected`, `attempts`, `cache_hit`, `seconds`, `phrase_span`, `candidate_span`, `phrase_rows`, `candidate_rows`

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

- **Scale-Locked & refinement stages:** Expansion runs once during text encoding. Passing the resulting `CONDITIONING` into `Krea 2 Turbo Flow-Aligned Regenerate` (planner + upscale/refinement stages) reuses the encoded conditioning with zero reselection.
- **Token Guidance:** `Krea 2 Token Guidance` targets the exact byte-aligned rows after expansion. Category target groups keep their original phrase rows; candidate tokens occupy separate `candidate_rows`.
- **Caching and LoRA isolation:**
  - Prefix KV states are cached in a bounded LRU (`max_entries=8`) keyed by encoder instance, session patch UUID, deterministic patch-stack content digest, execution dtype, tokenizer options, and prefix IDs, with `weakref` cleanup when a `CLIP` backend is collected.
  - Candidate pools are cached in a bounded LRU (`max_entries=256`) keyed by a disk-safe SHA-256 content digest of algorithm parameters, prompt text, marker span, phrase, template, precision, tokenizer options, and patch-stack digest.
  - Distinct `CLIP.clone()` LoRA patch stacks never share prefix KV states or candidate pools.
  - With `expand_pool_mode="fixed_8"` and `semantic_seed` set to randomize, seeds wrap modulo 8 into one pool per prompt; switch to `independent_blocks` for non-repeating random 64-bit seeds with bounded `O(1)` cost per block.
- **Safe bypasses:** Scheduled CLIP hooks (`use_clip_schedule` with `forced_hooks`) and multimodal image inputs (`<|image_pad|>`, `<|vision_start|>`, or image `tokenizer_options`) bypass expansion safely and pass the prompt through unchanged.
- **ComfyUI `Llama2_.forward` multi-token KV mask:** Multi-token tail prefills behind cached tuple KV states supply an explicit `(1, 1, seq_len, past_len + seq_len)` causal mask via the transformer layers directly, avoiding ComfyUI's square `(past_len + seq_len, past_len + seq_len)` mask shape mismatch without modifying ComfyUI core.

## Requirements and known limits

- **Target model:** Krea 2 Turbo (`qwen3vl_4b`).
- **Native Qwen tokenizer dependency:** On ComfyUI builds using the native `Qwen2Tokenizer`, `krea2_semantic._Alignment` requires PR #33 (`Use native ComfyUI vocabulary lookup for Krea 2 semantic alignment`, commit `123b631`).
- **Structured control v1:** PR #30's `SEMANTIC_SELECTION_V1` input enforces its own v1 option defaults and does not toggle `semantic_expand`.
- **FP8 vs BF16 sampling ties:** Exact candidate sampling uses `temperature=2.0`, `gate=0.01`, `top_k=1024`, and `enumeration.noise` (`float32`, `seed * 1000 + slot` masked to signed int64, clamped to `[1e-7, 1 - 1e-7]`). Small logit rounding differences between native FP8-scaled execution and dequantized BF16 can flip close ties and alter downstream exclusion history.
- **Counterfactuals:** `counterfactual="drop"` removes only the targeted category phrase, leaving any appended candidate text intact.
- **Future research kept separate:** Neutral-insertion placement effects are not integrated into this feature.
- **Validation scope:** Disabled/unmarked equivalence, direct token-ID splicing, KV-cache masking, determinism, LoRA clone isolation, inline weights, wildcard provenance, `Krea 2 Token Guidance` row targeting, and Scale-Locked 2-stage reuse (`resolve_calls=1`) are verified; expanding duplicate-retry logic is covered by CPU unit tests, and broader multi-image visual comparison sheets across seeds and prompts remain pending additional GPU validation time.
