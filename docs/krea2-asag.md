# Krea 2 Adaptive Semantic Attention Guidance (ASAG)

ASAG is an attention-level guidance operator for Krea 2 that generalizes the
Scale-Locked [Krea 2 NAG](krea2-nag.md) integration. It runs inside the native
Krea 2 transformer blocks, uses one shared image state for every reference,
needs no second denoiser pass, and works at CFG 1.0.

Where NAG contrasts positive attention with attention to a *negative prompt*,
ASAG contrasts it with a configurable *reference* (the image's attention to
itself, a zero text context, or any encoded prompt) and adds three optional,
independently switchable mechanisms: exact text-attention rebalancing,
parallel/orthogonal projection of the correction, and text-stream residual
amplification. The legacy NAG operator is one ASAG preset and is reproduced
bit for bit.

ASAG is a Krea 2-specific adaptation. It is not an implementation of any one
published method; see [Relation to published methods](#relation-to-published-methods).

## How to use it

### With the Scale-Locked Krea 2 sampler

1. Add **Krea 2 ASAG Settings (Scale-Locked)** and connect its output to the
   `asag` input of **Krea 2 Turbo Flow-Aligned Regenerate**.
2. Turn the sampler's `nag_enabled` off. ASAG and the `nag_*` widgets are
   mutually exclusive (the `legacy_nag` preset reproduces NAG).
3. Keep `cfg` at 1.0.

The `negative` input of the sampler is not used by ASAG. ASAG's references
come from the settings node (see [References](#references)).

`stage_scope`, `sigma_start` and `sigma_end` on the settings node have the
same meaning as `nag_stage_scope`, `nag_sigma_start` and `nag_sigma_end`. The
default is `planner_only` over sigma [0.5, 1.0]: the low-resolution planner is
guided while it decides layout and semantics, and refinement passes run
unguided.

[`workflows/krea2-asag.api.json`](../workflows/krea2-asag.api.json) is a
minimal API-format example with the default preset.

Disabling the settings node (`enabled` off) or leaving `asag` unconnected
leaves the sampler exactly as without ASAG.

### With native ComfyUI sampling

**Krea 2 ASAG Apply (Native Sampling)** takes a Krea 2 `MODEL` and an ASAG
settings output and returns a patched model for the stock `KSampler`,
`SamplerCustomAdvanced` or any sampler built on `comfy.sample`. The positive
conditioning of each sampling call defines the guided context. Every
evaluation in the sigma window is guided (`stage_scope` and
`refinement_strength_scale` do not apply). Requires CFG 1.0 and no negative
model evaluation.

## Operator

Per guided transformer block, for the image-token rows of the attention output
(all heads concatenated, before the output gate and projection):

```
B   = baseline attention of the image tokens over [positive text | image]
      (native joint attention, or its exact rebalancing when text_attention_gain != 1)
R_g = global reference attention (same image queries, keys and values;
      the reference context replaces the positive text)
R_c = concept reference attention (optional)

C   = w * (strength * (B - R_g) + concept_strength * (B - R_c))
C   = orthogonal_retention * C_perp + parallel_retention * C_par     (optional)
out = B + bound(C)
```

`C_par` is the component of `C` along `B` per token, `C_perp = C - C_par`.
`w` is the product of the block multiplier, the sigma-schedule weight and the
stage multiplier. The text-token rows of the attention output are never
corrected (only optionally scaled by the text-residual mechanism).

Order of operations: references, contrast, weighting, projection, bound. The
projection is relative to the (possibly rebalanced) baseline `B` and is
applied before the bound, so the bound always limits the correction that is
actually injected.

Exact identities, all tested:

- `strength = 0` and `concept_strength = 0` (or `legacy_nag` with `nag_alpha = 0`)
  leaves the attention output unchanged.
- `orthogonal_retention = parallel_retention = 1` leaves the correction unchanged.
- `text_attention_gain = 1` leaves the baseline equal to native attention.
- A block multiplier, sigma weight or stage multiplier of 0 leaves the block
  unguided.

### References

| `reference_mode` | `R_g` | Extra work |
|---|---|---|
| `image_only` | Attention of the image tokens over the image tokens only. `B - R_g = p * (T - I)`, where `T` is the attention over the text keys alone, `I` over the image keys alone and `p` the joint softmax mass on text. The contrast is exactly the semantic contribution of the prompt to each image token. | No text stream. |
| `zero_conditioning` | Attention over [zero text context | image], where the zero context has the positive prompt's length and its tokens run through the model like the positive ones. This is the reference that legacy NAG uses for an all-zero negative (for example `ConditioningZeroOut`). | One reference text stream. |
| `provided_conditioning` | Attention over [reference text | image] for the `reference_conditioning` input (for example an encoded empty prompt, a prompt with one concept omitted, or a negative prompt). | One reference text stream. |

A zero text context is not the same as an encoded empty prompt: an empty
prompt still produces text-encoder tokens with non-zero embeddings. Use
`provided_conditioning` with an encoded empty prompt when that is the intended
reference.

Concept guidance (`concept_strength > 0`, `concept_conditioning` input) adds
a second, independent contrast against an encoded concept prompt; it costs
nothing when off. Positive `concept_strength` moves the attention away from
the concept reference, exactly as `strength` does for the global reference.

Reference text streams pass through every block, including blocks where the
correction is disabled, so a reference at block N is the same as in a fully
guided run. They read the shared image state and never write it. References
are snapshotted when sampling starts.

### Normalization (bound)

The bound limits the injected correction relative to the baseline of the same
token. It never changes `strength`.

| `normalization` | Result per image token |
|---|---|
| `correction_l1` | `B + C * min(1, correction_limit * ||B||_1 / ||C||_1)` |
| `correction_l2` | the same with L2 norms |
| `none` | `B + C` |
| `legacy_nag` | NAG's bound on the guided result: `G = B + C`, `G' = G * min(1, nag_tau * ||B||_1 / ||G||_1)`, `out = B + nag_alpha * (G' - B)` |

`correction_limit` is the largest allowed ratio of correction norm to baseline
norm; it has no relation to `nag_tau`, which bounds the norm of the whole
guided output. A zero correction is an exact identity for every normalization;
a token with `||B|| = 0` receives no correction under `correction_*`.

`legacy_nag` with `reference_mode = zero_conditioning`, `strength = phi` and a
zero (or `ConditioningZeroOut`) negative is the NAG operator with
`nag_scale = phi`.

### Text-attention rebalancing

`text_attention_gain = g` multiplies the softmax odds of every positive-text
key, for image queries, by `g`:

```
p' = g * p / (g * p + (1 - p))       i.e.  logit(p') = logit(p) + log(g)
B  = I + p' * (T - I)
```

This is exactly attention with `log(g)` added to the logits of the text keys.
The schedule weight applies to the logit offset: a block with weight `w`
uses `w * log(g)`, i.e. the effective gain `g^w` (1 at weight 0).
It is computed from the text-key and image-key partitions with their
log-sum-exp statistics and recombined exactly; no attention matrix or dense
bias is materialized. References use the same image-key partition and are
rebalanced the same way, so the contrast compares like with like. `g > 1`
increases the influence of the prompt on every image token, `g < 1` decreases
it. With `image_only`, the contrast becomes `p' * (T - I)`.

Rebalancing needs `execution = partitioned` (`auto` selects it).

### Projection

With `projection_enabled`, the correction is split per token into the
component parallel to the baseline and the orthogonal remainder, and the two
are scaled by `parallel_retention` and `orthogonal_retention`. The parallel
component mostly changes the magnitude of the attention output, the orthogonal
one its direction. `parallel_retention < 1` suppresses the magnitude change
(a typical source of over-saturation in guidance), `parallel_retention = 0`
removes it. There is no momentum or history: each evaluation is independent,
so Spectrum forecasting and solver history see an ordinary per-evaluation
model.

### Text-stream residual amplification

`text_residual_enabled` with `text_residual_strength = s` scales the attention
output of the positive text tokens by `1 + s * w * m_b` in the blocks selected
by `text_residual_blocks` (`m_b` the block multiplier there, `w` the sigma and
stage weight). Because the Krea 2 attention output projection has no bias and
the output gate is elementwise, this scales the text tokens' attention residual
update by exactly that factor. It strengthens the text representation that
later blocks attend to. MLP updates are unchanged. The sampler rejects this
mechanism when another patch already modifies the text residual stream.

## Scheduling

### Blocks

`block_selection` and `text_residual_blocks` use zero-based native block
indices (the `block_index` convention of ComfyUI's Krea 2 model and of
ModeExplorer). Grammar, comma-separated:

```
item  := range [":" multiplier]
range := all | early | middle | late | N | N-M      (N-M inclusive)
```

`early`, `middle` and `late` split the model's depth into thirds (for a
28-block model: 0–9, 10–18, 19–27). Unlisted blocks get multiplier 0.
Overlapping items are rejected. Examples: `all`, `early:1.5,middle,late:0.5`,
`4-20`, `0-13:0.5,14-27`.

### Sigma

The sigma window is inclusive at both ends and compares the actual denoiser
sigma of each model evaluation (see the NAG documentation). `sigma_schedule`
shapes the strength inside the window, with `u = (sigma - sigma_end) / (sigma_start - sigma_end)`:

| `sigma_schedule` | Weight |
|---|---|
| `constant` | 1 |
| `linear_decay` | `u` (strongest at high noise) |
| `linear_rise` | `1 - u` |
| `smooth_decay` | `3u^2 - 2u^3` |
| `smooth_rise` | `1 - (3u^2 - 2u^3)` |

### Stages

`stage_scope` selects planner, refinement or all passes of the Scale-Locked
sampler. `refinement_strength_scale` multiplies `w` in refinement passes
(1 keeps the planner strength, 0 disables guidance there without changing the
scope).

### Spectrum forecasting

With a constant schedule (and an unchanging stage multiplier) the guided model
is the same function at every evaluation, and Spectrum's forecasts continue
across the window. A non-constant schedule changes the model between
evaluations; the sampler reports the guidance regime per evaluation, so the
companion Spectrum release resets its forecast history instead of
extrapolating across different operators. This is the same contract as NAG's
window edges.

## Execution and backends

`execution`:

- `backend`: every attention call goes through the block's own attention
  backend (`optimized_attention_override` stack, per-block ComfyAttention
  preferences, comfy-kitchen, KJ or Sol), as with NAG. Cannot rebalance.
- `partitioned`: image rows are computed from key partitions with log-sum-exp
  statistics through PyTorch's fused scaled-dot-product kernels (flash
  attention on CUDA for fp16/bf16, then memory-efficient attention; the flash
  kernel on CPU). Each kernel is checked once per device, dtype and head
  size against an FP64 reference before first use; when no kernel passes,
  `partitioned` and rebalancing fail before the first guided evaluation.
  Text rows keep the block's backend.
- `auto` (default): with a selected non-default backend (comfy-kitchen INT8
  through the model's attention selector, KJ Sage, Sol, or per-block
  ComfyAttention preferences), keeps it (`backend`) unless rebalancing needs
  partitions. With ComfyUI's default PyTorch attention, uses `partitioned`
  when a verified kernel exists and `backend` otherwise. The choice is logged
  once per run.

The partitioned path computes image rows with PyTorch kernels in place of the
selected backend. Sol-Krea2 is a sparse approximation without partition
statistics: with Sol, `partitioned` and rebalancing are rejected before
sampling, and ASAG supports only one text reference (`zero_conditioning` or
`provided_conditioning`) without concept guidance.

Grouped-query attention is supported; keys and values are expanded per head
as in the native model before any partition is computed.

## Presets

A preset fixes the fields below; all other fields come from the node widgets.
The resolved configuration is logged in full at the start of sampling.

| Preset | Fixed fields | Intended use |
|---|---|---|
| `legacy_nag` | `zero_conditioning`, `legacy_nag` bound, gain 1, `backend`, no projection, concept or text residual, constant schedule, all blocks, refinement scale 1 | NAG against a zero negative; `strength` = `nag_scale`, `nag_tau`, `nag_alpha` from the widgets. |
| `direct_semantic` (default) | `image_only`, `correction_l1`, gain 1, no projection, concept or text residual | Prompt adherence at CFG 1.0 without a negative prompt. |
| `semantic_rebalance` | as `direct_semantic`, gain 1.5, `partitioned` | Stronger prompt influence through exact text-odds rebalancing plus the image-only contrast. |
| `projected_semantic` | `correction_l1`, gain 1, projection on, no concept or text residual; `image_only` or `zero_conditioning` reference | Contrast with controlled magnitude change (set `parallel_retention`). |
| `advanced` | nothing | Every widget is used as set. |

## Parameters

| Widget | Default | Range | Meaning |
|---|---:|---|---|
| `preset` | direct_semantic | see above | Fixes some fields. |
| `enabled` | true | | Off: the node outputs nothing and the sampler runs without ASAG. |
| `strength` | 0.5 | 0–30 | Scale of the global contrast `B - R_g`. |
| `reference_mode` | image_only | | See [References](#references). |
| `normalization` | correction_l1 | | See [Normalization](#normalization-bound). |
| `correction_limit` | 1.0 | 0.01–10 | Maximum correction-to-baseline norm ratio (`correction_*`). |
| `nag_tau`, `nag_alpha` | 2.5, 0.25 | 1–10, 0–1 | Only for `legacy_nag`. |
| `text_attention_gain` | 1.0 | 0.05–20 | Odds multiplier `g` for text keys. |
| `execution` | auto | auto, backend, partitioned | See [Execution](#execution-and-backends). |
| `projection_enabled` | false | | Enables the projection. |
| `orthogonal_retention`, `parallel_retention` | 1.0 | 0–4 | Projection weights. |
| `concept_strength` | 0.0 | 0–30 | Concept contrast scale; needs `concept_conditioning`. |
| `text_residual_enabled` | false | | Enables text-residual amplification. |
| `text_residual_strength` | 0.0 | 0–1 | `s` above. |
| `text_residual_blocks` | all | block spec | Blocks for text-residual amplification. |
| `sigma_start`, `sigma_end` | 1.0, 0.5 | 0–1 | Inclusive sigma window. |
| `sigma_schedule` | constant | | Strength shape inside the window. |
| `stage_scope` | planner_only | all, planner_only, refinement_only | Scale-Locked sampler passes. |
| `refinement_strength_scale` | 1.0 | 0–4 | Strength multiplier in refinement passes. |
| `block_selection` | all | block spec | Blocks and multipliers for the correction. |
| `diagnostics` | false | | Accumulate statistics on the device and log them once per pass. |
| `reference_conditioning` | | CONDITIONING | Needed for `provided_conditioning`. |
| `concept_conditioning` | | CONDITIONING | Needed for `concept_strength > 0`. |

Optional conditioning inputs must be one plain text-encoded entry (no masks,
areas or other options) with the model's text feature width.

The defaults are starting points. They are not tuned on real Krea 2
checkpoints. A first sweep for `direct_semantic` is `strength` 0.25, 0.5 and
1.0 at `correction_limit` 1.0, in the planner only.

## Cost

Per guided block (image tokens `N_i`, positive text tokens `N_t`, reference
text tokens `N_r`):

| Configuration | Attention work beyond native |
|---|---|
| `image_only`, `backend` | One image-over-image attention (`N_i x N_i`). |
| `zero_conditioning` or `provided_conditioning`, `backend` | One image attention over [reference text | image], plus the reference text rows. |
| any reference, `partitioned` | The native joint attention is replaced by one image-key partition shared by the baseline and all references, plus small text-key partitions (`N_i x N_t`, `N_i x N_r`). |
| concept guidance | One reference text stream and its attention. |
| text residual | One elementwise scale of the text rows. |

Each reference text stream adds the per-block cost of `N_r` text tokens
(attention rows, MLP), which is small next to the image stream. The
correction itself is elementwise and processed in FP32 chunks of bounded size.
Diagnostics, when enabled, accumulate on the device and are transferred once
per pass. Evaluations outside the window and blocks with multiplier 0 run the
native path.

## Logging and diagnostics

At the start of each pass the sampler logs the resolved configuration
(`ASAG preset=... reference_mode=... ...`) and the attention backend. After
each pass it logs:

```
native_forwards=.. nag_forwards=.. unguided_forwards=.. guided_attention_calls=..
guided_sigma_range=[..] corrected_attention_calls=.. reference_attention_calls=..
partition_attention_calls=.. text_residual_calls=.. execution=backend|partitioned
schedule_weight_range=[..]
```

With `diagnostics` on, an additional line reports RMS values over all
corrected image tokens: native (baseline) attention, reference attention, raw
contrast, concept contrast, effective (injected) correction, the fraction of
tokens whose correction was limited and the mean bound factor, the
pre-bound parallel and orthogonal components, and, with partitions, the mean
text attention mass before and after rebalancing. Diagnostics report only
exactly computed quantities and change no output.

## Compatibility

- Shares the NAG runtime: the same stage and window logic, ModeExplorer
  guidance contract and Spectrum regime contract. ModeExplorer and Spectrum
  need no changes beyond the versions that support NAG.
- Requires `cfg` 1.0. Attention patches that NAG rejects are rejected the
  same way.
- With `Sol-Krea2`: backend execution, one text reference
  (`zero_conditioning` or `provided_conditioning`), no concept guidance, no
  rebalancing. `image_only` (the default preset's reference) is rejected.
- Batches are guided per row; references are broadcast to the batch.

## Troubleshooting

- *"nag_enabled and an enabled asag input are mutually exclusive"*: turn
  `nag_enabled` off on the sampler.
- *"provided_conditioning needs the reference_conditioning input"* /
  *"concept_strength > 0 needs the concept_conditioning input"*: connect the
  encoded prompt.
- *"text_attention_gain != 1 needs execution=partitioned"*: rebalancing was
  combined with `execution = backend`; use `auto` or `partitioned`.
- *"partitioned execution is unavailable on ..."*: no fused log-sum-exp
  kernel passed the self-check for that device and dtype; use
  `execution = backend` and `text_attention_gain = 1`.
- `nag_forwards=0` in the log: the window contains no evaluated sigma of the
  passes in scope; widen the window or change `stage_scope`.
- Over-saturated or blown-out results: lower `strength`, lower
  `correction_limit`, or enable projection with `parallel_retention` below 1.

## Relation to published methods

- **NAG** (Normalized Attention Guidance) extrapolates positive attention
  away from negative-prompt attention and bounds the L1 norm of the guided
  attention. ASAG's `legacy_nag` normalization is that operator; ASAG
  additionally allows other references and a bound on the correction alone.
- **TACA** (temperature-adjusted cross-modal attention) rescales the
  cross-modal attention logits of MM-DiT models with a timestep-dependent
  temperature to counter the imbalance between image and text token counts.
  ASAG's rebalancing adds a constant `log(g)` to the text-key logits of image
  queries, computed exactly from partitions, with optional sigma and block
  scheduling. It is related in intent and is not TACA (no temperature on all
  cross-modal logits, no LoRA fine-tuning).
- **APG** (Adaptive Projected Guidance) splits the CFG update into components
  parallel and orthogonal to the conditional prediction, down-weights the
  parallel one, and adds rescaling and reverse momentum. ASAG's projection
  applies the parallel/orthogonal split to the attention correction relative
  to baseline attention, before the bound, and has no momentum.
- The image-only reference is a Krea 2-specific construction: with text
  positions sharing one attention over [text | image], removing the text keys
  gives the exact reference whose contrast is the text contribution `p (T - I)`.

## What is and is not verified

Verified on CPU with the real ComfyUI Krea 2 model code and a small randomly
initialized model:

- Every operator against a dense block-by-block reference implementation
  (maximum absolute error below 1e-5 in FP32).
- Partition recombination and rebalancing against dense attention with a
  logit bias; image-only contrast equals `p (T - I)`.
- `legacy_nag` preset bitwise equal to the NAG path (also at node level and
  with diagnostics on); backend and partitioned execution agree.
- Block, sigma and stage scheduling, FP32 window boundaries, batch
  independence, interruption cleanup, repeatability, the native apply node,
  and Spectrum forecasting with constant and ramped schedules.

Not verified: image quality on real Krea 2 checkpoints, the CUDA flash and
memory-efficient kernels (guarded by the one-time FP64 self-check), and the
performance of the partitioned path relative to custom attention backends.
