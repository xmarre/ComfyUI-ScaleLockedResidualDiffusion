# Krea 2 Adaptive Semantic Attention Guidance (ASAG)

ASAG is an attention-level guidance operator for Krea 2 that generalizes the
Scale-Locked [Krea 2 NAG](krea2-nag.md) integration. It runs inside the native
Krea 2 transformer blocks, uses one shared image state for every reference,
needs no second denoiser pass, and works at CFG 1.0.

Where NAG contrasts positive attention with attention to a *negative prompt*,
ASAG contrasts it with a configurable *reference* (the image's attention to
itself, a zero text context, or any encoded prompt) and adds optional,
independently switchable mechanisms: exact text-attention rebalancing, a
content/competition decomposition of text-reference contrasts, a (one-sided)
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
model evaluation. When the configured operator is an exact identity, the
node returns its input model unchanged. That needs every active part to be
neutral, for example `strength` and `concept_strength` 0 with
`text_attention_gain` 1 and `text_residual_strength` 0, or `block_selection`
`all:0` with `text_residual_strength` 0. Zero contrast strengths alone do not
disable ASAG: a `text_attention_gain` other than 1 still rebalances the image
rows, and the text residual follows its own `text_residual_strength` and
`text_residual_blocks`, independent of `strength` and `block_selection`. Witnesses (evaluation and call counters) are kept per
sampling call, so concurrent or nested sampling calls with the same patched
model do not mix their counts; each call logs its own counters.

At the start of every sampling call, the node re-checks the options the call
actually runs with (after hooks and wrappers are applied): the model must
still carry this installation (the same ASAG owner and its own input patch,
once), the same diffusion model, and only qualified companions (the verified
ModeExplorer feature hook, supported attention routes that still satisfy the
operator). Attention, input or block-replacement patches added after the
Apply node, a second NAG/ASAG installation, or Model Sparse Attention are
rejected before the first model evaluation.

## Operator

Per guided transformer block, for the image-token rows of the attention output
(all heads concatenated, before the output gate and projection):

```
B   = baseline attention of the image tokens over [positive text | image]
      (native joint attention, or its exact rebalancing when text_attention_gain != 1)
R_g = global reference attention (same image queries, keys and values;
      the reference context replaces the positive text)
R_c = concept reference attention (optional)

D(R) = B - R                                   (image_only references)
D(R) = content_strength * content + competition_strength * competition
                                               (text references, in the reference's
                                                competition basis; = B - R at 1/1)
C   = w * (strength * D(R_g) + concept_strength * D(R_c))
C   = orthogonal_retention * C_perp + parallel_retention * s(k) * C_par   (optional)
out = B + bound(C)
```

`C_par = k B` is the component of `C` along `B` per token
(`k = <C, B> / ||B||^2`), `C_perp = C - C_par`, and `s(k)` is
`expansive_retention` for `k > 0` and `contractive_retention` for `k < 0`.
`w` is the product of the block multiplier, the sigma-schedule weight and the
stage multiplier. The text-token rows of the attention output are never
corrected (only optionally scaled by the text-residual mechanism).

### Composition

Order of operations per guided block:

1. **Baseline.** `B` is the native joint attention of the image tokens, or its
   exact rebalancing when `text_attention_gain != 1`. Every reference is
   rebalanced the same way, so contrasts compare like with like.
2. **Contrasts.** Each reference contributes `B - R` (image-only) or its
   weighted decomposition (text references).
3. **Weights.** Strengths, block, sigma and stage multipliers.
4. **Projection** (optional), relative to `B`.
5. **Bound.** The normalization limits the correction relative to `B`.
6. **Text residual** (optional), on the positive text rows only.

The rebalancing displacement `B - A_native` is part of the baseline and is not
limited by `correction_limit`; the bound limits only the contrastive
correction. The total displacement of an image token from native attention is
the rebalancing displacement plus the bounded correction (diagnostics report
both).

Exact identities, all tested:

- `strength = 0` and `concept_strength = 0` (or `legacy_nag` with `nag_alpha = 0`,
  or all projection retentions that annihilate the correction) remove the
  contrastive correction. With `text_attention_gain = 1` as well, the image
  rows are unchanged; ASAG as a whole is an identity only if
  `text_residual_strength = 0` too.
- All four retentions 1 leave the correction unchanged (the projection is
  neutral even when enabled).
- `content_strength = competition_strength = 1` is the undecomposed contrast,
  exactly (the decomposition is not evaluated), in either competition basis.
- `concept_decomposition = independent` with concept fields equal to the
  global operator reproduces `inherit` bit for bit.
- `text_attention_gain = 1` leaves the baseline equal to native attention.
- A sigma weight or stage multiplier of 0 leaves the block unguided. A
  `block_selection` multiplier of 0 removes the block's correction and
  rebalancing; its text residual follows `text_residual_blocks`.

### Effective operator

Before anything is installed, the settings are resolved into a per-stage,
per-block operator plan. A stage whose plan cannot change any output (all
block multipliers 0, `refinement_strength_scale` 0 for refinement passes,
zero strengths, an annihilating projection, `legacy_nag` with `nag_alpha` 0
and no rebalancing or residual) installs nothing: no patch, no attention
override, no appended reference rows, no checks that only guided runs need.
Reference text streams are appended only when some block of the stage uses
them. Partition statistics are required only by active consumers: blocks that
rebalance (unless through `backend_key_bias`) and blocks whose text-reference
contrast is decomposed with non-neutral content/competition weights, per
reference (a decomposed concept with an undecomposed global contrast, or the
reverse, still evaluates one image-key partition per block, shared). Dormant
settings (for example decomposition weights on a contrast that is zero, on an
`image_only` contrast, or on blocks whose multiplier is 0) never require
partitions, kernel qualification or a change of backend. A stage that changes
no image rows (text residual only) uses backend execution whatever
`execution` says. Composed coefficients are validated per block before
sampling as they are applied: strength (or `concept_strength`) x block
multiplier x stage multiplier at most 1000, where text-reference contrasts
(including the concept) also include the larger content/competition weight
of their own operator when the contrast is decomposed (the concept's own
weights with `concept_decomposition = independent`), and an `image_only`
contrast does not;
`|log g|` x block x stage at most 30; text residual coefficient at most 10;
block multipliers 0–10. The error names the block and factors.

### References

| `reference_mode` | `R_g` | Extra work |
|---|---|---|
| `image_only` | Attention of the image tokens over the image tokens only. `B - R_g = p * (T - I)`, where `T` is the attention over the text keys alone, `I` over the image keys alone and `p` the joint softmax mass on text. The contrast is exactly the semantic contribution of the prompt to each image token. | No text stream. |
| `zero_conditioning` | Attention over [zero text context \| image], where the zero context has the positive prompt's length and its tokens run through the model like the positive ones. This is the reference that legacy NAG uses for an all-zero negative (for example `ConditioningZeroOut`). | One reference text stream. |
| `provided_conditioning` | Attention over [reference text \| image] for the `reference_conditioning` input (for example an encoded empty prompt, a prompt with one concept omitted, or a negative prompt). | One reference text stream. |

Three references that are easy to confuse:

- **Zero context** (`zero_conditioning`): every text feature is 0 at the
  positive prompt's length. Text keys still carry positional and normalization
  effects; their values carry no prompt content.
- **Encoded empty prompt** (`provided_conditioning` with an encoded `""`): an
  empty prompt still produces text-encoder tokens with non-zero embeddings
  (template and special tokens), usually of a different length.
- **No text at all** (`image_only`): the reference has no text keys, so the
  contrast is the entire text contribution `p (T - I)`.

**Removal versus replacement.** A `provided_conditioning` prompt that *omits*
an attribute (same prompt without "red") contrasts against a context where
the attribute is absent: the correction amplifies whatever the attribute
adds. A prompt that *replaces* it (same prompt with "blue" instead of "red")
contrasts against a competing value: the correction also pushes away from the
replacement. The `matched_prompt` preset is meant for both, with a reference
that keeps the rest of the prompt (layout, subject, style) so that the
contrast isolates the edited attribute.

Concept guidance (`concept_strength > 0`, `concept_conditioning` input) adds
a second, independent contrast against an encoded concept prompt; it costs
nothing when 0. With `concept_strength > 0`, a disconnected
`concept_conditioning` input is an error (it is never silently ignored).
Positive `concept_strength` moves the attention away from the concept
reference, exactly as `strength` does for the global reference.

Reference text streams pass through every block, including blocks where the
correction is disabled, so a reference at block N is the same as in a fully
guided run. They read the shared image state and never write it. References
are snapshotted when sampling starts.

The positive and reference text streams need not share arithmetic. With
`partitioned` or `partitioned_int8` on a rectangular block route (for example
Comfy Kitchen INT8), positive text rows use that route while reference text
rows use exact key partitions. Identical positive and reference conditioning
therefore gives a zero contrast at the first guided block but not in later
blocks, and the guided baseline is not the native joint call. Identical
conditioning measures this backend divergence; it does not reproduce native
sampling on such routes.

### Normalization (bound)

The bound limits the injected correction relative to the baseline of the same
token. It never changes `strength`.

| `normalization` | Result per image token |
|---|---|
| `correction_l1` | `B + C * min(1, correction_limit * \|\|B\|\|_1 / \|\|C\|\|_1)` |
| `correction_l2` | the same with L2 norms |
| `none` | `B + C` |
| `legacy_nag` | NAG's bound on the guided result: `G = B + C`, `G' = G * min(1, nag_tau * \|\|B\|\|_1 / \|\|G\|\|_1)`, `out = B + nag_alpha * (G' - B)` |

Every scalar setting is checked against the ranges in
[Parameters](#parameters) at configuration time, also when a value arrives
through a linked input or programmatically (for example `correction_limit`
outside 0.01–10 is rejected, so the FP32 bound cannot overflow on a zero
baseline).

The `correction_l1`/`correction_l2` bound holds for every finite row. Rows
whose largest magnitude lies in `[2^-56, 2^56]` use plain FP32 norms. For
other rows a plain FP32 norm can overflow, which would drop the correction or
skip the bound, or underflow. Those rows use norms of the row scaled by an
exact power of two, and the factor is formed from the scaled norms and the
exponent difference.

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
uses `w * log(g)`, i.e. the effective gain `g^w` (1 at weight 0). Text
queries are never rebalanced. References are rebalanced the same way, so the
contrast compares like with like. `g > 1` increases the influence of the
prompt on every image token, `g < 1` decreases it. With `image_only`, the
contrast becomes `p' * (T - I)`.

Two executions implement it:

- `partitioned` (exact): from the text-key and image-key partitions with
  their log-sum-exp statistics, recombined exactly; no attention matrix or
  dense bias is materialized.
- `backend_key_bias`: through the block's own attention backend, with image
  queries and text queries in separate calls. Image queries receive an
  additive FP32 key bias of shape `(1, 1, 1, keys)` with `log(g)` on the text
  keys (natural-log logit units, the SDPA convention). Only routes that accept
  such a bias without materializing a query x key mask qualify: Comfy Kitchen
  INT8 (`comfy_kitchen.int8_attention` prepares a compact per-key layout for
  query-broadcast masks on CUDA). Splitting the queries changes INT8 query
  quantization groups, so results are not bitwise equal to a joint call or to
  `partitioned`; the CPU tests check the arithmetic with an exact stand-in
  backend. This execution is never chosen by `auto`, and it is not qualified
  on GPU hardware by the tests in this repository.

Rebalancing is rejected with `execution = backend`.

### Resolution compensation (experimental)

`resolution_compensation = beta` adds, for image queries in every block of
every in-window evaluation, the text-key logit offset

```
b = beta * log(N / N_ref)        logit(p') = logit(p) + b
```

where `N` is the evaluation's image-token count (one token per 2 x 2 latent
cell after Krea 2's patch padding; 16 x 16 output pixels with the 8x VAE)
and `N_ref` is the reference count. It is the operator of
`text_attention_gain` with a resolution-dependent gain `(N / N_ref)^beta`,
added to the gain's own offset, and it applies to the positive context and to
every text reference alike. Duplicating every image key `r` times multiplies
the image partition sum by `r` and leaves the normalized image output
unchanged; `beta = 1` then restores the reference odds, and the joint
attention output, exactly. Real resolution changes are not duplication; how
Krea 2's log-odds actually scale is measured with resolution diagnostics and
the resolution probe (see the
[research record](research/krea2-asag-resolution-conditioning-2026-12-08.md)).

- `resolution_reference = planner` uses the planner's token count of the
  same Scale-Locked run. The planner's offset is 0, so the planner is never
  changed or re-routed. Native sampling (`Krea 2 ASAG Apply`) has no planner
  and rejects it.
- `resolution_reference = fixed_tokens` uses `resolution_reference_tokens`
  (4096 = 1024 x 1024 output).

Compensation is independent of `strength`, `block_selection`,
`sigma_schedule` and `refinement_strength_scale` (a pass with stage
multiplier 0 still receives it inside its window); text queries are never
changed. Its offset is not a temperature: within the text and image
partitions the attention distributions are unchanged. With a text reference,
both masses move by the same offset, so the competition `p - q` is not
monotone in `beta` (it decreases again once both masses saturate). It needs
`partitioned`, `partitioned_int8`, `backend_key_bias` or `auto` execution;
where a block already runs partitioned it adds no attention work, otherwise
`auto` re-routes the compensated evaluations through partitions. An
evaluation whose offset is 0 (its token count equals `N_ref`) and that has
no other operator runs native attention without resolving any kernel. The
offset each block applies (its rebalancing offset plus `b`; offsets of
opposite sign cancel) must stay within 30 nats. The pass log reports
`resolution_compensation=<tokens>tok:<offset>` and `reference_tokens`.

### Content and competition

For a text reference `R` (zero, provided or concept), with image-key attention
`I`, positive and reference text-key attention `T` and `T_R`, and their
(rebalanced) joint text masses `p` and `q`:

```
A_pos = I + p (T - I),       A_ref = I + q (T_R - I)

competition_basis = symmetric (default):
  content     = m (T - T_R),                 m = (p + q) / 2
  competition = (p - q) ((T + T_R) / 2 - I)

competition_basis = positive_anchored (experimental):
  content     = q (T - T_R)
  competition = (p - q) (T - I)

competition_basis = continuous (experimental), anchor a = competition_anchor in [0.5, 1]:
  content     = ((1 - a) p + a q) (T - T_R)
  competition = (p - q) (a T + (1 - a) T_R - I)

A_pos - A_ref = content + competition      (exact, every basis and anchor)
```

*Content* is what the image reads from the text at a fixed text mass;
*competition* is how much more (or less) the image attends to text at all.
`content_strength` and `competition_strength` (default 1) weight the two
parts per head, before the strengths, projection and bound. Values other
than 1 need partition statistics (`partitioned`, `partitioned_int8`, or
`auto`), are evaluated per head in FP32 chunks, and apply to text references
only: an `image_only` reference keeps its direct contrast `p (T - I)` (it has
no reference text), and an enabled `image_only` global contrast (`strength`
above 0) whose weights no inheriting concept contrast consumes rejects
non-neutral weights. With `strength` 0 the global weights are dormant and
accepted, for example to study an independent concept operator alone. With both weights 1 the
decomposition is not computed, so the basis has no effect.

**Bases.** Both bases split the same contrast exactly; they differ in where
the reference's value output `T_R` enters. The symmetric competition term
moves along `(T + T_R)/2 - I`, which contains `T_R`. The positive-anchored
competition term moves along `T - I`, the positive prompt's own text
contribution, so with `p`, `q`, `T` and `I` fixed it does not depend on
`T_R`. It still depends on the reference through `q` (the reference's keys
and the shared image keys), and, through the sampling trajectory, on
everything earlier corrections changed. Its content term uses the reference
mass `q` in place of the mean mass. The difference between the two
competition terms is `(p - q)(T - T_R)/2`.

**Continuous basis.** `continuous` interpolates between the two bases with
the coefficient `a` (`competition_anchor`, 0.5 to 1). The competition
direction `a T + (1 - a) T_R - I` moves from the symmetric midpoint (`a` =
0.5) to the positive prompt's own text contribution (`a` = 1), and the
content mass `(1 - a) p + a q` moves complementarily from `(p + q)/2` to `q`,
so content plus competition stays exactly `A_pos - A_ref` for every `a`.
Expanding the two terms shows the identity:
`(1-a)p(T - T_R) + aq(T - T_R) + (p - q)(aT + (1-a)T_R) - (p - q)I
= pT - qT_R - (p - q)I`.

`a` = 0.5 and `a` = 1 are not reimplemented: they dispatch to the existing
`symmetric` and `positive_anchored` arithmetic and produce bitwise the same
outputs, diagnostics and kernel calls, including the anchored path that
skips the reference value rows. An interior `a` needs `T_R` and keeps the
reference value rows. The anchor is ignored with the other bases and when
both weights are 1 (the undecomposed contrast).

One continuous reference reproduces, in exact arithmetic, two references
that see the same conditioning tensors with competition-only operators: a
`positive_anchored` one with effective weight `u` and a `symmetric` one with
effective weight `v` (strength x competition weight). Their summed
competition is `S (p - q)(a T + (1 - a) T_R - I)` with `S = u + v` and
`a = (u + v/2) / S`; for example `u = v = 1` is strength 2 at anchor 0.75.
Because both two-stream terms are summed before the shared projection and
bound, the bounded outputs agree as well. The two configurations are not
bitwise identical (the floating-point operations differ), and the
correspondence needs the same tensors in both streams; it does not hold for
two different reference prompts. The single stream evaluates one reference
instead of two: per guided block 5 partition attention calls instead of 8,
and one reference propagation and reference attention call instead of two.

With competition-only weights, the anchored correction at one attention call
is an extrapolation of the positive mixture coefficient:
`A_pos + s (p - q)(T - I) = I + (p + s (p - q))(T - I)` for an effective
competition coefficient `s` (strength x weight x block x sigma x stage). The
coefficient `p + s (p - q)` is not clamped to `[0, 1]`; the projection and
the bound act on the correction afterwards, as for every contrast. For the
continuous basis, `B` plus a correction with effective content and
competition coefficients `c` and `s` is the mixture
`(1 - p - s(p - q)) I + (p + c m_a + s a (p - q)) T + (-c m_a + s (1 - a)(p - q)) T_R`
with `m_a = (1 - a) p + a q`; the three coefficients sum to 1 and none is
clamped.

**Concept operator.** With `concept_decomposition = inherit` (default) the
concept contrast uses `competition_basis`, `competition_anchor`,
`content_strength` and `competition_strength`, as before. With `independent`
it uses `concept_competition_basis`, `concept_competition_anchor`,
`concept_content_strength` and `concept_competition_strength` instead, so the global and concept contrasts
can use different operators (for example anchored competition against a
zero reference and content against a concept prompt). Each contrast is
weighted, then the two are summed and projected and bounded once, as before;
there is no per-reference normalization.

The competition coefficient `p - q` is not formed by subtracting the two
rounded masses, which loses its relative accuracy in FP32 when `p` and `q`
are nearly equal. With `a = lse_T - lse_I + log g`, `b = lse_R - lse_I + log g`
and `delta = lse_T - lse_R`, it is computed as
`sign(delta) (1 - exp(-|delta|)) sigmoid(max(a, b)) sigmoid(-min(a, b))`,
which is the same quantity in exact arithmetic and has a few FP32 units of
relative error.

Anchored competition-only guidance (including `continuous` at anchor 1)
does not read the reference's text-key value output: its text partition is still evaluated (for `q`), but the
reference value rows are not copied to FP32 for the correction when
diagnostics are off.

### Projection

With `projection_enabled`, the correction is split per token into the
component parallel to the baseline and the orthogonal remainder, and the two
are scaled by `parallel_retention` and `orthogonal_retention` (for tokens
whose baseline is numerically zero, see below). The parallel
component mostly changes the magnitude of the attention output, the orthogonal
one its direction. `parallel_retention < 1` suppresses the magnitude change
(a typical source of over-saturation in guidance), `parallel_retention = 0`
removes it.

The parallel component is further split by sign. `k = <C, B> / ||B||^2 > 0`
lengthens the token's attention vector (expansive), `k < 0` shortens it
(contractive); `expansive_retention` and `contractive_retention` multiply the
parallel component of each sign (on top of `parallel_retention`). For example
`expansive_retention 0.3, contractive_retention 1` suppresses over-saturation
while keeping corrections that reduce a token's magnitude.

Near-zero baseline guard: a token with `||B||^2 <= 1e-30` has no usable
direction, so `k = 0` and its whole correction is treated as orthogonal: it is
scaled by `orthogonal_retention` only, and `parallel_retention`,
`expansive_retention` and `contractive_retention` do not affect it. The bound
then applies as usual (under `correction_*` such a token receives at most
`correction_limit * ||B||`, which is 0 for an exactly zero baseline). With
equal expansive and contractive
retentions the arithmetic is the symmetric projection; previous settings
(both 1) are numerically unchanged.

All four retentions 1 make the projection a no-op even when enabled. There is
no momentum or history: each evaluation is independent, so Spectrum
forecasting and solver history see an ordinary per-evaluation model.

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

A one-point window (`sigma_start` and `sigma_end` equal after the FP32
conversion) has weight 1 for every schedule. All rows of a batch are guided
with one sigma weight: a batch whose rows have different sigmas and different
schedule weights is rejected (use a constant schedule for mixed-sigma
batches).

A schedule weight of 0 (the low-noise edge of a `*_decay` schedule, the
high-noise edge of a `*_rise` schedule) is a native evaluation. When the
planner is the only active stage (`stage_scope = planner_only`, or a wider
scope whose other stages are absent in the regeneration mode or have an
identity operator, such as `all` with `planner_final_upscale_only`), a window
in which every planner sigma has weight 0 has no effect and is rejected
before sampling, like a window that contains no planner sigma.

### Stages

`stage_scope` selects diffusion passes by their resolution role, independently
of solver selection and Spectrum's planner/highres labels. Existing scope
values and defaults are unchanged.

| Scope | Planner | Intermediate resolution(s) | Output resolution |
|---|---|---|---|
| `all` | yes | yes | yes |
| `planner_only` | yes | no | no |
| `refinement_only` | no | yes | yes |
| `intermediate_only` | no | yes | no |
| `planner_and_intermediate` | yes | yes | no |
| `final_only` | no | no | yes |

Every intermediate diffusion pass is selected, including an automatically
inserted stage or an intermediate spectral-progressive segment. In
`planner_final_native_refine`, the sole refinement denoises below the output
resolution, so it is intermediate for guidance even though it uses the final
solver; the subsequent latent-only enlargement has no diffusion evaluation.
`planner_final_upscale_only` has no refinement diffusion. A scope with no
matching diffusion pass is rejected before sampling; a combined scope can
still select its planner when no intermediate stage exists. Fully locked
steps are unchanged. Stage roles are logged separately for guidance, while
existing companion stage labels remain unchanged.

`refinement_strength_scale` multiplies `w` in both intermediate and final
passes (1 keeps the planner strength, 0 disables guidance there). The sigma
window applies independently to the actual evaluated sigmas of each selected
pass. For example, with img2img start sigma 0.5, the default end sigma 0.5
usually selects only the first refinement evaluation; lower `sigma_end` to
include later evaluations. `planner_and_intermediate` is useful when the
output stage should retain native speed and rendering. With no guidance on
that stage, there is no ASAG reference stream or attention override from
this integration.

### Stage overrides

`Krea 2 ASAG Stage Override (Scale-Locked)` takes an ASAG configuration and
replaces settings for one role: `planner`, `intermediate`, `final`, or both
refinement roles (`refinement`). Every replacement is optional; an unset
value inherits the shared `Krea 2 ASAG Settings` value.

| Widget | Replaces | Inherit |
|---|---|---|
| `sigma_start`, `sigma_end` | the role's sigma window | `sigma_window = inherit` |
| `strength_scale` | `refinement_strength_scale` (refinement roles only) | -1 |
| `resolution_compensation` | `beta` | -1 |
| `strength` | global contrast strength | -1 |
| `concept_strength` | concept contrast strength | -1 |
| `text_attention_gain` | text attention gain | -1 |
| `sigma_schedule` | the shared sigma schedule | `inherit` |
| `*_ramp_start`, `*_ramp_end` | an operator ramp (below) | both -1 |
| `ramp_domain` | the ramp progress domain | `inherit` |

The widgets after `resolution_compensation` are appended optional inputs, so
saved workflows keep their behavior: the window is replaced (the previous,
mandatory behavior; `sigma_window = replace` is the default) and nothing else
changes. Values below -1, or a ramp with only one edge set, are rejected.

**Inheritance and precedence.** A role's configuration is the shared
configuration with that role's replacements applied to a copy; the shared
configuration is never modified, and no role's values reach another role.
The last override node addressing a role replaces that role's whole override:
a `refinement` override followed by a `final` override leaves the
intermediate role with the `refinement` values and the final role with only
the `final` node's values (its inherited fields take the shared values, not
the earlier `refinement` values). An explicit 0 (for example `strength = 0`)
disables that operator in the role; -1 inherits.

**Absolute values and the stage multiplier.** `strength`, `concept_strength`
and `text_attention_gain` are absolute values of the role. In refinement roles
the stage multiplier (`refinement_strength_scale`, or the override's
`strength_scale`) still multiplies the global and concept strengths, the log
of the gain and the text residual, exactly as for the shared values, so a
legacy `strength_scale` keeps its meaning. To set a refinement strength
directly, leave `strength_scale` at 1 (or inherit a shared 1) and set
`strength`. The planner has no stage multiplier; a planner override rejects
`strength_scale`. Resolution compensation is not multiplied by the stage
multiplier.

**Role-local validation.** Every overridden role's configuration is validated
when the node runs, with the same rules as the shared settings: a role
`concept_strength > 0` needs `concept_conditioning` on the Settings node, a
role `text_attention_gain != 1` needs partition statistics or a key-bias
route, and a strict `anchored_fast_path` (`required`, `lse_only`,
`arithmetic_only`) needs an eligible reference in every guided role (use
`auto` when some role has none, for example a role with `strength = 0`).
Reference streams are installed per role: a concept stream is propagated only
in roles whose concept contrast is active.

**Selection.** An override selects its role even when `stage_scope` excludes
it, so `stage_scope = planner_only` with a `final` override guides the planner
and the final pass only. Windows are absolute flow sigmas of each evaluation,
as for the shared window; a composition-locked step evaluates no model and
consumes no schedule state. Native sampling rejects overrides. The
first-handoff experiment (`compare_first_handoff`) widens the window of the
role's own settings, so its guided first prediction is guided whatever the
role's override window.

**Logging.** The sampler logs the resolved configuration of every role before
sampling (`Krea 2 ASAG resolved <role> configuration: ...`) and, after each
pass, the configuration the pass actually ran with and one entry per guided
evaluation: its sigma (where read), the schedule-times-stage weight, the ramp
multipliers (when ramped) and the compensation offset.

### Operator ramps

A ramp multiplies one operator by `m(u) = end + (start - end) u`, `u` in
[0, 1], on top of the sigma schedule, block and stage multipliers:

| Ramp | Multiplies |
|---|---|
| `global` | the global contrast coefficient |
| `concept` | the concept contrast coefficient |
| `gain` | `log(text_attention_gain)`: the odds multiplier is `gain^m`, a geometric interpolation in odds |
| `compensation` | the resolution-compensation offset `beta log(N / N_ref)` |

`ramp_domain` defines `u`:

- `pass` (default): `u = (sigma - s_last) / (s_first - s_last)`, where
  `s_first` and `s_last` are the first and last evaluated knots of the pass's
  sampler sigmas (`sample_sigmas`, the penultimate entry being the last
  evaluated knot). The first evaluation of a pass gets `start`, its last
  evaluation `end`; a one-evaluation pass gets `start`. Solver sub-steps
  between knots get intermediate values; values outside the knots are clamped.
  With `first_stage_source=trajectory`, non-Euler replay includes locked
  knots. A completed source starts the pass ramp at its actual start sigma.
- `window`: `u` is the position in the role's guided sigma window, the domain
  of `sigma_schedule`.

With two final-stage evaluations and `pass`, `start` and `end` are exactly
the two applied multipliers. Ramps change nothing at `(1, 1)` (the default):
the coefficients are multiplied by exactly 1. A ramp with peak 0 disables its
operator; a reference whose ramp is 0 at an evaluation is neither encoded nor
propagated in that evaluation. Composed-coefficient bounds use the ramp peak;
the composed text-key offset (ramped gain plus ramped compensation) is checked
at every evaluation. Ramped operators are not constant, so Spectrum never
shares forecast history between evaluations with different multipliers. The
`pass` domain reads the pass's sigma list once per sigma tensor (a small host
read).

A ramp is effective only where its operator acts in some block of the role's
stage: the global or concept contrast, rebalancing (`text_attention_gain`
other than 1) or resolution compensation. A non-constant ramp of an operator
that acts nowhere in that stage (strength 0, gain 1, compensation 0, or a
stage multiplier of 0) is dormant: it is made neutral when the stage is
installed, so the stage runs, reads sigmas and reports its forecaster regime
exactly as without the ramp, and the per-pass effective configuration omits
it.

A batch evaluated with different sigmas per row is accepted only when every
row gets the same ramp multipliers (constant ramps, or rows clamped to the
same `u`); otherwise it is rejected, as for a sigma-varying `sigma_schedule`.

A non-constant ramp can be 0 at every evaluation a pass actually makes, for
example a `pass` ramp that starts at 0 in one-evaluation passes, or a
`window` ramp whose zero edge is the only evaluated sigma. Those evaluations
are inside the sigma window but run natively; the pass reports them
(`zero_operator_in_window_forwards`) and warns that its effective operator
was zero at each, rather than that no sigma was inside the window. A run in
which no evaluation of any pass was guided is still rejected after sampling,
with the cause stated. Whether a `pass` ramp reaches its nonzero values
depends on the pass's evaluation count, which adaptive restart schedules fix
only during sampling; it is not rejected beforehand.

### Concept guidance with a matched counterfactual

The concept contrast compares the positive prompt with `concept_conditioning`
and is independent of the global (appearance) reference. For a semantic
attribute, encode a counterfactual of the same realized prompt that removes
the attribute (omission) or states the competing attribute (opposition), and
change nothing else; expand wildcards once and derive both prompts from the
same text. Omission and opposition are different interventions.

At fixed Q/K/V, a competition-only contrast changes only how much each image
token attends to text in aggregate, `(p - q)(T - I)` in the positive-anchored
basis: it cannot by itself prefer the tokens that differ between the prompts.
The content part, `q (T - R)` (positive-anchored) or `m (T - R)` (symmetric),
is the difference of what the image reads from the two texts and is where a
matched counterfactual can be attribute-specific. Neither part is spatially
localized by construction: contextual text encoding and later blocks spread a
one-attribute prompt difference over all tokens.

`concept_decomposition = independent` gives the concept its own basis and
weights; `concept_content_strength`, `concept_competition_strength` and
`concept_competition_anchor` select competition-only, content-only or both.
A content-bearing concept reads its reference value output, so it uses the
full reference partition even when the global reference uses the value-free
fast path; `arithmetic_only` continues to serve the eligible global reference
(the concept term is never dropped). Cost per guided block: one reference
text-stream propagation (reference text queries over the reference text and
image keys) plus one image-query reference partition with value output over
the concept's text keys; no extra image-key attention. Restrict it in stages
and blocks with Stage Override values (`concept_strength`, ramps) and
`block_selection`.

The global and concept corrections share one bound. With `diagnostics` on, the
log reports each reference's weighted correction, their RMS ratio and cosine
before projection and bound (`joint_references`), the pooled bound statistics,
and `delivered_attribution`: the bounded correction split by the realized
per-token linear map of the projection and bound (for `correction_l1`,
`correction_l2` and `none`; `concept_energy_share` is the concept part's
projection on the bounded correction). The map holds each token's realized
bound factor and projection sign fixed, so in exact arithmetic the two parts
sum to the bounded correction; evaluated in FP32 they do so up to rounding,
reported as `attribution_residual_rms`. The attribution decomposes the
bounded correction tensor, not the realized output displacement `out - B`,
which also contains the rounding of the addition (see
`realization_residual_rms`). It is not the correction each reference would
deliver alone. `legacy_nag` normalization is affine in the correction and is
reported as unattributable. Diagnostics read every reference value output, so
they need `anchored_fast_path = off` or `auto`.

### Compute at refinement resolutions

Partitioned execution already shares the expensive image-key/image-query
attention across positive and reference contexts. Reference text queries
and image-to-text partitions still cost work proportional to image tokens
and text length; the image-key attention itself grows quadratically with
image-token count. In contrast, backend execution of a text-reference
contrast evaluates the expensive image-key interaction in each full context.
Partitioned execution uses a qualified fused LSE kernel, not necessarily the
selected quantized backend, so this reduction in attention work is not a
wall-clock speedup guarantee. `partitioned_int8` computes the image-key
partition, the only partition whose cost grows with the square of the image
size, with Comfy Kitchen's INT8 attention, the kernel of the Comfy Kitchen
INT8 route. A guided block then performs the same quadratic work as one
native block on that route; the remaining partitions and the combination are
linear in image tokens. The competition-only operator still needs both
positive and reference text outputs and their masses. With diagnostics off,
it does not allocate the unused content term (and vice versa for content-only).
Do not replace it with uniform text-key odds amplification to save compute;
that changes the operator. Restricting the guided passes, sigma window and
block selection bounds the amount of extra work without silently changing
selected-stage settings. GPU timing and image-quality qualification of
shorter high-resolution guidance schedules remain empirical tasks.

### Spectrum forecasting

With a constant schedule (and an unchanging stage multiplier) the guided model
is the same function at every evaluation, and Spectrum's forecasts continue
across the window. A non-constant schedule changes the model at every
evaluation; the sampler reports the guidance regime per evaluation, so the
companion Spectrum release resets its forecast history at every guided
evaluation and does not forecast inside a non-constant window. This is the
same contract as NAG's window edges.

## Execution and backends

### Attention routes

Each native block's attention reaches one *route*, resolved in ComfyUI's
dispatch order: an `optimized_attention_override` (the model attention
selector, KJ Sage, Sol-Krea2), which replaces every per-block preference;
otherwise the block's own `comfy_attention` preference (Comfy Kitchen INT8 or
Sol from the checkpoint); otherwise the global attention function the Krea 2
model calls (PyTorch, Sage, Comfy Kitchen INT8 via the launch option, or
another dense function). Routes are resolved per block, so a model can mix
them; the log reports each route and its blocks.

| Route | Unequal query/key lengths | Order/grouping sensitive | Exact dense | Key bias |
|---|---|---|---|---|
| PyTorch (selector or global) | yes | no | yes | no |
| Comfy Kitchen INT8 (selector, per block or global) | yes | yes | no | yes |
| Comfy Kitchen Sol (per block) | no | yes | no | no |
| KJ Sage, global Sage | yes | yes | no | no |
| Sol-Krea2 override | no | yes | no | no |
| Spark-Attn override | no | yes | no | no |
| Other dense global functions | yes | no | no | no |
| Unrecognized per-block methods | no | yes | no | no |

ASAG lays out every attention call according to its route:

- Square-only routes receive only square calls: a reference text stream is
  advanced through a block by evaluating its full [reference text | image]
  context, and positive text rows under `partitioned` come from the partition
  kernel instead.
- Order- or grouping-sensitive routes (quantization groups, sparse tiles)
  receive contexts in the native [text | image] order. Only native dispatch to
  an order-insensitive dense route uses the zero-copy [image | text] suffix.
- Rectangular routes evaluate text-query-only calls directly.

### `execution`

- `backend`: every attention call goes through the block's route, as with
  NAG. Cannot rebalance or decompose.
- `partitioned`: image rows are computed from key partitions with log-sum-exp
  statistics through PyTorch's fused scaled-dot-product kernels (flash
  attention on CUDA for fp16/bf16, then memory-efficient attention; the flash
  kernel on CPU). Positive text rows keep a rectangular block route (else the
  partition kernel). This replaces the selected route's image-row attention.
- `backend_key_bias`: see [Text-attention rebalancing](#text-attention-rebalancing).
- `partitioned_int8`: `partitioned`, except that the image-key partition
  (image queries over image keys) uses Comfy Kitchen INT8 attention with
  log-sum-exp output. Every text-key partition (positive text, references),
  and every reference text row use the exact kernel. Opt-in only: `auto` never
  selects it, and no preset uses it. See [Quantized image-key partition](#quantized-image-key-partition).
- `partitioned_spark` (experimental): uses grouped Comfy Kitchen Spark for
  eligible image-key partitions and the qualified `partitioned_int8` kernel
  otherwise. See [Grouped Spark image-key partition](#grouped-spark-image-key-partition).
- `auto` (default): keeps the selected routes (`backend`) unless the operator
  needs partition statistics (rebalancing, or non-neutral content/competition
  weights), in which case it uses `partitioned`. When every block's route is
  exact dense PyTorch attention, `auto` uses `partitioned` (fewer attention
  calls, same result up to rounding) when a kernel qualifies, else `backend`.
  Mixed routes are treated conservatively: any non-PyTorch route keeps
  `backend`. The choice, the routes and any change of backend are logged once.

Only active consumers count (see [Effective operator](#effective-operator)):
a stage whose operator changes no image rows (text residual only) uses
`backend` even with `execution = partitioned`, and no kernel is qualified for
it.

**Kernel qualification.** Each fused kernel is checked once per process, per
device, dtype (fp16, bf16, fp32) and head size, at the first guided
evaluation that needs it, against an FP64 reference on tiny problems: unequal
query/key lengths, strided token slices of a (B, L, H, D) tensor, and a single
query. Results must have the exact expected shapes, device and dtypes, and
finite values within tolerance; a failing kernel is skipped. Every later call
re-checks shapes, device and dtypes (no device synchronization). Qualification
establishes the tested conventions, not speed or memory behavior at production
sequence lengths. When no kernel qualifies, `partitioned`, rebalancing and the
decomposition fail at the first guided evaluation with the reasons; `auto`
without such needs falls back to `backend`.

### Grouped Spark image-key partition

Select Spark in Model Sparse Attention (core or standalone), then select
`partitioned_spark` in the ASAG settings. This requires a Comfy Kitchen build
with `spark_attention_with_lse` from [Comfy Kitchen #408](https://github.com/Comfy-Org/comfy-kitchen/pull/408)
and the qualified INT8 fallback. For guided
image-key partitions, the selector's minimum length applies to the actual,
unpadded image-token count. Its inclusive sigma window, dense block exclusions
and keep ratio apply per evaluation. Unguided attention uses the installed
selector with its normal policy. `partitioned_int8` keeps its image-key
kernel when Spark is selected.

Comfy Kitchen evaluates selected blocks and represents each remaining block
with a weighted key/value and logit bias. The grouped kernel returns the
image output and the matching normalizer. For each query, if `c` is the
kernel's current base-2 exponent origin, `l` its 255-scaled probability sum,
and `q_hat` the dequantized query, the returned natural-log normalizer is
`(c + log2(l / 255)) * ln(2) + scale * dot(q_hat, key_center)`.
This restores the score origin before mixing the image result with exact
text partitions. Both positive and reference mixtures reuse the same
image-query/image-key output and normalizer. Token groups remain exact text
partitions, and `preserve_text_mass` preserves mass relative to this
approximate image distribution. Its agreement with the dense distribution
and matched-seed image quality need separate measurement. Routing over
query-block × key-block scores still costs quadratic work in the number of
blocks. The current grouping planner may synchronize in CUDA eigensolvers.

For partitioned execution under a Spark override without reference text
streams, positive text queries use one rectangular dense call. A verified
inherited dense selector is used where compatible. With active reference
streams, positive and reference text rows use identical two-partition
arithmetic in the exact kernel. This avoids asymmetric rounding and full
image K/V copies to concatenate reference keys. Image queries against
reference text keys continue to use exact partitions.
Check `spark_partition_calls`, `quantized_partition_calls`,
`spark_partition_fallbacks` and `positive_text_backends` in the sampling
log or pass provenance. These distinguish a Spark launch from a selected
override and record the reason for dense guided execution. CUDA launch
errors propagate normally. For operator-level qualification, run
`python tools/benchmark_spark_asag.py --help`. This measures signed image
normalizer errors, selective text mixture, competition and the bounded
correction for synthetic or captured post-RoPE Q/K/V fixtures. It does not
establish full-model image quality.

### Quantized image-key partition

`partitioned_int8` needs [Comfy Kitchen LSE support](https://github.com/Comfy-Org/comfy-kitchen/pull/390): a build whose `int8_attention`
accepts `return_lse=True` (natural-log LSE of the original logits, with the
key-stabilization anchor shift restored) on a CUDA GPU, and FP16 or BF16
activations. The exact kernel must also qualify, because the text-key
partitions use it.

**Why only the image-key partition.** Let `lse_I` be the image-key LSE of an
image query, and `lse_T`, `lse_R` the LSEs of the positive and reference text
keys. The masses are `p = sigmoid(lse_T - lse_I + log g)` and
`q = sigmoid(lse_R - lse_I + log g)`. An error `e` in `lse_I` is common to
both. Since `|d log sigmoid'(x)/dx| <= 1`, it scales `p`, `q` and `p - q` by
factors in `[exp(-|e|), exp(|e|)]`, and `sign(p - q) = sign(lse_T - lse_R)`
does not depend on `lse_I`. So the competition *coefficient* `p - q` keeps
its sign through the quantized partition, and its relative error is at most
`exp(|e|) - 1` in real arithmetic at fixed text LSEs. The stable difference avoids
FP32 cancellation for ordinary finite scores; underflow and errors in the text
LSEs themselves remain possible. Quantizing
a text-key partition would break this, because errors in `lse_T` and `lse_R`
are independent: near `p = q` they could reverse the coefficient.

This bounds the coefficient, not the competition term. With
`U = (T + R)/2 - I`, the term is `(p - q) U`, and the image partition output
`I` carries the INT8 attention error `dI`, as on the native INT8 route. The
term's error is `(p' - q' - (p - q)) U - (p' - q') dI`. The second part is not
bounded relative to the term: where `U` is small, a modest `dI` can change the
term's direction. These are per-block statements for fixed inputs; later
blocks and denoising steps see already-modified hidden states, so
`partitioned_int8` and `partitioned` do not produce equivalent trajectories.

**Qualification.** A separate quantized contract applies, with unchanged
exact-kernel tolerances. It runs once per process, device, dtype, head
size and selected text kernel, at the first guided evaluation, against an FP64 reference on small
problems:
- a short strided key partition;
- a long key partition with unequal query length;
- keys with a large common component, where Comfy Kitchen subtracts an anchor
  key, so an unrestored shift would be off by tens of nats.

Each must satisfy the structural contract and have finite values, LSE error
at most 0.05 nats and output relative RMS error at most 0.03. Two near-equal
halves of a key set must then recombine to FP64 joint attention within the
same bounds, and their partition mass must be within 0.02.

A last probe checks the deployed combination: a quantized image-key partition
with the actual selected fused text kernel, one reference whose text mass
nearly equals the positive one and one independent reference. The correction
runs on the input device, and an independent FP64 oracle uses the same
observed text partitions. The hybrid image output and LSE must also meet the
same 0.03 and 0.05 bounds:
- the coefficient `p - q` must be within the factor `exp(e)` set by the
  measured image-LSE error `e`, with a 1e-4 relative slack for FP32 rounding;
- the competition term must have relative RMS error at most 0.06 and a
  per-row cosine of at least 0.99.

In that probe the text values carry a shared offset, so `U` is not small. The
last two bounds are therefore a contract on that probe, not a guarantee where
`U` is small.

If the build lacks `return_lse`, Comfy Kitchen is unavailable, the device is
not CUDA, or a probe fails, the first guided evaluation stops with the
reasons. There is no silent fallback to `partitioned` or `backend`.

Passing establishes conventions and accuracy on small problems only. It says
nothing about speed, memory use or image quality at production sizes.

**Approximate routes.** With `backend` execution on a quantized or sparse
route, `B` and each reference are separate approximate attention calls. Their
approximation errors do not cancel in `B - R`; with `image_only` the
reference context has different quantization groups than the positive
context, so `B - R_g` equals `p (T - I)` only up to the backend's error.

**Unsupported compositions** are rejected before sampling:

- Model Sparse Attention (core or standalone) modes other than `spark-attn`,
  stacked sparse overrides, or mismatched callback ownership. Select the dense
  fallback first and apply one Spark-Attn patch. In native Krea 2 its generic
  dispatcher does not use the chunked producer's cross-step statistics.
  Spark serves square backend contexts and ordinary calls at its own eligibility
  thresholds. ASAG operators requiring LSE (including token log-odds guidance)
  use their existing partitioned execution on guided blocks; this explicitly
  replaces Spark there, rather than approximating the guidance or silently
  ignoring it. `backend_key_bias` remains unsupported with Spark.
- Sol-Krea2 with `image_only` references, concept guidance, `partitioned`
  or `partitioned_int8` execution, rebalancing or decomposition, or a zero reference without a
  snapshotted length (the native Apply node has no positive prompt at
  installation; use `provided_conditioning` there). Sol supports one text
  reference with `backend` execution. Blocks that do not use a reference do not
  count.
- ModeExplorer composed so that it rejects the Sol-Krea2 order (its own
  check runs before sampling).
- Multi-GPU work splitting.
- `backend_key_bias` when a rebalanced block's route has no key bias.

Grouped-query attention is supported; keys and values are expanded per head
as in the native model before any partition is computed.

### Anchored fast path

A text reference whose resolved operator is `positive_anchored` with content
weight 0 and a non-zero competition weight (including `continuous` at anchor
1, which resolves to it) uses the reference only through its text mass `q`,
that is through the log-sum-exp `L_R` of its image-query partition; the
partition's value output `R` is never read. `anchored_fast_path` (default
`off`) enables two equivalent executions of that operator under `partitioned`
and `partitioned_int8`:

- **LSE-only reference partition**: the reference's image-query partition
  computes only `L_R` (FP32, `(B, H, N_image)`), without value aggregation or
  a `(B, H, N_image, D)` output. On CUDA the kernel is a dedicated Triton
  online log-sum-exp (Triton must be installed); on CPU a value-free FP32
  score reduction in bounded chunks. No PyTorch or Comfy Kitchen attention
  kernel returns the LSE without the value path.
- **Shared direction**: the competition term `s (p - q)(T - I)` reuses the
  baseline's `T - I` (formed once per FP32 chunk) in the same operation order;
  the result is bitwise the original one.

| Value | LSE-only partition | Shared direction | No qualified LSE-only kernel |
|---|---|---|---|
| `off` | no | no | (original path) |
| `auto` | yes | yes | full-output partition, logged once |
| `required` | yes | yes | error before the first output |
| `lse_only` | yes | no | error |
| `arithmetic_only` | no | yes | |

The last two exist for A/B measurement. The decision is per reference and
per block: other operators (symmetric, interior continuous anchors, any
content weight, `image_only`), and every reference while `diagnostics` is on,
keep the full-output partition and the original arithmetic, also when they
share a block with an eligible reference. The image-key partition (INT8
under `partitioned_int8`), the positive text-key partition and the reference
text rows (which advance the reference stream and produce later `L_R`) are
unchanged; reference text attention stays exact. `required`, `lse_only` and
`arithmetic_only` need diagnostics off and an eligible active reference, and
are rejected otherwise; `auto` then runs the original path.

The LSE-only kernel is qualified once per process, device, dtype, head size
and full-output kernel, in two steps: against FP64 (unequal lengths,
token-major slices, one query, 64-element tile tails, large logits) to `1e-4`
nats, and paired with the selected full-output partition kernel, because the
original path computes the positive and reference LSEs with that one kernel
and their common error cancels in `p - q`. On joint-layout problems with
identical, nearly equal and independent references, the two reference LSEs
must agree within `2e-4` nats, and `p - q` and the weighted anchored term
`2 (p - q)(T - I)` must stay within the implied bound of the original path
and no further from FP64. Every call re-checks shape, dtype and device. The
probes are small: they do not establish compilation, resource limits or
speed at production sizes. The launcher rejects launches outside its
indexing range before starting them; `auto` falls back only when selection
or qualification fails, never after a launch error. The CPU kernel runs
with autocast disabled. An error `e` in `L_R`
changes `p - q` by at most `|e|/4` to first order, so the sign of `p - q` can
differ from the full-output path only where `|p - q|` is below that, and the
correction there is correspondingly small. The bound (per token across all
heads), projection, `text_mass_difference` and the unclamped coefficient are
unchanged.

Savings per guided block are the reference output allocation and write
(BF16, 48 heads, head size 128: 136 MiB at 11,616 image tokens, 963 MiB at
82,134) and one FP32 subtraction pass of the chunked correction. Their effect
on time and peak memory is not measured; see the
[research record](research/krea2-asag-lse-only-reference-2026-12-07.md),
which also has the GPU protocol and `tests/bench_krea2_asag_reference_lse.py`.

## Presets

A preset fixes the fields below; all other fields come from the node widgets.
The resolved configuration is logged in full at the start of sampling.

| Preset | Fixed fields | Intended use |
|---|---|---|
| `legacy_nag` | `zero_conditioning`, `legacy_nag` bound, gain 1, `backend`, no projection, concept or text residual, constant schedule, all blocks, refinement scale 1 | NAG against a zero negative; `strength` = `nag_scale`, `nag_tau`, `nag_alpha` from the widgets. |
| `direct_semantic` (default) | `image_only`, `correction_l1`, gain 1, no projection, concept or text residual | Prompt adherence at CFG 1.0 without a negative prompt. |
| `semantic_rebalance` | as `direct_semantic`, gain 1.5, `partitioned` | Stronger prompt influence through exact text-odds rebalancing plus the image-only contrast. |
| `projected_semantic` | `correction_l1`, gain 1, projection on, no concept or text residual; `image_only` or `zero_conditioning` reference | Contrast with controlled magnitude change (set `parallel_retention`, `expansive_retention`). |
| `matched_prompt` | `provided_conditioning`, `correction_l1`, gain 1, no projection, concept or text residual | Contrast against a counterfactual prompt that keeps the context and removes or replaces one attribute (`reference_conditioning`). |
| `advanced` | nothing | Every widget is used as set. |

All presets except `matched_prompt` and `advanced` fix `content_strength` and
`competition_strength` to 1 and the reference-operator fields to their
defaults (`symmetric`, `inherit`, concept weights 1). `matched_prompt` takes
`competition_basis`, `competition_anchor`, `content_strength` and
`competition_strength` from the widgets and fixes the concept operator fields
(it has no concept contrast). `anchored_fast_path` is taken from the widget
only by `matched_prompt` and `advanced`; the other presets fix it to `off`. The other presets also fix both anchors to
0.75, which has no effect with their `symmetric` bases. Recommended `matched_prompt` start: `strength`
0.5, `correction_limit` 1, `stage_scope` planner_only, sigma 1.0 to 0.5,
blocks `all`.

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
| `execution` | auto | auto, backend, partitioned, backend_key_bias, partitioned_int8, partitioned_spark | See [Execution](#execution-and-backends). |
| `projection_enabled` | false | | Enables the projection (all retentions 1: no effect). |
| `orthogonal_retention`, `parallel_retention` | 1.0 | 0–4 | Projection weights. |
| `expansive_retention`, `contractive_retention` | 1.0 | 0–4 | Parallel-component weight for `k > 0` / `k < 0`. |
| `content_strength`, `competition_strength` | 1.0 | 0–4 | Decomposition weights of the global text-reference contrast (and of the concept contrast with `inherit`). |
| `concept_strength` | 0.0 | 0–30 | Concept contrast scale; needs `concept_conditioning`. |
| `text_residual_enabled` | false | | Enables text-residual amplification. |
| `text_residual_strength` | 0.0 | 0–1 | `s` above. |
| `text_residual_blocks` | all | block spec | Blocks for text-residual amplification. |
| `sigma_start`, `sigma_end` | 1.0, 0.5 | 0–1 | Inclusive sigma window. |
| `sigma_schedule` | constant | | Strength shape inside the window. |
| `stage_scope` | planner_only | all, planner_only, refinement_only, intermediate_only, planner_and_intermediate, final_only | Scale-Locked diffusion resolution roles. |
| `refinement_strength_scale` | 1.0 | 0–4 | Strength multiplier in refinement passes. |
| `block_selection` | all | block spec | Blocks and multipliers for the correction. |
| `diagnostics` | false | | Accumulate statistics on the device and log them once per pass. |

| `reference_conditioning` | | CONDITIONING | Needed for `provided_conditioning`. |
| `concept_conditioning` | | CONDITIONING | Needed for `concept_strength > 0`. |
| `competition_basis` | symmetric | symmetric, positive_anchored, continuous | Decomposition basis of the global contrast (and of the concept contrast with `inherit`). See [Content and competition](#content-and-competition). |
| `concept_decomposition` | inherit | inherit, independent | Whether the concept contrast uses the global operator or the `concept_*` fields. |
| `concept_competition_basis` | symmetric | symmetric, positive_anchored, continuous | Concept basis (`independent` only). |
| `concept_content_strength`, `concept_competition_strength` | 1.0 | 0–4 | Concept decomposition weights (`independent` only). |
| `competition_anchor` | 0.75 | 0.5–1 | Anchor `a` of the `continuous` global basis (and of the concept contrast with `inherit`); ignored with other bases. |
| `concept_competition_anchor` | 0.75 | 0.5–1 | Anchor of a `continuous` concept basis (`independent` only). |
| `anchored_fast_path` | off | off, auto, required, lse_only, arithmetic_only | Execution of positive-anchored competition-only references; see [Anchored fast path](#anchored-fast-path). |
| `resolution_compensation` | 0.0 | 0–2 | Exponent `beta`; see [Resolution compensation](#resolution-compensation-experimental). |
| `resolution_reference` | planner | planner, fixed_tokens | Reference token count `N_ref`. |
| `resolution_reference_tokens` | 4096 | 1–16777216 | `N_ref` for `fixed_tokens`. |
| `resolution_diagnostics` | false | | Per-(block, head) partition statistics; see [Resolution diagnostics](#resolution-diagnostics). |
| `resolution_diagnostics_path` | "" | directory | Where resolution records are saved (empty: log only). |
| `correction_budget` | shared | shared, independent | `shared`: the global and concept contrasts are projected and bounded together. `independent`: each is projected and bounded relative to `B` on its own and the bounded corrections are added (the sum can reach twice `correction_limit`); with both contrasts active it needs partitioned execution. See [Krea 2 selective semantic guidance](krea2-semantic-guidance.md#independent-concept-budget). |

The widgets `expansive_retention` to `competition_strength` follow
`diagnostics`, and `competition_basis` to `concept_competition_anchor`
follow the two conditioning sockets, `anchored_fast_path` follows
`concept_competition_anchor`, the `resolution_*` widgets follow
`anchored_fast_path`, and `correction_budget` follows them, so workflows saved without them keep
their widget slots and load with the defaults above, which reproduce the
earlier behavior exactly.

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
| `zero_conditioning` or `provided_conditioning`, `backend` | One image attention over [reference text \| image], plus the reference text rows. |
| any reference, `partitioned` | The native joint attention is replaced by one image-key partition shared by the baseline and all references, plus small text-key partitions (`N_i x N_t`, `N_i x N_r`). |
| any reference, `partitioned_int8` | As `partitioned`, with the `N_i x N_i` image-key partition on Comfy Kitchen INT8 attention (the quadratic work of one native block on the INT8 route). |
| rebalancing, `backend_key_bias` | Image and text queries in separate backend calls (positive and each used text reference); no extra image-key work beyond `backend`. |
| anchored competition-only reference, `anchored_fast_path` on | Its `N_i x N_r` partition computes only the log-sum-exp (no value aggregation, no `N_i x D` output per head). |
| reference unused in a block | Only its text rows advance (`N_r` queries over [reference text \| image]; on square-only routes the full context). |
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
guided_sigma_range=[..] image_correction_calls=.. rebalanced_calls=..
text_residual_calls=.. reference_propagations=.. reference_attention_calls=..
extra_backend_attention_calls=.. partition_attention_calls=..
quantized_partition_calls=..
[reference_lse_only_calls=.. reference_full_output_calls=.. shared_direction_terms=..]
execution=backend|partitioned|partitioned_int8|key_bias routes=.. schedule_weight_range=[..]
```

`guided_attention_calls` counts intercepted native block attention calls (it
must equal guided evaluations x blocks, or the run fails);
`image_correction_calls` blocks whose image rows received a contrastive
correction; `rebalanced_calls` blocks whose image rows were rebalanced;
`reference_propagations` reference text streams advanced through a block;
`extra_backend_attention_calls` and `partition_attention_calls` the attention
kernel calls beyond the native ones; `quantized_partition_calls` the
partition calls that used the INT8 image-key kernel. With
`anchored_fast_path` other than `off`, `reference_lse_only_calls` and
`reference_full_output_calls` split the text-reference image-query partitions
by kind (an LSE-only partition still counts in `reference_attention_calls`
and `partition_attention_calls`), and `shared_direction_terms` counts
competition terms formed from the baseline's `T - I`. The execution line
at the first partitioned evaluation names the image-key kernel, and marks an
INT8 one as approximate; the qualified LSE-only kernel, or an `auto` fallback,
is logged once.

With `diagnostics` on (off by default), an additional line reports RMS values.
Each value is averaged over its own population, which its name states:

| Field | Population |
|---|---|
| `guided_tokens`, `baseline_rms` | image rows of every block that corrects or rebalances; the baseline is the rebalanced attention where rebalancing acts, else native attention |
| `global_reference_rms`, `global_raw_contrast_rms` | blocks with the global contrast (before weights) |
| `concept_raw_contrast_rms` | blocks with the concept contrast (before weights) |
| `content_rms`, `competition_rms`, `content_competition_cosine` | decomposed contrasts only (unweighted components, global and concept pooled) |
| `pooled_correction_rms`, `bounded_correction_rms`, `realization_residual_rms`, `clip_fraction`, `mean_bound_factor`, `pre_bound_*` | blocks that inject a contrastive correction. `bounded_correction_rms` is the bounded (and projected) correction tensor that is added to the baseline; it never exceeds the pre-bound correction for `correction_l1`, `correction_l2` and `none`. `pooled_correction_rms` is the realized displacement `out - B` in FP32 before the cast to the model dtype; it also contains the rounding of the addition and can therefore exceed the pre-bound correction where no bound is active (for example a correction far below the baseline's FP32 resolution). `realization_residual_rms` is the RMS of their difference. All exclude the rebalancing displacement |
| `native_attention_rms`, `rebalance_displacement_rms` | rebalanced rows whose native attention was measured (`partitioned`) |
| `text_mass_native`, `text_mass_adjusted` | (token, head) samples of partitioned blocks |
| `total_displacement_rms` | output minus native attention, over every guided row whose native attention is known: correction-only blocks (where it equals the correction) and measured rebalancing |

Each text-bearing reference that contributes then adds its own line,
`global_reference[...]` or `concept_reference[...]`, labelled with its
resolved operator and strength:

| Field | Meaning (population: this reference's contributions) |
|---|---|
| `contributions`, `mean_reference_tokens` | Blocks that evaluated the contrast; reference text tokens per contribution. |
| `p_mean`, `q_mean`, `mass_difference_mean`, `mass_difference_rms`, `positive_fraction`, `negative_fraction`, `zero_fraction` | Signed `p - q` over (token, head) samples of partitioned contributions. |
| `content_rms`, `competition_rms` | Unweighted components in the reference's basis (decomposed contributions). |
| `<other basis>_competition_rms`, `competition_<other basis>_cosine` | The competition direction the other basis would have used, for comparison only; it is never applied. A `continuous` reference reports both the `symmetric` and the `positive_anchored` direction. |
| `weighted_correction_rms(pre_projection,pre_bound)` | The reference's weighted contrast including strength and schedule weights, before the sum, projection and bound. |
| `extrapolated_coefficient(...)_range`, `outside_unit_interval_fraction` | `positive_anchored` basis with a non-zero competition weight: range of `p + c (p - q)`, the coefficient of `T - I` in `B` plus the weighted competition term, with `c` = strength x competition weight x block x sigma x stage, and the fraction of (token, head) samples outside `[0, 1]`, before projection and bound. A weighted content term `q (T - R)` is added separately. |
| `mixture_coefficients(...)`: `image_range`, `positive_range`, `reference_range`, `positive_outside_unit_interval_fraction` | `continuous` basis: ranges of the coefficients of `I`, `T` and `T_R` in `B` plus this reference's weighted correction (see [Content and competition](#content-and-competition)), with the content and competition coefficients including strength, block, sigma and stage weights, and the fraction of samples whose `T` coefficient is outside `[0, 1]`, before projection and bound. |

With both references active, `joint_references(pre_projection,pre_bound)`
reports their weighted RMS, `concept_to_global_rms_ratio` and
`weighted_cosine` over the rows where both contribute;
`undefined(zero_norm)` replaces a ratio or cosine whose denominator is 0.

`backend_key_bias` execution does not compute the native attention or the
text mass; the line then names these quantities as unmeasured, with
`unmeasured_fraction` (the share of guided elements affected), and reports no
estimate for them. Diagnostics accumulate on the device (no per-block host
synchronization), are transferred once per pass, add no attention
evaluations, and change no output.

### Resolution diagnostics

`resolution_diagnostics` measures, at every in-window evaluation and in every
block, the image-query partition statistics per head: sums of the image and
text log-sum-exps `L_I`, `L_T` and their squares, and the native and
effective (offset) text log-odds `L_T - L_I` and masses. For every text
reference stream it records `L_R`, its log-odds and masses and the
cancellation-free effective mass difference `p' - q'` (a reference partition
exists only where that reference's correction coefficient is above 0). Where
a block forms a correction, it records the baseline `B`, the pooled
correction before projection, after projection (before the bound) and after
the bound (`correction_bounded_rms`, the tensor added to `B`), the realized
displacement `out - B` (`correction_rms`, which includes the FP32 rounding
of the addition) and the RMS of their difference
(`displacement_residual_rms`), the bound activations and mean bound factor.
Bound monotonicity (`correction_bounded_rms <= correction_pre_bound_rms` for
`correction_l1`, `correction_l2` and `none`) holds for the bounded
correction, not for the realized displacement. Records carry a format
version; the analysis rejects records of another version (re-measure). For a competition-only
positive-anchored reference it also reports, before projection and bound,
the competition term `c (p' - q')` and the complete mixture coefficient
`p' + c (p' - q')` of `T - I`.
It also keeps a per-block histogram of the native log-odds (64 bins on
[-24, 8], edge bins clamp) and a 4 x 4 grid of normalized query positions per
block (log-odds, `L_T`, `L_I`, summed over heads). Log-sum-exps, log-odds and
probabilities are separate fields; their means are not interchangeable.
`lme = L - log(N)` separates the cardinality term from the score
distribution. A record describes one sigma: a batch whose rows have
different sigmas is rejected.

Each record also lists the route of every measured block, compared with the
same evaluation with resolution diagnostics off (`unmeasured_execution`):
`operator` (the block runs the same partitioned path anyway),
`measurement_only` (no operator; the block would run its native kernel), or
`rerouted_operator` (the block has an operator, but the unmeasured
evaluation would execute it through its backend: `execution = auto` with no
other consumer of partition statistics). `rerouted_blocks` lists every block
that is not `operator`.

After each pass one line per evaluation reports role, sigma, grid, token
counts, applied offset, execution with and without the measurement and the
number of rerouted blocks,
mean `L_I`, `lme_image`, `L_T`, `lme_text`, mean and histogram quantiles
(0.5-nat bins) of the log-odds, mean native and effective masses, the
per-block range of mean log-odds and the spread over heads, each reference's
values and effective coefficient, and the baseline and correction RMS values
and bound activation. With `resolution_diagnostics_path` the full records are
saved with `torch.save`, one file per pass under a unique name (timestamp
and random id), written to a temporary name and renamed into place.

**Output parity.** Measurement needs partition statistics. An `operator`
block is measured without changing its output (bitwise). A rerouted block
computes partition recombinations instead of its backend's kernel (with
`partitioned_int8`, an INT8 image partition), so its output, and the input
of every later block, can differ slightly. Diagnostics are therefore
output-neutral only when `rerouted_blocks` is empty; keep them off for
image-quality comparisons unless that holds for the exact configuration.

Cost: reductions accumulate in FP64, chunk by chunk; the histogram and
position grid use no global floating-point atomics; no host read is issued
per block (not profiled on a GPU). The evaluation's
sigmas are read once per evaluation and every record is transferred to the
host in one copy after the pass. The reductions touch every (image token,
head) of every measured block: their cost at high resolutions is not
negligible and has not been measured on a GPU. `partitioned_int8` measures
with the INT8 image log-sum-exp (approximate, within its qualification
bound). Not available with `backend` or `backend_key_bias` execution.

`Krea 2 ASAG Resolution Probe (research)` runs one measured model evaluation
per (grid scale, sigma, noise seed) of a completed source latent with the
connected model and conditioning, in one of two modes:

- `native_attention` (default): every ASAG operator neutral (strength and
  concept strength 0, gain 1, no text residual, no compensation, fast path
  off), whatever the connected settings; measures native text/image
  competition. No reference stream exists in this mode.
- `production_asag`: the connected operator as configured, at stage
  multiplier 1 over the full sigma range; measures its reference streams and
  the correction it delivers. Each measurement is its own one-evaluation
  pass over the window [0, 1]: a `pass`-domain ramp is at its start
  multiplier at every probed sigma, and a `window`-domain ramp at `u = sigma`
  rather than at its position in the configured window. The probe therefore
  measures the operator at those multipliers (recorded per evaluation and
  stated in the analysis as `ramp_semantics`), not the late evaluations of a
  multi-step production pass or a role's own window.

`native_attention` also makes every ramp neutral.

The analysis groups records by provenance (experiment, mode, operator, role,
route, text and reference streams, batch, reference tokens, source size) and
fits,
within each group, the slopes against `log(N)` per block, head and sigma:
`beta = -slope` of the log-odds (quantiles over `beta`), the `L_I`, `lme`,
`L_T` slopes, a per-position `beta` grid (empty cells excluded), and, where
present, the reference log-odds and mass-difference slopes and the slope of
`log` correction RMS. Its analysis is returned as JSON and, with
`output_path`, saved with the records under unique names. Use
`resolution_reference = fixed_tokens` for compensation inside the probe.

Every probe invocation (and every sampler pass) has its own `experiment_id`,
and records of different experiments are never pooled into one fit: prompts,
references, checkpoints, LoRAs and source latents can differ without changing
any other recorded field. Probe records also carry SHA-256 fingerprints of
the positive conditioning, the reference conditioning and the source latent
for auditing; checkpoint and LoRA weights are not fingerprinted. Pooling
records across experiments (for example to calibrate `beta` from several
prompts) is not supported by the analysis.

## Compatibility

- Shares the NAG runtime: the same stage and window logic, ModeExplorer
  guidance contract and Spectrum regime contract. ModeExplorer and Spectrum
  need no changes beyond the versions that support NAG.
- Requires `cfg` 1.0. Attention patches that NAG rejects are rejected the
  same way.
- With `Sol-Krea2`: backend execution, one text reference
  (`zero_conditioning` or `provided_conditioning`), no concept guidance, no
  rebalancing or decomposition. `image_only` (the default preset's reference)
  is rejected.
- Only verified spark-attn mode is qualified from Model Sparse Attention;
  other sparse modes and multi-GPU work splitting are rejected (see [Execution](#execution-and-backends)).
- Batches are guided per row with one sigma weight; references are broadcast
  to the batch.

## Troubleshooting

- *"nag_enabled and an enabled asag input are mutually exclusive"*: turn
  `nag_enabled` off on the sampler.
- *"provided_conditioning needs the reference_conditioning input"* /
  *"concept_strength > 0 needs the concept_conditioning input"*: connect the
  encoded prompt.
- *"text_attention_gain != 1 needs execution=partitioned, backend_key_bias or
  auto"*: rebalancing was combined with `execution = backend`.
- *"content_strength/competition_strength other than 1 ..."*: an enabled
  `image_only` global contrast has no reference text to decompose. Use a
  text reference, a concept contrast with `concept_decomposition = inherit`,
  or `strength` 0 (the global weights are then dormant). With a text
  reference, the decomposition also needs partition statistics.
- *"concept content/competition weights other than 1 need partition
  statistics"*: an independent (or inherited) decomposed concept contrast
  was combined with `execution = backend` or `backend_key_bias`.
- *"... exceeds the supported effective strength"* / *"log-odds offset"*: a
  composed coefficient of the named block is too large; lower the strength,
  block multiplier or `refinement_strength_scale`.
- *"cannot verify Model Sparse Attention"*: select the dense fallback first,
  then one spark-attn patch; other sparse modes and stacked overrides remain unsupported.
- *"partitioned execution is unavailable on ..."*: no fused log-sum-exp
  kernel passed the self-check for that device and dtype; use
  `execution = backend` and `text_attention_gain = 1`.
- *"execution=partitioned_int8 is unavailable on ..."*: the reasons name the
  missing piece: a Comfy Kitchen build without `int8_attention(...,
  return_lse=True)`, no CUDA device, FP32 activations, or a failed quantized
  qualification probe. Use `execution = partitioned` for exact partitions.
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
  to baseline attention, before the bound, optionally with separate weights
  for the expansive and contractive sides, and has no momentum.
- The content/competition decomposition is an exact algebraic identity of the
  partitioned joint attention; it is not taken from a published method.
- The image-only reference is a Krea 2-specific construction: with text
  positions sharing one attention over [text | image], removing the text keys
  gives the exact reference whose contrast is the text contribution `p (T - I)`.

## What is and is not verified

Verified on CPU with the real ComfyUI Krea 2 model code and a small randomly
initialized model:

- Per-role overrides: inheritance from the shared settings only, last-node
  precedence per role, explicit zero versus inherit, role-local reference and
  execution validation, configuration immutability, a planner role that
  rebalances while refinement roles keep the shared configuration object,
  and the legacy positional override call (window only). Ramps: exact
  identity at (1, 1), endpoint multipliers at the first and last evaluated
  knot of each pass, window-domain equivalence with the sigma schedule,
  composed-offset checks, mixed-sigma rows with different multipliers
  rejected in both domains for every ramped operator, dormant ramps neutral
  (Spectrum forecasts, regimes and output equal to the run without them),
  effective-zero evaluations reported as such. Delivered global/concept
  attribution reconstructs the bounded correction for every bounded
  normalization and projection, with its FP32 residual reported.
- Through the Scale-Locked sampler: planner evaluations after the
  composition-lock release leave the trajectory refinement bitwise unchanged
  (different completed planners, identical final outputs); the
  completed-planner first-stage source propagates them, its blend 0 is
  bitwise the trajectory source, and its independent noise is deterministic.
  The first stage's noise tensor is the trajectory's with the coupled source
  and a different, single fresh draw with the independent source; later
  stages' noise follows it with `restart_noise = coupled` and is bitwise
  independent of the source with `restart_noise = independent`.
  None of this measures image quality
  ([research record](research/krea2-asag-semantic-stage-policy-2026-12-08.md)).
- Every operator against a dense block-by-block reference implementation
  (maximum absolute error below 1e-5 in FP32), including the decomposition,
  one-sided projection and key-bias rebalancing.
- Route-aware layouts with stand-in backends: a square-only backend that
  rejects unequal lengths (unguided-before-guided blocks, reference
  continuation, unequal reference lengths, partitioned text rows), an
  order-sensitive backend (no image-first contexts) and an additive key bias.
- Rejection before sampling of BlockSparseAttention (both orders, both token
  thresholds, also when applied after the native Apply node), Sol-Krea2
  restrictions, ModeExplorer's Sol order check, and route resolution of the
  Comfy Kitchen INT8 model attention selector.
- LSE kernel qualification against non-finite, mis-shaped and wrongly
  scaled kernels; invocation-local witnesses, including a run nested inside an
  auxiliary scope.
- Runtime ranges of every scalar setting (linked inputs included); a zero
  baseline at the largest `correction_limit` stays finite.
- Partition requirements from active consumers only (dormant decomposition,
  residual-only stages), per reference.
- Both competition bases and the independent concept operator against an
  explicit FP64 softmax oracle (random, equal, nearly equal, positive and
  negative mass differences, large logits, unequal reference lengths), and
  through the real transformer against a dense FP64 block-by-block reference.
  Anchored competition is invariant to the reference value output with `p`,
  `q`, `T` and `I` fixed; symmetric competition is not. The symmetric basis
  and the default reference-operator fields are bitwise identical to the
  previous release, through the sampler and the native Apply node.
- The continuous basis against the same FP64 oracle at the endpoints and
  interior anchors (0.625, 0.75, 0.875 and random) for neutral, zero,
  content-only, competition-only and mixed weights, with a text-attention
  gain other than 1, and through the dense FP64 transformer reference
  (global, inherited and independent concept, mixed operators, projection,
  every normalization, Scale-Locked sampler and native Apply). Its endpoints
  are bitwise the existing bases. The two-stream anchored-plus-symmetric
  configuration and the one-stream continuous configuration agree within
  FP32 rounding after projection and bound (L1 and L2 with clipping,
  `legacy_nag`, none, block weights, sigma schedule; also with both on
  `partitioned_int8` with exact and INT8-like stand-ins), with half the
  reference propagations and 5 instead of 8 partition calls per guided block.
- `anchored_fast_path`: the value-free CPU kernel and the Triton kernel (in
  the Triton interpreter) against FP64 (FP16, BF16, FP32; token-major views,
  tile tails, grouped heads, large logits), qualification rejecting broken
  kernels, `q`, `p - q` and the correction against the full-output path and
  FP64 within the `|e|/4` bound, per-reference eligibility and validation;
  pair qualification with the full-output kernel (a common 0.05-nat offset
  that passes the full-output kernel's own check is rejected), the CPU kernel
  under BF16 autocast, and 64-bit offsets past element 2^31 in the Triton
  kernel.
  Through the transformer, `arithmetic_only` is bitwise `off` and `auto`
  bitwise `lse_only`; `lse_only` differs from `off` by at most 3.8e-6 at
  output scale about 8 (at most 2.9e-6 on `partitioned_int8` stand-ins;
  the values vary by about 1e-6 between CPU hosts), with mixed anchored and
  symmetric references, `legacy_nag`, projection and gain. An
  ineligible operator under `auto` is bitwise `off`.
- Diagnostic populations, and unmeasured key-bias quantities.
- Native Apply: patches added through `ModelPatcher` methods after Apply
  (attention patch, input patch, replaced input patch, a second installation)
  are rejected before the first model evaluation.
- Partition recombination and rebalancing against dense attention with a
  logit bias; image-only contrast equals `p (T - I)`.
- `legacy_nag` preset bitwise equal to the NAG path (also at node level and
  with diagnostics on); backend and partitioned execution agree.
- Block, sigma and stage scheduling, FP32 window boundaries, batch
  independence, interruption cleanup, repeatability, the native apply node,
  and Spectrum forecasting with constant and ramped schedules.
- Resolution compensation: exactly the shared text-key offset (bitwise equal
  to the matching `text_attention_gain`, alone and with a positive-anchored
  reference); the duplication control (restored attention and anchored
  operator) and non-monotone competition in exact arithmetic; an equal-token
  evaluation is bitwise native without resolving a kernel; composed offsets
  bounded per block; the planner reference leaves the planner bitwise
  unchanged through the sampler.
- Stage overrides select their role and window; only -1 inherits; the
  first-handoff experiment's guided first prediction is guided under a role
  override that excludes the released sigma (unguided before this fix).
- Resolution diagnostics: record statistics against direct computation (two
  reference streams, chunking, position grid, histogram paths); correction
  statistics leave `apply_correction` bitwise unchanged and equal the pass
  diagnostics; bounded correction never above the pre-bound correction and
  the realized displacement within FP32 rounding of it (near-zero,
  cancelling and clipped corrections; attribution residual reported); bitwise output parity where every block runs its operator
  (including `arithmetic_only`); measurement-only and mixed-route runs within
  6e-6 of native and listed as such; mixed-sigma batches rejected; one record
  per guided evaluation, saved under unique names.
- Resolution probe: both measurement modes through the real model; `beta`
  quantiles of heterogeneous exponents; provenance separation; empty cells
  excluded.

`partitioned_int8` (CPU, stand-in kernels): it is resolved only when
requested. Its image-key kernel receives only image-over-image problems. An
exact stand-in reproduces `partitioned` bitwise. An INT8-like stand-in
(per-row INT8 Q/K/V, 8-bit probabilities) stays within 0.2% of the output
scale on the native transformer. A missing kernel is an error. The quantized
qualification accepts exact and INT8-like kernels, and rejects:
- base-2 or anchor-shifted LSE;
- wrong shapes;
- non-finite values;
- inaccurate outputs;
- biased partitions.

The sign and ratio bounds above are checked numerically.

Not verified: image quality on real Krea 2 checkpoints; any GPU execution;
and the performance or memory use of the partitioned, `partitioned_int8` and
key-bias paths relative to the selected backends. In particular, these tests
do not run:
- the CUDA flash and memory-efficient kernels, which are guarded by the
  one-time FP64 self-check;
- Comfy Kitchen INT8 key-bias execution and its prepared-mask path;
- Comfy Kitchen INT8 attention with `return_lse`;
- the Triton LSE-only kernel on CUDA, and its time and memory effect;
- the GPU cost of resolution diagnostics, and any effect of resolution
  compensation on real images.



## CUDA timeline profiling

Set the process environment variable `SLRD_NVTX=final` before launching
ComfyUI to annotate final-role predictions and partitioned ASAG attention.
Use `SLRD_NVTX=all` for every role or unset it for normal execution.
Other individual resolved roles (for example `planner`, `intermediate`)
can be selected by name. CPU execution is not annotated.

The NVTX ranges identify model predictions, attention blocks, image-key
backends, positive and reference text work, token-key attention, selective
recombination, correction construction/bounding and output writes. They
are host ranges, not synchronized GPU timings; use CUDA kernel launch
correlation in the profiler to measure device work. The annotations neither
change operator math nor synchronize CUDA. Keep production timing runs
separate from instrumented captures.

### Optional fused execution and matched qualification

The process setting `SLRD_ASAG_FUSION` defaults to `off`. Set it before
starting ComfyUI. No node inputs, saved schedules or operator defaults change.

* `bound` uses one Triton program per token to scale and inject contiguous
  FP32 corrections after projection, including the two separate applications
  of independent budgets. It supports L1 and L2, widths 16 through 8192
  and limits 0.01 through 10. Zero corrections preserve the base.
* `full` also fuses one shared positive-anchored competition term, including
  continuous anchor 1 resolved to that operator. It requires identity projection,
  a shared direction, no diagnostics or measurement record and either native
  text or one or two executed selective partitions. The existing routing
  decision selects subtraction or log-space recombination. Both coupled and
  preserve-text-mass policies work with the existing overlap resolution,
  equal-gain unions and complement handling. The first launch computes the
  small per-head weights and stable signed mass difference. The second mixes
  values, constructs the baseline and correction, bounds across all heads
  and writes directly into the image slice. It applies the resolved competition
  and reference coefficients in order. Reference text rows always propagate.
* Other combinations keep the general arithmetic, with the standalone bound
  where eligible. Legacy NAG, measurement slots and diagnostic reductions
  use the reference bound. Execution requires inference on NVIDIA SM80 or
  newer and compatible Triton (3.6 or newer). Unsupported layouts, missing
  Triton, deterministic algorithms and capture exclude the fused launch.
  Compiler failures reported by Triton warn and fall back. CUDA execution
  errors propagate. The existing Spark graph exclusion still applies.

The scaled bound extracts exponents including subnormals, uses the joint
ordinary-range test and scales by two exact powers of two. Reduction trees,
transcendental functions and final dtype rounding can cause differences.
Use these options only after testing the installed build. The fused unit
is one existing query span. The partition budget and its rounding remain
unchanged. At most five FP32 scalars per head per query are live in the
statistics buffer, separate from the attention outputs. A dispatch miss
reuses those outputs at the original eager chunk size.

For operator qualification, run from the extension directory in the same
Python environment as ComfyUI. The first command requires pytest and
selects native GPU execution of the kernel tests. The benchmark accepts
a trusted post-RoPE fixture via `--fixture` (see `--help`). Use the workflow's
actual dtype and keep ratio. The default groups model two execution partitions.

```bash
(cd tests && TRITON_INTERPRET=0 SLRD_ASAG_FUSION=off python -m pytest -q --rootdir=. --confcutdir=. test_krea2_asag_fusion.py)
CK_SPARK_EIGH=torch SLRD_ASAG_FUSION=off python tools/benchmark_spark_asag.py --compare-fusion --dtype float16
CK_SPARK_EIGH=batched SLRD_ASAG_FUSION=off python tools/benchmark_spark_asag.py --dtype float16
```

The benchmark reports first invocation separately, then warmed wall,
submission and CUDA-event samples, allocation deltas and reserved peaks.
Submission includes any internal synchronization. The correction comparison
holds full-length dense image and exact text partitions fixed. The image
comparison includes grouping and uses sampled FP64 rows. Reserved peaks
include allocator history. Compare each size in a fresh process for
independent peaks. Check the packed-solver counts and the Kitchen routing
comparison before drawing conclusions about the sparse crossover.

For same-seed whole-workflow comparisons, export
`SLRD_BENCH_REEXECUTE=1` before launch. This registers an always-changing
cache fingerprint on Krea2TurboFlowAlignedRegenerate only. Remove it and
restart after timing. Disable NVTX and tracing. Use the same frozen expanded
prompt, reference conditioning, weights, noise, seed, sampler, steps,
resolution ladder, dense exceptions and keep ratio throughout. Restart
between arms with these process settings.

| Arm | CK_SPARK_EIGH | SLRD_ASAG_FUSION |
| --- | --- | --- |
| A | torch | off |
| B | batched | off |
| C | torch | full |
| D | batched | full |

Record the first run separately. Discard two warmups and compare at least
five executions per arm by median and spread. Verify fresh sampling logs,
`spark_partition_calls`, `spark_batched_solves`, `spark_basis_fallbacks`,
`quantized_partition_calls`, `reference_propagations`, `token_kernel_calls`,
`fused_spans` and `fused_queries`. Fusion eligibility is per operator and
block. A fallback is not evidence of candidate performance. With fusion
requested, INFO messages identify operator, backend and span eligibility
misses and standalone bound dispatch. Tensor-layout messages use metadata
only; they do not inspect device values or synchronize CUDA.
Use ordinary execution for end-to-end generation latency. Separately enable
`stage_profiling` for synchronized planner, intermediate and final timings
and allocated peaks. Compare sampling sums, elapsed generation, and energy
integrated over equal workload boundaries when available. Keep the two
timing regimes separate. Retain the output latent and lossless image for
each arm. Check replay variability within A before comparing latent deltas,
composition, identity, anatomy, texture and prompt attributes across arms.
Keep the existing threshold, dense blocks and reference-LSE policy until
measured throughput, numerical agreement and real images support a change.

When the v1 Kitchen counters report that a requested batched basis fell
back to the PyTorch eigensolver, the block still returns Spark attention
and the realized route is still `spark`: both solvers return a basis of
the same top invariant subspace, and the grouping, budget and exact
attention over retained keys are unchanged. The counters are provenance
for benchmark arms; a nonzero `spark_basis_fallbacks` means the arm did not
measure the batched solver.

## Matched intermediate Spark qualification

Keep a qualified batched solver and full fusion enabled in both arms. Set
`CK_SPARK_EIGH=batched`, `SLRD_ASAG_FUSION=full` and
`SLRD_BENCH_REEXECUTE=1` before starting ComfyUI. Change only the Spark
selector's `min_tokens` between arms. It compares the unpadded image length.
The sigma window and dense exceptions still apply.

For a 28-block model with dense blocks 0, 1 and 27, the following counts
assume 12, 4 and 2 native predictions respectively, all eligible by sigma,
and one active reference. Each pair is grouped Spark / dense INT8.

| Image tokens | Minimum 32768 | Minimum 16384 | Fused spans and reference propagations per arm |
| --- | --- | --- | --- |
| 7776 | 0 / 336 | 0 / 336 | 336 each |
| 23940 | 0 / 112 | 100 / 12 | 112 each |
| 73926 | 50 / 6 | 50 / 6 | 56 each |

Use realized native predictions to interpret the counts. Forecasts skip
block execution. Require one batched solve per Spark call and zero basis
fallbacks for this timing comparison. Keep the keep ratio fixed. A 5% budget
selects 19 of 375 tiles at 23940 and 58 of 1156 at 73926 before forced
diagonal coverage. Tail representatives and a partially filled last tile
make realized exact coverage vary. Compare warmed same-seed repeats in
alternating order. Use the stage log and a separate `stage_profiling` run
for synchronized times and process-wide peak allocated and reserved GiB.
Check intermediate reconstruction and final image quality against repeat
variation in the dense control before lowering a production threshold.

The benchmark fingerprint is a JSON string. Each new server submission
drops the benchmark sampler's previous `is_changed` memo on a copy if a
history prompt includes it. Direct executor callers must provide a fresh
prompt without that memo. Unset only `SLRD_BENCH_REEXECUTE` and restart
for ordinary caching with the optimized solver and guidance still enabled.

### Isolating attention costs

Run from the extension directory. Substitute the configured keep fraction.
Start at the intermediate length. Only bracket a crossover where the result
would change routing. For example, these commands measure a synthetic
refinement layout and a separate reference comparison.

```bash
CK_SPARK_EIGH=batched SLRD_ASAG_FUSION=off python tools/benchmark_spark_asag.py --tokens 23940 --keep .05 --routes --repeats 7 > intermediate.jsonl
CK_SPARK_EIGH=batched SLRD_ASAG_FUSION=off python tools/benchmark_spark_asag.py --tokens 23940 73926 --keep .05 --compare-reference > reference.jsonl
```

For a planner with a single union, supply its active rows and effective
gain with `--groups` and its own `--strength`. Synthetic runs use random
queries and expanded GQA keys and values. They can identify timing cliffs.
Use real activations to assess approximation. A single optional capture
requires full fusion eligibility, a single global reference, continuous
unit-anchor competition with strength one, a unit correction L2 limit and
the preserve-text-mass selective rewrite. Set this before a separate launch.

```bash
export SLRD_SPARK_FIXTURE="intermediate:2:$HOME/krea-intermediate-b2.pt"
```

The first qualifying call writes private prompt-derived tensors to a new
file and synchronizes the device. Existing files are skipped. Keep the
file local. Unset the variable and restart before measuring generation.
Use a trusted local fixture with the matching Kitchen build.

```bash
CK_SPARK_EIGH=batched SLRD_ASAG_FUSION=off python tools/benchmark_spark_asag.py --fixture "$HOME/krea-intermediate-b2.pt" --keep .05 --routes --compare-reference > block.jsonl
```

The captured scale, effective gains, text and reference lengths and strength
override synthetic defaults. Both image arms include preparation and LSE.
`batched_qualified` requires v1 counters for the first call, both warmups
and every measured call. Check `matches_timed_sample` before interpreting
the untimed routing replay. FP64 image attention uses sampled original
queries across all keys. The guided comparison shares exact text providers.
`--compare-reference` times full and qualified LSE-only reference calls
alone and with the fused writer over fixed dense image and token partitions.
It measures coefficient and output differences. Reference text rows still
propagate. A missing provider reports its rejection reasons. The first call
of each arm may reuse earlier provider qualification and compilation.
Allocator peaks include history, and unavailable allocation counters are null.

A fixture qualifies one block of one evaluation. To measure every Spark
block of a real generation, set a shadow record path before a separate
launch.

```bash
export SLRD_SPARK_SHADOW="$HOME/krea-spark-shadow.jsonl"
```

Each block that realizes Spark also runs the image-key kernel the same block
uses without Spark, on the same tensors, and appends one line: stage role,
image tokens, evaluation, block, Spark minus dense LSE quantiles over all
rows and heads, `mass_bound_p99` (a quarter of the p99 absolute LSE error,
which bounds the change of either ASAG text mass for those rows) and the
image output relative RMS. The image keeps the Spark result. The extra
dense call synchronizes and holds one more image output, so unset the
variable and restart before measuring time or memory. Summarize per stage
and block; `outlier_blocks` lists blocks whose median error is at least
three times the stage median.

```bash
python krea2_spark_shadow.py "$HOME/krea-spark-shadow.jsonl"
```

Compare a stage newly admitted by a lower `min_tokens` with a stage that
already uses Spark at the same keep fraction. The newly admitted stage
should show no larger LSE error or output error, and no outlier block.

The eager correction step divides a 2²⁴-element budget by four full-width
vectors per token. For batch one and 48 heads of width 128 this gives 682
queries, about 16 MiB per full-width FP32 temporary. Multiple temporaries
can coexist. The partition budget separately counts output and LSE bytes
and rounds down to eager steps with a one-step minimum. Full fusion uses
the resulting span directly. A projection miss logs round-trip retention
values because any enabled non-unit retention changes the operator.

Every ASAG float widget declares a `round` grid, so the frontend snaps
stepped and dragged values to exact decimals. Values saved before the grid
existed, or set through the API, are used exactly as stored: a retention of
`0.9999999999999999` is not an identity projection and disables full fusion.
Re-enter the value in the widget, or disable the projection when every
retention is meant to be 1, to restore the identity route.

For a separate trace, enable `SLRD_NVTX=all` and `CK_SPARK_NVTX=1`.
A compatible model overlay can add `COMFY_KREA2_NVTX=1`. Summarize a
warm Nsight Systems SQLite export with the following command.

```bash
python tools/summarize_krea2_trace.py capture.sqlite > krea2-summary.json
```

With a native Krea 2 forward range available, `native_forward_markers` reports
how many such entries occurred inside each sampler prediction. A prediction
can contain zero native entries when served by a forecast, or multiple
entries when the guider evaluates several branches. Missing instrumentation
produces no marker summary for that stage.

Compare process and launch correlations, kernel counts, host synchronization
and summed GPU durations for each stage. Overlap and launch gaps require
separate elapsed-time measurements. Share only the summary for attribution.



### Correction execution policy

The optional ASAG Settings `fusion_policy` selects the correction implementation independently of the attention partition route (`execution`).

| Policy | Requested implementation |
| --- | --- |
| `inherit` (default) | Startup default from `SLRD_ASAG_FUSION` (`bound` or `full`); eager when unset. |
| `eager` | Eager correction arithmetic only. |
| `bound` | Fused correction bound when supported, otherwise eager. |
| `full` | Full correction fusion when supported, otherwise fused bound or eager. |
| `auto` | The currently qualified full/bound/eager dispatch cascade. |

The choice belongs to the immutable ASAG settings and also applies to an independently bounded token correction. Explicit choices override the startup default without altering any process-global setting. Existing saved/API workflows that omit the optional field retain their startup-default behavior. The selection never changes the attention kernel, correction coefficients, projection, or reference propagation. Backend, operand, diagnostics, gradient, and capture guards remain in force; selecting a fused implementation does not guarantee that it will execute. Pass provenance includes the requested policy and the resolved fusion request; the fused-span counter records realized full-fusion dispatch. For reproducible comparisons, choose an explicit policy and check the realized execution.
