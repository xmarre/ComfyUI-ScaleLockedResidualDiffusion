# ASAG research record — positive-anchored competition and independent reference operators (2026-12-07)

**Implementation:** PR #26 (stacked on #25). See the [ASAG operator documentation](../krea2-asag.md#content-and-competition) and the earlier record on [competition-only guidance](krea2-asag-competition-guidance-2026-12-06.md). This record distinguishes the verified operator mathematics and CPU integration from qualitative real-checkpoint generation observations and open research questions. The positive-anchored and hybrid operators have encouraging empirical results, but no controlled image-quality qualification. The current experimental production control and follow-up priorities are in section 11.

## 1. Motivation

The production ASAG configuration this record starts from:
- `preset=advanced`, `strength=1.0`;
- `normalization=correction_l2`, `correction_limit=1.0`;
- `text_attention_gain=1.0`;
- `execution=partitioned_int8`;
- neutral projection retentions;
- `content_strength=0`, `competition_strength=1`;
- constant guidance over sigma 1.0–0.5, all blocks, all diffusion stages;
- CFG 1.0, legacy NAG off.

It uses the symmetric competition term only.

Qualitative observations from widescreen Krea 2 generations used `reference_mode=provided_conditioning`, global strength 1.0, concept strength 0, content 0 and competition 1. In the tested cases:

| Reference prompt | Reported outcome |
|---|---|
| "Warm yellow color grading, orange lighting, cinematic color filter." | Suppressed the duplicated-subject compositions seen otherwise. This was the preferred result. |
| "Artificial studio lighting, airbrushed skin, staged photography." | Suppressed them too; visually similar to the first. |
| "Multiple people, repeated subjects, symmetrical composition." | Duplicated subjects. |
| "Conventional commercial photography, idealized proportions, standardized poses." | Duplicated subjects. |

Other observations:
- Zero-conditioned competition guidance at strength 1.0, combined with an extra concept-conditioned competition correction, also gave unwanted duplication and yellow lighting.
- A concept-only configuration (global strength 0, concept strength 1) gave the same image as the provided-reference-only configuration with the same conditioning. Section 6 states the exact equivalence behind this.

Later operator-reported observations, made with the symmetric basis before positive-anchored testing:
- Provided appearance references at higher strength gave cleaner backgrounds and less widescreen subject duplication.
- Skin texture varied between runs.
- The preferred reference is now an extended appearance prompt (section 8), used at strength 2.0.

These reports have no per-seed record. They do not establish a strength recommendation.

**Limits of these observations.** They are operator-reported and come from a few prompts and seeds. There is no blinded comparison and no archive or success rate. Reference prompts differ in length and attention mass as well as in meaning (section 8).

They motivate the following hypotheses. None is established:

1. The symmetric competition term injects the reference's value features. That could let unwanted structural concepts ("multiple people") act on the image.
2. Appearance-oriented references may regulate aesthetic priors and interfere less with spatial organization.
3. Separating reference-controlled attention competition from reference value injection may make the operator more robust to the choice of reference.
4. A separately weighted content correction could add targeted semantic steering without stacking a second competition correction.

These initial observations do not establish that the new operator reduces subject duplication relative to unguided Krea 2. See section 11 for subsequent hybrid experiments and their limitations.

## 2. Exact decomposition

At one image query and head, with the image-key partition shared by both contexts:
- `I`: output over the image keys only;
- `T`, `R`: outputs over the positive and the reference text keys only;
- `p`, `q`: the joint text softmax masses of the positive and reference contexts (after the optional exact odds rebalancing).

```
B   = I + p (T - I)          (positive joint attention)
B_R = I + q (R - I)          (reference joint attention)
B - B_R = p (T - I) - q (R - I)
```

**Symmetric basis** (the released operator). Insert `±(p+q)/2 · T` and `±(p+q)/2 · R`:

```
content     = m (T - R),                 m = (p + q) / 2
competition = (p - q) ((T + R) / 2 - I)
```

**Positive-anchored basis.** Add and subtract `q (T - I)`:

```
B - B_R = q (T - I) - q (R - I) + (p - q)(T - I)
        = q (T - R)               + (p - q)(T - I)
content     = q (T - R)
competition = (p - q)(T - I)
```

Both bases sum exactly to `B - B_R`. With neutral weights (1, 1) ASAG evaluates the undecomposed contrast, so the basis then has no effect. The two competition terms differ by

```
competition_anchored - competition_symmetric = (p - q)(T - R) / 2
```

and the content terms by the opposite amount. Each basis moves part of the reference/positive value difference between its two terms.

**Effective coefficient.** For anchored competition-only guidance, at one attention call with no projection and no active clipping:

```
B + s (p - q)(T - I) = I + (p + s (p - q))(T - I)
```

Here `s` is the effective competition coefficient: strength × competition weight × block × sigma × stage multipliers. The guided output is a mixture along the positive prompt's own text direction `T - I`, with an extrapolated coefficient `a = p + s (p - q)`. The coefficient is not clamped. For `q > p` it falls below `p`, and it can leave `[0, 1]`. The projection and the bound then act on the correction `s (p - q)(T - I)`, exactly as for every other contrast.

The symmetric operator has no such single-direction form. Its competition-only result is `B + s (p - q)((T + R)/2 - I)`.

## 3. Negative content guidance versus signed competition guidance

- **Content guidance** moves along `T - R`, away from the reference's value output (weighted by `m` or `q`). This is the "negative prompt" reading: increasing it pushes the image away from what the reference text contributes.
- **Symmetric competition guidance** moves along `(T + R)/2 - I`, weighted by the signed `p - q`. Where `p > q` (the positive prompt draws more attention to text than the reference does), the correction adds `(p - q)/2 · R`. That is a positive contribution of the reference's value features. A competition-only reference is therefore not a negative prompt. Its text partly enters the image with a positive sign, gated by the mass difference. Where `p < q` the sign reverses throughout.
- **Positive-anchored competition** moves along `T - I` only. The reference sets the sign and size of the gate `p - q`, but its value output `R` is not in the direction.

The symmetric basis can therefore inject reference features such as "multiple people" wherever `p > q`. Hypothesis 1 above is the claim that this matters in practice. It is consistent with the mathematics but not established.

## 4. What anchoring removes, and what remains

With `p`, `q`, `T` and `I` fixed, the anchored competition term does not depend on `R`. The unit tests check this: replacing `R` leaves the result bitwise unchanged, and passing no reference value output at all gives the same result. Under the same intervention the symmetric term changes.

The reference still acts through other paths:
- **Keys and the gate.** `q` depends on the reference text keys, and on the shared image keys through the image partition. The sign, magnitude and spatial and per-head pattern of `p - q` are all reference-dependent.
- **Text-stream evolution.** The reference text stream passes through every block and reads the shared image state. Its keys at block N depend on earlier blocks.
- **Trajectory.** Every correction changes later states, so the reference influences everything downstream.
- **Bound and projection.** These act on the summed correction, whose norm depends on `p - q`.
- **Anchored content.** Its term `q (T - R)` still contains `R` when content is weighted.

Anchoring removes the direct value injection of the competition term. It does not make the result independent of the reference.

## 5. Independent concept operator

Before this change the concept contrast always used the global decomposition (basis and weights). It now has its own operator:
- `concept_decomposition = inherit` (default) keeps the earlier behavior.
- `independent` takes the basis and weights from `concept_competition_basis`, `concept_content_strength` and `concept_competition_strength`.

The order of operations is unchanged:
1. Each active reference contributes its own weighted contrast.
2. Strengths and schedule weights are applied.
3. The contributions are summed.
4. The projection is applied, then the bound, once.
5. The result is injected into the baseline.

No reference is normalized on its own. Coefficient bounds are validated per block with each reference's own weights.

The configuration of interest for hypothesis 4: anchored competition against a zero or provided reference, plus a content-only concept correction (`concept_content_strength = 1`, `concept_competition_strength = 0`). In the observed failure, a second competition correction was stacked on the first; this configuration adds a content correction instead.

## 6. Compatibility

- **Widgets.** The new widgets come after the two optional conditioning sockets. The 28 existing widget slots are unchanged, so saved and API workflows load with the defaults (`symmetric`, `inherit`, concept weights 1).
- **Defaults reproduce the earlier behavior.**
  - In unit tests, a frozen copy of the earlier decomposition is bitwise equal to the symmetric basis, diagnostics included.
  - At runtime, the 0d4c25e implementation and the new code gave bitwise-identical outputs through the Scale-Locked sampler on all stages, for ten symmetric and inherit configurations:
    - zero reference: content 0, content 1, and mixed weights with L2 and diagnostics;
    - provided reference with an inherited concept;
    - `image_only` with a decomposed concept and one-sided projection;
    - decomposition with odds rebalancing;
    - neutral weights on backend execution;
    - the `direct_semantic`, `legacy_nag` and `matched_prompt` presets.
  - The native Apply node was also bitwise identical.
  - The earlier diagnostics line is an exact prefix of the new one.
- **Presets.** Presets other than `advanced` and `matched_prompt` fix the new fields to their defaults. `matched_prompt` takes the global basis from the widgets.
- **Concept-only equivalence.** A provided global reference alone and the same conditioning as a concept reference alone give bitwise-identical outputs for equal strength and operator. The smoke test checks this for three operators. This is the exact counterpart of the reported concept-only observation.
- **Execution.** Unchanged:
  - `backend` and `backend_key_bias` reject any active decomposition, global or concept.
  - Sol-Krea2 rejects concept guidance and partitioned execution.
  - Neutral weights in a non-default basis remain valid on every execution.

## 7. Execution and performance

- **Partitions.** One quadratic image-key partition per guided block, shared by the baseline and every reference, global and concept. The smoke test counts partition calls for mixed operators and confirms this.
- **No extra work.** No extra forwards, host synchronizations, CPU transfers or host scalar reads. Diagnostics accumulate on the device and are read once per pass.
- **Anchored competition-only.** It needs the reference text partition's log-sum-exp (for `q`), not its value output. The reference partition is still evaluated by the same fused kernel, which returns both. No LSE-only kernel was added. Without diagnostics, the reference value rows are not converted to FP32 for the correction, and the unused content term is not formed.
- **Text-stream arithmetic.** On a rectangular block route the positive text rows use the block's own backend (for example Comfy Kitchen INT8). Reference text rows use exact key partitions on every route. Under `partitioned_int8`, only the image-key partition of the image rows is quantized. A reference stream therefore evolves with different arithmetic than the positive stream, even from identical conditioning. Different text-stream arithmetic can introduce a contrast even for identical initial conditioning. Divergence can accumulate before the first guided block if earlier blocks propagate the streams. Its magnitude is conditioning- and trajectory-dependent; it is not a universal additive error term. The routing is unchanged by this work; quantizing reference rows to match would change cost and qualification.
- **Inactive references.** A reference with strength 0, zero weights, or an undecomposed (neutral) operator adds no decomposition or partition requirement.
- **Diagnostics cost.** With diagnostics on, each decomposed contribution also forms the other basis's competition direction, for the cosine and RMS comparison only. That is elementwise work proportional to the reference's contrast, and it is never applied.
- **`partitioned_int8`.** Only the image-key partition is quantized. In the CPU stand-ins, the exact stand-in reproduces exact partitioned execution bitwise for both new operators. The INT8-like stand-in deviates by at most 0.28% of the output scale. This is not GPU evidence.

## 8. Experimental protocol

**Single-basis comparison control:** provided-reference competition-only guidance at strength 2.0, `correction_l2` with limit 1, on `partitioned_int8` (configuration in section 9). The preferred hybrid control for subsequent experiments is in section 11. It uses the extended appearance reference:

> Warm yellow color grading, orange color cast, golden ambient lighting, amber highlights, artificial studio illumination, cinematic color filters, excessive beauty retouching, airbrushed textures, waxy surface rendering, overly polished photographic aesthetics.

Use exact `partitioned` only as a targeted numerical control if a discrepancy needs explaining.

**Hold fixed:**
- expanded positive conditioning, reference conditioning and seed;
- model and LoRAs, attention backend;
- sampler and sigma schedule, resolution ladder and aspect ratio;
- stage scope, normalization and projection;
- output processing.

**Arms (equal strength first):**

```
A: competition_basis=symmetric          content_strength=0 competition_strength=1
B: competition_basis=positive_anchored  content_strength=0 competition_strength=1
```

**Reference conditions:**
1. "Warm yellow color grading, orange lighting, cinematic color filter."
2. "Artificial studio lighting, airbrushed skin, staged photography."
3. "Multiple people, repeated subjects, symmetrical composition."
4. "Conventional commercial photography, idealized proportions, standardized poses."
5. Encoded empty text.
6. A semantically unrelated reference.
7. A matched full-context reference (the positive prompt with the target attribute removed or replaced).
8. Identical positive and reference conditioning. This control measures backend divergence; it does not test parity with native sampling (section 7). The expected behavior depends on the route:
   - At block zero, identical Q/K/V partitions give zero contrast in exact arithmetic; the CPU stand-in test gives exactly zero there. This is not a guarantee at a later first guided block or for arbitrary device kernels.
   - It is zero up to rounding in later blocks only when the block route is exact dense attention.
   - On a block route such as Comfy Kitchen INT8, later blocks receive a non-zero correction, because the positive text stream carries that backend's arithmetic and the reference stream does not.
   - The output also differs from native sampling on such a route, because the guided baseline is a partitioned recombination rather than the native joint call.

   Report this condition's `weighted_correction_rms` as a route- and trajectory-specific measure of identical-reference divergence, not an additive error estimate for other reference conditions.
9. The extended appearance reference of the primary control.

**Secondary arm** (hypothesis 4): B plus an independent content-only concept correction (`concept_decomposition=independent`, `concept_content_strength=1`, `concept_competition_strength=0`, `concept_strength` around 0.5–1). Compare against the observed failure of a stacked concept competition correction. The basis matters even for content only: symmetric content is weighted by `m = (p + q)/2`, anchored content by `q`. Fix one basis per series.

**Procedure:**
- Use several matched seeds per prompt. Record failures as well as successes.
- Judge planner previews separately from final refined outputs, to find when structural differences appear.
- Run one diagnostics-enabled run per condition. Diagnostics do not change outputs. They report for the same trajectory:
  - `competition_rms` and `symmetric_competition_rms` (or the reverse), and the cosine between the two competition directions;
  - the signed `p - q` distribution;
  - for B, the extrapolated-coefficient range.

**Confounders:**
- *Length and mass.* Reference prompts differ in token count and attention mass, and both change `q`. Where possible add length-matched variants. Equal token count does not imply equal attention statistics, so compare `q_mean` and `p - q` statistics from the diagnostics too.
- *Magnitude.* A and B differ in correction magnitude as well as direction. If differences may come from magnitude, add a secondary comparison at matched measured weighted-correction RMS, by adjusting `strength`. Do not change the production operator's normalization for this.
- *Bound activity.* With `correction_l2` at limit 1, check `clip_fraction` and `mean_bound_factor`. Where clipping is active, strength is not proportional to displacement.

**Evaluation criteria** (per seed, planner preview and final output): subject duplication, background coherence, skin texture, environmental clutter, high-frequency artifacts, positive-prompt adherence, composition variety.

**Questions:**
- Does B reduce sensitivity to structural references (conditions 3 and 4)?
- Does it keep the lighting and appearance effects of conditions 1 and 2?
- Does it reduce duplicated subjects in widescreen generations?
- Does it keep or improve positive-prompt adherence and composition diversity?
- Does it add anatomy, spatial or refinement artifacts?
- Can a content-only concept correction add targeted guidance without recreating the stacked-competition duplication?

## 9. Configurations

Earlier single-reference symmetric experimental configuration (not the node's factory defaults):

```yaml
preset: advanced
strength: 1.0
reference_mode: provided_conditioning   # or zero_conditioning
normalization: correction_l2
correction_limit: 1.0
text_attention_gain: 1.0
execution: partitioned_int8
content_strength: 0.0
competition_strength: 1.0
competition_basis: symmetric
concept_strength: 0.0
concept_decomposition: inherit
sigma_start: 1.0
sigma_end: 0.5
sigma_schedule: constant
stage_scope: all
block_selection: all
```

Testing anchoring (arm B): as above with `competition_basis: positive_anchored`.

Anchored global competition plus independent concept content:

```yaml
competition_basis: positive_anchored
content_strength: 0.0
competition_strength: 1.0
concept_strength: 0.5          # starting point, not tuned
concept_decomposition: independent
concept_competition_basis: symmetric   # content weight m = (p + q)/2; positive_anchored uses q
concept_content_strength: 1.0
concept_competition_strength: 0.0
# concept_conditioning: an encoded concept prompt
```

Single-basis comparison control (arm A; arm B changes only `competition_basis`):

```yaml
preset: advanced
enabled: true
strength: 2.0
reference_mode: provided_conditioning   # the extended appearance reference (section 8)
normalization: correction_l2
correction_limit: 1.0
text_attention_gain: 1.0
execution: partitioned_int8
projection_enabled: false               # or enabled with all retentions 1 (neutral)
content_strength: 0.0
competition_strength: 1.0
competition_basis: symmetric            # arm B: positive_anchored
concept_strength: 0.0
concept_decomposition: inherit
sigma_start: 1.0
sigma_end: 0.5
sigma_schedule: constant
stage_scope: all
refinement_strength_scale: 1.0
block_selection: all
```

A concept contrast can be studied in isolation with `concept_decomposition: independent` and global `strength: 0`. The global content/competition weights are then dormant and may keep any value.

## 10. Verified, and still needed

**Verified on CPU (no GPU):**
- Both bases and the independent concept operator against an explicit FP64 softmax oracle. Cases:
  - random inputs; equal and nearly equal conditioning;
  - positive and negative mass differences;
  - large logits; unequal reference lengths;
  - neutral and zero weights.
- Projection and L1/L2 bounds against an independent oracle.
- Anchored invariance to `R`, and non-invariance of symmetric competition.
- Anchored content uses `q`.
- The effective-coefficient identity.
- Bitwise equality with the earlier implementation.
- The real ComfyUI Krea 2 transformer (small random weights) against a dense FP64 block-by-block reference, for the new operators.
- Per-reference partition requirements, rejection on unsupported routes, saved-workflow widget slots, the native Apply node and Scale-Locked integration.
- Identical conditioning on a quantizing stand-in for a Kitchen INT8 block route, with exact reference continuation:
  - the block-zero correction is exactly zero;
  - later blocks receive a non-zero correction, several thousand times the exact-route rounding level on the small test model.

  The magnitude on real checkpoints and real INT8 kernels is not measured.

**Needed:**
- Matched GPU timing and peak-memory measurements of both bases on the exact and Comfy Kitchen INT8 partitioned routes. Real-checkpoint hybrid INT8 execution is observed in section 11; the CPU stand-ins do not establish real-kernel accuracy or equal wall time.
- The image-quality comparison of section 8 across reference conditions and matched seeds, on planner previews and final outputs.
- If B differs from A, the diagnostics needed to separate a magnitude effect from a direction effect.


## 11. Real-checkpoint hybrid follow-up — 2026-12-07

### Evidence and current interpretation

The observations below come from qualitative Krea 2 image-generation comparisons using provided appearance conditioning and competition-only ASAG. They supplement the earlier CPU evidence. No per-seed outcome archive, blind ratings, matched native baseline or formal failure-rate estimate accompanies these observations. The same extended appearance text (section 8) was reported for both reference inputs during hybrid testing; tensor equality in the later timing runs was not independently inspected. The following comparisons are observations, not proof of semantic separation.

| Configuration | Reported behavior |
|---|---|
| Symmetric competition, two strengths 1.0, inherited operator | Especially pleasing colors, lighting, body and face; skin can look too perfect or polished. |
| Positive-anchored competition | More unusual and desirable anatomy/composition, better adherence to requested dwarfism/body proportions; some prompts still duplicate subjects. |
| Anchored global 1.0 + symmetric independent concept 1.0, competition only | Preferred overall balance: retained body-type adherence, improved skin realism, pleasing lighting/color (not always as pleasing as pure symmetric), and fewer duplications than some other guided configurations. |
| Anchored global 1.0 + symmetric concept 1.25 | Preferred body type and action on one prompt; concept strengths above 1 caused duplication on another. Not a general strength recommendation. |
| Anchored global 1.0 + anchored concept 1.0 | Improved body type, but duplication returned on another prompt; switching the concept basis back to symmetric fixed that reported case. |
| Linear/smooth rise schedules | Reportedly worse intended body-type adherence than constant guidance. Constant retained as the preferred schedule. |
| ModeExplorer combined with ASAG | Reported subject duplication; ModeExplorer disabled in the current production control. Runtime integration tests do not establish perceptual compatibility. |
| Higher planner resolution | Even 3.5 MP duplicated subjects on high-risk prompt/aspect-ratio combinations. A higher reliable native-resolution ceiling has not been established. |

Provided conditioning was also reported to give cleaner backgrounds, less incoherent clutter and fewer high-strength artifacts than some zero-conditioned configurations. Skin quality is variable: zero conditioning sometimes gives preferable texture and sometimes worse texture. These effects do not prove that the provided reference removes artifacts by any particular mechanism.

**Revised duplication hypothesis.** The hybrid may reduce instability *relative to other guided operators* rather than reduce the native model's failure probability. Native duplication and guidance-induced duplication can coexist. A positive-anchor correction has a signed, spatially varying coefficient; it need not amplify text everywhere, and a symmetric reference term can either improve or worsen a composition. The apparent aesthetic/anatomical division between bases is an empirical pattern, not a feature-level decomposition into independent semantic factors. Increasing a branch strength changes both the combined correction and the basis mixture; a successful or failed setting does not isolate one cause.

The failed 3.5 MP experiment invalidates the provisional assumption that duplication resistance has already raised the planner ceiling. Retain the successful approximately 3 MP planner for production. The rise-schedule observations similarly weaken the proposal to defer guidance until after composition is established: the early intervention appears useful for the requested anatomy. Rise schedules also reduce the integrated guidance dose, so the timing mechanism is not isolated.

### Current experimental production control

Use the extended appearance reference in section 8 for both conditioning inputs, with ModeExplorer disabled. This is a reproducible experimental setting, not a new node default or a guaranteed optimum.

```yaml
preset: advanced
enabled: true
strength: 1.0
reference_mode: provided_conditioning
normalization: correction_l2
correction_limit: 1.0
nag_tau: 3.0                    # inactive under correction_l2
nag_alpha: 0.25                # inactive under correction_l2
text_attention_gain: 1.0
execution: partitioned_int8
projection_enabled: true
orthogonal_retention: 1.0
parallel_retention: 1.0
expansive_retention: 1.0
contractive_retention: 1.0      # neutral projection
concept_strength: 1.0
text_residual_enabled: false
text_residual_strength: 0.0
text_residual_blocks: all
sigma_start: 1.0
sigma_end: 0.5
sigma_schedule: constant
stage_scope: all
refinement_strength_scale: 1.0
block_selection: all
diagnostics: false
content_strength: 0.0
competition_strength: 1.0
competition_basis: positive_anchored
concept_decomposition: independent
concept_competition_basis: symmetric
concept_content_strength: 0.0
concept_competition_strength: 1.0
```

Sampler control: Euler at every stage, `planner_final_img2img`, img2img start sigma 0.5, 10 planner steps, 4 intermediate steps and 2 final steps. The logged resolution ladder is 2112×1408 (2.974 MP), 3440×2304 (7.926 MP), 5616×3744 (21.026 MP). Composition lock is not used in this regeneration mode. CFG 1 and legacy NAG disabled are the intended setup; the supplied stage logs do not independently print CFG. The preferred hybrid does not change model defaults.

### Real execution evidence

Three supplied run logs report Comfy Kitchen INT8 image-key partitions with LSE, FP16 on CUDA, exact PyTorch Flash text partitions/reference rows, and the selected Kitchen INT8 route for positive text rows. This establishes that the hybrid route was exercised on the actual workflow, not merely a CPU stand-in. The logged first-use qualification is a synthetic-probe contract, not a bound on real model trajectory error.

| Metric | A: anchored/inherit, full window | B: anchored/inherit, half window | C: preferred hybrid |
|---|---:|---:|---:|
| Planner/intermediate/final evaluations | 12 / 4 / 2 | 12 / 4 / 2 | 10 / 4 / 2 |
| Sigma window | 1–0 | 1–0.5 | 1–0.5 |
| Guided evaluations | 12 / 4 / 2 | 10 / 1 / 1 | 8 / 1 / 1 |
| Guided blocks | 504 | 336 | 280 |
| Quantized image partition calls | 504 | 336 | 280 |
| Reference propagations | 1,008 | 672 | 560 |
| Reference attention calls | 1,008 | 672 | 560 |
| Total partition calls | 4,032 | 2,688 | 2,240 |
| Planner stage wall time (s) | 19.945 | 19.244 | 15.361 |
| Intermediate stage wall time (s) | 20.190 | 15.707 | 16.341 |
| Final stage wall time (s) | 41.692 | 36.905 | 36.377 |
| End-to-end prompt time (s) | 86.32 | 76.92 | 73.30 |

All runs have two active references at strength 1 each, the same logged raw positive-prompt hash, resolution ladder, Euler routing, L2 bound and neutral projection. Runs A/B use inherited positive-anchored competition; C uses the independent symmetric concept. Seed and expanded conditioning identity are not established by these logs. A/B narrow the window and reduce guided block count by one third, with observed prompt time 10.9% lower. B/C change planner steps *and* concept basis: planner stage time is 20.2% lower and end-to-end time 4.7% lower, but the differences cannot be attributed solely to either change. The final sigma suffix also changes from [0.5, 0.2232159376, 0] to [0.5, 0.2597584128, 0]. The current run guides planner sigmas 1 through approximately 0.5751 and the first evaluation of both refinement stages at 0.5. Eight of ten planner evaluations and ten of sixteen total evaluations are guided. The final stage accounts for approximately half the prompt wall time. These logs provide no peak memory or matched native/single-basis timing measurements.

### Next architectural opportunity: one reference, continuously interpolated basis

For identical evolving reference states and fixed attention inputs, let `u` be the effective anchored competition strength and `v` the effective symmetric competition strength, with common schedule/stage multipliers included. Their sum is

```
C = (p-q) [u(T-I) + v((T+R)/2-I)]
  = S (p-q) (a T + (1-a) R - I)
S = u + v
a = (u + v/2) / S     (S > 0)
```

The current hybrid has `S=2`, `a=0.75` at full schedule weight. These are algebraic coefficients, not percentages of semantic influence. A continuous basis generalization that preserves the full contrast at neutral weights is

```
competition_a = (p-q)(a T + (1-a) R - I)
content_a     = ((1-a)p + a q)(T-R)
content_a + competition_a = B - B_R
```

Here `a=0.5` is symmetric and `a=1` is positive-anchored. A convenient possible blend control is `h=2a-1` on [0,1], with the existing endpoints at 0 and 1 and the preferred hybrid at 0.5. This was a proposal when these observations were recorded; it is now implemented as `competition_basis = continuous` with the coefficient `a` itself as `competition_anchor` (section 12). The `h` parameterization was not adopted. Preserve existing basis endpoints, default semantics, independent concept capability and the shared projection/bound. The exact equivalence requires equal reference states, the same positive/image partitions and common weighting. Identical prompt strings alone do not prove identical conditioning tensors or numerics. Different reference tensors must retain their independent streams. One-reference fusion is algebraically equivalent before the shared projection and bound, but FP32 operation ordering and kernel layout can introduce differences; do not require or claim bitwise equivalence without testing.

At the current 280 guided blocks, two text references require 8 partitions per guided block (one image, one positive text and three per reference). One reference requires 5. The expected count is 1,400 instead of 2,240 (37.5% fewer partition calls), 280 instead of 560 reference propagations and reference attention calls, and unchanged 280 quadratic INT8 image partitions. This is a count prediction, not a 37.5% wall-time or memory saving. The reference stream, including its values, remains necessary for intermediate blends. The independent concept socket remains useful for genuinely different references. No new kernels or additional denoiser evaluations are implied.

### Ranked follow-up protocol

1. **Preserve and qualify the preferred hybrid.** For high-risk single-subject prompts and ratios, compare ASAG off, symmetric only (strength 2), anchored only (strength 2), and hybrid (1+1) with identical seeds/expanded conditioning, planner resolution, stages, Euler settings and output processing. Record subject count separately at planner and final output, anatomy/action adherence, skin, lighting/color, background coherence and artifacts. Hold ModeExplorer off. Report actual paired failures as well as preferred images; do not infer native duplication suppression without the native arm. Equal scalar strength is not equal correction magnitude; use the existing weighted RMS, clip fraction and bound factor in targeted diagnostics when attribution matters.
2. **Implement and qualify a single-stream hybrid if pursuing the performance opportunity.** Independent FP64 oracle for the continuous decomposition, endpoint compatibility, paired identical-reference dual-stream versus single-stream comparisons including projection/bounds and the INT8 hybrid route, inactive/reference routing checks, saved workflow compatibility. Measure actual stage time and peak memory on matched runs; compare image quality and composition across the known high-risk prompts. Keep the two-stream control until equivalence is established.
3. **Separate mixture from magnitude if optimization is still needed.** At combined strength 2, compare anchored/symmetric strengths 1.25/0.75, 1/1 and 0.75/1.25. Adjust measured correction magnitude separately if clipping or different feature norms confound the comparison. Do not select a global optimum from a single prompt. Retain constant schedule; no repeated rise-schedule campaign is indicated by the current observations.
4. **Revisit operating limits only with supporting evidence.** Higher planner resolution is not currently qualified; do not remove the existing conservative planner limit based on relative guided comparisons. A targeted 8- or 9-step planner comparison against the successful 10-step control could assess the new minimum viable evaluation count; keep 4/2 refinement and note that changing total steps also changes the native suffix. Final-resolution work is the current dominant measured stage, so reduced planner steps alone offer limited end-to-end benefit. Reconsider ModeExplorer only if ASAG leaves a concrete diversity deficit; qualify the combined intervention against ASAG alone before recommending it.

**Status:** the preferred 1+1 hybrid is a qualitative production control with observed real-checkpoint INT8 execution, not a statistically established optimum. The existing operator, presets, sampler limits and companion routing are unchanged. Matched GPU performance/accuracy of continuous anchoring (implemented in section 12, not yet run on a GPU), native-relative duplication rates and reduced-step qualification remain open.

## 12. Single-stream continuous competition anchoring

### Operator

`competition_basis = continuous` adds one coefficient `a` (`competition_anchor`, 0.50 to 1.00, default 0.75; `concept_competition_anchor` for an independent concept operator). For a text reference with positive and reference text masses `p` and `q`, image-key attention `I` and text-key attention `T` and `R`:

```
content_a     = ((1-a) p + a q) (T - R)
competition_a = (p - q) (a T + (1-a) R - I)
content_a + competition_a = p (T - I) - q (R - I) = B - B_R
```

Expanding: `(1-a)p(T-R) + aq(T-R) + (p-q)aT + (p-q)(1-a)R - (p-q)I`. The `T` terms are `(1-a)p + aq + ap - aq = p`, the `R` terms `-(1-a)p - aq + (1-a)p - (1-a)q = -q`, so the sum is `pT - qR - (p-q)I` for every `a`. The content mass moves complementarily to the competition direction: at `a = 0.5` it is the symmetric mean `(p+q)/2`, at `a = 1` the anchored `q`. Interpolating only the competition direction while keeping the symmetric content mass would break the identity by `(a - 1/2)(p-q)(T-R)` at neutral weights.

Endpoints are canonicalized when the operator is resolved: `a = 0.5` is the `symmetric` basis and `a = 1` the `positive_anchored` basis, with their existing arithmetic, fast paths, the anchored no-reference-value optimization and partition planning. They are bitwise the existing bases. Neutral weights (1, 1) remain the undecomposed `B - B_R`, unaffected by `a`. An inherited concept contrast inherits the complete resolved global operator, including `a`; an independent one resolves its own.

The order of operations is unchanged: per-reference contrasts, decomposition weights, strengths and schedule/stage/block weights, sum, one shared projection, one shared bound, injection. There is no per-component or per-reference normalization.

### Mapping from the dual-stream hybrid

For two competition-only references that see the **same** conditioning tensors, an anchored one with effective weight `u` and a symmetric one with effective weight `v`:

```
u (p-q)(T - I) + v (p-q)((T+R)/2 - I) = S (p-q)(a T + (1-a) R - I)
S = u + v,    a = (u + v/2) / S
```

| Anchored : symmetric | `S` | `a` |
|---|---:|---:|
| 1 : 1 (section 11 production control) | 2 | 0.75 |
| 1.25 : 0.75 | 2 | 0.8125 |
| 0.75 : 1.25 | 2 | 0.6875 |
| 1 : 0 | 1 | 1.0 (anchored) |
| 0 : 1 | 1 | 0.5 (symmetric) |

`a` is an algebraic coefficient, not a share of semantic influence.

### Algebraic and bitwise equivalence

The identity holds in exact arithmetic before projection and bound, and therefore also after them, because both configurations sum their contributions before the shared projection and bound. It is not bitwise: the two-stream path forms two weighted terms and adds them; the single stream forms `lerp(R, T, a) - I` once. The CPU smoke measures the two paths through the real transformer and Scale-Locked runtime with identical tensors: maximum absolute difference 2.0e-6 to 3.4e-6 at output scale about 8, after L2 with neutral and one-sided projection, active L2 and L1 clipping, `legacy_nag`, no bound, block multipliers and a linear-decay sigma schedule. Both match a dense FP64 block-by-block reference within the same tolerance, and the two FP64 dense evaluations agree to 1e-9 relative. With both arms on `partitioned_int8` (L2 bound, neutral projection), the difference is 3.4e-6 with an exact image-key stand-in and 3.3e-6 with a quantizing INT8-like stand-in (per-row INT8 Q/K/V, u8 probabilities), whose own deviation from exact execution is more than ten times larger; both arms make the same number of quantized image partitions (one per block).

The equivalence requires identical reference states. Both reference streams of the two-stream configuration, and the single stream, advance on exact partitions on every route, so with the same conditioning they carry the same `R` and `q` up to rounding. The positive stream is shared by both configurations. (On a rectangular quantized route the positive text rows use the block's own backend, so a reference identical to the positive prompt still diverges from it, sections 7 and 8; this concerns the positive-versus-reference contrast and is the same in both configurations.) Different reference prompts are not covered by the mapping and need separate streams (the independent concept socket remains for that). The implementation does not detect identical conditioning and does not merge streams automatically.

An interior `a` needs `R`: the reference value rows are kept and the no-reference-value optimization of the anchored basis does not apply.

### Workloads

Per guided block, one image-key partition, one positive text partition and three partitions per text reference: 8 for two references, 5 for one. Verified call counts in the CPU smoke (3 blocks): 24 versus 15 partition calls, 6 versus 3 reference propagations. At the section 11 production control's 280 guided blocks the predicted counts are 1,400 instead of 2,240 partition calls, and 280 instead of 560 reference propagations and reference attention calls. The 280 quadratic INT8 image-key partitions are unchanged. These are call counts; the text partitions are small next to the image partition, so the wall-time and memory effect needs a GPU measurement and is not predicted here.

No new kernels, host synchronizations or persistent full-size tensors are added. A dormant anchor (other basis, neutral weights, zero strength) adds no work.

### Compatibility and limits

- Additive: `symmetric`, `positive_anchored`, inherit/independent concept operators, NAG, `image_only`, projection, normalization and diagnostics are unchanged; saved 33-slot workflows load with anchor 0.75, which no existing basis reads.
- Presets other than `matched_prompt` and `advanced` pin both anchors to 0.75 with symmetric bases; `matched_prompt` takes `competition_basis` and `competition_anchor` from the widgets.
- Like every non-neutral decomposition it needs partition statistics (`partitioned`, `partitioned_int8`, `auto`); `backend`, `backend_key_bias` and Sol-Krea2 reject it before sampling.
- Diagnostics report the symmetric and positive-anchored competition directions (comparison only) and the ranges of the image, positive and reference mixture coefficients `1 - p - s(p-q)`, `p + c m_a + s a (p-q)` and `-c m_a + s(1-a)(p-q)` (`m_a = (1-a)p + aq`; `c`, `s` effective content and competition coefficients). Diagnostics do not change outputs.
- No CUDA was available for this work. All evidence above is CPU (exact kernels and INT8-like stand-ins); no image-quality, duplication or timing claim is made.

### Proposed single-stream configuration (opt-in)

Section 11's production control with the concept stream folded into the global one:

```
preset: advanced
strength: 2.0
reference_mode: provided_conditioning     # same conditioning as the control's reference
normalization: correction_l2
correction_limit: 1.0
text_attention_gain: 1.0
execution: partitioned_int8
projection_enabled: true                  # neutral retentions (all 1.0)
content_strength: 0.0
competition_strength: 1.0
competition_basis: continuous
competition_anchor: 0.75
concept_strength: 0.0
concept_decomposition: inherit
sigma_schedule: constant
sigma_start: 1.0
sigma_end: 0.5
stage_scope: all
block_selection: all
diagnostics: false
```

It is not a default and replaces no preset.

### GPU protocol

1. **Equivalence and cost.** Arm A: section 11 control (strength 1 `positive_anchored` global + concept strength 1 independent `symmetric`, both competition-only, same conditioning on both sockets). Arm B: the configuration above. Identical seed, expanded conditioning, resolution ladder, sampler and stage settings, Kitchen INT8 route. Record the logged `reference_propagations`, `reference_attention_calls`, `partition_attention_calls` and `quantized_partition_calls` (expected ratio 5:8 for partitions per guided block, 1:2 for propagations), stage wall times and peak memory. Compare planner and final latents numerically (expected: small, FP-order differences that may grow through sampling; not bitwise) and images visually.
2. **Anchor sweep at `S = 2`.** Arm B at anchors 0.625, 0.75 and 0.875 (dual-stream equivalents 0.5:1.5, 1:1, 1.5:0.5), plus the endpoints 0.5 and 1.0 as the existing symmetric-only and anchored-only arms, on the high-risk single-subject prompts of section 11. Record subject count at planner and final output, anatomy/action adherence, skin, lighting/color, background and artifacts. With `diagnostics` on in a separate targeted run, record weighted correction RMS, clip fraction and bound factor, since equal `S` is not equal correction magnitude after the bound.
3. Keep Arm A as the control until Arm B is shown equivalent on real checkpoints.

## 13. Pure positive anchoring as the experimental production configuration

Operator-reported follow-up to section 12: on one complicated prompt and seed the anchor behaved non-monotonically (0.50 succeeded with a different composition, 0.75 and 0.85 failed, 0.95 and 1.00 succeeded); anchor 0.8125 corrected an anatomical defect seen at 0.75; multi-seed testing then showed anchor 1.00 consistently giving better requested body proportions without an observed consistent downside. Pure positive-anchored competition at strength 2.0 is now the experimental production configuration; the continuous basis remains, and factory defaults are unchanged. These are qualitative real-checkpoint observations on few prompts, not evidence of a universal quality improvement.

The competition-only anchored operator reads the reference only through its log-sum-exp. Its specialized execution (`anchored_fast_path`: LSE-only reference partition, shared `T - I`), the kernel investigation, contracts, savings estimates and the GPU A/B protocol are recorded in [LSE-only reference partitions](krea2-asag-lse-only-reference-2026-12-07.md).
