# ASAG research record — positive-anchored competition and independent reference operators (2026-12-07)

**Implementation:** PR #26 (stacked on #25). See the [ASAG operator documentation](../krea2-asag.md#content-and-competition) and the earlier record on [competition-only guidance](krea2-asag-competition-guidance-2026-12-06.md). This record states the mathematics, what is implemented and verified, and the experiments needed. It is not a quality claim. The positive-anchored operator is experimental. Its correctness is verified; its benefit is not.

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

Nothing here shows that the new operator reduces subject duplication. That needs image-generation evidence (section 8).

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
- **Text-stream arithmetic.** On a rectangular block route the positive text rows use the block's own backend (for example Comfy Kitchen INT8). Reference text rows use exact key partitions on every route. Under `partitioned_int8`, only the image-key partition of the image rows is quantized. A reference stream therefore evolves with different arithmetic than the positive stream, even from identical conditioning. The contrast of every text reference includes this backend-divergence component after the first guided block. The routing is unchanged by this work; quantizing reference rows to match would change cost and qualification.
- **Inactive references.** A reference with strength 0, zero weights, or an undecomposed (neutral) operator adds no decomposition or partition requirement.
- **Diagnostics cost.** With diagnostics on, each decomposed contribution also forms the other basis's competition direction, for the cosine and RMS comparison only. That is elementwise work proportional to the reference's contrast, and it is never applied.
- **`partitioned_int8`.** Only the image-key partition is quantized. In the CPU stand-ins, the exact stand-in reproduces exact partitioned execution bitwise for both new operators. The INT8-like stand-in deviates by at most 0.28% of the output scale. This is not GPU evidence.

## 8. Experimental protocol

**Primary control:** provided-reference competition-only guidance at strength 2.0, `correction_l2` with limit 1, on `partitioned_int8` (configuration in section 9). It uses the extended appearance reference:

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
   - The contrast is exactly zero at the first guided block.
   - It is zero up to rounding in later blocks only when the block route is exact dense attention.
   - On a block route such as Comfy Kitchen INT8, later blocks receive a non-zero correction, because the positive text stream carries that backend's arithmetic and the reference stream does not.
   - The output also differs from native sampling on such a route, because the guided baseline is a partitioned recombination rather than the native joint call.

   Report this condition's `weighted_correction_rms` as the size of the backend-divergence contrast that every other condition also contains.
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

Current behavior (unchanged, the defaults):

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

Primary control (arm A; arm B changes only `competition_basis`):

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
  - the first guided block's correction is exactly zero;
  - later blocks receive a non-zero correction, several thousand times the exact-route rounding level on the small test model.

  The magnitude on real checkpoints and real INT8 kernels is not measured.

**Needed:**
- GPU execution of both bases on the exact and Comfy Kitchen INT8 partitioned routes. Wall time and peak memory are expected to equal symmetric execution, and anchored competition-only to be slightly cheaper in elementwise work. That is not measured.
- The image-quality comparison of section 8 across reference conditions and matched seeds, on planner previews and final outputs.
- If B differs from A, the diagnostics needed to separate a magnitude effect from a direction effect.
