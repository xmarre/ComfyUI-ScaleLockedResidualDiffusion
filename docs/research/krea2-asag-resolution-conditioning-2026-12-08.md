# Resolution-dependent text conditioning in Krea 2: mechanism analysis, instrumentation and opt-in compensation

Status: research record. The source-level findings and the algebra below are
verified (code inspection, exact tests). **No real-checkpoint measurement
exists yet**: every statement about how Krea 2's attention actually scales
with resolution, and every statement about image quality, is a hypothesis
until the qualification protocol at the end is run. The implementation is
opt-in and changes nothing at its defaults.

## 1. Question

A prompt attribute (for example a wink) is present in the completed planner
image and weakened or lost in the high-resolution result, while the
composition survives. The leading hypothesis is dilution of image-to-text
attention: a fixed number of text keys competes in one softmax with an image
partition whose size grows with resolution. This record separates that
mechanism from the alternatives, states what the code establishes, adds the
instrumentation needed to measure it, and implements the cheapest exact
correction as an experimental control.

## 2. Verified source-level findings

F1. **Joint single-stream attention; text keys sit at RoPE position 0.**
Krea 2 (`comfy/ldm/krea2/model.py`) concatenates `[text | image]` and runs
every block's attention over the joint sequence. Text position ids are
`(0, 0, 0)`; image ids are `(0, row, column)`. RoPE rotates each query and
key by its own position, so an image query at `(r, c)` scores every text key
with relative offset `(0, r, c)`: text keys behave as if located at the
top-left image corner. Head dimension 128 splits into RoPE axes `[32, 48,
48]` (index, row, column) with `theta = 1000`. The 32 index-axis dimensions
are unrotated for both text and image keys (both have index 0), so a
position-free text channel exists; the 96 row/column dimensions make
image-to-text logits depend on the query's absolute grid coordinate.
With 24 frequencies per spatial axis (`omega_i = 1000^(-i/24)`), the number
of frequencies whose phase stays below pi/2 across the grid is 9 of 24 at a
2 MP 2:3 planner (about 72 x 108 tokens) and 5 of 24 at a 20 MP output
(about 228 x 342 tokens). The same semantic location therefore sees text keys
at a roughly 3.2x larger relative offset in the final grid than in the
planner grid. Whether Krea 2 routes text attention through the position-free
channel (making this irrelevant) is not knowable from the code; it is
measurable (section 6).

F2. **Every stage uses the same conditioning.** `create_cfg_guider` receives
the same `positive`/`negative` objects for the planner and for every
refinement guider (`slrd_runtime.py`, planner and stage loops). No stage
re-encodes or rescales the prompt.

F3. **Two different handoffs.** In `trajectory_auto` the first
high-resolution stage runs the solver over the full schedule, but
composition-locked steps are answered by the planner's predictions resized to
the stage grid (no model evaluation); native high-resolution predictions start
at the first released step. Later stages enlarge the previous *completed*
latent and re-noise it at a restart sigma chosen by the refinement policy.
Loss of the attribute can therefore occur (a) in the planner-anchored
integration of the first stage, (b) at the completed-latent enlargement and
re-noising, or (c) in the native high-resolution denoising after either
handoff. Only (c) is addressed by any attention-level conditioning change.

F4. **Measured ASAG evaluation coverage under the production schedule.**
With 12 steps, ER-SDE (stage 1), composition lock 0.65, `trajectory_auto`
and `auto_two_passes`, on the CPU tiny-model fixture (schedule, lock and
solver sigmas are model-independent; the restart decision of later stages is
not):

| Pass | Model evaluations | Evaluated sigmas | Inside ASAG window [0.5, 1] |
|---|---:|---|---:|
| planner | 12 | 1.0 ... 0.6123, 0.5128, 0.3872, 0.2232 | 10 |
| intermediate | 4 | 0.6123, 0.5128, 0.3872, 0.2232 | 2 |
| final | 4 | 0.6123, 0.5128, 0.3872, 0.2232 (fixture restart decision) | 2 |

Each refinement pass receives ASAG on two evaluations at most; the two lowest
sigmas of every pass are unguided. Insufficient refinement *coverage* is
therefore a competing explanation that must be controlled before attributing
the loss to dilution (arm C below). The sigma window is evaluated per
evaluation and is stateless: locked steps consume no schedule state.

F5. **The cardinality correction already exists as an operator.**
`text_attention_gain` adds `log g` to every image-query/text-key logit of the
positive context and of every text reference (`text_mass`,
`text_mass_difference`, key-bias execution). A cardinality compensation is
the same operator with a per-evaluation offset `b = beta log(N / N_ref)`;
partitioned execution already has every statistic it needs, so it adds no
attention kernels where blocks already run partitioned (the production
configuration does).

F6. **Native fused attention exposes no partition statistics.** Measuring
`L_T`, `L_I` on a non-partitioned route requires re-routing the block through
partitions (an extra text-key partition per block and a different image-key
kernel). Diagnostics on a fused route are not free and are not bitwise equal
to the production route.

## 3. Derivations

For one image query and head with text logits `t_j` (j = 1..N_T) and image
logits `i_k` (k = 1..N_I):

```
L_T = logsumexp(t),  L_I = logsumexp(i),  p = sigmoid(L_T - L_I)
A   = p T + (1 - p) I        (T, I: independently normalized partition outputs; exact)
L_X = log N_X + lme_X,       lme_X = log mean exp of the partition's logits
logit p = (log N_T - log N_I) + (lme_T - lme_I)
```

Between two resolutions with `r = N_I' / N_I`:

```
logit p' - logit p = -log r + (lme_T' - lme_T) - (lme_I' - lme_I)
```

The first term is pure cardinality; the other two are score-distribution
changes (text logits through position, features and timestep conditioning;
image logits through local similarity structure, RoPE extrapolation and
QK-norm statistics). The empirical exponent is `beta = -d logit p / d log N`;
pure cardinality predicts `beta = 1`, `d L_I / d log N = 1`,
`d lme_I / d log N = 0`, `d L_T / d log N = 0`. Example: `p = 0.15` and
`r = 10` give `p' = 0.01734` under pure cardinality.

**Exact control.** Duplicating every image key/value `r` times leaves `I`
unchanged and adds `log r` to `L_I`; adding `b = log r` to the text logits
restores `p`, and therefore `A`, exactly (`test_duplicating_image_keys_*`,
`test_compensated_joint_attention_*`).

**Offset versus temperature.** An additive text-key offset changes only the
text/image balance: within each partition softmax is shift-invariant, so `T`
and `I` are unchanged and `logit p` moves by exactly `b`. A temperature
(`lambda` times all logits, the entropy-preserving `sqrt(log_T N)` family)
changes the concentration inside both partitions and moves `L_T - L_I` by a
content-dependent amount. The two address different properties (balance
versus concentration) and are not interchangeable.

**Interaction with ASAG (positive-anchored competition).** With reference
mass `q = sigmoid(L_R - L_I)` and competition weight `s`:

```
A = I + [p + s (p - q)] (T - I)                    (before projection and bound)
p' = sigmoid(L_T - L_I + b),  q' = sigmoid(L_R - L_I + b)
A' = I + [p' + s (p' - q')] (T - I)
```

A shared offset restores the reference-resolution operator exactly under
duplication (`test_shared_offset_restores_the_positive_anchored_operator`).
It is not a monotone amplifier of the competition: `p' - q'` is maximal at
`b = -(L_T + L_R)/2 + L_I` and decreases on both sides as the masses saturate
(`test_shared_offset_does_not_monotonically_increase_competition`). Under
dilution both masses are small and an offset toward the reference resolution
increases `p' - q'`; overcompensation can reduce it.

**Reference length.** `L_T - L_R = log(N_T / N_R) + (lme_T - lme_R)`. A
reference prompt of different length carries a cardinality term in the
competition itself; this is resolution-independent (both texts face the same
image partition) and is recorded (`lme_text`, `lme_ref`) rather than
corrected.

## 4. Prior work, by the problem it addresses

The entries below are summarized from abstracts, not from full-text
review, and are cited for orientation only.

| Problem | Work | Relation to this case |
|---|---|---|
| Entropy / concentration with token count | Jin et al., *Training-free Diffusion Model Adaptation for Variable-Sized Text-to-Image Synthesis* (NeurIPS 2023), attention scale `sqrt(log_T N / d)` | Temperature on all logits; addresses concentration, not the text/image balance. |
| Concentration, high-resolution DiT | UltraImage (2025), SEGA (2026), randomized positional encodings with `log N` scaling (2025) | Entropy-guided or spectral attention scaling; image-image attention. |
| Positional extrapolation | DyPE (2025), ResDiT (2025), position interpolation lineage | RoPE behaviour at unseen offsets; relevant to F1. |
| Text dilution in joint attention | TIDE (2026): text anchoring against attention dilution plus step-aware temperature; Native View Attention (2026) reports text attention share falling from about 16 % to 2-4 % at 4096^2 | Closest to the hypothesis; reported for other MM-DiTs, not Krea 2. |
| Early-step text attention deficit | TSGate (2026) | Timestep dependence of image-to-text attention. |
| Attention sinks / register tokens | *Text Template Tokens Are Implicit Semantic Registers in DiTs* (2026); attention-sink causal analysis (2026) | A uniform text-key offset also amplifies template/register tokens. |
| Receptive field / structure | ScaleCrafter, HiDiffusion, DemoFusion, FreeSwim, PixArt-Sigma KV compression | Local structure and duplication at high resolution; not text balance. |
| Attribute binding | Attend-and-Excite lineage, attention regulation (2024), ConceptAttention (2025), AnchorDiff (2026) | Token-selective mechanisms (candidate C). |

No prior work found establishes the scaling exponent for Krea 2 or separates
the positional mechanism of F1 for text keys at a fixed RoPE origin.

## 5. Hypotheses and discriminating signatures

| Hypothesis | Probe signature (`analyze`) |
|---|---|
| H1 pure cardinality | `beta` near 1 across blocks/heads/sigmas; `lse_image` slope 1, `lme_image` slope 0, `lse_text` slope 0; spatially uniform `beta` grid |
| H2 image-score distribution change | `lme_image` slope clearly non-zero (positive: more similar keys, stronger dilution) |
| H3 positional text-logit drift (F1) | `lse_text` slope non-zero and `beta_spatial_grid` varying from the top-left bin (small) to far bins (large) |
| H4 head specialization | wide `beta` q10-q90 with a stable per-head pattern across sigmas |
| H5 dilution irrelevant to the attribute | `beta` near 1 but compensation does not restore the attribute; then loss is in the handoff (F3 a/b) or coverage (F4) |
| H6 coverage | extending the refinement window (arm C) restores the attribute without compensation |

## 6. Implementation (this branch)

* **Resolution diagnostics** (`resolution_diagnostics`, partitioned
  execution): per evaluation, per block and head, sums of `L_I`, `L_T`,
  their squares, native and effective log-odds, masses, the first text
  reference's `L_R`, log-odds, masses and the cancellation-free effective
  mass difference; a per-block histogram of native log-odds (64 bins on
  [-24, 8]); a 4 x 4 grid of normalized query positions per block (log-odds,
  `L_T`, `L_I`). Probabilities, log-odds and LSEs are kept separately.
  Metadata: role, sigma, image/text/reference token counts, grid, applied
  offset. Everything stays on the device; one transfer per evaluation after
  the pass; optional `torch.save` records. With no correction configured the
  evaluation is measured with the exact partition recombination of native
  attention (verified within 6e-6 of the native model on the fixture); with
  an active operator the output is bitwise unchanged by diagnostics.
* **Resolution compensation** (`resolution_compensation = beta`,
  `resolution_reference = planner | fixed_tokens`): text-key offset
  `beta log(N / N_ref)` for image queries in every block of every in-window
  evaluation, shared by the positive and every text-reference partition,
  added to the `text_attention_gain` offset (verified bitwise equal to the
  matching gain on the fixture). `N` is the evaluation's actual image-token
  count after patch padding; `N_ref` the planner's token count of the same
  run, so the planner offset is 0 by construction and the planner is never
  re-routed (verified bitwise). Text queries are unchanged.
* **Stage overrides** (`Krea 2 ASAG Stage Override`): replace the sigma
  window, `refinement_strength_scale` and/or `beta` of intermediate, final or
  both refinement roles; the planner keeps the shared settings.
* **Resolution probe** (`Krea 2 ASAG Resolution Probe`): matched-state
  measurement, one evaluation per (grid scale, sigma, seed) of a shared
  completed latent with the production model and conditioning, plus the
  slope fit of section 5.

Candidate B (calibrated per block/head/sigma exponents) and candidate C
(token- or head-selective, matched-prompt concept reinforcement) are not
implemented: both need the measurements above to be justified. The existing
concept branch and `matched_prompt` preset already provide the
matched-prompt path for C.

## 7. Qualification protocol (real checkpoint)

Keep seeds, prompt, LoRAs and the planner identical across arms (planner
parity is guaranteed for refinement-only arms by construction and should be
confirmed bitwise from the saved planner latent).

1. **Probe** (no sampling change): save the completed planner latent of the
   failing seed (handoff diagnostics), run the probe with scales
   `1.0,1.5,2.0,3.162`, sigmas `0.9,0.75,0.6,0.5`, 3 seeds, the production
   ASAG settings at strength 0, `execution=partitioned` (exact LSE) if memory
   allows, else `partitioned_int8` (approximate image LSE). Read `beta`,
   slopes and the spatial grid (section 5).
2. **Coverage control (arm C)**: Stage Override `refinement`, sigma
   1.0 -> 0.0, `strength_scale -1`, `resolution_compensation -1`.
3. **Compensation only (arm B1)**: Stage Override `refinement`, sigma
   1.0 -> 0.5 (unchanged window), `resolution_compensation 1.0`.
4. **Both (arm B2)**: window 1.0 -> 0.0 with `resolution_compensation` at the
   probe's median `beta` (or 1.0).
5. Optionally `beta` 0.5 to bracket.

Score per arm: attribute retention conditional on planner success and
unconditional success (eye aspect ratio from facial landmarks for the wink;
distinguish closure from squint, occlusion and malformed eyes), identity and
composition against the planner, anatomy, texture, seed diversity, wall time
and peak allocation. Global CLIP-type scores are secondary.

Interpretation: B1 restores and C does not -> dilution during refinement;
C restores and B1 does not -> coverage; neither -> handoff (F3 a/b) or
non-cardinality mechanisms, run the probe's spatial grid and the existing
first-handoff experiment; B2 needed -> both.

## 8. Reassessment once evidence exists

* If `beta` is near 1 and compensation restores attributes, the production
  ASAG strength 2.0 may be partly compensating dilution; test lower strength
  with compensation.
* If the spatial grid shows positional drift (H3), raw token-count
  compensation is the wrong correction: a positional correction for text keys
  (evaluating image-to-text logits at planner-scaled query positions, which
  partitioned execution permits at linear cost) becomes the leading
  candidate.
* Improved refinement conditioning may permit a lower composition lock or
  fewer refinement evaluations; neither follows automatically.
* The single-stream text-at-origin design is shared by other DiTs with
  fixed-position text; the probe applies to any model on this runtime, not
  to MiniMax-H3 or video models without porting.

## 9. Limitations

No real-checkpoint measurement has been made: no Krea 2 scaling exponent,
timing or image-quality result is claimed. The CPU fixture's `beta` (about
1.06 on random weights) is a plumbing check only. Diagnostics on
`partitioned_int8` inherit the INT8 image-LSE error bound (see the quantized
partition record). The compensation is uniform over text tokens and blocks;
it cannot target an attribute and also raises attention to template or
register tokens.
