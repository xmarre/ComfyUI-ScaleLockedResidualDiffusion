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
planner grid. RoPE is an orthogonal rotation, not a distance decay: a larger
offset changes the phases at which query and key components meet, and
whether that raises or lowers a text logit depends on the learned query and
key content of each frequency. Whether Krea 2 routes text attention through
the position-free channel (making this irrelevant) is not knowable from the
code. A spatial pattern in measured text log-odds does not isolate it either
(content, image-key similarity and head specialization also vary with
position); the fixed-Q/K experiment of section 5 does.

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

The table entries are summarized from abstracts and cited for orientation.
TIDE is discussed below from its reported method and ablation.

| Problem | Work | Relation to this case |
|---|---|---|
| Entropy / concentration with token count | Jin et al., *Training-free Diffusion Model Adaptation for Variable-Sized Text-to-Image Synthesis* (NeurIPS 2023), attention scale `sqrt(log_T N / d)` | Temperature on all logits; addresses concentration, not the text/image balance. |
| Concentration, high-resolution DiT | UltraImage (2025), SEGA (2026), randomized positional encodings with `log N` scaling (2025) | Entropy-guided or spectral attention scaling; image-image attention. |
| Positional extrapolation | DyPE (2025), ResDiT (2025), position interpolation lineage | RoPE behaviour at unseen offsets; relevant to F1. |
| Text dilution in joint attention | TIDE (2026), see below; Native View Attention (2026) reports text attention share falling from about 16 % to 2-4 % at 4096^2 | Closest to the hypothesis; reported for other MM-DiTs, not Krea 2. |
| Early-step text attention deficit | TSGate (2026) | Timestep dependence of image-to-text attention. |
| Attention sinks / register tokens | *Text Template Tokens Are Implicit Semantic Registers in DiTs* (2026); attention-sink causal analysis (2026) | A uniform text-key offset also amplifies template/register tokens. |
| Receptive field / structure | ScaleCrafter, HiDiffusion, DemoFusion, FreeSwim, PixArt-Sigma KV compression | Local structure and duplication at high resolution; not text balance. |
| Attribute binding | Attend-and-Excite lineage, attention regulation (2024), ConceptAttention (2025), AnchorDiff (2026) | Token-selective mechanisms (candidate C). |

**TIDE** (*Text-Informed Dynamic Extrapolation with Step-Aware Temperature
Control for Diffusion Transformers*, arXiv 2603.08928, March 2026). Its
text-anchoring component derives the same cardinality correction as this
record: a text-specific attention bias `b = ln(lambda) = 2 ln(s)` for an
image-area expansion `lambda` (per-axis `s`), i.e. `beta = 1` relative to the
training resolution, reinforcing image-query/text-key scores as here. It has
no counterpart of ASAG's reference stream, and its reference is the
training resolution rather than a planner pass; its per-layer and per-step
application was not checked for this record. Its ablation (Section 4.5, Table 3;
FLUX.1-dev, 50 prompts, 4096 x 4096) separates text anchoring from its
dynamic temperature:

| Configuration | CLIP score | ImageReward | Aesthetic score |
|---|---:|---:|---:|
| Baseline | 23.60 | -0.44 | 5.64 |
| Dynamic temperature only | 23.28 | -0.30 | 5.65 |
| Text anchoring only | 26.60 | 0.66 | 6.54 |
| Both | 26.76 | 0.86 | 6.46 |

The values are as reported by the paper; they were neither reproduced nor
re-checked against the published table for this record, and the exact bias
placement should be confirmed in the paper before relying on a detail of
it. Taken as reported, they are direct
evidence on another MM-DiT that the text/image cardinality balance, rather
than attention temperature, carries most of the prompt-adherence loss at
high resolution, and that the analytical `beta = 1` correction helps without
calibration. They do not transfer to Krea 2 with ASAG, LoRAs, CFG 1 and
trajectory-locked refinement without measurement: this case differs in model,
in starting from a completed planner composition, and in an existing
contrastive operator whose competition term reacts non-monotonically to a
shared offset (section 3).

No prior work found establishes the scaling exponent for Krea 2 or separates
the positional mechanism of F1 for text keys at a fixed RoPE origin.

## 5. Hypotheses and discriminating signatures

| Hypothesis | Signature |
|---|---|
| H1 pure cardinality | probe `beta` near 1 across blocks/heads/sigmas; `lse_image` slope 1, `lme_image` slope 0, `lse_text` slope 0 |
| H2 image-score distribution change | `lme_image` slope clearly non-zero (positive: more similar keys, stronger dilution) |
| H3 positional text-logit drift (F1) | necessary: `lse_text` slope non-zero; spatially varying `beta_spatial_grid`. Sufficient only with the fixed-Q/K experiment below |
| H4 head specialization | wide `beta` q10-q90 with a stable per-head pattern across sigmas |
| H5 delivered guidance weakens | production-ASAG probe: effective mass difference or `correction_rms` falls with `log N` (negative `correction_rms_log_slope`), or the bound activates more often |
| H6 coverage | extending the refinement window helps without compensation |
| H7 text-stream change | text-query attention over image keys changes with `N`, so the text rows that later blocks read differ; an image-query offset cannot repair this |

**Fixed-Q/K RoPE experiment (H3).** For a measured block, keep the pre-RoPE
queries, keys and values of one evaluation and compare the image-query text
partition under the native positions with the same partition under positions
scaled back to the reference grid:

```
L_T^native     = LSE_j( q_I(x, y) . k_T,j / sqrt(d) )          q_I(x, y) = R(x, y) q_I
L_T^normalized = LSE_j( R(x / s_x, y / s_y) q_I . k_T,j / sqrt(d) )
Delta_RoPE     = L_T^normalized - L_T^native
```

Text keys sit at the origin (`R(0) = identity`), so `k_T` is the same in
both. RoPE rotations of one frequency compose additively in phase, so
`R(x / s, y / s) q_I = R(-(1 - 1/s) x, -(1 - 1/s) y) q_I(x, y)`: the
normalized partition needs only a per-token rotation of the already rotated
image queries and one more text-key partition (linear in image tokens,
`N_I x N_T`), no further image-key attention. The image-key partition is left
unchanged, so `Delta_RoPE` is the positional contribution to the text side at
that block with everything else fixed. A systematic `Delta_RoPE` that grows
with `s` and with distance from the origin supports H3; one near 0 rejects it
for that block. A correction suggested by a positive result would rescale
positions for image-to-text logits only, leaving image-to-image geometry (and
high-resolution detail) untouched. This experiment is designed, not
implemented: it must use the model's own frequency layout and position ids,
and it is warranted once the probe shows a non-zero `lse_text` slope or a
structured spatial grid.

**Text-query direction (H7).** Text queries attend over `[text | image]`
too; their image partition also grows with `N`, so the text features that
every later block uses as keys and values change with resolution. Measuring
it needs text-query partition statistics (`L_I` and `L_T` for text queries),
which the current records do not collect.

**Interpretation limits.** A successful intervention shows that more text
influence helps under the tested conditions, not that cardinality dilution
caused the loss. A failed compensation does not exclude dilution: `beta` may
be wrong for the relevant heads, the positive/reference competition can
saturate (section 3), or the attribute can be lost before the first guided
evaluation (F3 a/b).

## 6. Implementation (this branch)

* **Resolution diagnostics** (`resolution_diagnostics`, partitioned
  execution): per evaluation, per block and head, sums of `L_I`, `L_T`,
  their squares, native and effective log-odds and masses; for **every** text
  reference stream `L_R`, its log-odds, masses and the cancellation-free
  effective mass difference; per block, where a correction is formed, the
  baseline, pre-projection, pre-bound and bounded correction squares and the
  bound activations, and for competition-only positive-anchored references
  the competition term `c (p' - q')` and the mixture coefficient
  `p' + c (p' - q')`; a per-block histogram of native log-odds (64 bins on
  [-24, 8]); a 4 x 4 grid of normalized query positions per block. Metadata:
  role, sigma (mixed-sigma batches are rejected), token counts, grid, applied
  offset, operator, route, the execution the evaluation would use without
  the measurement, and the route of every measured block against it
  (`operator`, `measurement_only`, or `rerouted_operator` where
  `execution = auto` would run the operator through its backend). Reductions accumulate in FP64 chunk by chunk; the histogram and
  spatial grid use no global floating-point atomics; one device-to-host
  transfer per evaluation after the pass.
* **Diagnostics parity.** With no rerouted block, diagnostics do not change
  the output (bitwise on the fixture, also for the anchored fast path and
  together with the pass diagnostics). A rerouted block computes partition
  recombinations instead of its backend's kernel (and with
  `partitioned_int8` an INT8 image partition), so its output, and every later
  block's input, can differ: on the fixture by about 3e-6 for a selection
  that corrects one of three blocks, and by about 6e-6 for an undecomposed
  contrast under `execution = auto` on a route that is not exact dense.
  Records list these blocks.
* **Experiment identity.** Records of different probe invocations or sampler
  passes are never fitted together; probe records carry fingerprints of the
  conditioning, reference and source latent. Checkpoint and LoRA weights are
  not fingerprinted, so pooling archives across experiments (for a
  calibration over several prompts) needs model and patch provenance first.
* **Resolution compensation** (`resolution_compensation = beta`,
  `resolution_reference = planner | fixed_tokens`): text-key offset
  `beta log(N / N_ref)` for image queries in every block of every in-window
  evaluation, shared by the positive and every text-reference partition,
  added to the `text_attention_gain` offset (verified bitwise equal to the
  matching gain on the fixture). The composed offset is bounded per block.
  `N` is the evaluation's actual image-token count after patch padding;
  `N_ref` the planner's token count of the same run, so the planner offset
  is 0 by construction and the planner is never re-routed (verified
  bitwise). An evaluation whose offset is 0 and that has no other operator
  returns before any kernel is resolved. Text queries are unchanged.
* **Stage overrides** (`Krea 2 ASAG Stage Override`): replace the sigma
  window, `refinement_strength_scale` and/or `beta` of intermediate, final or
  both refinement roles; the planner keeps the shared settings. The
  first-handoff experiment widens the window of the role's own settings.
* **Resolution probe** (`Krea 2 ASAG Resolution Probe`): matched-state
  measurement, one evaluation per (grid scale, sigma, seed) of a shared
  completed latent with the production model and conditioning, in two
  modes: `native_attention` (every ASAG operator neutral; native
  text/image competition, no reference stream) and `production_asag` (the
  connected operator at stage multiplier 1; reference streams and the
  delivered correction are measured). The analysis separates records with
  different provenance, takes `beta` quantiles over `beta` itself, excludes
  empty spatial cells, and fits slopes of the reference statistics and of
  `log correction_rms`.

Candidate B (calibrated per block/head/sigma exponents) and candidate C
(token- or head-selective, matched-prompt concept reinforcement) are not
implemented: both need the measurements above to be justified. The existing
concept branch and `matched_prompt` preset already provide the
matched-prompt path for C.

## 7. Qualification protocol (real checkpoint)

**Reproducibility first.** Fix the effective seed and the fully expanded
positive conditioning (a wildcard or seed-generator upstream of the sampler
must not re-roll between arms), keep prompt, LoRAs and planner settings
identical, and confirm from the saved planner latent that the planner output
is bitwise identical across arms. The refinement policy may choose a
different restart sigma ladder when the intermediate image changes: record
the evaluated sigmas of every pass (pass log); if they differ between arms,
repeat the comparison with a fixed ladder before attributing a difference to
attention alone.

**Phase 1 - four matched generations (factorial, diagnostics off).** Keep the
production ASAG settings; insert a Stage Override (`refinement`) between ASAG
Settings and the sampler. Use the same `beta` in both compensated arms.

| Arm | Refinement window | `resolution_compensation` |
|---|---|---|
| A baseline | 1.0 -> 0.5 | 0 |
| B compensation | 1.0 -> 0.5 | 1.0 |
| C coverage | 1.0 -> 0.0 | 0 |
| D both | 1.0 -> 0.0 | 1.0 |

With `beta = 1` and the planner reference the text-odds gain is the area
ratio to the planner (for a 2 MP planner: about 3.16x at 6.3 MP, 10x at
20 MP). It multiplies odds, not the attention output or the ASAG strength.
Keep resolution diagnostics off for image comparisons (they can re-route
blocks; see section 6).

**Phase 2 - minimal attention probe.** On the failing seed's completed
planner latent: scales `1.0,1.778,3.162`, the two refinement sigmas the
baseline log shows (one inside, one below the original window), 1 seed;
`measurement = native_attention` and, separately, `production_asag` with the
production settings. Prefer `execution = partitioned` (exact image LSE) where
memory allows. Read `beta` and its spread, the `lme_image` and `lse_text`
slopes, the spatial grid, and in the production run the reference
mass-difference and `correction_rms` slopes. Extend to more seeds and every
evaluated sigma once a signal justifies it; calibrated `beta` values are a
later arm, not part of the factorial.

**Scoring.** Attribute retention conditional on planner success, and
unconditional success (for an eye state: eye aspect ratio from facial
landmarks; separate closure from squint, occlusion and malformed eyes);
identity and composition against the planner; anatomy and texture; seed
diversity; wall time and peak allocation. Global CLIP-type scores are
secondary.

**Reading the factorial.** B and D over A and C indicate that more text
influence during refinement helps; C over A, coverage; an interaction (D
only) both. None of these alone identifies the mechanism (section 5,
interpretation limits); the probe and, if warranted, the fixed-Q/K
experiment do. No arm helping points to the handoff (F3 a/b) or to a
non-cardinality mechanism; the existing first-handoff experiment separates
the two handoffs.

## 8. Reassessment once evidence exists

* If `beta = 1` helps but over-guides (duplication, anatomy), the next arm
  is `beta = 0.5`, not abandoning compensation.
* If compensation restores attributes, test it without the refinement
  contrast (Stage Override `strength_scale 0`, `resolution_compensation`
  kept): compensation acts independently of the contrastive strength, and
  if native rebalancing carries the effect, the reference stream (and its
  cost) may be unnecessary in the refinement passes. The production ASAG
  strength 2.0 may likewise be partly compensating dilution.
* If the fixed-Q/K experiment shows positional drift (H3), raw token-count
  compensation is the wrong correction: image-to-text position scaling
  becomes the leading candidate.
* If `correction_rms` falls with `N` while masses are restored, the bound or
  the projection, not the attention balance, limits the delivered guidance.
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
partition record). Diagnostic overhead on a GPU is unmeasured: at about
78,000 image tokens, 48 heads and 28 blocks every measured evaluation reduces
about 10^8 (token, head) samples per statistic; the reductions run on the
device without host synchronization, but their cost relative to the
attention itself must be measured before long campaigns. The compensation is
uniform over text tokens and blocks; it cannot target an attribute and also
raises attention to template or register tokens.
