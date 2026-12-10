# Krea 2 Adaptive Semantic Attention Guidance (ASAG)

## New

- **Krea 2 ASAG Settings (Scale-Locked)**: attention-level guidance inside the
  native Krea 2 blocks at CFG 1.0, connected to the new optional `asag` input
  of `Krea 2 Turbo Flow-Aligned Regenerate`. The input is a socket appended
  after all widgets; saved widget values keep their slots.
  - References `image_only`, `zero_conditioning`, `provided_conditioning`;
    optional concept contrast (`concept_conditioning`, `concept_strength`).
  - Normalizations `correction_l1`, `correction_l2`, `legacy_nag`, `none`;
    `correction_limit` bounds the correction relative to the baseline, for
    every finite row (norms that would overflow or underflow in FP32 are
    computed from exactly power-of-two-scaled rows).
  - Exact text-attention odds rebalancing (`text_attention_gain`) through
    partitioned attention with log-sum-exp recombination, or
    (`execution = backend_key_bias`) through Comfy Kitchen INT8 with a compact
    additive text-key bias.
  - Content/competition decomposition of text-reference contrasts
    (`content_strength`, `competition_strength`; exact at 1/1). The
    competition coefficient `p - q` is computed without subtracting rounded
    masses, so it keeps its FP32 relative accuracy for nearly equal masses.
  - Experimental `competition_basis = positive_anchored`: content
    `q (T - R)` and competition `(p - q)(T - I)`, which sum to the same
    exact contrast. Its competition term contains no reference value output.
    The default `symmetric` basis is unchanged.
  - Experimental `competition_basis = continuous` with `competition_anchor`
    `a` (0.5 to 1, default 0.75; `concept_competition_anchor` for an
    independent concept operator): content `((1-a)p + aq)(T - R)` and
    competition `(p - q)(aT + (1-a)R - I)`, which sum to the same exact
    contrast for every `a`. `a` = 0.5 and 1 run the existing `symmetric` and
    `positive_anchored` arithmetic bitwise. One continuous reference at
    strength `u + v` and anchor `(u + v/2)/(u + v)` equals, in exact
    arithmetic, competition-only anchored (weight `u`) plus symmetric
    (weight `v`) references on the same conditioning, with one reference
    stream instead of two. The two anchor widgets follow the other operator
    widgets; saved workflows load with 0.75, which no existing basis reads.
  - Independent concept operator (`concept_decomposition = independent`,
    `concept_competition_basis`, `concept_content_strength`,
    `concept_competition_strength`). The default `inherit` keeps the concept
    contrast on the global operator. The global and concept contrasts share
    one image-key partition per block. With global `strength` 0, non-neutral
    global weights are dormant and accepted, so a concept operator can be
    studied alone. The new widgets follow the
    conditioning sockets; existing widget slots and saved workflows are
    unchanged.
  - Per-reference diagnostics: signed `p - q` statistics, component RMS,
    the other basis's competition direction for comparison, the weighted
    correction of each reference, their joint cosine and RMS ratio, and (for
    anchored competition) the range of the extrapolated mixture coefficient;
    for the continuous basis both endpoint directions and the ranges of the
    image, positive and reference mixture coefficients.
    All are measured before projection and bound.
  - Parallel/orthogonal projection of the correction with separate weights
    for expansive and contractive parallel components
    (`expansive_retention`, `contractive_retention`); text-stream residual
    amplification (off by default).
  - Block (`block_selection`, zero-based native indices with multipliers
    0–10), sigma (`sigma_schedule`) and stage (`stage_scope`,
    `refinement_strength_scale`) scheduling, resolved into a validated
    per-block operator plan. Stages whose operator is an identity install
    nothing.
  - Presets `legacy_nag`, `direct_semantic` (default), `semantic_rebalance`,
    `projected_semantic`, `matched_prompt`, `advanced`. The resolved
    configuration is logged.
  - `execution = partitioned_int8` (opt-in): partitioned execution whose
    image-key partition uses Comfy Kitchen INT8 attention with log-sum-exp
    output, so the quadratic attention work of a guided block matches one
    native block on the INT8 route. Every text-key partition stays exact, so
    the competition coefficient `p - q` keeps its sign and changes by at most
    a factor `exp(|e|)` for an image-LSE error `e` at fixed text LSEs in real
    arithmetic. The competition term itself
    also carries the INT8 error of the image output, so its direction is not
    preserved where `(T + R)/2 - I` is small. It needs a Comfy Kitchen build
    with `int8_attention(..., return_lse=True)` on CUDA and a supported
    attention scale (`[1e-12, 1e38]`), and is qualified at first use against
    FP64 under a separate quantized contract, including the selected text
    kernel and on-device hybrid correction against an independent oracle. When unavailable it is an error, never a silent fallback.
    `auto`, the presets and saved workflows never select it.
  - `anchored_fast_path` (default `off`; last widget, saved workflows load
    `off`): for text references whose operator is positive-anchored
    competition only (also `continuous` at anchor 1), under `partitioned`
    or `partitioned_int8`, the reference's image-query partition computes
    only its log-sum-exp (Triton online LSE on CUDA, value-free FP32 score
    reduction on CPU, qualified against FP64 and paired with the selected
    full-output kernel, whose common LSE error the original `p - q` cancels), and the
    competition term reuses the baseline's `T - I` with bitwise-identical
    arithmetic. `auto` falls back to the full-output partition, logged once;
    `required` fails instead; `lse_only` and `arithmetic_only` enable one
    part each for A/B measurement. Other operators, diagnostics, the
    image-key and text partitions and the reference text rows are unchanged.
    New counters `reference_lse_only_calls`, `reference_full_output_calls`
    and `shared_direction_terms`; the partitioned execution log line now
    names the image-key kernel and marks INT8 as approximate. GPU time and
    memory effects are not measured yet.
  - Route-aware attention: each block's effective route (override, per-block
    preference or global function) determines the call layout (square-only
    and order-sensitive routes are respected); `execution = auto` keeps the
    selected route unless the operator needs partition statistics.
  - Every scalar setting is validated against its widget range, also for
    linked inputs. Partition statistics (and partitioned execution) are used
    only where an active operator consumes them.
  - Optional on-device diagnostics, logged once per pass; each value is
    averaged over its own population, and quantities that `backend_key_bias`
    does not measure are reported as unmeasured.
- **Krea 2 ASAG Apply (Native Sampling)**: the same operator on a patched
  model for stock ComfyUI samplers, with per-call witnesses. An identity
  operator returns the input model unchanged. Each sampling call re-checks the
  installation and its companions and rejects patches added after the node
  before the first model evaluation.

ASAG and `nag_enabled` are mutually exclusive. The `legacy_nag` preset with a
zero negative reproduces NAG bit for bit.

## Changed

- NAG and ASAG stage selection adds `intermediate_only`,
  `planner_and_intermediate` and `final_only`. Existing scope values, solver
  routing, Spectrum stage labels and widget slots are unchanged. A missing
  selected diffusion stage is rejected before sampling.
- Single-component content/competition guidance avoids computing the unused
  component when diagnostics are disabled; the weighted operator is unchanged.
  This reduces feature arithmetic/temporary storage, not attention calls.

- NAG (and ASAG) sigma windows are compared in FP32. A window edge that
  equals an evaluated sigma up to double-precision round-off (for example
  `nag_sigma_end = 0.5000000000000001` and an evaluated sigma of 0.5) now
  includes that evaluation. With `planner_final_img2img` and a scope that
  includes refinement, a window ending at the img2img start sigma now guides
  the first evaluation of each refinement pass. Use
  `nag_stage_scope = planner_only` to guide only the planner.
- NAG on token-block quantized or approximate routes (global SageAttention,
  per-block Comfy Kitchen INT8 or Sol attention) now evaluates the negative
  context in the native `[negative text | image]` order, as explicit overrides
  already did. Results on those routes can differ from the previous release
  by the backend's quantization or sparsity grouping; this costs one copy of
  the image Q/K/V during the negative call. Dense PyTorch dispatch is
  unchanged.
- NAG and ASAG reject ComfyUI's Model Sparse Attention (BlockSparseAttention)
  node and multi-GPU work splitting before sampling.
- The planner sigma-window check runs whenever the planner is the only active
  stage, not only for `planner_only`. For example, `all` with
  `planner_final_upscale_only` and a window that misses every planner sigma
  (or weights all of them 0) is rejected before sampling. Before, the planner
  pass ran and the run then failed because nothing was guided.

## Compatibility

- Existing workflows are unchanged unless their NAG window edge matches an
  evaluated sigma, or they use NAG on one of the quantized routes above.
- ModeExplorer and Spectrum need no changes beyond their NAG-capable releases.
  Non-constant ASAG schedules report a per-evaluation guidance regime so that
  Spectrum resets its forecast history instead of extrapolating across it.
- With Sol-Krea2, ASAG supports backend execution with one snapshotted text
  reference and no rebalancing or decomposition.

See [Krea 2 ASAG](../krea2-asag.md).

### Experimental Spark image-key partitions

`partitioned_spark` uses grouped Spark image attention with a composable
normalizer on eligible guided blocks. The qualified dense INT8 path is used
outside Spark's image-token threshold, sigma window or kernel eligibility.
The stage log and run provenance report actual image partition calls and
fallback reasons. Positive text queries under a Spark override use one
rectangular dense call. Text and reference key partitions remain exact.
