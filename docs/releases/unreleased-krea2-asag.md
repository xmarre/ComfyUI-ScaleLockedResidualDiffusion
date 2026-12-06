# Krea 2 Adaptive Semantic Attention Guidance (ASAG)

## New

- **Krea 2 ASAG Settings (Scale-Locked)**: attention-level guidance inside the
  native Krea 2 blocks at CFG 1.0, connected to the new optional `asag` input
  of `Krea 2 Turbo Flow-Aligned Regenerate`. The input is a socket appended
  after all widgets; saved widget values keep their slots.
  - References `image_only`, `zero_conditioning`, `provided_conditioning`;
    optional concept contrast (`concept_conditioning`, `concept_strength`).
  - Normalizations `correction_l1`, `correction_l2`, `legacy_nag`, `none`;
    `correction_limit` bounds the correction relative to the baseline.
  - Exact text-attention odds rebalancing (`text_attention_gain`) through
    partitioned attention with log-sum-exp recombination.
  - Parallel/orthogonal projection of the correction; text-stream residual
    amplification (off by default).
  - Block (`block_selection`, zero-based native indices with multipliers),
    sigma (`sigma_schedule`) and stage (`stage_scope`,
    `refinement_strength_scale`) scheduling.
  - Presets `legacy_nag`, `direct_semantic` (default), `semantic_rebalance`,
    `projected_semantic`, `advanced`. The resolved configuration is logged.
  - Optional on-device diagnostics, logged once per pass.
- **Krea 2 ASAG Apply (Native Sampling)**: the same operator on a patched
  model for stock ComfyUI samplers.

ASAG and `nag_enabled` are mutually exclusive. The `legacy_nag` preset with a
zero negative reproduces NAG bit for bit.

## Changed

- NAG (and ASAG) sigma windows are compared in FP32. A window edge that
  equals an evaluated sigma up to double-precision round-off (for example
  `nag_sigma_end = 0.5000000000000001` and an evaluated sigma of 0.5) now
  includes that evaluation. With `planner_final_img2img` and a scope that
  includes refinement, a window ending at the img2img start sigma now guides
  the first evaluation of each refinement pass. Use
  `nag_stage_scope = planner_only` to guide only the planner.

## Compatibility

- Existing workflows are unchanged unless their NAG window edge matches an
  evaluated sigma as described above.
- ModeExplorer and Spectrum need no changes beyond their NAG-capable releases.
  Non-constant ASAG schedules report a per-evaluation guidance regime so that
  Spectrum resets its forecast history instead of extrapolating across it.
- With Sol-Krea2, ASAG supports backend execution with one text reference and
  no rebalancing.

See [Krea 2 ASAG](../krea2-asag.md).
