# Krea 2 Normalized Attention Guidance

## New

`Krea 2 Turbo Flow-Aligned Regenerate` adds Normalized Attention Guidance
(NAG), which uses the existing `negative` input as a negative prompt at CFG 1.0.

- New widgets, appended after all existing ones: `nag_enabled` (default off),
  `nag_scale` (phi, 3.0), `nag_tau` (2.5), `nag_alpha` (0.25),
  `nag_stage_scope` (all), `nag_sigma_start` (1.0), `nag_sigma_end` (0.0).
- `nag_scale` is the extrapolation amount phi; other implementations that name
  the positive coefficient `nag_scale` use phi + 1.
- NAG runs inside the native Krea 2 blocks with one shared image stream and
  the block's own attention backend. Composition-locked steps still skip the
  model.
- Unsupported combinations (CFG other than 1.0, regional/timestep-ranged or
  multi-entry negative conditioning, ModeExplorer, Diff-Aid and other
  attention patches, reference latents) are rejected with an explanation.
- Per-pass log lines report native and NAG evaluations; a run fails if NAG
  could not reach every block or guided no evaluation.

## Compatibility

Disabled NAG does not change sampling. Saved widget values and connections
remain valid. Spectrum forecasting with NAG requires the Spectrum Krea 2
version that qualifies NAG; older versions fall back to native evaluation and
log the reason.

## Validation status

CPU integration tests with real ComfyUI verify the equations against an
independent reference, the shared-image invariants, stage scope, sigma window,
model call counts and cleanup. Image quality, speed and memory on the real
checkpoint and GPU attention backends are not yet validated.

See [Krea 2 NAG](../krea2-nag.md).
