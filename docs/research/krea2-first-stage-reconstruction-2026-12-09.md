# Independent first-stage reconstruction in the Scale-Locked Krea 2 ladder

Status: implementation and execution checks complete; real-checkpoint
protocol below not yet run. Nothing here establishes image quality.

## 1. Question

A completed-planner first-stage source (`first_stage_source =
completed_planner_*`) can carry semantic content that the planner forms after
the composition-lock release into the high-resolution ladder. With a late
release (a low `composition_lock_sigma`), it can also carry the planner's
low-resolution rendering: soft edges, doubled outlines, smudged texture. The
first stage then has to turn an enlarged low-resolution image into a
high-resolution one. This record asks why it may fail to, and which of three
mechanisms limits it:

* **H1 — integration deficit.** The first stage has too few intervals to
  reconstruct detail from the forward-noised source.
* **H2 — inadequate enlargement.** Bilinear enlargement produces a source
  whose spatial-frequency content the first stage cannot correct at its
  start sigma (blur that reads as signal, interpolation geometry).
* **H3 — insufficient reconstruction freedom.** The start sigma is too low:
  the source is re-noised too little for the denoiser to replace its
  low-resolution structure.

## 2. Source findings

* **F1 — budget tied to the planner suffix.** With the Euler first-stage
  sampler the first stage reaches the release in closed form, then runs
  `sigmas[release:]`: its interval count is the planner schedule's suffix
  below `composition_lock_sigma`. With 10 `simple` steps (Krea 2 shift
  1.15) and a lock of 0.40 the release sigma is 0.259758 and the suffix is
  one interval. `highres_min_step_fraction` cannot add intervals there:
  the adaptive policy restarts at or below the release and keeps the release
  knot when two or fewer schedule intervals remain below it
  (`no_shorter_two_step_suffix`). Only `restart_stage_steps` adds intervals,
  and only to the later stages.
* **F2 — bilinear completed-planner enlargement.** The completed-planner
  source is resized with the bilinear interpolation used for planner
  predictions, not the configured `latent_upscale_method` that every later
  stage uses for its completed-latent handoff.
* **F3 — the coupling is inherited, not needed, on the Euler zero-lock
  path.** The first stage follows the planner grid because the trajectory
  handoff was defined on it: native multistep solvers replay the locked
  prefix with their history, and band locks read planner predictions at
  planner sigmas. With the Euler first-stage sampler and zero coarse and mid
  lock strengths, the clean source is computed in closed form, the planner
  anchor wrapper is the identity below the release, and noise is added once
  at the first knot. Nothing after the first knot needs a planner knot, so
  an independent grid from the same start sigma is valid there and only
  there; the other configurations are rejected.

## 3. Implementation

All three controls default to off, are appended optional widgets (saved
workflows keep their widget slots) and are forwarded only when not at their
default, so existing calls are unchanged.

* `first_stage_steps = N`: the first stage runs N intervals uniform in flow
  time from its unchanged start sigma (the release sigma unless
  `first_stage_start_sigma` is set) to 0. The planner, clean source, forward
  noise, initial state and first knot are bitwise unchanged; no noise is
  added. ASAG/NAG windows and pass ramps see the executed knots. Later
  adaptive stages restart from the changed output; their decisions are logged
  and may differ.
* `first_stage_upscale = configured`: a completed-planner source is enlarged
  by `latent_upscale_method` (for example SesquiLSR Wan 2.1). At blend 1 the
  enlarged output-space latent is the clean source; at blend 0 the upscaler
  does not run; in between the blend is in the internal latent space
  (experimental). One enlargement per generation; inactive (and logged)
  with the trajectory source, blend 0 or an `interpolate` upscale method.
* `first_stage_start_sigma = s`: a completed-planner first stage at blend 1
  with `first_stage_steps > 0` starts at `s` instead of the release sigma,
  with the same noise tensor. The composition lock, the planner, the
  trajectory clean state and the bound on later adaptive restart sigmas (the
  release sigma) are unchanged: release, first-stage start sigma, the
  downstream restart domain and per-stage budgets are separate quantities.
  Rejected for the trajectory source (defined only at the release) and for
  partial blends (which contain it).

Precedence: `first_stage_source` selects the clean source;
`first_stage_upscale` its enlargement; `first_stage_blend` the mix;
`first_stage_start_sigma` the first knot; `first_stage_steps` the interval
count below it. `restart_stage_steps`, `restart_noise` and
`highres_min_step_fraction` keep acting on later stages only.

**Budget versus noise selection.** `highres_min_step_fraction` raises the
restart sigma to buy intervals from the schedule: it couples integration
budget and re-noising. `restart_stage_steps` and `first_stage_steps` set the
interval count at a fixed start sigma. Neither default was changed.

**Diagnostics.** With diagnostics on, an Euler first stage logs a
`Krea 2 first-stage diagnostics` record (source, blend, enlargement and its
host time, release and start sigma, grid, requested count and solver,
planner-substituted and native interval counts,
planner suffix, noise provenance, clean-start RMS and its spectral power
fraction above the planner grid's Nyquist frequency) and, with saving on,
writes `stage0_clean_start.latent`, the clean latent the first stage noises.

## 4. Protocol (real checkpoint)

Fixed in every arm: `regeneration_mode = trajectory_auto`, `stage_planning =
auto_two_passes`, 10 steps, Euler, `simple` scheduler, the same prompt,
seed, checkpoint and LoRAs, the same ASAG settings with refinement
compensation 0, `restart_noise = independent`, `latent_upscale_method =
sesqui_wan21`, `composition_lock_sigma = 0.40`, `first_stage_source =
completed_planner_independent_noise`, `first_stage_blend = 1`,
`restart_stage_steps = 2`, `first_stage_start_sigma = 0`. Change nothing
else.

**Experiment 1 — 2×2 (H1 × H2).**

This configuration is a controlled regime for the adaptive mode. With
10 `simple` steps and a 0.40 lock only one planner interval remains after
the release (0.259758), so the later adaptive restart necessarily keeps the
release knot (`no_shorter_two_step_suffix`) whatever the first stage
produces, and `restart_stage_steps = 2` fixes its grid at
`0.259758, 0.142529, 0`. With independent restart noise the final stage's
noise is drawn from its own root. All four arms therefore share the
planner, the stage sizes, the first-stage noise and start sigma, and the
final grid and noise; they differ only in the first stage's enlargement and
interval count (and, through them, in the completed intermediate the final
stage restarts from). `trajectory_auto` itself is unchanged; another step
count or lock can leave more intervals after the release and let the
adaptive restart differ between arms, and then the comparison is end to
end. Check the `trajectory_auto restart` lines (`no_shorter_two_step_suffix`
in every arm) before reading the result as controlled.

| Arm | `first_stage_upscale` | `first_stage_steps` | First stage | Final stage |
|---|---|---|---|---|
| A0 | `interpolate` | 0 (one interval) | bilinear, 1 | 2 |
| A1 | `interpolate` | 4 | bilinear, 4 | 2 |
| A2 | `configured` | 0 (one interval) | learned, 1 | 2 |
| A3 | `configured` | 4 | learned, 4 | 2 |

Endpoints: completed planner (must be identical in all arms), the first
stage's clean start (`stage0_clean_start`, one measurement run per arm with
`handoff_diagnostics = log_and_save_latents`), its predictions, the
intermediate output, the enlarged final-stage source, the final image; the
localized attribute, double outlines, blur, smudging, identity and
composition. Read every arm's `Krea 2 first stage` and `trajectory_auto
restart` lines: when the final-stage grid differs between arms, report the
comparison as end to end (source plus the schedule's response). Main effects:
A1 + A3 − A0 − A2 (budget), A2 + A3 − A0 − A1 (enlargement); interaction
A3 − A2 − A1 + A0.

**Experiment 2 — budget curve.** Only if Experiment 1 shows a budget effect:
`first_stage_steps` 2, 4, 6 with the better enlargement.

**Experiment 3 — start sigma (H3).** With the best Experiment 1 arm:
`first_stage_start_sigma` around the release (0.26), between the release
and the planner's earlier knots (0.35, 0.44), and the baseline (0). Higher
values trade preservation of the attribute for reconstruction freedom; read
both.

Diagnostics-off runs for timing; one model warm-up run before timing.
Classify each pair as preservation, loss, recovery or failure; blind the
comparison.

## 5. Interpretation and next directions

* H1 is supported if the budget main effect removes doubling and blur
  without losing the attribute; H2 if the enlargement main effect does; H3
  if only a raised start sigma does, at a measured preservation cost.
* If none is supported, the artifacts are not a reconstruction-capacity
  problem of the first stage. The next directions, in order: concept-
  selective guidance (preserve the attribute through ASAG concept
  references while starting from the trajectory source), frequency-selective
  corruption (re-noise only the band above the planner's Nyquist frequency),
  spatially selective reconstruction. Each needs a literature and source
  review before implementation.

## 6. Limits

The unit tests and the tiny random-weight CPU smoke establish the grid,
invariants, call counts, rejections and the real learned-upscaler dispatch.
They establish nothing about image quality, the production checkpoint,
GPU kernels or speed. The enlargement time is host-side and not
synchronized; use `stage_profiling` for device-synchronized stage timing.
