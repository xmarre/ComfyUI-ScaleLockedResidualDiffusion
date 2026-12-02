# High-resolution handoff: noise contract, history and displaced contours

This document records what the source and executable tests establish about
the two handoffs of a Krea 2 trajectory ladder, the composition-lock
release inside the first high-resolution stage and the completed-latent
restart of every later stage, and what still needs production evidence.
CPU tests use a tiny random Krea 2 model and synthetic fixtures; none of
them measures image quality.

## Artifact classes

Three classes of high-resolution artifacts are kept separate because their
causes need not be the same:

1. **Displaced duplicate contours**: a faint second outline offset from an
   object boundary. Reported with SA-Solver and with ER-SDE.
2. **Texture homogenization**: distinct planner textures become blended or
   generic.
3. **Physically incoherent additions**: new fragments along otherwise clean
   boundaries.

## Confirmed: completed-latent restart noise was coupled to the source

**Violated invariant.** A completed-latent restart re-noises a finished
image: `x = (1 - sigma) * source + sigma * noise_scale * noise`. As a forward
corruption, `noise` must be independent of `source`. With
`restart_noise=coupled` (the previous behavior, still the default), each
restart stage's noise is lifted with `build_patch_coupled_noise` from the
previous stage's noise. That noise generated the completed source, and the
lift preserves it as the normalized group sums of the new field. The
restart noise therefore has a valid Gaussian marginal but is statistically
dependent on the source it corrupts. Stochastic SA-Solver and ER-SDE
increments of restart stages were also regenerated from the run's stream at
the same absolute steps, so they repeat the coarse increments the first
stage consumed.

The coupling is intended for the first trajectory stage, which continues
the planner's trajectory. `planner_final_img2img` already draws fresh
restart noise for the same reason (`_img2img_root_seed`, `_img2img_sde_seed`).
The ladder did not make this distinction.

**Correction.** `restart_noise=independent` gives every restart stage a fresh
deterministic root (`_img2img_root_seed(seed, stage)`), lifted with the
stage's own patch-coupled spatial construction, and a stage-local increment
stream (`_img2img_sde_seed(seed, stage)`). The first stage, the completed
sources, the adaptive restart decisions and all solver equations are
unchanged. The default stays `coupled` until production comparisons qualify
the change; the intended migration is to make `independent` the default
once they do.

**Evidence** (`tests/smoke_krea2_restart_noise.py`):

| Measurement | coupled | independent |
|---|---:|---:|
| Correlation of restart noise with a source carrying the stage noise through the patch structure | 0.49 | 0.01 |
| Same, through bilinear enlargement | 0.22 | 0.02 |
| Same-step increment correlation, first stage vs restart | 0.22 | 0.01 |

Both modes have unit-variance, uncorrelated restart noise. Independence is
guaranteed by construction (separate seeds); the correlations are single
measurements on a tiny model, whose own completed source correlates only
0.04 with the coupled noise. How strongly a trained model's completed
source depends on its generating noise, and whether removing the coupling
improves images, requires production comparison.

The restart stage itself equals a stock native ComfyUI `CFGGuider` call on
the same start latent, noise, sigmas, solver options and increments
(bitwise, for SA-Solver deterministic and stochastic, Euler and ER-SDE).

## History at the composition-lock release: not a correction

Inside the first stage the solver integrates the locked prefix from resized
planner predictions and continues with native predictions after the release
without a history boundary. The native coefficients reproduce exactly on
the Krea 2 7-step `simple` schedule (release sigma 0.558266342, predictor 3,
corrector 4):

| Update at the release | state | older prediction | latest prediction |
|---|---:|---:|---:|
| Predictor into the release sigma | 0.793929061 | −0.124183947 (planner) | 0.330254886 (planner) |
| Corrector at the release sigma | 0.793929061 | 0.092316174 (planner) | 0.113754766 (native) |

Effective orders fall near the end of the schedule. For predictor 3 /
corrector 4 the predictor orders are 1, 2, 3, 3, 2, 1 and the corrector orders
2, 3, 4, 3, 2. For predictor 1 / corrector 4 the corrector still mixes up to
four predictions. With corrector 0 there is no history at all.

A history boundary was evaluated with bitwise-validated replicas of native
`sample_sa_solver` and `sample_er_sde`. The boundary accepts the exact state
at the release, discards older predictions (ER-SDE: the stored prediction
and divided difference) and skips the correction spanning the previous
interval. In a displaced-contour fixture the release state is identical
with and without the boundary. In that fixture, planner predictions put a
boundary at one position and native predictions put it 6 samples away:

| Solver | denoiser keeps 0% of its input | keeps 50%: secondary/primary contour, continuous | with history boundary |
|---|---|---:|---:|
| SA-Solver 3/4 | no secondary contour | 0.49 | 0.55 |
| SA-Solver PECE 3/4 | no secondary contour | 0.37 | 0.45 |
| SA-Solver 1/0 | no secondary contour | 0.55 | 0.55 |
| ER-SDE stage 3 | no secondary contour | 0.37 | 0.54 |

Findings:

- The output of a stage ending at sigma 0 is the last prediction, for both
  solvers. Solver history cannot by itself put a second contour in the
  output. A second contour survives only if the denoiser keeps part of the
  boundary present in its input state.
- The state at the release contains only the planner field. Every
  configuration and both solver families carry it into the native portion,
  because the state is the integral of the locked prefix.
- History across the release pulls the state toward the native field
  (SA-Solver correction, ER-SDE divided differences). Removing it leaves
  more of the planner boundary, not less. A history boundary is therefore
  not implemented. Native ComfyUI also exposes no interface for it, and
  splitting the stage into two calls changes the prefix's end-of-schedule
  order reduction and so the release state.

This makes a disagreement between the planner field carried in the release
state and the native high-resolution interpretation the leading common
hypothesis for displaced contours with both solver families. Whether a
trained Krea 2 model's native predictions at the release are displaced
relative to the planner field is not established; it needs the
production captures below.

## Ruled out by audit

- **Planner anchors:** locked predictor requests receive the resized
  predictor anchor of the matching step; PECE correction requests receive
  the corrected-state anchor; released steps receive no substitution;
  anchors are cloned, not aliased.
- **Spatial registration:** anchors and completed sources are resized
  bilinearly with `align_corners=False`. Edge positions survive 176→318,
  318→572 and 12→16 within 0.02 latent pixels.
- **Final output:** `final_output.latent` is the completed sampler result.
  For PECE the final step returns the corrected-state prediction.

## Hypotheses that need production evidence

- **Release-field disagreement** (above), common to both solver families.
- **Guidance discontinuity:** with a NAG sigma window ending near the lock
  release, planner predictions in the locked prefix are guided and native
  predictions after it are not.
- **Coupled restart noise:** may contribute to texture homogenization and
  incoherent additions. Restart noise aligned with the noise that shaped the
  completed source's fine structure is a systematic, not random, corruption.
- **Solver-specific additions:** a fresh deterministic SA-Solver restart step
  is the flow Euler step (from 0.346275 to 0.180792: 0.522105263·x +
  0.477894737·prediction). Default ER-SDE uses 0.505227567·x +
  0.488928109·prediction + 0.045596689·increment. Even with `s_noise=0`,
  ER-SDE keeps these weights, so its difference from SA-Solver is not only
  stochastic.

## Production comparison procedure

Use the production workflow unchanged except for the listed input. Enable
`handoff_diagnostics=log_and_save_latents` only for capture runs, because
diagnostics distort timing.

1. **Restart noise (Experiment A).** Run `restart_noise=coupled` and
   `independent`. The planner, `stage0_completed`, `stage1_source_resized`
   and the logged restart decision must be identical; `stage1_step000_state`
   differs only by noise. Compare `stage1_completed` / `final_output` and the
   node output. Repeat with the final sampler set to `er_sde`.
2. **Locate where a duplicate contour first appears.** For one
   affected image, decode and compare the same crop of:
   - `planner_final`;
   - the last locked prediction and the first released predictions
     (`stage0_evalNN_locked_*_prediction`, `stage0_evalNN_predictor_*`, and
     for PECE `*_correction_*`);
   - `stage0_completed` and `stage1_source_resized`;
   - the restart evaluations (`stage1_evalNN_*`);
   - `final_output`.

   A duplicate whose position matches the planner's boundary, scaled to
   the stage grid, while the first native prediction places it elsewhere,
   supports release-field disagreement. A duplicate first visible after the
   restart points to the restart.
3. **Guidance control.** Repeat the capture run with NAG disabled. This is a
   diagnostic control, not a setting recommendation.

Every saved `_input` is the state that entered the denoiser, `_prediction`
its output, and `stageN_completed` the integrated sampler result. The
restart noise is recoverable as
`(process_latent_in(step000_state) - (1 - sigma) * process_latent_in(source_resized)) / (sigma * noise_scale)`.
