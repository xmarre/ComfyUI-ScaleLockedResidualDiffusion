# High-resolution handoff: noise contract, accumulated geometry and displaced contours

This document records what the source and executable tests establish about
the two handoffs of a Krea 2 trajectory ladder: the composition-lock release
inside the first high-resolution stage, and the completed-latent restart of
every later stage. It also records what still needs production evidence. The
CPU tests use a tiny random Krea 2 model and synthetic fixtures. None of them
measures image quality, and none establishes how a trained Krea 2 denoiser
behaves.

## Artifact classes

These classes are kept separate because their causes need not be the same:

1. **Displaced duplicate contours.** A faint second outline is offset from
   an object boundary. Reported with SA-Solver and with ER-SDE, including
   first-order ER-SDE (`er_sde_max_stage=1`), so higher-order prediction
   history is not necessary for it. More schedule steps can weaken the
   visible outline while leaving malformed detail along the same boundary.
2. **Texture homogenization.** Distinct planner textures become blended or
   generic.
3. **Physically incoherent additions.** New fragments appear along
   otherwise clean boundaries.

## Confirmed defect: completed-latent restart noise was coupled to its source

**Violated invariant.** A completed-latent restart re-noises a finished image:
`x = (1 - sigma) * source + sigma * noise_scale * noise`. As a forward
corruption, `noise` must be independent of `source`.

With `restart_noise=coupled` (previous behavior, still the default), each
restart stage lifts its noise with `build_patch_coupled_noise` from the
previous stage's noise. That noise generated the completed source, and the
lift preserves it as the normalized group sums of the new field. The restart
noise therefore has a valid Gaussian marginal but is statistically dependent
on the source it corrupts. Stochastic SA-Solver and ER-SDE increments of
restart stages were also regenerated from the run's stream at the same
absolute steps. The coupling is intended for the first trajectory stage,
which continues the planner's trajectory. `planner_final_img2img` already
draws fresh restart noise for the same reason; the ladder did not make the
distinction.

**Correction (opt-in).** `restart_noise=independent` gives every restart
stage two things:
- a fresh deterministic root (`_img2img_root_seed(seed, stage)`), lifted with
  the stage's own patch-coupled spatial construction;
- a stage-local increment stream (`_img2img_sde_seed(seed, stage)`).

With `add_noise` disabled (programmatic callers only), no forward noise is
added in either mode; the independent mode still gives restart stages their
own increment stream, and the stage log states both facts. The default stays
`coupled` until production comparisons qualify the change. The intended
migration is to make `independent` the default once they do.

**What stays identical between the modes.** These are guaranteed identical:
- the planner;
- the first trajectory stage, including its completed output;
- the first restart stage's enlarged source and adaptive restart decision;
- the solver equations.

Later completed sources and later adaptive decisions can differ, because
the changed first restart feeds into them.

**Evidence** (`tests/smoke_krea2_restart_noise.py`):

| Measurement | coupled | independent |
|---|---:|---:|
| Correlation of restart noise with a source carrying the stage noise through the patch structure | 0.49 | 0.01 |
| Same, through bilinear enlargement | 0.22 | 0.02 |
| Same-step increment correlation, first stage vs restart | 0.22 | 0.01 |

These numbers support the claim but do not prove it:
- **Independence:** guaranteed by construction (separate seed domains), not
  by these single-sample correlations.
- **Marginal checks:** both modes have unit-variance noise with no lag-1
  spatial correlation. Those tests check each field's marginal statistics,
  not the joint distribution of source and noise.
- **Tiny model:** its own completed source correlates only 0.04 with the
  coupled noise. How strongly a trained model's completed source depends on
  its generating noise, and whether removing the coupling improves images, needs
  production comparison.
- **Native reference:** the restart stage equals a stock native ComfyUI
  `CFGGuider` call on the same start latent, noise, sigmas, solver options
  and increments. The match is bitwise for SA-Solver (deterministic and
  stochastic), stochastic SA-Solver PECE, Euler and ER-SDE.

## Release-state decomposition (diagnostics)

The previous `state_clean_vs_*` diagnostics subtract only
`sigma * noise_scale * initial_noise`. That is exact only for flow-Euler-type
updates. Measured against the exact decomposition below, its error reaches
22× the signal norm under stochastic SA-Solver, PECE and ER-SDE. It is
5e-4 for SA-Solver with `sa_eta=0` and for the ER-SDE ODE, whose only
mismatch is the SNR first-sigma offset, and 4e-7 for Euler. The keys remain
for compatibility and are documented as that approximation.

The diagnostic pairs each native predictor input with `noise_i` from the
corresponding predictor request in a native
noise-only replay of the same `KSAMPLER` call, with:
- zero predictions and a zero latent;
- the same initial noise, sigmas and solver options;
- a fresh copy of the same increment stream.

It reproduces the flow noise scaling at the unadjusted first sigma, the SNR
first-sigma offset, the homogeneous state coefficients, every stochastic
increment, SA-Solver corrector reuse of the previous increment and the
ER-SDE scaler. The native solvers are affine in state, predictions and
increments. The observer reads denoiser requests directly. DEIS and iPNDM-V
pass the initial state to every preview callback in the pinned ComfyUI
version, while PECE requests a second prediction at the same sigma from its
corrected state. CPU snapshots preserve the replay's precision.

The signal part `x_i - noise_i` equals an independent prediction-only
replay. That replay feeds the recorded predictions with zero noise, zero
increments and the same start latent. The maximum absolute reconstruction
error divided by the maximum absolute state was below `3.1e-7` in the
CPU regression, which covers all ten Krea 2 samplers and both deterministic
and stochastic SA-Solver and ER-SDE variants.

The signal part is an algebraic decomposition: it need not be independent of
the noise, and it is not a clean image. Its `(1 - sigma)`-normalized form is
the image-scale quantity reported as `state_signal_vs_*` and saved as
`stageN_stepNNN_signal_normalized`. The replay runs only when diagnostics are
enabled and makes no model evaluations. Masked sampling omits the
decomposition. Spectrum's SA adapter can change the Adams stencil after a
forecast, so subsequent predictors in that pass omit `state_signal_vs_*`.
The first forecast request's input still precedes that change.

## Accumulated planner geometry in the first stage

The first stage integrates the locked prefix from resized planner
predictions. Even a first-order update `x_next = a * x + b * prediction`
keeps every earlier prediction in the state with a schedule-determined
weight, so removing multistep history does not remove geometry already
accumulated into the state. With a planner contour that moves between locked
steps (`tests/smoke_krea2_sa_handoff.py`, section 4d), the first-order
release state retains every position. For flow Euler (first-order SA-Solver)
the weight of locked prediction `k` is
`sigma_r * (1/sigma_{k+1} - 1/sigma_k)`. On the 7-step schedule the weights
are 0.029, 0.041, 0.062, 0.103 and 0.206 for steps 0–4. First-order ER-SDE
is similar: 0.018, 0.038, 0.061, 0.106 and 0.219.

The predictor and corrector coefficients at the release reproduce exactly
against the pinned native implementation. On the 7-step `simple` schedule,
with release sigma 0.558266342, predictor 3 and corrector 4:

| Update at the release | state | older prediction | latest prediction |
|---|---:|---:|---:|
| Predictor into the release sigma | 0.793929061 | −0.124183947 (planner) | 0.330254886 (planner) |
| Corrector at the release sigma | 0.793929061 | 0.092316174 (planner) | 0.113754766 (native) |

Effective orders fall near the end of the schedule (for 3/4, predictor
1, 2, 3, 3, 2, 1 and corrector 2, 3, 4, 3, 2). `corrector_order=0` removes only
the correction. A predictor order above 1 still combines several earlier
predictions, so only predictor 1 with corrector 0 uses no prediction
history; the state still carries all earlier predictions.

## Synthetic contour fixture: scope and results

The fixture's native denoiser returns a weighted combination: part of the
noisy state's clean component plus a native contour displaced from the
planner's. It shows how an *assumed* disagreement propagates through the
native integration. It does not show how a trained denoiser behaves. The
last step returns the last prediction, but that prediction depends on the
integrated state, so solver history can influence the output through the
state. The results below justify not shipping a history reset; they do not
prove history harmless for every denoising field.

**History boundary at the release** (bitwise-validated replicas of native
`sample_sa_solver` and `sample_er_sde`; identical release state;
denoiser keeps 50% of its input):

| Solver | secondary/primary contour, continuous | with history boundary |
|---|---:|---:|
| SA-Solver 3/4 | 0.49 | 0.55 |
| SA-Solver PECE 3/4 | 0.37 | 0.45 |
| SA-Solver 1/0 | 0.55 | 0.55 |
| ER-SDE stage 3 | 0.37 | 0.54 |

In this field, history across the release pulls the state toward the native
contour; removing it leaves more of the planner contour. No history reset is
implemented. Native ComfyUI also exposes no interface for one, and splitting
the stage into two calls would change the prefix's end-of-schedule order
reduction and the release state.

**More released intervals, same release state.** The 7-step and 14-step
schedules release at the same sigma. Native first-order solvers were run over
each schedule's released grid from one identical release state:

| Solver | 7-step grid `0.558, 0.345, 0` | 14-step grid `0.558, 0.463, 0.345, 0.196, 0` |
|---|---:|---:|
| SA-Solver first order | 0.548 | 0.329 |
| ER-SDE first order, stochastic increments disabled | 0.536 | 0.317 |

More intervals weaken the retained contour while the assumed field
disagreement is unchanged. This matches the production observation that 14
steps removed the visible outline but left malformed detail. It does not
establish that the trained model behaves the same way.

## Matched first-stage handoff experiment

`handoff_diagnostics=compare_first_handoff` adds a comparison to the
saved diagnostics in trajectory resolution ladders with an intermediate
stage. Set both coarse and mid band lock strengths to zero. Spatial and
latent noise masks and manifold correction are incompatible. Single-stage
and planner-final runs report the comparison as inactive and save ordinary
diagnostics. `spectral_progressive` supports `off` and `log`.

- **Reference.** `stage0_completed` records the production first stage, with
  its configured Spectrum policy and any solver history from the locked prefix.
- **Arm A.** The actual first released predictor input `x_r` initializes a
  fresh native solver over the released sigmas.
- **Arm B.** `(1 - sigma_r) * enlarged completed planner + noise_r` initializes
  the same fresh solver. `noise_r` is the propagated-noise component of `x_r`.
  The A/B difference measures the effect of replacing the accumulated signal.
- **Guidance probe.** A one-interval Euler call evaluates the first native
  prediction at `x_r` with NAG off and, when configured, with the NAG window
  widened to include the release. Both evaluations receive the production
  model schedule, and sampler wrappers see the probe's `[sigma_r, 0]` grid.

Both arms run native-only with the same solver options, released grid,
absolute-step stochastic increment keys, conditioning inputs, CFG and NAG
settings. The diagnostic adapter supplies the exact state at native solver
entry after ComfyUI prepares conditioning. Prediction patches receive
the same `sample_sigmas` as production. Sampler wrappers see the suffix,
and production may forecast or use Spectrum's SA forecast isolation. Treat
the logged distances to the reference as descriptive comparisons. The
matched A/B intervention measures the starting signal under the native suffix
contract. The NAG difference applies to the matched Euler probe context.

The log reports actual extra denoiser requests per diagnostic run, including
PECE corrections, NAG probes and the stock planner pass when supported.
Spectrum's native and forecast branch counts appear separately when available.
The diagnostic report sinks and NAG installations are scoped to these calls.

Saved files

- `stage0_handoff_release_signal_normalized` and
  `stage0_handoff_planner_signal_normalized` hold the compared signals at
  the scale obtained by dividing by `1 - sigma_r`.
- `stage0_handoff_arm_{a,b}_first_prediction` and
  `stage0_handoff_arm_{a,b}_completed` capture the first predictions and
  final outputs.
- `stage0_handoff_first_prediction_nag_{off,on}` capture the guidance probe.

The completed planner can disagree with the native prediction at the target
resolution. Assess the A/B intervention on matched production images before
drawing conclusions about its image-quality effect.

## Effective flow of saved evaluations

For each saved request, `..._effective_flow_internal` contains
`(input - prediction) / sigma` in internal model space. Compare a predictor
only with its own input, and use the paired corrected-state files for PECE.
The flow represents the effective prediction after guidance and model
interventions. VAE decoding applies to the saved prediction or state files.

The `prediction_provenance` metadata in the prediction and flow files
identifies `planner_substitution`, `native_denoiser`, `spectrum_forecast`,
`spectrum_forecast_and_native` for mixed branches, or
`spectrum_pece_solver_skip` for a solver-owned skip. These are denoiser
request observations. Spectrum's SA adapter can replace an observed
forecast with a solver-space value before integration.

## Ruled out by audit, and the limits of that audit

- **Planner anchors.** Locked predictor requests receive the resized predictor
  anchor of the matching step. PECE correction requests receive the
  corrected-state anchor. Released steps receive no substitution, and anchors
  are cloned, not aliased.
- **Interpolation.** Anchors and completed sources are resized bilinearly
  with `align_corners=False`, and smooth 1-D edges keep their position
  within 0.02 latent pixels at 176→318, 318→572 and 12→16. This covers
  interpolation only. It does not rule out model-level spatial disagreement,
  patch-phase effects, or different geometry inferred at different
  resolutions.
- **Final output.** `final_output.latent` is the completed sampler result.
  For PECE the final step returns the corrected-state prediction.

## Hypotheses that need production evidence

- **Accumulated or release-field disagreement.** The release state carries
  geometry accumulated from the planner predictions. A native interpretation
  that places boundaries differently, while the denoiser keeps part of its
  input, leaves both. This is common to both solver families and to first
  order. Arm B vs arm A and the effective-flow files test it.
- **Guidance discontinuity.** With a NAG window ending near the release,
  planner predictions are guided and native ones are not. The NAG on/off
  first-prediction control isolates the guidance contribution at the
  release.
- **Coupled restart noise.** It may contribute to texture homogenization and
  incoherent additions.
- **Solver-specific additions.** A fresh deterministic SA-Solver restart
  step is the flow Euler step. ER-SDE weights differ even with
  `s_noise=0`. For example, from 0.346275 to 0.180792: SA-Solver
  0.522105263·x + 0.477894737·prediction; ER-SDE 0.505227567·x +
  0.488928109·prediction + 0.045596689·increment.

## Production comparison procedure

Use the production workflow unchanged except for the listed input. Take
timings only from runs with diagnostics off.

1. **First-handoff experiment.** Run once with
   `handoff_diagnostics=compare_first_handoff`, with the SA-Solver and the
   ER-SDE configuration. For one affected region, decode the same crop of:
   - the planner predictions of the last locked steps
     (`stage0_stepNNN_x0`) and `planner_final`;
   - the normalized release signal (`stage0_handoff_release_signal_normalized`)
     and the completed-planner signal;
   - the first native predictions (`stage0_handoff_arm_{a,b}_first_prediction`)
     and the `stage0_evalNN_*` request pairs, interpreted using their provenance;
   - `stage0_completed` (reference) and `stage0_handoff_arm_{a,b}_completed`.

   Then classify the outcome:
   - A duplicate already present in the release signal but absent from the
     planner signal locates it in the accumulated prefix.
   - A duplicate that appears first in the first native prediction points
     to the native interpretation.
   - A duplicate in arm A that is absent in arm B implicates the trajectory's
     accumulated geometry under the matched native suffix. Use the production
     reference to check whether the same output artifact occurs in production.
2. **Guidance.** In the same run, compare
   `stage0_handoff_first_prediction_nag_off` with `_nag_on` at the contour.
3. **Restart noise.** Run `restart_noise=coupled` and `independent`. The
   planner, `stage0_completed`, `stage1_source_resized` and the first restart
   decision must be identical. Compare `stage1_completed`, `final_output` and
   the node output.
4. **Judge structure, not edge strength.** For every candidate, decide:
   - whether competing geometry is absent, attenuated, or turned into
     malformed detail;
   - where it first appears.

   Use spatially matched crops of anatomical silhouettes, architectural
   boundaries and repeated textiles. Weaker secondary edges, sharpness or
   high-frequency energy alone are not success criteria.

The restart noise can be recovered as
`(process_latent_in(step000_state) - (1 - sigma) * process_latent_in(source_resized)) / (sigma * noise_scale)`.
