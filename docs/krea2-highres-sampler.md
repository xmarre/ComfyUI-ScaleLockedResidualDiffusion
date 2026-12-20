# Per-stage sampler selection

`Krea 2 Turbo Flow-Aligned Regenerate` runs up to three kinds of diffusion
passes, each with its own sampler selection:

| Input | Runs | Default |
|---|---|---|
| `sampler_name` | the planner on the small canvas (and the first `spectral_progressive` segment), which forms the composition | — |
| `highres_sampler_name` | every high-resolution diffusion stage before the last one | `same_as_planner` |
| `final_sampler_name` | the last high-resolution diffusion stage | `same_as_highres` |

Inheritance is resolved per level: `final_sampler_name=same_as_highres` uses
the effective `highres_sampler_name`, which with `same_as_planner` is
`sampler_name`. With both defaults every pass uses `sampler_name`, exactly as
before either option existed. A workflow that selects only
`highres_sampler_name` keeps that sampler for every high-resolution stage,
including the last one.

### Which stage is "final" in each mode

| `regeneration_mode` | Intermediate diffusion stages (`highres_sampler_name`) | Final diffusion stage (`final_sampler_name`) |
|---|---|---|
| `trajectory`, `trajectory_auto`, `trajectory_auto_native` without intermediate stages | none (inactive) | the single refinement pass, including its composition-locked prefix |
| the same modes with intermediate stages | the first trajectory stage and every later stage except the last | the last stage (a completed-latent restart) |
| `planner_final_img2img` | every img2img stage except the last | the last img2img stage |
| `planner_final_native_refine` | none (inactive) | the img2img pass at the intermediate resolution; the output-resolution enlargement is learned only and runs no sampler |
| `planner_final_upscale_only` | none (inactive) | none (inactive): no high-resolution diffusion runs |
| `spectral_progressive` | every segment between the first and the last | the last segment |

Selections that are inactive in a mode change nothing and never add a
sampling stage. Their sampler names are validated, but their solver-specific
options (`sa_*`, `er_sde_*`) are neither built nor validated, so settings that
only an unused sampler would read cannot reject the workflow. The run log states the effective selection, for example:

```text
Scale-Locked samplers: planner_sampler=sa_solver_pece intermediate_sampler=sa_solver_pece (explicit) final_sampler=sa_solver (explicit)
Scale-Locked samplers: planner_sampler=sa_solver_pece intermediate_sampler=inactive (no intermediate diffusion stage) final_sampler=sa_solver (explicit)
```

Both widgets are appended after all existing inputs, so saved widget
positions and connections are unchanged. The `sa_*` widgets configure every
pass that uses `sa_solver` or `sa_solver_pece`, and the `er_sde_*` widgets
every pass that uses `er_sde`. `sa_spectrum_forecasts=false` keeps Spectrum
native for whichever passes use SA-Solver; `sa_planner_spectrum_forecasts=false`
keeps the planner native with any sampler.

## Execution

- Each high-resolution stage constructs its own native ComfyUI sampler and
  starts it with fresh solver state. No multistep or PECE history crosses a
  resolution change, whichever samplers are selected.
- Patch-coupled stochastic increments for SA-Solver and ER-SDE are generated
  per pass from the run seed and absolute step index, independently of which
  solver other passes use. The planner result does not depend on the
  high-resolution or final sampler.
- The composition-lock release and the trajectory handoff (closed form for
  Euler, native prefix replay for other trajectory solvers) are planned with
  the sampler of the first refinement stage: `highres_sampler_name` with
  intermediate stages, `final_sampler_name` for a single refinement pass.
  SA-Solver and ER-SDE offset only the first flow sigma. Later stages restart
  at a schedule index at or after the release, so the offset never moves a
  restart sigma; adaptive retiming eligibility and the stage's sampler
  construction use that stage's own sampler.
- The NAG `refinement_only` full-lock preflight uses the sigmas of the
  single refinement pass's sampler.

## Solver steps versus model evaluations

A solver step is not one model evaluation. With `sa_corrector_order > 0`,
SA-Solver PECE evaluates the predicted state at every step and then
re-evaluates the corrected state at the same sigma on every step after the
first. Plain `sa_solver` evaluates once per step. The count therefore depends
on where a pass starts:

| Pass | `sa_solver_pece` | `sa_solver` | Saving |
|---|---:|---:|---:|
| Fresh, fully native n-step pass ending at sigma 0: planner, later (completed-latent restart) trajectory stages, img2img and native-refine stages, spectral-progressive segments | 2n−1 | n | n−1 |
| First trajectory stage, k composition-locked steps followed by r released steps | 2r | r | r |

Examples: a fresh 2-step restart stage costs 3 versus 2, a fresh 1-step stage
1 versus 1, a fresh 12-step planner 23 versus 12. In the first trajectory stage
the locked steps are integrated from the planner's predictions and cost no
target evaluation, but they build the solver history, so every released step
is a step after the first and carries a correction: 2 released steps cost 4
versus 2. Without a locked prefix the first stage is a fresh pass.

These are requested model evaluations of the unmasked native solver. They are
qualified as follows:

- `sa_corrector_order=0` disables the correction; `sa_solver_pece` then costs
  the same as `sa_solver`.
- With a latent noise mask, composition-locked steps still evaluate the target
  model (the output is discarded where the lock applies), so locked steps are
  not free.
- With Spectrum, forecasts replace predictor evaluations only; the PECE
  correction of a released step is never forecast. Actual transformer
  forwards per pass are the counts above minus Spectrum's `forecast`; the
  counts above already exclude composition-locked steps, so nothing else is
  subtracted. `sa_spectrum_forecasts=false` or
  `sa_planner_spectrum_forecasts=false` restores the native counts for the
  affected passes. The NAG pass lines (`native_forwards`) and Spectrum
  `actual` report the actual forwards.
- Spectrum's `pece_corrector_calls` counts correction requests, including
  those at composition-locked steps of a first trajectory stage, which are
  answered by planner predictions without a transformer forward;
  `pece_corrector_evaluations` counts the corrections actually evaluated.

At large output sizes the full-resolution evaluations dominate run time, so a
PECE planner with a plain SA-Solver high-resolution pass removes n−1
full-resolution evaluations from every fresh n-step high-resolution pass and r
from a first trajectory stage with r released steps. Measure the actual saving
on your hardware; this document makes no timing claim.

## Mixed-sampler trajectories: what changes and what does not

Composition locking substitutes planner predictions for target-model
predictions while sigma is above `composition_lock_sigma`. It does not
guarantee that later refinement preserves every local material structure
the planner formed. The source-level differences between sampler choices
are listed here; their effect on image quality is an empirical question
(see [Controlled comparisons](#controlled-comparisons)).

**Planner preservation versus trajectory preservation.** The planner result
is identical for every high-resolution and final selection (bitwise in the
integration tests). What changes is how the high-resolution trajectory is
integrated from the planner's predictions.

1. **Locked-prefix integration.** The planner records its predictor
   predictions and, for SA-Solver PECE, its corrected-state predictions.
   A PECE first stage after a PECE planner requests both at every locked
   step and receives both, so it repeats the planner's discrete PECE update
   on the resized predictions. A plain SA-Solver first stage requests only
   predictor predictions; its corrector (which plain SA-Solver applies on
   interior steps without re-evaluating) therefore builds its multistep
   history from the predictor predictions, so the noisy state at the
   composition-lock release differs. With a tiny random model the release
   states differed by 13% of the state norm, 96% of it at the planner's grid
   scale; the size of the difference for a trained model is not known.
2. **Corrected evaluations after the release.** In the first stage, PECE
   re-evaluates the corrected state at every released step. On the last step
   to sigma 0, plain SA-Solver returns the prediction at its uncorrected
   predictor state, while PECE returns the prediction at the corrected state.
3. **Adaptive restart selection.** With `trajectory_auto` and
   `trajectory_auto_native` the final restart sigma and grid are chosen from
   the completed intermediate latent. The intermediate latent depends only on
   the planner and the intermediate sampler: configurations that share both
   produce a bitwise-identical intermediate latent, and therefore the same
   restart decision, whatever the final sampler. Changing the intermediate
   sampler can change the final grid.
4. **Short final passes.** A fresh 2-step plain SA-Solver pass ending at 0
   evaluates at the restart sigma and at one predictor state and returns that
   prediction without any correction. A 2-step PECE pass corrects at the
   second knot and evaluates the corrected state (3 evaluations). A 3-step
   plain SA-Solver pass (also 3 evaluations) evaluates three distinct noise
   levels and applies one unevaluated correction. With the node's default
   `sa_sde_*` window, stochastic increments occur only for predictor steps
   landing in sigma ≈ [0.854, 0.927], so typical restart stages are
   deterministic.
5. **Re-noising.** Every completed-latent restart adds fresh noise at the
   restart sigma. Detail that the noise dominates at that level must be
   re-synthesized by the high-resolution model in every configuration; the
   solver only determines how accurately the trajectory from that noisy state
   is integrated.
6. **Enlargement before the restart.** The completed intermediate latent is
   enlarged (`latent_upscale_method`) before re-noising, identically for
   every sampler selection. Its effect is visible by comparing
   `stageN_completed` with the next stage's `stage{N+1}_source_resized`
   (see [Capturing stages](#capturing-stages)).

### Switching solvers inside the first stage

A first stage that integrates the locked prefix with PECE and continues with
plain SA-Solver after the release cannot be built from the native solver
without modifying it: `use_pece` is fixed for a native call, and its
predictor history, corrected-state history and previous stochastic
increment are not exposed. A second native call can restart exactly from the
release state (as `spectral_progressive` does across resolutions), but it
starts at first order with no correction at the release step. With the
typical two released intervals, that tail is integrated at lower order than
by either PECE or SA-Solver throughout, for the same evaluation count as
plain SA-Solver. It is not implemented. Selecting PECE for the intermediate
stage and plain SA-Solver for the final stage keeps the PECE first-stage
handoff while saving evaluations in the final stage.

## Completed-latent restart noise (`restart_noise`)

Every trajectory stage after the first re-noises the enlarged completed
image of the stage below. `restart_noise=coupled` (default, previous
behavior) lifts that noise from the previous stage's noise, which generated
the completed source, and regenerates the run's stochastic increments at the
same absolute steps. `restart_noise=independent` draws a fresh deterministic
noise root and a stage-local increment stream for each restart stage, so the
restart is an ordinary forward corruption of the completed source. The
planner, the first stage (with its planner-coupled noise), the first
restart's enlarged source and restart decision, and the solver equations
are identical in both modes; later sources and decisions can differ because
the changed first restart feeds them. Matched final-sampler comparisons
receive identical restart noise. With `add_noise` disabled (programmatic
callers only) neither mode adds forward noise; `independent` still gives
restart stages their own stochastic increment stream. Inactive in other
modes and without intermediate stages. The investigation behind this
option, and the production comparison procedure, are in
[High-resolution handoff investigation](krea2-highres-handoff-investigation.md).

## First trajectory stage source (`first_stage_source`, experimental)

The release is the first evaluated knot at or below the composition lock.
The ladder needs at least one locked interval and one released interval.
Use a trajectory mode with an intermediate stage. A single target pass
still uses the trajectory path. The default source is unchanged.

| First-stage source | Euler | Other Krea 2 solvers | Forward noise |
|---|---|---|---|
| `trajectory` | closed-form locked clean state, optional new grid | replay locked predictions on the full schedule, preserve local history, original grid only | lifted planner field |
| `completed_planner_coupled_noise` | blend 0–1 | blend 1 | lifted planner field |
| `completed_planner_independent_noise` | blend 0–1 | blend 1 | fresh stage-zero root |

For either completed source set both band strengths to zero and disable
`compare_first_handoff`. The stage uses the enlarged completed planner at
blend 1. Smaller blends need Euler's clean release state C_r to compute
`C_r + blend * (C_planner - C_r)` in internal latent space. The native
trajectory of another solver has no such Euler decomposition. Changing the
source can change subsequent adaptive restart decisions and ASAG pass ramps.

At blend 1 the resized output-space latent is passed directly to ComfyUI.
This preserves the native exact-zero empty-latent guard and avoids a
redundant affine transform round trip. Partial blends still use internal
latent space. For a nonzero clean output, ComfyUI converts the clean output
to model space and applies Krea 2 CONST scaling once,
`(1-s) * clean + s * noise_scale * noise`. The native call starts at local
index zero on the release suffix or explicit grid. It
receives no earlier predictions or corrected states. Each later resolution
also starts a separate solve. The independent stream uses `img2img_root[0]`
with the existing patch innovation and `img2img_sde[0]` for stochastic
increments. The coupled stream reuses the planner root and run increment
domain. Both index increments by release index plus local interval, even
on a new grid. Matching indices couple Gaussian fields across scales.
They do not define a Brownian path. Later stages obey `restart_noise`:
coupled lifts the previous field and uses the run increment domain,
independent selects separate indexed roots and increments. Forward draws
use local CPU generators with ComfyUI's batch-index ordering. The shared
SLRD noise helper leaves the global PyTorch stream untouched. External nodes
that draw from a global stream must manage their own seed for repeatability.
They can observe different draws if they relied on SLRD reseeding that stream.
Hold the model, software, device, shapes, seed and conditioning fixed for
repeat comparisons. Different kernels and precision can change results.

| Native solver | Startup on the supplied grid | Requests for N intervals |
|---|---|---|
| Euler | single-step flow update | N |
| DPM++ 2M, RES multistep, gradient estimation | first update without previous prediction or derivative | N |
| iPNDM, iPNDM-V, DEIS | build derivative history locally, DEIS recomputes grid coefficients | N |
| ER-SDE | order min(max_stage, local index + 1), terminal prediction at zero | N |
| SA-Solver, SA-Solver PECE | empty predictor buffer, no first correction, native SDE window and end-order reduction | N, or 2N−1 for PECE with correction enabled |

These are solver requests. Spectrum can forecast eligible requests and
guidance can add work. Replay already substitutes locked predictions without
high-resolution network calls. Removing prefix integration does not generally
reduce network calls. Planner anchor recording remains enabled.

For [ER-SDE](https://arxiv.org/abs/2309.06169), ComfyUI uses
`lambda = sigma / alpha`, with `alpha = 1 - sigma` for Krea 2.
For a nonterminal step from s to t and ratio `r = phi(lambda_t)/phi(lambda_s)`,
the first-order state is `alpha_t * (r*x_s/alpha_s + (1-r)*denoised_s)`
plus a Gaussian increment scaled by
`alpha_t * s_noise * noise_scale * sqrt(lambda_t² - r²*lambda_s²)`.
Native higher orders add divided-difference corrections before the draw.
The ER and reverse-time scalers use `lambda*(exp(lambda^0.3)+10)^eta`
and `lambda^(1+eta)` respectively. ODE or eta zero selects the identity
scaler and disables draws. Setting only s_noise to zero keeps the drift.
One interval has no draw. Order three needs at least four intervals to
affect the output. The SNR offset applies to the initial singular flow
endpoint, never to an interior release.

The node exposes only its qualified sampler list. Heun's extra evaluations,
ancestral transitions, Brownian DPM++ SDE variants, UniPC and custom
samplers have no qualified Krea 2 ladder contract here. In particular,
a Brownian solver needs its own interval process on the new domain.

### Matched validation graphs

The [ready-to-run API graphs](../workflows/first-stage/README.md) include
Basic and guided profiles at 512 → 720 → 1024 and 1152 → 2144 → 3968.
The repository copy is canonical. The native CPU CI job also packages the
graphs as the `Krea2-first-stage-validation` artifact, which expires.
Every arm except `fresh_learned` enlarges the completed planner by
interpolation, as the trajectory source does.

- Compare `replay` with `fresh` at order 1 and `replay3` with `order3` at
  order 3. These pairs hold the planner and the first-stage enlargement
  fixed within each order. The adaptive final grid may respond to a changed
  intermediate result.
- Compare `isolated1` with `isolated3` to isolate intermediate ER order.
  Both use Euler for the planner and final solver, an explicit intermediate
  size and fixed trajectory restart grids. Only the intermediate sampler
  reads the ER order. Directly comparing `fresh` with `order3` would change
  all three ER passes. The ER controls are shared by every ER pass, so no
  graph isolates intermediate order under an ER-SDE planner.
- Guided profiles only: compare `fresh` with `fresh_learned` to isolate the
  configured first-stage enlargement (`first_stage_upscale=configured`).
- Compare `euler`, `fresh` and `pece` for intermediate solver choice with an
  order-one ER planner and final solver. PECE may request extra evaluations.

Run `python tools/first_stage_matrix.py --bundle --out cases` to regenerate
the 34 graphs in a new directory. For eight cases (nine with a learned
`latent_upscale_method`) from a custom API export
use `python tools/first_stage_matrix.py --api my.api.json --production --out full`.
Omit `--production` for small cases. Supply a literal sampler seed, a directly
connected empty latent and SaveImage. The generator sets the comparison seed
with `--seed` (default 421844967928815). Hold upstream randomness fixed.

### First-stage integration budget (`first_stage_steps`, experimental)

By default the first trajectory stage integrates the planner schedule's
suffix after the composition-lock release: its interval count is whatever
the planner schedule leaves below `composition_lock_sigma` (one interval,
for example, with 10 `simple` steps and a lock of 0.40, release sigma
0.259758). `first_stage_steps = N` (default 0, off) gives the first stage N
intervals from the same start sigma to 0, uniform in flow time, built like
`restart_stage_steps`' grids.

- **Unchanged:** the planner (bitwise), the clean source (`C_r` or the
  completed-planner source), the forward noise, the initial state and the
  start sigma when only the interval count changes. Stochastic solvers
  still draw increments on their new intervals.
- **Changed:** the first stage takes N solver intervals on the new knots.
  The knots are off the planner grid, so no planner prediction is looked up
  for them; this is valid because with
  zero coarse and mid lock strengths the planner-anchor wrapper is the
  identity below the release. ASAG/NAG sigma windows and per-pass operator
  ramps apply to the knots actually evaluated.
- **Later stages** restart from the changed first-stage output. Under
  `trajectory_auto` their restart sigma and grid are selected from that
  output and can differ from a run without `first_stage_steps`; they remain
  bounded by the release sigma. Compare runs end to end and read each
  stage's `trajectory_auto restart` lines.
- Works with every `first_stage_source`. Requires a trajectory mode with an
  intermediate stage, Euler or a full completed transfer, and zero coarse and mid
  lock strengths; `compare_first_handoff` is rejected with it. An infeasible
  grid is rejected before any model evaluation: every evaluated knot,
  including the start of a one-interval grid and knots the stage dtype
  rounds to zero, must be at or above the model's minimum sigma.

Example, release sigma 0.259758: 2 intervals `0.259758, 0.142529, 0`;
4 intervals `0.259758, 0.203866, 0.142529, 0.074913, 0`.

### First-stage enlargement (`first_stage_upscale`, experimental)

The completed-planner source needs the completed planner on the stage grid.
`first_stage_upscale = interpolate` (default) uses bilinear interpolation,
the interpolation the trajectory source applies to planner predictions.
`configured` uses `latent_upscale_method`, the enlargement every later
stage uses (for example `sesqui_wan21`), on the output-space planner latent:

- blend 1: the enlarged latent is the clean source directly;
- blend 0: nothing is enlarged (the source is `C_r`);
- in between: the learned and trajectory sources are blended in the
  internal latent space. This is experimental; the two can differ in
  geometry and fine detail.

The enlargement runs once per generation for the first stage and is never
loaded or run when inactive. It is inactive (logged, then treated as
`interpolate`) with the `trajectory` source, at blend 0 and with
`latent_upscale_method = interpolate`. The log reports the method, planner
and stage sizes, the host-side enlargement time (not device-synchronized)
and, when the trajectory clean state is computed, the RMS of the source
change. At blend 1 with diagnostics off the trajectory clean state
contributes nothing and is not reconstructed (no locked-prefix
reconstruction, no comparison transfer); the log says the RMS was not
computed. A completed-planner blend or an Euler diagnostics comparison
computes it. A non-Euler completed transfer does not reconstruct the
trajectory state and records that the RMS was not computed.

### First-stage start sigma (`first_stage_start_sigma`, experimental)

The trajectory source `C_r` is defined only at the release sigma. A
completed-planner source is a clean latent and can be corrupted to any
sigma. `first_stage_start_sigma = s` (default 0: the release sigma) starts a
completed-planner first stage at `x = s * noise + (1 - s) * C`, with the same
noise tensor, followed by `first_stage_steps` intervals to 0.

Four quantities stay separate:

| Quantity | Set by | Affected by `first_stage_start_sigma` |
|---|---|---|
| Composition-lock release (planner prefix length, `C_r`) | `composition_lock_sigma` | no |
| First-stage start sigma (forward-noise level of the first stage) | release sigma, or `first_stage_start_sigma` | yes |
| Bound on later adaptive restart sigmas | release sigma | no |
| Per-stage interval counts | schedule suffix, `first_stage_steps`, `restart_stage_steps`, `highres_min_step_fraction` | first stage only |

A start sigma above the release re-noises the completed planner more (more
freedom to reconstruct, less preservation); below the release it preserves
more. Requires a completed-planner `first_stage_source`,
`first_stage_blend = 1` (a blend contains `C_r`) and `first_stage_steps > 0`
(the planner schedule has no knots at an arbitrary sigma).

A real-checkpoint protocol for these three controls is in the
[first-stage reconstruction record](research/krea2-first-stage-reconstruction-2026-12-09.md).

### Step budget versus restart-noise selection

`highres_min_step_fraction` is a noise-selection constraint: when the
schedule suffix below the chosen restart has fewer intervals than requested,
it moves the restart to an earlier, higher schedule sigma, adding restart
noise in exchange for intervals. `restart_stage_steps` and
`first_stage_steps` separate the two: they set the interval count without
moving the start sigma. To raise a stage's integration budget without
re-noising more, use those and leave the restart sigma to the policy (set
`highres_min_step_fraction = 0` if the policy's sigma should not be raised
for the budget). When the release leaves one schedule interval,
`highres_min_step_fraction` cannot raise the count above it in any case
(`no_shorter_two_step_suffix`).

## Composition-lock release and available high-resolution intervals

By default, completed-latent restart stages (later trajectory stages) use the
configured sigma schedule below their restart sigma, so the number of
sampling intervals they can use is the number of schedule steps below
`composition_lock_sigma`. With the default `simple` schedule at Krea 2's shift
1.15 and `composition_lock_sigma=0.60`:

| `steps` | Release sigma | Intervals after release |
|---:|---:|---:|
| 6 | 0.3872 | 1 |
| 7 | 0.5583 | 2 |
| 8 | 0.5128 | 2 |

With 6 steps the knot at 0.6123 still lies above 0.60 and is locked, so only
the final interval remains and `highres_min_step_fraction` cannot request two
steps (`requested_steps=2 available_after_release=1 selected_steps=1`).

### Descending img2img step ladder (`img2img_step_increment`)

In `planner_final_img2img`, the native final suffix is determined by the
planner schedule and `img2img_start_sigma`. Set `img2img_step_increment`
to a positive integer to spend more intervals at earlier resolutions. For
a two-interval native suffix and two intermediate resolutions:

| Increment | First intermediate | Second intermediate | Final |
|---:|---:|---:|---:|
| 0 (default) | 2 | 2 | 2 |
| 1 | 4 | 3 | 2 |
| 2 | 6 | 4 | 2 |

The intermediate interval count is the final native count plus the increment
times the number of remaining refinement stages. Intermediate grids are
uniform in model flow time from the same start sigma to zero, using the
existing independent restart grid construction. The final grid is the
original native suffix with the exact requested first sigma. Neither the
planner schedule, initial forward-noise levels, stage seeds, resolution
plan nor sampler selections change. Earlier completed latents can change
and therefore change the final image. All intermediate grids are validated
before the planner evaluates the model. The control is inactive in other
regeneration modes and without intermediate img2img stages. Interval counts
are not necessarily denoiser-forward counts for multistage solvers.
The increment is opt-in; real-checkpoint quality is not established by
the native CPU smoke.

### Independent restart-stage steps (`restart_stage_steps`)

`restart_stage_steps=N` (default 0, off) gives every completed-latent restart
stage N intervals from its selected restart sigma to 0, uniform in flow time.
For flow models ComfyUI's `simple` scheduler is uniform in flow time, so
`N` equal to the schedule-derived count reproduces the schedule's knots to
the resolution of the discretized sigma table (about 1e-4).

- The restart sigma is unchanged: the release sigma in `trajectory`, the
  selected (possibly retimed) restart in the adaptive modes. Only knots below
  it are added, so the noise injected at the restart is unchanged; more
  intervals do not mean more restart noise.
- **Precedence.** The restart policy, including `highres_min_step_fraction`
  (which can move the restart to an earlier, higher schedule sigma), still
  chooses the restart sigma. An explicit `restart_stage_steps` then replaces
  only the interval count and knots below it: the schedule-derived suffix,
  or the policy's retimed two-step grid. The `Krea 2 trajectory_auto
  restart` and step-budget lines report the policy's decision; the
  `executed independent grid` line reports the grid that actually runs.
- **Stochastic steps.** Only the initial restart noise is preserved. With
  stochastic SA-Solver or ER-SDE steps inside the restart interval, the
  per-interval increments are still keyed by absolute step from the restart
  index (step k of the stage uses key `restart index + k`), but each key now
  belongs to a different interval and the solver scales the increment by
  that interval's own coefficients. Different grids therefore follow
  different stochastic paths; a grid is repeatable with itself. With the
  node's default `sa_sde_*` window (stochastic only for predictor steps that
  land in sigma ≈ [0.854, 0.927]) typical restart stages are deterministic.
- The grid runs like a retimed restart: no planner prediction is looked up at
  its off-grid knots. Band locks (`coarse_lock_strength`, `mid_lock_strength`)
  read planner predictions and are rejected with this option before sampling.
- **Validation before sampling.** The grid needs strictly decreasing knots and
  every positive knot (in the stage dtype, one-interval grids included) at or
  above the model's minimum sigma. In `trajectory`
  the restart sigma is known before sampling and the grid is checked before
  any model evaluation. In the adaptive modes the restart sigma is at or below
  the release sigma and a lower restart lowers every knot, so a grid that is
  infeasible at the release sigma is rejected before any model evaluation; a
  grid that becomes infeasible only for the selected restart is rejected as
  soon as the restart decision is made, before that stage samples. The
  restart sigma and the requested count are never changed silently.
- The first trajectory stage keeps the planner-aligned schedule; see
  `first_stage_steps`.
- Inactive without intermediate stages and in non-trajectory modes. Spectrum
  forecasting and NAG sigma windows apply to the knots actually evaluated.

Example, restart at sigma 0.346275: 2 intervals `0.346275, 0.196371, 0`;
3 intervals `0.346275, 0.250618, 0.137044, 0`.

## Diagnostics

The run log reports the effective per-stage selection (above), each stage's
sampler, steps, locked prefix and sigma range, and each stage's timing:

```text
Krea 2 high-resolution stage 1/2 2544x2544 (intermediate): sampler=sa_solver_pece steps=7 (5 composition-locked, answered by planner predictions) sigma 1.000000 -> 0.000000
Krea 2 high-resolution stage 2/2 4576x4576 (final): sampler=sa_solver steps=2 sigma 0.346275 -> 0.000000
Scale-Locked stage timing: stage 2/2 4576x4576 (final) sampler=sa_solver sampling_call_seconds=... stage_seconds=... clock=host
```

`sampling_call_seconds` covers the native sampler call, including any model
loading or offloading ComfyUI performs inside it; `stage_seconds` also covers
the stage's setup (noise, enlargement, restart policy, sampler construction)
and diagnostics. By default (`clock=host`) only the host clock is read: no
device synchronization or CUDA statistics are involved, so GPU work still
queued when a call returns is attributed to a later measurement.
`stage_profiling=true` synchronizes the CUDA device at every timing mark
(`clock=cuda_synchronized`) and reports each stage's peak allocation
(`peak_allocated_gib`), resetting the process-wide CUDA peak statistics per
stage. Use it only for measurements; it adds synchronization points. The
first run after a model change is cold; compare warmed runs. Model-evaluation counts are reported by the NAG pass lines
(`native_forwards`) and Spectrum summaries (`actual`, `forecast`,
`pece_corrector_calls`, `pece_corrector_evaluations`). The adaptive restart
decision (selected sigma, retimed grid, spectral crossings) is logged as
`Krea 2 trajectory_auto restart`.

### Capturing stages

`handoff_diagnostics=log_and_save_latents` saves, under
`output/scale_locked_diagnostics/<run>/`:

| File | Content |
|---|---|
| `planner_final.latent` | completed planner |
| `stage0_stepNNN_state.latent` | first-stage noisy state at the lock release (NNN is the first released step); decodes as a noisy image |
| `stageN_completed.latent` | completed native sampler result of stage N |
| `stageN_source_resized.latent` | enlarged source of stage N before re-noising. Stage 0: with a completed-planner `first_stage_source`, the clean source the first stage consumes (enlarged and blended); with the `trajectory` source, the bilinearly resized completed planner as a comparison reference (the trajectory first stage does not consume it) |
| `stage0_clean_start.latent` | Euler or completed first stage: the clean latent the first stage actually noises at its start sigma (`C_r` for the `trajectory` source, the enlarged and blended completed planner otherwise) |
| `final_output.latent` | completed native sampler result of the last stage (the same tensor as its `stageN_completed`) |
| `stageN_stepNNN_x0.latent` | the prediction returned for the solver’s predictor request at step NNN |
| `stageN_evalKK_[locked_]{predictor,correction}_sigmaS_{input,prediction}.latent` | trajectory stages: the state entering prediction request KK and its prediction, including SA-Solver PECE corrected-state re-evaluations (first stage: the last locked step and every released request; restart stages: every request) |
| `..._effective_flow_internal.latent` | `(input - prediction) / sigma` of the same request, in internal model space (not decodable) |
| `stageN_stepNNN_signal_normalized.latent` | at step 0 and at the lock release: the state's exact signal part divided by `1 - sigma` (see below) |
| `stage0_handoff_*.latent` | `compare_first_handoff` only: the matched first-handoff experiment ([investigation](krea2-highres-handoff-investigation.md#matched-first-stage-handoff-experiment)) |

The `Krea 2 first stage` log line separates the solver's intervals
(`solver_intervals`), those answered by planner predictions without a model
evaluation (`planner_substituted_intervals`: the locked prefix that native
non-Euler trajectory solvers replay on the full schedule; zero for Euler
and completed sources) and the released ones
(`native_intervals`). On the Euler path each native interval is one model
evaluation; for other solvers the evaluation count depends on the solver
(for example PECE corrector evaluations) and is reported by the pass's
`native_forwards`.

With any diagnostics mode, an Euler or completed first stage logs one `Krea 2 first-stage
diagnostics` record: source, blend, enlargement method and host-side time,
release sigma, start sigma and its origin, the executed grid, the requested
count and the solver, substituted and native interval counts, the planner
suffix length, the noise provenance,
the RMS of the clean start and the share of its spectral power above the
planner grid's Nyquist frequency (`source_beyond_planner_band_power_fraction`,
what the enlargement adds beyond the planner's resolution).

`stageN_completed` and `final_output` hold the native sampler results
before node-level post-processing. To inspect `patch_lattice_correction=final_latent`,
save the node's output port. The `denoised_output` port still follows the
last preview callback prediction. PECE corrected-state requests have their
own `_eval` files.

The release state carries noise. `state_signal_vs_*` reports its signal
component using a native replay with zero predictions and the same
initial noise and increments. The older `state_clean_vs_*` keys subtract
only initial noise and are exact for flow-Euler-type updates. The signal
metrics are omitted for masked sampling and after a forecast changes the
SA integration contract. Prediction and effective-flow files carry
`prediction_provenance` in their safetensors metadata.

Use `LoadLatent` and `VAE Decode` for the output-space files. Diagnostics
add CPU transfers, per-step logging and an extra planner pass when the
stock comparator supports the sampler. Use diagnostics-off runs for timing.

## Controlled comparisons

Keep everything else identical across arms: checkpoint and model patches,
expanded prompt and negative prompt, seed and batch indices, LoRAs, planner,
intermediate and final resolution, `steps`, scheduler, `composition_lock_sigma`,
`sa_*` and `er_sde_*` settings, NAG, Spectrum, `latent_upscale_method` and
noise settings.

| Arm | `sampler_name` | `highres_sampler_name` | `final_sampler_name` |
|---|---|---|---|
| A | `sa_solver_pece` | `same_as_planner` | `same_as_highres` |
| B | `sa_solver_pece` | `same_as_planner` | `sa_solver` |
| C | `sa_solver_pece` | `sa_solver` | `sa_solver_pece` |
| D | `sa_solver_pece` | `sa_solver` | `same_as_highres` |

1. **Fixed schedule:** `regeneration_mode=trajectory` with the same explicit
   `stage_megapixels` in every arm. Restart grids follow the schedule. A/B and
   C/D share a bitwise-identical intermediate latent, so A vs B and C vs D
   compare final samplers on the same handoff; A vs C and B vs D compare
   intermediate samplers.
2. **Adaptive (production):** the production mode, e.g.
   `trajectory_auto_native`. A/B (and C/D) still share the intermediate
   latent and restart decision; A vs C can differ in restart sigma and grid,
   so record the logged restart decision of every arm before attributing a
   difference to a sampler.
3. **Equal evaluations:** intermediate `sa_solver_pece` in both arms, final
   `sa_solver_pece` with `restart_stage_steps=2` versus final `sa_solver`
   with `restart_stage_steps=3` (3 evaluations each, same restart sigma,
   same restart noise, same intermediate latent). With the default `sa_sde_*`
   window both restart stages are deterministic, so the comparison isolates
   the allocation of evaluations. If the SDE window is widened into the
   restart interval, the two grids also draw different stochastic
   increments, and differences include that.

Compare spatially corresponding crops at the same display scale, not global
thumbnails or sharpness and high-frequency energy, which can increase while
local material structure becomes less coherent.

## Validation status

CPU integration tests with real ComfyUI and a small random Krea 2 model
verify bitwise parity of inherited and explicitly identical selections with
the previous implementation (189 configurations across all regeneration
modes), per-stage evaluation counts for all four arms, unchanged planner
results, bitwise-identical intermediate latents for arms sharing the
intermediate sampler, the stage semantics of every mode, NAG preflight and
Spectrum/NAG accounting with forecasting stages, recovery after an exception
inside the final stage, the independent restart schedule (endpoints,
minimum-sigma boundary, rejection before any model evaluation, stochastic
increment ordering and stage-local noise state), opt-in profiling (no
synchronization or CUDA statistics by default) and dormant option handling.
Image quality,
material coherence and GPU timing of any configuration are not established
by these tests.
