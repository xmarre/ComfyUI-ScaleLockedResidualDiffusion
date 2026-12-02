# Independent planner and high-resolution sampler

`Krea 2 Turbo Flow-Aligned Regenerate` runs two kinds of passes:

- the **planner** on the small canvas (and the first segment of
  `spectral_progressive`), which forms the composition, and
- **higher-resolution passes**: every trajectory stage (intermediate and
  final), every img2img or `planner_final_native_refine` stage, the
  single-stage target pass, and every later `spectral_progressive` segment.

`sampler_name` selects the planner solver. `highres_sampler_name` selects the
solver for all higher-resolution passes:

| `highres_sampler_name` | Behavior |
|---|---|
| `same_as_planner` (default) | Every pass uses `sampler_name`, exactly as before this option existed. Saved workflows and programmatic calls without the input behave identically. |
| any listed solver | Every higher-resolution pass uses that solver; the planner keeps `sampler_name`. |

The widget is appended after all existing inputs, so saved widget positions
and connections are unchanged. The `sa_*` widgets configure every pass that
uses `sa_solver` or `sa_solver_pece`, and the `er_sde_*` widgets every pass
that uses `er_sde`. `sa_spectrum_forecasts=false` keeps Spectrum native for
whichever passes use SA-Solver.

## Execution

- Each higher-resolution pass constructs its own native ComfyUI sampler and
  starts it with fresh solver state. No multistep or PECE history crosses a
  resolution change, with or without this option.
- Patch-coupled stochastic increments for SA-Solver and ER-SDE are generated
  per pass from the run seed and absolute step index, independently of which
  solver other passes use. The planner result does not depend on the
  high-resolution sampler.
- Composition-locked steps of the first trajectory stage are answered by the
  resized planner predictions with any solver (Euler in closed form, others by
  integrating the locked steps natively). When planner and high-resolution
  solvers differ, the locked prefix is integrated by the high-resolution
  solver from the planner's predictions; it is not a replay of the planner's
  own discrete trajectory. With an SA-Solver PECE high-resolution pass after a
  non-PECE planner, a locked step's correction receives the planner prediction
  of that step, because the planner evaluated no corrected state.
- Lock-release planning uses the sigmas the high-resolution solver evaluates
  (SA-Solver and ER-SDE offset only the first flow sigma).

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

## Composition-lock release and available high-resolution intervals

Completed-latent passes (later trajectory stages) start at or after the
composition-lock release of the configured sigma schedule, so the number of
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

This is a property of the current scheduling policy, not of trajectory
reconstruction. A completed-latent pass with zero band-lock strengths uses no
planner prediction after the release; any sigma grid whose first knot does not
exceed the release sigma keeps the composition boundary. The existing two-step
retiming (`trajectory_auto_native`) already evaluates such off-grid knots, but
only when exactly two intervals are available. Constructing a two-step suffix
when only one is available (for example by subdividing the final interval
below the release sigma) is therefore feasible, but it changes the restart
noise level and sampling grid and needs empirical qualification. It is not
implemented; choose `steps` so that the desired number of intervals follows
the release.

## Diagnostics

Each run logs the effective samplers, including inheritance:

```text
Scale-Locked samplers: planner=sa_solver_pece high_resolution=sa_solver (explicit)
Krea 2 high-resolution stage 1/2 2192x2928: sampler=sa_solver steps=6 (5 composition-locked, answered by planner predictions) sigma ...
Krea 2 high-res step budget: requested_steps=2 available_after_release=1 selected_steps=1 fraction=0.10 stage=1 sampler=sa_solver
Krea 2 high-resolution stage 2/2 3968x5280: sampler=sa_solver steps=1 sigma ...
```

img2img stages, the single-stage pass and the spectral-progressive summary
report their sampler the same way. Model-evaluation counts are reported by the
existing NAG pass lines (`native_forwards`) and Spectrum summaries (`actual`).

## Comparing samplers

Changing `highres_sampler_name` changes the completed intermediate latent.
With `trajectory_auto` and `trajectory_auto_native`, the restart sigma and
grid of later stages are chosen from spectral measurements of that completed
latent, so two runs with identical settings except the high-resolution
sampler can sample different final sigma grids. An end-to-end comparison with
the adaptive mode measures the production result, including that effect; it
does not isolate the solver.

Run both comparisons, with identical seed, prompt, resolution, `steps`,
`composition_lock_sigma` and every other setting:

1. **End-to-end (production):** the regeneration mode used in production, for
   example `trajectory_auto_native`. Record the logged restart sigma and steps
   of every stage for each arm.
2. **Controlled (solver only):** `regeneration_mode=trajectory` with identical
   explicit `stage_megapixels` in both arms. Restart grids then follow the
   configured schedule and do not depend on the intermediate latent; confirm
   from the stage logs that both arms sampled the same sigmas.

Adaptive restart behavior is unchanged by this option.

## Validation status

CPU integration tests with real ComfyUI and a small random Krea 2 model verify
bitwise parity of the inherited configuration with the previous
implementation, per-pass model-evaluation counts, unchanged planner results,
determinism, the retimed, img2img, native-refine and spectral-progressive
modes, NAG and Spectrum. Image quality and timing of a PECE planner with a
plain SA-Solver high-resolution pass are not established by these tests and
need matched-seed end-to-end and controlled comparisons (see
[Comparing samplers](#comparing-samplers)) on the production GPU.
