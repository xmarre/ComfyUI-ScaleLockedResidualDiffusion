# Per-stage sampler selection

`Krea 2 Turbo Flow-Aligned Regenerate` adds five inputs, appended after all
existing inputs. Their defaults keep the previous behavior exactly.

- `highres_sampler_name` (default `same_as_planner`): the solver for the
  high-resolution diffusion stages, while `sampler_name` keeps running the
  planner.
- `final_sampler_name` (default `same_as_highres`): the solver for the last
  high-resolution diffusion stage: the final trajectory or img2img stage, a
  single refinement pass, the `planner_final_native_refine` img2img pass and
  the last spectral-progressive segment. `highres_sampler_name` then applies
  to the stages before it. Inactive in `planner_final_upscale_only`.
- `restart_stage_steps` (default 0): when positive, every completed-latent
  trajectory restart stage takes that many intervals from its unchanged
  restart sigma to zero, uniform in flow time, instead of the planner
  schedule's knots. The restart noise, restart policy and the first stage's
  planner-aligned schedule are unchanged. Requires zero band-lock strengths.

- `restart_noise` (default `coupled`, previous behavior): `independent` gives
  every completed-latent trajectory restart its own deterministic forward
  noise and stochastic increment stream instead of lifting the noise that
  generated the restart's source. Planned to become the default after
  production qualification.
- `stage_profiling` (default off): synchronizes CUDA at each stage timing
  mark and reports each stage's peak allocation. By default stage timings
  use the host clock only, without synchronization or CUDA statistics.

Each stage starts a fresh native solver. Logs report the effective
planner, intermediate and final samplers, each stage's sampler and sigma
range, and each stage's sampling-call and stage time. Solver-specific
options of inactive selections are not built or validated. An infeasible
`restart_stage_steps` grid is rejected before sampling where the restart
sigma bounds it.

SA-Solver PECE costs 2n−1 model evaluations on a fresh n-step pass and 2r on
a first trajectory stage with r released steps; plain SA-Solver costs n and r
(with `sa_corrector_order > 0`, unmasked, before Spectrum forecasts). With
adaptive regeneration modes the intermediate sampler can change the restart
grid chosen from the intermediate latent; the final sampler cannot. Quality
and timing of any mixed configuration need validation on the target hardware;
the documentation describes controlled comparisons.

See [Per-stage sampler selection](../krea2-highres-sampler.md).

Saved handoff diagnostics include predictor inputs, PECE corrected-state
requests, prediction provenance and an affine native signal/noise
decomposition. `handoff_diagnostics=compare_first_handoff` adds two matched
native continuations from the first trajectory release and a same-state
NAG probe. The log separates diagnostic request counts from production
sampling. See [High-resolution handoff investigation](../krea2-highres-handoff-investigation.md).

- `img2img_step_increment` (default 0): opt-in descending intermediate step
  allocation in `planner_final_img2img`; preserves the exact native final
  suffix and every stage's starting noise level. See the high-resolution
  sampler documentation for the interval allocation and compatibility.
