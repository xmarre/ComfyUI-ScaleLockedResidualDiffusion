# Semantic establishment, preservation and recovery in the Scale-Locked Krea 2 ladder: stage policies, operator ramps and the first-stage source

Status: infrastructure implemented and tested for execution and numerical
correctness. No image-quality claim is made here; every quality question below
is an open empirical gate on a real checkpoint.

## 1. Question

A requested attribute can fail at four distinct points of a planner plus
resolution-ladder run:

| | Capability | Where it is decided |
|---|---|---|
| A | Establishment | the planner realizes the attribute |
| B | Preservation | an established attribute survives enlargement and refinement |
| C | Recovery | refinement realizes an attribute the planner missed |
| D | Fine geometry | refinement reconstructs small structures without duplicating or adding features |

Separating them needs (1) guidance that can be configured per stage and per
operator, (2) control over what the refinement inherits from the planner, and
(3) measurements that separate execution, delivered intervention and outcome.

## 2. Source audit findings

**F1. Coupled operator magnitudes.** Per guided block and evaluation
(`krea2_nag._AttentionOverride._asag`):

    w            = s(sigma) * m_block * m_stage
    global_coef  = strength * w
    concept_coef = concept_strength * w
    log_gain     = log(text_attention_gain) * w + compensation_offset
    residual     = text_residual_strength * s(sigma) * m_text_block * m_stage

`s` is the shared sigma schedule, `m_stage` is `refinement_strength_scale` in
refinement passes and 1 in the planner. The global and concept contrasts form
one correction that is projected and bounded jointly
(`krea2_guidance_ops.apply_correction`). Before this change, a stage could
change only its window, `m_stage` (all operators together) and `beta`; the
planner could change nothing.

**F2. Compensation is separate.** `compensation_offset = beta log(N / N_ref)`
is added to the text-key log-odds of every guided block at every in-window
evaluation; it is not multiplied by `s`, the block multiplier or `m_stage`.

**F3. The first trajectory stage ignores post-release planner evaluations.**
With Euler, the first stage starts from the clean state of the
composition-locked prefix (`slrd_runtime._run_resolution_ladder`,
`flow_euler_locked_clean_state` over `anchors_x0[:release]`). With zero coarse
and mid lock strengths, no later consumer in the trajectory ladder reads
planner predictions after the release (planner fidelity/detail anchoring
belongs to the planner-final img2img modes), so planner evaluations after the
release change the completed planner but not the refinement. This is now
verified bitwise in the native smoke (`smoke_krea2_asag_stage_policy.py`):
two planner guidance windows that differ only after the release give
different completed planners and bitwise-identical final outputs. Band locks,
when enabled, read post-release planner predictions; non-Euler first stages
integrate the locked prefix with planner predictions and, by the same code
path, read no post-release planner prediction (not separately tested).

**F4. Aggregate competition is not attribute-selective.** At fixed Q/K/V the
positive-anchored competition term is `(p - q)(T - I)`: it rescales how much
each image token attends to the positive text in aggregate. It contains the
positive text read-out `T` but no term that distinguishes the tokens on which
two prompts differ. The content term `q (T - R)` is the difference of what the
image reads from the positive and the reference text at the reference's text
mass; for a matched counterfactual reference it is the part that can carry an
attribute-specific direction. Contextual text encoding and later blocks
distribute a one-attribute prompt difference over the whole representation,
so neither term is spatially localized by construction.

**F5. Shared bound.** Global and concept corrections are added before
projection and the bound. A large concept term can rotate the pooled
correction and, where the bound is active, scale both terms down together.
The realized map is linear per token for `correction_l1`, `correction_l2` and
`none` (fixed bound factor and projection sign), so the delivered correction
is exactly attributable to the two references under that map; it is not
equal to what either reference would deliver alone.

## 3. Implementation

**Per-role policies.** `StageOverride` gains a `planner` role and optional
absolute replacements of `strength`, `concept_strength`,
`text_attention_gain`, `sigma_schedule`, the ramps and the ramp domain, and an
optional window (inherit). Inheritance is from the shared settings only; the
last override of a role replaces its whole override; the shared
configuration is copied, never mutated; every role configuration is validated
at construction with the shared rules (references, execution, strict fast
path, composed coefficients). `refinement_strength_scale` keeps its legacy
meaning as a multiplier of all refinement operators except compensation; the
absolute replacements are a separate operation, not a second scaling
convention. Defaults and saved workflows (appended optional widgets) execute
the same configuration and paths.

**Operator ramps.** Per-operator multipliers `m(u) = end + (start - end) u`
for the global contrast, the concept contrast, the log gain (geometric in
odds) and the compensation offset. `u` is either pass progress (first to last
evaluated knot of the pass's sampler sigmas, so the first and last evaluations
get exactly `start` and `end`) or window progress (the `sigma_schedule`
domain). A neutral ramp multiplies by exactly 1. A reference with a zero
multiplier at an evaluation is not encoded or propagated there.

**Delivered attribution.** With `diagnostics` on and both references active,
the bounded correction is split by the realized per-token projection/bound map
(bound factor held fixed). The parts sum to the bounded correction in exact
arithmetic; the FP32 residual is reported (`attribution_residual_rms`). The
bounded correction is not the realized displacement `out - B`, which also
contains the rounding of the addition.

**First-stage source.** `first_stage_source` replaces the first stage's clean
component by `C_r + b (C_p - C_r)` (`C_p` the completed planner) with the
planner-coupled noise (single-variable isolation of the first stage's
source) or fresh noise (ordinary restart), keeping the first stage's release
sigma, schedule and evaluation count. It is an initialization: the
refinement denoises normally afterwards, and nothing anchors later
evaluations to the planner. Later stages restart from the stage below, so
their inputs change with the source; under `trajectory_auto` their restart
sigmas and evaluation counts are selected from those inputs and can change
too. `regeneration_mode = trajectory` restarts every later stage at the
release sigma and is the fixed-schedule comparator. Fresh first-stage noise
also changes every later stage's noise with `restart_noise = coupled`, not
with `restart_noise = independent`.

**Per-evaluation provenance.** Each pass logs its effective configuration and,
per guided evaluation, the sigma, schedule-times-stage weight, ramp
multipliers and compensation offset. Resolution records carry the ramp
multipliers.

## 4. Hypotheses and what discriminates them

| # | Hypothesis | Discriminating evidence |
|---|---|---|
| H1 | Late planner guidance improves establishment but is discarded by the trajectory handoff | completed planner improves with a later planner window; final unchanged with `trajectory`, improved with `completed_planner_coupled_noise` |
| H2 | The completed planner injects low-resolution texture or geometry that refinement cannot remove | `completed_planner_*` at `b = 1` loses fine geometry or adds artifacts relative to `trajectory`; intermediate `b` trades it off |
| H3 | Recovery needs strong refinement guidance late, not early | late-strong ramp matches or beats constant full strength on attribute; early-strong ramp does not |
| H4 | Detail artifacts at high compensation come from its late, low-noise evaluations | compensation ramp `1 -> 0` keeps the detail correction and removes duplications seen with constant compensation |
| H5 | Attribute adherence needs content-bearing concept guidance | concept content-only or combined improves the attribute at small strength where competition-only does not |
| H6 | The shared bound suppresses the appearance correction when the concept is added | `delivered_attribution` global RMS drops and `clip_fraction` rises when concept guidance is added |

## 5. Protocol (real checkpoint; minimal, sequential)

Hold fixed: checkpoint, LoRAs, the realized prompt, seeds, sampler and
scheduler, step count, stage sizes, `composition_lock_sigma`, restart policy
and noise (except where an arm names them), the global reference,
`anchored_fast_path`, and every widget not named. Run diagnostics only in separate measurement runs (they change the
execution route; see the ASAG documentation). Select seeds by failure regime
before running arms: planner success/final failure, planner failure/final
success, both failing, both succeeding.

**P1 - Handoff dependency (H1, H2).** On seeds where a later planner window
visibly improves the completed planner:
`trajectory` vs `completed_planner_coupled_noise` (`b` = 1, then 0.5) vs
`completed_planner_independent_noise` (`b` = 1). Run the arms first with
`regeneration_mode = trajectory` (every later stage restarts at the release
sigma: same schedule and evaluation counts in every arm), and with
`restart_noise = independent` for the independent-noise arm so that only the
first stage's noise differs. Then repeat under the production
`trajectory_auto` and compare each arm's logged restart sigmas and step
counts: where they differ, the adaptive result combines the source effect
with the schedule's response to it and is reported as such. Endpoints:
completed planner (unchanged across arms), final attribute, fine geometry,
identity, additions.

**P2 - Planner establishment (A).** Refinement fixed by explicit `refinement`
override values. Planner override arms: shared; later planner window; planner
`text_attention_gain` 1.1-1.25; planner `strength` +5-10 %; planner
`concept_strength` small (with a matched counterfactual). Primary endpoint:
the raw completed planner. Then whether improvements reach the final under
`trajectory` and under the best P1 source.

**P3 - Concept selectivity (H5, H6).** `concept_decomposition = independent`,
concept strength small (0.25-0.5): none; competition-only (positive-anchored);
content-only; both. Separately planner-only and refinement-only. One
measurement run per arm with `diagnostics` on and `anchored_fast_path = auto`
for `joint_references`, `delivered_attribution` and `clip_fraction`. Then
omission vs opposition counterfactuals for the best arm.

**P4 - Refinement timing (H3, H4).** Compensation fixed. Refinement arms with
`ramp_domain = pass`: constant 1; constant 0.75; global ramp `1 -> 0.6`;
global ramp `0.6 -> 1`. Then, if one interval matters, the concept or
compensation ramp concentrated there (for example compensation `1 -> 0`).

**P5 - Generalization.** The best configuration on other attribute classes
(asymmetric expressions, small mechanical objects, garment details, precise
poses, relations) with seeds from each failure regime.

Classify every paired seed as preservation, loss, recovery or failure from the
raw planner and the final output, and record partial realization, identity,
anatomy and cardinality, geometry, composition drift, unsolicited additions
and overall preference. Blind the human comparison. Embedding similarity or
latent RMS is not evidence of a localized attribute.

## 6. Interpretation limits

* Execution checks (unit tests, tiny random-weight native smokes) establish
  arithmetic, inheritance, routing and the F3 dependency. They establish
  nothing about image quality, the production checkpoint, INT8 kernels or
  speed.
* The delivered attribution is exact only for the realized bound factors and
  projection signs.
* Pass-progress ramps depend on the pass's sampler sigmas; with retimed or
  independent restart grids the knots move with them.

## 7. Deferred until evidence exists

* Frequency-selective or feature-level planner transfer: only if P1 shows
  that `C_p` carries the attribute and also the low-resolution artifacts of
  H2, which `b` alone cannot separate.
* Independent global and concept bounds: only if P3 shows that the shared
  bound suppresses the global correction (H6).
* Token-group or query-dependent concept guidance: only if content-bearing
  matched concept guidance (P3) is not selective enough.
