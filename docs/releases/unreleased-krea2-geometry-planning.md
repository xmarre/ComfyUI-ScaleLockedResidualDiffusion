# Krea 2 geometry-based resolution planning

## Behavior change

Krea 2 resolution planning, first trajectory refinement and two-step restart
retiming no longer depend on a fixed model-specific axis length.

- With `stage_planning=auto_two_passes` and no explicit stages, either
  automatic trajectory mode inserts exactly one intermediate aligned grid,
  using the geometric midpoint of the rounded planner and target dimensions.
  The first pass follows the planner trajectory until composition-lock release;
  the final pass restarts from the completed intermediate.
- Manual planning respects `max_stage_upscale`; explicit stages retain
  precedence. A zero manual cap disables intermediate stages.
- If the requested automatic two-pass plan has no distinct aligned
  intermediate, it fails explicitly before sampling.
- The legacy `trajectory_auto_native` value retains completed-handoff sigma
  retiming without a resolution gate. The legacy `planner_final_native_refine`
  value retains one intermediate img2img pass followed by learned-only final
  enlargement, but selects its grid geometrically.

For comparable output areas, landscape, portrait and square shapes now follow
the same policy. Rounded grids may differ slightly. Existing saved widget
values and socket ordering remain valid.

This deliberately changes the stage geometry, stochastic handoff sequence and
potential output for workflows using either legacy mode. Intermediate passes
can cost more GPU time and memory. Explicit stages are available when a
particular intermediate area is required. No image-quality equivalence is
claimed for changed sampling trajectories.

See [Automatic trajectory refinement](../krea2-auto-refinement.md).
