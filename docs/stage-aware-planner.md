# Optional Stage-Aware Planner Sizing

`Krea2TurboFlowAlignedRegenerate` exposes two optional controls at the end of its input list (preserving saved-workflow widget positions):

| Input | Default | Purpose |
| --- | --- | --- |
| `stage_aware_planner` | `off` | `off`: exact existing planner geometry. `min_area_drop_stage`: within `stage_aware_max_area_increase`, pick the smallest 16-pixel-aligned planner increase (preserving decimal megapixels and `max_stage_upscale`) that removes at least one refinement stage. |
| `stage_aware_max_area_increase` | `0.20` | Maximum fractional planner pixel-area increase (`0.20` = up to +20%). Inactive when `stage_aware_planner` is `off`. |

## Selection rule

1. Starts from the baseline 16-pixel-aligned planner size computed from `planner_megapixels` using the decimal megapixel convention (`1_000_000` px/MP) and its automatic stage count under `max_stage_upscale`.
2. Enumerates 16-pixel-aligned (even latent) candidate sizes strictly larger than the baseline, strictly smaller than the output latent, within `(1 + stage_aware_max_area_increase)` times the baseline area, and within `2.5%` of the target aspect ratio.
3. Accepts only candidates that round-trip identically through `latent_target_hw_from_megapixels`, strictly reduce the actual aligned stage count, and keep each aligned transition within `max_stage_upscale`. The cap applies to area growth, including the final transition.
4. Ranks qualifying candidates by fewest stages, smallest planner area, highest modal patch-group uniformity on the first refinement stage, and smallest aspect-ratio drift.

## Explicit-control precedence

When `stage_aware_planner` is `min_area_drop_stage`, it leaves the planner unchanged and logs the reason if:

- `regeneration_mode` is not `trajectory`, `trajectory_auto`, or `trajectory_auto_native`;
- explicit `stage_megapixels` are set;
- `auto_two_passes` is active;
- `max_stage_upscale <= 1.0` or the workflow is already single-stage;
- dropping to one stage would conflict with `first_stage_steps > 0`, `restart_stage_steps > 0`, `first_stage_source != "trajectory"`, or `first_stage_start_sigma > 0` (multi-stage drops such as `3 -> 2` remain allowed).
