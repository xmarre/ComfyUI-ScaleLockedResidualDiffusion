# Krea 2 first-stage comparisons

Use one ComfyUI API graph per run. Start with `basic-1024/fresh.api.json`.
Set the diffusion model, text encoder and VAE filenames to the installed files.
Keep them fixed within a comparison. The guided graphs need the Advanced
reference dependencies, including the ModeExplorer and Spectrum nodes even
when disabled. They request Spark and full fusion. Check the actual dispatch
and available memory before using a large canvas.

| Directory | Planner → intermediate → target (square pixels) | Profile |
|---|---|---|
| basic-1024 | 512 → 720 → 1024 | Basic, interpolation |
| guided-1024 | 512 → 720 → 1024 | Guided, learned enlargement of later stages |
| basic-3968 | 1152 → 2144 → 3968 | Basic, interpolation |
| guided-3968 | 1152 → 2144 → 3968 | Guided, learned enlargement of later stages |

Every graph uses seed 421844967928815, 14 simple steps, lock 0.60, zero
band locks, independent later restart noise and the original release suffix.
Every graph except `fresh_learned` enlarges the completed planner for the
first stage by interpolation, as the trajectory source does.
These settings define a test case. They carry no image-quality ranking.

## Comparisons within one directory

| Files (omit .api.json) | Question | Fixed controls |
|---|---|---|
| replay / fresh | What changes with a completed independent restart at ER order 1? | ER order 1 throughout |
| replay3 / order3 | Same question at order 3 | ER order 3 throughout |
| isolated1 / isolated3 | What changes with intermediate ER order alone? | Euler planner and final pass, independent completed start, fixed middle size and final grid |
| euler / fresh / pece | How does the intermediate solver affect the adaptive pipeline? | ER order 1 planner and final sampler, independent completed start |
| fresh / fresh_learned (guided only) | What changes with the configured first-stage enlargement? | Everything except `first_stage_upscale` |

The replay pairs change the source, forward noise and solver history together.
Adaptive runs can select different final grids. Comparing fresh with order3
also changes the planner and final solver order. Use the isolated pair to
remove those effects. The ER controls apply to every ER pass, so the
isolated pair uses Euler outside the intermediate stage. Its result is the
effect of intermediate order under an Euler planner, not under an ER-SDE
planner. A terminal interval has no higher-order correction. The selected
suffix has four intervals, so order three differs from order two on one
interval only. Expect small differences.

Guided runs use supplied reference conditioning, ASAG strengths 2.1 / 1 / 1,
correction L2 limit 1, text gain 0.75 and selective log odds with preserved
text mass. The semantic groups refer to the example microscope prompt. For
portraits, change the prompt and corresponding targets together in every arm.
Freeze wildcard expansions and upstream stochastic controls.

Inspect actual grids, substituted intervals, network forwards, synchronized
timings and peak GPU allocation. Record process RSS separately. Disable
diagnostics across all arms for timing runs. Compare decoded framing, geometry,
identity, prompt adherence, texture, duplicate contours, flecks and sharpening
at equal scale. Repeat with matched seeds. Solver parity and graph checks
cannot establish image quality.

This directory is the canonical copy. CI artifacts of it expire.
