# Krea 2 Normalized Attention Guidance (NAG)

`Krea 2 Turbo Flow-Aligned Regenerate` can apply Normalized Attention Guidance
(Chen et al., *Normalized Attention Guidance: Universal Negative Guidance for
Diffusion Models*). NAG gives Krea 2 Turbo a working negative prompt at
**CFG 1.0**, where classifier-free guidance evaluates no negative branch.

NAG is off by default. Saved workflows run unchanged.

## How to use it

1. Encode the negative prompt with the Krea 2 text encoder (CLIPLoader type
   `krea2`) and connect it to the sampler's existing `negative` input. No
   separate negative input or second text encoding is needed.
2. Keep `cfg` at **1.0**.
3. Set `nag_enabled` to true. Start with the defaults below.

`workflows/krea2-nag.api.json` is a minimal API-format example (load it with
ComfyUI's workflow import; the model file names are placeholders for your own).

The negative conditioning must be one plain text entry. Area, mask, timestep
range, hooks, control and reference entries are rejected before sampling,
because a single NAG text context cannot represent them.

## Equations and parameter convention

For every Krea 2 transformer block, image attention is evaluated twice from the
**same** image queries, keys and values: once with the positive text keys and
values (`A_pos`), once with the negative text keys and values (`A_neg`). Then,
per image token:

```text
guided     = A_pos + phi * (A_pos - A_neg)      = (1 + phi) * A_pos - phi * A_neg
ratio      = ||guided||_1 / ||A_pos||_1
normalized = guided * min(1, tau / ratio)
output     = (1 - alpha) * A_pos + alpha * normalized
```

- `nag_scale` is **phi**, the extrapolation amount. The official NAG pipelines
  and ComfyUI's built-in `Normalized Attention Guidance` node name the positive
  coefficient `nag_scale`; their value is `phi + 1`. A `nag_scale` of 3.0 here
  equals 4.0 there.
- The L1 norms run over the attention features of one token (all heads
  concatenated), independently for every token and batch row.
- The arithmetic is FP32; the result returns to the model's activation dtype.
- `nag_scale = 0` or `nag_alpha = 0` is an exact identity and runs the native
  sampler without NAG.

| Setting | Default | Range | Meaning |
|---|---:|---|---|
| `nag_enabled` | false | | Turn NAG on. |
| `nag_scale` | 3.0 | 0–30 | phi. Larger values push further from the negative prompt. |
| `nag_tau` | 2.5 | 1–10 | Upper bound of the per-token L1 ratio. Lower values clip strong guidance sooner. Values below 1 would also shrink unguided attention and are rejected. |
| `nag_alpha` | 0.25 | 0–1 | Blend between positive attention (0) and the normalized guided attention (1). |
| `nag_stage_scope` | all | all, planner_only, refinement_only, intermediate_only, planner_and_intermediate, final_only | Which diffusion resolutions use NAG. |
| `nag_sigma_start` | 1.0 | 0–1 | Largest denoiser sigma that uses NAG (inclusive). |
| `nag_sigma_end` | 0.0 | 0–1 | Smallest denoiser sigma that uses NAG (inclusive); must be below `nag_sigma_start`. |

The defaults (phi 3.0, tau 2.5, alpha 0.25) are within the range of the official
Flux NAG examples (official `nag_scale` 3 to 5, i.e. phi 2 to 4; tau 2.5 and
alpha 0.25 are the official Flux processor defaults). They are starting points,
not values validated on Krea 2 Turbo. A small first sweep is phi 1, 3 and 5 at
tau 2.5 and alpha 0.25.

### Stage scope

- `planner_only`: the low-resolution planner (or the first segment of
  `spectral_progressive`). Higher-resolution passes run without NAG. In
  trajectory modes, composition-locked target steps reuse the guided planner
  predictions.
- `refinement_only`: every higher-resolution diffusion pass. The planner is unguided.
- `intermediate_only`: every intermediate diffusion resolution, without guiding the planner or output-resolution pass.
- `planner_and_intermediate`: planner plus every intermediate diffusion resolution.
- `final_only`: output-resolution diffusion only.
- `all`: every diffusion pass.

A scope that guides only one side of a handoff changes the guidance field at
that handoff; the Scale-Locked solver contracts are unchanged:

- `refinement_only` in trajectory modes: composition-locked target steps
  receive the unguided planner predictions (and, for SA-Solver PECE, the
  unguided corrected planner anchors), and the target model is guided from the
  lock release on. Multistep solver history across the release therefore
  combines unguided planner predictions with guided target predictions, in the
  same way it already combines planner predictions with target predictions.
- `planner_only`: locked target steps reuse guided planner predictions, then
  the target model continues without NAG after the release. The completed
  planner latent passed to later stages is the guided result.
- Every pass starts a fresh Spectrum session, so forecast history never spans
  a handoff.

`planner_final_native_refine` denoises only the intermediate resolution
before learned-only output enlargement, so that diffusion pass is intermediate
for guidance even though it uses the final solver. `planner_final_upscale_only`
performs no refinement evaluations. Learned-only enlargement never evaluates
the denoiser and is never guided. A scope with no matching diffusion stage is
rejected before sampling; a combined scope can still select its planner. When `composition_lock_sigma` fully
locks every target step of a trajectory run, the planner's predictions replace
every target prediction: the target model is skipped, or, with a latent noise
mask, evaluated and its output discarded. `all` still guides the planner;
`refinement_only` and `final_only` cannot affect the output and are rejected
before sampling when all target predictions are fully locked.

### Sigma window

The window compares the actual denoiser sigma of each model evaluation (the
flow sigma in [0, 1] that ComfyUI passes to Krea 2), not a step index or
model timestep. Shortened, retimed and restarted stage schedules therefore use
the same window, and ER-SDE/SA-Solver's offset first sigma is handled
correctly. A partial window reads the evaluation's sigma once per model call.

Before sampling, the node rejects a window only when that is conclusive: when
the planner is the only active stage (`planner_only`, or a wider scope whose
other stages are absent in the regeneration mode, such as `all` with
`planner_final_upscale_only`), a window containing no sigma the planner
evaluates. Refinement
passes evaluate sigmas that are only determined during sampling (the exact
img2img start sigma, spectral-progressive alignment of a new segment's first
sigma, restart retiming in `trajectory_auto_native`), so they are not
pre-checked. After sampling, every pass in scope whose evaluated sigmas all
missed the window is logged, and a run in which NAG guided no evaluation at
all fails.

Window membership is decided in FP32, the precision in which Krea 2 carries
sigmas: `sigma_end <= sigma <= sigma_start` after rounding all three to
float32. Widget values are double precision and often carry decimal
round-off (for example `0.5000000000000001` for 0.5), whereas the evaluated
sigma is the float32 value 0.5. An earlier comparison in double precision
excluded such an evaluation even though the window was meant to include it.

Behavior change: a window edge that equals an evaluated sigma up to that
round-off now includes the evaluation. With `planner_final_img2img`, a window
ending at the img2img start sigma (for example both 0.5) now also guides the
first evaluation of each refinement pass when the scope includes refinement.
To guide only the planner, set `nag_stage_scope` to `planner_only` instead of
relying on the window edge.

See [ASAG stage scheduling](krea2-asag.md#stages) for the full scope table
and computation notes.

## Implementation

NAG uses the native ComfyUI Krea 2 model; no transformer code is copied and no
forward is replaced.

- A native `post_input` patch, which runs after positive text fusion, encodes
  the negative conditioning with the model's own text fusion and text
  projection (active LoRA/DoRA weights included) and appends the negative text
  rows after the image rows.
- For that model evaluation only, it arms an attention override. Each native
  block computes Q/K/V projections, QK normalization, RoPE, the sigmoid gate,
  output projection, modulation and MLP once for the whole sequence, so image
  work is not duplicated. The override evaluates the positive context
  `[positive text | image]` and the negative context over
  `negative text` + `image` as two attention calls with the block's own
  attention backend, applies NAG to the image rows, and passes
  `[positive text | guided image | negative text]` to the native gate and
  output projection.
- With native dispatch to an order-insensitive dense route (a global PyTorch
  SDPA, basic, split, sub-quadratic, xformers or flash function), both
  contexts are views of the joint Q/K/V: the positive context is its prefix,
  the negative context its `[image | negative text]` suffix. This removes the
  explicit Q/K/V reconstruction; backends may still allocate internally (for
  example to make inputs contiguous). RoPE is already applied, so exact dense
  attention is equivariant to permuting query, key and value rows together,
  and the suffix order computes the same attention up to floating-point
  reduction order (verified on CPU with PyTorch SDPA).
- Token-block quantized or approximate routes (global SageAttention,
  per-block Comfy Kitchen INT8 or Sol attention, unrecognized per-block
  methods) and every explicit override (model attention selector, KJ Sage,
  Sol-Krea2) receive the negative context as `[negative text | image]`, the
  native text-prefix order, so their token grouping matches a native
  evaluation of that context. This needs one copy of the image Q/K/V.
- The negative conditioning is copied into a private snapshot when a pass is
  set up, so later changes to the source CONDITIONING cannot affect it.
- The negative text stream evolves through every block from its own attention
  over `[negative text | image]`; the positive text stream as in native Krea 2.
  Only the guided image stream continues. Native output selection returns the
  image rows exactly as without NAG.
- NAG is applied to the attention output before the sigmoid gate and output
  projection, matching the attention-output placement of the official
  implementation and of ComfyUI's built-in node.

Fully composition-locked target steps still skip the model entirely: NAG adds
no evaluation. Planner predictions captured for the lock, and target
predictions before the Scale-Locked correction, include NAG whenever NAG is
active for that evaluation.

## Compatibility

| Component | Status |
|---|---|
| Krea 2 node samplers | Every sampler the node offers runs NAG-enabled in the CPU integration test (two-stage trajectory ladder). Fully composition-locked target passes are tested with Euler, DPM++ 2M and SA-Solver PECE. |
| Regeneration modes | NAG-enabled CPU tests cover `trajectory` (manual and explicit stages, fully locked), `trajectory_auto` and `trajectory_auto_native` with `auto_two_passes`, `planner_final_img2img`, `planner_final_native_refine`, `planner_final_upscale_only` (planner scope), `spectral_progressive`, masked latents and batch 2. Every stage scope and a partial sigma window are tested with Euler. |
| CFG other than 1.0 | Rejected. |
| Native attention backends (PyTorch SDPA, Sage, Flash, xformers) | Both contexts use the selected backend. CPU tests use SDPA; GPU backends are not validated here. |
| Per-block `ComfyAttention` preferences (e.g. Comfy Kitchen INT8 or Sol attention) | Dispatched explicitly for both contexts, in native text-prefix order. Not GPU-validated here. |
| Sol-Krea2 (ComfyUI-Sol-H3) attention override | Both contexts are routed through it with their own `[text \| image]` prefix; Sol applies its token threshold to each, so one context can be sparse while the other is dense. NAG records Sol's sparse calls per context for Spectrum. Verified with Sol's wrappers and an exact CPU stand-in for its CUDA kernel (Euler and SA-Solver PECE, including a mixed route); the sparse kernel's approximation of the NAG difference is not validated on GPU. |
| Spectrum Krea 2 | Forecasting qualified with the companion Spectrum release that recognizes NAG; history restarts at the NAG sigma-window boundary, and Sol routes are tracked per NAG context. CPU tests demonstrate forecasts with Euler in the Scale-Locked sampler and with Euler and SA-Solver PECE in Spectrum's own native test. Older Spectrum versions fall back to native evaluation with a logged reason. |
| Quantized weights (FP8/INT8 ops), LoRA/DoRA weight patches | NAG calls the model's own modules, so active patched or quantized operations apply to both text paths and the image path. LoRA-style weight patches are covered by a CPU test; quantized checkpoints are not validated here. |
| Production ModeExplorer | Requires [ModeExplorer v0.2.0](https://github.com/xmarre/ComfyUI-ModeExplorer/releases/tag/v0.2.0) and [Spectrum v0.3.0](https://github.com/xmarre/ComfyUI-Spectrum-Krea2/releases/tag/v0.3.0) when forecasting is used. ModeExplorer edits only the NAG-combined generated-image rows; its auxiliary references use NAG with isolated counters. ReDiverse-FT is supported by the same ModeExplorer overlay; active ReDiverse-TF, research capture and projection guidance are not qualified. |
| Core Model Attention Backend (PyTorch, Comfy Kitchen INT8), KJ Sage loader/patch override | Recognized dispatchers are preserved for both contexts, with native text-prefix ordering. A downstream core Model Attention Backend selector replaces KJ Sage Auto; when Kitchen is selected, both NAG contexts use Kitchen. GPU numerical behavior and memory remain unvalidated. |
| Diff-Aid, ComfyUI's `Normalized Attention Guidance` node, other attention/input patches or unknown attention overrides | Rejected before sampling. Unknown overrides are identified by their module and qualified name. |
| ComfyUI Model Sparse Attention (BlockSparseAttention) | Rejected before sampling, in either node order and with any token threshold: it re-installs its attention override at every sampling step. |
| Multi-GPU work splitting | Rejected before sampling. |
| Reference latents (Krea 2 edit/reference conditioning) | Rejected before sampling (positive conditioning) and if they reach the model. |
| Quantized production checkpoints, Comfy Kitchen INT8/Sol attention, the Sol CUDA kernel, the DoRA runtime-bypass loader, GPU backends | Not validated; require GPU runs. |

## Cost

Per guided evaluation NAG adds one text fusion pass of the negative prompt;
Q/K/V, gate, output projection, modulation and MLP for the negative text rows;
and one additional attention call per block over the negative context, which
includes the full image-to-image attention. Planner-only scope limits the extra
attention to the small planner canvas. These are expected costs, not
measurements.

Additional activation memory per block attention, from the source (analysis
only, not measured). `I` is the image token count (`H*W/256` pixels), `D` the
model width (6144 for Krea 2), 2 bytes per BF16 element; one `I x D` tensor is
about 0.77 GiB at 4096x4096 pixels (65,536 image tokens), 0.19 GiB at
2048x2048:

| Dispatch | Extra live tensors during one block's attention |
|---|---|
| Native dispatch to an order-insensitive dense global function | No explicit Q/K/V reconstruction (backend-internal allocations are not covered by this analysis). One additional attention output (`I x D`) while NAG combines the two outputs and assembles the result; NAG's FP32 temporaries are bounded to a few 64 MiB chunks. |
| Order-sensitive routes and explicit overrides (global Sage, per-block Kitchen/Sol, model attention selector, KJ Sage, Sol-Krea2) | As above, plus one copy of the image Q, K and V (`3 x I x D`, about 2.25 GiB at 4096x4096) during the negative call. |
| Comfy Kitchen INT8 (per block or selector) | As the previous row. In addition, ComfyUI's container path normally lets the INT8 backend release the full-precision Q/K/V after prequantization; any attention override receives plain tensors, so under NAG the full-precision Q/K/V (`3 x (I + text) x D`) stay alive during both attention kernels. Not measured. |

Measure peak VRAM on the target GPU before relying on NAG at the largest
resolutions. The Sol reconstruction copies and the Comfy Kitchen container
lifetime above are unresolved and unmeasured; Comfy Kitchen INT8/Sol attention
could not be executed in the CPU test environment.

## Verifying that NAG and forecasting are active

With NAG enabled the sampler logs:

- `Krea 2 NAG enabled: ...` with the effective parameters and the attention
  dispatch (global backend, per-block ComfyAttention or Sol-Krea2).
- One `Krea 2 NAG pass N (planner|highres): requested_predictions=...
  native_forwards=... nag_forwards=... unguided_forwards=...
  guided_attention_calls=...` line per model pass, or `no model evaluation
  (fully composition-locked)` for a pass whose every prediction the lock
  answers. The run fails if a guided evaluation did not reach every block, or
  if a pass requested predictions but ran no native forward (another wrapper
  replaced the model). A pass whose evaluated sigmas all missed the window
  logs a warning.
- With Spectrum: `Spectrum Krea 2: NAG-conditioned forecasting qualified (...)`
  or a `rejected` warning with the reason, and a `nag` section in each
  `Spectrum Krea 2 summary`: `nag_actual` (guided evaluations witnessed from
  NAG's own counter), `nag_actual_expected` (from the sigma window),
  `nag_forecast` (feature forecasts from guided history),
  `nag_pece_solver_skip` (guided SA-PECE predicted phases owned by the
  solver) and `regime_resets`. A mismatch between witnessed and expected
  guided evaluations disables forecasting for that pass.

`requested_predictions` counts predictions the sampler asked for (Spectrum
forecasts included); `nag_forwards` counts native model evaluations with NAG;
`guided_attention_calls` counts block attention calls.

## What is and is not verified

Verified on CPU with real ComfyUI and a small random Krea 2 model: agreement
with an independent block-by-block reference implementation of the equations
above, shared (uncopied) image Q/K/V between contexts, single block execution,
dependence on the negative conditioning, batch independence, sigma-window and
stage-scope behavior, unchanged model call counts and locked-step skipping,
fully locked passes, nested invocations, the conditioning snapshot, and
cleanup after an interrupted run. The coverage of samplers and modes is listed
in the compatibility table.

Not verified: image quality, negative-prompt adherence, identity retention,
speed and memory on the real Krea 2 checkpoint and on GPUs. These require a
matched-seed comparison on real hardware.
