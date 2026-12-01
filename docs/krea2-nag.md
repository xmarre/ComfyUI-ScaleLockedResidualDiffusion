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
| `nag_stage_scope` | all | all, planner_only, refinement_only | Which model evaluations use NAG. |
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
- `refinement_only`: every higher-resolution pass. The planner is unguided.
- `all`: both.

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

`planner_final_upscale_only` performs no refinement evaluations, so
`refinement_only` is rejected in that mode. Learned-only enlargement never
evaluates the model and is never guided.

### Sigma window

The window compares the actual denoiser sigma of each model evaluation (the
flow sigma in [0, 1] that ComfyUI passes to Krea 2), not a step index or
model timestep. Shortened, retimed and restarted stage schedules therefore use
the same window, and ER-SDE/SA-Solver's offset first sigma is handled
correctly. A partial window reads the evaluation's sigma once per model call.
The sampler rejects a window that contains no sigma of the configured schedule
before sampling, and reports an error if a run guided no evaluation at all.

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
  `[positive text | image]` and the negative context `[negative text | image]`
  as two attention calls with the block's own attention backend, applies NAG to
  the image rows, and passes `[positive text | guided image | negative text]`
  to the native gate and output projection.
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
| All Krea 2 node samplers (Euler, DPM++ 2M, RES, DEIS, iPNDM, iPNDM-V, gradient estimation, ER-SDE, SA-Solver, SA-Solver PECE) | Supported; covered by CPU integration tests. |
| All regeneration modes, automatic/manual/explicit stages, masked latents, batches | Supported; covered by CPU integration tests. |
| CFG other than 1.0 | Rejected. |
| Native attention backends (PyTorch SDPA, Sage, Flash, xformers) | Both contexts use the selected backend. CPU tests use SDPA; GPU backends are not validated here. |
| Per-block `ComfyAttention` preferences (e.g. Comfy Kitchen INT8 or Sol attention) | Dispatched explicitly for both contexts. Not GPU-validated here. |
| Sol-Krea2 (ComfyUI-Sol-H3) attention override | Both contexts are routed through it with their own `[text | image]` prefix. Verified with Sol's wrappers and an exact CPU stand-in for its CUDA kernel; the sparse kernel's approximation of the NAG difference is not validated on GPU. |
| Spectrum Krea 2 | Forecasting qualified with the companion Spectrum release that recognizes NAG; history restarts at the NAG sigma-window boundary. Older Spectrum versions fall back to native evaluation with a logged reason. |
| Quantized weights (FP8/INT8 ops), LoRA/DoRA weight patches | NAG calls the model's own modules, so active patched or quantized operations apply to both text paths and the image path. LoRA-style weight patches are covered by a CPU test; quantized checkpoints are not validated here. |
| ModeExplorer, Diff-Aid, ComfyUI's `Normalized Attention Guidance` node, other attention/input patches or unknown attention overrides | Rejected before sampling. These patches address tokens by position and would treat the appended negative text rows as image tokens. |
| Reference latents (Krea 2 edit/reference conditioning) | Rejected when they reach the model. |

## Cost

Per guided evaluation NAG adds: one text fusion pass of the negative prompt;
Q/K/V, gate, output projection, modulation and MLP for the negative text rows;
and one additional attention call over `[negative text | image]` per block,
which includes the full image-to-image attention. The negative context's Q/K/V
are copied into native `[text | image]` order for that call. These are expected
costs, not measurements; attention dominates at large resolutions. Planner-only
scope limits the extra attention to the small planner canvas.

## Verifying that NAG and forecasting are active

With NAG enabled the sampler logs:

- `Krea 2 NAG enabled: ...` with the effective parameters and the attention
  dispatch (global backend, per-block ComfyAttention or Sol-Krea2).
- One `Krea 2 NAG pass N (planner|highres): native_forwards=... nag_forwards=...
  unguided_forwards=... guided_attention_calls=...` line per model pass. The run
  fails if a guided evaluation did not reach every block, or if a pass in scope
  executed no native forward (another wrapper replaced the model).
- With Spectrum: `Spectrum Krea 2: NAG-conditioned forecasting qualified (...)`
  or a `rejected` warning with the reason, and a `nag` section in each
  `Spectrum Krea 2 summary` (`nag_actual`, `nag_forecast`, `regime_resets`).

`nag_forwards` counts model evaluations; `guided_attention_calls` counts block
attention calls. Spectrum's `nag_forecast` counts forecasts served from
NAG-conditioned history; those evaluations do not run the model.

## What is and is not verified

Verified on CPU with real ComfyUI and a small random Krea 2 model: agreement
with an independent block-by-block reference implementation of the equations
above, shared image Q/K/V between contexts, single block execution, dependence
on the negative conditioning, batch independence, sigma-window and stage-scope
behavior, unchanged model call counts and locked-step skipping, and cleanup
after an interrupted run.

Not verified: image quality, negative-prompt adherence, identity retention,
speed and memory on the real Krea 2 checkpoint and on GPUs. These require a
matched-seed comparison on real hardware.
