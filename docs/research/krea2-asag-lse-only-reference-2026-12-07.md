# Krea 2 ASAG: LSE-only reference partitions and the shared anchored direction

Date: 2026-12-07. Status: implemented as the opt-in `anchored_fast_path` setting (default `off`). Verified on CPU (exact kernels, a value-free CPU score reduction, the Triton kernel in the Triton interpreter, INT8-like stand-ins). The CUDA Triton kernel, GPU timing and GPU memory are **not measured**; see the GPU protocol in section 8.

Related records: [positive-anchored competition](krea2-asag-positive-anchored-competition-2026-12-07.md), [quantized partitions](krea2-asag-quantized-partitions-2026-12-06.md), [competition guidance](krea2-asag-competition-guidance-2026-12-06.md).

## 1. Empirical context

Pure positive-anchored competition at strength 2.0 is the current experimental production configuration. The evidence for that is operator-reported real-checkpoint observation, not a controlled study:

- The single-stream continuous configuration (strength 2.0, anchor 0.75) reproduced the predicted workload reduction on the GPU workflow: 280 guided blocks, 280 instead of 560 reference propagations and reference attention calls, 1,400 instead of 2,240 partition calls, and unchanged 280 quadratic INT8 image partitions.
- Observed end-to-end times: dual-stream hybrid 73.30 s, single-stream anchor 0.75 71.36 s, anchor 0.8125 69.96 s. The dual-stream run was landscape and the continuous runs portrait, with different positive-prompt hashes; these are workflow observations, not a performance comparison.
- The first continuous outputs differed from the hybrid without being apparently worse. Anchor 0.8125 corrected an anatomical defect seen at 0.75 and cleaned up other regions.
- On one complicated prompt with one seed, anchor behavior was non-monotonic: 0.50 succeeded (different composition), 0.75 and 0.85 failed, 0.95 and 1.00 succeeded.
- Multi-seed testing then showed anchor 1.00 consistently giving better or more adequate requested body proportions, particularly for dwarfism-related prompt adherence, without an observed consistent downside.

These observations do not show that pure anchoring improves quality universally, that it removes subject duplication, or that it raises Krea 2's native resolution limit. Other prompts can favor other anchors; the continuous basis stays available and unchanged, and factory defaults are unchanged.

A working hypothesis consistent with them is that the contrastive regulation of text-versus-image attention mass (the coefficient `p - q`), rather than direct injection of the reference's value output, carries much of the observed benefit. The reference still acts on the correction through `q`, and through its own evolving text stream. This is a hypothesis; nothing here tests it.

## 2. What the anchored operator reads

Per image query and head, with image-key, positive text-key and reference text-key partitions `I`, `T`, `R`, their log-sum-exps `L_I`, `L_T`, `L_R` and the optional odds gain `g`:

```
p = sigmoid(L_T - L_I + log g)       q = sigmoid(L_R - L_I + log g)
B = I + p (T - I)
C = s (p - q)(T - I)                 (positive-anchored, competition only)
B + C = I + [p + s (p - q)](T - I)   (before projection and bound; not clamped)
```

`s` is strength x competition weight x block x sigma x stage. `p - q` is evaluated with the existing stable factorization (`text_mass_difference`), never by subtracting rounded sigmoids.

The reference enters `C` only through `L_R = logsumexp(scale Q_image K_R^T)`. Its image-query value output `R = softmax(scale Q_image K_R^T) V_R` is not read. The previous runtime already skipped copying `R` to FP32 in this case, but still had the fused kernel compute and return `R`, a `(B, H, N_image, D)` tensor that stayed allocated through the whole chunked correction loop of the block.

**The reference text stream is still needed.** The reference text rows (queries over `[reference text | image]`) are propagated through every block with their value outputs: they produce the next block's reference keys, and with them `L_R`. Only the image-query reference partition becomes LSE-only.

### Eligibility (per reference)

A reference uses the LSE-only partition and the shared direction only if its resolved operator is `positive_anchored` (including `continuous` at anchor 1, which resolves to it), its content weight is 0, its competition weight is non-zero, the reference is active in the block, and diagnostics are off. Everything else reads `R` and keeps the full-output partition:

- interior continuous anchors (`a T + (1 - a) R - I`), the symmetric basis, positive-anchored content `q (T - R)`, and the undecomposed contrast `B - B_R`;
- diagnostics, which report reference-dependent quantities (raw contrast, the other basis's direction, coefficient ranges).

The decision is per reference: an eligible anchored global reference and a symmetric concept reference in the same block use different partitions. The image-key partition (value output needed for `B`), the positive text-key partition (needed for `B`) and the reference text-row partitions (stream propagation) are never computed LSE-only.

## 3. Kernel investigation

Requirements: natural-log LSE of `scale Q K^T` without value aggregation, without a `(B, H, Lq, D)` output and without materializing the full score matrix; FP16/BF16/FP32; the native token-major non-contiguous views; no host synchronization; qualification in the existing first-use self-check architecture.

| Candidate | Value-free | Output allocation | Notes |
|---|---|---|---|
| PyTorch Flash (`_scaled_dot_product_flash_attention`) | no | `(B, H, Lq, D)` | The current exact partition kernel; returns output and LSE. |
| PyTorch memory-efficient attention | no | `(B, H, Lq, Dv)` | Accepts a value head dim different from the query's (its meta function sizes the output by `value.size(-1)`), so a narrow value would shrink but not remove the aggregation and output; its LSE is padded to a multiple of 32. Not adopted. |
| FlexAttention | no | `(B, H, Lq, Dv)` | The LSE is an auxiliary output (`AuxRequest(lse=True)`) next to the attention output. |
| cuDNN SDPA | no | output + statistics | Same structure as Flash. |
| Comfy Kitchen INT8 attention with LSE (Comfy-Org/comfy-kitchen#390) | no | output + LSE | Quantized; text-key partitions stay exact under `partitioned_int8` by contract, so it is not a candidate. |
| Dense `matmul` + `logsumexp` in query chunks | yes | FP32 score chunk | Exact (FP16/BF16 values are exact in FP32), bounded memory, but writes and rereads FP32 scores and needs an FP32 query copy: more memory traffic than the fused kernel for typical reference lengths. Used on CPU and as a test oracle, not on CUDA. |
| **Triton online log-sum-exp (selected for CUDA)** | yes | `(B, H, Lq)` FP32 | One program per 64 image queries of one head; loops over 64-key tiles of the short reference with the running maximum and rescaled sum; reads `Q` once and writes 4 bytes per query and head. |

No existing PyTorch or Comfy Kitchen primitive returns the LSE without the value path, so the CUDA candidate is a small dedicated Triton kernel (`triton_reference_lse` in `krea2_guidance_ops.py`). It uses FP32 accumulation: native FP16 dot for FP16 inputs; FP32 upcast with a TF32 dot for BF16 inputs (BF16 values are exact in TF32, so the products are exact); IEEE FP32 products for FP32 inputs. Key tails are masked to `-inf` (no padding contribution); query and feature tails are masked on load and store; grouped key heads are supported (`h // group`), although the runtime passes Krea 2's already expanded keys. Batch, head and query-row base offsets are 64-bit (the native token-major query stride of 48 x 128 elements would overflow 32-bit offsets beyond 349,525 image tokens); offsets inside a tile stay 32-bit, and the key pointers advance by one tile per iteration. Triton is optional: without it the CUDA candidate fails qualification and `auto` falls back (section 4).

## 4. Contracts

**Qualification.** `lse_only_kernel(device, dtype, head_dim, text_kernel)` returns the first candidate that passes two first-use checks, cached per process and per full-output kernel (`text_kernel` is part of the cache key). Candidates: `triton_lse_only` on CUDA, `fp32_score_reduction_cpu` on CPU. Each call checks the structural contract again (no synchronization).

1. *Against FP64*: exact shape `(B, H, Lq)`, FP32, same device, finite, and within `LSE_ONLY_TOLERANCE = 1e-4` nats of the FP64 definition on probes covering unequal lengths, token-major slices at offsets, one query, 64-element tile tails on both axes, and large logits.
2. *Against the deployed full-output kernel* (`text_kernel`: the exact partition kernel the run selected for the positive text, image and reference text-row partitions). The original path computes `L_T`, `L_I` and `L_R` with that kernel, so an error common to its `L_T` and `L_R` cancels in `p - q`; the replacement computes `L_R` alone with another kernel. The full-output kernel's own qualification allows 0.12 nats at FP16/BF16, so two separately qualified kernels would not bound the change of `p - q`: a common 0.05-nat offset passes the full-output qualification and would add about `0.05/4` to `p - q`. On problems sliced from joint `[text | references | image]` token-major tensors (130 image queries crossing tiles, 48 text tokens; references identical to the positive text, perturbed by 1e-3, and independent with 77 tokens; unit logits, and 6x logits with gain 1.7), the check requires: reference LSEs of both kernels within `LSE_PAIR_TOLERANCE = 2e-4` nats; `p - q` with the replaced `L_R` within `MASS_DIFFERENCE_TOLERANCE = 5.1e-5` of the original path's, of equal sign beyond that, within it of zero for the identical reference, and no further from the FP64 value than the original's plus that tolerance; and the weighted anchored term `2 (p - q)(T - I)`, formed as the runtime forms it, within `2 x 5.1e-5 x max|T - I|` of the original decomposition and no further from FP64 coefficients on the observed `T` and `I` than the original plus that bound. A failure is a qualification failure: `auto` falls back, the strict modes raise.

Under `partitioned_int8` the image LSE comes from the INT8 kernel in both paths; `p - q` depends on `L_R` with slope `q (1 - q) <= 1/4` whatever `L_I` is, so the pair bound on the change carries over.

**Boundaries of qualification.** The probes are small (at most 130 queries). They establish conventions, masking, dtypes, numerical agreement and the pairing; they do not establish production-shape compilation, register or shared-memory limits, launch viability or speed at 82,134 queries x 48 heads. The launcher rejects, before launching, more than 65,535 batch x head programs, negative strides, and tile-local offsets of 2^31 elements or more (Krea 2 at batch 1: 48 programs, tile offsets about 0.4M elements). `auto` falls back only when selection or qualification fails; an error raised by a later launch, including an asynchronous CUDA error, propagates and is not converted into a fallback. The CPU reduction runs with autocast disabled, so an enclosing autocast region cannot lower its matmul precision after qualification.

**Numerical criterion.** An error `e` in `L_R` changes `q` by `q (1 - q) e <= |e|/4` to first order, and `p - q` by the same amount; the FP64 bound gives `|delta(p - q)| <= 2.5e-5` against exact arithmetic, and the pair bound `<= 5.1e-5` against the original path, and the measured errors against FP64 (CPU kernel and Triton interpreter, FP16/BF16/FP32, 77 reference keys) are below 1e-6 nats at unit-scale logits (`|L| ≈ 5`) and up to 1.1e-5 nats at `|L| ≈ 25`, which is FP32 rounding of the result. The CUDA kernel's errors are not measured; the benchmark script reports its difference from the full-output kernel's LSE, and first-use qualification checks it against FP64. The sign of `p - q` is not guaranteed where `|p - q|` is within that bound: this is an independent error in `L_R`, unlike a common error in `L_I`, which cannot flip the sign. Corrections there are small by construction, `|C| <= s |delta(p - q)| |T - I|`. The unit tests check the bound and sign agreement wherever `|p - q|` exceeds it, including nearly equal masses.

**Selection (`anchored_fast_path`).**

| Value | LSE-only reference partition | Shared `T - I` | Without a qualified LSE-only kernel |
|---|---|---|---|
| `off` (default) | no | no | — (original path) |
| `auto` | eligible references | yes | full-output partition, logged once |
| `required` | eligible references | yes | error before the first output |
| `lse_only` (A/B arm) | eligible references | no | error |
| `arithmetic_only` (A/B arm) | no | yes | — |

`required`, `lse_only` and `arithmetic_only` also need diagnostics off and at least one eligible active reference, checked when the settings are built. `auto` with diagnostics on, or with no eligible reference, runs the original path. Presets other than `advanced` and `matched_prompt` fix the value to `off`. The setting is the last widget of the settings node; saved workflows load it as `off`.

**Witnesses.** With the setting other than `off`, the per-pass log adds `reference_lse_only_calls`, `reference_full_output_calls` (text-reference image-query partitions of each kind; they sum to the text-reference attention calls) and `shared_direction_terms` (anchored competition terms formed from the baseline's direction, per block and reference). Existing counters keep their meaning: an LSE-only partition still counts as a reference attention call and a partition call. The partitioned execution log line now names the image-key partition kernel separately and marks an INT8 one as approximate.

## 5. Shared anchored direction

The baseline uses `D = T - I` (`B = I + p D`) and the original anchored competition term computed `T - I` again. With the shared direction, `D` is formed once per FP32 chunk and the competition term is `D x (p - q) x competition weight`, in the same operation order. When no other consumer needs the FP32 text partition in the chunk (all references eligible or image-only), `D` is formed in the private FP32 copy of `T`, and the last eligible reference scales `D` in place; earlier ones use a copy. The values are bitwise those of the original path, which the tests enforce (unit level, and `arithmetic_only` versus `off` through the transformer, on exact and INT8-like partitions). Projection, bound (per token over all heads), accumulation order across references, output dtype and diagnostics are unchanged; the specialization does not run with diagnostics.

No scalar shortcut `I + (p + s(p - q)) D` is used: the bound and projection act on the flattened per-token vector over all heads, and `p - q` differs per head.

## 6. Savings

### Theoretical (production ladder; batch 1, 48 query heads, head dim 128, BF16)

Image tokens are 16 px each (8x VAE, patch 2). Krea 2 repeats its 12 key/value heads to 48 before attention, so the reference output has all 48 query heads.

| Stage | Image tokens | Reference output per guided block | Guided blocks | Output writes avoided |
|---|---:|---:|---:|---:|
| Planner 1408 x 2112 | 11,616 | 136.1 MiB | 224 | 29.8 GiB |
| Intermediate 2304 x 3440 | 30,960 | 362.8 MiB | 28 | 9.9 GiB |
| Final 3744 x 5616 | 82,134 | 962.5 MiB | 28 | 26.3 GiB |

- **Peak allocation.** Per guided block, the reference output was live through the block's correction loop, together with the image and positive-text partitions and the joint output. LSE-only removes one of these `(H, N_image, D)` buffers (up to 962.5 MiB at the final stage); the reference LSE (15.0 MiB FP32 at the final stage) is produced either way. Whether the process peak drops by that amount depends on whether this point is the step's peak and on allocator caching; it is not measured.
- **Value arithmetic.** `2 x 48 x 128 = 12,288` FLOP per image token and reference token, about `1.0e9 x N_r` FLOP per final block: negligible next to the quadratic image partition (about `1.7e14` FLOP per final block). The time effect is the output write (about 1 ms per final block at 1 TB/s; about 70 ms over the run).
- **Shared direction.** One FP32 subtraction pass (two reads and one write of the chunk) and one chunk-sized temporary (16.8 MB at 682 tokens) per chunk: per block `3 x N_image x 48 x 128 x 4` bytes of traffic, 6.1 GB at the final stage. That is about 0.4 s over the run at 1 TB/s. The FP32 conversion of `R` was already skipped before this work and is not counted.

These are upper-bound traffic estimates; launch overhead, caching and kernel efficiency decide the measured effect, and the quadratic INT8 image partition is unchanged.

### Measured

CPU only (correctness). No CUDA device was available for this work: kernel time, stage time, end-to-end time and peak memory are open (section 8).

## 7. Verification (CPU)

- Value-free CPU kernel and Triton kernel (interpreter) against FP64 for FP16/BF16/FP32, contiguous and token-major views, one query, 64-element tile tails, long and short references, grouped heads, large logits and several scales; broken kernels (base-2, wrong scale, padded, wrong dtype, NaN, raising, missing key, small offset) rejected by qualification and by the per-call contract.
- `q`, `p - q` and `s(p - q)(T - I)` from the LSE-only path against the full-output path and FP64 (random, nearly equal, positive and negative differences, large logits, gain), including the `|e|/4` bound and sign agreement outside it.
- Eligibility per reference (anchored, continuous at 1 and interior, symmetric, content > 0, diagnostics, zero weight, inherited and independent concept, `image_only` global, identity bound), strict-mode validation, preset pinning, widget order and saved-workflow default.
- Real-ComfyUI transformer (`tests/smoke_krea2_asag.py`): arms A (`off`), B (`lse_only`), C (`arithmetic_only`) and D (`auto`) for production, clipped L1 with block weights and gain, two anchored references with `legacy_nag`, anchored global with a symmetric concept (mixed partitions), and `image_only` with an anchored concept and one-sided projection. C equals A and D equals B bitwise; B differs from A by at most 3.8e-6 at output scale about 8, and both are within 5e-5 relative of the dense FP64 reference. Ineligible operators under `auto` are bitwise `off`. On `partitioned_int8` stand-ins (exact and INT8-like), every arm makes the same quantized image-partition calls, C = A and D = B bitwise, and B differs from A by at most 2.9e-6. These maxima are over the local and CI runs; the values vary by about 1e-6 between CPU hosts (BLAS summation order). Without a qualified kernel, `auto` equals `arithmetic_only` bitwise and the strict modes raise.
- Pair qualification: both kernels pass with PyTorch's CPU flash kernel as the full-output kernel (FP16, BF16, FP32; head sizes 64 and 128). A full-output kernel with a common 0.05-nat LSE offset passes its own FP64 qualification at FP16/BF16 and is rejected as a pair; a reference-only bias of half the pair tolerance passes and of three times it fails. The cache is keyed by the full-output kernel, and the runtime passes the selected one.
- Under `torch.autocast("cpu", dtype=torch.bfloat16)` the CPU reduction stays FP32 (error 5e-7 nats against FP64; the same unguarded reduction runs its matmul in BF16 and is off by 2.5e-2 nats on that problem).
- 64-bit addressing: a query view whose row 128 starts at element 2^31 (token stride 2^24, untouched storage pages unallocated) reduces correctly in the interpreter (error below 1e-5); with 32-bit row offsets the same launch crashes. Launch-limit rejections are tested.
- Mutation checks: 32-bit row offsets, no autocast guard, no pair check, and the runtime not passing the selected full-output kernel are each detected; so are padding keys contributing, a missing rescale of the running sum, a wrong grouped key head, a missing scale, eligibility ignoring the content weight, the LSE-only partition used for a reference that reads `R`, the shared direction scaled before its last user, and a dropped competition weight are each detected.

## 8. GPU protocol

1. **Kernel benchmark.** `python tests/bench_krea2_asag_reference_lse.py --dtype fp16 --json lse_fp16.json` first (the production attention inputs are FP16), then `--dtype bf16`. The first call also runs qualification on the device and prints the selected kernels or the failures. For each production stage and reference lengths 16 to 256 it reports median and minimum CUDA-event times of the full-output and LSE-only reference partitions and of the original and shared-direction chunk arithmetic, their peak allocation above the inputs, the maximum LSE difference, and whether the arithmetic outputs are bitwise equal.
2. **Workflow A/B.** The production configuration below, with only `anchored_fast_path` changed: A `off`, B `lse_only`, C `arithmetic_only`, D `required` (rather than `auto`, so that a kernel that fails qualification stops the run instead of turning it into the arithmetic-only arm). Arm C can be run before B and D: it uses no new kernel. Identical seed, expanded conditioning, reference conditioning, model, LoRAs, sampler, sigmas, stage sizes and output processing; ModeExplorer off, CFG 1, legacy NAG off, Euler 10/4/2, img2img start sigma 0.5, diagnostics off for timing.
3. **Record.** The run log's `reference_lse_only_calls` (expected 280 for B and D, 0 for C), `reference_full_output_calls` (280 for C, 0 for B and D; the three counters are not printed for A), `shared_direction_terms` (280 for C and D, 0 for B), and unchanged `reference_propagations` 280, `reference_attention_calls` 280, `partition_attention_calls` 1,400, `quantized_partition_calls` 280; the qualification log line naming `triton_lse_only`; stage and end-to-end times; `torch.cuda.max_memory_allocated` / `max_memory_reserved` per stage; planner and final latent differences (C against A should be zero; B and D small); visual differences.

```
preset: advanced
enabled: true
strength: 2.0
reference_mode: provided_conditioning
normalization: correction_l2
correction_limit: 1.0
text_attention_gain: 1.0
execution: partitioned_int8
projection_enabled: true
orthogonal_retention: 1.0
parallel_retention: 1.0
expansive_retention: 1.0
contractive_retention: 1.0
content_strength: 0.0
competition_strength: 1.0
competition_basis: continuous
competition_anchor: 1.0
concept_strength: 0.0
concept_decomposition: inherit
text_residual_enabled: false
text_residual_strength: 0.0
sigma_start: 1.0
sigma_end: 0.5
sigma_schedule: constant
stage_scope: all
refinement_strength_scale: 1.0
block_selection: all
diagnostics: false
anchored_fast_path: off | lse_only | arithmetic_only | auto
```

Reference conditioning: "Warm yellow color grading, orange color cast, golden ambient lighting, amber highlights, artificial studio illumination, cinematic color filters, excessive beauty retouching, airbrushed textures, waxy surface rendering, overly polished photographic aesthetics."

## 9. Open

- CUDA qualification (FP64 and pair) and performance of the Triton kernel (compile time at first use, occupancy at 48 heads x 82k queries, comparison with Flash at the reference lengths in use). If it is slower than Flash, it can still be worth using for the removed final-stage allocation (about 0.94 GiB live per block); the setting allows that trade-off without changing the operator.
- Measured peak allocated and reserved memory at each stage, and whether the attention call is the step's peak.
- Perceptual equivalence of B/D with A on real checkpoints (expected: FP32-rounding-level LSE differences; trajectories can still drift).
- How ComfyUI's frontend presents the new combo widget in saved workflows (the backend default is `off`).

Not attempted, because each changes the operator or adds a separate variable: approximate reference masses, removing or freezing the reference stream, shortened references, quantized reference text attention, new schedules, adaptive anchoring, spatial duplication handling, sampler or resolution changes.
