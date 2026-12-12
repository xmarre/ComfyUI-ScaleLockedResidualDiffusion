# Krea 2 attention execution benchmark — 2026-12-12

Exploratory measurements accompanying the [execution research checkpoint](krea2-optimization-checkpoint-2026-12-12.md). This is an archival performance record, not a completed public quality benchmark. The original workload uses a private character LoRA. No images, prompts, reference tensors, private model identifiers or raw logs are included.

## Source and workload

Reference release versions and resolved tag commits (verified on GitHub):

| Component | Version / overlay | Commit |
|---|---|---|
| Scale-Locked Residual Diffusion | v1.4.0 | 63dec5cf637f563f8bf79a28d1e7c6d3d1bdb77b |
| Spectrum Krea2 | v0.3.0 | cc66c10d786615c7641950a422dbf6da7d93b892 |
| ModeExplorer | v0.2.0 | 26291aeb57765ff181ccca5aa02ff17f3fed5161 |
| comfy-kitchen | upstream PR #408 | 379cd1574340cb8a5325d5e16a11ed435b94a5cf |
| comfy-kitchen | upstream PR #410 | abaff2808f46740cb6bb9ce2b0eedc9f13b23119 |
| ComfyUI | upstream PR #18371 | 5350a79cc8dfdbd263eac6d8f5d617e94c762c6c |

The tags and overlay heads identify the intended source stack, not an independently captured manifest of the installed binaries for every run. Exact installed base/overlay commits, model hashes, seed, conditioning hashes, Spark keep ratio, clocks, power and actual shared ConvRot dispatch were not recorded in the supplied generation logs. Capture these for reproduction. Gated ConvRot was not part of this campaign.

Hardware/environment from the companion checkpoint: RTX PRO 6000 Blackwell 96 GB, SM120, WSL2 Linux, PyTorch 2.10.0+cu130, CUDA 13.0. INT8 ConvRot Krea 2 weights; FP16 activations. Batch one, Euler with eight planner, four intermediate and two final predictions. Reported native guided forwards 8/4/2; ModeExplorer shadow forwards may not be included in these counters.

| Stage | Width × height | Image tokens | Predictions |
|---|---:|---:|---:|
| Planner | 1728 × 1152 | 7776 | 8 |
| Intermediate | 3040 × 2016 | 23940 | 4 |
| Final | 5328 × 3552 | 73926 | 2 |

Final area: 18,925,056 pixels. First refinement sigma 0.35, final restart sigma 0.310901. Independent forward/restart noise, completed planner source, enlargement sesqui_wan21, blend 1. ASAG advanced provided conditioning, correction L2, limit 1, text gain 0.75, identity projection, content strength 0, competition strength 1, continuous anchor 1, planner strength 2.1 and refinement strength 1. Constant schedules. Semantic selective_log_odds, preserve_text_mass, exact_equal_gain, 2048 MiB partition budget; active gains 4 with neutral body gain 1. One effective execution partition per block. Keep all other workflow values fixed for matched arms.

## Benchmark design

Three image-key attention routes crossed with two execution policies:

| ASAG execution | Image-key route |
|---|---|
| partitioned | PyTorch Flash FP16 |
| partitioned_int8 | Kitchen INT8 with LSE |
| partitioned_spark | grouped Spark with LSE, Kitchen INT8 fallback |

Comfy Kitchen INT8 is the selected dense model attention route. Spark override is enabled only in Spark arms. Positive text-query routing differs in Spark arms (rectangular exact fallback); text-key/reference partitions use PyTorch Flash. Thus the cross-backend contrast is a realized workflow routing comparison, not a pure image-attention kernel ablation. The FP16 designation refers to image-key attention, not model weights or every attention call. ASAG and semantic guidance stay enabled in every arm. Token Guidance's own execution setting is ignored when the ASAG config is connected.

| Process setting | Baseline policy | Optimized policy |
|---|---|---|
| CK_SPARK_EIGH | torch | batched |
| SLRD_ASAG_FUSION | off | full |
| COMFY_KREA2_SHARED_INT8 | 0 | 1 |
| COMFY_KREA2_GATED_INT8 | unset | unset |

ASAG fusion policy inherit. Equal-gain consolidation is retained even in the baseline. Baseline Spark is the ASAG-compatible grouped-LSE implementation with original torch eigensolver and eager correction; it is **not stock upstream Spark**. The first two switches are verified by effective execution counters; shared ConvRot setting is based on the prescribed launch configuration rather than independent dispatch telemetry.

## All observed samples

Seconds, host stage sampling-call times and reported complete prompt execution. Sampling is the sum of the three logged sampling-call times, not GPU-event or kernel time. Do not mix it with progress-bar elapsed time. All original observations are retained, including startup-contaminated runs.

| Image-key route | Policy | Planner | Intermediate | Final | Sampling | Prompt total | Run notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Spark | optimized | 5.730 | 9.206 | 14.924 | 29.860 | 34.44 | initial supplied comparison; warm status not independently proven |
| INT8 | optimized | 6.865 | 10.259 | 26.505 | 43.629 | 51.22 | model/TE load requests after route change |
| INT8 | optimized | 7.874 | 9.724 | 26.523 | 44.121 | 48.76 | repeat, no full reload reported |
| Spark | baseline | 9.676 | 21.429 | 25.655 | 56.760 | 61.87 | initial planner overhead, VAE load |
| Spark | baseline | 10.226 | 21.144 | 25.767 | 57.137 | 61.61 | repeat |
| FP16 | baseline | 11.634 | 15.472 | 43.410 | 70.516 | 75.14 | model reload; no matched warm repeat yet |
| INT8 | baseline | 9.910 | 12.520 | 30.632 | 53.062 | 57.75 | no full reload reported; single sample |
| FP16 | optimized | 8.247 | 13.003 | 39.512 | 60.762 | 71.57 | manager registry fetch, VAE load |
| FP16 | optimized | 8.131 | 12.895 | 38.974 | 60.000 | 64.46 | repeat, no startup tasks reported |

The local generation logs were supplied in chronological order in eight uploads (20261212-055823, 060409, 061803, 062039, 062427, 062803, 063535, 064211; first contains two runs). Keep the original logs locally. Do not publish raw prompt or character data. The separate earlier 33.94 s production observation in the companion checkpoint is not pooled into this matrix.

## Representative comparison (not medians)

Use the later repeat when one exists, otherwise the available single sample. The FP16 baseline contains a model reload and optimized Spark has only one sample in this matrix. These selections are provisional, not a claim of equivalent thermal/cache conditions or statistically measured uncertainty.

| Image-key route | Baseline sampling | Optimized sampling | Sampling saved | Sampling reduction | Speedup | Baseline prompt | Optimized prompt |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP16 | 70.516 | 60.000 | 10.516 | 14.9% | 1.18x | 75.14 | 64.46 |
| INT8 | 53.062 | 44.121 | 8.941 | 16.9% | 1.20x | 57.75 | 48.76 |
| Spark | 57.137 | 29.860 | 27.277 | 47.7% | 1.91x | 61.61 | 34.44 |

FP16 baseline to optimized Spark: 2.36x sampling speedup (57.7% latency reduction), 2.18x end-to-end (54.2% reduction). Optimized INT8 to optimized Spark: 1.48x sampling speedup. These are ratios of individual observed samples.

| Counter, all stages | FP16 | INT8 | Spark |
|---|---:|---:|---:|
| Guided attention calls | 392 | 392 | 392 |
| Reference propagations | 392 | 392 | 392 |
| Effective token partitions | 392 | 392 | 392 |
| Quantized image-key partitions | 0 | 392 | 267 |
| Spark partitions | 0 | 0 | 125 |
| Batched solves (baseline / optimized) | 0 / 0 | 0 / 0 | 0 / 125 |
| Full fusion spans (baseline / optimized) | 0 / 392 | 0 / 392 | 0 / 392 |
| Spark basis fallbacks | 0 | 0 | 0 |

Spark eligibility: threshold 16384, dense blocks 0/1/27, one intermediate evaluation outside sigma window. Planner 0 Spark/224 dense; intermediate 75/37; final 50/6. The actual keep fraction was not logged. Dense FP16/INT8 both report 2352 partition attention calls; Spark reports 3136 because its text-row route differs.

## Findings and limits

- At intermediate resolution, baseline Spark is slower than baseline INT8 (21.144 vs 12.520 s); optimized Spark is close to optimized INT8 (9.206 vs 9.724 s). At final resolution, optimized Spark has a large advantage (14.924 vs 26.523 s). This supports investigating a lower practical crossover, not a proven general crossover threshold; the intermediate advantage is small and not replicated.
- The dense controls save 8.941–10.516 s, while Spark saves 27.277 s. This supports a Spark-specific optimization contribution. The difference is not an isolated solver measurement: correction fusion, shared ConvRot, backend routing and synchronization can interact. A matched solver-only ablation is required to quantify it.
- Repeated dense INT8 final timings 26.505 and 26.523 s are close; repeated baseline Spark total times 61.87 and 61.61 s are close. Two observations do not establish variance or a confidence interval.
- Same expanded semantic groups and sampler settings are logged, but a complete same-seed/conditioning/model manifest is absent. No output equivalence or perceptual quality conclusion follows from dispatch counters or lattice summary statistics.
- No stock upstream Spark performance claim is supported. Stock output-only Spark cannot supply the grouped LSE required by current ASAG.

## Publication-safe reproduction

Retain this archive as engineering evidence. Do not share the private character LoRA images or replace the images with unrelated examples while labeling the above measurements as their timings. A new public workload is a separate dataset.

Prefer one fictional, non-identifying subject or a detailed still life/architecture scene, with no private character LoRA, private reference or wildcard expansion. Use base weights and a shareable conditioning setup; if LoRA/DoRA behavior is central to the intended claim, use a redistributable non-identity adapter with comparable module coverage and verify the projection dispatch. Removing an adapter can change patch hooks, dispatch eligibility and latency. Do not assume the private-workload timings transfer exactly.

1. Freeze one publicly shareable expanded positive prompt, negative/reference conditioning, seed and noise settings, model hash, adapter hashes/settings, actual ModeExplorer settings, stage geometry and schedule. Preserve the active semantic groups' intended guidance and one effective execution partition if comparing this regime; record actual text lengths. Verify license/permission for all shared assets.
2. Keep the same Patcher profile and independently record installed source/overlay revisions, Kitchen build/bindings, driver, runtime, power limit and relevant environment. Use the same model attention selector and all other settings. Keep gated ConvRot disabled. Restart only between process policies; switch backend within a policy. Use original production launcher and verify actual flags. Optional temporary SLRD_BENCH_REEXECUTE=1 bypasses sampler caching for identical submissions; remove after the experiment. Keep tracing, NVTX, shadow diagnostics and stage profiling off for ordinary wall-clock measurements.
3. For each of six arms, discard two warmups after route change, then record at least five full fresh sampling executions at the frozen seed. Report median and min/max or IQR of sampling sum and prompt total; retain every sample including excluded warmups with reason. Alternate backend order across policy sessions if practical, and prevent registry fetching or concurrent workloads. If a repeat returns cached output, exclude it and correct the cache control. Measure memory/energy separately under consistent boundaries if reporting them.
4. Save lossless output and, where available, latent for each arm. Compare identical seeds; show full images and identical-coordinate crops for fine texture, facial/structural detail and prompt compliance. Repeat a baseline arm to establish replay variation. A second public prompt or seed can test generalization; treat it separately from timing replicates. Do not claim unchanged quality from a single image or error metric. Preserve the public workflow and machine-readable timings without private paths or credentials.
5. The minimum useful public comparison, if resources are limited, is FP16 baseline, ASAG-compatible Spark baseline and optimized Spark, with optimized dense INT8 as the strongest practical control. The full six-arm design is preferable for component attribution. Optional stock Spark requires a separate matched pair with ASAG and token guidance disabled in both arms and exact upstream provenance. Do not combine that pair with the ASAG-enabled matrix as though the operators were the same.

Suggested publication wording for this archive alone: "In an exploratory 18.93 MP Krea 2 ASAG workload on RTX PRO 6000 Blackwell, observed sampling fell from 57.14 s with eager ASAG/original Spark eigensolver to 29.86 s with full ASAG fusion, shared ConvRot and batched Spark grouping. These are individual runs, not controlled medians or a stock upstream Spark comparison." A public rerun must supply its own timings and image examples.

No runtime changes or release changes are required by this record. Deferred research remains in the companion checkpoint.
