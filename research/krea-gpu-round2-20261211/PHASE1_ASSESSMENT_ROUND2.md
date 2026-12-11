# Krea 2 GPU execution, round 2: independent Phase 1 assessment

Date: 2026-12-11. This was written before any of the round-2 implementation was inspected. It extends
`../krea-gpu-independent-20261211/PHASE1_ASSESSMENT.md` and `PHASE2_REVIEW.md`, which stay unchanged.

Evidence classes:
- **[S]** source at a pinned revision.
- **[T]** a test or script executed here (CPU, or the Triton interpreter).
- **[R]** a production measurement reported by the user or ChatGPT Work, not reproduced here.
- **[H]** a hypothesis or analytical estimate.

No GPU was available for this work.

## A. Verified optimized baseline

### A.1 Inspected revisions

| Component | Revision | Notes |
|---|---|---|
| Comfy Kitchen (#408) | `b7f3c1f` (single commit on `e259c3d`) | Pinned SHA, fetched by hash |
| Scale-Locked (#27) | `8b7c9a0` (on #26 `97d439a`) | Pinned SHA |
| ComfyUI (native Krea 2, ops, execution) | Upstream `c21722a` (2026-12-10) | Includes the Krea 2 CUDA-graph change |
| ComfyUI as audited by Spectrum | `7ad7adb` (2026-11-04) | Spectrum PR #7 AST contracts pin this revision |
| Spark selector (`comfy_extras/nodes_sparse_attention.py`) | `69f8e1e` (xmarre/ComfyUI, 2026-12-10) | |
| Spectrum-Krea2 PR #7 | `b977af8` | |
| ComfyUI frontend (float widgets) | `5f102d2` | |

No ChatGPT Work branch or commit created after these revisions was read.

### A.2 Production shape and execution facts

Model [S]: 28 `SingleStreamBlock`s with F = 6144, 48 heads × 128, and **kvheads 12 by default** (GQA; detected from the
`wk` rows). The SwiGLU width is M = 16384. Per block there are 8 linears: `wq` (F→F), `wk` and `wv` (F→1536 each),
the attention `gate` (F→F), `wo` (F→F), and the MLP `gate`, `up` (F→M) and `down` (M→F). That is
**434 M MAC per token per block, about 24.3 GOP per token per forward**.

Stage workload [R]:

| Stage | Image tokens | Forwards | Linear ops |
|---|---:|---:|---:|
| Planner | 7,776 | 12 | 2.3 POP |
| Intermediate | 23,940 | 4 | 2.3 POP |
| Final | 73,926 | 2 | 3.6 POP |

ASAG guided attention [S, R]:
- Every block is guided, with one image-key partition call per block per forward.
- The image-key partition uses dense INT8, or Spark in the final stage for 25 of 28 blocks.
- Text-key, token-group and reference partitions are exact.
- The integrated fusion runs two Triton kernels per span.

Spark [S]:
- `spark_attention_with_lse` calls `sol_attn(key_order_from=0)`, which calls `sol_key_order`:
  - `_feature_basis`: covariance, `cholesky_ex`, Gram matrix, batched `XsyevBatched` (one host sync for the
    `bool(_valid)` decision);
  - projection to 16 features;
  - `_group_rows`: argsort/gather levels, a torch `eigh` split at levels 0 and 4 (two host syncs), and `group_leaves`.
- Then native preprocess, quantize, route and top-k exact blocks plus a per-row tail summary.
- `_group_rows` uses `levels = bitlen(nb−1) − 4`: 7 levels at 74k tokens and 5 at 24k.

Selector [S]:
- Core `BlockSparseAttention` exposes `min_tokens` (default 12288), `dense_blocks`, `start/end_percent` and
  `keep_percent` (default 20).
- In ASAG, `min_tokens` is compared with the **unpadded image-token count** (`krea2_nag._spark_partitions`).
- The 32768 threshold appears in no repository document or shipped workflow. It is a workflow setting.
- I found no recorded evidence of why it was chosen. Below the old eigensolver cost, one plausible reason was
  avoiding grouping overhead at short lengths [H].

### A.3 Current cost model

The estimates combine source FLOP and byte counts with the reported production measurements.

Attention [R + H]:
- Dense INT8 image-key attention measured **286 ms per call at 74k** (1.717 s / 6). That is 4L²·6144 ops at
  about 470 TOPS.
- Quadratic scaling gives about **30 ms per call at 23,940** (×112 calls ≈ 3.4 s of the 11.24 s intermediate stage)
  and about **3.2 ms per call at 7,776** (×336 ≈ 1.1 s of the planner).

GEMM [R + H]:
- The reported final-stage CUTLASS INT8 GEMM was 5.656 s for about 3.6 POP, i.e. **about 640 TOPS sustained**.
- The RTX PRO 6000 nominal dense FP8/INT8 rate is about 1000 TOPS; NVIDIA states 4000 sparse FP4 AI TOPS
  [H; INT8 equals FP8 rate on SM120, inferred, not stated].
- Under the user's 420 W cap, 640 TOPS (≈64% of nominal) is likely near the power-limited ceiling.
- **The GEMM kernel itself has limited, unquantified headroom.** Retiling is not justified without
  Nsight Compute evidence.
- Linears across all three stages are about 8.25 POP, i.e. **about 13 s of the 37 s** at that rate.

**The finding that most changes the ranking** is non-GEMM native operations [S + R]:
- Reported final-stage native ops were 9.677 s, of which GEMM was 5.656 s and activation quantization 0.658 s.
  That leaves **3.36 s of other native ops**.
- Counting the source-level passes of one Krea 2 block gives about 195–206 × F bytes per token per block, about
  1.2 MB. These are FP32 RMSNorm casts (`x.float()`, norm, `.to(dtype)`), separate modulation multiply and add,
  per-head QK RMSNorm in FP32, RoPE, `repeat_interleave` of K and V, sigmoid gating, SwiGLU `silu`/`mul_`, gated
  residual adds, and 8 activation quantizations (4 of them of the same row and 2 of another).
- At 74k tokens × 28 blocks × 2 forwards this is about 5 TB, **about 3.4 s at ~1.5 TB/s**. This matches the measured
  residual. These operations are memory-bound.
- Scaled by token-forwards (337k overall against 148k in the final stage), they cost **about 7–8 s across the whole
  generation**.

Unexplained remainder [H]:
- Planner: 10.9 s against about 3.6 s GEMM, about 2.1 s other native ops and about 1.1 s attention. **About 4 s is
  unattributed** (ASAG text partitions, fused spans, Python and launch overhead, sampler).
- This needs a fresh trace (section E.3) before it can be ranked.

Reference image-query attention [R + H]:
- The full-output reference partition was 1.2 ms per call at 74k (68.5 ms / 56).
- The LSE-only route could at best halve its HBM traffic, about **0.1 s across all stages**.

ASAG fusion [S + H]:
- `_write` reads each partition output once and writes the image rows once.
- `_stats` works only on LSE planes.
- That is about 48 KB per token per guided block, about 0.13 s in the final stage. This is close to the bandwidth
  floor of its inputs.

Synchronizations [S + H]:
- About 3 per Spark call (basis decision, two split `eigh` calls), so about 150 in the final stage and about 450 with
  intermediate Spark.
- Each costs one host re-launch latency after a drain, tens to hundreds of µs, **≲0.1 s in total**.
- Upstream `c21722a` enables Krea 2 CUDA graphs only when no `optimized_attention_override` is installed
  (`enable_graph = diffusion_graphs and not patches and "optimized_attention_override" not in transformer_options`).
  **ASAG always installs one, so graph capture is already unavailable at the model level.** Making Spark capturable
  would unlock nothing.

### A.4 Classification

| Cost | Class |
|---|---|
| Basis eigensolver (2.85 s → batched) | Eliminated as a bottleneck [R] |
| Bound, construction, recombination (2.07 s → fused) | Reduced to a near-bandwidth floor [S, R] |
| INT8 GEMM (≈13 s overall) | Mostly necessary model compute. Possibly power-bound. Headroom unknown. |
| Non-GEMM native ops (≈7–8 s overall) | **Avoidable materialization**: memory-bound passes that existing fused primitives remove |
| Activation quantization (≈1.5 s overall) | Partly redundant: 6 of 8 quantizations per block are of two rows |
| Dense intermediate attention (≈3.4 s) | Algorithmic cost that Spark can approximate |
| Spark syncs, graphs | Small; not a system constraint while ASAG owns the override |
| Reference full output | Small avoidable materialization |
| Planner remainder (≈4 s) | Unattributed; needs measurement |

### A.5 Contradictions and unsupported assumptions

1. **The assignment suggests native-GEMM optimization of the GEMM kernel.** The evidence points to the memory-bound
   operations around the GEMM and to activation-quantization reuse, not to the GEMM kernel (A.3).
2. **Upstream `CombinedLinear`** (concatenated QKV and gate/up weights with one activation quantization) exists, but it
   only activates on the dynamic-VRAM residency (VBAR) path (`CombinedLinear.prepare` is called from
   `model_prefetch`). The production launch uses `--disable-dynamic-vram`, so for this setup it would fall back to the
   split path [S]. Krea 2 does not use it anyway.
3. **Upstream ComfyUI's Krea 2 does not use the fused primitives** that Comfy Kitchen already provides and other ComfyUI
   models use [S]:
   - `rms_rope` (Flux, Flux 3; per-head RMSNorm + interleaved RoPE, GQA-aware);
   - `rms_adaln` (LTX: `rms(x)·(1+scale)+shift`);
   - `linear_input_act(..., "swiglu")` (Qwen Image 2.1, Wan VSR, SenseNova; SwiGLU folded into the down-projection
     quantizer);
   - the INT8 CUTLASS residual epilogue (`residual + residual_scale · linear(x)`).
4. **Companion hazard.** Spectrum PR #7 verifies AST SHA-256 contracts of every Krea 2 module `forward`, `model._forward`
   and `model.forward`, pinned to ComfyUI `7ad7adb`. Upstream `c21722a` already changed `SingleStreamDiT.forward` and
   `_forward`, so a ComfyUI update alone fails those contracts [S]. Any native Krea 2 change needs a coordinated
   Spectrum contract revision.
5. **`projection_identity=False` with displayed 1s** is explained by source [S, T]:
   - The frontend float widget's increment, decrement and drag paths compute `value ± step` and do not round unless the
     input spec declares `round` (`useFloatWidget.ts` `roundToOption`; litegraph `NumberWidget`).
   - Twenty `+0.05` increments from 0 give `1.0000000000000002`, which `:g` prints as `1`.
   - All 29 FLOAT inputs in `asag_nodes.py` lack `round`. The core Scale-Locked nodes in `nodes.py` already declare it.
   - The exact stored workflow value has still not been read.

## B. Independent research conclusions

### B.1 Intermediate-stage Spark (min_tokens 32768 → 16384)

**Preferred:** no new code. The existing selector expresses the experiment exactly.

Expected effect [H, derived from R]:

| | Per call | Calls | Total |
|---|---:|---:|---:|
| Dense INT8 at 23,940 tokens | ≈30 ms | | |
| Spark native (26 ms × (n/73926)², scaled from the final-stage measurement) | ≈2.7 ms | | |
| Grouping at 24k (sorts, gathers, three syncs) | 2–5 ms (O(n log n) + fixed) | | |
| **Saving** | **≈22–25 ms** | 100 | **≈2.2–2.5 s** |

That is about 20% of the intermediate stage and about 6% of sampling.

The quality risk is the open question, and 74k evidence does not transfer:
- At a fixed keep ratio ρ, 24k keeps ρ·24k exact keys in 375 blocks rather than 1156.
- If a query's effective attention support grows sublinearly with resolution, a fixed ρ captures *less* of it at
  24k than at 74k [H]. Higher intermediate error at the same `keep_percent` is therefore plausible.
- The intermediate output also seeds the final reconstruction.
- A synthetic grouping study cannot decide this, because it depends on Krea 2's real attention support.
  **Measure it** (prototype C.2).

Policy:
- A fixed threshold is enough while one `keep_percent` serves both stages.
- A stage-specific keep budget is warranted only if the shadow measurement shows a materially larger 24k error at the
  production keep ratio *and* a higher 24k keep restores it.
- The selector cannot express that today: there is one patch and one ratio. Do not build adaptive or online policy
  before that evidence.

Planner Spark (7,776):
- Dense costs about 3.2 ms per call, while fixed grouping overhead plus three syncs is of the same order.
- The best case is about 0.3 s, against the highest compositional sensitivity.
- **Deprioritized.**

Spectrum:
- Under the 12/4/2 schedule, native forwards equal steps, so no evaluation is forecast in this configuration [R].
- Where forecasting is active, the witness plan comes from the same selector at every evaluation, so `realized == plan`
  holds. A resolution change already starts a new regime. No change is required [S].

### B.2 Native Krea 2 block: adopt the existing fused primitives (largest expected gain)

**Preferred architecture:** port `comfy/ldm/krea2/model.py` onto the existing Comfy Kitchen and ComfyUI fused primitives,
in measured stages, each falling back to the current path when its preconditions fail.

Ownership:
- ComfyUI core: a Krea 2 model PR, mirrored on xmarre/ComfyUI for the overlay.
- Comfy Kitchen: only for genuinely new kernels, in a **new PR separate from #408**.
- Spectrum: a coordinated contract revision.

Stage A uses existing primitives only:

1. `rms_rope` for `qknorm` + RoPE.
   - Krea 2 uses Flux's interleaved `apply_rope` and per-head RMSNorm with weight `1+scale` and eps 1e-5. `rms_rope`
     takes per-dimension weights, eps and GQA K.
   - Use it only when no `attn1_patch` is installed, because patches run between the norm and RoPE.
2. `rms_adaln` for `(1+s)·RMSNorm(x)+shift`, with the norm weight folded into the scale: `(1+s)(1+w) − 1`.
   - Use it only in the batch-one, non-reference branch. The `timestep_zero_index` branch keeps per-range modulation.
3. The gated residual in the CUTLASS epilogue: `x + pregate·wo(h)` becomes
   `linear_input_act(wo, h, None, residual=x, residual_scale=pregate)`. The same applies to `down`.

Stage B needs small Kitchen API additions. Prefer the first two over weight concatenation:

4. **Shared activation quantization without weight concatenation.** Quantize the modulated row once and run `wq`, `wk`,
   `wv` and `gate` (and MLP `gate` and `up`) from the same INT8 codes and scales.
   - This needs a Kitchen entry point that consumes a prequantized ConvRot activation.
   - The activation quantization is a function of the row and the ConvRot group only [S]. INT32 accumulation is exact
     and the dequant epilogue is element-wise, so **the outputs are bitwise identical** to separate quantization.
   - Unlike `CombinedLinear` it needs no residency path, no extra weight memory and no LoRA-patch interaction, and works
     under `--disable-dynamic-vram`.
5. SwiGLU into the `down` quantizer (`linear_input_act(down, [gate|up], "swiglu")`). This needs `gate` and `up` written
   into one `[gate|up]` buffer: an `out=` row-stride argument on the INT8 GEMM, rather than concatenated weights.
6. A sigmoid-gate input activation (`out·sigmoid(gate)`) for the `wo` quantizer.

Alternatives:
- **Retiling or persistent CUTLASS GEMM.** Deprioritized; it needs Nsight Compute evidence of headroom at the 420 W cap.
  - Second-order effect [H]: removing memory traffic lowers power draw and can raise sustained tensor clocks.
- **Lower precision (NVFP4, MXFP8).** Out of scope; it changes the representation.
- **Weight-concatenated `CombinedLinear` under static residency.** Rejected as the first step. It needs persistent
  concatenated weights (about 8 GB extra for QKVG and gate/up) or in-place concatenation that conflicts with ComfyUI
  replacing weights on LoRA patching.

Expected gain [H, calibrated by the 3.36 s residual]:
- Stage A removes roughly half of the about 200·F B/token/block, i.e. **about 1.5–1.8 s in the final stage and about
  3.5–4 s overall**.
- Stage B adds about 1 s overall (quantization deduplication plus SwiGLU).
- Each stage must be measured, because these are model estimates.

Numerical status:
- Items 4 and 5 are exact or bitwise-identical regroupings.
- Items 1–3 and 6 change floating-point evaluation order: one rounding in place of several FP16/BF16 roundings.
- Prototype C.3 [T]:
  - FP16: 0.92% of INT8 codes differ by ±1; the operator's error against FP64 goes from 0.949% to 0.948%.
  - BF16: 6.3% of codes differ by ±1; the error goes from 1.122% to 1.074% (the fused path is more accurate).
- Qualify by tolerance and image A/B. Do not require bitwise parity.

Compatibility:
- Spectrum contracts need a new revision.
- Scale-Locked's attention override still receives post-RoPE Q/K/V (unchanged).
- Its text-residual path reads `block.attn.wo` directly [S], so `wo` must stay a module.
- ModeExplorer must be checked for any Krea 2 block hook before overlaying.
- LoRA and DoRA weight patches and runtime adapters (`weight_function`) must disable fusion per module. Shared
  quantization is valid only when every consumer is an unpatched-at-runtime INT8 ConvRot module with the same group size.

### B.3 Reference LSE-only

The Triton LSE-only route exists but is unused under `arithmetic_only` [S]. The expected saving is about 0.1 s overall
(A.3). **Deprioritized.**

Folding reference statistics into `_stats` would put a query × reference-key product into a row kernel. That makes it
compute-heavy with nothing to amortize it. Rejected.

### B.4 ASAG fusion

**Retain the two-kernel design.** It reads each operand once. A single kernel would save only the LSE-derived stats plane,
about 0.1% of the inputs.

The only remaining lever is the *partition attention outputs* themselves (one `[N, F]` write and read per token group).
Removing them needs an attention kernel that merges partitions, which needs all LSEs first. That is not worth it at
current costs.

Nonidentity projection fusion:
- Generality only; the production workload has none.
- Do not add it to the common kernel. If it is ever needed, do it as a separate `_write` variant with the eager
  `ENERGY_FLOOR` and parallel-coefficient arithmetic.

### B.5 Neutral-projection mismatch

Fix:
- Declare `"round"` on the ASAG FLOAT widgets, as `nodes.py` already does (for example `round: 0.01` with `step: 0.05`).
  The frontend then snaps edits to exact decimals with `toFixed`.
- Programmatic and API values are untouched, because the backend does not round.
- Saved workflows keep their stored values until edited.

Add diagnostics: the fusion-miss message and the projection summary should print a retention value with `repr` when it
is not exactly representable at `:g` precision.

Do not introduce approximate identity thresholds.

Other exact-equality gates are exposed to the same artifact: `content_strength == 0`, `competition == 1`,
`text_attention_gain != 1`, `nag_alpha == 0` and `text_residual_strength == 0` [S]. The same `round` fix covers them.

### B.6 Eager chunking

Mechanism [S]:
- `token_step(b·h·d·4)` divides `CHUNK_ELEMENTS = 2^24` by *bytes* per token, so a chunk is 16 MiB per FP32 `[rows, F]`
  temporary: 682 rows at F = 6144.
- The naming (elements) and the effective budget (bytes) disagree.
- Correction arithmetic is per-row (per-token norms and bounds), and the attention spans aligned to it are row-independent.
- Larger chunks should therefore leave outputs bitwise unchanged. **Verify with a test.**
- Diagnostic sums would change only in FP32 summation order.

Replacement:
- Size eager chunks from an explicit byte budget over the live FP32 temporaries.
- Tie the budget to the existing `partition_chunk_mb` rather than to a hidden constant. With 2048 MB, that is about
  8k rows per chunk instead of 682, about 12× fewer launches.
- This matters only for non-fused configurations (diagnostics, projection, independent budgets). Low priority.

### B.7 Synchronization, graphs, Jacobi

- Remaining syncs are about 3 per Spark call (A.3).
- Graphs are excluded at the model level while ASAG owns the attention override.
- **Do not pursue Jacobi or graph capture now.** Reconsider only if the model-level graph condition changes and a
  measurement shows launch-bound blocks.

### B.8 Activation policy

- **Kitchen `CK_SPARK_EIGH`.** Each call is checked on the device (info, finite, ordering, residual, orthogonality) with a
  counted fallback. Hardware qualification exists [R].
  - Recommend `auto`: use batched when the provider is resolved and the API is present, with `torch` and `batched` as
    explicit overrides.
  - Upstream maintainers may still prefer opt-in. Treat that as their decision; nothing in Scale-Locked depends on it.
- **Scale-Locked `SLRD_ASAG_FUSION`.** Recommend `auto`: fused when `supported()`, the gating holds and a first-use
  self-check against eager passes, following the existing `ops._self_check` kernel-qualification pattern. Keep `off`,

  `bound` and `full` as explicit overrides for controlled comparisons.
- Report the realized backend in the sampling log and provenance, as the existing counters do.
- Do not enable silently without the self-check.

### B.9 Benchmark fingerprint

Traced lifecycle [S, T]:
- `execution.IsChangedCache.get` evaluates `IS_CHANGED` / `fingerprint_inputs` at most once per node per prompt
  execution.
- It memoizes the value and **writes it into the prompt** as `node["is_changed"]`, which is what metadata writers
  serialize.
- The value enters the node's immediate cache signature. Descendants' signatures include their ancestors'.

Replacement:
- A fresh `uuid4` string per call. It is unique, JSON-serializable and stateless, and preserves seed, inputs and
  upstream caching.
- Prototype C.1 shows this against ComfyUI's real executor.

Documented limitation: ComfyUI reuses a fingerprint already present in a submitted prompt. A prompt replayed verbatim
from saved metadata is not re-fingerprinted. That is ComfyUI behaviour.

## C. Prototypes (this directory)

| Prototype | Question it resolves | Result |
|---|---|---|
| C.1 `bench_fingerprint.py`, `test_bench_fingerprint.py` | Correct `IS_CHANGED` replacement under ComfyUI's real `PromptExecutor` and classic cache (`c21722a`) | 4 passed [T]: NaN defect reproduced (strict JSON fails); the token reruns only the sampler and its sink, the source stays cached, the seed is unchanged, JSON is clean; replay limitation confirmed |
| C.2 `spark_shadow.py`, `test_spark_shadow.py`, `zz_slrd_spark_shadow/` | Production-distribution qualification of Spark against the dense INT8 partition per stage, block and evaluation, without fixtures | 4 passed with stand-in kernels [T]. It records LSE error (nats), output relative RMS and the text-mass bound 0.25·\|ΔL\|. The Spark result passes through unchanged. |
| C.3 `norm_quant_fusion_check.py`, `results_norm_quant_fusion.txt` | Does folding RMSNorm, modulation and shift into the ConvRot INT8 quantizer stay inside quantization noise? | Yes [T]; figures in B.2 |

The existing `tools/benchmark_spark_asag.py --tokens …` already measures Spark against dense INT8 timing and
operator error per length. Timing on synthetic tensors is valid for both, because Spark's work is data-independent apart
from sort behaviour. Its quality metrics are not, because they need real Q/K/V.

## D. Independent ranking

| Rank | Opportunity | Expected gain | Evidence | Effort / risk |
|---|---|---|---|---|
| 1 | Intermediate Spark (`min_tokens` 16384) | ≈2.2–2.5 s | R-derived | No code; quality risk. Gate with C.2 and image A/B. |
| 2 | Krea 2 native block, stage A (existing `rms_rope`, `rms_adaln`, residual epilogue) | ≈3.5–4 s overall | S + R-calibrated | ComfyUI core PR plus Spectrum contracts; tolerance-level numerics |
| 3 | Benchmark fingerprint fix | Correctness | T | Trivial |
| 4 | Native stage B (shared ConvRot quantization, SwiGLU into `down`, sigmoid gate) | ≈1 s | S + H | New Kitchen API (separate PR); exact or near-exact |
| 5 | Widget `round` plus exact-value diagnostics | Correctness and usability | S + T | Trivial |
| 6 | Auto dispatch with first-use self-check | Usability | S | Small |
| 7 | Eager chunk byte budget | Non-fused configurations only | S | Small; needs a bitwise test |
| — | Planner Spark, reference LSE-only, ASAG single kernel, Jacobi/graphs, GEMM retiling | ≤0.3 s each, or unproven | | Deprioritized |

Where this challenges the assignment:
- Native GEMM work should target the memory-bound operations and redundant quantizations around the GEMM, using
  primitives that already exist, rather than the GEMM kernel.
- That work belongs in ComfyUI core's Krea 2 model. It is not Kitchen #408 material.
- It ranks above or equal to intermediate Spark in expected gain, but is larger in scope, so it comes second.

## E. Minimal production experiments

E.1 Intermediate Spark A/B:
- Arm A: `min_tokens=32768`. Arm B: `16384`. Everything else is identical, including the same `keep_percent`, which
  must be recorded (unknown here).
- Expected arm B counters:

| Stage | `spark_partition_calls` | `spark_batched_solves` | `spark_basis_fallbacks` | `quantized_partition_calls` | `fused_spans` | `reference_propagations` |
|---|---:|---:|---:|---:|---:|---:|
| Intermediate | 100 | 100 | 0 | 12 | 112 | 112 |
| Final (unchanged) | 50 | 50 | 0 | 6 | 56 | 56 |
| Planner (unchanged) | — | — | — | 336 | 336 | 336 |

- Use the corrected fingerprint, 2 warmups and 5 runs; compare per-stage medians.

E.2 Spark shadow (quality, one run, not timed):
- Install `zz_slrd_spark_shadow` with `SLRD_SPARK_SHADOW=<file>.jsonl` and arm B settings.
- Summarize with `spark_shadow.summarize`.
- Accept intermediate Spark when:
  - the per-call p99 |LSE error| is no worse than the final stage's at the same keep ratio, and in any case ≤ 0.25 nat
    (text-mass change ≤ 0.06);
  - output relative RMS sits within the final stage's distribution;
  - no block is an outlier, for example a single block ≥ 3× the median.
- Otherwise rerun with a higher `keep_percent` to see whether the gap closes, before deciding between a stage budget
  and staying dense.

E.3 One fresh trace (decisive for rank 2 and the planner remainder):
- `nsys profile --trace=cuda,nvtx --cuda-graph-trace=node` (or the defaults) on one arm-A generation, with
  `SLRD_NVTX=all`.
- Export a SQLite summary of kernel time grouped by kernel name per NVTX stage. This must establish:
  - the time of the native non-GEMM kernels (norm, cast, elementwise, RoPE, `repeat_interleave`, SwiGLU, residual);
  - CUTLASS INT8 GEMM time per shape;
  - the quantizer time;
  - what fills the ~4 s planner remainder: ASAG text partitions, fused spans, idle gaps and host submission.
- No Nsight Compute unless GEMM retiling becomes a question.

E.4 Each native stage A/B:
- Same seed, one stage at a time.
- Compare stage latency, plus operator parity (block-output relative error against the unfused path on captured inputs,
  ≤ INT8 noise) and the image A/B.

## F. Acceptance criteria

Accept:
- Intermediate Spark only with E.2 within its thresholds and a clean image A/B. Composition, identity and detail must not
  get worse, judged against arm A's replay variability.
- Native fusions that fall back per module on any unmet precondition (patches, runtime adapters, batch > 1 modulation,
  the reference branch, dtype), are tolerance-qualified against the unfused path, keep Scale-Locked's override
  contract, and come with a coordinated Spectrum contract revision.
- Fingerprint, widget and dispatch changes with real-executor or real-frontend-contract tests.

Require correction for:
- Any fusion that silently changes quantization semantics, such as absorbing the shift into the bias after quantization.
- A global activation cache keyed by pointer or identity.
- Bypassing LoRA or DoRA runtime adapters.
- A fingerprint containing NaN, a timestamp or shared mutable state without a lifecycle argument.
- Approximate identity thresholds.
- Benchmarks against the 54 s baseline instead of the 37 s one.

Reject despite passing tests:
- Native GEMM replacements without profile evidence of headroom.
- Precision changes.
- A new user-facing stage or keep policy before E.2 shows a single keep ratio fails.
- Making Spark graph-capturable while the attention override excludes graphs.

Prefer my alternative when:
- the implementation concatenates weights for activation reuse where a prequantized-consumer API gives bitwise-identical
  results without extra memory or LoRA interaction;
- or it writes new kernels where `rms_rope`, `rms_adaln`, `linear_input_act` or the residual epilogue already exist.

Keep opt-in:
- any intermediate Spark default until E.2 and an image A/B pass on more than one prompt;
- native fusions until each stage is measured.

Abandon:
- LSE-only reference, ASAG single kernel and planner Spark, unless E.3 contradicts the estimates.
