# Krea 2 GPU execution: independent Phase 1 assessment (2026-12-11)

Written before seeing any of the concurrent implementation. No moving PR head, work branch or
implementation discussion was opened. A remote branch named like a work branch is visible in the
`git ls-remote` output. Its contents were not fetched or read.

## 0. Inspected revisions and evidence classes

| Repository | Revision inspected | Role |
|---|---|---|
| comfy-kitchen (fork `xmarre/comfy-kitchen`) | `e713151b355aebcd89ebc45bb2ab40aae97ae67f` | Head of Comfy-Org/comfy-kitchen#408, a single commit on upstream `e259c3d` |
| ComfyUI-ScaleLockedResidualDiffusion | `000778d3ce70630acb955fa11af575df1c833d43` | Head of #27; its base is #26 head `97d439ac476fcef578e55f851dc2415fa31bb390` (verified as an ancestor and as the PR's base SHA) |
| ComfyUI (fork) | `df5b4f7` | Krea 2 model definition (`comfy/ldm/krea2/model.py`) and detection |
| PyTorch | `v2.10.0` source (`BatchLinearAlgebraLib.cpp`, `BatchLinearAlgebra.cpp`, `CUDASolver.h`) | eigh dispatch and error checking |

Existing checkpoints confirmed on GitHub: Scale-Locked `checkpoint/before-nvtx-0712c93` (`0712c93`) and
Kitchen `checkpoint/before-spark-nvtx-74d24ed` (`74d24ed`).

Evidence classes used below:
- **[S]**: established from source.
- **[T]**: established by an executed CPU test or experiment in this directory.
- **[R]**: reported profiling measurement. Supplied by the user and not verified here.
- **[H]**: hypothesis.

No GPU was available. There are no hardware timings in this document.

## A. Verified baseline

### A.1 Production shapes [S + R]

- Krea 2 attention uses head_dim 128 (`model_detection.py`: `head_dim = 128`). GQA K/V are
  `repeat_interleave`d to the full head count before attention (`krea2/model.py:93-96`). Spark therefore
  sees full-head Q/K/V.
- **H = 48 heads and B = 1** follow from the ASAG chunk count. `_asag_partitioned` uses
  `step = ops.token_step(b*h*d*4) = (1<<24) // (b*h*d*4)`. With b=1, h=48 and d=128 this gives 682
  tokens per chunk, so 74,000 tokens take ceil(74000/682) = **109 chunks**. That equals the reported
  value, and 56 × 109 = **6,104**, which equals the reported correction-bound invocation count.
- Spark basis: `sol_key_order` samples every `n // 4096` = 18th row, about 4,112 rows. The Gram is
  **[48, 128, 128] FP32** and the retained basis is **[48, 128, 16]**.
- Recursive split: n = 74,000 gives nb = 1157 blocks, levels = bit_length(1156) − 4 = 7, and node size
  ceil(1157/128)·64 = 640 slots. Python-level `torch.linalg.eigh` runs at levels 0 and 4 (`_SOL_GROUP_DIRS=4`)
  on [48, 16, 16] and [768, 16, 16]. The last levels run in the native `group_leaves` kernel.
- Per guided block, the image-row correction runs over all 6,144 features (`_heads_last`). The bound is per
  token over the whole token, not per head.

### A.2 Why the basis eigensolver is pathological [S + R]

PyTorch 2.10 `linalg_eigh_cusolver` (`BatchLinearAlgebraLib.cpp:1605-1626`) has three paths:

- batch > 1 and n ≤ 32: one batched `syevjBatched` / `XsyevBatched` call;
- FP32 and 32 ≤ n ≤ 512: `apply_syevj`, which **loops over the batch on the host** and calls
  `cusolverDn<t>syevj` once per matrix. Each call gets a fresh allocator allocation, uses default
  tolerance (machine accuracy) and allows up to 100 sweeps;
- otherwise: `syevd`.

Our [48, 128, 128] FP32 Gram takes the second path. The result is 48 sequential, latency-bound
single-matrix Jacobi solves. With n = 128 the blocked Jacobi tiles are 32 wide, which gives **4 thread
blocks** per kernel. That matches the reported 4-block grid.

`_linalg_eigh_out` then calls `_linalg_check_errors`, which runs `infos.any().item()`. That is a device→host
synchronization on **every** `torch.linalg.eigh` call [S]. Each Spark call makes three such calls (basis plus
two split levels).

The reported counts agree with this path. The normalization by 48 matrices is my inference:

| Reported per eigensolver call | Per matrix (÷48) |
|---|---|
| 11,587 kernel launches | ≈ 241 |
| 643 memcpy API calls | ≈ 13.4 |
| 499 stream synchronizations | ≈ 10.4 |
| dominant Jacobi kernel: 123,949 / 2,400 matrices | ≈ 52 |

About 10 synchronizations and about 50 rotate kernels per matrix fit roughly 10 Jacobi sweeps with one
host-side convergence check per sweep. I cannot read cuSOLVER's source, so the per-sweep host check is
**[H]**, strongly supported by these counts.

Consequence: device time (2.85 s [R]) and host round trips are serialized per matrix. No other work
overlaps, because every sweep drains the stream.

### A.3 Why correction bounding is fragmented [S + R]

`apply_correction` in the production configuration does the following:
- `correction_l2`, limit 1;
- projection enabled, but all four retentions are 1 (`projection_identity`), so the projection is skipped;
- diagnostics off;
- it executes `_bound_factor`, then `mul_`, then `add_`.

Counting `_bound_factor`'s eager ops gives about 9 for the plain factor, about 15 per `_scaled_norm` (×2),
about 11 for range tests and about 20 for the scaled ratio. With apply that is **≈ 72-80 kernels**, against
85 reported, and each op allocates (74 allocator calls per invocation reported). Each chunk is two
[682, 6144] FP32 tensors of 16.8 MB. About 12 full passes plus 4 materialized scaled copies is ≈ 270 MB of
traffic per invocation. That is consistent with the reported 199 µs of GPU time per invocation.

Per-chunk construction is about 27 launches:
- `.float()` of the strided Spark output;
- text mass (3 ops);
- lean direction and baseline (3 ops);
- `text_mass_difference` (about 18 ops);
- 2 multiplies;
- 2 `_heads_last` copies;
- the coefficient multiply.

165,462 / 6,104 = 27.1 [R]. Selective rewrite with 2 partitions is about 15 launches: 91,560 / 6,104 = 15.0 [R].

### A.4 Launch accounting [R, consistency check]

| Source | Launches |
|---|---|
| eigensolver | 579,360 |
| bound | 518,840 |
| construction | 165,462 |
| token recombination | 91,560 |
| **Total of these four** | **1,355,222** |

The reported final-stage total is 1.385 M. The remaining ≈ 30 k launches cover the whole model
(GEMMs, norms, RoPE, Spark native pipeline) for 2 predictions. That is plausible: these four sources are
**≈ 98 % of final-stage launches**.

### A.5 Findings that change the supplied picture

1. **The LSE-only reference kernel is not active in production [S].** `anchored_fast_path=arithmetic_only`
   gives `shared_direction_requested = True` but `lse_only_requested = False`
   (`krea2_asag.py:570-575`). Production therefore runs the full-output reference partition. The FlashAttention
   kernel computes and writes the reference value output R, which is about 0.9 GB of bf16 per block at
   74 k tokens, and the anchored operator never reads it. The reported 68.5 ms is the cost of that full-output
   path, not of the Triton LSE-only kernel.
2. **The chunk-size interpretation is inconsistent [S].** `CHUNK_ELEMENTS = 1 << 24` is documented as
   "FP32 elements per temporary". `_asag_partitioned` passes `b*h*d*4` (bytes) as the per-token *element*
   count, so chunks are 4× smaller than documented: 4.2 M elements. `_correct_rows` uses the element
   interpretation. The 109 chunks are this inherited 16 MiB-per-temporary budget, not an invariant.
   - Rows are independent: every norm and dot product reduces over features only.
   - The only cross-chunk quantities are FP64 diagnostic sums.
   - So, **with diagnostics off, chunk size cannot change outputs.**
3. **The grouping already tolerates approximate split directions [S].** `group_leaves`, the last four
   tree levels, uses **int8-quantized features and a 16-step power iteration** started from the covariance
   row sums. The grouping therefore never relied on exact eigenvectors at its finest levels. Exactness of
   the top-level eigensolvers is not a design invariant.
4. **Downstream grouping is rotation-equivariant in the 16-dim feature space** apart from bf16/int8
   rounding [S]:
   - Features are `unit(K · chol · V16)`.
   - Every later step recomputes its own principal directions from those features (split eigh, leaf power
     iteration) and uses only projections and sorts.
   - So only the **span** of the top-16 basis matters, and its orthonormality.
   - Column signs, column order and rotations within the subspace have no first-order effect.
   - Sign conventions of the *split* directions do change which half is ordered first. With padding, they
     change the partition at the split point. The effect is symmetric and does not systematically change
     quality.

### A.6 Suspicious or unverifiable items to check against the archive

- Confirm heads = 48 and batch = 1 in the Spark NVTX ranges. Every per-matrix inference above depends on it.
- Count `syevj` kernels per `basis_eigh` range and divide by 48. If the ratio varies strongly between
  blocks, sweep counts are data-dependent. That would identify which blocks are ill-conditioned and is
  relevant to the FP64 fallback.
- Check whether the FP64 retry (`LinAlgError`) ever fired. It would appear as `syevd` kernels (FP64 n=128
  takes the syevd path) inside `basis_eigh`.
- Check whether the `split_eigh` ranges contain exactly one `syevjBatched`-family kernel sequence plus one
  synchronization each. Expected: 100 calls and 100 syncs, plus 50 syncs from the basis error check.
- The host times (sum 32.9 s profiled, against a 26.2 s unprofiled stage) are inflated by tracing:
  bound ≈ 20 µs and eigh ≈ 26 µs per launch, against an expected unprofiled 5-8 µs per eager op. A range
  that starts with a synchronization also absorbs previously queued model work. The first `basis_eigh`
  sync in each block waits for that block's QKV GEMMs.
- Power plateau around 320 W: **[H]** the GPU is starved during host-launch-bound phases (ASAG eager chains)
  and during eigensolver host round trips. This predicts low SM activity with stable clocks. Check whether
  the low-power intervals coincide with `correction_*` and `basis_eigh` ranges on the GPU timeline.

### A.7 Expected unprofiled impact [H, not a promise]

- Eigensolver: at least its 2.85 s of device time is serialized. A realistic unprofiled share is ≈ 3-4 s of
  the 26.2 s final stage.
- ASAG eager chains: 775 k launches at about 5-8 µs host cost each is ≈ 4-6 s host. Device time is 2.07 s
  [R]. Overlap with model work is limited because the chains run between attention and output projection.
- Plausible removable time: **≈ 5-9 s of the final stage.**
- Discriminating experiment E1 (§C.3) measures the launch-overhead share directly at almost no cost.

## B. Independent recommended architecture

### B.1 Spark principal basis and split eigensolvers (Kitchen)

**Preferred: a native batched symmetric Jacobi eigensolver.**
- Two-sided cyclic Jacobi with parallel round-robin ordering.
- One CTA per matrix for n = 128. One warp per matrix (or several matrices per CTA) for the n = 16 split
  Grams.
- FP32, Rutishauser rotations, device-side termination: skip a rotation when
  |a_pq| ≤ ε·sqrt(|a_pp a_qq|), and stop after a sweep with no rotation, with a fixed maximum (12).
- Deterministic thread mapping.
- In-CTA descending sort with deterministic ties.
- Canonical column signs (largest-magnitude entry positive).
- Output V (or only the top-r columns) directly. One launch, **no host synchronization, CUDA-graph-capturable.**
- Place it beside `group_leaves` in `sol_attn_preprocess.cu`, which already uses the same design style.

Rationale:
- Jacobi is the textbook method for high accuracy on small dense symmetric matrices. It is
  gap-independent and has no convergence-failure mode. In the worst case it delivers an orthogonal V after
  the sweep cap.
- In the CPU prototype it reached the FP32 floor in **8 sweeps** [T]. The projector error against FP64 was
  ≤ 1.6e-4, at or below LAPACK FP32 (3.7e-4 / 4.3e-4 on the same matrices). The off-norm was 1.6e-6 relative
  and orthogonality 3e-5 [T].
- The data flow per round (64 disjoint pairs, row and column updates) maps onto shared memory: A takes
  64 KB in FP32 with padding. V needs another 64 KB. On SM120 (99 KB per block) V lives in registers
  (256 threads × 64) or in L1/L2-resident global memory.

Alternatives considered:

| Alternative | Verdict | Reason |
|---|---|---|
| Block subspace iteration + CholeskyQR2 + Rayleigh–Ritz (torch ops) | Good second choice; no native code, HIP parity for free | Accuracy is gap-dependent through λ_{33}/λ_{16}^q. Reached 2e-5 at 12 iterations on test spectra [T]. Rayleigh–Ritz still needs a small eigh, which is a sync in torch unless done by hand. About 60-100 launches. Acceptable if native code is unwanted, but the accuracy guarantee is data-dependent. |
| `torch.linalg.eigh(gram.cpu())` | Interim diagnostic only | One 3 MB D2H copy, one sync and LAPACK on the host. Likely 10-30 ms/call [H] against tens of ms now, but it drains the stream. Useful as a one-line experiment to bound the gain. |
| `cusolverDnXsyevBatched` for n = 128 | Research candidate | One public secondary report says CUDA 13 lifted X-API dimension limits; unverified. PyTorch routes only n ≤ 32 to it. Needs a direct-binding test on hardware for size support, host workspace and synchronization behaviour. |
| MAGMA backend (`preferred_linalg_library`) | Rejected | Hybrid CPU syevd: synchronizes and adds host compute. |
| Power iteration / deflation for 16 vectors | Rejected | Serial in r, sensitive to clustered eigenvalues. |
| Repeated squaring | Rejected | Collapses the lower part of the top-16 in FP32. |
| FP64 retry | Remove for the new solver | Jacobi has no non-convergence failure. NaN/Inf input propagates (see invariants). |

Required invariants:
- Orthonormal basis of the top-16 subspace: projector error ≤ the FP32 LAPACK level on qualified probes.
- Descending order and deterministic signs.
- Bitwise run-to-run determinism on one GPU and build.
- No host synchronization, and graph-capture safety, which must be tested.
- Behaviour on rank-deficient, zero, duplicated and degenerate spectra must be defined:
  - V = I is valid for zero or diagonal input;
  - any orthonormal basis of a degenerate space is valid.
- NaN/Inf input must not hang or read out of bounds. Today it raises `LinAlgError` twice and then fails.
  The new contract must be explicit: either propagate (Spark output becomes non-finite anyway) or set a
  device flag read only in debug or diagnostic mode.

**Not invariants: partition parity and permutation parity.** Measured at production scale, 74,000 tokens
[T, synthetic keys]:

| Basis compared with FP64 LAPACK | Block co-membership agreement |
|---|---|
| Another exact solver (FP32 LAPACK) | 13-43 % |
| FP64 LAPACK on a different but equally valid row sample | 11-25 % |
| Jacobi | 12-30 % |
| Subspace iteration | 19-47 % |

Block coherence was equal to ±0.001 for every solver, against 0.79-0.88 (or 0.016 for low rank) for
random grouping. The proxy sparse-attention error was equal within run-to-run spread (±0.015).

The grouping is chaotic with respect to ulp-level basis perturbations, but its *quality* is stable.
Today's code is already not partition-stable across cuSOLVER versions, sampling or FP32/FP64 paths. Tests
asserting identical orders against the old solver would be wrong. Tests that only check the eigensolver are
insufficient. Qualification must be distributional (§D).

The split eigensolvers ([B·nodes, 16, 16]) should use the same kernel, n = 16, with one matrix per warp.
That removes the remaining two syncs per Spark call. The latency gain is small. The main gain is
graph-capturability.

Compatibility:
- Kitchen #408 is upstream-bound. The kernel is a generic `sol_*` planner primitive with an eager
  reference (the prototype's `jacobi_eigh`).
- The capability is exposed through the existing build/version mechanism, for example a new
  `spark_attention_lse_version` or a `sol_group_*` attribute check.
- HIP keeps `torch.linalg.eigh` (rocSOLVER batched syevd is already batched) until a port exists.
- Scale-Locked's `_spark_stream_capturing` refusal becomes removable only after every synchronization in
  `sol_key_order` is gone **and** capture is tested.

### B.2 ASAG correction bound, construction and selective recombination (Scale-Locked)

**Preferred: one fused per-token-row operator for the anchored family, with the existing eager code kept
as the general reference and fallback.**

The kernel prototype is `asag_fused_prototype.py` (Triton). For each (batch, image token) it loads all
heads at once (48×128 tile) and computes in FP32 registers:
1. optional selective rewrite of (T, L_T) by K group partitions (`coupled` / `preserve_text_mass`);
2. per-head text mass and the cancellation-free `text_mass_difference` for each anchored reference;
3. the direction D = T′ − I, the baseline B = I + mD and the correction C = Σ_r ((D·Δq_r)·comp_r)·coef_r,
   with the eager association order kept;
4. the complete `_bound_factor` contract: plain FP32 norms for in-range rows; exactly
   power-of-two-scaled norms (two exact multiplies, frexp emulated by bit operations including
   subnormal peaks) otherwise; the gap clamp at ±160; NaN-propagating `clamp_max`;
5. `C·f + B`, cast and stored directly into the model's (B, tokens, H·D) output rows.

There is **one launch per guided block** (or per token-group span). No FP32 tensor of size tokens×features
exists. Chunking becomes irrelevant on this path.

Expected mechanism [H]: per block it reads I, T and 2 group partitions and writes out, about 60 KB per
token, ≈ 4.4 GB at 74 k tokens. That is ≈ 3 ms at a realistic 1.5 TB/s. Today it is about 37 ms of GPU time
[R] plus about 13.8 k launches per block, so 56 blocks go from ≈ 2.1 s GPU and several seconds of host
launch time to ≈ 0.2 s.

Why one integrated kernel rather than separately fused primitives:
- In the anchored family both B and C are I plus per-(token, head) scalars times D. A separate fused bound
  would still need FP32 B and C materialized: two 0.9-1.8 GB tensors per block, or chunking again.
- The integrated kernel's register footprint is modest: two 48×128 FP32 tiles plus temporaries.
- The family covers any number of anchored references (global and concept, shared budget) and image-only
  references (B − I = mD has the same form).

Scope rule (host-side decisions only, no tensor inspection):
- Fused when:
  - execution is partitioned;
  - diagnostics are off;
  - there is no resolution record and no token diagnostics;
  - normalization is `correction_l1`/`l2`;
  - the projection is the identity;
  - the correction budget is shared;
  - every reference is either value-free anchored or image-only;
  - token mode is selective (rewrite or log-space route) or there is no token guidance;
  - head_dim is 128 (or any power of two);
  - dtype is fp16 or bf16.
- Everything else uses the unchanged eager path:
  - legacy NAG, `none`, non-identity projection, independent budget;
  - content or interior-anchor operators (they read R);
  - independent residual mode;
  - diagnostics or measurement.
- This bounds the variant count to a handful of constexpr specializations (order, parts count ≤ 4, policy,
  route, refs ≤ 2), not a combinatorial family.
- The log-space route (`selective_logsumexp`) is the same kernel with a different prologue:
  - native and new LSEs by per-head logsumexp over the complement and partitions;
  - T′ as the exp-weighted mixture;
  - no subtraction, so the cancellation fix is preserved exactly. Do not route attenuated groups through
    the rewrite.

Numerical results of the prototype [T, CPU interpreter, 34 tests, `test_asag_fused_prototype.py`]:
- FP32 output agrees with the eager pinned operators within **≤ 2e-6 per-row relative L2** for:
  - 1-2 references, 0-2 partitions, both policies, L1 and L2;
  - tight limits (clipping);
  - rows scaled by 2^±60, 2^±100 and 2^-126 (scaled path, after exact rescaling: 6.8e-8);
  - mixed huge/tiny/zero rows in one launch;
  - NaN/Inf rows, where non-finite positions match exactly.
- bf16 outputs differ by at most 1 bf16 ulp.
- A zero correction returns the kernel's own baseline bit for bit. The baseline differs from eager only by
  `sigmoid`/`exp` rounding, ≤ 1e-6 relative.
- **The fused path is not bitwise-identical to eager.** Reduction order, `exp`/`sigmoid` implementation and
  FMA contraction differ. "Bit-for-bit with the previous arithmetic" can hold only within the eager path.
  The acceptance criterion must be tolerance-based.
- Interpreter caveats:
  - numpy semantics without FMA contraction, and `libdevice` is unavailable;
  - the prototype therefore uses Kahan's `expm1`, accurate near 0 for x ≤ 0, and `log(1+s)` instead of
    `log1p`;
  - production must use `libdevice.expm1`/`log1p`;
  - GPU `exp` approximations must be re-qualified on hardware.

Rejected or deprioritized:

| Option | Verdict | Reason |
|---|---|---|
| `torch.compile` of the eager chain | Rejected for production | Dynamic shapes (spans, last chunk), first-use compile latency, recompiles per configuration, little control of reduction order or the robust path. |
| CUDA graphs over the eager chain | Rejected | Chunk counts and shapes vary; allocator churn remains; it hides launches without removing 12 passes of traffic. |
| Native CUDA in Kitchen for ASAG math | Rejected | Wrong ownership (upstream Kitchen PR); Scale-Locked already uses Triton as an optional, lazily imported accelerator (LSE-only kernel, ImportError → fallback); the fused path must follow the same optional-with-eager-fallback pattern. |
| A cheaper "fast" bound (epsilon or clamps) | Rejected | Violates the robust contract. |
| One-pass with predicated scaling and no plain path | Rejected | Would change in-range rows. Computing both in registers is free. |

### B.3 Chunk and memory policy

- Fused path: no FP32 chunking. Spans are bounded only by `partition_chunk_mb` for the bf16 group-partition
  outputs. At the production value of 2048 MB, 2 partitions cover 86 k queries per span, so one span per
  block at 74 k tokens.
- Eager path: correct the `b*h*d*4` byte/element mismatch, or document it as a byte budget. Optionally raise
  the budget memory-aware. Output is bitwise-unchanged with diagnostics off (rows are independent).
  Diagnostic FP64 sums change order only.

### B.4 Reference partitions

- With the production `arithmetic_only`, the reference image-query partition computes and writes an unused
  R of about 0.9 GB.
- After fusion, a value-free reference LSE is the natural input (the kernel consumes only L_R). Two options:
  - enable the existing Triton LSE-only kernel (`anchored_fast_path=auto`);
  - add a value-free variant of the exact kernel.
- The measured direct cost is small: 68.5 ms per final stage [R]. Priority is low. The value is memory
  traffic, about 0.9 GB written and freed per block, and allocator churn.
- Do not switch production defaults without a same-input LSE comparison at 74 k tokens; the existing pair
  qualification is at small probes.

### B.5 Native Spark attention

No change recommended. 26 ms per call against 286 ms for dense INT8 [R], on different blocks. Nothing in
the source suggests the native pipeline is the bottleneck once grouping is fixed.

## C. Prototype and experimental evidence

Everything is in `research/krea-gpu-independent-20261211/`. It is CPU-only, with no hardware timings.

1. `spark_basis_prototype.py`:
   - vectorized parallel-order Jacobi (algorithmic reference for the kernel);
   - subspace iteration;
   - `_feature_basis` with pluggable solvers;
   - a CPU emulation of `_group_rows`: Python top levels as at e713151, and `group_leaves` emulated with
     int8 features, 16-step power iteration and (score, slot) ordering;
   - metrics: projector distance, block co-membership agreement, block coherence, and a block-sparse proxy
     attention error.
2. `run_spark_basis_experiment.py` uses three synthetic key models: clustered, near-degenerate λ16≈λ17, and
   rank-8. Results are in `results_spark_basis_24576x2.txt` and `results_spark_basis_74000x1.txt`.
3. `asag_fused_prototype.py` and `test_asag_fused_prototype.py`: run with `TRITON_INTERPRET=1`; 34 passed.

### C.3 Minimal decisive experiments on the production GPU, in order

- **E1, launch-overhead share (one-line change, output-neutral):** raise the per-temporary budget in
  `_asag_partitioned` from about 4.2 M to 67 M elements, so about 7 chunks per block instead of 109. Measure
  unprofiled final-stage latency. The latency drop bounds what ASAG launch overhead costs. It needs only
  ≈ 4 × 1.6 GB of FP32 temporaries.
- **E2, eigensolver share:** replace the basis `eigh` with `eigh(gram.cpu())` (temporary) and measure.
  This bounds the eigensolver gain before any kernel work.
- **E3, arms A/B/C/D** (§D), unprofiled, warm, same seed, prompt, references and settings, at 7.75 k, 24 k
  and 74 k tokens.

## D. Review criteria for the implementation

**Accept** when all of the following hold:

1. Eigensolver:
   - sync-free (verified by an Nsight range with no `cudaStreamSynchronize` / memcpy D2H in `key_order`),
     or a single sync with a documented reason;
   - projector error ≤ the FP32 LAPACK level on adversarial spectra (degenerate, rank-deficient, zero,
     scaled);
   - orthonormality ≤ 1e-4;
   - deterministic;
   - grouping quality equal within noise on a distributional test. A partition-equality test does not count.
2. Spark LSE and output against dense FP32 attention, at 74 k tokens on real Krea 2 Q/K/V captured from
   blocks 2-26: the error distribution of old grouping and new grouping is indistinguishable. Compare
   across several seeds of the row sample to calibrate natural variation.
3. Fused ASAG:
   - tolerance-qualified against the eager path, including scaled-path rows, zero rows, NaN/Inf
     propagation, L1/L2, clipping, both policies and both selective routes;
   - exact zero-correction identity relative to its own baseline;
   - fallback to eager for every out-of-scope configuration, decided on the host;
   - no hidden synchronization;
   - out-of-place writes confined to the image rows.
4. The benchmark measures unprofiled end-to-end stage latency for arms A-D. Kernel benchmarks compare
   against the actual production eager chain, not a strawman.

**Require corrective changes** for any of:
- tests that only check eigenpairs and not grouping or attention;
- partition-equality assertions against the old solver;
- loss of the scaled-norm path or of NaN propagation;
- bitwise-parity claims across eager and fused paths;
- `exp(x) − 1` where eager uses `expm1`;
- use of the subtraction rewrite where `selective_logsumexp` is required;
- host reads to select the plain or scaled path;
- unqualified automatic activation;
- coupling to private Kitchen symbols without a capability/version check.

**Reject despite passing tests** if either holds:
- the eigensolver replacement is iterative with a fixed small iteration count and no gap-independent
  accuracy argument or adversarial-spectrum qualification;
- the ASAG path depends on chunk shapes for correctness, or materializes full-image FP32 temporaries in place
  of fusion and so raises peak VRAM by several GB without measurement.

**Prefer an alternative** when the alternative removes synchronizations or launches by an order of magnitude
more at equal numerical contract.

**Require opt-in instead of auto** for any route without hardware qualification, any change of sparse
selection behaviour, and the LSE-only switch.

## E. Opportunities beyond the supplied findings (ranked)

1. **Integrated anchored ASAG kernel**, covering selective rewrite or log-space recombination, mass,
   difference, baseline, contrast, bound and output write in one pass (B.2). It removes three of the four
   launch sources together. Highest impact, strong source evidence, moderate effort.
2. **Sync-free Jacobi basis and split solver** (B.1). Second-largest gain. It also makes Spark key ordering
   graph-capturable.
3. **Spark in the intermediate stage at 24 k tokens [H].** Dense INT8 at 24 k is about
   286 ms × (24/74)² ≈ 30 ms per call; Spark is likely a few ms plus grouping. After B.1, grouping overhead
   is small. Possible saving: about 25 ms × 24 Spark-eligible blocks × predictions. Quality risk from sparsity
   at lower token counts requires the same qualification protocol plus image A/B. Opt-in.
4. **Value-free reference partition** (B.4): removes about 0.9 GB of writes per block and an unused full
   FlashAttention output. Low latency gain.
5. **Eager-path chunk fix** (B.3): bitwise-neutral and immediate, about a 4× launch reduction for every
   configuration that stays on the eager path (diagnostics, legacy NAG, projections).
6. After 1 and 2, the expected next bottleneck is the native model ops (9.7 s GPU [R]): GEMMs and activation
   quantization. Re-profile before acting.

## F. Phase 2 comparison anchors

Compare the implementation against these specific positions:
- Jacobi kernel against any iterative or top-r method (accuracy argument and adversarial qualification);
- the treatment of the split eigensolvers;
- the FP64 fallback contract;
- distributional grouping qualification;
- an integrated against a separately fused bound;
- scope gating and fallback;
- the chunk-policy resolution;
- LSE-only status under `arithmetic_only`;
- tolerance-based (not bitwise) acceptance;
- graph-capture claims.
