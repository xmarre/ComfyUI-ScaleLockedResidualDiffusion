# Krea 2 GPU execution optimizations: Phase 2 implementation review

This review covers the batched Spark basis solver (Kitchen) and the fused anchored ASAG
correction (Scale-Locked). It compares both against the independent architecture in
`PHASE1_ASSESSMENT.md` and records the corrective changes made.

Evidence classes:
- **[S]** source inspection.
- **[T]** executed test or script, on CPU (or the Triton interpreter where stated).
- **[R]** a reported measurement that was not reproduced here.
- **[H]** hypothesis.

No GPU was available for this review, so every performance and image-quality statement is [R] or [H].

## 1. Verified repository state

| Item | Before review | After review |
|---|---|---|
| Kitchen PR #408 head (`xmarre/comfy-kitchen:work/spark-attention-lse`) | `45fc282`: one commit on `e259c3d`, author xmarre | `e361fae`: one commit on `e259c3d`, author xmarre (amended) |
| Kitchen mirror `work/krea-gpu-20261211` | `45fc282` | unchanged (`45fc282`) |
| Kitchen checkpoint | `checkpoint/phase2-review-45fc282` | kept |
| Scale-Locked PR #27 head (`xmarre/tender-lamport-hhg9sv`) | `1436cf9`, base `xmarre/nifty-ptolemy-1k3wzo` (`97d439a`, PR #26) | `1fab865` on top of `1436cf9` (see section 8 for publication status) |
| Scale-Locked PR #26 | `97d439a` | unchanged |
| Scale-Locked checkpoint | `checkpoint/phase2-review-1436cf9` | kept |
| Spectrum-Krea2 PR #7 (`b977af8`) | read-only consumer of `spark_partition_witness` | unchanged |

Topology is preserved:
- #408 is still one upstream-bound commit with the original authorship.
- #27 still depends on #26. The correction was added as a new commit, with no rebase.

## 2. Comparison with Phase 1 positions

Classification key:
- **E**: equivalent or better.
- **A**: acceptable alternative.
- **I**: inferior, corrected here.
- **O**: open; needs hardware evidence.

| Aspect | Phase 1 position | Implementation | Class |
|---|---|---|---|
| Basis solver | Native sync-free Jacobi, one CTA per 128×128, graph-capturable | ctypes binding to the already-loaded `cusolverDnXsyevBatched`; one host decision per call; not capturable | A/O. Smallest code surface and no new CUDA source in an upstream PR. Support for n=128 and its speed are unverified (vendor docs were unreachable from here). The fallback counter is the witness. Jacobi stays the fallback design if XsyevBatched is slow or rejects n=128. |
| Synchronization | Sync-free preferred, else one documented sync | One sync (`bool(_valid(...))`), documented. Split eigensolvers keep their two `eigh` syncs. | A. Graph capture stays refused, which is consistent. |
| Acceptance checks | Residual/orthogonality at the FP32 LAPACK level; any basis of a degenerate subspace is valid | info, finite, ascending, residual ≤ 2e-5·λmax, orthogonality ≤ 2e-5, **plus a spectral-gap requirement at the rank-16 cut** | I, corrected (F1) |
| FP64 retry | Remove for a non-failing solver | Kept on the torch fallback path only | E |
| Split eigensolvers | Same kernel at n=16 | Unchanged (already on batched `syevj`) | A. Low latency weight (reported 700 launches, 0.0046 s). |
| Grouping qualification | Distributional; no partition-parity assertions | `samples/compare_spark_grouping.py` compares retained-key sets and attention. Tests check projectors and singular values, not partition equality. | E |
| Solver change and forecasting | Within-class change, not a route change | Fallback reported as realized route `spark_basis_fallback`. Spectrum's mask check fails and disables forecasting for the run. | I, corrected (F2) |
| Fused ASAG scope | One integrated per-row operator (selective route, mass, difference, contrast, bound, write) | `_stats` kernel (mass, diff, mixture coefficients; direct, rewrite and stable-logsumexp modes) plus a `_write` kernel per (b,t) row; standalone fused `bound` | E. Two launches per span instead of one; same arithmetic contract. |
| Plain/scaled bound path | Device-side, no host read | Device-side joint gate; exact power-of-two scaling; subnormal handling | E [S, T] |
| `expm1` / stable route | `expm1` for the rewrite; `selective_logsumexp` where required | `expm1` gains (mode 1); log-space mode 2 | E [S] |
| Scope gating | Host-decided eager fallback for every out-of-scope configuration | Gate excludes diagnostics, records, independent budget, token residual, projections, multiple references, `mass_only`, capture, determinism, grad, sm<8 | E [S] |
| Acceptance criterion | Tolerance, not bitwise | Tolerance against eager and an FP64 key-bias oracle; bitwise only for the untouched text and reference rows | E [T] |
| Chunk policy | Fix the bytes-vs-elements mismatch (`token_step(b*h*d*4)`) | Unchanged. The fused span reuses the attention span, so there are 109 spans per correction at 6104 image tokens. | O. Not a defect: 16 MiB per row block is a working-set budget. A larger fused span would cut launches further but is coupled to token-partition spans. |
| LSE-only under `arithmetic_only` | Unused in production | `ref=None` for fast kinds when diagnostics are off. The full reference partition still runs. | A |
| Activation | Opt-in until GPU-qualified | `CK_SPARK_EIGH=batched` and `SLRD_ASAG_FUSION=full` are opt-in. Defaults are `torch` and `off`. | E |

## 3. Findings

### F1. The gap check rejected valid basis solves (Kitchen, corrected)

- **Severity:** medium (performance; amplified to high by F2).
- **Location:** `comfy_kitchen/backends/cuda/_spark_eigh.py`, `_valid`.
- **Violated invariant:** acceptance must admit every orthonormal basis of a top-r invariant subspace. Grouping consumes only that subspace, and the PyTorch path picks an equally arbitrary basis when the cut is degenerate.
- **Trigger:** a head whose whitened unit keys span at most 16 directions (zero, constant or low-rank keys), or a cluster straddling the cut.
- **Root cause:** a uniqueness condition (`λ_{n-16} - λ_{n-17} > 32·eps·λmax`) was applied to a problem where uniqueness is not required. Because the check reduces with `.all()`, one such head rejects the whole batch.
- **Evidence [T]:**
  - With a rank-8 Gram matrix, gap/threshold ≈ 1e-6, so the batch fell back.
  - The eigenpairs from FP32 LAPACK on the same matrices pass residual (≈6–8e-7·λmax) and orthogonality (≈2.2e-6) with about a 10× margin.
  - The repository's own `test_metric_degeneracies` covers the zero and low-rank cases only on CPU, where the candidate is ineligible, so it never exercised this.
- **Fix:** removed the gap condition; info, finiteness, ordering, residual and orthogonality checks are kept. The comment, the failure message and the README were updated.
- **Regression coverage:**
  - `test_rank_deficient_gram_is_accepted[zero|rank8|constant]`.
  - The degenerate-cut cases in `test_cut_and_residual_guard` now assert acceptance.
  - Result: 11 passed, 1 skipped (CUDA) [T]; ruff is clean.
- **Uncertainty:** none on correctness. How often real Krea heads hit the cut is unknown [H: rare].

### F2. A basis solver fallback disabled Spectrum for the rest of the run (Scale-Locked, corrected)

- **Severity:** high when `CK_SPARK_EIGH=batched` meets any fallback; none with the defaults.
- **Location:** `krea2_nag.py`, `_asag_partitioned`, the Spark basis counter block.
- **Violated invariant:** the realized route classifies numerically distinct execution classes (native, dense, spark). Both basis solvers give the same route: the same Gram matrix, the same top subspace, the same grouping algorithm, budget and exact attention over retained keys. Retained key sets are not reproducible across ulp-level basis perturbations even with a single solver (Phase 1: co-membership agreement of 13–43% between two exact solvers, with coherence equal to ±0.001).
- **Trigger:** `requested == "batched"` with `solved != 1` or `fallback != 0`. Any F1 rejection, a missing or unsupported XsyevBatched, or one residual failure is enough.
- **Root cause:** the realized value was set to `spark_basis_fallback`. Spectrum PR #7's `spark_partition_matches` then fails (`realized == plan` is false) and calls `session.disable(...)`. That ends forecasting for the whole run; it does not just exclude one anchor, which is what the originating commit message describes.
- **Consequences:**
  - Real loss of Spectrum speedup in production with the opt-in.
  - Benchmark confounding: if XsyevBatched rejects n=128, arms B and D lose forecasting and look much slower than A and C for reasons unrelated to the solver.
- **Fix:** `realized` stays `spark`. `spark_batched_solves` and `spark_basis_fallbacks` remain as provenance in stats, logs and the provenance block. The documentation now states that a nonzero fallback count means the arm did not measure the batched solver.
- **Regression coverage:**
  - `test_spark_basis_forecast_witness[True|False]` now asserts `realized == plan` in both cases, with counters unchanged.
  - Targeted suites (fusion, spark_attention, int8, lse_only, nag_math): 233 passed [T].

### F3. The cuSOLVER binding caches a missing library permanently (Kitchen, not changed)

- `_library()` is `@cache`d, so a `None` result persists for the process.
- `libcusolver` comes from the lazily loaded `libtorch_cuda_linalg.so` [S]. However, `_feature_basis` calls `torch.linalg.cholesky_ex` before `_basis_vectors`, which loads it [S], and current pip wheels already map it at import [T, torch 2.15 CPU wheel].
- **Residual risk:** two different cusolver copies in one process give a permanent fallback (conservative, and visible through the counters).
- No change made.

### F4. XsyevBatched at n=128 is unqualified (open)

- The claimed counter outcome (`spark_batched_solves=50`, `spark_basis_fallbacks=0`) is [R].
- Vendor documentation for size limits could not be reached from this environment.
- If the routine rejects n=128 or is slower than per-matrix `syevj`, the native Jacobi kernel from Phase 1 B.1 is the replacement design (prototype and accuracy data in this directory).

### F5. Residual synchronization and capture (open, consistent)

- The batched path keeps one host sync per Spark call, plus two for the split solvers.
- Capture is refused explicitly. No claim of graph safety is made, so this is consistent.

### Reviewed and found correct [S, T]

- **Fused bound:** plain gate, exact scaled path, NaN propagation, inf exponent handling. `clamp_min(TINY)` and `where(cn>0)` are equivalent on reachable inputs.
- **Gating:** `mass_only` is excluded.
- **Span alignment:** the fused span always starts at `token_cache[0]` and is guarded by a shape check. A dispatch miss falls back to eager without repeating attention.
- **Reference handling:** dropping `ref` for fast kinds under `shared_direction_requested` with diagnostics off is safe.
- **Basis counters:** one basis solve per Spark call (either `sol_key_order` or `_key_order_from_carriers`), so `solved == 1` is the normal case.
- **Interpreter tests:** the 41 fusion tests run the kernels directly in the Triton interpreter and passed in this environment [T].

## 4. Numerical qualification

| Quantity | Result | Class |
|---|---|---|
| Fused bound vs eager (L1, L2) | 3.58e-6, 4.77e-7 relative | R, consistent with Phase 1 prototype ≤ 2e-6 [T] |
| Full fused correction vs FP64 key-bias oracle | 4.63e-7 | R; test present and passing in the interpreter [T] |
| Batched basis acceptance thresholds | Exact FP32 eigenpairs pass with about a 10× margin | T |
| Grouping quality across solvers | Equal coherence (±0.001) across exact solvers | T (Phase 1, synthetic keys) |
| Grouping parity | Not an invariant; not asserted | — |

## 5. Performance qualification

- Nothing was measured here (no GPU).
- Reported targets: basis eigensolver 2.852 s and 579,360 launches; bound 1.213 s; construction plus recombination 0.858 s.
- Expected effect [H]:
  - XsyevBatched should remove most basis launches, if supported at n=128.
  - Fusion should replace the bound, construction and recombination chains with two launches per span.
- After these changes the reported dominant costs are dense INT8 GEMM (≈5.7 s) and activation quantization (≈0.66 s). Re-profile before targeting them.

## 6. Image quality

- Not assessed; no GPU.
- Under F2's fix, an arm with basis fallbacks keeps forecasting, so its images are comparable to arm A.

## 7. Minimal hardware validation procedure

1. **Arms A–D** (`CK_SPARK_EIGH` ∈ {torch, batched} × `SLRD_ASAG_FUSION` ∈ {off, full}) with `SLRD_BENCH_REEXECUTE=1`:
   - record the first run separately;
   - discard two warmups;
   - take five runs each, reporting median and spread.
2. **Counter gate for B and D:**
   - `spark_batched_solves == spark_partition_calls`;
   - `spark_basis_fallbacks == 0`.
   - If fallbacks are nonzero, B and D measure the torch solver. Read the one-time Kitchen warning for the reason (unsupported size, residual or orthogonality failure).
3. **Spectrum:** the forecast and native evaluation counts must match across all four arms.
4. **E1 (basis isolation):**
   - Time `key_order` per call under Nsight for A and B.
   - Expect one `cusolverDnXsyevBatched` and no per-head `syevj` loop in B.
5. **E2 (grouping quality):**
   - Run `samples/compare_spark_grouping.py` on captured block 2–26 Q/K/V, across several row-sample seeds.
   - Retained-key attention error for B must lie within A's seed-to-seed spread.
6. **Image A/B:**
   - Same seed, prompt and ladder.
   - Check A's replay variability first, then compare B, C and D for composition, identity, anatomy and texture.

## 8. Corrective changes

| Repository | Change | Commit | Status |
|---|---|---|---|
| comfy-kitchen | F1: remove the gap condition; tests; README | amended into `e361fae` | Published on #408 |
| Scale-Locked | F2: realized route stays `spark`; test; docs | `1fab865` on `1436cf9` | Committed locally; push to the #27 head branch pending approval |

## 9. Remaining work (ranked)

1. **Hardware qualification of XsyevBatched at n=128** (section 7, steps 2 and 4). If it fails or is slow, implement the Phase 1 Jacobi kernel.
2. **Distributional grouping and image A/B** (steps 5 and 6) before considering any default change.
3. **Re-profile after fusion.** Then decide between the INT8 GEMM and activation-quantization work, and whether to use Spark for the intermediate stage at 24k tokens (opt-in, with the same qualification).
4. **Optional:** decouple the fused span from the 16 MiB attention span to cut fused launches further. This needs measurement of peak VRAM.
