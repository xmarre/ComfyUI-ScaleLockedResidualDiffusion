# Krea 2 GPU execution, round 2: Phase 2 reconciliation

Date: 2026-12-11. Compares the published round-2 implementation with the immutable Phase 1 record
(`PHASE1_ASSESSMENT_ROUND2.md`, checkpoint branch `checkpoint/round2-phase1-dc481d7`). Evidence tags:
[S] source read, [T] executed test, [R] reported hardware measurement not reproduced here, [H] hypothesis.
No GPU was available for this review, so every performance statement is [R] or [H].

## 1. Verified repository state

| PR | Reviewed head | Base | Topology / author | CI | Checkpoint branch |
|---|---|---|---|---|---|
| Comfy-Org/comfy-kitchen#408 | `79b1d48` | `e259c3d` | 1 commit, xmarre | upstream checks not readable from this session | `xmarre/comfy-kitchen` `checkpoint/round2-phase2-408-79b1d48` |
| Comfy-Org/comfy-kitchen#410 (new, draft) | `19d6c3b` | `e259c3d` | 1 commit, xmarre | not readable | `checkpoint/round2-phase2-410-19d6c3b` |
| Comfy-Org/ComfyUI#18371 (new, draft) | `4e33eed` | `c21722a` | 1 commit, xmarre; head branch `xmarre/ComfyUI` `work/krea2-shared-convrot` | not readable | `xmarre/ComfyUI` `checkpoint/round2-phase2-18371-4e33eed` |
| xmarre/ComfyUI-ScaleLockedResidualDiffusion#27 | `587551b` | #26 `97d439a` | 2 new commits on `1fab865`..`8b7c9a0` | 2/2 success (`cpu-noise-invariants`, `native-krea2-cpu`) | `checkpoint/round2-phase2-27-587551b` |
| xmarre/ComfyUI-Spectrum-Krea2#7 | `2f4e23c` | `b977af8` | 1 new commit | 5/5 success | `checkpoint/round2-phase2-7-2f4e23c` |
| xmarre/ComfyUI-ModeExplorer#2 | `1957349` | unchanged | — | — | — |

- Every head matched the handoff.
- #408 is still a single commit on `e259c3d`, so its upstream topology is preserved.
- #27 still depends on #26 (`97d439a`).
- The `b7f3c1f..79b1d48` delta of #408 adds only NVTX profiling ranges and one test.

## 2. Architectural comparison (section 18)

| Component | Phase 1 | Published | Classification |
|---|---|---|---|
| Spark crossover method | Lower `min_tokens` to 16384, no code; A/B against 32768 | Same A/B, plus a fixture-driven crossover benchmark | Equivalent |
| Intermediate execution | Existing selector | Same; a selector test proves 23,940 tokens are admitted at 16384 and excluded at 32768 [T] | Equivalent |
| Sparse quality qualification | Shadow every Spark block against its dense kernel during a real run | One captured block of one evaluation, compared offline in depth (LSE, text mass, competition, delivered correction) | Complementary. The fixture alone cannot meet the breadth criterion (worst block, worst evaluation). Shadow added (§4.2). |
| Threshold / selector policy | Keep the selector; no new knob | Unchanged | Equivalent |
| Native GEMM architecture | No retiling; target memory-bound work and redundant quantization | Kernel identified as the dominant cost [R]; no retiling | Equivalent |
| Activation quantization | Prequantized-consumer API, no weight concatenation | `TensorWiseINT8Layout.linear_shared_input`: one ConvRot quantization, separate GEMMs per weight [S] | Equivalent to the preferred design |
| Activation reuse in ComfyUI | Opt-in Krea 2 reuse | `COMFY_KREA2_SHARED_INT8=1`; refuses hooks, weight functions, overrides, non-resident weights, capture, autocast, training [S, T] | Equivalent; well guarded |
| Producer-consumer fusion (stage A: norm+modulation, RMS+RoPE, residual epilogue) | Rank 2, ≈3.5–4 s [H] | Not pursued | Missed opportunity; still the largest addressable item (§6) |
| LSE-only reference | Deprioritized | Experimental only, with a benchmark | Equivalent |
| Additional ASAG fusion | Deprioritized | None | Equivalent |
| Eager chunking | Rank 7, byte budget | Documented, unchanged | Unresolved, low value |
| Sync / graph safety | Keep the restrictions | Kept; the shared path refuses stream capture | Equivalent |
| Benchmark fingerprint | UUID `IS_CHANGED`; replay limitation documented | UUID plus an on-prompt handler that strips memoized `is_changed` from replayed prompts [S] | Different but superior: it also covers history replay |
| Near-unity retention | Widget `round` at the source, `repr` logging, no approximate thresholds | `repr` logging only | Insufficient: the root cause stays. Fixed (§4.1). |
| Auto dispatch | Rank 6 | Not pursued | Unresolved |
| Companion compatibility | Spectrum needs a contract revision for `c21722a` | Spectrum `2f4e23c` adds `c21722a` contracts and a guarded digest of `shared_int8_input` | Equivalent; verified against #18371 (§3) |

## 3. Hostile review findings

No correctness defect was found in the new code. The checks:

- **Kitchen #410 bitwise equivalence** [S, T]:
  - The shared guard admits the same `k` range as `_fused_convrot_ok` and calls the same `quantize_int8_rowwise_convrot64`, so the codes match the per-layer route.
  - Rows ≤ 2 (the GEMV routes) are refused.
  - Bias, residual, input activation, tiled or transposed weights, non-CUDA providers and capture are refused before any launch.
  - The CUDA test compares with `torch.equal` against per-layer `F.linear`.
- **ComfyUI #18371 dispatch equivalence** [S, T]:
  - `int8_tensorwise` has `quantize_input=False`, so the standard path is the `weight_only_quant` branch: `CastBiasWeightContext(input=None, dtype=weight.dtype)` then `weight.to(dtype=x.dtype)`. The grouped path reproduces it exactly.
  - Any instance `forward` override, per-module or global hook, `weight_function`, `pre_quant_scale`, `comfy_force_cast_weights`, `CombinedLinear` or non-resident non-prefetched weight falls back to the standard path.
  - ModeExplorer #2 registers hooks on `block.attn.gate` and `block.attn.wo`, so it falls back as required.
  - Scale-Locked ASAG uses the attention override inside native blocks, so the grouped projections stay active under ASAG.
  - Tests run here: `tests-unit/comfy_quant/test_krea2_shared.py`, 2 passed and 1 CUDA-only skipped.
- **Spectrum against #18371** [T]: `tools/audit_contracts.py --comfy-root <4e33eed>` reports "43 native source contracts match". `test_native_integration.py` and `test_spark_attention.py` give 173 passed with `COMFY_KREA2_SHARED_INT8` both 0 and 1.
  - Gap (low severity): Spectrum CI audits `c21722a` only. A later #18371 revision would fail closed (forecasting disabled, not wrong) without CI noticing.
- **Memory**: the grouped attention path keeps one INT8 copy of the input plus row scales during the four GEMMs. The standard path allocates the same buffer per GEMM, so the peak does not increase [S].
- **Scale-Locked fingerprint handler**:
  - It edits only `Krea2TurboFlowAlignedRegenerate` nodes, and only when `SLRD_BENCH_REEXECUTE=1`.
  - It registers only when a `PromptServer` instance exists.
  - `smoke_benchmark_cache.py` covers history replay through the real executor (CI passed).

## 4. Corrective implementation (Scale-Locked #27, commits `6aa5130`, `ef7c41d` on `587551b`)

### 4.1 Rounding grid on every ASAG float widget (`6aa5130`)

| | |
|---|---|
| Severity | Medium: silently disables the identity and fused routes |
| Location | `asag_nodes.py`: all 29 FLOAT inputs |
| Invariant | A widget value displayed as `1` equals `1.0`, so that exact gates (`projection_identity`, neutral strengths, the `-1` inherit sentinel) agree with the UI |
| Evidence | Frontend `useFloatWidget.ts` snaps through `snapToRound` (`toFixed`) only when `round` is declared [S]. The saved workflow holds `expansive_retention=0.9999999999999999` [R, handoff]. |
| Root cause | `step` without `round`, so binary accumulation |
| Fix | `round` = 0.01 / 0.001 / 0.00001 for steps 0.05 / 0.01 / 0.0001, matching `nodes.py`. Docs say stored values are used as is. |
| Regression coverage | `tests/test_asag_widget_rounding.py` (AST): every FLOAT declares `round`, `round` divides `step`, and literal defaults and minimums lie on the grid. It fails on `587551b` and passes on `6aa5130` [T]. It is added to the CI list. |
| Uncertainty | Existing saved workflows keep their stored values until edited. No backend tolerance was introduced, deliberately. |

### 4.2 Opt-in per-block Spark shadow (`ef7c41d`)

- `SLRD_SPARK_SHADOW=<jsonl>` makes every block that realizes Spark also run `call.image_kernel or kernel`. That is the exact kernel the same block uses on fallback.
- It runs on the same `qi/ki/vi` and records, per stage, tokens, evaluation and block:
  - LSE error quantiles over all rows and heads;
  - `mass_bound_p99`;
  - output relative RMS.
- The Spark result is returned unchanged.
- Unset, the cost is one module-level truthiness check per block.
- `python krea2_spark_shadow.py file.jsonl` summarizes per stage and flags blocks ≥ 3× the stage median.
- Tests:
  - A driven `_asag_partitioned` run shows the output is bitwise unchanged.
  - A record is written only for realized Spark blocks, with exact metadata, and the LSE shift and output RRMS are recovered.
  - Summarizer outlier logic.
- This supersedes the research prototype in this directory: the hook now knows the true block index, where the prototype had to infer it from the n-th eligible block.

Test status at `ef7c41d` (CI list plus new tests): 1750 passed, 4 skipped [T]. The round-only commit also passes alone (333 targeted) [T].

**Publication:** both commits are published on #27 (`xmarre/tender-lamport-hhg9sv` = `ef7c41d`, fast-forward from `587551b`). CI on `ef7c41d` had not reported when this was written.

## 5. Qualification status

- **Numerical**:
  - #410 and #18371 are bitwise-equal to the per-layer route by construction [S], and in tests on CUDA [R] and CPU [T].
  - Spark at 23,940 tokens is unqualified until a shadow run exists.
- **Performance**: the 8→4 quantizations per block and ≈265 ms estimate are [R/H] and were not reproduced. Phase 1 estimated ≈0.25–0.3 s from the 0.658 s activation-quantization share, which agrees.
- **Production quality**: no change to defaults. Both new runtime paths stay opt-in (`COMFY_KREA2_SHARED_INT8`, `min_tokens`, `SLRD_SPARK_SHADOW`).

## 6. Remaining research (ranked)

1. **Intermediate Spark A/B with shadow.** This is the minimal hardware validation.
   - Run: production workflow, `min_tokens` 16384, `SLRD_SPARK_SHADOW` set.
   - Accept: the 23,940-token stage has a p99 |ΔL| no larger than the 73,926-token stage and ≤ 0.25 nat, an output RRMS within the final stage's distribution, and no outlier block.
   - Then time it without the shadow against 32768. Expected ≈2.2–2.5 s [H].
2. **Stage-A native fusion, combined with #410.** Now the largest addressable cost (≈3.36 s of memory-bound non-GEMM time in the final stage [R-calibrated H]). Proposed design:
   - Fold `(1+prescale)·(1+norm.scale)` into the ConvRot quantizer's existing `rms_norm` input activation.
   - Fold `preshift` into a per-call output bias `W·shift`.
   - Feed the single prepared activation to all four attention GEMMs through a prequantized API that accepts an input activation. Do the same for the MLP pair with the post-norm.
   - This removes the FP32 norm round trip and the materialized modulated input.
   - Phase 1 measured that one fused rounding is no less accurate than the current sequence: rel. RMS vs FP64 0.00948 vs 0.00949 (FP16), 0.01074 vs 0.01122 (BF16) [T].
   - Restrictions:
     - Batch-uniform modulation only (B = 1, no `timestep_zero_index`); everything else falls back.
     - It needs a Kitchen API extension (#410 scope, not #408) and a ComfyUI change (#18371 scope).
     - It needs a Spectrum contract revision, because `SingleStreamBlock.forward` changes.
   - First measure with the existing `COMFY_KREA2_NVTX=1` ranges, which already separate `qkv_gate`, `qk_norm`, `rope_and_gqa`, `attention_out` and the MLP regions.
3. RMS+RoPE (`rms_rope1`, as Lumina uses with GQA) and the INT8 residual epilogue for `wo` and `down`. These fall back whenever a hook observes `wo` (ModeExplorer).
4. Spectrum CI: also audit the #18371 head so a contract drift is visible.
5. Auto dispatch with a first-use self-check (Phase 1 rank 6).
6. Eager chunk byte budget (Phase 1 rank 7).

Decisions taken without guidance:
- The rounding grids follow the `nodes.py` precedent.
- The shadow was added to #27 rather than kept as a research-only custom node, because #27 already hosts the comparable opt-in fixture capture.
- Stage A was not implemented without GPU validation.
