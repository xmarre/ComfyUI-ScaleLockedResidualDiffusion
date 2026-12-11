# Krea 2 GPU execution, round 4: review of the published implementation

Date: 2026-12-11. Evidence tags: [S] source read, [T] test executed here (CPU only), [P] computed from the round-3
Nsight SQLite export, [R] reported, not reproduced. No GPU was available, so no CUDA test or timing was executed.

## 1. Verified state

| PR | Head | Base | Commits / author | CI | Checkpoint branch |
|---|---|---|---|---|---|
| comfy-kitchen#408 | `379cd15` | `e259c3d` | 1, xmarre | upstream not readable here | `checkpoint/round4-review-408-379cd15` |
| comfy-kitchen#410 | `abaff28` | `e259c3d` | 1, xmarre | upstream not readable | `checkpoint/round4-review-410-abaff28` |
| ComfyUI#18371 | `5350a79` | `c21722a` | 1, xmarre | upstream not readable | `checkpoint/round4-review-18371-5350a79` |
| Scale-Locked#27 | `b83b00a` | #26 `97d439a` | 12 new on `ef7c41d` | 2/2 success | `checkpoint/round4-review-27-b83b00a` |
| Spectrum#7 | `dce202d` | — | 1 new | 5/5 success | `checkpoint/round4-review-7-dce202d` |
| ModeExplorer#2 | `1957349` | — | unchanged | — | — |

- The #408 and #410 patches each apply onto `e259c3d` and onto each other in either order [T].
- The GEMM selector is absent from #410 [S]. The explicit-config entry point gains FP16 output and a CUDA test.
- `Krea2-Round4.md` is not in any reachable branch or upload. Its estimates and preflight were not reviewed.

## 2. Separate-input gated ConvRot (#410 + #18371)

### Correctness by source [S]

- **Kernel.** The new kernel is `quantize_gated_convrot_runtime`.
  - It loads both operands with the same TMA map and swizzle as the standard large-M quantizer.
  - It applies the transform in `convrot_read_row`, then calls the unchanged `convrot_rotate_quantize_row`.
  - The standard path for `down` (K = 16384) and `wo` (K = 6144) at M > 8 is `quantize_int8_rowwise_convrot64` → `try_quantize_int8_convrot_fast` → `quantize_convrot_runtime`, so both routes share rotation, absmax, scale and encoding.
- **Rounding.** The activation comes from a 65,536-entry table built by the installed PyTorch `silu` or `sigmoid` kernel. This reproduces the rounded FP16/BF16 activation bit for bit, subnormals and nonfinite values included. The product is `mul.rn.f32` rounded to the input dtype, which is PyTorch's opmath sequence for 16-bit `mul`.
- **Operand order.** SwiGLU is `(gate, up)` → `silu(gate)·up`. The attention gate is `(out, gate)` → `out·sigmoid(gate)`.
- **Ownership.**
  - `gated_int8_input` holds the weight cast context until the prepared GEMM has been issued.
  - The floating operands are released before the GEMM output is allocated (stream-ordered).
  - Any module or global hook, `weight_function`, forward override, bias, non-resident weight, compile, capture or autocast falls back before work is issued.
  - ModeExplorer's hooks on `attn.wo` force the fallback during its active window. Its `attn.gate` output hook is unaffected.
- **Contracts.** Spectrum `dce202d` hashes `_forward_native`, `_prepare_gate`, `_gate_result`, `_report_gate`, `gated_int8_input` and `_resident_int8_modules`. Against `5350a79` it reports 49 contracts matching. Its tests give 175 passed for every combination of `COMFY_KREA2_SHARED_INT8` ∈ {0,1} and `COMFY_KREA2_GATED_INT8` ∈ {unset,1} [T].
- **Tests run here** [T]: ComfyUI `test_krea2_shared.py` 4 passed, 1 CUDA skip; Kitchen gated/shared tests 2 passed, 10 CUDA skips.

### Not established

- The exact-equality CUDA test (`tests/test_gated_convrot.py`) has never been executed. It covers every 16-bit input pattern, codes, scales, the downstream GEMM and a cross-stream LUT. Until it passes on SM120, bit equivalence is a source argument only.
- **Peak memory.**
  - The fused SwiGLU path keeps `gate`, `up` and the INT8 codes live together.
  - At 74,289 × 16,384 that is 2 × 2.43 GB + 1.22 GB = 6.09 GB, against the unfused transient peak of 4.87 GB (`gate` + `up`). That is +1.22 GB per MLP at the final stage [S].
  - Whether this raises the process peak depends on what else is live, so measure it.
- **Observability:** once-per-route log lines only; no per-route execution or fallback counters.

### Expected effect [P]

| Item | Trace |
|---|---:|
| Elementwise in `Krea2/mlp_gate_up` (planner / intermediate / final) | 0.368 / 0.323 / 0.483 s = 1.174 s |
| Elementwise in `Krea2/attention_out` | 0.117 / 0.119 / 0.186 s = 0.422 s |
| `down` quantizer | 0.170 / 0.142 / 0.228 s |
| `wo` quantizer | 0.061 / 0.043 / 0.067 s |

- The gated quantizer reads two 16-bit operands instead of one.
- At the measured ≈1.0 TB/s effective rate of the existing quantizer (final `down`: 3.6 GB in 3.6 ms per call), that adds roughly 0.35 s (SwiGLU) and 0.17 s (gate).
- Expected net: about 0.8–1.1 s of GPU time. Unmeasured.

## 3. Planner forward discrepancy: resolved

[P] All 720 `Krea2/qkv_gate` ranges lie inside `SLRD/*/model_prediction`, at 36 per pass (28 blocks plus 8 other attention modules).

| | Passes |
|---|---|
| First two planner predictions | 2 each |
| Other ten planner predictions | 1 each |
| Intermediate and final predictions | 1 each |

- Both passes have identical GEMM row counts (8049), and every SLRD range doubles exactly.
- `model_prediction` wraps `CFGGuider.predict_noise`, and the node rejects `cfg ≠ 1` under NAG/ASAG, so a separate unconditional batch is ruled out.
- The source [S] is ModeExplorer's reference shadow forward (`mode_explorer/runtime.py` `shadow_forward`).
  - With the defaults `reference_budget=2` and `reference_trajectories=1`, it runs one extra positive-only native forward at each of the first two actual evaluations.
  - It uses the same context row and passes through the ASAG attention override.
- The planner therefore performs 14 native forwards per generation (12 requests + 2 reference forwards). Per-forward estimates must use 14.
- #27's summarizer now counts `Krea2/native_forward` markers per prediction, which shows this directly in a new capture.

## 4. Spark host dependencies

[P] Over the 125 Spark calls:

| Range | GPU span | GPU idle within span |
|---|---:|---:|
| `CK/Sol/key_order` (whole preparation) | 1.024 s | 0.372 s |
| `CK/Sol/group_rows` | 0.490 s | 0.214 s |
| `CK/Sol/split_eigh` (2 host decisions per call) | 0.045 s | 0.034 s |
| `CK/Sol/basis_check` (1 host decision per call) | 0.032 s | 0.019 s |

- The 18.33 s host-inclusive `basis_check` time is the host waiting for already-queued work; the GPU stays busy.
- Removing every host decision can recover at most ≈0.05 s.
- The larger idle share is launch-bound grouping (≈30k small kernels): ≤0.37 s for full consolidation or capture.
- #408's change returns a per-head validity mask, but `_valid` still reduces it to one host boolean, so no dependency is removed [S].
- Asynchronous basis validation is not worth its reliability risk. Kernel consolidation in grouping is the only Spark-side item with a measurable bound.

## 5. RMSNorm / modulation preparation (not implemented)

- The trace attributes 0.934 s of normalization and 2.774 s of elementwise work to root scope, plus 1.559 s to `qk_norm` [P].
- The binding constraint for an exact fused preparation is the FP32 reduction: bit-identical output requires PyTorch's `rms_norm` reduction order, not just the elementwise rounding sequence (FP32 square-sum → rsqrt → FP32 affine → FP16 round → FP16 `(1+scale)` multiply → FP16 shift add, with split ranges for reference tokens). A different order is a small but real numerical change that needs explicit qualification.
- GQA expansion (`repeat_interleave` of K and V from 12 to 48 heads) exists because the ASAG partition kernels require expanded heads. A GQA-aware image-key kernel would remove two full K/V materializations per block. That is a cross-subsystem opportunity inside `rope_and_gqa` (0.639 s) [P].

## 6. Ranked next steps

1. On the RTX PRO 6000, before any timing: `tests/test_gated_convrot.py`, `tests/test_shared_convrot.py` and `tests/test_int8.py -k explicit_int8_config` from the installed #410 build. Exact equality is the gate.
2. A matched generation with `COMFY_KREA2_GATED_INT8=1`:
   - Planner forwards: 14 (with ModeExplorer reference forwards).
   - Compare stage times, peak allocated/reserved and the output image against the 33.4 s control.
   - Expected ≤ ≈1 s.
3. Exact RMS preparation (largest remaining native item, ≈1–2 s bound), conditional on reproducing PyTorch's reduction or on accepting a qualified numerical change.
4. GQA-aware image-key partition kernels.
5. Spark grouping launch consolidation (≤0.37 s).
