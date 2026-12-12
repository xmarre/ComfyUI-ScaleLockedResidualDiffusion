# Quantized partitioned attention for Krea 2 ASAG (2026-12-06)

Status: implemented as the opt-in execution `partitioned_int8`, based on a
Comfy Kitchen change that adds `int8_attention(..., return_lse=True)`.
Structural, CPU and compile-level evidence only; GPU numerics, speed and
image quality are not yet verified (see [Validation path](#validation-path)).

## Question

ASAG's competition-only operator

```
C = strength * (p - q) * ((T + R) / 2 - I)
```

needs the positive and reference text outputs (`T`, `R`), the image-key
output `I` and the exact text masses `p`, `q` from log-sum-exp (LSE)
statistics. `partitioned` execution obtains them through PyTorch's fused
LSE kernels, not through the Comfy Kitchen INT8 kernel that the native INT8
route uses. At refinement resolutions the image attention dominates the cost.
The question is whether that work can run on Comfy Kitchen's INT8 attention
without weakening the operator:
- no uniform odds amplification, estimated masses or cached references;
- the reference text stream keeps evolving through every block.

## Cost of the partitioned path

Krea 2 (`comfy/ldm/krea2/model.py`):
- 28 single-stream blocks;
- 48 query heads and 12 KV heads, expanded per head before dispatch;
- head size 128;
- patch size 2 on an 8x VAE latent.

The three image-token counts used in this study are 11,616, 30,960 and
82,134.

For each guided block, `_asag_partitioned` computes these attentions (`N_i`
image tokens, `N_t` positive text tokens, `N_r` per reference):

| Attention | Queries x keys | Growth |
|---|---|---|
| image-key partition `I`, `lse_I` | `N_i x N_i` | quadratic |
| positive text partition `T`, `lse_T` | `N_i x N_t` | linear in `N_i` |
| reference text partition `R`, `lse_R` (each used reference) | `N_i x N_r` | linear |
| reference text rows (each stream) | `N_r x (N_r + N_i)` | linear |
| positive text rows | `N_t x (N_t + N_i)` (block route, or partitions on square-only routes) | linear |
| combination, masses, correction | elementwise FP32 chunks over `N_i x heads x 128` | linear |

Only the image-key partition is quadratic. Relative to it, each text
partition costs `N_t / N_i` (or `N_r / N_i`). For a 512-token prompt that is
4.4% at 11,616 image tokens and 0.6% at 82,134.

The native INT8 route computes one `(N_t + N_i)^2` joint attention per block.
So a guided block whose image-key partition uses the same INT8 kernel does
the native block's quadratic work, plus linear terms. With `partitioned`,
that partition instead runs on PyTorch flash or memory-efficient attention in
FP16/BF16.

## Comfy Kitchen INT8 attention and its dormant LSE

Source: Comfy Kitchen upstream main `ac05dfe`, files
`comfy_kitchen/sage_attention.py` and `backends/cuda/sage_attention/*`.

- **Status.** `qk_int_sv_i8_attn_body` has a `return_lse` template parameter
  and an LSE epilogue, but no launcher instantiated it. Issue #177 asks for LSE
  exposure; it was open, and no open pull request added it.
- **Domain.** The online softmax works in base 2:
  - `sm_scale` is multiplied by `log2(e)`, then by the per-thread Q/K
    dequantization scales.
  - `m` is the running maximum minus `S_U8_OFFSET = log2(255)`, so that
    `exp2(s - m)` fills the unsigned 8-bit probability range.
  - After `normalize_d`, `d` is the row denominator that normalized `O`.
  - The epilogue's `log2(d) + m` is therefore the base-2 LSE of the logits the
    kernel evaluated: `O * exp2(lse2 - m)` is the unnormalized `P @ V`.
- **Denominator rounding.**
  - The fused paths sum the same rounded u8 probabilities that P·V uses.
  - The unfused FP32 path sums unrounded probabilities. That path covers
    custom masks, and keys of length up to 512 on Blackwell where the
    launcher disables fusion.
  - In both cases `d` is the denominator actually applied to `O`, so LSE
    recombination reproduces `sum N_j / sum D_j` of the kernel's own
    numerators and denominators.
- **Key stabilization.**
  - `detect_k_anchor` may choose an absolute key index per (batch, KV head),
    or -1 for none. `process_k` subtracts that key, loaded at input precision
    and converted to FP32, from every key before rotation and quantization.
  - The shift is softmax-invariant, but it changes every logit of a query row
    by `-scale * <q, k_anchor>`. The raw kernel LSE therefore lacks that term.
    The probe with a large common key component shows the error is tens of
    nats.
  - SageAttention's `return_lse` corrects its `smooth_k` mean subtraction in
    the same way: it adds `q . k_mean` and converts from base 2.
- **Indexing.** The epilogue indexed the LSE with 32-bit products.

## Comfy Kitchen change (option A)

Of the options considered, this extends the existing kernel:
- A. Optional LSE output from the existing kernel (chosen).
- B. Reuse of prepared operands across partitions. This is not applicable:
  each partition has different keys, and the image partition is evaluated
  once per block.
- C. A fused multi-partition kernel. This is not justified: text partitions
  are linear and stay exact by design (below).
- D. Exact runtime optimizations. These are covered: one image-key call per
  block, and combination in bounded FP32 chunks.

Changes, on top of upstream `ac05dfe`:

- The launcher takes an optional `float *lse`. The LSE epilogue is
  instantiated only for unmasked kernels, and a mask with an LSE buffer is
  rejected.
- The kernel's LSE index is 64-bit.
- `sage_sdpa` takes an optional trailing `lse` argument (contiguous FP32
  `[B, H_q, Lq]`, validated).
- In Python, `int8_attention(..., return_lse=True)` returns `(output, lse)`
  through a new `comfy_kitchen::int8_attention_lse` custom op with a fake
  implementation.
  - The LSE is converted to natural log, and `scale * <q, k_anchor>` is added
    back in FP32 from the original Q and anchor key. The quantizer already
    records the anchor indices, so no host synchronization is needed.
  - This is the convention of `Int8DecodeCache.attend`: natural-log FP32
    `[B, H, S]`.
- Masks, HIP and the prequantized API do not offer LSE.
- `return_lse` supports the scale range `[1e-12, 1e38]`. In the unmasked kernels,
  padded keys of the last key tile receive a finite constant (`-1e30`) before
  the scores are multiplied by the softmax scale. At scale 0 that product is
  0, so padded keys get the weight of valid keys. For 1,025 keys the source
  arithmetic predicts 1,152 effective keys and an LSE error of 0.117 nats
  (`log 1152 - log 1025`); this was not reproduced on a GPU. Negative scales
  also take the running maximum of the raw integer scores before scaling,
  which selects the minimum. The output path without LSE inherits both
  behaviors; the change leaves it untouched. Q/K quantization scales are at
  least `1e-7`, so ordinary positive scales keep the masked logits far below
  every valid one. Tiny positive scales can defeat that sentinel too: the
  lower API bound makes the worst-case masked score at most about -14426
  in the base-two domain. The upper bound avoids overflow from converting
  the scale to base two in FP32. These bounds are not a guarantee against
  overflow from arbitrary activations. The public wrapper, custom op and
  native binding reject out-of-range scales without changing non-LSE calls.

Compile evidence (CUDA 13.5 `nvcc`, `-gencode sm_120`, `ptxas -v`, the
attention launcher of base and branch):
- All 76 pre-existing kernel instantiations keep identical register counts
  and spill/stack sizes.
- 36 LSE instantiations are added.
- The head-size-128 LSE kernels have no spills and use 199–255 registers,
  versus 232–254 for their non-LSE twins.
- The head-size-256 LSE kernels have the same or fewer spills than their
  twins.
- The nanobind binding type-checks against the base and branch sources.

## ASAG integration: `partitioned_int8`

Only the image-key partition uses the quantized kernel. The text-key
partitions, reference text rows and square-route positive text rows stay on
the exact kernel.

Why this split is sufficient and safe:
- The masses are `p = sigmoid(lse_T - lse_I + g)` and
  `q = sigmoid(lse_R - lse_I + g)`. An error `e` in `lse_I` is shared by both.
- `p' - q' = integral_b^a sigmoid'(x - e) dx`, and `|d/dx log sigmoid'(x)| =
  |1 - 2 sigmoid(x)| < 1`. Hence `(p' - q') / (p - q)`, `p'/p` and `q'/q` all
  lie in `[exp(-|e|), exp(|e|)]`.
- `sign(p - q) = sign(lse_T - lse_R)` is independent of `lse_I`. Quantized
  image partitions cannot flip the competition *coefficient*, even when `p` is
  close to `q`, and its relative error is at most `exp(|e|) - 1`.
- Quantized text partitions would have independent errors in `lse_T` and
  `lse_R`. Near `p = q` those errors could reverse the coefficient, so text
  partitions stay exact.

Limits of this argument:
- **FP32 arithmetic.** The bound holds in real arithmetic. Subtracting two
  FP32 sigmoids does not keep it: with `lse_T = 0`, `lse_R = -1e-6` and an
  image-LSE error of 0.05, the computed `p - q` changed from `2.384e-7` to
  `2.682e-7` (+12.5%, against a bound of 5.13%). The absolute change is
  negligible, but the relative guarantee did not apply to the production
  computation. `text_mass_difference` now computes
  `sign(delta) (1 - exp(-|delta|)) sigmoid(max(a, b)) sigmoid(-min(a, b))`
  with `delta = lse_T - lse_R`. Every factor has a few FP32 units of relative
  error, and the bound holds in FP32 up to that slack. All executions use it.
  In the example the two values are `2.49999999e-7` and `2.49843850e-7`, against
  exact values of `2.50000000e-7` and `2.49843812e-7`.
- **Coefficient, not term.** The competition term is `C = s U` with
  `s = p - q` and `U = (T + R)/2 - I`. The output `I` carries the INT8
  attention error `dI`, so `C' - C = (s' - s) U - s' dI`. The argument bounds
  the first part only. Where `U` is small, the second part can change the
  term's direction. The output `I` also enters `B = I + p(T - I)`, as on the
  native INT8 route.
- **Trajectories.** These are per-block statements for fixed inputs. Later
  blocks and denoising steps see already-modified hidden states, so nothing
  here makes `partitioned_int8` trajectories equivalent to `partitioned` ones.

Qualification uses a separate contract (`krea2_guidance_ops._self_check_int8`)
against FP64. The exact-kernel tolerances are unchanged.
- Probes:
  - a short strided key partition;
  - long keys with unequal query length;
  - a large common key component, which triggers the anchor.
- Bounds: LSE error at most 0.05 nats and output relative RMS error at most
  0.03. The second bound is the one Comfy Kitchen's own tests apply against
  SDPA.
- Two near-equal halves of a key set must recombine to FP64 joint attention
  within the same bounds, with a partition mass error of at most 0.02.
- **Deployed hybrid** (`_check_hybrid_competition`). A quantized image-key
  partition (256 queries, 700 keys) is combined with exact text partitions
  (48 keys each) produced by the selected fused text kernel. The FP32
  correction runs on the input device, including CUDA at first use.
  - References: one perturbs the text keys by `1e-3` (text-LSE differences
    between about `2e-7` and `1e-3`, so `p ~ q`), and one is independent.
  - Oracle: independent FP64 sigmoid subtraction and vector arithmetic, with
    the observed text partitions and FP64 image partition. This isolates the
    quantized partition and FP32 correction arithmetic, not text-LSE errors.
    The hybrid image partition itself must also meet the 0.05 LSE and 0.03
    output-error bounds.
  - The coefficient must stay within `exp(e)` of the oracle, where `e` is the
    measured image-LSE error, with a `1e-4` relative slack.
  - The competition term must have relative RMS error at most 0.06 and a
    per-row cosine of at least 0.99. Text values share an offset, so `U` has
    about 9 times the RMS of `I`. With output error 0.03 and coefficient error
    `exp(0.05) - 1 = 0.051`, roughly 0.055 is expected in the worst case.
  - The last two bounds are a contract on this probe, not a guarantee where
    `U` is small.
  - With the INT8-like CPU emulation, the term's relative RMS error is
    0.005–0.0055. A CPU test confirms that subtracting rounded sigmoids fails
    the coefficient check, and that an image output error confined to this
    probe fails it.
- Capability detection: Comfy Kitchen must import, `int8_attention` must have
  a `return_lse` parameter, `int8_attention_is_available` must hold, the
  device must be CUDA, and the dtype FP16 or BF16.
- Any failure stops the first guided evaluation with the reasons. There is no
  fallback to `partitioned` or `backend`.

Unchanged behavior:
- `partitioned`, `auto`, `backend`, `backend_key_bias`, the presets, the stage
  scopes and saved workflows keep their behavior. `auto` never selects
  `partitioned_int8`.
- Sol-Krea2 rejects `partitioned_int8` like `partitioned`.

Legacy NAG keeps its implementation. On the Comfy Kitchen INT8 route its
contexts already run on the INT8 kernel, and sharing `I` between its contexts
would change its bitwise parity. The ASAG `advanced` preset with
`partitioned_int8` is the shared-partition alternative.

## Separate correctness claims

| Claim | Evidence |
|---|---|
| Exact partition algebra (LSE recombination, masses) | Existing exact tests (unchanged). Identity `O * exp(L) = numerator` from the kernel source. FP32 relative accuracy of `text_mass_difference` (CPU tests). |
| Agreement with a dense reference on the same operands | Comfy Kitchen CUDA tests compare LSE, merged partitions and masses against an FP64 reference on the same inputs (not yet run on GPU). |
| Error relative to full precision | Comfy Kitchen CUDA tests (bounds above, not yet run). ASAG runtime qualification runs on the GPU at first use, including the deployed-hybrid probe. |
| Agreement with the existing partitioned path | Native smoke: an exact stand-in for the INT8 kernel reproduces `partitioned` bitwise. An INT8-like CPU emulation deviates by at most 0.19% of the output scale. |
| Empirical image behavior | Not verified. |

## Validation path

On a CUDA GPU, with the Comfy Kitchen branch built from source:

1. `pytest tests/test_int8_attention.py -k lse` in Comfy Kitchen. This covers
   FP16/BF16/FP32 inputs and head sizes 64, 80, 128 and 256. It also covers
   tile-boundary key lengths 1–4097, scales 0.01 and 0.125 (non-positive
   scales are rejected), the anchor case, partition merging with 48 heads,
   the small-query-tile shape, `torch.compile` and CUDA graphs. The
   hybrid-probe and coefficient checks in ASAG run at first use.
2. Run ASAG with `execution = partitioned_int8`. The log must report the
   qualified kernel (`comfy_kitchen_int8_lse`) and `quantized_partition_calls`
   equal to the guided blocks of each pass.
3. Compare `partitioned_int8` against `partitioned` on fixed seeds at
   planner, intermediate and final resolutions. Check:
   - wall time and peak memory;
   - the output difference relative to the ASAG effect;
   - image quality.

## Follow-up qualification boundary

The upstream implementation is tracked in [Comfy Kitchen #390](https://github.com/Comfy-Org/comfy-kitchen/pull/390). The hybrid qualification now exercises the selected text kernel and the actual device correction arithmetic, compares against an independent oracle, and rejects shape-specific excessive image LSE/output errors. Cosine is computed with explicit normalization of nonzero FP64 rows, so a fixed epsilon does not distort the near-equal-mass rows. The CPU fixture tests are not CUDA qualification. Legacy NAG remains unchanged for parity; the explicit ASAG partitioned INT8 path is the opt-in shared-partition alternative. No GPU speed, memory or image-quality claim is established.
