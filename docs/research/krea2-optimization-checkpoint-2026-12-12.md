# Krea 2 execution research checkpoint — 2026-12-12

## Reproducible source baseline

All PR heads below were checkpointed on branches named `checkpoint/krea-stack-20261212-pr<PR>-<7-character SHA>` in their owning repositories (upstream PRs in xmarre's forks).

| Repository | PR | Source head |
|---|---:|---|
| xmarre/comfy-kitchen | 408 | 379cd1574340cb8a5325d5e16a11ed435b94a5cf |
| xmarre/comfy-kitchen | 410 | abaff2808f46740cb6bb9ce2b0eedc9f13b23119 |
| xmarre/ComfyUI | 18371 | 5350a79cc8dfdbd263eac6d8f5d617e94c762c6c |
| ScaleLockedResidualDiffusion | 23 | fa34b5a512bbbb7d623659177b497fa75abef78e |
| ScaleLockedResidualDiffusion | 24 | 9fb57bb475ec9b556d7630f449508c8d9a707f32 |
| ScaleLockedResidualDiffusion | 25 | dc9056fb631f81e474118ab0905e39fe7330be6d |
| ScaleLockedResidualDiffusion | 26 | 97d439ac476fcef578e55f851dc2415fa31bb390 |
| ScaleLockedResidualDiffusion | 27 | b83b00af7830e9337176f3c83171f2b9ba59367e |
| Spectrum-Krea2 | 6 | d2a16c717dae594f9ba79ed78a629308b5357e4f |
| Spectrum-Krea2 | 7 | dce202daf9ed0f3621b5f778d353f41c6364d0cd |
| ModeExplorer | 2 | 19573495e344a018dda891fa07eecd04a4d5d5da |

Kitchen PRs share base e259c3de3850a7997e04a3dd3bb91798de06dbfe; their composition in both orders was previously reviewed. ComfyUI PR 18371 has base 5be6a557ff5171ae6a289b4e00c1794ee0c532c3 at checkpoint time. All three are single-commit upstream overlays; leave them independent and recheck when upstream moves. The custom-node stacks are cumulative (#23→#24→#25→#26→#27; Spectrum #6→#7). Do not apply merged custom-node overlays on top of released main.

## Evidence and known limits

Hardware: RTX PRO 6000 Blackwell SM120 (188 SMs, 96 GB); FP16 ConvRot INT8 Krea 2, native ComfyUI, DoRA, CUDA 13.0/PyTorch 2.10.0+cu130. Use the existing normal Patcher startup profile; do not reconstruct it or introduce an Nsight wrapper for regular generation.

Historical 12/4/2 sampling: 54.03 s original, 39.92 s after batched Spark and bound ASAG fusion, 36.987 s after full ASAG fusion, 33.810 s after shared ConvRot. These are historical observations, not controlled cumulative ablations. The explicit FP16 CUTLASS sweep qualified 168/168 combinations numerically but synthetic savings (~2.48 s) failed to materialize in the warm production comparison (33.546 s vs 33.492/33.362 s, with unmatched guidance). The experimental dispatch selector was removed; the explicit configuration test interface remains. Do not repeat this sweep without new evidence.

Current observed workload: 1152×1728 → 2016×3040 → 3552×5328 (18.925 MP), Euler 8/4/2, planner 5.722 s, intermediate 8.736 s, final 14.828 s, sampling 29.286 s, total 33.94 s. Full ASAG fusion spans 224/112/56; token execution partitions 224/112/56; Spark 0/75/50 with zero basis fallbacks; dense INT8 partitions 224/37/6. Equal active gains collapse to one effective partition; neutral gain 1 does not consume a dedicated partition. This log does not prove gated ConvRot dispatch or actual shadow-forward count. The planner schedule differs from the original baseline. Keep raw logs and prompt data local.

Historical trace assets: `round3-20261211-153318.nsys-rep`, SQLite export, `round3-summary.json`, `round3-gemm-sweep.jsonl`, launch.log in local krea2-profiling directory. Summarizer: tools/summarize_krea2_trace.py in Scale-Locked. Exclusive GPU time 33.813 s: projections 19.066, image attention 6.390, root 3.749, QK norm/RoPE/GQA 2.199, other ASAG 1.356, Spark grouping .652, fused ASAG .401. Dominant INT8 GEMMs 16.385 s; SM80-style MMA on SM120 (not SM100 UMMA). Trace planner had 14 native forwards for 12 sampler requests: the two initial ModeExplorer shadow forwards. Do not equate root requests with actual forwards. Earlier Claude research repository was unavailable at checkpoint; no independent copy of its raw report is included.

Round 4 gated SwiGLU/sigmoid ConvRot paths are opt-in through COMFY_KREA2_GATED_INT8=1 (or individual transform name). Same native activation rounding via LUT, exact multiply rounding and existing quantizer; source reviewed and SM120/SM120a translation units compiled, but CUDA exactness/peak memory/matched image quality and timings are not established in available evidence. ModeExplorer hooks on wo correctly fall back. Estimated savings .8–1.1 s on historical profile; local MLP live allocation increases about 1.22 GB. Verify installed bindings, run tests/test_gated_convrot.py, tests/test_shared_convrot.py and tests/test_int8.py -k explicit_int8_config on actual GPU before claiming qualification. Keep opt-in and existing fallback. Qualified startup switches in this stack: CK_SPARK_EIGH=batched, SLRD_ASAG_FUSION=full, COMFY_KREA2_SHARED_INT8=1. Removed CK_INT8_KREA2_AB must not be reintroduced.

## Resume queue (not scheduled work)

1. **ModeExplorer early-reference truncation and scheduling.** Structural modes force first_only, regardless of displayed feature_application. Reference budget counts total forwards; trajectories counts per evaluation. Budget 3 / trajectories 1 can waste two full shadow forwards; 3/3 concentrates references in the applied proposal. User observed better sharpness/realism and less warm cast with collective repel (uncontrolled). Current caps 4/3 are implementation limits, not demonstrated mathematical limits. Consider 8/8 then 16/16, preserving reference state memory guard (64 MiB), deterministic seed/bank semantics, cohort objective and capture ownership. Stop unused references for first-only production paths, preserving research/sham diagnostics and continuation. For B0, a native truncated shadow path could stop after the actual capture boundary if no reference velocity, continuation, downstream hook or diagnostic is needed. Audit model wrappers, ASAG/Spectrum state, cleanup, weight patches, output contracts; no exception-based escape unless proven safe. Compare exact captured features and complete live outputs on matched seeds. This can improve quality-per-compute; savings depend on reference count, not the native high-res bottleneck. Deferred at user's request.
2. **Generalize ASAG full fusion to >2 effective gain partitions / chunked execution.** Three gains lost full fusion in a historical 8/4/2 workload and incurred extra query spans under 2048 MiB chunk budget; ~3.4 s observed difference vs one/two equal-gain regimes. Not a matched speed estimate. Keep distinct gains exact, negative/overlap/log-space semantics, mass policy, chunk memory bound and fallback. Existing one-partition path already optimized; no claim of benefit there.
3. **Native GQA-aware partitioned ASAG/Spark/dense INT8.** Inspect materialized 12→48 K/V expansion, per-head quantization and grouped Spark ordering. Avoid duplicating K/V storage/work while keeping query-head outputs, LSE and patch boundaries. Final-stage theoretical FP16 combined K/V reduction ~1.3 GiB if fully materialized. Measure actual memory and route-specific errors, not just allocation estimates.
4. **Learned RMSNorm + modulation + ConvRot preparation.** Historical root includes .934 s normalization and 2.774 s elementwise (not all attributable); preserve native FP32 learned affine, RMS reduction/epsilon, dtype casts, separate rounding, timestep-zero splits and shared input. Investigate efficient generic transform boundary. Exactness may require reproducing PyTorch reduction order; otherwise explicit numerical/quality qualification.
5. **QK learned normalization and RoPE/GQA; residual/gating epilogues.** Historical QK norm/RoPE 2.199 s combined; preserve pre-RoPE attention hook, rounding, ownership, strides, reference splits. Avoid claiming all measured work eliminable. Reuse existing Kitchen primitives where compatible.
6. **Dense Spark exceptions 0/1/27.** Historical final six dense calls ~1.698 s; theoretical ~1.46 s saving if average Spark cost applied, not same-block evidence. Keep current exceptions until matched attention error and visual quality justify relaxing them. No silent approximation.
7. **Spark grouping and host decisions.** Review measured .372 s GPU idle inside key ordering; .019 s basis check + .034 s split host decisions. Per-head validity mask refactor does not remove synchronization. Do not treat 18.33 s inclusive host wait as removable. Defer unless graph capture or new dependency evidence changes the value.
8. **Dominant GEMM / model-level speed.** Existing CUTLASS 0/13 are competitive in production; high register count is not proof of throughput limitation. Further large gains require new kernel mainloops, precision/weight/model changes, forecasting/step reduction or cheaper model evaluations, with separate quality qualification. Avoid re-running failed configuration sweep.

## Future qualification protocol

Verify current refs and checkpoint before changes. Reuse existing profile; request another capture only for a specific unresolved attribution. Preserve canonical Patcher startup/normal caching and model residency, verify actual process termination on restart and installed code/flags/bindings. Use matched expanded prompt, seed, model, stage geometry, solver, step count, semantic settings, ModeExplorer cohort and output. Warm up and avoid background registry fetching. Report actual routes, native vs shadow forwards, aggregate counters, peak memory, sampling and total time, image/latent quality. Do not infer bitwise or perceptual equivalence from CPU tests or compiled CUDA alone. No additional optimization is enabled or scheduled by this document.
