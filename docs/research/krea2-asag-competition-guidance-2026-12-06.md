# ASAG research checkpoint — competition-only guidance (2026-12-06)

**Implementation:** [`a98b6e1ad03e6ac12b5dad18616ad6cf93036045`](https://github.com/xmarre/ComfyUI-ScaleLockedResidualDiffusion/commit/a98b6e1ad03e6ac12b5dad18616ad6cf93036045), PR #26, stacked on #25. See also the [ASAG operator and usage documentation](../krea2-asag.md). This is a research record, not a release claim or a recommendation to change defaults. The qualitative results below are operator-reported observations from actual Krea 2 inference; no blinded dataset, complete output archive, or aggregate success rates are available in this record.

## 1. Research motivation and operator lineage

The original problem is that Krea 2 Turbo can repeatedly generate similar prompt-associated compositions, lighting/color treatments, expressions and visual details across seeds, and can underrepresent uncommon requested attributes. Zero-conditioned NAG empirically helped certain uncommon positive concepts at CFG 1. The goal is to preserve that useful conditioning control while avoiding amplification of unwanted correlated features and retaining the native model's visual capabilities.

Legacy NAG contrasts positive image-row attention with a zero-conditioned reference sharing the same current image state, and bounds the extrapolated output. ASAG generalizes the reference and separates several mechanisms: correction-only bounds, image-only references, text-key odds amplification, one-sided parallel/orthogonal projection, matched-prompt counterfactuals, and exact content/competition decomposition. These mechanisms should be distinguished experimentally; they are not interchangeable. The zero reference is zero at the input conditioning, not necessarily zero in projected features or later transformer blocks. It retains the positive prompt's token count and evolves through the network, reading the shared image state. It is neither an encoded empty prompt nor a removal of all text keys.

Source: [ASAG operator documentation](https://github.com/xmarre/ComfyUI-ScaleLockedResidualDiffusion/blob/a98b6e1/docs/krea2-asag.md), [decomposition implementation](https://github.com/xmarre/ComfyUI-ScaleLockedResidualDiffusion/blob/a98b6e1/krea2_guidance_ops.py#L609-L637), [partitioned runtime](https://github.com/xmarre/ComfyUI-ScaleLockedResidualDiffusion/blob/a98b6e1/krea2_nag.py#L1589-L1701).

## 2. Empirical findings to date

Experiments use planner-only intervention in Scale-Locked Krea 2 at CFG 1, with a constant sigma window [0.5, 1], followed by native img2img refinement. Earlier logged configuration: 10 ER-SDE planner evaluations, 28 blocks, 8 guided evaluations / 224 guided block calls, 1408x2112 planner, followed by 4 and 2 refinement steps. This establishes the earlier run configuration, not an assertion that every subsequent trial has a complete identical recorded manifest.

| Operator / setting | Reported qualitative outcome |
|---|---|
| Zero-conditioned legacy NAG | Earlier practical improvement in adherence to uncommon positive attributes. |
| Direct semantic (image-only) | Also produced preferred results; not equivalent to zero conditioning. |
| Projected semantic, strength 1.0, expansive retention 0.5 | One of the initial favorites. |
| Bounded zero-conditioned ASAG, content=1, competition=1, strength 1.25, neutral retentions | Good result, but a subsequent anatomy defect was corrected by competition-only. |
| Content-only, content=1, competition=0 | Weaker adherence to the tested uncommon morphology than competition-only. |
| Odds amplification, strength=0, gain=1.5, backend_key_bias | Substantial deterioration in adherence to the tested uncommon morphology. |
| Competition-only, content=0, competition=1 | Leading operator in the tested cases: more natural lighting and skin rendering, less incidental clutter, alternative compositions/body proportions/expressions while retaining requested morphology, and a reported anatomy correction. |
| Competition-only strengths 1.25 → 1.50 → 1.75 | Noticeable progressive subjective improvements on an initial prompt/seed trajectory; 1.75 yielded a particularly natural lighting treatment. |
| Competition-only strength 2.0 | On the initial comparison, reverted toward unwanted yellow grading and noticeably changed body type. |
| Subsequent prompt testing | Strengths above 1.4 can cause anatomy and composition defects on certain prompts. This supersedes any recommendation of 1.75 as a general production default. Strengths at and below 1.4 are the current investigation region, not a validated universal safe range. |

**Planner preview observation:** illumination and color treatment visibly change between successive planner previews, including late planner steps. This observation concerns the planner only, not intermediate/final high-resolution refinement. It motivates studying the trajectory dependence of appearance; it does not demonstrate a discrete internal lighting selector, nor prove oscillation of an underlying lighting latent. Preview decoding, denoised-image estimation and ER-SDE stochasticity are confounders.

**Preset confounder already identified:** an initial apparent equality of content-only and competition-only was caused by using `projected_semantic`, which forces both decomposition weights to 1. Earlier paired logs had identical effective settings and aggregate diagnostics (baseline RMS 4.485, raw contrast RMS 1.574, pooled correction RMS 1.555, clip fraction 2.69e-6, mean bound factor 1), with no decomposition metrics. Those logs are evidence of the preset override, NOT evidence about the winning competition-only operator or its clipping behavior. Use `advanced` for independent controls.

## 3. Exact mechanics

At one fixed image query and attention head, let:

- I = image-key-only attention output; T = positive-text-key-only output; R = reference-text-key-only output.
- p, q = respective joint text softmax masses, with the same image-key partition.
- A+ = I + p(T-I); Ar = I + q(R-I).

The exact symmetric decomposition is:

```
m = (p+q)/2
U = (T+R)/2 - I
D = T-R
content     = m D
competition = (p-q) U
A+ - Ar    = content + competition
```

With gain 1, no concept term, neutral projection, strength lambda, content weight c, competition weight k, and unit schedule/block/stage weight, the pre-bound result is:

```
A' = A+ + lambda [c m D + k (p-q) U]
   = I + [p + lambda k(p-q)] U
       + [p/2 + lambda c(p+q)/2] D
```

For competition-only (c=0, k=1), the extra correction is exclusively lambda(p-q)U. The native coefficient p/2 of D remains unchanged in this algebraic representation at this fixed attention call. Content-only instead adds to the D coefficient. Full contrast adds both. All are residual interventions on A+; disabling content does NOT remove native positive semantics or the text stream.

For correction_l1 with limit rho, actual applied correction is multiplied by b = min(1, rho*||A+||_1/||C||_1) per image token across concatenated heads (zero correction is identity). Thus lambda is not necessarily proportional to the applied displacement when clipping occurs. Neutral projection is exact identity; nonneutral projection can mix directions relative to this decomposition. U and D are not generally orthogonal, are not a learned semantic/aesthetic basis, and change with the image and text states throughout the trajectory. The fixed-call coefficient identity does not imply preservation of the unmodified model's D trajectory, nor zero geometric projection of the competition correction onto D.

The mass difference is signed and reference-dependent:

```
p = sigmoid(log Z_T - log Z_I)
q = sigmoid(log Z_R - log Z_I)
p-q ≈ q(1-q) (log Z_T - log Z_R)  [small log-partition difference]
```

This gates the correction by sensitivity to replacing the conditioning, with the local derivative largest around balanced modality mass. If p=q, competition correction vanishes even if T and R differ; if p<q its sign reverses. It is not guaranteed to increase text mass, and adding the competition vector is not literally changing the softmax probabilities in the original attention call.

Uniform odds amplification instead uses p' = gp/(1-p+gp), i.e. log(g) added to text-key logits. It increases text mass for every nondegenerate query at g>1 and amplifies the complete T-I contribution; it lacks the signed p-q gating. Its failure in the reported trial is consistent with the distinction, but different execution routes and correction magnitudes prevent causal isolation from that comparison alone.

## 4. Mechanistic hypotheses and boundaries of evidence

**A. Avoiding excessive differential feature reinforcement.** The T-R direction may bundle explicit prompt requirements with correlated visual associations learned from training or alignment. Avoiding extra extrapolation of that vector may preserve spatial/anatomical relationships and avoid amplifying stereotypical lighting, clutter, texture and composition. Competition guidance retains native positive conditioning and adds a different, reference-sensitive image/text interaction. This is consistent with the observations and the exact fixed-call algebra; the semantic association interpretation remains a hypothesis.

**B. Aesthetic/compositional attractors.** Repeated state-dependent corrections can move a denoising trajectory away from a frequently selected visual mode toward alternative accessible renderings. The nonmonotonic response at higher strengths and visible planner preview changes are compatible with this hypothesis. They are also compatible with ordinary nonlinear sampling sensitivity and changes in correction direction/magnitude. No discrete aesthetic basins have been identified or measured. Prompt- and seed-dependent anatomy failures above 1.4 argue against a monotonic benefit.

**C. Accessing underlying model capabilities ('uncooked' hypothesis).** Alignment and distillation can alter which modes are readily reached without necessarily erasing all alternative features. The observations motivate studying whether competition-only guidance accesses less stereotyped representations within the existing weights. They do not establish reversal of distillation, recovery of the original teacher distribution, or isolation of specific aesthetic-training effects. A base/teacher comparison and matched activation evidence would be required for those stronger claims.

**D. Alternative explanations and controls.** Removing content changes both correction direction and norm. The bound can change effective amplitude, and all later states depend on earlier corrections. Full contrast via backend may use Kitchen INT8 image-row attention, whereas decomposition via partitioned uses PyTorch fused LSE attention on image rows. That is a numerical confounder for cross-route comparisons. Content-only and competition-only both use partitioned execution, which weakens a route-only explanation of their observed difference, but does not prove semantic disentanglement. Full contrast at the same partitioned route is the appropriate control if causal attribution is needed; do not repeat already completed qualitative comparisons merely to accumulate runs.

## 5. Relation to prior research (conceptual context)

- NAG: attention contrast and output normalization; prior empirical motivation for the zero-reference operator.
- APG: parallel/orthogonal guidance projection, adapted here to attention correction relative to attention baseline; no APG momentum.
- TACA: cross-modal attention imbalance and temperature adjustments. ASAG's odds operator is different; the signed competition term is different from both.
- ReDiverse: motivating analogy for recovery of diversity from retained internal representations in distilled models; teacher activation-direction interventions differ from ASAG. No principal-direction recovery has been measured here.
- Krea 2 technical report: motivating context for aesthetic alignment and guidance/timestep distillation ([report](https://www.krea.ai/blog/krea-2-technical-report)). The particular training stage responsible for the observed aesthetic behavior has not been isolated.
- Attention-sink/head-specific and attention-routing/value-aggregation research: motivates examining head, block and sigma dependence rather than treating attention as a single scalar guidance mechanism. No equivalence to those methods or independent paper reproduction is claimed.

The symmetric decomposition is the exact algebra of joint attention partitions, not a claimed reproduction of an existing published method. 'Contrastive Modality Competition Guidance' (CMCG) is a provisional descriptive label for competition-only ASAG, not an established method name or novelty claim.

## 6. Reproducible configuration and current research direction

For the isolated competition-only branch:

```yaml
preset: advanced
enabled: true
reference_mode: zero_conditioning
strength: 1.4  # current upper investigation point, NOT a new default
normalization: correction_l1
correction_limit: 1.0
text_attention_gain: 1.0
execution: partitioned
content_strength: 0.0
competition_strength: 1.0
projection_enabled: true  # optional, neutral with these retentions
orthogonal_retention: 1.0
parallel_retention: 1.0
expansive_retention: 1.0
contractive_retention: 1.0
concept_strength: 0.0
text_residual_enabled: false
text_residual_strength: 0.0
sigma_start: 1.0
sigma_end: 0.5
sigma_schedule: constant
stage_scope: planner_only
refinement_strength_scale: 1.0
block_selection: all
diagnostics: true  # for research runs; optional overhead
```

Disable legacy NAG; keep CFG 1. Use the same expanded prompt, seed, sampler, model/LoRAs, resolution and stage ladder for paired comparisons. Strength 1.25 and 1.4 or lower are useful current candidates; the earlier 1.5/1.75 successes are prompt-specific observations. Do not select a global default from a single trajectory. Preserve failures and regressions as well as preferred outputs. Existing user-directed multi-prompt/seed testing takes priority over a new broad benchmark campaign.

Useful existing diagnostics: content_rms, competition_rms, content_competition_cosine (active decomposition), pooled_correction_rms, clip_fraction, mean_bound_factor, native/adjusted text mass, total displacement RMS, guided sigma range and execution route. Earlier preset-confounded values must not be reused as winner statistics. If future mechanistic diagnostics are justified, collect compact signed p-q distributions (including positive/negative fractions and tails), per-head/block/sigma correction norms and clipping, and paired planner denoised estimates. Avoid full activation transfers or additional attention evaluations just for instrumentation. Compare matched effective correction magnitude where appropriate. No new instrumentation or code is required by this checkpoint.

**Status:** empirical signal on a real model is promising but still qualitative. No new image-quality benchmark, causal intervention, teacher comparison or formal production-strength qualification has been performed for this checkpoint. The latest negative evidence (prompt-dependent defects above 1.4) is part of the central result, not an outlier to discard. No production changes, default changes or PR topology changes are requested by this record.

## Follow-up observation — 2026-12-06

The operator subsequently selected general strength 1.0 as the current practical baseline: it appeared the most stable while retaining favorable image quality. This is a qualitative production preference from the ongoing prompt/seed tests, not a statistically established optimum or a change to the node's defaults. The earlier prompt-dependent failures above 1.4 remain relevant.

The next investigation targets intermediate-resolution guidance and refinement cost. Keep the final output-resolution pass native initially, and compare planner-only against planner plus intermediate at matched seed, prompt, solver, and ladder. Explicitly record the refinement sigma window and guided evaluations. Existing partitioned execution shares image-image attention, but the fused kernel can differ from the native quantized backend. Measure stage wall time, peak allocated/reserved device memory, and image quality before claiming a high-resolution speed improvement. A cheaper operator must not be presented as equivalent unless its attention mathematics and numerical behavior are established.
