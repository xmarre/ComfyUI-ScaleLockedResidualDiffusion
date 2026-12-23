# Timing of semantic guidance in the Krea 2 trajectory

## 1. Verdict

Semantic token guidance is active in the first model evaluation. It is strongest at high noise and it changes global anatomy there. In isolation it is neither late nor suppressed.

- **Dwarfism (structure).** Gain 4 changes the first clean prediction by 35% of its RMS and gain 16 by 58%. The body proportions are visible in evaluation 0. Guidance in the first three of eight evaluations gives nearly the same body geometry as guidance in all eight.
- **Fish-like skin (appearance).** The phrase "fish-like skin" gives no scales at any gain, up to 256. A descriptive prompt gives full scales in evaluation 0 from the same latent. This is a conditioning-content limit, not a timing limit.
- **A late onset was not reproduced with the guidance alone.** One tested upstream mechanism moves the result in that direction: Semantic Seed Variance in its default mode perturbs the conditioning only in the first 25% of the schedule, where structure is decided.

The evidence covers one latent seed. It supports the mechanism, not a rate over many images.

## 2. Topology examined

| Component | Revision |
|---|---|
| ScaleLockedResidualDiffusion | `main` `adb912b` with pull requests 29 (`69363b4`), 30 (`c0dbffb`), 31 (`70511f6`), 32 (`fb2a729`), 33 (`123b631`), merged locally without conflicts |
| ModeExplorer | `main` `26291ae`; pull request 4 (`99497b5`) not read |
| DoRA Dynamic LoRA Loader | `main` `0b4e7af`; pull request 97 (`68d944a`) |
| Spectrum Krea 2 | `cc66c10` |
| ComfyUI | `7ad7adb` |

Pull request 30 owns token guidance. Pull request 31 owns seed variance.

## 3. Execution path

1. State Manager and the wildcard processor produce the prompt text and the group selection.
2. Semantic Text Encode encodes the clean prompt and maps each phrase to conditioning rows. The optional counterfactual acts only through the ASAG reference and concept inputs. Token guidance does not use it.
3. Token Guidance stores the policy. The planner guider installs it before the first planner evaluation.
4. Inside each DiT block the policy changes the image-query rows of attention.
5. The solver integrates the guided clean prediction. The preview receives the same tensor.
6. The planner runs its full schedule. No composition lock applies to it.
7. In trajectory mode, target steps above `composition_lock_sigma` reuse the recorded planner predictions, which already contain the guidance.

First preview, first evaluation, first intervention and first structural effect therefore all fall on evaluation 0. The first accepted update follows it.

## 4. Mathematics

For group `k`, let `T` and `L_T` be the native text attention mean and log mass, and `H_k` and `L_Hk` those of the group rows.

    r_k  = exp(L_Hk - L_T)
    S    = 1 + sum_k (g_k - 1) r_k
    T'   = (T + sum_k (g_k - 1) r_k H_k) / S
    L_T' = L_T + log S

- Neutral is gain `g = 1`, or strength `s = log2(g) = 0`.
- The effective log gain is `stage and sigma schedule × block weight × log g`. Overlapping groups add their log gains.
- `coupled` uses `T'` and `L_T'`. `preserve_text_mass` uses `T'` with `L_T`.
- The operator saturates. At high gain `T'` tends to `H_k`, so gain cannot add content that the group rows do not carry.
- `independent_residual` adds `sum_k (g_k - 1) r_k m (H_k - I)`, bounded per token by `correction_limit`. This is the default mode of the Token Guidance node and of the semantic policy.
- This is not embedding scaling, CFG or a prediction-space counterfactual. The `auto_strength_factor` of Seed Variance is unrelated: it scales noise by the embedding standard deviation.

The Euler step gives a clean-prediction change `d` the weight `(sigma_k - sigma_k+1) / sigma_k`. That is 0.043 for the first of eight steps.

## 5. Activation

All 28 blocks were guided in every guided evaluation, from sigma 1.0 on. The default sigma window includes 1.0 and the default schedule is constant. A `*_rise` schedule has zero weight at sigma 1.0. A group with stage `refinement_only` does not act in the planner. The example `workflows/semantic-center.api.json` assigns that stage to material, texture and color.

## 6. Correction by noise level

![Correction by sigma](correction-by-sigma.png)

Each point compares guided and neutral predictions at the identical latent.

| Correction RMS / x0 RMS | sigma 1.0 | 0.957 | 0.905 | 0.760 | 0.513 |
|---|---:|---:|---:|---:|---:|
| Dwarfism, gain 4 | 0.35 | 0.52 | 0.36 | 0.15 | 0.04 |
| Dwarfism, gain 16 | 0.58 | 0.89 | 0.56 | 0.24 | 0.08 |
| Dwarfism, residual 16 | 1.03 | 1.12 | 0.79 | 0.37 | 0.11 |
| Fish-like skin, gain 4 | 0.05 | 0.08 | 0.08 | 0.03 | 0.02 |
| Fish-like skin, gain 16 | 0.18 | 0.25 | 0.28 | 0.09 | 0.05 |
| Fish-like skin, descriptive prompt | 0.70 | 0.85 | 0.69 | 0.20 | 0.09 |

Cosine similarity with the ordinary concept direction is close to zero for dwarfism even where the decoded anatomy is correct. The figure moves in the frame, so a latent cosine does not measure semantic direction here. The decoded images decide.

Raw data: [same_state.json](same_state.json), [seed_variance.json](seed_variance.json), [long.json](long.json).

## 7. Image evidence

Every image is the clean prediction of that evaluation, decoded with the production VAE.

- [Dwarfism trajectories](dwarfism-seed1.jpg): no concept, neutral, descriptive, gain 4, gain 16, first three evaluations only.
- [Dwarfism, late-only and residual mode](dwarfism-late-and-residual-seed1.jpg).
- [Fish-like skin at identical latents](same-state-fish-skin-seed1.jpg).
- [Long prompt with four groups](long-multi-group-prompt-seed1.jpg).
- [Seed variance in the first two evaluations](seed-variance-first-two-evaluations.jpg).
- [Native preview against VAE decode](preview-versus-vae.jpg).

## 8. Structure and appearance

**Dwarfism.** The neutral prompt already gives shorter legs and a broader trunk in evaluation 0. Gains 4 and 16 add a larger head relative to the body and shorter limbs. The judgment uses proportions, not apparent height. In the long prompt the concept is weaker, and the first prediction is too dark to judge. Proportions are readable from evaluation 1.

**Fish-like skin.** The neutral, gain 16, gain 256 and residual images show ordinary skin. The descriptive prompt gives scales on the face, arms and legs.

**Commitment.** Structure is mostly fixed by sigma 0.84. Guidance that starts there still enlarges the head and shortens the limbs partly, but the layout stays. The descriptive fish prompt, applied to a neutral state, adds full scales at sigma 0.905, patches at 0.760 and only face patches at 0.513. This appearance concept is also decided early.

## 9. Hypotheses

| Hypothesis | Result | Basis |
|---|---|---|
| H1 delayed activation | Rejected for the default window and an active planner stage. Possible by configuration (section 5) | Measured, source |
| H2 attenuation at high noise | Rejected. The relative correction peaks at sigma 0.957 for dwarfism and 0.905 for fish-like skin. The small first step weight is offset by the large correction | Measured |
| H3 wrong direction | Rejected for dwarfism. For "fish-like skin" the group rows do not carry a usable visual concept | Decoded images |
| H4 lock or planner conflict | Not supported by source: locked steps reuse guided planner predictions | Source only |
| H5 model-intrinsic timing | Supported: both concepts are decided mainly at high noise | Measured |
| H6 preview artifact | Rejected for geometry with the native Latent2RGB preview. Other previewers were not tested | Decoded images |
| H7 acceleration or solver | Open. Spectrum discards history at a guidance-window change, and planner forecasts are off by default | Source only |
| Added: seed variance | Supported as a contributor where it is enabled | Measured, one embedding seed for trajectories |

## 10. Contributing factors

1. **Seed variance at the wrong time for structure.** The default mode replaces half of the embedding values with noisy values (41% L2 change) for the first 25% of the schedule. At sigma 1.0 this changes the dwarfism prediction by 0.89 of its RMS, more than gain 16 does. The projection on the concept direction falls to 0.64 and 0.69 for two embedding seeds. The resulting body is more conventional than without the noise. Gain 16 restores the anatomy.
2. **Boundary defect in seed variance.** With 8, 12, 16 or 20 `simple` steps, the default 25% split equals a sampler sigma in FP32. The noisy and clean entries are then both active in that evaluation. ComfyUI evaluates both and averages them. The noise lasts one evaluation longer and costs one extra model forward. With 6, 10 or 14 steps there is no overlap.
3. **Concept wording.** Gain amplifies existing content. It does not define a rare concept.
4. **Residual mode is not comparable by gain.** `independent_residual` at gain 16 is much stronger than `coupled` at 16, with an oversized head, blotched skin and a stained shirt.

## 11. Cross-subsystem effects

- ModeExplorer feature guidance and its first-step ReDiverse adapter also act in the first evaluations. Their interaction with token guidance was not run.
- When all four groups have gain 16, dwarfism remains visible, but the head is less enlarged than when only the concept is raised. Raising every group spends part of the relative emphasis.
- The four diversity methods in section 12 target the same high-noise interval. A diversity intervention there can compete with structural adherence.

## 12. Literature

Diversity, not adherence: [feature self-guidance](https://arxiv.org/abs/2606.27371), [ReDiverse](https://arxiv.org/abs/2611.18550), [DivIn](https://arxiv.org/abs/2606.02453), [determinant maximization](https://arxiv.org/abs/2610.22267). Only the abstract or the opening sections were available for these.

- [Limited-interval guidance](https://arxiv.org/abs/2404.07724) finds CFG harmful at high noise because it reduces variation. That applies to CFG. It is a warning about diversity for early amplification, not a direct result for attention gain.
- [Rare-to-Frequent](https://arxiv.org/abs/2410.22376) guides rare concepts with related frequent concepts in the early steps and then returns to the original prompt. This matches the fish-skin result.
- [Score replacement for rare prompts](https://arxiv.org/abs/2505.20808) reports that the switch time matters in both directions.

## 13. Recommendations, ranked

1. **Fix the seed-variance boundary** (pull request 31). Make the two conditioning ranges disjoint at the sampler sigmas. Small change, no quality trade-off, one fewer forward.
2. **Protect semantic rows from seed variance** (pull request 31). Exclude the rows of boosted groups from the noise, as an option. The metadata already identifies the rows. Contextual rows can still carry noise, so this needs an image test.
3. **Describe rare appearance concepts, then guide.** Use visible attributes ("overlapping teal and silver scales on face, arms and legs"). No code change.
4. **Early concept substitution.** Use a descriptive conditioning for the first evaluations and the original prompt afterwards. It needs no extra forward. Test it before any node work.
5. **Early-weighted gain.** The first three evaluations carry most of the structural effect. Reducing the gain later kept the geometry and gave a more natural face. A `*_decay` schedule already exists.

A larger constant gain is not recommended: it does not help a concept that the rows do not carry, and it adds artifacts.

## 14. Implementation plan

Only items 1 and 2 justify production work now. Both belong to pull request 31. Item 1: assign the split sigma to exactly one entry, and test 6 to 20 steps. Item 2: add an opt-in setting with the current behavior as default.

## 15. Regression risks and validation

- Item 1 changes output for step counts divisible by four. Release notes must state it.
- Item 2 lowers seed variation in the protected concept. Compare variation and adherence over at least four latent seeds.
- Early amplification can narrow composition. Measure diversity together with adherence.

## 16. Reproduction

Scripts are in `tools/research/semantic_timing`. Settings: Krea 2 Turbo, 768×512 (height × width), 8 Euler steps, `simple` schedule, CFG 1, latent seed 1, no LoRA, no ASAG operator, no acceleration.

Prepared but not run: `11_traj_fish_s1`, `14_seed2`, `15_production`, `16_parity`. `10e_scales` was stopped before a result.

## 17. Limits

- One latent seed, two subjects and one resolution. No rate or general quality claim follows.
- FP8 checkpoint with bfloat16 compute on CPU.
- The complete two-pass sampler was not run. Lock, stage scope, completed-planner restart, ASAG, ModeExplorer, Spectrum, SA-PECE and ER-SDE rest on source reading.
- Diagnostics on against off was not compared for bitwise equality.
- The workflow, LoRAs, step count and seed-variance settings of the original observation are unknown. Whether seed variance caused it is a hypothesis.

## Answers

| Question | Answer |
|---|---|
| Active in the first model evaluation? | Yes, in all 28 blocks |
| Meaningful at high sigma? | Yes for dwarfism. Weak for "fish-like skin" |
| Integrated into the accepted trajectory? | Yes with Euler. Other solvers were not run |
| Influences global anatomy before the composition lock? | Yes, in the planner-equivalent trajectory. The lock itself was not run |
| Is the delay a preview artifact? | No for geometry with the native preview |
| Does SLRD suppress, preserve or overwrite early corrections? | Preserves them by source. Not confirmed by a two-pass run |
| Do structure and appearance respond differently? | The two tested phrases do. The cause is phrase content. Both concept types are decided early |
| Mathematically correct but empirically insufficient? | Sufficient for dwarfism, insufficient for "fish-like skin" |
| Would earlier or differently targeted enhancement help? | It already starts at the first evaluation. Better targeting is likely to help: descriptive content early and no noise on concept rows |
| Without cost to quality, diversity or performance? | Performance: yes, no extra forward is needed. Quality and diversity: not established |
