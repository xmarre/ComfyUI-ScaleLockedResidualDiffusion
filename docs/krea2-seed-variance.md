# Krea 2 Semantic Seed Variance

Use **Krea 2 Semantic Seed Variance (Scale-Locked)** after Krea 2 Semantic Text Encode or Krea 2 Weighted Prompt Encode. Connect its `conditioning` output to both the sampler's positive input and the Token Guidance / Prompt Weighting semantic conditioning input. Keep the negative conditioning on its original path. Connect the same managed seed to the sampler and variance node for repeatable conditioning variation.

The node uses masked additive noise in the existing embedding rows. The auto-strength factor multiplies the measured embedding standard deviation. Uniform and Gaussian noise are power-matched; the granularity selects individual values or entire token rows. Null rows and the selected prefix/suffix are protected. The insertion mode selects a noisy interval at the beginning or end of the ComfyUI sampling percent domain, all steps, or disabled. Percent is converted by the model sampling schedule, not a local count of each SLRD stage. See [Interval switch](#interval-switch) for the evaluation at the split. A zero effective perturbation returns the original conditioning. The optional diagnostics output reports the effective scale and realized perturbation.

The node verifies the source fingerprints before applying the transformation and binds the unchanged token mapping to the derived tensors. Both scheduled entries have the same resolved groups and verified fingerprints. The sampler still checks actual tensor content. The node does not accept arbitrary already-modified conditioning or use external tags as proof. Active perturbation requires a single unscheduled encoding. If using a matched counterfactual, connect it to the optional matched_counterfactual input and use the returned counterfactual in ASAG. Its tensor stays clean; only its verified source binding changes. Unmatched ASAG references do not need this routing.

The variance controls are based on [Krea Seed Variance Enhancer](https://github.com/harukimix/KreaSeedVarianceEnhancer/tree/1515d23a5b399a44ccd97482e1105a43937268ae) (MIT No Attribution). This implementation uses device-local generators and does not rely on the external extension or its legacy manual-strength seed-encoding convention. Seed values are reproducible for a fixed backend, dtype and inputs; cross-version and cross-device bitwise parity with the external node is not guaranteed. Conditioning perturbation may change prompt adherence and identity. The split creates a conditioning discontinuity; do not assume forecast quality across the switch.

## Interval switch

Exactly one entry conditions each scheduler step. A step that falls on the split percent belongs to the second interval. With `simple`, 8 steps and a 25% split, the first two evaluations use the first entry and the other six use the second entry. The rule is the same for noise on beginning steps and noise on ending steps.

ComfyUI includes both ends of a conditioning interval and compares them with the sampler sigma in FP32. Two intervals that meet at the split percent itself can therefore both be active on a scheduler step there. ComfyUI then evaluates both entries and averages them. Depending on rounding, the step can also fall into either interval alone. The node places the common end 0.002 percentage points before the split. This is more than the FP32 rounding of a scheduler step, also at a high sampling shift, and one fifth of the spacing of the native Flux sigma table.

The two entries still share their end, so every sigma has conditioning. The one FP32 sigma equal to that end still selects both entries. A step at the split does not land there with the native schedulers at 6 to 20 steps and sampling shifts from 0.2 to 5. A custom sigma list, a solver midpoint or a more extreme shift can still hit it by coincidence. Tools that accept two complementary intervals, such as ModeExplorer scheduled conditioning, still recognize the pair.

Images change only for settings that evaluate the model at the split percent, or less than 0.002 percentage points before it, such as 8, 12, 16 or 20 `simple` steps at 25%. Those runs had a mixed evaluation, or an evaluation in the first interval. They now switch at that step and need no second forward. `sa_solver_pece` evaluates a step twice, so it saves two forwards. All other runs are bit-identical.

Spectrum does not forecast with SA-Solver or SA-Solver PECE when the conditioning is timed. This does not depend on the switch position.

## Protected semantic groups

`protected_groups` keeps the conditioning rows of selected semantic groups clean. Enter group names separated by commas, or `*` for every resolved group. The default is empty and protects nothing.

- The rows come from the verified semantic metadata. Conditioning without that metadata, an unknown group name or an edited tensor is rejected.
- The noise in all other rows is bit-identical to the unprotected result for the same seed.
- The diagnostics report the number of protected rows.
- Gains are set later, in Token Guidance or Prompt Weighting. This node cannot see them, so name the groups that you strengthen there.

Protection covers the rows of the target phrase only. The text encoder also spreads a concept to other rows, and the DiT text layers mix all rows, so the concept can still change. The setting is intended to reduce the effect of the noise on a concept. It does not strengthen the concept.
