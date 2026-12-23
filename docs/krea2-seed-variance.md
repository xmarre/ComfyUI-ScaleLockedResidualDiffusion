# Krea 2 Semantic Seed Variance

Use **Krea 2 Semantic Seed Variance (Scale-Locked)** after Krea 2 Semantic Text Encode or Krea 2 Weighted Prompt Encode. Connect its `conditioning` output to both the sampler's positive input and the Token Guidance / Prompt Weighting semantic conditioning input. Keep the negative conditioning on its original path. Connect the same managed seed to the sampler and variance node for repeatable conditioning variation.

The node uses masked additive noise in the existing embedding rows. The auto-strength factor multiplies the measured embedding standard deviation. Uniform and Gaussian noise are power-matched; the granularity selects individual values or entire token rows. Null rows and the selected prefix/suffix are protected. The insertion mode selects a noisy interval at the beginning or end of the ComfyUI sampling percent domain, all steps, or disabled. Percent is converted by the model sampling schedule, not a local count of each SLRD stage. See [Interval switch](#interval-switch) for the evaluation at the split. A zero effective perturbation returns the original conditioning. The optional diagnostics output reports the effective scale and realized perturbation.

The node verifies the source fingerprints before applying the transformation and binds the unchanged token mapping to the derived tensors. Both scheduled entries have the same resolved groups and verified fingerprints. The sampler still checks actual tensor content. The node does not accept arbitrary already-modified conditioning or use external tags as proof. Active perturbation requires a single unscheduled encoding. If using a matched counterfactual, connect it to the optional matched_counterfactual input and use the returned counterfactual in ASAG. Its tensor stays clean; only its verified source binding changes. Unmatched ASAG references do not need this routing.

The variance controls are based on [Krea Seed Variance Enhancer](https://github.com/harukimix/KreaSeedVarianceEnhancer/tree/1515d23a5b399a44ccd97482e1105a43937268ae) (MIT No Attribution). This implementation uses device-local generators and does not rely on the external extension or its legacy manual-strength seed-encoding convention. Seed values are reproducible for a fixed backend, dtype and inputs; cross-version and cross-device bitwise parity with the external node is not guaranteed. Conditioning perturbation may change prompt adherence and identity. The split creates a conditioning discontinuity; do not assume forecast quality across the switch.

## Interval switch

The switch is placed so that one entry conditions each scheduler step. A step that falls on the split percent belongs to the second interval. With `simple`, 8 steps and a 25% split, the first two evaluations use the first entry and the other six use the second entry. The rule is the same for noise on beginning steps and noise on ending steps. [Limits](#limits-of-the-switch) lists the cases in which a step can still use both entries.

ComfyUI includes both ends of a conditioning interval and compares them with the sampler sigma in the dtype of that sigma, normally FP32. Two intervals that meet at the split percent itself can therefore both be active on a scheduler step there. ComfyUI then evaluates both entries and averages them. Depending on rounding, the step can also fall into either interval alone. The node places the common end 0.002 percentage points before the split. This is one fifth of the spacing of the native Flux sigma table.

The two entries still share their end, so there is no gap: every finite sigma has at least one entry. Tools that accept two complementary intervals, such as ModeExplorer scheduled conditioning, still recognize the pair.

Compared with intervals that meet at the split itself, the selected entry changes only where the model is evaluated at the split percent, or less than 0.002 percentage points before it. Examples are 8, 12, 16 or 20 `simple` steps at 25%. Such a run had a mixed evaluation, or an evaluation in the first interval. It now switches at that step and needs no second forward. `sa_solver_pece` evaluates a step twice, so it saves two forwards. Runs without such an evaluation select the same entries. Bitwise equal output was verified for these on CPU in FP32, with native solvers at 6, 7, 9 and 10 `simple` steps and a 25% split. It is not claimed for other backends, dtypes, solvers or extensions.

Spectrum does not forecast with SA-Solver or SA-Solver PECE when the conditioning is timed. This does not depend on the switch position.

### Limits of the switch

A sigma that equals the common end selects both entries. ComfyUI then evaluates and averages both, at the cost of one more forward. One entry per scheduler step was verified for whole-percent splits, FP32 sigmas, the native schedulers at 6 to 20 steps and sampling shifts from 0.2 to 5. Outside that domain it is not guaranteed:

- **Fractional splits.** The widget moves in whole percent, but the API and linked inputs accept fractions and the node uses them unchanged. A split 0.002 above the percent of a step puts the common end on that step. For example, 25.002 activates both entries at the 25% step of 4, 8, 12, 16 or 20 `simple` steps. A split less than 0.002 above the percent of a step gives that step to the second interval. Use whole percent values to avoid both cases.
- **Extreme sampling shifts.** A high shift flattens the start of the sigma curve, and the common end and the step can round to the same FP32 sigma. With `simple`, 6 to 20 steps, this occurs for some whole-percent splits from a shift of about 5.4. From about 6.5, a step at the split can also fall into the first interval alone.
- **Sigmas that are not FP32.** Half-precision sigmas (FP16, BF16) are too coarse to separate the common end from nearby steps, also at the native shift. A step near the split can use both entries, or the entry of the other interval.
- **Other sigmas.** A custom sigma list or an intermediate evaluation of a solver can equal the common end by coincidence.

## Protected semantic groups

`protected_groups` keeps the conditioning rows of selected semantic groups clean. Enter group names separated by commas, or `*` for every resolved group. The default is empty and protects nothing.

- The rows come from the verified semantic metadata. Conditioning without that metadata, an unknown group name or an edited tensor is rejected.
- For the same seed, inputs, backend and dtype, the noise in all other rows is the same as in the unprotected result.
- Groups can overlap. Each row of a listed group is protected.
- The diagnostics report the number of protected rows. If no row can receive noise, the node returns the original conditioning and the diagnostics give the reason.
- Gains are set later, in Token Guidance or Prompt Weighting. This node cannot see them, so name the groups that you strengthen there.

Protection covers the rows of the target phrase only. The text encoder also spreads a concept to other rows, and the DiT text layers mix all rows, so the concept can still change. The setting is intended to reduce the effect of the noise on a concept. It does not strengthen the concept.
