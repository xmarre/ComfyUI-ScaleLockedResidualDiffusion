# Krea 2 selective semantic guidance

Selective semantic guidance gives named groups of prompt tokens their own gain inside the
image-query attention of the Krea 2 DiT. It runs on top of ASAG
([Krea 2 ASAG](krea2-asag.md)) or on its own.

A common case is a strong ASAG configuration that shifts attention mass between prompt
concepts. A concept carried by a few tokens, such as a LoRA trigger phrase or a rare
attribute, can then lose influence relative to the rest of the prompt. Token guidance
reinforces or attenuates those tokens without changing the global operator. The mechanism
is general: a group can be any set of phrases in the prompt.

Six nodes are provided:

| Node | Role |
|---|---|
| **Krea 2 Weighted Prompt Encode (Scale-Locked)** | Production interface. Parses inline `(phrase:gain)` annotations, encodes the clean prompt exactly as `CLIPTextEncode` does and resolves each annotated occurrence to its conditioning rows. |
| **Krea 2 Prompt Weighting (Scale-Locked)** | Production interface. Applies the annotated gains with `selective_log_odds`, with stage scope, per-group overrides, mass policy, diagnostics and provenance. Takes an optional `asag` input. |
| **Krea 2 Semantic Text Encode (Scale-Locked)** | Encodes the prompt exactly as `CLIPTextEncode` does. Resolves explicit target phrases (and, optionally, inline annotations) to conditioning rows and attaches provenance-checked metadata. Optionally encodes a matched counterfactual prompt. |
| **Krea 2 Token Guidance (Scale-Locked)** | Full research control: per-group gains, operator mode, sigma window, schedule, stage scope, blocks, bound, budget, per-group overrides, mass policy, consolidation and provenance. Takes an optional `asag` input. Its output connects wherever a `KREA2_ASAG` input is accepted. |
| **Krea 2 LoRA Response Probe (Scale-Locked)** | Research probe. Measures how a guidance configuration changes the velocity response to a LoRA at frozen states. |
| **Krea 2 Contextual Localization Probe (Scale-Locked)** | Research probe. Measures how far a target edit spreads through the text encoder and the DiT text adapter. |

Inline weighting syntax, per-group schedules and stages, mass policies, equal-gain
partition consolidation, provenance records, a reference configuration and a qualification
protocol are documented in [Krea 2 prompt weighting](krea2-prompt-weighting.md).

Example API-format workflows are
[`workflows/krea2-prompt-weighting.api.json`](../workflows/krea2-prompt-weighting.api.json)
and [`workflows/krea2-semantic-guidance.api.json`](../workflows/krea2-semantic-guidance.api.json).

## Conventional prompt weighting syntax has no effect on Krea 2

ComfyUI's Krea 2 tokenizer formats the prompt into the chat template and tokenizes the
whole templated text in one call with prompt weighting disabled (`disable_weights=True`).
In a plain `CLIPTextEncode`, writing `(trigger:1.3)` does not weight anything: the
parentheses and the number become ordinary text tokens. The Weighted Prompt Encode node
(and Semantic Text Encode with `inline_weights` on) parses that syntax instead, removes it
from the encoded text, and turns each annotation into an attention-odds gain applied by
Prompt Weighting or Token Guidance; see
[Krea 2 prompt weighting](krea2-prompt-weighting.md#inline-syntax).

## Target resolution

`targets` takes one group per line:

```
identity: ohwx person
hair: red hair | copper hair
```

- A line without a `name:` prefix is named `group1`, `group2`, and so on.
- `|` separates alternative phrases of one group.
- `#` starts a comment.

Each phrase is matched in the prompt text:

- `case_sensitive` and `whole_word` control the match. `whole_word` means word boundaries
  on both sides.
- `occurrences` is `all` (every occurrence, in prompt order) or `first`.

Every Qwen subword token that overlaps a matched character span is selected. For example,
`ohwx` usually tokenizes into several pieces, and all of them belong to the group.

The resolver reconstructs the exact byte sequence of the templated, escaped and
NFC-normalized prompt from the token ids. It then maps character spans to token rows. It
fails before sampling, with a message naming the group and phrase, when:

- a phrase does not occur in the prompt;
- a selected token also covers template text, such as the user turn or the assistant
  opening, or text outside the phrase. A neighbouring word merged into the same token
  cannot be guided independently;
- a selected token is a special token;
- two groups share a token. Overlapping groups are rejected, not merged;
- the byte reconstruction does not match the tokenizer output. An unsupported tokenizer
  or template fails instead of being guessed.

Conditioning row `j` is template token `template_end + j`. The text encoder strips the
template prefix and the resolver uses the same `template_end` rule. Inside the DiT the
text stream keeps its length through `txtfusion` and `txtmlp`, and it precedes the image
tokens. So joint-sequence text row `j` is conditioning row `j`.

The `targets_json` output lists each group's rows, subword pieces and occurrence spans.
The same information is logged when the node runs.

### Provenance

The metadata records:

- the SHA-256 of the prompt;
- the tokenizer identity;
- the token ids of the conditioning rows;
- a SHA-256 fingerprint of each conditioning tensor.

Token guidance rejects a positive conditioning that does not match, with a message, at
three points:

- in the Scale-Locked sampler's preflight;
- at install, for each role;
- in `Krea 2 ASAG Apply`, from the guider's original positive conditioning.

Inputs that are rejected:

- a different prompt;
- an edited or re-encoded tensor;
- a conditioning combined with another;
- a conditioning of different length.

At runtime every guided evaluation also checks that the text length equals the resolved
row count. The semantic conditioning must reach the sampler unchanged: connect the
encoder's `conditioning` output to both the Token Guidance node and the sampler's
`positive`.

The encoding is identical to `CLIPTextEncode` because it uses the same
`clip.tokenize` / `encode_from_tokens_scheduled` calls. Replacing `CLIPTextEncode` with
this node and no targets changes nothing.

## Operators

The notation is per guided block, for image queries:

- `T`, `L_T`: attention output and log-sum-exp over the positive text keys.
- `H_k`, `L_Hk`: the same over the keys of group `k`.
- `I`: the image-key partition.
- `r_k = exp(L_Hk − L_T)`: group `k`'s share of the text partition.
- `g_k`: the group gain raised to `weight(σ) × block multiplier`. Equivalently, the
  effective log gain is `weight(σ) × multiplier × log g`.

### `selective_log_odds`

This mode adds `log g_k` to the logits of the group-`k` keys. It is computed without the
complement partition:

```
s    = Σ_k (g_k − 1) r_k
T'   = (T + Σ_k (g_k − 1) r_k H_k) / (1 + s)
L'_T = L_T + log1p(s)                    ( = logsumexp(L_Hk + log g_k, …, L_O) )
```

`T'` and `L'_T` replace `T` and `L_T` before ASAG composes anything. Everything that follows
acts on the reweighted text partition, each step once:

1. the global `text_attention_gain`;
2. resolution compensation;
3. every ASAG contrast: global reference, concept, and content/competition.

The order is: selective group gains, then global gain and compensation, then ASAG contrasts
and projection, then the ASAG bound.

A uniform `text_attention_gain` cannot do this. It scales every text key by the same factor,
so the relative weights inside the text partition stay unchanged.

Gains range over `[0.5, 4.0]`. `1 + s` stays positive for every gain above 0 because the
groups are disjoint subsets of the text keys. For attenuating gains, `1 + s` approaches the
effective gain when a group holds almost all of the text mass, and the rewrite then loses
precision by cancellation. The bound therefore applies to the composed gain,
`g^(block multiplier)`, not only to the widget value: an attenuating `selective_log_odds`
group whose composed gain falls below 0.5 in any block (for example `gain = 0.5` with
`blocks = all:2`) is rejected at plan time. The sigma-schedule weight is at most 1, so it
cannot lower the composed gain further. Reinforcing gains have no cancellation, and
`independent_residual` has no denominator; both are limited only by the ASAG log-odds cap on
the per-block `|log g|`.

### `independent_residual` (node default)

The ASAG output `A_ASAG` is computed unchanged. Then:

```
C   = Σ_k (g_k − 1) m_Hk (H_k − I),     m_Hk = r_k · m
out = A_ASAG + bound(C)
```

`m` is the joint text mass:

- `mass_basis = adjusted`: after `text_attention_gain` and compensation, the mass ASAG
  actually uses;
- `mass_basis = native`: native attention.

This is not the derivative of normalized attention. Multiplying group `H`'s weight by `g` in
a normalized joint attention output `A` gives `A(g) = (A + (g − 1) m_H H) / (1 + (g − 1) m_H)`,
whose derivative at `g = 1` is `m_H (H − A)`: it redistributes mass from every other key,
other text included, to the group. The residual uses `H − I` instead. It reinforces the
group's contribution against the image partition only, and leaves the other text
contributions to the image token where ASAG put them.

`budget` controls how the token term is bounded:

- **`independent`**: `C` has its own `normalization` and `correction_limit`, relative to
  `A_ASAG`, per token. That is `‖bound(C)‖ ≤ limit · ‖A_ASAG‖`, with `correction_l2` or
  `correction_l1` measured like ASAG's bound, or no bound with `none`. The ASAG correction
  and its bound are untouched, so the token term does not consume the ASAG budget.
  Optionally, `projection` splits `C` per token into its part parallel to `A_ASAG` and the
  orthogonal rest before the bound, weighted by `orthogonal_retention`,
  `parallel_retention`, and `expansive_retention` / `contractive_retention` for parallel
  parts that increase or decrease the magnitude. The arithmetic is that of ASAG's
  projection. It is off by default and neutral at all retentions 1.
- **`shared_with_asag`**: `C` is added to the ASAG correction before ASAG's projection and
  bound, so both share one budget.

### Neutral settings

A gain of exactly 1 for every selected group makes the configuration an identity. The plan
then carries no token operator and the pass runs the path of the same ASAG configuration
without token guidance. The same holds with `enabled = false` and outside the token stage
scope.

Outside the token sigma window, an evaluation is routed by the operators active at that
evaluation. With `execution = auto`, it resolves the attention execution as ASAG alone would
(for example, keeping a selected backend route), so token guidance does not force
partitioned attention outside its window. With an explicit `partitioned` or
`partitioned_int8` execution, every in-window ASAG evaluation already uses that execution.

The smoke test compares these cases bitwise against ASAG alone within one build, on the
tiny CPU model with `partitioned` execution. The `auto` routing is covered by a unit test of
the execution resolver.

### Independent concept budget

The new `correction_budget` widget on Krea 2 ASAG Settings controls how the global and
concept contrasts share the bound:

- **`shared`** (default): the existing operator. The sum of both contrasts is projected and
  bounded once.
- **`independent`**: each contrast is projected and bounded relative to `B` on its own, and
  the two bounded corrections are added. The sum can reach twice the limit.

Combined with the counterfactual output of the Semantic Text Encode node as
`concept_conditioning`, this gives a matched-prompt concept direction that a strong global
correction cannot crowd out.

With diagnostics on, rows bounded this way form their own population in the ASAG diagnostic
line (`independent_budget[...]`). It reports the realized correction, and for each contrast
its pre-projection, pre-bound and bounded RMS, clip fraction and mean bound factor. These
rows are not counted in the pooled correction population. Their delivered attribution is
exact: the delivered global and concept parts are the two separately bounded corrections.

## Matched counterfactual

With `counterfactual = remove` or `replace`, the Semantic Text Encode node also encodes the
same prompt with every occurrence of the targets removed, or replaced by `replacement`.
`counterfactual_groups` restricts the edit to the named groups. The encoder and template are
the same as for the main prompt. Removing a phrase
also removes one adjacent space, so no double space is left.

The output is a plain conditioning plus a provenance record:

- source prompt hash, policy, edits, edited text and token ids;
- the SHA-256 fingerprints of the positive conditioning's tensors;
- the fingerprints of the counterfactual's own tensors.

Use it as ASAG `concept_conditioning` for a concept contrast "prompt minus
prompt-without-target", or as `reference_conditioning`. The two sequences can differ in
length, and ASAG reference streams handle that.

The record is checked wherever it is consumed:

- **ASAG Settings:** a conditioning that advertises a matched counterfactual must carry its
  own encoded tensor. A tensor changed after the encoder is rejected.
- **Install and native Apply:** the sampler's positive must be the conditioning it was
  derived from. A counterfactual of another prompt or another text encoder (for example,
  different text-encoder LoRAs) is rejected before sampling.
- **Contextual localization probe:** both checks.

Ordinary concept or reference conditioning without a record is accepted as before.

For a content-only concept contrast, set the concept operator explicitly instead of
inheriting the global one:

- `concept_decomposition = independent`;
- `concept_content_strength = 1.0`;
- `concept_competition_strength = 0.0`.

## Scheduling

Token guidance has its own window and placement controls:

- `sigma_start` / `sigma_end` / `schedule`: window and schedule shape, from the same set as
  ASAG's `sigma_schedule`.
- `blocks`: block selection, with ASAG's `block_selection` syntax.
- `stage_scope`: `inherit` uses ASAG's `stage_scope`; any other value names the roles
  explicitly.

The windows combine as follows:

- **Inside both windows:** token guidance and ASAG act in the same pass.
- **Inside the token window only:** the pass runs with every ASAG operator neutral (strength,
  concept, gain and compensation weights of 0), and reference streams are not encoded.
- **Inside the ASAG window only:** ASAG runs without token guidance.

Role composition is the same in the Scale-Locked sampler, the planner-only preflight and
`Krea 2 ASAG Apply` (`krea2_nag.role_settings`). Stage overrides change ASAG fields only and
keep token guidance.

Without an `asag` input, the node builds a neutral ASAG configuration (strength 0) carrying
only token guidance. That configuration uses `stage_scope = all`, and `execution` is set on
the Token Guidance node. With an `asag` input, the Token Guidance node's `execution` is
ignored and the ASAG configuration's execution applies. Token guidance does not need ASAG
competition, or any ASAG operator, to be active.

## Execution, cost and failure modes

Token guidance needs partition statistics of the text keys. It runs in `execution`
`partitioned`, `partitioned_int8` or experimental `partitioned_spark`. Spark only
approximates the independently evaluated image-key partition, and the token
partitions continue to use the exact text kernel.
`auto` resolves to `partitioned` when token guidance is
active. `backend` and `backend_key_bias` are rejected when the configuration is built.

For each guided block and group, one extra partition attention runs: image queries over the
group's keys, with an output and LSE. Its arithmetic is linear in the number of image tokens
times the group size. It is computed over spans of image queries whose outputs for all groups
fit in `partition_chunk_mb` (default 256 MiB), and the FP32 correction then consumes it chunk
by chunk. One span's outputs are held at a time; kernel workspace and the correction's FP32
temporaries come on top of this budget.

`partition_chunk_mb` is a memory-versus-dispatch trade-off. Each span is one attention launch
per group, so a smaller value means more launches, and `0` means one launch per group and
block, over every image query. A rough guide for one group with 48 heads of dimension 128 in
16-bit precision: an output takes about 12 KiB per image query. That is about 0.94 GiB for
the whole 81,796-token grid of a 4576² image, or four launches per block at the default
256 MiB.

There is:

- no extra image-key attention, quadratic or otherwise. The INT8 or exact image partition
  is shared with ASAG;
- no extra model forward;
- no host synchronization in the sampling loop.

Diagnostics are off by default. When enabled, they accumulate FP64 sums on the device and
read them once per entry after the pass.

Overhead on GPU at production resolutions has not been measured yet. The run summary
reports three counters:

- `token_guided_calls`: guided blocks;
- `token_partition_calls`: logical group partitions, groups × guided blocks;
- `token_kernel_calls`: actual attention launches.

All group launches are also counted in `partition_attention_calls`.

Unsupported combinations are rejected before sampling:

- token guidance with `backend` / `backend_key_bias`;
- token `budget = shared_with_asag` together with an active ASAG
  `correction_budget = independent`;
- a stale or foreign positive;
- unknown group names in `groups` / `group_gains`;
- gains outside `[0.5, 4]`;
- `selective_log_odds` attenuation whose composed gain falls below 0.5;
- token `projection` other than with `independent_residual` and `budget = independent`;
- per-block log gains beyond the cap;
- a matched counterfactual whose tensor or source positive does not match its record;
- a Token Guidance node without targets;
- CFG > 1, which ASAG already rejects.

## Diagnostics

With `diagnostics = true`, each pass logs one `Krea 2 token guidance diagnostics` line, with
the overall values and the values per block. The per-evaluation values are logged at debug
level, keyed by each evaluation's sigma, which is read once per evaluation while diagnostics
are on. All of them come from FP64 device sums, read once after the pass.

| Field | Meaning |
|---|---|
| `mass_native` | Mean joint attention mass of the target tokens, native attention. |
| `mass_adjusted` | The same after `text_attention_gain` and compensation. |
| `mass_effective` | The same after the selective gains (`selective_log_odds`; equals `adjusted` otherwise). |
| `asag_rms` | RMS of the ASAG correction alone, `A_ASAG − B`. |
| `shared_correction_rms` | `budget = shared_with_asag` only: RMS of the jointly bounded ASAG and token correction. |
| `requested_rms` | RMS of the requested token residual `C`. |
| `projected_rms` | RMS of `C` after its projection, before its bound. |
| `bounded_rms` | RMS of the bounded token residual. |
| `realized_rms` | RMS of `out − A_ASAG` as evaluated in FP32. |
| `bound_factor_mean`, `bound_active_fraction` | The token bound's mean scale factor, and the fraction of tokens it clipped. |
| `total_rms` | RMS displacement of the final output from native attention. |
| `groups` | Per group: `mass_native`, `mass_adjusted`, `mass_effective` and the group's own `requested_rms`. Projected, bounded and realized values are reported for the combined residual of all groups only: the bound acts on their sum. |

A value an operator does not produce is reported as `not_applicable(...)`. A value it
produces but cannot separate is reported as `unavailable(...)`. Neither is ever reported as 0:

- `selective_log_odds` has no token residual, so its residual fields are not applicable.
- With `budget = shared_with_asag`, the token residual is bounded together with the ASAG
  correction. Its bounded and realized parts, its bound statistics and the ASAG correction
  alone are unavailable; `shared_correction_rms` reports the joint correction.

`bounded_rms < projected_rms` means the token bound is active, which matters most with a
small `correction_limit`. `mass_native` far below its value in an unguided run indicates
that ASAG redistributes mass away from the targets.

ASAG resolution records describe the native text partition with `text_attention_gain` and
compensation applied. Selective token gains are not part of them; the token diagnostics
report those. With `selective_log_odds`, the records' derived competition and mixture
coefficients are therefore native-partition counterfactuals: the operator itself acts on
the reweighted partition.

## Probes

### LoRA response probe

The probe needs two models: `model` with the LoRA, and `model_without_lora`, the same chain
with that LoRA removed or at strength 0. It takes `positive`, a `source_latent` (a clean
latent `x0`, for example a VAE-encoded reference image), the `guidance` configuration under
test, and optionally a second configuration `guidance_b`.

For each `σ` in `sigmas` and each of `seeds` noise seeds, it forms the frozen state
`x_t = σ·n + (1 − σ)·x0`. It runs exactly one Euler evaluation per arm and compares
denoised predictions:

```
dv_N = D(LoRA, native) − D(no LoRA, native)
dv_A = D(LoRA, guided) − D(no LoRA, guided)
R = ‖dv_A‖ / ‖dv_N‖        P = ⟨dv_A, dv_N⟩ / ‖dv_N‖²
cosine, orthogonal_ratio = ‖dv_A − P·dv_N‖ / ‖dv_N‖, interaction_ratio = ‖J‖ / ‖dv_N‖ with J = dv_A − dv_N
```

The report has per-state values, mean, standard deviation, minimum and maximum across states
for stability, the guidance call counts, and the number of model evaluations,
`states × (2 + 2·arms)`.

The guidance is installed for the selected `role`, as the Scale-Locked sampler installs it:

- that role's stage overrides apply;
- for `intermediate` and `final`, `refinement_strength_scale` applies;
- the role's sigma window and stage scopes are opened, so the one evaluation per state is
  guided.

Resolution compensation relative to the planner needs the planner's image-token count.
For `role = planner` the probe uses the source latent's own count. For a refinement role,
set `planner_tokens` to the run's planner count; without it, such a configuration is
rejected. Operator ramps over the `pass` domain evaluate at the start of the pass (`u = 1`),
because the probe's pass has one step.

How to read the results:

- **R < 1 or P < 1:** the guidance attenuates the LoRA's velocity response at those states.
- **R and P near 1 for a token-guided arm while the baseline arm is below 1:** the token arm
  restores the response.
- **`v_LA − λJ`:** reported as a research oracle magnitude only. It is not a usable operator,
  because it needs the LoRA-free evaluation at every step.

These are response measurements, not likeness measurements.

The positive conditioning is held fixed across arms. A LoRA's text-encoder part
(`strength_clip`) is therefore not part of `dv`. Only the diffusion-model patches are
measured.

### Contextual localization probe

The probe compares the semantic conditioning with its counterfactual. Rows are aligned by a
longest-matching-subsequence alignment of the two token sequences (`difflib`, without its
junk heuristic). Unchanged text between several edits stays aligned, and edited rows have no
counterpart. The alignment uses the token sequences only, not the recorded edit offsets, so
with repeated identical phrases it can pair an occurrence with a different but identical
one. Each row is labelled `before_first_edit`, `between_edits`, `after_last_edit` or
`edited`, and the summary averages per label. For each aligned row it reports the relative
difference in two places:

- in the text-encoder output;
- after the DiT's `txtfusion` and `txtmlp` text adapter, which is bidirectional.

Qwen's causal attention leaves rows before the first edit unchanged in the encoder output,
so the difference there is 0, up to kernel numerics. Any spread before the edit appears only
after the adapter.

Large differences on rows away from the target mean the edit changes how those rows are
represented. That is a representation measurement, not causal importance. It does not show
that guiding those rows would improve likeness, but it marks where a counterfactual concept
contrast (arm E below) acts beyond the target rows.

## A/B protocol

The protocol is designed to separate correctness from image quality. Fix everything except
the arm under test:

- model, every LoRA and its strengths (except arm B), prompt, seed and resolution;
- sampler and steps;
- the ASAG configuration, including `execution`. Set it explicitly, for example
  `partitioned_int8`, in every arm, so that arm A does not run a different attention
  execution than the token arms. The Token Guidance node's own `execution` is ignored when
  an ASAG configuration is connected;
- the Semantic Text Encode node: use it for every arm, so all arms share the same positive.
  Its encoding is identical to `CLIPTextEncode`.

| Arm | Change from A |
|---|---|
| **A** | Baseline: the production ASAG configuration, for example strength 2.10 with competition on. |
| **B** | A with the LoRA's model strength at 0.70. This control shows whether reduced likeness is a LoRA-strength effect at all. |
| **C** | A plus Token Guidance, `selective_log_odds`, target group gain 1.15. |
| **D** | A plus Token Guidance, `independent_residual`, gain 1.15, `budget = independent`. |
| **E** | A plus the counterfactual (`counterfactual = remove`, target group) as `concept_conditioning`, with `concept_strength = 0.25`, `concept_decomposition = independent`, `concept_content_strength = 1.0`, `concept_competition_strength = 0.0` (content-only) and `correction_budget = independent`. |

After the arm comparison, run the sweeps:

- token gain 1.05 / 1.10 / 1.15 / 1.25 for arms C and D;
- concept strength 0.25 / 0.50 / 0.75 for arm E.

For a first planner-focused comparison of arms C and D, keep ASAG's own `stage_scope`
unchanged. Set only the Token Guidance node's `stage_scope = planner_only`, so the token
operator acts in the planner and nothing else changes.

Run the protocol in this order:

1. **Planner comparison.**
   - A `stage_scope` (ASAG or token) selects where an operator acts. It does not stop the
     sampler: the refinement passes still run.
   - Compare the completed planner through the sampler's `lowres_planner` output.
   - With diagnostics on, read the per-group `mass_native` / `mass_effective` / `requested_rms`, and
     `bounded_rms` of the combined residual (one target group: the group's own).
   - Run the LoRA response probe with `role = planner` for A against C, D and E. It costs
     `states × (2 + 2·arms)` single evaluations and runs no refinement.
   - A cheaper planner-only sampling run would have to stop after the planner while keeping
     its sigma trajectory identical to the full run's. These nodes do not provide that, so
     planner images come from full runs.
2. **Full pipeline:** the same arms, judged on the final output.
3. **Downstream refinement (for example Kandinsky):** pass every arm's output through the
   same downstream stage and compare all arms there too. The token operators act in Krea 2
   only, and the downstream stage processes their outputs like any other.

Results to record per arm:

- seeds and identical settings;
- the run summary line, including executions, token calls, token kernel launches and the
  diagnostics;
- probe R/P/cosine mean ± std;
- likeness and prompt adherence, judged blind across arms on several seeds.

A larger response magnitude is not the goal. The synthetic fixture in the smoke test shows a
LoRA response that grows in magnitude while changing direction (cosine about 0.65). A gain
that raises R without raising cosine and P, or without likeness improvement, or with loss of
prompt adherence, does not pass. Neither does an arm whose `total_rms` differs from A mainly
because of a changed execution.

## What is and is not verified

**Verified by tests (CPU, FP64 references and the real ComfyUI Krea 2 transformer at tiny
size).** The integration tests use the real Krea 2 Qwen tokenizer, but a deterministic
stand-in for the text encoder: per-token synthetic features, not Qwen3-VL. The LoRA
response test patches one attention weight with random values; it does not use a trained
LoRA or DoRA. Tests cover:

- The selective rewrite equals dense FP64 attention with additive key bias, for single,
  multiple, attenuating and whole-partition groups. This holds jointly with
  `text_attention_gain` and compensation, and at scaled weights.
- The neutral configuration and out-of-window evaluations are bitwise identical to the same
  ASAG configuration without token guidance, within one build, with `partitioned` execution.
  This is not a comparison against an earlier release. `execution = auto` outside the token
  window resolves its route without token guidance; this is checked on the execution
  resolver.
- The composed attenuation floor, the per-group diagnostics and their availability markers,
  the separately bounded ASAG contrasts (bitwise against the unmeasured arithmetic, exact
  delivered attribution), streamed group partitions (equal to one launch per group, with
  launch counts), the probe's role-specific installation, and counterfactual provenance
  (modified tensors and foreign positives rejected).
- The residual matches its formula; a unit gain gives zero; the bound holds; shared and
  independent budgets differ.
- Target resolution on the real Krea 2 tokenizer covers:
  - subword spans, repeats and first-occurrence selection;
  - case and whole-word matching;
  - rejection of neighbour-merged, special and template tokens;
  - rejection of stale prompts, tensors and lengths.
- Counterfactual edits, stage-scope composition in the Scale-Locked sampler, probe execution
  and call counts, edit-aware alignment with a repeated trigger, and the example workflow's
  inputs against the node schemas.

**Not verified:**

- GPU runtime overhead, including the launch overhead of the group partitions and the best
  `partition_chunk_mb`.
- `partitioned_int8` together with token guidance on GPU. The INT8 image partition is shared
  unchanged and was qualified on its own.
- Image quality and LoRA likeness. Any claim that an arm improves likeness is a hypothesis
  until the protocol above has been run.
- Whether the attention mass of the target tokens is the dominant carrier of a LoRA's
  identity. The localization probe and arm E test this.
