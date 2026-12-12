# Krea 2 prompt weighting (selective semantic guidance)

Prompt weighting gives chosen phrases of a Krea 2 prompt their own attention-odds
multiplier inside the image-query attention of the DiT. It is the production interface of
the `selective_log_odds` operator described in
[Krea 2 selective semantic guidance](krea2-semantic-guidance.md), which also documents the
research nodes, the independent residual operator, the probes and the A/B protocol.

- [Ordinary use](#ordinary-use)
- [What a weight means](#what-a-weight-means)
- [Inline syntax](#inline-syntax)
- [Groups, gains and precedence](#groups-gains-and-precedence)
- [Per-group schedules, stages and blocks](#per-group-schedules-stages-and-blocks)
- [Mass policies](#mass-policies)
- [Execution: exact equal-gain partitions](#execution-exact-equal-gain-partitions)
- [Diagnostics](#diagnostics)
- [Provenance](#provenance)
- [Reference configuration](#reference-configuration)
- [Compatibility and migration](#compatibility-and-migration)
- [Qualification protocol](#qualification-protocol)
- [Adaptive guidance: assessment](#adaptive-guidance-assessment)
- [What is and is not verified](#what-is-and-is-not-verified)

## Ordinary use

1. Encode the prompt with **Krea 2 Weighted Prompt Encode (Scale-Locked)** and annotate
   the phrases to weight:

   ```
   (ohwx_person:4), short brown hair, (overcast light:2), winking, (sharp focus:1.5)
   ```

2. Connect its `conditioning` output both to the sampler's `positive` input and to
   **Krea 2 Prompt Weighting (Scale-Locked)**. Connect your **Krea 2 ASAG Settings** to its
   optional `asag` input.
3. Connect the Prompt Weighting output to the sampler's `asag` input and generate.

The Weighted Prompt Encode node removes the annotations and encodes the clean prompt
exactly as `CLIPTextEncode` would. The conditioning tensor is therefore identical to the
unweighted prompt's. The weights act only through the Prompt Weighting node.

A prompt without any weighted phrase is valid. This happens, for example, when a wildcard
expansion contains no annotation. Weighted Prompt Encode then marks its output as an
intentionally unweighted prompt. Prompt Weighting passes its `asag` input through unchanged:
the generation is exactly the one without Prompt Weighting. The same happens when every
weighted group has gain 1.

Prompt Weighting still rejects:

- conditioning that does not come from a weighted or semantic encoder, such as a plain
  `CLIPTextEncode` output;
- `group_overrides` that name groups the prompt does not contain.

An example API workflow is
[`workflows/krea2-prompt-weighting.api.json`](../workflows/krea2-prompt-weighting.api.json).
Its model, LoRA and reference-prompt names are placeholders.

## What a weight means

ComfyUI's Krea 2 text encoder disables conventional prompt weighting. Writing
`(word:1.3)` into a plain `CLIPTextEncode` prompt only adds the parentheses and the number
as text. The weights described here are a different mechanism.

A gain `g` on a group adds `log g` to the attention logits of that group's text keys, for
image queries, in every guided block. Embeddings are not scaled; the text encoder's output
is unchanged.

Within the positive text partition, the group's attention odds against the other text keys
are multiplied by `g`:

- `g = 1` is neutral. The group adds no partition, and its tokens behave exactly as
  unweighted text.
- `g > 1` reinforces the group. `g < 1` attenuates it.
- The supported gain range is `[2^-8, 2^8]` = `[0.00390625, 256]`. A gain is always
  positive; `0` is not a gain (it would be an infinite logit offset) and is rejected.
- The composed per-block log-odds offset `|w · m · log g|` is limited to 30 nats (the ASAG
  log-odds cap), for example strength 8 with a block multiplier of at most 5.

**Signed strength.** The same operator can be written as a signed strength `s`, with
`g = 2^s`:

| strength `s` | gain `g` | effect on the group's attention odds |
| --- | --- | --- |
| `0` | `1` | neutral |
| `+1` | `2` | doubled |
| `-1` | `0.5` | halved |
| `+4` / `-4` | `16` / `0.0625` | ×16 / ÷16 |
| `+8` / `-8` | `256` / `0.00390625` | the supported limits |

Strengths range over `[-8, 8]`. Equal steps of strength are equal steps of log-odds in either
direction, so `+2` and `-2` are symmetric. A strength is never read as a gain or the other way
round: a gain is written without a sign, a strength always with one (`+2`, `-1.5`, `+0`).
Diagnostics report each group's requested value as written, the canonical `log g` and the
effective per-block log gain.

Weights are relative within the text partition and coupled through the softmax. Raising one
group lowers the share of every other text token, including unweighted ones. Text tokens are
contextual: a token's key already carries information about its neighbours. Groups are
therefore not independent controls, and a weight does not guarantee adherence. A phrase that
already renders correctly needs no weight; weight deficient phrases rather than everything
desirable.

## Inline syntax

The text is first normalized to Unicode NFC. Grammar:

```
prompt     := ( literal | escape | annotation )*
escape     := "\(" | "\)" | "\:"           -> the literal character
annotation := "(" body ":" value [ "@" name ] ")"
value      := gain | strength
gain       := number                       attention-odds gain, 1 = neutral
strength   := ( "+" | "-" ) number         signed strength s, gain 2^s, 0 = neutral
number     := digits [ "." digits ] | "." digits
name       := letters, digits, "_" or "-"
```

- **Value.** The value is the text after the last unescaped `:` of the body, so a phrase may
  contain colons: `(ratio 16:9 frame:2)`. Write `\:` for a colon that must not separate a
  value. `(cat:2)` is gain 2; `(cat:+2)` is strength +2 (gain 4); `(cat:-2)` is strength -2
  (gain 0.25).
- **Whitespace.** Leading and trailing whitespace inside the parentheses stays in the clean
  prompt but is not part of the weighted span.
- **Occurrences.** Each annotation weights exactly the occurrence it encloses. In
  `(red hair:2), a woman with red hair, (red hair:0.5)`, the middle `red hair` is not
  weighted. The first gets gain 2 and the last 0.5.
- **Literal parentheses.** Write them as `\(` and `\)`. They appear as `(` and `)` in the
  clean prompt, as ComfyUI's tokenizer would produce them. Any other backslash is literal.
  An emoticon such as `:)` is an unbalanced parenthesis and must be written `:\)`.
- **Rejected input.** The following are rejected with a precise error, never interpreted
  silently:
  - parenthesized text without a gain, such as `(cat)`;
  - nested annotations;
  - unbalanced parentheses;
  - an empty phrase;
  - a malformed value or name, a gain outside `[2^-8, 256]` (including `0`), or a strength
    outside `[-8, 8]`;
  - one `@name` with two different gains (a strength `s` counts as gain `2^s`);
  - an annotation boundary that joins a combining character to its neighbour.
- **Token boundaries.** Selected tokens must be fully covered except for whitespace.
  A shared punctuation-only token (excluding connector punctuation such as underscores)
  is omitted from the occurrence's guided rows without changing the prompt. The report
  lists `omitted_shared_punctuation_rows`. A span with no selectable rows, a span that cuts
  through a word or symbol token (for example `(ohw:2)x_person`), or groups that share
  selected rows are rejected.
- **Template.** Chat-template and special tokens are never selected.

Annotations are parsed from the text the node receives. Dynamic-prompt `{a|b}` choices and
upstream wildcard or prompt-manager nodes have therefore already been expanded. A
prompt-manager node can feed the `text` input directly.

**Wildcards.** An annotation around a wildcard reference, such as
`(__positions__:3@action)` in the wildcard template, weights exactly the expansion the
wildcard processor wrote in its place. Connect the processor's `wildcard_provenance` output
to the encoder's `wildcard_provenance` input, next to its processed text (directly or
through the supported deterministic core routing nodes documented below). With the record
connected, the expansion's own characters are data: a `(`, `)` or `:` inside an expanded
value is literal text, never annotation syntax. If the record contains any untraceable
expansion (unknown output boundaries), inline parsing is rejected even if that wildcard is
not a target: its output cannot be distinguished safely from annotation syntax. Use traceable
wildcard syntax or Semantic Text Encode with inline weights disabled. Without a record,
characters are parsed as syntax and may be rejected. See
[Wildcard targets](krea2-semantic-guidance.md#wildcard-targets).

## Groups, gains and precedence

An annotation without `@name` forms a group of its own. Its name is the phrase in
lower-case ASCII letters and digits joined by `_`, with accents transliterated, at most 40
characters: `(red hair:2)` is group `red_hair`. A name already in use gets the next free
suffix `_2`, `_3` and so on.

Generated names are unique across:

- explicit `@name`s;
- explicit target groups of the same encoder;
- every other generated name.

So `(red dress:2), (red dress:3), (red dress 2:4)` gives `red_dress`, `red_dress_2` and
`red_dress_2_2`. Annotations with the same `@name` form one group and must share its gain.
Group names appear in diagnostics and are what `group_overrides` refers to.

**Krea 2 Semantic Text Encode** also accepts inline annotations when its optional
`inline_weights` is on. Its explicit `targets` remain available and keep their
established matching:

- every whole-word occurrence, or the first only;
- matched in the clean prompt.

Explicit and inline groups may be combined, including shared whole-token rows. Each
shared row receives the sum of the groups' effective log gains (equivalently, the product
of their effective gains), computed after the individual schedules. Partial-token
alignment checks remain unchanged. See [overlapping groups](krea2-semantic-guidance.md#overlapping-groups).

The value of a group comes from exactly one source, in this order:

1. An explicit group control: `group_gains` or `group_strengths` (Token Guidance), or a
   `gain=` or `strength=` key in `group_overrides`. A group may be named in only one of them.
2. The group's inline annotation, as written (gain or strength).
3. The Token Guidance node's default: `strength` when it is not 0, else `gain`. Setting both
   `gain` other than 1 and `strength` other than 0 is rejected. Prompt Weighting uses 1.

## Per-group schedules, stages and blocks

The shared controls (`stage_scope`, `sigma_start`, `sigma_end`, `schedule`, `blocks`) are
inherited defaults. `group_overrides` changes them for individual groups, one line per
group:

```
skin: stage=refinement_only
framing: sigma_start=1 sigma_end=0.6
facial_detail: schedule=linear_rise blocks=14-27
identity: gain=3
hair: strength=-2
```

**Keys.**

- `gain`, or `strength` (one of them per group).
- `coefficient`: the signed residual coefficient, only with `mode = independent_residual`
  and `residual_parameterization = signed_coefficient` (Token Guidance).
- `stage`: a token stage scope. `inherit` means ASAG's `stage_scope`.
- `sigma_start`, `sigma_end`: absolute flow sigmas, the same domain as ASAG's window.
- `schedule`: one of ASAG's sigma schedules.
- `blocks`: ASAG block-selection syntax, without spaces. Block multipliers allowed.

Unknown keys, repeated keys or groups, and groups that are not guided are rejected.

**Effective gain.** At an evaluation with sigma `σ`, in block `b`:

```
log g_effective = w_k(σ) · m_k(b) · log g_k
```

- `w_k` is the group's sigma-schedule weight: 0 outside its window.
- `m_k` is its block multiplier.

Outside its stage scope, its window or its blocks, a group's effective gain is exactly 1, and
it adds no partition.

**Stages.**

- A group may act in a pass where other groups do not.
- A pass that no ASAG scope selects, but some group does, runs with every ASAG operator
  neutral, as before.
- Stage restriction builds a new configuration per pass; nothing shared is mutated.

**Absolute sigma.** The sigma controls are absolute flow sigmas, not stage-relative progress.
Refinement passes start at their own (lower) sigmas, so a window `[1, 0.6]` does not act in a
refinement pass that starts at 0.35. Stage-relative scheduling is not provided.

**Hot path.**

- No sigma is read per block.
- A sigma is read only when some window is partial or some schedule is not constant, or with
  diagnostics or provenance on.
- The per-row sigmas of an evaluation are read once into a snapshot stored in that
  evaluation's `transformer_options`, keyed by the sigma tensor. Every reader that receives the
  same options dict shares the snapshot: the window and schedule checks, the token weights,
  diagnostics and provenance.
- A reader that receives a different options dict, or a different sigma tensor, reads again.
  For example, a forecaster's regime query may arrive with its own options. A snapshot is never
  served across evaluations.
- Each block's execution partitions are cached per (slot weights, group block multipliers):
  a constant configuration builds them once.
- The plan cache holds at most 512 entries. Union row-index tensors are cached per (member
  groups, device). The number of distinct unions is bounded by the subsets of the active groups
  that occur, so it is small in practice but not capped.

**Spectrum.** The forecaster regime of an evaluation carries one weight per distinct
(window, schedule) of the active groups, as `("token", w_1, ..., w_n)`. A forecast never
shares history across evaluations whose weights differ. Gains, block plans, mass policy and
consolidation are fixed per installed pass. The regime of a configuration with one shared
window is `("token", w)`, unchanged from earlier versions.

## Mass policies

The selective rewrite changes two quantities of the positive text partition. With
`T, L_T` the native text output and log-sum-exp, `H_k, L_k` a group's, and
`r_k = exp(L_k − L_T)`:

```
S     = 1 + Σ_k (g_k − 1) r_k
T'    = (T + Σ_k (g_k − 1) r_k H_k) / S      (mixture within the text partition)
L'_T  = L_T + log S                          (total text log-mass)
```

`mass_policy` selects which of them replace `(T, L_T)` before ASAG:

| `mass_policy` | Text mixture | Text log-mass | Meaning |
|---|---|---|---|
| `coupled` (default) | `T'` | `L'_T` | The selective log-odds rewrite: dense attention with `log g` on the group keys. |
| `preserve_text_mass` | `T'` | `L_T` | Semantic redistribution only. |
| `mass_only` | `T` | `L'_T` | Control: the change of text-versus-image mass alone. |

**Downstream.** Everything downstream uses the selected pair:

- `text_attention_gain` and resolution compensation, added to the log-mass;
- the baseline mixture `B`;
- every ASAG contrast and competition coefficient (reference partitions are compared
  against the selected `L`);
- correction normalization and projection.

Reference streams, reference conditioning and text-query rows are unchanged.

`preserve_text_mass` keeps the text partition's local log-mass at the frozen attention state
of each block. It does not hold attention mass, composition or the ASAG trajectory fixed
downstream: later blocks see hidden states changed by earlier ones.

`mass_only` does not read the group outputs, but the partitions are still computed. Their
log-sum-exps are needed.

Mass policies apply to `selective_log_odds` only. `independent_residual` leaves the text
partition unchanged and rejects them. A continuous interpolation `L_T + α(L'_T − L_T)` is
not provided. The three discrete policies are the controls needed to tell the two effects
apart.

## Execution: exact equal-gain partitions

Each guided block computes the native text partition and the image partition once, plus one
partition per active weight class: image queries over the class's text keys. Groups whose
effective log gains are equal as floating-point numbers, in the block and evaluation, form
one class. Its partition runs over the union of their keys, with rows in prompt order. This
is `consolidation = exact_equal_gain`.

| Node | `consolidation` default |
|---|---|
| Prompt Weighting | `exact_equal_gain` (advanced optional input) |
| Token Guidance | `off`: the established per-group execution, until GPU parity is qualified |

Two disjoint groups with one gain `g` contribute `(g − 1)(r_a H_a + r_b H_b)`. That equals
`(g − 1) r_u H_u` for their union `u`, so the operator is the same. Groups are never merged
by tolerance:

- schedules that diverge give separate partitions;
- schedules that meet at an evaluation share one;
- neutral groups (effective gain 1) get none.

`consolidation = off` runs one partition per group for disjoint groups, or per active membership
region for overlapping groups. It reproduces the per-group execution of
earlier versions bitwise. Small rounding differences can grow through a nonlinear sampling
trajectory. Qualify the image-level parity of the two settings on the real model before
relying on it: see the [qualification protocol](#qualification-protocol), arms B and C.

The union changes floating-point summation and kernel output rounding, so consolidated and
per-group outputs agree to rounding, not bitwise. Measured differences:

- FP32 on CPU, 16-bit tiny-model runs: up to `≈ 8e-6` on outputs of magnitude 15;
- per-partition kernel outputs in BF16: about `1e-2` in the test suite.

The same applies to `independent_residual`, whose residual is linear in the same terms.

Partition spans are sized from the number of executed partitions. The run summary
reports:

| Counter | Meaning |
|---|---|
| `token_guided_calls` | guided blocks |
| `token_partition_calls` | logical group partitions (active groups × guided blocks) |
| `token_execution_partitions` | executed partitions (weight classes × guided blocks) |
| `token_query_spans` | partition spans (one launch per executed partition each) |
| `token_kernel_calls` | attention launches of the partitions (also in `partition_attention_calls`) |
| `token_span_bytes_max` | largest span of partition outputs and LSEs, in bytes (no kernel workspace) |

### Launch arithmetic of a representative planner

This is arithmetic from the model geometry and the span rule, not a timing measurement.

**Assumptions.**

- Krea 2: 28 blocks, 48 heads of dimension 128.
- A 1152×1728 planner has 7,776 image tokens.
- A 16-bit output costs 12,480 bytes per query, partition and batch row (with its FP32
  LSE).
- The span is the largest multiple of 682 queries (the correction chunk) within
  `partition_chunk_mb`.

**At 256 MiB, per guided block:**

- Eight separate partitions fit 2,046 queries per span: 4 spans and 32 launches.
- Three classes fit 6,820 queries per span: 2 spans and 6 launches.

**Ten planner evaluations of eight active groups in three gain classes** therefore need
8,960 launches per group but 1,680 consolidated. The tiny-model tests confirm the counting
rule. GPU time saved has not been measured: launch count is not wall time, and the union
partitions are wider.

## Diagnostics

`diagnostics` stays off by default. It never changes the executed partitions: the
diagnostics-on output is bitwise the diagnostics-off output.

Per (evaluation, block) it accumulates FP64 device sums, read once per entry after the pass.
The summary reports:

**Target mass.**

- `mass_native`: the weighted groups' joint mass under native attention.
- `mass_adjusted`: after `text_attention_gain` and compensation.
- `mass_effective`: their share of the text mixture ASAG receives, times the text mass it
  receives (per mass policy).

**Text-partition decomposition (selective_log_odds).**

- `text_mass_native → text_mass_adjusted → text_mass_applied`.
- `log_mass_shift_requested`: the mean `log S`.
- `log_mass_shift_applied`: 0 with `preserve_text_mass`.
- `mixture_shift_rms`: `‖T_out − T‖`, 0 with `mass_only`.

**Displacements.** `asag_rms` and `total_rms`, and the residual magnitudes of
`independent_residual`.

**Per partition.** Masses per executed partition, under its label: a group name, or `a+b`
for an equal-gain class. A class's masses cannot be split by group; use
`consolidation = off` for per-group values.

Attention mass is not semantic adherence and not causal importance. These quantities
describe the operator, not the image.

Diagnostics cost device reductions per chunk and one sigma read per evaluation. Compare
runtime only with diagnostics off.

## Provenance

`provenance` (Prompt Weighting and Token Guidance) records one generation manifest per run of
**Krea 2 Turbo Flow-Aligned Regenerate**:

- `log` writes one JSON line to the log;
- `log_and_file` also writes it atomically under `<output>/krea2_semantic_provenance/`.

A failed file write is logged as an error and does not abort the generation; the manifest is
still in the log. The manifest is written after the last pass, also when the run is then
rejected for guiding nothing.

The manifest has one run id and contains:

- **Prompts:** the clean prompt actually encoded and the annotated prompt.
- **Targets:** every group with its occurrence spans, token rows, token ids and pieces;
  conditioning fingerprints.
- **Requested configuration:** the shared guidance settings, token guidance and ASAG
  configuration before per-stage resolution, and SHA-256 fingerprints of the reference and
  concept conditioning.
- **Context:**
  - seed, steps, scheduler, regeneration mode, planner size and stage sizes;
  - the solver of each resolution role (planner, intermediate, final).
- **Implementation:** package version, the git revision of the package checkout when it is
  one, and a SHA-256 digest of the semantic-guidance sources. The digest identifies the code
  even without git.
- **Stages:** one entry per pass, in execution order, guided or not.

Each guided pass (`installed: true`) records what was executed:

- **Resolved configuration:** the stage role, the ASAG configuration and window resolved for
  the pass, and the active token groups with their stage scope, window, schedule and blocks.
- **Schedule slots:** the distinct (window, schedule) pairs and the groups in each.
- **Grid:** image- and text-token counts and the pass's sampler sigma grid.
- **Evaluations:** every native forward with its sigma and the weight of each schedule slot in
  effect. The effective gain of group `k` in block `b` is `g_k^(w_slot(k) · m_k(b))`.
- **Guided evaluations:** the guided evaluations with their ASAG weight.
- **Execution:** execution routes, attention dispatch routes, and partition and launch
  counters.
- **Request counts:** requested predictions, native forwards and the requests answered without
  a forward (`forecast_requests`, for example Spectrum forecasts).
- **Model patches:**
  - Weight patches (LoRA, DoRA and other adapters): patched-key count, strengths, and a
    SHA-256 of the patched keys, strengths and tensor shapes. Tensor contents are not
    hashed.
  - The model's `patches_uuid`.
  - Model wrappers, callbacks and transformer patches (for example ModeExplorer, ReDiverse and
    Spectrum), by the qualified names of their callables. Their own configuration is not
    inferred; their logs report it.

A pass without guidance (`installed: false`) records its role and the reason. Its sigma grid
is marked unavailable: nothing observes a pass that has no guidance installation.

The manifest is built from the values the sampler actually received. Prompt managers that
substitute text or settings at run time are therefore recorded as executed.

**Cost.** With provenance on:

- the sampler grid is read once per pass;
- each forward's sigma comes from the evaluation snapshot;
- reference fingerprints copy the (small) reference text tensors to the host once per run.

**Not covered.**

- Native `KSampler` runs with the model-patch Apply nodes produce no manifest; their per-pass
  logs remain.
- A Prompt Weighting node that passes its input through has no configuration of its own to
  record. This is the case for a prompt without weighted phrases, or with only gain-1 groups.

Image-metadata extensions commonly take the prompt from the literal `text` widget of the
node feeding the sampler's `positive` input. They take steps and seed from literal widgets of
the sampler nodes they recognise. When those values arrive through links (for example from a
prompt or state manager) or from a sampler they do not recognise, their fields stay empty.
Some extensions then drop the whole parameter block. That behaviour belongs to the extension
and is not changed by this package. The provenance manifest does not depend on it.

## Reference configuration

The following configuration is preserved as a regression fixture. The tests reproduce its
operator on the tiny native model, both from inline annotations and from explicit targets.

Prompt (inline form):

```
(frdrk_rntz:4@identity), short brown hair, green patterned sleeveless dress, long necklace,
crossbody bag, by the railing, sea and island, (overcast light:4@lighting),
(subdued lighting:4@lighting), (soft shadows:4@lighting), (winking:1@expression),
(three-quarter body:2@framing), realistic, (natural skin texture:2@skin),
(fine facial details:2@facial_detail), (detailed eyes:2@facial_detail),
(intricate fabric texture:2@texture), (sharp focus:1.5@clarity),
(natural color reproduction:2@color), (subtle tonal transitions:2@color)
```

(one line in practice). The clean prompt is byte-identical to the unannotated prompt, so the
conditioning is unchanged.

**Explicit-target form.**

- Semantic Text Encode `targets`:

  ```
  identity: frdrk_rntz
  lighting: overcast light | subdued lighting | soft shadows
  framing: three-quarter body
  expression: winking
  skin: natural skin texture
  facial_detail: fine facial details | detailed eyes
  texture: intricate fabric texture
  clarity: sharp focus
  color: natural color reproduction | subtle tonal transitions
  ```

- Token Guidance: `mode = selective_log_odds`, `gain = 1`, and

  ```
  group_gains = identity=4, lighting=4, framing=2, expression=1, skin=2, facial_detail=2,
                texture=2, clarity=1.5, color=2
  ```

**Token guidance settings.**

- window `[0, 1]`, `constant` schedule;
- `stage_scope = planner_only`, `blocks = all`;
- `projection = off`, `diagnostics = off`, `partition_chunk_mb = 256`;
- `mass_policy = coupled`.

`consolidation` is `exact_equal_gain` on Prompt Weighting and `off` on Token Guidance by
default. `off` reproduces the earlier per-group execution bitwise.

**Resolved rows** (real Krea 2 tokenizer, this prompt):

| Group | Rows |
|---|---:|
| identity | 6 |
| lighting | 7 |
| framing | 3 |
| expression | 2 |
| skin | 3 |
| facial_detail | 5 |
| texture | 3 |
| clarity | 2 |
| color | 7 |

That gives eight active groups in three gain classes:

- gain 4: 13 rows;
- gain 2: 21 rows;
- gain 1.5: 2 rows;
- expression at gain 1 is neutral.

A longer prompt, or one with repeated occurrences, resolves to more rows. The rows of any
prompt are listed in `targets_json` and in the provenance record.

**ASAG.**

- `strength = 2.1`, `text_attention_gain = 1.25`;
- `reference_mode = provided_conditioning` with the appearance-reference conditioning;
- `content_strength = 0`, `competition_strength = 1`;
- `competition_basis = continuous`, `competition_anchor = 1`;
- `normalization = correction_l2`, `correction_limit = 1`;
- window `[0, 1]`, `constant` schedule, `stage_scope = all`;
- `execution = partitioned_int8`, `anchored_fast_path = arithmetic_only`;
- `resolution_compensation = 0`.

**Scale-Locked sampler.**

- `regeneration_mode = trajectory_auto`, `stage_planning = auto_two_passes`;
- `planner_megapixels = 2`, `composition_lock_sigma = 0.40`, `max_stage_upscale = 3`;
- `first_stage_source = completed_planner_independent_noise`, `first_stage_blend = 1`;
- `first_stage_upscale = configured`, `latent_upscale_method = sesqui_wan21`;
- `first_stage_steps = 4`, `first_stage_start_sigma = 0.35`;
- `restart_stage_steps = 2`, `restart_noise = independent`;
- `highres_min_step_fraction = 0.1`;
- all lock, fidelity and detail strengths `0`;
- Euler / simple, 10 planner steps.

## Compatibility and migration

- **Node identifiers and widgets.** Existing node identifiers and widget positions are
  unchanged.
  - Token Guidance gains four widgets after `partition_chunk_mb`: `group_overrides`,
    `mass_policy`, `consolidation`, `provenance`.
  - Semantic Text Encode gains the optional `inline_weights` (off).
  - Saved workflows load with the new widgets at their defaults.
- **Defaults.** Every Token Guidance default is neutral and keeps the established execution:
  `mass_policy = coupled`, `consolidation = off`, `provenance = off`, no overrides.
  - Prompt Weighting, a new node, uses `consolidation = exact_equal_gain` by default. It is
    an advanced optional input; set `off` there for the per-group execution.
- **Extended range, strengths and routes.** Token Guidance gains optional widgets after
  `provenance`: `strength`, `group_strengths`, `selective_route` (advanced),
  `residual_parameterization` (advanced), `residual_coefficient` (advanced) and
  `group_coefficients` (advanced). Prompt Weighting gains the advanced `selective_route`.
  Weighted Prompt Encode and Semantic Text Encode gain the optional `wildcard_provenance`
  input. All default to the established behaviour:
  - Every gain value that was valid before (`[0.5, 4]`) means the same operator; numeric
    gains are never reinterpreted as strengths. Signed values in the inline grammar were
    rejected before, so no existing prompt changes meaning.
  - `selective_route = auto` evaluates every block whose effective gains are all at least
    0.5 with the established subtraction rewrite, bitwise unchanged. Only blocks with a
    smaller effective gain, which were rejected before, use log-space recombination.
  - `residual_parameterization = gain` keeps `c = g - 1`.
  - A text target that is exactly one `__name__` reference is now a wildcard target and
    needs the wildcard record; a literal `__name__` in the prompt is targeted by any phrase
    that is not only that reference.
- **Inactive stored values (Token Guidance).** Some stored values have no effect in the
  selected mode:
  - `projection = true` outside `independent_residual` with `budget = independent`;
  - a `mass_policy` other than `coupled`, or `selective_route = logsumexp`, outside
    `selective_log_odds`;
  - `residual_parameterization = signed_coefficient` outside `independent_residual`;
  - `residual_coefficient` / `group_coefficients` without `signed_coefficient`, and `gain`,
    `strength`, `group_gains` / `group_strengths` with it.

  These values are inactive rather than rejected. The node keeps them, logs them as inactive,
  and applies them again when the mode uses them. The frontend greys them out. Configurations
  built in code still reject these combinations.
- **Plain prompts.** The unannotated, untargeted path is plain native encoding. With inline
  weighting on, an unannotated prompt encodes as written, after NFC and the inline escapes.
  Parenthesized text without a gain is rejected, not passed through.
- **Diagnostics.** Per-group diagnostics are keyed by executed partition. With equal-gain
  classes, the labels join group names; set `consolidation = off` for per-group masses as
  before.
- **Semantic metadata.** It carries the clean and annotated prompt and each group's source
  and inline gain (metadata version 2).
- **Moving an explicit-target workflow to inline weights.** Replace Semantic Text Encode
  with Weighted Prompt Encode, annotate the target phrases with their gains (`@name` keeps
  the group names), and replace Token Guidance with Prompt Weighting. Set the same
  `stage_scope`. Explicit targets match every whole-word occurrence; inline annotations
  weight only the annotated ones, so annotate every occurrence that the explicit form
  selected.

## Qualification protocol

CPU tests and CI establish operator correctness, not image quality. The following protocol
qualifies image behaviour on the real model.

### Rules

- **Hold fixed:** seed, clean prompt text, LoRA coefficients, reference conditioning,
  resolution, sampler and every unrelated guidance setting, unless the arm changes it.
- **Record:** run each arm with `provenance = log_and_file`, and compare the records before
  comparing images.
- **Seeds:** use paired seeds, at least 8 per arm for a qualitative claim. Include seeds where
  the baseline succeeds and seeds where it fails.
- **Reporting:** report per-seed outcomes and their distribution, not a best example.
- **Planner first.** Compare completed planner outputs (the sampler's `lowres_planner`) first.
  They reproduce the planner geometry, model patches, schedule and guidance of the full run at
  a fraction of the cost.
- **Refinement arms** must reuse the same completed planner with
  `first_stage_source = completed_planner_independent_noise` and a fixed seed. Differences
  between independently generated planners are not refinement effects.

### Arms

| Arm | Change from the reference configuration |
|---|---|
| A | No Prompt Weighting (ASAG only) |
| B | Reference configuration, `consolidation = off` |
| C | Reference configuration (`exact_equal_gain`) |
| D | C with `mass_policy = preserve_text_mass` |
| E | C with `mass_policy = mass_only` |
| F | C with skin, facial_detail, texture, clarity, color at `stage=refinement_only` |
| G | C with skin, facial_detail, texture at `stage=final_only` |
| H | Mixed: identity and framing planner_only, lighting planner_and_intermediate, detail groups refinement_only |

What each comparison tests:

- **B vs C:** consolidation must not change images visibly. Pixel differences should be at
  rounding level. Also compare runtime and peak memory.
- **C vs D vs E:** separates the redistribution and the text-mass effects of the selective
  rewrite.
- **F, G, H vs C:** whether moving detail groups out of the planner keeps detail without
  enlarging the subject. Refinement guidance costs more launches per pass, because
  refinement grids are larger. Measure that cost.

### Single-concept panels

Run each panel against the clean prompt at gains 0.5, 1, 2 and 4, where meaningful:

| Class | Panel |
|---|---|
| Continuous lighting | bright daylight versus subdued overcast; weight one, then the other |
| Localized expression | winking; check that one eye stays open at each gain |
| Identity | the identity LoRA with matched prompt and seed |
| Framing | three-quarter versus full body; subject size and camera distance |
| Fine texture | skin and fabric phrases |
| Color | one specific color attribute, and natural color reproduction |
| Composition | subject count; duplicated anatomy |
| Interaction | the full reference configuration versus each single group alone |

### Measurements

**Prompt adherence and anatomy** (blinded preference or pass/fail per criterion):

- prompt-specific success;
- identity likeness;
- facial anatomy;
- eye state;
- subject count and duplicated anatomy.

**Image measurements:**

- subject bounding-box area and position;
- mean luminance and the luminance histogram of the subject region;
- skin and fabric detail (blinded preference);
- color fidelity.

**Costs:** wall time per pass and peak VRAM.

Global image similarity alone is insufficient, and so are attention statistics alone.

### Model-patch isolation

When the stack includes ModeExplorer feature guidance or ReDiverse, separate:

- each alone;
- both;
- a route-matched sham;
- semantic weighting on and off.

Early clean-latent previews are predictions of the clean image, not the sampling state, and
are not evidence on their own.

### Extended range, routes, signed coefficients and wildcard targets

Run in this order; each step's result decides whether the next is meaningful.

1. **Route numerics on the GPU** (planner only, one prompt, 4 seeds). With gains inside
   `[0.5, 4]`, compare `selective_route = auto` against `logsumexp`: the planner outputs must
   agree to kernel rounding (the operators are identical in exact arithmetic). Report the
   maximum and mean absolute latent difference per seed and the `token_rewrite_blocks` /
   `token_logsumexp_blocks` counters, which must show the intended route.
2. **Route cost** at the production planner and one refinement resolution, for the same
   configuration: wall time per pass and peak VRAM, `auto` (rewrite) versus `logsumexp`, with
   1, 3 and 8 active groups. The complement launch replaces the full text launch, so a
   difference beyond noise points at the recombination arithmetic or the complement gather.
3. **Strength sweep** per single-concept panel class (above): strengths `-8, -4, -2, -1, 0,
   +1, +2, +4` on one group, 8 paired seeds. Record per seed whether the concept is present,
   and the subject measurements. Expected shape: monotone presence with strength, with
   saturation; a non-monotone step or a collapse of unrelated content marks the usable range.
   Compare `-1`/`+1` with gains `0.5`/`2` from the earlier protocol: identical configurations,
   identical images.
4. **Signed residual coefficients** (`independent_residual`, `budget = independent`):
   coefficients `-1, -0.5, 0, 0.5, 1` on one group against the selective strengths of step 3
   with matched effect size. Report whether a negative coefficient removes the concept more
   locally than a negative strength (fewer changes outside the subject region).
5. **Wildcard targets.** One template with two wildcards and a literal copy of a possible
   value elsewhere in the prompt; 16 queue items in `populate` mode. For each item, check in
   `targets_json` that the selected rows are the expansion's rows (not the literal copy), then
   weight the wildcard group at strength `+2` and `-2`. Save one item's workflow, reload it
   and queue it in `reproduce` mode: the record and `targets_json` must be identical and the
   image bitwise equal.
6. **Bidirectional competition** (`selective_log_odds`, one desired group and one competing
   group in the same prompt, for example two attributes that compete for one region). Arms,
   as gains (desired, competitor):

   | Arm | Desired | Competitor |
   | --- | --- | --- |
   | Native | 1 | 1 |
   | Amplification | 4 | 1 |
   | Attenuation | 1 | 0.25 |
   | Combined | 4 | 0.25 |
   | Strong combined | 4 | 0.0625 |

   Run every arm under `mass_policy = coupled` and `preserve_text_mass`, 8 paired seeds. Score
   per image whether the desired attribute is present, whether the competitor is suppressed,
   and whether unrelated content changed. The question is whether attenuating the competitor
   reaches the desired outcome with less collateral change than amplifying the desired group
   alone, and whether the two compose (Combined better than either). The Strong combined arm
   uses the log-space route; compare its collateral change with Combined.

## Adaptive guidance: assessment

An automatic controller that chooses gains per concept would need a signal that predicts
whether a concept is under-expressed in the image. None of the available measurements has
been shown to do that.

**Candidate signals, and why none is reliable yet:**

- **Target attention mass, native or effective.** It describes the operator, not the
  image. A phrase can render correctly at low mass and fail at high mass. A controller that
  equalizes mass would amplify everything already well represented.
- **Mixture displacement and log-mass shift.** Same objection: they measure the cause, not
  the effect.
- **Contextual localization and LoRA-response probes.** These are offline measurements at
  frozen states. They indicate where an intervention acts, not whether the image needs it.
- **External image scoring** (detectors for eye state, subject count, face similarity to a
  reference). These measure outcomes. They need a decoded image per adjustment, so they
  suit offline gain search, not in-loop control.

**Evidence required.** A causal link, across seeds and prompts, between a signal measured
during sampling and the image outcome. The signal must predict, before the gain changes,
which concept will fail.

**Minimal discriminating experiment.**

- For one concept class (expression or subject count), record per-evaluation group masses
  for 32 paired seeds at gain 1.
- Score the decoded images for that concept.
- Test whether any planner-time mass statistic separates failing from succeeding seeds
  (AUC > 0.75), and whether it still does at a second prompt.

Without such a signal, adaptive guidance is deferred. No production heuristic is provided.

## What is and is not verified

**Verified by tests.** The tests run on CPU against FP64 references, the real Krea 2
tokenizer, and the real ComfyUI Krea 2 transformer at tiny size with a stand-in text
encoder.

- **Inline grammar.** Spans, names, escapes, decimal gains, signed strengths and NFC; every
  rejection listed above.
- **Extended range.** Log-space recombination equals dense FP64 attention with additive key
  bias for gains `2^-8` to `2^8`, several groups, batches and heads, every mass policy,
  BF16/FP16/FP32 partition outputs, query chunks, empty complements and joint text-image
  outputs; equal-gain unions agree. On a fixture where the guided keys hold nearly all text
  mass, the subtraction rewrite's error grows with attenuation (above 1 at gain `2^-8` with
  BF16 partition outputs, non-finite at an effective log offset of -30) while log-space
  recombination stays at partition-dtype rounding. On the real Krea 2 transformer (tiny, CPU)
  strengths -6/+3, a composed log offset of -20.8 and the forced route match dense FP64
  attention to 1e-5, with one complement launch per guided block.
- **Strengths and coefficients.** `2^s` mapping, bounds, inline and override forms, request
  reporting; the signed residual coefficient against its formula, `c = g - 1` against the
  gain form (also on the native runtime), zero coefficient bitwise neutral.
- **Wildcard targets.** See
  [Wildcard targets](krea2-semantic-guidance.md#wildcard-targets).
- **Real-tokenizer resolution.** Equivalence of the clean prompt with native encoding.
  Occurrence-specific spans for repeated phrases with different gains. Unicode and escape
  handling. Mid-token spans rejected. Inline/explicit coexistence and overlap composition.
  Equal rows for the inline and explicit forms of the reference configuration.
- **Equal-gain unions.**
  - Union partitions equal separate group partitions for every mass policy, in FP64, FP32,
    BF16 and FP16 partition dtypes.
  - Equal to dense attention with additive key bias, including mixed amplification and
    attenuation.
  - The partition builder merges only exactly equal effective gains, excludes neutral and
    out-of-window groups, and follows block multipliers.
- **Mass policies.** Each policy against dense references. The policies differ on the native
  runtime, and their diagnostics are consistent.
- **Per-group configuration.** Override parsing, inheritance, per-group windows and stages,
  per-role restriction without mutation, the per-group composed log-odds bound, and per-window
  forecaster regimes.
- **Bitwise equalities.**
  - The inline and explicit forms of the reference configuration give bitwise equal sampled
    outputs.
  - `consolidation = off` is bitwise equal to the per-group implementation it replaces. This
    was checked once against the previous revision; within one build, CI checks agreement of
    `exact_equal_gain` with `off` to rounding.
  - Diagnostics and provenance do not change the output.
- **Counters and records.** Launch and span counters, the evaluation sigma snapshot (one host
  transfer per evaluation and tensor), and the generation manifest (contents, pass order,
  passes without guidance, atomic file).
- **Through the Scale-Locked sampler** (`trajectory_auto`, `auto_two_passes`):
  - several independent group windows with the planner as the only guided stage, both
    token-only and with ASAG restricted to the planner;
  - the neutral paths (no weighted phrase, all gains 1) bitwise equal to the run without
    Prompt Weighting;
  - rejection of foreign conditioning and of overrides without groups;
  - globally unique generated group names;
  - inactive stored values on Token Guidance.
- **With Spectrum** (turbo preset):
  - a constant configuration forecasts;
  - two windows reset the forecaster history where a slot weight changes;
  - a sigma-varying slot is never forecast.
- **With ModeExplorer and ReDiverse** (ModeExplorer test fixtures, Spectrum, planner-only
  weighting with three schedule slots):
  - ModeExplorer feature guidance completes its trace;
  - the ReDiverse adapter adapts its evaluation;
  - Spectrum stays qualified without fallback;
  - token guidance acts in the planner;
  - guided-call accounting holds with the companions' auxiliary forwards;
  - the manifest names the companions' wrappers.

**Not verified:**

- GPU runtime and memory of consolidated versus per-group execution, and of refinement-stage
  weighting at production resolutions.
- `partitioned_int8` together with token guidance on GPU.
- GPU runtime of the log-space route (one complement launch replaces the full text launch;
  the per-chunk recombination adds a `logsumexp` over the partitions and one weighted sum).
- Any image-quality effect of strengths beyond the former `[0.5, 4]` range or of signed
  residual coefficients.
- Any image-quality effect of the mass policies, per-group stages or consolidation. The
  protocol above defines the tests.
- Behaviour of the frontend helper that greys out inapplicable Token Guidance controls, in a
  running ComfyUI frontend. It is display-only.
- The real Krea 2 text encoder (the tests use the real tokenizer with a stand-in encoder),
  real DoRA weights and real identity conditioning.
