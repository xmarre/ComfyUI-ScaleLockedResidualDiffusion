# Krea 2 token guidance: wildcard targets, signed strengths and extended range

## New

- **Overlapping semantic groups.** Whole-token rows may be members of multiple groups.
  Runtime partitions are disjoint membership regions: selective log gains add, and
  independent residual coefficients add, after the individual schedules and block
  multipliers. Exact cancellations are neutral. Composed limits are checked before
  sampling, diagnostic masses count each key once, and the original disjoint-group
  path remains unchanged. This also applies to nested wildcard references and
  explicit/inline group intersections.

- **Wildcard targets.** A target phrase that is exactly one wildcard reference
  (`action: __positions__ | __gestures__ | relaxed posture`) selects the tokens of that
  wildcard's expansions in the prompt. Semantic Text Encode and Weighted Prompt Encode take
  an optional `wildcard_provenance` input: the expansion record of the wildcard processor
  that produced the prompt (format `wildcard_provenance` v1, bound to the processed text by
  its SHA-256). Expansions are located from the record, never by text search or by
  re-expanding the wildcard. Stale, foreign, edited and corrupt records are rejected.
  The encoder binds the record to its producer in the executed graph, including verified
  core string primitives, previews, statically selected switches and deterministic literal
  concatenation. It checks the original region against the record and remaps expansion spans
  for prefixes. Identical text from another processor cannot borrow its record; arbitrary
  text rewrites and unknown selectors are rejected. A reference with any occurrence the
  processor could not locate is rejected as a whole. Inline weights on a reference,
  `(__positions__:3@action)`, weight its expansion; with the record connected, the
  expansion's characters are never annotation syntax, and an annotation value or `@name`
  supplied by an expansion is rejected. Inline parsing also rejects any untraceable
  expansion in the record: without output boundaries it cannot guarantee data isolation.
- **Replay** (with the companion Impact Pack change): Impact Wildcard Processor stores the
  record of each queue-time population in the node and the saved workflow, and submits it in
  `fixed` / `reproduce` mode; a reloaded workflow reproduces the same target rows, and an
  edited `populated_text` invalidates the stored record. Live population feedback is
  client-scoped and bound to the latest submission of the originating node; text and record
  are applied together. Foreign, superseded or edited state is not overwritten.
- **Signed strength.** A group's attention-odds gain can be written as a signed strength `s`,
  gain `2^s`, neutral 0: inline `(phrase:+2)` / `(phrase:-1.5)`, `strength=` in
  `group_overrides`, Token Guidance `strength` and `group_strengths`.
- **Extended range.** Gains `[2^-8, 2^8]` (strengths `[-8, 8]`) in both modes. The composed
  per-block offset is limited by the ASAG log-odds cap (30 nats).
- **Log-space selective recombination.** `selective_log_odds` blocks with an effective gain
  below 0.5 (or every block with `selective_route = logsumexp`) are evaluated as an exact
  log-space recombination of the guided partitions and their complement, without the
  cancellation of the subtraction rewrite. Same launch count per block; route chosen on the
  host.
- **Signed residual coefficients.** `independent_residual` with
  `residual_parameterization = signed_coefficient` takes the residual coefficient `c` directly
  (`residual_coefficient`, `group_coefficients`, `coefficient=`), `[-8, 8]`, neutral 0.
- Diagnostics: route block counts, complement launches and empty complements; requested
  values as written (gain, strength or coefficient) next to the canonical log gain; wildcard
  expansions per occurrence in `targets_json` and the log.

- **Shared punctuation boundaries.** An indivisible token made only of punctuation
  (excluding connector punctuation) and whitespace is omitted from a target occurrence
  if it crosses that occurrence's boundary. Prompt text, provenance spans and all
  independently selectable rows remain unchanged. The omitted row is reported;
  neighboring words, symbols, and empty selections still fail closed.

## Compatibility

- Every previously valid gain keeps its operator; with `selective_route = auto` the blocks
  that were valid before run the same arithmetic (bitwise). Numeric gains are never read as
  strengths; signed inline values were rejected before.
- New widgets are optional and appended; saved workflows load with neutral defaults.
- The plan-time rejection of a composed attenuation below 0.5 is removed; such blocks use
  log-space recombination.
- A target phrase that is exactly one `__name__` reference is a wildcard target and needs the
  record.
- Semantic Text Encode and Weighted Prompt Encode declare the hidden `PROMPT` and `UNIQUE_ID`
  inputs (producer binding). ComfyUI then includes the node id in their cache key, so two
  identical encoder nodes in one graph no longer share one cached result.

## Not verified

- GPU runtime of the log-space route at production resolutions.
- Image-quality effects of strengths outside the former `[0.5, 4]` range and of signed
  residual coefficients.
- Frontend behaviour of the stored record (hidden widget, feedback, save and reload) in a
  browser; the queued-execution test models the frontend's serialization.
