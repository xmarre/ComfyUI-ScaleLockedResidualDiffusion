# Krea 2 token guidance: wildcard targets, signed strengths and extended range

## New

- **Wildcard targets.** A target phrase that is exactly one wildcard reference
  (`action: __positions__ | __gestures__ | relaxed posture`) selects the tokens of that
  wildcard's expansions in the prompt. Semantic Text Encode and Weighted Prompt Encode take
  an optional `wildcard_provenance` input: the expansion record of the wildcard processor
  that produced the prompt (format `wildcard_provenance` v1, bound to the processed text by
  its SHA-256). Expansions are located from the record, never by text search or by
  re-expanding the wildcard. Stale, foreign, edited and corrupt records are rejected.
  Inline weights on a reference, `(__positions__:3@action)`, weight its expansion; with the
  record connected, the expansion's characters are never annotation syntax.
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

## Compatibility

- Every previously valid gain keeps its operator; with `selective_route = auto` the blocks
  that were valid before run the same arithmetic (bitwise). Numeric gains are never read as
  strengths; signed inline values were rejected before.
- New widgets are optional and appended; saved workflows load with neutral defaults.
- The plan-time rejection of a composed attenuation below 0.5 is removed; such blocks use
  log-space recombination.
- A target phrase that is exactly one `__name__` reference is a wildcard target and needs the
  record.

## Not verified

- GPU runtime of the log-space route at production resolutions.
- Image-quality effects of strengths outside the former `[0.5, 4]` range and of signed
  residual coefficients.
