# Semantic prompts for MiniMax H3 Continuum

**Semantic Prompt (Krea 2 Resolver)** expands marked phrases in a string. It needs a separate Krea 2
Qwen3-VL-4B text encoder. No Krea diffusion model is needed. The MiniMax video encoder performs all
final conditioning. The [example](../workflows/minimax-h3-semantic-prompt.api.json) is an API graph
fragment with a text source and the two loaders.

## Connections

1. Send the processed positive prompt from Impact or another string source to `text`.
2. Connect a CLIP Loader with `qwen3vl_4b_fp8_scaled.safetensors` and type `krea2` to `resolver_clip`.
3. Connect `expanded_text` to Continuum's `sequence_prompt`. Keep the MiniMax loader, LoRAs and references
   connected to Continuum as usual. The resolver sees the supplied text only. It cannot see the reference
   images or infer constraints from downstream LoRAs.
4. Mark ordinary prose in the source, for example `A camera moves past [[tropical plants]] and [[flowering shrubs]].`
   Leave time codes, reference labels and other control syntax outside markers. The node processes the entire
   string before Continuum splits it. Studio overrides that replace the external prompt bypass this path.

Use `direct` with a randomized `semantic_seed` for one initial draw per marker. The diffusion seed remains
independent. For category names, the [selection modes, recovery and optional checks](krea2-semantic-expansion.md) use the
same resolver as Krea 2. A new seed can still repeat a name. The second output reports resolver tokens,
attempts and cache hits. Its token positions apply only to the 4B model.

Turn off `semantic_expand` to pass the original string through verbatim, including brackets. Remove
marker delimiters to compare against the unmarked phrase. With expansion enabled and no markers, the
node handles bracket escapes without requesting the resolver. ComfyUI still validates connected loader
selections. Changing an input seed may invalidate downstream graph caches even with expansion disabled.

## Marker behavior

Use double brackets around natural-language instructions. For example:

```text
<Picture 1> A woman in a garden with [[tropical plants]].
[0-5s]
She performs [[yoga action]].
[5-10s]
She performs [[yoga action]]. Her instructor says: [[dialogue encouraging her]]
```

Continuum recognizes a time range on a line of its own. Inline time ranges remain in the
string and may follow Continuum's fixed-prompt path. The resolver never moves a header.
Keep speaker names, reference tags and time ranges outside markers. Use `\[[literal\]]`
for literal double brackets and `\[literal\]` for literal single brackets.

Single-bracket instructions are recognized structurally rather than by a keyword list:
any single-line `[phrase]` containing letters is expanded unless it matches structural
syntax. The resolver preserves:

- Timeline intervals and timestamps (`[0-7s]`, `[0.0-7.0 sec]`, `[0:07.5 to 0:14]`, `[00:05]`).
- Line-start timeline or chunk headers (`[0-5s ...]`, `[Chunk 1 - Intro]`).
- Bare numbered structural headers (`[Shot 1]`, `[Chunk 1]`, `[Clip 2]`, `[Cut 2]`,
  `[Scene 1]`, `[Part 1]`, `[Take 2]`, `[Cam 1]`).
- Bare numbered reference or speaker tags (`[S1]`, `[Speaker 1]`, `[Picture 1]`, `[Image 1]`,
  `[Ref 1]`, `[Reference 1]`, `[Video 1]`, `[Audio 1]`, `[Subject 1]`, `[Voice 1]`, `[Char 1]`).
- Positional H3 dialogue language tags immediately after `<d>` when spoken or placeholder
  content follows before `</d>` (e.g. `<d>[English] ...</d>`).
- Escaped brackets (`\[[`, `\]]`, `\[...\]`), empty brackets, non-lexical brackets
  (`[1]`, `[---]`), nested single-bracket groups, and markdown links (`[label](https://...)`).

Unnumbered labels (such as `[Wide Shot]` or `[TROPICAL PLANTS]`) are treated as expansion
instructions so arbitrary user phrases are never silently dropped. Recognition is separate
from intent classification: use double brackets when you want explicit visual separation
between prose instructions and structural tags.

- Ordinary categories retain the phrase and add a name. They use the existing selection
  modes and optional membership check. Repeated categories enable duplicate retries.
- English wording such as dialogue, reply, response, yoga pose, camera movement, gesture
  or reaction selects a replacement. A preceding speech verb or `<d>[Language]` tag can
  also signal dialogue. Detection is heuristic. The report lists the inferred types in
  source order.
- Script requests use a local window of up to 320 characters before and 160 after the
  marker. They request a short insertion, stopping on a line boundary or end token with
  a 32-step limit. Dialogue receives quotation marks unless the prompt already supplies them
  or places the marker directly inside an H3 `<d>[Language] ...</d>` tag.
- Independent script requests share a cached instruction prefix and run in groups of up to
  16. Dialogue turns and yoga actions use the preceding results in their respective chains.
  A camera cue immediately after an action uses the resolved action as its focus.
  Repetitions of another instruction form their own chain. A new scene does not reset a chain.
- Script generation uses the selected mode's seed and slot schedule. It draws the requested
  content on demand. Category pools and category membership scores apply only to names.
  Script results are cached in a dedicated in-memory LRU cache (`script-v4`, cleared by
  `clear_caches()`, never written to disk) separate from Krea 2 category pools (`PoolCache`,
  disk schema `1.2`). The cache key covers the implementation and script cache versions,
  model/patch identity, device, clean scene text, marker spans and kinds, derived seed/slots,
  `pool_size`, `draw_seed`, `pool_mode`, task templates and sampling settings.
  A changed seed can produce the same answer.
- The resolver checks repeats within a chain and rejects Sanskrit pose labels to reduce
  English/Sanskrit duplicates. It retries unusable script answers up to twice. It cannot
  prove semantic uniqueness, grammatical fit or physically continuous motion.
- JSON string-array prompts (Continuum List mode) are expanded element-by-element and
  re-serialized as valid JSON so quoted dialogue cannot break list parsing. Each array
  element resolves independently; use `---`-separated lists or timelines when repeated
  markers should share dialogue or pose history across chunks. Unmarked JSON arrays pass
  through unchanged. Single-bracket scanning skips `[[...]]` spans and escaped brackets
  (`\[[`, `\]]`, `\[...\]`).

## Inspection

Connect a core **Preview Any** to each output. The first shows the exact sequence string
supplied to Continuum. The second shows the status, seed, hashes, marker types, choices
in source order, per-span `brackets` diagnostics (`raw`, `start`, `end`, `decision`,
`reason` for every detected bracket span, including `no_markers` runs), and cache diagnostics
(`script_cache_version`, `script_cache_key`, `script_cache_hit`, `cache_hits`). The status
distinguishes `disabled`, `no_markers` and `expanded`. Malformed double brackets, blocked
resolution and exhausted candidate generation raise node errors before sampling. A failed queue can leave a previous preview visible.
Impact's populated text is upstream of the resolver. Continuum can split, overlap or
rewrite the sequence for each physical chunk, so the first preview is not a per-chunk
tokenizer trace. A string transform also prevents direct managed-prompt sidecar verification;
if a workflow previously connected State Manager or Impact directly to Continuum, clear any
saved `managed_prompt_source_json` value on Continuum after inserting this node.
Use the external sequence input in Auto mode for ordinary timelines.

## Why the encoders stay separate

The [H3 video checkpoint](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e/text_encoders)
stores language layers 0 through 49 and the input embedding. It omits layers 50 through 63, the final
normalization and the independent vocabulary projection of [Qwen3-VL-32B](https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct/blob/main/config.json).
An embedding transpose cannot reconstruct that projection. The complete 4B model has tied embeddings.

Continuum passes the expanded string through its native MiniMax tokenizer with reference items.
This preserves reference placement, multimodal positions, hidden states and modality tags. Krea's chat
template and spliced token IDs stay on the resolver side. The two tokenizers may segment the same text
differently. No Krea conditioning pass runs. The extra encoder occupies memory when resident and can
cause ComfyUI to offload other models. Candidate validity does not establish visual fidelity.

## Timing the two encoders

Run the following in a fresh ComfyUI Python process with a single visible CUDA device.
Supply the local ComfyUI directory and both checkpoint paths.

```sh
python tools/benchmark_h3_semantic_prompt.py --comfy-root "$COMFY_ROOT" --resolver "$KREA_CLIP" --h3 "$H3_CLIP"
```

The default prompt contains 30 markers. Use `--prompt path.txt` for another marked prompt.
The tool reports model loading, first resolution, repeated and changed seeds, H3 tokenization and
scheduled text conditioning. Each stage synchronizes CUDA before and after timing. Memory figures
are PyTorch allocated bytes on the current GPU. They exclude driver allocations. The first use of
each encoder may include device transfers. The output includes prompt-derived names and token IDs.
The tool excludes reference media, Continuum chunk processing, diffusion and decoding.
