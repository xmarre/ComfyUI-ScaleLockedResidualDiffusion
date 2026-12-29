# Semantic prompts for MiniMax H3 Continuum

**Semantic Prompt (Language Model Resolver)** expands marked phrases in a string. A separate language
model, loaded as a ComfyUI CLIP, writes the names and script lines. No diffusion model of that text
encoder is needed. The MiniMax video encoder performs all final conditioning. The [example](../workflows/minimax-h3-semantic-prompt.api.json) is an API graph
fragment with a text source and the two loaders.

## Connections

1. Send the processed positive prompt from Impact or another string source to `text`.
2. Connect a CLIP Loader with a complete language model to `resolver_clip`, for example
   `qwen3vl_4b_fp8_scaled.safetensors` with type `krea2`. See [Resolver models](#resolver-models). A running
   language model server can take its place. See [Language model server](#language-model-server).
3. Connect `expanded_text` to Continuum's `sequence_prompt`. Keep the MiniMax loader, LoRAs and references
   connected to Continuum as usual. The resolver sees the supplied text only. It cannot see the reference
   images or infer constraints from downstream LoRAs.
4. Mark ordinary prose in the source, for example `A camera moves past [[tropical plants]] and [[flowering shrubs]].`
   Leave time codes, reference labels and other control syntax outside markers. The node processes the entire
   string before Continuum splits it. Studio overrides that replace the external prompt bypass this path.

Use `direct` with a randomized `semantic_seed` for one initial draw per marker. The diffusion seed remains
independent. For category names, the [selection modes, recovery and optional checks](krea2-semantic-expansion.md) use the
same resolver as Krea 2. A new seed can still repeat a name. The second output reports resolver tokens,
attempts and cache hits. Its token positions apply only to the resolver's tokenizer.

Turn off `semantic_expand` to pass the original string through verbatim, including brackets. Remove
marker delimiters to compare against the unmarked phrase. With expansion enabled and no markers, the
node handles bracket escapes without requesting the resolver. ComfyUI still validates connected loader
selections. Changing an input seed may invalidate downstream graph caches even with expansion disabled.

## Resolver models

The node selects by capability and has no list of model names. The CLIP needs these parts:

- A causal decoder with token embeddings and all of its layers. T5 and CLIP encoders cannot write text.
- The final normalization layer. Some text encoder files stop at the last layer that conditioning reads.
- A trained output projection. A model either ties it to the input embedding or stores it as `lm_head.weight`.
- A tokenizer that belongs to the vocabulary of the model.
- A KV state for generation in ComfyUI's implementation of the model.

An error names the part that is missing. The type of the CLIP loader matters only for loading: any type
that loads the language model gives a usable resolver. LoRAs on the resolver CLIP apply to its answers.
Scheduled CLIP hooks are refused.

### Files without `lm_head.weight`

Image models read hidden states and never use the output projection, so text encoder files often omit it.
ComfyUI then logs `Missing weight for layer model.lm_head` and still loads the file for conditioning.

- A model with **tied** embeddings (`tie_word_embeddings: true`, for example Qwen3-VL-4B) needs no
  `lm_head.weight`.
- A model with **untied** embeddings (for example Qwen3-8B) cannot write text without it. The input embedding
  is a different matrix and does not replace it.

**Load Resolver CLIP (Output Projection)** restores the projection. Select the text encoder as `clip_name`
and a file that holds `lm_head.weight` as `projection_name`. Both files belong in `models/text_encoders`.
The node reads only the `lm_head` tensors of the second file, together with their quantization data. For a
sharded Hugging Face checkpoint, `model.safetensors.index.json` names the shard that holds `lm_head.weight`,
and that shard is sufficient. For `Qwen/Qwen3-8B` it is `model-00005-of-00005.safetensors`.

Use the projection of the same model, or of the model that a fine-tuned version was derived from if the
fine-tuning did not change it. The result is one native ComfyUI model. Offloading, quantized layers and LoRAs
work as for other CLIPs. An unquantized projection of Qwen3-8B adds about 1.2 GB.

Some complete files store a quantized `lm_head` with a separate scale. If ComfyUI does not apply the scale, the
resolver refuses the model. Select such a file as both inputs of the loader.

### Self-check

A wrong projection, a wrongly tied one or a foreign tokenizer can load without an error. Before the first
answer of each loaded model, the node measures in one forward pass how well the model copies a short list. A
model that fails is refused. The same pass detects models that start to reason, and these receive the closed
reasoning block of their format so that they answer directly. The check does not measure the quality of answers.

### Chat formats and engines

The control tokens of the tokenizer select the chat format: ChatML, Gemma, Gemma 4, Llama 3 or Mistral.
A tokenizer without them gets a plain request. Text that contains control tokens of the resolver is refused.

Decoders with ComfyUI's common Llama layers use the `batched` engine: a cached prefix and groups of up to 16
rows. Other decoders use the `sequential` engine, which follows ComfyUI's own text generation one row after
another. Examples are decoders with recurrent layers or layers that share a KV state. A prompt that exceeds the
sliding attention window of a model also uses it. This engine reads the whole request for every row, so prompts
with many markers take longer. The log and the report name the engine.

Answers depend on the model. Another model gives other names for the same seed, and a larger model does not
always give better names. Some models answer with the marked phrase itself. The node then asks for a more specific
name with its own request, up to three times. The report shows such an answer as `echo` in the `attempt_log`.

Caches are separate for each loaded model, so switching models never returns the answers of another model.

## Language model server

**Resolver Server (OpenAI API)** connects the same `resolver_clip` input to an OpenAI-compatible chat server, for
example Basalt, llama.cpp or LM Studio. ComfyUI then loads no resolver. See the
[example](../workflows/minimax-h3-semantic-prompt-server.api.json).

| Input | Meaning |
| --- | --- |
| `base_url` | API address, for example `http://127.0.0.1:8081/v1`. Without a path, `/v1` is added. Only this computer and private IP addresses are allowed. |
| `model` | Model name for the server. Empty uses the reported model if there is exactly one. |
| `reasoning` | `off` sends `chat_template_kwargs: {"enable_thinking": false}`. If the server refuses the field, the node repeats the request without it. `server default` never sends it. |
| `max_tokens` | Limit of one answer, reasoning included. |

Sampling settings such as temperature stay those of the server. The node sends a seed with each request. A `<think>`
block in an answer is removed. The server must support Chat Completions. Its `/v1/models` route is used only
when `model` is empty. API keys are not supported, because ComfyUI stores inputs in saved workflows and images.

Marker recognition, script requests, first letters, retries and the report are the same as with a CLIP. These parts differ,
because a server returns text and no token probabilities:

- **Names** come from lists. One request asks for several names for a phrase, and the semantic seed selects from the list.
  Markers with the same phrase share the list and take different names. `fixed_8` selects from one list of eight for all
  seeds, `independent_blocks` uses a new list for every eight seeds, and `direct` a new list of 16 for each seed. `anchored`
  equals `fixed_8` for seeds 0 to 7 and then uses new lists without those names.
- **`expand_member_check`** asks a yes/no question for each selected name and takes the next name after a "no".
- **Requests** run one after another. `requests` in the report counts those of the run.
- **Repeatability** within a session comes from the cache. After a restart, the same seed gives the same result only if
  the server honors the request seed. The cache key has the address and model name. After loading other weights under the
  same name, change the semantic seed or restart ComfyUI.

The server keeps its GPU memory during sampling, and ComfyUI cannot unload it. A server on the same GPU leaves less memory
for the video model. An interrupt in ComfyUI closes the connection.

`Krea 2 Semantic Text Encode` expands with its own text encoder and does not accept a server. To use a server for
Krea 2, connect `expanded_text` to its text input.

## System prompt

`system_prompt` gives the language model your own instructions, for example a genre, a period, a tone or things to
avoid. It works with a CLIP and with a server, and it applies to names and to script inserts. The marked text itself
belongs in the prompt, not here.

Your text comes first in the system message. The built-in instructions follow it and cannot be replaced, because the
node reads answers in their format: names only, or one line. An instruction that asks for another format can cause
retries or an error. An empty field sends exactly the built-in instructions. The yes/no question of
`expand_member_check` does not include your text.

A changed system prompt gives new answers for the same seed. The report shows the text as `system_prompt`. Control
tokens of the model, such as `<|im_start|>`, are refused.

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
- English wording such as dialogue, reply, response, yoga pose, camera movement, gesture,
  reaction, or plural actions and poses selects a replacement. A preceding speech verb or `<d>[Language]` tag can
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
  Script results are cached in a dedicated in-memory LRU cache (`script-v5`, cleared by
  `clear_caches()`, never written to disk) separate from Krea 2 category pools (`PoolCache`,
  disk schema `1.2`). The cache key covers the implementation and script cache versions,
  model/patch identity, device, clean scene text, marker spans and kinds, derived seed/slots,
  `pool_size`, `draw_seed`, `pool_mode`, task templates and sampling settings.
  A changed seed can produce the same answer.
- The seed also gives each script insert the first letter of its first word. Confident models otherwise write
  nearly the same insert for every seed. Inserts of one prompt get different letters. The last of three attempts
  is free. Dialogue in a language without Latin letters gets no letter, so its variety depends on sampling alone.
- The resolver checks repeats within a chain and rejects Sanskrit pose labels to reduce
  English/Sanskrit duplicates. It retries unusable script answers up to twice. If the model finds
  nothing new, the last valid answer repeats, with a warning. An answer such as "None of the above"
  never enters the prompt: the category phrase then stays without a name, with a warning. It cannot
  prove semantic uniqueness, grammatical fit or physically continuous motion.
- JSON string-array prompts (Continuum List mode) are expanded element-by-element and
  re-serialized as valid JSON so quoted dialogue cannot break list parsing. Each array
  element resolves independently; use `---`-separated lists or timelines when repeated
  markers should share dialogue or pose history across chunks. Unmarked JSON arrays pass
  through unchanged. Single-bracket scanning skips `[[...]]` spans and escaped brackets
  (`\[[`, `\]]`, `\[...\]`).

## Inspection

Connect a core **Preview Any** to each output. The first shows the exact sequence string
supplied to Continuum. The second shows the status, seed, hashes, the resolver (`resolver_model`: class,
output projection, chat format, self-check and engine), marker types, choices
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
An embedding transpose cannot reconstruct that projection, so this file cannot be the resolver.

Continuum passes the expanded string through its native MiniMax tokenizer with reference items.
This preserves reference placement, multimodal positions, hidden states and modality tags. The chat
format and token IDs of the resolver stay on the resolver side. The two tokenizers may segment the same text
differently. The resolver produces no conditioning. The extra encoder occupies memory when resident and can
cause ComfyUI to offload other models. Candidate validity does not establish visual fidelity.

## Timing the two encoders

Run the following in a fresh ComfyUI Python process with a single visible CUDA device.
Supply the local ComfyUI directory and both checkpoint paths.

```sh
python tools/benchmark_h3_semantic_prompt.py --comfy-root "$COMFY_ROOT" --resolver "$RESOLVER_CLIP" --h3 "$H3_CLIP"
```

Add `--projection "$PROJECTION"` for a resolver file without `lm_head.weight`, and `--resolver-type` for
another CLIP type. The default prompt contains 30 markers. Use `--prompt path.txt` for another marked prompt.
The tool reports model loading, first resolution, repeated and changed seeds, H3 tokenization and
scheduled text conditioning. Each stage synchronizes CUDA before and after timing. Memory figures
are PyTorch allocated bytes on the current GPU. They exclude driver allocations. The first use of
each encoder may include device transfers. The output includes prompt-derived names and token IDs.
The tool excludes reference media, Continuum chunk processing, diffusion and decoding.
