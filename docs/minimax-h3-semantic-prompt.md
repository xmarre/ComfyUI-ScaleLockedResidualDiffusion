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
4. Mark ordinary prose in the source, for example `[0-7s] A camera moves past [[tropical plants]] and [[flowering shrubs]].`
   Leave time codes, reference labels and other control syntax outside markers. The node processes the entire
   string before Continuum splits it. Studio overrides that replace the external prompt bypass this path.

Use `direct` with a randomized `semantic_seed` for one initial draw per marker. The diffusion seed remains
independent. The [selection modes, recovery and optional checks](krea2-semantic-expansion.md) use the
same resolver as Krea 2. A new seed can still repeat a name. The second output reports resolver tokens,
attempts and cache hits. Its token positions apply only to the 4B model.

Turn off `semantic_expand` to pass the original string through verbatim, including brackets. Remove
marker delimiters to compare against the unmarked phrase. With expansion enabled and no markers, the
node handles bracket escapes without requesting the resolver. ComfyUI still validates connected loader
selections. Changing an input seed may invalidate downstream graph caches even with expansion disabled.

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
