# Krea 2 reference workflows

Import the regular JSON files in ComfyUI using **Load** or drag and drop. The matching `.api.json` files are prompt payloads for the ComfyUI API (wrap them in a `prompt` object when submitting). All graphs use a public Krea 2 Turbo checkpoint and a still-life prompt. No LoRA, wildcard processor, proprietary asset, or additional prompt-management node is required.

| Workflow | Output | Features | Required custom nodes |
| --- | --- | --- | --- |
| [Basic](krea2-basic.json) ([API](krea2-basic.api.json)) | 1536 × 2304 | Scale-Locked, 8-step planner, single trajectory refinement | Scale-Locked |
| [Advanced](krea2-advanced.json) ([API](krea2-advanced.api.json)) | 1536 × 2304 | Scale-Locked, learned enlargement, Spark, ASAG, stage-specific token guidance; optional Spectrum and ModeExplorer | Scale-Locked, Spectrum, ModeExplorer |
| [Benchmark configuration](krea2-benchmark.json) ([API](krea2-benchmark.api.json)) | 3552 × 5328 | 8/4/2 Euler steps, Spark, ASAG and token guidance | Scale-Locked |

The benchmark configuration reconstructs the publicly reported resolution ladder and major guidance and execution settings. It is not the original benchmark graph: the prompt, reference prompt, seed, public checkpoint, Spark selector values and trajectory settings are reference choices. A real-checkpoint run is required to confirm the stage timings and visual result. It does not imply the published 32.84 s latency on other hardware. Start with Basic; the high-resolution graph requires substantially more memory.

## 1. Models

Download from [Comfy-Org/Krea-2](https://huggingface.co/Comfy-Org/Krea-2) under its model license. Use these paths relative to ComfyUI's `models/` directory.

| Directory | File |
| --- | --- |
| `diffusion_models/` | [`krea2_turbo_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/Krea-2/resolve/main/diffusion_models/krea2_turbo_int8_convrot.safetensors) |
| `text_encoders/` | [`qwen3vl_4b_bf16.safetensors`](https://huggingface.co/Comfy-Org/Krea-2/resolve/main/text_encoders/qwen3vl_4b_bf16.safetensors) |
| `vae/` | [`qwen_image_vae.safetensors`](https://huggingface.co/Comfy-Org/Krea-2/resolve/main/vae/qwen_image_vae.safetensors) |

Select the installed filenames in the three loaders. The CLIP loader type must be `krea2`. The basic example can also use a compatible public Turbo BF16 or FP8 checkpoint if the hardware does not support native INT8 ConvRot. The benchmark configuration requires INT8 ConvRot and FP16 computation. The learned SesquiLSR weights are bundled with Scale-Locked.

## 2. Install with ComfyUI Patcher

Use [ComfyUI Patcher](https://github.com/xmarre/ComfyUI-Patcher) to register an existing ComfyUI installation and manage the repositories below. The [environment manifest](krea2-reference-environment.json) records repository URLs, base revisions, expected PR heads, model files and launch environment. It is a declarative manifest, not an importable Patcher profile.

1. Register the installation and select its actual Python environment. Install Scale-Locked as a managed custom node at the runtime revision in the manifest. For Advanced, also install Spectrum Krea 2 v0.3.0 and ModeExplorer v0.2.0 at the revisions in the manifest.
2. For Basic, a compatible native Krea 2 ComfyUI checkout is sufficient. Queue a basic run before changing the attention backend.
3. For Advanced and Benchmark, select the core tracked base and apply [ComfyUI #18371](https://github.com/Comfy-Org/ComfyUI/pull/18371) in the core overlay editor.
4. Enable managed Comfy Kitchen source. Select its tracked base, then apply [Kitchen #408](https://github.com/Comfy-Org/comfy-kitchen/pull/408) and [Kitchen #410](https://github.com/Comfy-Org/comfy-kitchen/pull/410) in that order. They are independent on the audited base. #408 supplies grouped Spark LSE with native PyTorch grouping; #410 supplies shared ConvRot preparation consumed by #18371.
5. Check the resolved revisions against the manifest. PR heads can change. If they differ, the checkout is not the pinned reference environment. Do not silently substitute an untested stack for a matched comparison. Let Patcher build and install Kitchen in the managed Python environment. Select suitable CUDA targets in Kitchen build settings and check that materialization reports a valid runtime.
6. In the saved launch profile, set these environment variables before ComfyUI starts:

```text
SLRD_ASAG_FUSION=full
COMFY_KREA2_SHARED_INT8=1
COMFY_KREA2_GATED_INT8=0
```

For a WSL shell launch profile, prefix each assignment with `export `. For a native Windows launch profile, use its environment fields. Remove `CK_SPARK_EIGH` from existing profiles. Grouping uses `torch.linalg.eigh`. Prefer PyTorch 2.12 or later on compatible CUDA builds. Older builds can spend considerably longer in grouping. The recorded PyTorch 2.10 benchmark used a separate batched solver. Its timings describe that historical configuration.

7. Start ComfyUI through Patcher, load the workflow and confirm the model selectors. Start with a low canvas size if GPU memory is limited.

## 3. Guidance and execution controls

- **ASAG:** The Advanced and Benchmark graphs use the `advanced` preset with a separate encoded reference prompt. This preserves the explicit competition-only settings rather than letting a preset overwrite them. Keep sampler CFG at 1 and legacy NAG off while ASAG is connected.
- **Token Guidance:** The same semantic conditioning feeds the positive input and Token Guidance. Each target must occur literally in the positive text. Update the target list and stage overrides when changing the prompt. The example uses planner groups for subject, setting and lighting, and refinement groups for material, texture and color. The benchmark uses gain 4; Advanced uses 1.5 as a lower-strength starting point. Both preserve total text-attention mass and consolidate equal-gain partitions.
- **Spark:** The public reference uses 20% keep, 12288 minimum tokens, the full sigma range and Comfy Kitchen INT8 dense fallback. The benchmark's original Spark selector settings were not established by the public timing record. At smaller grids Spark can remain dense. ASAG's `partitioned_spark` route can also fall back to `partitioned_int8`; check logs.
- **Spectrum and ModeExplorer:** Both are disabled in Advanced by default. Enable one at a time and compare at a fixed seed. ModeExplorer precedes Spectrum; the benchmark does not include either node. The sampler disables planner forecasts when Spectrum is connected. The optional companion paths are not a claim of matched real-checkpoint quality.
- **Resolution:** The Benchmark uses a 2.00 decimal MP planner and automatic geometric two-pass planning, which selects the aligned 1152 × 1728 and 2016 × 3040 grids for the 3552 × 5328 target. Explicit first-stage and restart step counts are 4 and 2. Basic uses a single refinement and does not request automatic two-pass planning.

The [original v1.4.1 manifest](https://github.com/xmarre/ComfyUI-ScaleLockedResidualDiffusion/blob/adb912b3c63dbbd8e7adc87e061e2fa1f361a865/workflows/krea2-reference-environment.json) records the historical overlay revisions and launch settings. The current manifest pins a later Scale-Locked runtime commit that removes custom solver telemetry.

## 4. Validation

The native ComfyUI CPU integration job installs `comfy-kitchen==0.2.40` and uses independently pinned companion revisions. Its results cover CPU integration only. Qualifying the full reference stack requires a CUDA run with the managed Kitchen wheel built from the listed overlays and the exact companion revisions.

These reference graphs are paired UI and API definitions. Their structural checks verify widget ordering, socket types, link integrity and the public profile's configuration. They do not prove GPU execution, actual frontend round-trip behavior or image quality.

For a real run, confirm that model loading succeeds, that the logged dimensions and denoiser counts match the intended route, and that Spark/ASAG/ConvRot dispatch is active rather than a fallback. Compare the decoded image at a fixed seed with Basic before enabling optional guidance features. A large canvas may exhaust VRAM, especially on the dense fallback. Reduce the target size before retrying.

[Published benchmark report](https://krea2-inference-showcase.vercel.app)
