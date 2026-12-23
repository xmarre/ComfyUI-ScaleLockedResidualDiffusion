# Semantic guidance timing harness

Research tooling. It is not imported by the node pack and does not change any node.

The harness loads the node pack from a checkout, installs semantic token guidance through the same
`krea2_nag_scope` / `create_cfg_guider` path as the Scale-Locked sampler, and evaluates the Krea 2 Turbo
checkpoint at frozen latent states. It needs a checkout that contains structured semantic guidance.

| Variable | Meaning |
|---|---|
| `COMFY` | ComfyUI checkout |
| `SLRD` | node pack checkout under test |
| `KREA2_MODELS` | directory with `diffusion_models/`, `text_encoders/`, `vae/` |
| `LAB_OUT` | output directory |

1. `python encode.py` encodes the prompts through Semantic Text Encode.
2. `gcc -O3 -march=native -shared -fPIC -o libfastlut.so fastlut.c` builds the optional CPU fp8 decoder.
3. `python worker.py` loads the model and executes `jobs/*.py` in name order. Create `jobs/STOP` to end it.

Every evaluation is memoised by latent, sigma and arm (`lab.ev`), so interrupted jobs resume.
Arm names: `concept`, `concept:none`, `concept:desc`, `concept:<mode><gain>` with mode `c` (coupled),
`p` (preserve_text_mass), `m` (mass_only) or `r` (independent_residual).

The loader targets CPU execution (`--cpu`).

Results and limits: [`docs/research/semantic-timing`](../../../docs/research/semantic-timing/README.md).
