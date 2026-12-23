# Early-Stage Semantic Guidance Diagnostic Kit (2026-12-23)

**Diagnostic-only mirror checkpoint** on branch `diag/early-semantic-investigation-2026-12-23` of `xmarre/ComfyUI-ScaleLockedResidualDiffusion`.  
Contains **no production modifications**, opens **no production PR**, and leaves `main` (`adb912b3c63dbbd8e7adc87e061e2fa1f361a865`) and open PRs `#29 → #30 → #31 → #32 → #33` untouched.

Start with [`INVESTIGATION_REPORT.md`](./INVESTIGATION_REPORT.md).

## Evidence Index

| File | Purpose | Verification Status (CPU-Only Audit VM) |
|---|---|---|
| [`INVESTIGATION_REPORT.md`](./INVESTIGATION_REPORT.md) | Complete 17-section report + 5 explicit analytical distinctions + 10 closing answers + exact SHA permalinks | Source-verified; GPU/empirical sections marked unverified |
| [`source_revisions.json`](./source_revisions.json) | Exact commit SHAs & PR overlay topology snapshot (2026-12-23) across all 8 audited repos | Verified via `gh` / `git` |
| [`analyze_schedules_and_math.py`](./analyze_schedules_and_math.py) | Pure-Python stdlib simulator (`ModelSamplingFlux(shift=1.15)`, `simple`, `W_0.60_C`, `Spectrum` `gap/span`, `PR #31` 25% split, saturation, length confound) | Executed cleanly |
| [`analytical_results.json`](./analytical_results.json) | Raw JSON output of `analyze_schedules_and_math.py` | Generated & verified |
| [`generate_svgs.py`](./generate_svgs.py) | Pure-Python SVG plot generator reading `analytical_results.json` | Executed cleanly |
| [`sigma_schedules_and_locks.svg`](./sigma_schedules_and_locks.svg) | Schedule knots, direct linear `W_0.60_C`, `PR #31` shared knot, `Spectrum` guard, `w(σ)` curves | XML-validated |
| [`semantic_saturation_curves.svg`](./semantic_saturation_curves.svg) | `preserve_text_mass` vs `coupled` vs uncapped `independent_residual` attention-allocation curves | XML-validated |
| [`experiment_matrix.json`](./experiment_matrix.json) | Controlled matrix (`7A`–`7E`, v2) for `dwarfism` & `fish skin` probes, incl. exact dose-matched `B6`/`B7` and valid `C2` (`lock=0.99`) | JSON-validated |
| [`build_experiment_workflows.py`](./build_experiment_workflows.py) | Zero-edit ComfyUI API workflow builder & optional HTTP submitter (stdlib only) | Tested offline against checked-in reference API workflows (`--self-test` N/A; CLI test run recorded) |
| [`krea2_early_semantic_probe.py`](./krea2_early_semantic_probe.py) | Passive GPU probe (`FP64` on-device reductions, single `.tolist()` transfer per eval, RNG-isolated `same_state_counterfactual`, zero-edit `patch_slrd_runtime()`) | `py_compile` + synthetic `--self-test` passed; **GPU runtime NOT verified** |

## Five Critical Distinctions

1. **Reference workflows ≠ your installed WSL workflow:** All checked-in workflow settings (`preserve_text_mass`, `gain=1.5`, `content_strength=0`, `competition_anchor=1`, `refinement_only` on `material`/`texture`/`color`) reflect repo reference files only. Export *your* actual ComfyUI API graph before running Phase 0.
2. **Attention allocation ≠ model-output correction:** Equations/plots in this kit bound attention-space shifts (`r'_k`, `p`, `p − q`); actual `Δx_0_hat` requires same-state GPU probing (`7E`).
3. **Direct Euler linear weights ≠ total causal influence:** `W_0.60_C` (`k=0..1 = 11.11%`) measures direct linear coefficients in `C_release`, omitting nonlinear indirect influence via `x_{k+1}`.
4. **Synthetic self-tests ≠ verified production GPU compatibility:** All checks run in this audit VM were CPU-only (`no nvidia-smi`, no PyTorch, no Krea 2 weights).
5. **Intentional architectural constraints ≠ implementation defects:** See Section 3 of `INVESTIGATION_REPORT.md` for the explicit separation.

## Zero-Edit Execution Procedure (No Modifications to Your Local WSL Checkout)

Download this folder to a **separate** directory outside your ComfyUI / SLRD checkout (so your WSL checkout and Patcher overlays remain completely untouched).

### 1. Reproduce CPU Analytical Calculations & Plots (Any Python 3.10+)

```bash
python3 analyze_schedules_and_math.py
python3 generate_svgs.py
python3 krea2_early_semantic_probe.py --self-test
```

### 2. Path A — Zero-Touch HTTP API Sweep (`7A`–`7D`)

1. In ComfyUI, export **your actual active workflow** via **File → Export (API)** to `/path/to/my_workflow.api.json`.
2. Generate matched-seed variants (saves `base_workflow_snapshot.json` and `effective_manifest.json` so your real baseline settings are recorded verbatim):

```bash
python3 build_experiment_workflows.py \
  --base-workflow /path/to/my_workflow.api.json \
  --matrix experiment_matrix.json \
  --probe dwarfism_structural \
  --seeds 42 1337 2026 777913614811165 \
  --handoff-diagnostics \
  --token-diagnostics \
  --out-dir ./out_dwarfism
```

- **State Manager note:** If your workflow links `semantic_selection` / `semantic_policy` from `State Manager Text Box` (`DoRA #97/#98` + `SLRD #30`), the script refuses to silently overwrite linked slots unless you pass `--detach-state-manager-links` (which detaches them **only inside the emitted JSON copies**, never in your saved graph).
- **`group_overrides` inheritance note:** `7A` and `7B` arms preserve your base workflow's `group_overrides` (e.g., if `material`/`texture` are pinned to `refinement_only`, they remain so in `7B` unless cleared or overridden in your base workflow); `7C` arms `C1`, `C2`, `C4`, `C5`, and `C6` explicitly clear `group_overrides` and set `stage_scope`.
- **Optional direct execution** against a running ComfyUI server: append `--submit http://127.0.0.1:8188`.
- Repeat with `--probe fish_skin_appearance --out-dir ./out_fish_skin`.
- **Timing caveat:** Run one baseline pair with `--handoff-diagnostics` / `--token-diagnostics` omitted to verify zero trajectory drift and avoid disabling Triton full fusion / `anchored_fast_path`.

### 3. Path B — Zero-Touch In-Process Probe (`7E` Same-State `x0_hat` & Branching)

Add this standalone folder to `PYTHONPATH` in a Python runner inside your ComfyUI environment (no files edited in `ComfyUI/` or `custom_nodes/`):

- **Integration point 1 (trajectory observation):** `patch_slrd_runtime(slrd_runtime, probe, configured_strength={...})` wraps `slrd_runtime.create_cfg_guider` strictly in memory via `try/finally`, locates `krea2_nag.installed(guider.model_options)`, and wraps `guider.outer_predict_noise` (verified in `comfy/samplers.py:1221-1229` to return denoised `x_0_hat`). It forwards `model_options["transformer_options"]["sample_sigmas"]` for `ramp_domain="pass"`, runs FP64 reductions on GPU, executes **one** `.tolist()` transfer per eval, and writes JSONL via `probe.write_jsonl(path)`.
- **Integration point 2 (same-state counterfactuals at identical `(x_t, σ)`):** Call `same_state_counterfactual(guider_a.outer_predict_noise, guider_b.outer_predict_noise, x_t, sigma, model_options_a=opts_a, model_options_b=opts_b, seed=seed, stage_id="planner")`. Checks CPU+CUDA RNG state preservation (`rng_preserved`) and computes `rel_delta_x0`, `delta_v_rms`, `cos_a_b`, `cos_delta_to_a`, radial FFT low/mid/high energy fractions, and `spatial_q95_over_rms`.
- **Integration point 3 (contact sheets):** Pass `save_dir=Path("./latents")` and `save_sigmas=[1.0, 0.904531, 0.759511, 0.654567, 0.512844, 0.310901, 0.0]` to `EarlySemanticProbe`, then decode saved `.latent` files through the production `Wan 2.1` VAE (`qwen_image_vae.safetensors`)—do not evaluate `Latent2RGBPreviewer` previews alone.
- **Measurement protocols:** `python3 krea2_early_semantic_probe.py --print-protocols`.

### 4. Built-In SLRD Diagnostics to Pair

- `handoff_diagnostics = "log_and_save_latents"` or `"compare_first_handoff"` (`Krea2HandoffDiagnostics` in `slrd_runtime.py`).
- `Krea2TokenGuidance` `diagnostics = True` and `Krea2ASAGSettings` `resolution_diagnostics = True`.
- `Krea2ContextualLocalizationProbe` (`krea2_response_probe.py`) for encoder vs `txtfusion` / `txtmlp` spread.
