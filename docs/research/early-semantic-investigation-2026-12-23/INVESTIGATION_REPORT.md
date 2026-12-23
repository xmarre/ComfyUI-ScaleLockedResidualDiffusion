# Early-Stage Semantic Guidance Investigation — Krea 2 / SLRD

**Diagnostic checkpoint branch:** `diag/early-semantic-investigation-2026-12-23`  
**Date:** 2026-12-23  
**Base commit:** `xmarre/ComfyUI-ScaleLockedResidualDiffusion` `main` @ `adb912b3c63dbbd8e7adc87e061e2fa1f361a865` (`v1.4.1`)  
**Production changes made:** **None** (diagnostic-only files isolated under `docs/research/early-semantic-investigation-2026-12-23/`).  
**Independence:** Findings derived solely from the snapshot recorded in [`source_revisions.json`](./source_revisions.json); no external/concurrent investigation branches or reports were read.  
**Runtime environment:** CPU-only Linux VM (`no nvidia-smi`, no PyTorch, no Krea 2 weights, Python 3.12 stdlib + PIL). Every runtime/image-quality conclusion requiring real Krea 2 weights is explicitly marked **unverified**.

---

## Five Explicit Analytical Distinctions

Before interpreting any finding in this report, keep these five boundaries strictly separate:

| Boundary | Side A | Side B | How This Report Keeps Them Separate |
|---|---|---|---|
| **1. Workflow settings** | **Configurations found in reference workflows** (`workflows/krea2-advanced.api.json`, `workflows/krea2-benchmark.api.json`, `workflows/krea2-semantic-guidance.api.json`, `pr-30:workflows/semantic-center.api.json`) | **Configurations verified in your actual installed WSL workflow** | Your live WSL workflow JSON was **not** accessible in this remote audit. Every reference-workflow setting (`mass_policy="preserve_text_mass"`, `gain=1.5`, `content_strength=0`, `competition_anchor=1`, `refinement_only` on `material`/`texture`/`color`, `composition_lock_sigma=0.60`, `completed_planner_coupled_noise`) is labeled as a **reference-workflow configuration**, not verified as your live setting. [`build_experiment_workflows.py`](./build_experiment_workflows.py) accepts *your own* exported API JSON and snapshots it verbatim. |
| **2. Mechanism vs output** | **Attention allocation** (key-share `r_k`, text-vs-image probability `p`, mixture `T'`, ASAG mass gap `p − q`, per-block attention vector change `ΔA`) | **Effective model-output correction** (change in clean-latent prediction `Δx_0_hat = x_0_b − x_0_a`, velocity `Δv = −Δx_0_hat / σ`, and accepted trajectory update `Δx`) | Section 4 computes exact **attention-space** bounds and ceilings analytically. Because 28 nonlinear `SingleStreamBlock`s, `sigmoid(gate)`, `wo`, SwiGLU MLPs, and TDM-distilled weights sit between attention and output, a small or large attention shift does **not** prove proportional `Δx_0_hat` without same-state GPU probes (`7E`). |
| **3. Linear vs causal weight** | **Direct Euler integration coefficients** (`W_0.60_C`: the closed-form linear weight of `x_0_k` in `flow_euler_locked_clean_state`) | **Total causal influence on the nonlinear trajectory** (`∂C_release / ∂x_0_k` including indirect paths through `x_{k+1} → x_0_{k+1} → … → x_0_5`) | In Section 5, `k = 0..1` carry only `4.76% + 6.35% = 11.11%` *direct linear weight* in `C_release` on `SIMPLE(8), lock=0.60`. That is **not** a claim that `k = 0..1` carry only `11.11%` of total causal influence; early predictions steer `x_1`, nonlinearly shifting every subsequent denoiser evaluation. |
| **4. Test scope** | **Synthetic diagnostic self-tests** (`--self-test` schema check, `py_compile`, XML/JSON checks, offline workflow-builder tests on CPU) | **Verified production GPU compatibility** (CUDA kernels, Triton fusion, Comfy Kitchen INT8, `Wan 2.1` VAE decodes, memory, RNG parity on real checkpoints) | Zero GPU or PyTorch tests ran here. Passing `krea2_early_semantic_probe.py --self-test` proves schema/serialization soundness only—**never** production CUDA correctness, speed, or visual fidelity. |
| **5. Design vs bug** | **Intentional architectural constraints** (documented design choices: `disable_weights=True`, `attention_mask=None`, `preserve_text_mass` keeping `L_T` fixed, `positive_anchored` competition dropping `R`, `stage=refinement_only` reference policy, `first_stage_source="trajectory"` discarding post-release planner steps, SLRD rejecting `composition_lock_sigma=1.0`, ModeExplorer dispersing features rather than steering concepts) | **Confirmed implementation defects / drift** (bugs, pin/doc drift, or unguarded edge cases: `docs/krea2-prompt-weighting.md:269-273` bare vs nested regime key drift; DoRA `#97`/`#98` missing global `sigma` validation when `groups` empty & silent skip of conflicting `coefficient` in SLRD `#30`; SLRD `#30` dropping `(start, end)` coords on ranged `first`/`all` anchors; SLRD `#30` body pinning DoRA `#97` to stale SHA `0e3ba64e`; `Spectrum-Krea2` double-counting `nag_regime_reset` across split CFG branches, skipping `enter_nag_regime` on PECE corrections, and omitting stochastic guard for ER-SDE while blocking timed conds only for SA-Solver; `PR #31` default `25%` switchover landing exactly on `SIMPLE(8)` `k=2` / `SIMPLE(12)` `k=3` shared endpoints) | Explicitly labeled throughout Sections 3, 10, 11, and 12 so intentional design tradeoffs are never misreported as bugs. |

---

## 1. Executive Verdict

**Core semantic enhancement math in Krea 2 / SLRD is sound and activates on the very first diffusion model evaluation (`k = 0`, `σ = 1.0`, `t = 1000.0`) under `constant` schedules containing `1.0`.** No reversed timestep convention, missing `t = 1000·σ` factor, or `offset_first_sigma_for_snr` mismatch suppresses `k = 0`.

However, **in the checked-in reference workflows** (not verified in your live WSL workflow), five mechanisms strongly constrain, delay, or obscure early-stage semantic influence:

1. **Intentional constraint causing an H2 attention-allocation ceiling (`mass_policy = "preserve_text_mass"`):** Checked-in `krea2-advanced.api.json`, `krea2-benchmark.api.json`, and `pr-30:workflows/semantic-center.api.json` set `mode = "selective_log_odds"` with `mass_policy = "preserve_text_mass"`. By design, this preserves native `L_T`, so total text probability `p` and downstream ASAG mass difference `p − q` stay strictly frozen regardless of `gain`. At illustrative `p_0 = 0.20, r_k = 0.05`, default `gain = 1.5` shifts target attention-output weight by **`+0.00463` (+0.46%)**, and even `gain = 256` (`strength = +8`) saturates strictly below `p_0(1 − r_k) = 0.19`. *(Note: this is an attention-allocation ceiling; effective `Δx_0_hat` remains unmeasured without GPU.)*
2. **Intentional constraint causing H3 content dropping (`content_strength = 0, competition_strength = 1, competition_anchor = 1`):** Those reference workflows run pure positive-anchored competition `(p − q)(T' − I)`, which intentionally skips reading reference value output `R`. Combined with prompt-removal counterfactuals, any token-count drop injects a cardinality bias `ΔL = log(N_T / N_R)` even with equal mean logits (e.g., removing 2 of 12 tokens gives `p − q = +0.0326` at `p_0 = 0.25`).
3. **Reference-workflow stage partitioning & rise schedules (H1):** `krea2-advanced.api.json:250` and `pr-30:workflows/semantic-center.api.json:388` explicitly assign `material`, `texture`, and `color` to `stage=refinement_only` (inactive throughout the planner). Separately, `linear_rise` / `smooth_rise` evaluate to exact weight `0.0000` at `k = 0` (inert forward), and `linear_decay` integrates `2.88×` more log-gain than `linear_rise` over `SIMPLE(8)` `[1.0, 0.0]` (`1.55×` over `[1.0, 0.5]`).
4. **SLRD composition locking & stage-role boundaries (H4):** On `SIMPLE(8)` with `composition_lock_sigma = 0.60`, `release = 6` (`σ_release = 0.512844`). Direct linear Euler weights in `C_release` are `4.76%` (`k=0`), `6.35%` (`k=1`), `8.89%` (`k=2`), `13.33%` (`k=3`), `22.22%` (`k=4`), `44.44%` (`k=5`)—note this excludes nonlinear indirect paths through `x_{k+1}`. Under `first_stage_source="trajectory"` (factory default), post-release planner steps (`k=6, 7`) are bitwise discarded by design.
5. **Preview opacity & cross-subsystem edge cases (H6, H7):** Previews display `Latent2RGBPreviewer` (linear `16×3`) on pre-update normalized `Wan21` `x_0_hat` (and `sa_solver_pece` skips corrector previews). `PR #31`'s default `steps_switchover_percent = 25%` (`σ = 0.904531`) collides **exactly** in IEEE-754 FP32 with `SIMPLE(8)` `k = 2` and `SIMPLE(12)` `k = 3`, creating a shared endpoint where ModeExplorer `PR #4` skips feature guidance. `Spectrum-Krea2` keeps `k = 0..4` actual on `SIMPLE(8)` under default `warmup=2, r=0.5`, **but** lacks `sa_isolation` stochastic guard for ER-SDE and holds `H_0` at `k = 1` when `bootstrap=True`.

**Empirical status:** **H5** (Krea 2 Turbo 8-step TDM-distilled high-noise rigidity), actual `p_0(σ)` / `r_k(σ)`, `||Δx_0_hat||`, VAE-decoded contact sheets, and `dwarfism` vs `fish skin` sensitivity curves are **unverified** pending GPU execution of the bundled diagnostic kit.

---

## 2. Exact Repository and PR Topology

All revisions recorded verbatim in [`source_revisions.json`](./source_revisions.json) (snapshot 2026-12-23):

| Repository | Base Branch @ SHA | Relevant PR Overlay Topology |
|---|---|---|
| [`xmarre/ComfyUI-ScaleLockedResidualDiffusion`](https://github.com/xmarre/ComfyUI-ScaleLockedResidualDiffusion) | `main` @ `adb912b3c63dbbd8e7adc87e061e2fa1f361a865` (`v1.4.1`; ref manifest pins `v1.4.0` runtime `63dec5cf637f563f8bf79a28d1e7c6d3d1bdb77b`) | Open stack **`#29 → #30 → #31 → #32 → #33`**:<br>• **#29** `work/native-spark-telemetry` (`69363b42b38ff4ef1be5a49283da75573e21d537`): removes `CK_SPARK_EIGH` counters; preserves 5-tuple `spark_partition_witness()`.<br>• **#30** `work/semantic-control-v1` (`c0dbffbcf3f65c7086abfd6133fbd9db0ddbed64`): adds `SEMANTIC_SELECTION_V1` / `SEMANTIC_POLICY_V1`, `authored_groups`, `workflows/semantic-center.api.json`. *(Pin drift: PR body pins DoRA `#97` to `0e3ba64e019b55cfbbdcf020347ef61619a18c97`, behind live HEAD `68d944ab`.)*<br>• **#31** `work/krea2-semantic-seed-variance` (`70511f69cda371d5ddb6ae6fbdf09c5a76eb2d47`, draft): adds `krea2_seed_variance.py`.<br>• **#32** `feature/native-completed-planner` (`fb2a729feeb8ecb20f0aa5bbe972ecf9fe139c8e`): completed-planner cold start (`blend=1`) for non-Euler native solvers.<br>• **#33** `fix/krea2-native-untokenize` (`123b63185d17dff9de1bf61c7aae90c3d261de6e`): replaces `convert_ids_to_tokens` with `tokenizer.untokenize(pairs)`. |
| [`xmarre/ComfyUI-ModeExplorer`](https://github.com/xmarre/ComfyUI-ModeExplorer) | `main` @ `26291aeb57765ff181ccca5aa02ff17f3fed5161` (`v0.2.0`) | • **#4** `work/seed-variance-compat` (`99497b5bd281d0b16cc7a6c4342727496fef76f6`, draft): accepts 2 complementary timed positive entries from SLRD `#31`; skips shared endpoints. |
| [`xmarre/ComfyUI-Spectrum-Krea2`](https://github.com/xmarre/ComfyUI-Spectrum-Krea2) | `main` @ `cc66c10d786615c7641950a422dbf6da7d93b892` (`v0.3.0`; PR `#6` merged at `cc66c10` after `#7` `dfe89a673f231c26c40e4a42fd89e41f0b190317`) | All 7 PRs merged. Audited ComfyUI base in `contracts.py:2` is `7ad7adb38f6cbb6c2b0713d3bd44c3fb2b9c8ebe`. SLRD `#33` notes pinned Spectrum `2f4e23c` rejects newer DiT contracts. |
| [`xmarre/ComfyUI-DoRA-Dynamic-LoRA-Loader`](https://github.com/xmarre/ComfyUI-DoRA-Dynamic-LoRA-Loader) | `main` @ `0b4e7afb0cec4a4ac5b35a2dedd2c398aaa2a1b3` (`v1.1.0`) | • **#95** (`97a7efb5ae0a89cd2b4d8c124decc6890470ae54`): UI payload compaction (unrelated).<br>• **#96** (`cc9a4b4ae33dff8ac73ef46da323214202c7343b`, draft): Impact provenance contract test.<br>• **#97** (`68d944abe7c15254cd329d76ed2cc6f87362d00c`): Semantic Control Center.<br>• **#98** (`0e0017f102c1881285eba4cf16ac79e9f1c11cb8`, base `work/semantic-control-v1`): switchable group presets + vacant `counterfactual_groups` stripping. |
| [`xmarre/ComfyUI-Impact-Pack`](https://github.com/xmarre/ComfyUI-Impact-Pack) | `Main` @ `cefd6ec120317b39b02d7ee441dca09b431014a7` | • **#25** (`f8595c01710378f3676cb0b44ae81345543449a9`, draft): adds `wildcard_provenance`.<br>• **#26** (`3a8e8e2467445235864944271ba9108c32304b04`, draft, branched from `Main`): **no** `wildcard_provenance`. |
| [`Comfy-Org/ComfyUI`](https://github.com/Comfy-Org/ComfyUI) | Audited clone @ `4bfeebcfa77eb675902dad46bd702c9f72888af2` | Ref manifest pins `5be6a557ff5171ae6a289b4e00c1794ee0c532c3` + **#18371** (`5350a79cc8dfdbd263eac6d8f5d617e94c762c6c`). Upstream `#18481` & `#18556` motivated SLRD `#33`. |
| [`Comfy-Org/comfy-kitchen`](https://github.com/Comfy-Org/comfy-kitchen) | Ref manifest only (`e259c3de3850a7997e04a3dd3bb91798de06dbfe`) | Overlays **#408** (`379cd1574340cb8a5325d5e16a11ed435b94a5cf`), **#410** (`abaff2808f46740cb6bb9ce2b0eedc9f13b23119`). |
| [`xmarre/ComfyUI-Patcher`](https://github.com/xmarre/ComfyUI-Patcher) | Audited rev `3557053c6d2db27e6d601f74721cb2f9ae71ae54` | Overlay manager; untouched. |

**Terminology:** SLRD `main` has **no** `"semantic_strength"` widget. The two distinct mechanisms are:
- **Selective Token Guidance** (`Krea2TokenGuidance` / `Krea2PromptWeighting`): `gain` (`[2⁻⁸, 2⁸]`, neutral `1`), signed `strength` (`[-8, 8]`, `g = 2^s`, neutral `0`), `residual_coefficient` (`[-8, 8]`, neutral `0`).
- **ASAG Global & Concept Counterfactual Guidance** (`Krea2ASAGSettings`): `strength` (`[0, 30]`), `concept_strength` (`[0, 30]`), `text_attention_gain` (`[0.05, 20]`, neutral `1`).

---

## 3. Complete Semantic Enhancement Execution Path (12 Stages)

```mermaid
flowchart TD
    S1["1. State Manager Text Box (DoRA #97/#98)<br/>semantic_document + workflow overrides"] --> S2["2. Prompt Bridge & Impact Wildcard (#25)<br/>freeze literal JSON + wildcard_provenance"]
    S2 --> S3["3. Krea2SemanticTextEncode (SLRD #30/#33)<br/>Qwen3-VL 4B (12 taps, disable_weights=True)"]
    S3 --> S4["4. Conditioning & Counterfactuals<br/>row indices + optional remove/replace prompt"]
    S4 --> S5["5. Metadata Transport & SeedVar (#31)<br/>JSON provenance + SHA-256 fingerprints"]
    S5 --> S6["6. Krea2ASAGSettings + Krea2TokenGuidance<br/>role_settings() & for_stage() filtering"]
    S6 --> S7["7. SLRD Planner Init (k=0, sigma=1.0)<br/>Krea2NAG post_input + attn1 override"]
    S7 --> S8["8. Planner Sampling (0.75 MP)<br/>txtfusion (unmasked) -> 28 SingleStreamBlocks"]
    S8 --> S9["9. Composition Lock & First-Stage Source<br/>trajectory vs completed_planner_* (PR #32)"]
    S9 --> S10["10. Refinement Stages (intermediate/final)<br/>fresh Krea2NAG + Spectrum Session"]
    S10 --> S11["11. Solver Evals & Accepted Updates<br/>CONST x0 = x_t - sigma*v; Euler / ER-SDE / SA-PECE"]
    S11 --> S12["12. Preview Callback & Wan 2.1 VAE Decode<br/>Latent2RGB(x0_hat pre-update) vs process_latent_out -> VAE"]
```

1. **State Manager Text Box (`DoRA #97/#98`):** [`nodes.py#L6219-L6220`](https://github.com/xmarre/ComfyUI-DoRA-Dynamic-LoRA-Loader/blob/68d944abe7c15254cd329d76ed2cc6f87362d00c/nodes.py#L6219-L6220) outputs `("STRING", "SEMANTIC_SELECTION_V1", "SEMANTIC_POLICY_V1")`. `web/semantic/center.js:1124-1150` stores sparse `options: {}` (relying on SLRD neutral defaults). `state_manager_prompt_bridge.py:588` merges `{**doc["options"], **workflow}` (workflow wins). Targetless groups are omitted; disabled groups stay emitted for counterfactual resolution (`589-592`).
2. **Wildcard Expansion & Provenance (`DoRA #97/#98` → `Impact #25` → `SLRD #30`):** DoRA registers `on_prompt` at index `0` (`state_manager_prompt_bridge.py:1122`). Direct managed links to `ImpactWildcardProcessor.wildcard_text` materialize raw template text into both `wildcard_text` and `populated_text` (`868-895`); `_freeze_semantic_inputs` (`631, 650`) replaces downstream links with canonical sorted JSON literals. Impact `#25` emits `wildcard_provenance` (`wildcards.py:514, 582-592`); `{count$$__name__}` marks expansions untraceable (`653-657`). Impact `Main` / `#26` omit provenance, breaking `mode="selected"` spans.
3. **Krea 2 Semantic Text Encode ([`semantic_nodes.py`](https://github.com/xmarre/ComfyUI-ScaleLockedResidualDiffusion/blob/adb912b3c63dbbd8e7adc87e061e2fa1f361a865/semantic_nodes.py#L176-L378), [`comfy/text_encoders/krea2.py`](https://github.com/Comfy-Org/ComfyUI/blob/4bfeebcfa77eb675902dad46bd702c9f72888af2/comfy/text_encoders/krea2.py#L17-L68)):** Applies `KREA2_TEMPLATE`, runs causal `Qwen3VL_4B` (36 layers, `enable_attention_masks=True`, `layer_norm_hidden_state=False`), taps layers `[2,5,8,11,14,17,20,23,26,29,32,35]` (each = input to layer `k`), strips prefix up to the 2nd `<|im_start|>` (`151644`) + `user` (`872`) + `\n` (`198`), retains trailing `<|im_end|>\n<|im_start|>assistant\n`, flattens to `(B, seq, 12×2560)`. **`disable_weights=True`** ([`qwen3vl.py:194`](https://github.com/Comfy-Org/ComfyUI/blob/4bfeebcfa77eb675902dad46bd702c9f72888af2/comfy/text_encoders/qwen3vl.py#L194)) is an **intentional constraint**.
4. **Conditioning & Counterfactual Generation ([`krea2_semantic.py:1200-1240`](https://github.com/xmarre/ComfyUI-ScaleLockedResidualDiffusion/blob/adb912b3c63dbbd8e7adc87e061e2fa1f361a865/krea2_semantic.py#L1200-L1240)):** Text embeddings are never scaled. Removal/replacement edits prompt text and re-encodes, changing sequence length, causal downstream Qwen3-VL states, and unmasked bidirectional `txtfusion` outputs.
5. **Metadata Transport & Seed Variance (`SLRD #31`):** Row indices + SHA-256 fingerprints travel in conditioning options. [`krea2_seed_variance.py:149-154`](https://github.com/xmarre/ComfyUI-ScaleLockedResidualDiffusion/blob/70511f69cda371d5ddb6ae6fbdf09c5a76eb2d47/krea2_seed_variance.py#L149-L154) emits two complementary timed positive entries around `steps_switchover_percent` (default `25%`), re-binding `source_fingerprints`.
6. **Model Patching & Guider Construction ([`krea2_nag.py:3760-3782`](https://github.com/xmarre/ComfyUI-ScaleLockedResidualDiffusion/blob/adb912b3c63dbbd8e7adc87e061e2fa1f361a865/krea2_nag.py#L3760-L3782), [`slrd_runtime.py:745-769`](https://github.com/xmarre/ComfyUI-ScaleLockedResidualDiffusion/blob/adb912b3c63dbbd8e7adc87e061e2fa1f361a865/slrd_runtime.py#L745-L769)):** `create_cfg_guider` installs per-role `Krea2NAG` via `patches["post_input"]` and `optimized_attention_override`. `token.for_stage(stage, asag_on)` filters active groups per role. `Krea2.extra_conds` ([`model_base.py:2923-2938`](https://github.com/Comfy-Org/ComfyUI/blob/4bfeebcfa77eb675902dad46bd702c9f72888af2/comfy/model_base.py#L2923-L2938)) drops `attention_mask`; `SingleStreamDiT._forward` ([`model.py:351,391`](https://github.com/Comfy-Org/ComfyUI/blob/4bfeebcfa77eb675902dad46bd702c9f72888af2/comfy/ldm/krea2/model.py#L351)) passes `mask=None` (intentional).
7. **SLRD Planner Initialization:** `ModelSamplingFlux(shift=1.15)` returns `timestep(sigma) = sigma`, passed into `timestep_embedding(..., time_factor=1000.0)` ([`model.py:345`](https://github.com/Comfy-Org/ComfyUI/blob/4bfeebcfa77eb675902dad46bd702c9f72888af2/comfy/ldm/krea2/model.py#L345)), so `t = 1000·σ` (`t = 1000.0` at `σ = 1.0`). `Krea2NAG.active()` returns `True` immediately on `k = 0` for `constant` full-window schedules or `end32 <= sigma32 <= start32`.
8. **First-Stage (Planner) Sampling:** Joint sequence is `[positive text | image | optional ref_latents]` (`model.py:365`). `txtfusion` (2 layerwise + 2 sequence refiner blocks) and `txtmlp` run unmasked before the 28 `SingleStreamBlock`s. **Only image-query rows** receive selective token guidance / ASAG inside [`_asag_partitioned`](https://github.com/xmarre/ComfyUI-ScaleLockedResidualDiffusion/blob/adb912b3c63dbbd8e7adc87e061e2fa1f361a865/krea2_nag.py#L3000-L3255) (post-QKV/RoPE, pre-`sigmoid(gate)` and `wo`). Optional `text_residual_strength` (default `False`) scales positive text rows (`krea2_nag.py:2522-2527`).
9. **Composition Lock & Stage Transitions ([`slrd_core.py:820-925`](https://github.com/xmarre/ComfyUI-ScaleLockedResidualDiffusion/blob/adb912b3c63dbbd8e7adc87e061e2fa1f361a865/slrd_core.py#L820-L925), [`slrd_runtime.py:1890-2162`](https://github.com/xmarre/ComfyUI-ScaleLockedResidualDiffusion/blob/adb912b3c63dbbd8e7adc87e061e2fa1f361a865/slrd_runtime.py#L1890-L2162)):** `full_lock_prefix_length` determines `release`. `first_stage_source="trajectory"` (factory default) reconstructs `C_release` from `anchors_x0[:release]` (discarding post-release planner steps bitwise; non-Euler solvers replay locked steps natively). `completed_planner_coupled_noise` (reference workflows; non-Euler cold start added in `PR #32` at `blend=1`) enlarges the completed planner via `sesqui_wan21` and re-noises at `σ_release`.
10. **Subsequent Residual Refinement:** Each intermediate/final stage builds a fresh `Krea2NAG` (re-running `for_stage()`) and fresh `Spectrum` `Session` (`spectrum_krea2_stage="highres"`). With `coarse_lock_strength=0, mid_lock_strength=0`, no band locks apply after release.
11. **Solver Evaluations & Accepted Updates ([`comfy/model_sampling.py:87-101`](https://github.com/Comfy-Org/ComfyUI/blob/4bfeebcfa77eb675902dad46bd702c9f72888af2/comfy/model_sampling.py#L87-L101), [`comfy/samplers.py:609,1221-1229`](https://github.com/Comfy-Org/ComfyUI/blob/4bfeebcfa77eb675902dad46bd702c9f72888af2/comfy/samplers.py#L1221-L1229)):** `CONST`: `x_t = σ·ε + (1−σ)·x_0`, `x_0_hat = x_t − σ·v`. `CFGGuider.outer_predict_noise` returns CFG-combined `x_0_hat` (uncond skipped at `cfg=1.0`). `er_sde` and `sa_solver` (`use_pece=True` runs an extra corrector eval without firing `callback`) apply `offset_first_sigma_for_snr` (`0.999968`) inside the solver loop only.
12. **Preview & VAE Decoding ([`latent_preview.py:15-138`](https://github.com/Comfy-Org/ComfyUI/blob/4bfeebcfa77eb675902dad46bd702c9f72888af2/latent_preview.py#L15-L138), [`comfy/latent_formats.py:789-837`](https://github.com/Comfy-Org/ComfyUI/blob/4bfeebcfa77eb675902dad46bd702c9f72888af2/comfy/latent_formats.py#L789-L837)):** `callback` receives pre-update normalized `Wan21` `x_0_hat`. `LatentPreviewMethod.Auto` uses `Latent2RGBPreviewer` (`16×3` linear projection + bias `[-0.1835, -0.0868, -0.3360]`, `((img+1)/2).clamp(0,1)`). `process_latent_out` runs once at `CFGGuider.inner_sample` exit (`comfy/samplers.py:1256`).

### Six Distinct Trajectory Events (`SIMPLE(8)`, `euler`)

| Event | Exact Occurrence |
|---|---|
| First diffusion model evaluation | Planner `k = 0`, `σ = 1.000000` (`t = 1000.0`). |
| First effective semantic intervention | **Config-dependent:** `k = 0` (`constant`, planner-eligible, non-neutral gain); `k = 1` (`linear_rise` / `smooth_rise`, since `k = 0` has `w = 0.0`); first refinement eval `σ = 0.512844` (for `stage=refinement_only` groups). |
| First sampler iteration | Outer loop `i = 0` in `sample_euler`. |
| First displayed preview | `callback` in `i = 0` **after** forward `0` and **before** `x_0 → x_1` update, via `Latent2RGB(x_0_hat)`. (`sa_solver_pece` never previews corrector calls.) |
| First accepted solver update | After `callback` returns in `i = 0`: `x_1 = x_0 + d_0·(0.956724 − 1.0)`. |
| First structural manifestation | **Unverified without GPU** (requires VAE-decoded `x_0_hat` contact sheets & landmark probes). |

### Intentional Constraints vs Confirmed Implementation Defects / Drift

- **Intentional constraints:** `disable_weights=True`, `attention_mask=None`, `preserve_text_mass` keeping `L_T` fixed, `positive_anchored` competition dropping `R`, `first_stage_source="trajectory"` ignoring post-release planner steps, SLRD rejecting `composition_lock_sigma=1.0` (`nodes.py:1107-1111`), reference workflows assigning `material`/`texture`/`color` to `refinement_only`, ModeExplorer dispersing features instead of steering concept semantics.
- **Confirmed defects / doc drift / edge-case gaps:**
  1. **Doc drift:** [`docs/krea2-prompt-weighting.md:269-273`](https://github.com/xmarre/ComfyUI-ScaleLockedResidualDiffusion/blob/adb912b3c63dbbd8e7adc87e061e2fa1f361a865/docs/krea2-prompt-weighting.md#L269-L273) documents bare `("token", w_1, ...)`, whereas [`krea2_nag.py:1343-1346`](https://github.com/xmarre/ComfyUI-ScaleLockedResidualDiffusion/blob/adb912b3c63dbbd8e7adc87e061e2fa1f361a865/krea2_nag.py#L1343-L1346) nests it inside `("asag", weight, [ramps...,] ("token", ...))`.
  2. **Pin drift:** SLRD `#30` body pins DoRA `#97` to `0e3ba64e`, behind live HEAD `68d944ab`.
  3. **Validation gaps (`DoRA #97/#98` vs `SLRD #30`):** DoRA omits `0 <= sigma_end < sigma_start <= 1` on global `doc["options"]` when `groups` is empty and permits `coefficient` alongside `gain`/`strength` (silently skipped by `controlled_policy`, `semantic_nodes.py:122-124`).
  4. **Dropped anchor coordinates (`SLRD #30`):** `krea2_semantic.py:986-989` drops `(start, end)` on ranged `first`/`all` anchors from DoRA, resolving dynamically via text search.
  5. **Spectrum edge gaps (`cc66c10`):** `adapter.py:196-206` double-counts `nag_regime_reset` per CFG stream; `adapter.py:353-403` skips `enter_nag_regime` / `enter_diffaid_regime` on PECE corrections; `sampling.py:270-275` blocks `PR #31` timed conditioning only for SA-Solver (not the other 8 solvers); ER-SDE has no `sa_isolation` stochastic forecast isolation.
  6. **Shared-endpoint collision (`SLRD #31`):** Default `steps_switchover_percent = 25%` (`percent_to_sigma(0.25) = 0.9045307636260986` FP32) equals `SIMPLE(8)[2]` and `SIMPLE(12)[3]` bit-for-bit, triggering inclusive boundary overlap (`comfy/samplers.py:39-46`) and ModeExplorer `PR #4` `"ambiguous_scheduled_conditioning"` skip.

---

## 4. Mathematical Reconstruction (Attention Allocation vs Output Correction)

**Scope note:** All equations below govern **image-query attention allocation** (post-QKV/RoPE, pre-`sigmoid(gate)` and `wo`). They do **not** directly specify effective model-output correction `Δx_0_hat`.

### 4.1 Disambiguating the Four Mechanisms
1. Ordinary prompt weighting `(word:w)` — **disabled** in Krea 2 (`disable_weights=True`).
2. CFG `x_0^uncond + s_cfg(x_0^cond − x_0^uncond)` — **inactive** in Turbo (`cfg=1.0`).
3. Selective Token Guidance (`krea2_semantic.py`, `krea2_nag.py:3070-3251`) — reweights resolved text rows `[0:L_txt]`.
4. ASAG Global/Concept Counterfactual Guidance (`krea2_guidance_ops.py:1736-1865`) — contrasts `[pos|img]` vs `[ref|img]` / `[concept|img]` / `I`.

### 4.2 Selective Token Guidance
With native image-key partition `(I, L_I)`, positive text partition `(T, L_T)`, disjoint active-region partitions `(H_u, L_u)`, native share `r_u = exp(L_u − L_T)`, and effective per-block log gain `log g_{k,eff}(σ, b) = w_{slot(k)}(σ) · m_k(b) · log g_k` (`g_k = 2^{s_k}`, neutral `g_k = 1`, cap `±30.0` nats at [`krea2_asag.py:95,716`](https://github.com/xmarre/ComfyUI-ScaleLockedResidualDiffusion/blob/adb912b3c63dbbd8e7adc87e061e2fa1f361a865/krea2_asag.py#L95)):

- **`selective_log_odds` ([`krea2_semantic.py:1816-1889`](https://github.com/xmarre/ComfyUI-ScaleLockedResidualDiffusion/blob/adb912b3c63dbbd8e7adc87e061e2fa1f361a865/krea2_semantic.py#L1816-L1889)):**
  - *Rewrite route* (`auto`, effective gain `≥ 0.5`): `S = 1 + ∑_u (g_u − 1) r_u`, `T' = (T + ∑_u (g_u − 1) r_u H_u)/S`, `L'_T = L_T + log S`.
  - *Logsumexp route* (`selective_route="logsumexp"` or `< 0.5`): `L'_T = logsumexp(L_O, {L_u + log g_u})`, `T' = e^{L_O − L'_T} H_O + ∑_u e^{L_u + log g_u − L'_T} H_u`.
  - *`mass_policy`:* `coupled → (T', L'_T)` | `preserve_text_mass → (T', L_T)` (**freezes `p = p_0` and `p − q`!**) | `mass_only → (T, L'_T)`.
  - Triton full-fusion parity verified in [`krea2_asag_triton.py:110-165`](https://github.com/xmarre/ComfyUI-ScaleLockedResidualDiffusion/blob/adb912b3c63dbbd8e7adc87e061e2fa1f361a865/krea2_asag_triton.py#L110-L165) (eligible only when `shared_refs == len(references) == 1`, no diagnostics, no residual, `len(token_parts) <= 2`).
- **`independent_residual` ([`krea2_nag.py:3202-3249`](https://github.com/xmarre/ComfyUI-ScaleLockedResidualDiffusion/blob/adb912b3c63dbbd8e7adc87e061e2fa1f361a865/krea2_nag.py#L3202-L3249)):** `C = ∑_k c_k r_k m (H_k − I)` (`c_k = expm1(w·log g_k)` or `w·c_{k,req}` capped at `±32`), bounded independently (`correction_l2`, `limit=1.0`) or `shared_with_asag`.

### 4.3 ASAG Global & Concept Contrast
In [`krea2_nag.py:2481-2490, 3086-3189`](https://github.com/xmarre/ComfyUI-ScaleLockedResidualDiffusion/blob/adb912b3c63dbbd8e7adc87e061e2fa1f361a865/krea2_nag.py#L2481-L2490):

$$w = s(\sigma) m_{\text{block}} m_{\text{stage}}, \qquad \text{log\_gain} = \log(\text{text\_attention\_gain}) \cdot w \cdot r_{\text{gain}} + \beta \log(N/N_{\text{ref}}) \cdot r_{\text{comp}}$$

*(Note: `β log(N/N_ref)` is not multiplied by `s(σ)`, `m_block`, or `m_stage`.)* With `p = σ(L_s − L_I + log_gain)`, `q = σ(L_R − L_I + log_gain)`:

$$\text{content}(a) = ((1-a)p + aq)(T_s - R), \qquad \text{competition}(a) = (p - q)(aT_s + (1-a)R - I)$$

`positive_anchored` (`a = 1`) drops `R`. Equal-mean-logit cardinality confound: `L_T − L_R = log(N_T / N_R)` (e.g., `N_T=12, N_R=10 ⇒ ΔL=0.1823 ⇒ p−q=+0.0326` at `p_0=0.25`; `N_T=15, N_R=10 ⇒ +0.0682`).

### 4.4 Exact Attention-Allocation Saturation Table (`p_0 = 0.20, r_k = 0.05`)

From [`analytical_results.json`](./analytical_results.json) (reproducible via [`analyze_schedules_and_math.py`](./analyze_schedules_and_math.py)):

| Gain `g` (`s = log₂ g`) | `r'_k` | `log S` | `p'` (`coupled`) | `Δcoeff(H_k)` `preserve` | `Δcoeff(H_k)` `coupled` | `Δcoeff(H_k)` `residual` (uncapped) | `preserve` saturation |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1.0` (`0`) | `0.0500` | `0.0000` | `0.2000` | `0.00000` | `0.00000` | `0.00000` | `0.0%` |
| `1.5` (`+0.58`, ref wf) | `0.0732` | `0.0247` | `0.2040` | **`0.00463`** | `0.00493` | `0.00500` | `2.4%` |
| `2.0` (`+1`) | `0.0952` | `0.0488` | `0.2079` | `0.00905` | `0.00980` | `0.01000` | `4.8%` |
| `8.0` (`+3`) | `0.2963` | `0.3001` | `0.2523` | `0.04926` | `0.06477` | `0.07000` | `25.9%` |
| `16.0` (`+4`) | `0.4571` | `0.5596` | `0.3043` | `0.08143` | `0.12913` | `0.15000` | `42.9%` |
| `64.0` (`+6`) | `0.7711` | `1.4231` | `0.5092` | `0.14422` | `0.38264` | `0.63000` | `75.9%` |
| `256.0` (`+8`, max) | `0.9309` | `2.6210` | `0.7746` | **`0.17618`** | `0.71113` | `2.55000` | **`92.7%`** |

---

## 5. Per-Evaluation Analytical Traces (`SIMPLE(8)` & Dose Asymmetry)

Exact IEEE-754 FP32 knots from `ModelSamplingFlux(shift=1.15)` (`sigma_min=0.000315751`, `offset_first_sigma_for_snr=0.999968334`):

| `k` | `σ_k` (`t = 1000σ`) | `dt` | `W_0.60_C` *(direct linear only!)* | `lin_dec[1,.5]` | `lin_rise[1,.5]` | `sm_rise[1,.5]` | Spectrum `gap/span` (`r=0.5`) | `PR #31` 25% split |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | `1.000000` (`1000.0`) | `0.043276` | **`4.76%`** | `1.0000` | **`0.0000` (inert)** | **`0.0000` (inert)** | — (actual) | entry A |
| 1 | `0.956724` (`956.7`) | `0.052193` | **`6.35%`** | `0.9134` | `0.0866` | `0.0212` | — (actual) | entry A |
| 2 | `0.904531` (`904.5`) | `0.064182` | `8.89%` | `0.8091` | `0.1909` | `0.0954` | `1.2060` (actual) | **EXACT shared knot** |
| 3 | `0.840349` (`840.3`) | `0.080838` | `13.33%` | `0.6807` | `0.3193` | `0.2408` | `0.6723` (actual) | entry B |
| 4 | `0.759511` (`759.5`) | `0.104944` | `22.22%` | `0.5190` | `0.4810` | `0.4715` | `0.5063` (actual) | entry B |
| 5 | `0.654567` (`654.6`) | `0.141723` | **`44.44%`** | `0.3091` | `0.6909` | `0.7724` | `0.4364` (**1st forecast**) | entry B |
| 6 | `0.512844` (`512.8`) | `0.201943` | `0.00%` (post-rel) | `0.0257` | `0.9743` | `0.9981` | `0.4103` (eligible) | entry B |
| 7 | `0.310901` (`310.9`) | `0.310901` | `0.00%` (post-rel) | `0.0000` | `0.0000` | `0.0000` | `0.4145` (tail=actual) | entry B |

- **Direct linear vs total causal influence:** `W_0.60_C` is strictly the closed-form Euler convex weight inside `flow_euler_locked_clean_state`. Early steps still alter `x_{k+1}` nonlinearly and thus affect all downstream predictions `x_0_{k+1}…x_0_5`.
- **Schedule dose asymmetry:** Over `SIMPLE(8)` `[1.0, 0.0]`, `∑w_dec = 5.9394` vs `∑w_rise = 2.0606` (**`2.88×`**). Over `[1.0, 0.5]`, `∑w_dec = 4.2571` vs `∑w_rise = 2.7429` (**`1.55×`**). [`experiment_matrix.json`](./experiment_matrix.json) therefore uses exact dose-matched gains against `B1_const_half_g4` (`7 ln 4 = 9.7041`): `B6_linear_decay_dose_matched_half` (`gain = 9.77`) and `B7_linear_rise_dose_matched_half` (`gain = 34.39`).
- **`first_stage_steps = 4` from `release_sigma = 0.512844`:** `[0.512844, 0.421569, 0.310901, 0.173927, 0.0]`.
- **`SIMPLE(12)`:** `lock=0.65 → release=8 (σ=0.612339)`; `lock=0.60 → release=9 (σ=0.512844)`; `PR #31` `25%` split hits **`k = 3`** (`0.904531`) bit-for-bit in FP32.

---

## 6. Sigma-Aligned Schedule & Saturation Plots

![Krea 2 / SLRD Temporal Schedule Geometry](./sigma_schedules_and_locks.svg)

![Semantic Enhancement Displacement and Saturation Curves](./semantic_saturation_curves.svg)

*Empirical `||Δx_0_hat||`, `p_0(σ)`, `r_k(σ)`, and FFT-band plots require CUDA execution via [`krea2_early_semantic_probe.py`](./krea2_early_semantic_probe.py).*

---

## 7. Same-State Counterfactual Model Evaluation Results

**Status:** **Not executed (no GPU, PyTorch, or Krea 2 weights in this audit VM).**  
**Ready implementation:** [`same_state_counterfactual()`](./krea2_early_semantic_probe.py) calls `CFGGuider.outer_predict_noise` (verified in `comfy/samplers.py:609,1221-1229` to return denoised `x_0_hat`), forwards `model_options` (incl. `sample_sigmas`) and `seed`, isolates CPU+CUDA RNG state, and transfers all FP64 reductions in **one** compact `torch.stack(...).tolist()` sync. See arm `7E_same_state_and_branching` in [`experiment_matrix.json`](./experiment_matrix.json).

---

## 8. Intermediate and Final Image Comparisons

**Status:** **Unavailable without GPU and weights.** Decode saved `.latent` dumps at `σ ∈ [1.0, 0.904531, 0.759511, 0.654567, 0.512844, 0.310901, 0.0]` through the **production `Wan 2.1` VAE** (never `Latent2RGBPreviewer` alone), comparing neutral vs `preserve_text_mass` vs `coupled` vs `independent_residual`, early-only vs late-only, and `Latent2RGB` vs VAE of the identical `x_0_hat`.

---

## 9. Structural (`dwarfism`) vs Appearance (`fish skin`) Assessment

- **Reference-workflow asymmetry (not yet verified in your live WSL graph):** `krea2-advanced.api.json:250` and `pr-30:workflows/semantic-center.api.json:388` tag `subject`/`setting`/`lighting` as `planner_only` and `material`/`texture`/`color` as **`refinement_only`**. If `fish skin` uses `material`/`texture`, it is structurally excluded from the entire planner (`σ > 0.513`).
- **Historical qualitative notes (uncontrolled, weak evidence):** [`docs/research/krea2-asag-positive-anchored-competition-2026-12-07.md:330-346`](https://github.com/xmarre/ComfyUI-ScaleLockedResidualDiffusion/blob/adb912b3c63dbbd8e7adc87e061e2fa1f361a865/docs/research/krea2-asag-positive-anchored-competition-2026-12-07.md#L330-L346) reports better dwarfism proportions under `positive_anchored` vs `symmetric` and worse proportions under rise schedules vs `constant` (no archived seeds, no blind ratings, dose confounded).
- **Anti-confound metrics:** `MEASUREMENT_PROTOCOLS` in [`krea2_early_semantic_probe.py`](./krea2_early_semantic_probe.py) specifies scale-invariant landmark ratios (`head/total`, `torso/leg`, `upper_arm/torso`, `forearm/upper_arm`, `thigh/torso`, `shin/thigh`) for `dwarfism`, and baseline anatomy preservation + skin-masked periodic scale energy + background leakage for `fish skin`.

---

## 10. Independent Adjudication of Hypotheses H1–H7

| Hypothesis | Source-Level Verdict (Intentional vs Defect) | Empirical GPU Status | Primary Source Reference |
|---|---|---|---|
| **H1 — Delayed activation** | Core timestep bug **RULED OUT**. Delays possible via **reference-workflow** `stage=refinement_only`, `linear_rise`/`smooth_rise` (`w=0` at `k=0`), neutral defaults, `ASAG` default `sigma_end=0.5` (**intentional configs**). | Needs live WSL workflow export + runtime trace. | `krea2_nag.py:1258-1275`; `model.py:345`; `semantic-center.api.json:388`. |
| **H2 — High-noise attenuation** | **CONFIRMED attention-allocation ceiling** under `preserve_text_mass` (**intentional constraint**): `Δp = 0`, `Δ(p−q) = 0`, ceiling `p_0(1−r_k)`. Effective `Δx_0_hat` unmeasured. | Needs `p_0(σ)`, `r_k(σ)`, `||Δx_0_hat||`, clip counts. | `krea2_semantic.py:1841-1887`; `krea2_nag.py:3086,3143-3144`. |
| **H3 — Incorrect semantic direction** | **CONFIRMED mechanism** in competition-only ASAG (`R` dropped by design) + counterfactual removal `log(N_T/N_R)` confound. | Needs `cos(T−R, content)` & localization probe. | `krea2_guidance_ops.py:1752-1796`; `krea2_semantic.py:1200-1240`. |
| **H4 — Composition lock / planner conflict** | **Partially CONFIRMED (by design):** `trajectory` discards post-release planner steps; `completed_planner_*` transfers at `0.512844` with zero band locks (`coarse=mid=0`), while `for_stage()` partitions `planner_only` vs `refinement_only`. | Needs `C1`–`C6` comparison & branching `E1`. | `slrd_runtime.py:1890-1919`; `slrd_core.py:902-924`; `krea2_nag.py:3777`. |
| **H5 — Model-intrinsic semantic timing** | Plausible (Krea 2 Turbo uses 8-step TDM distillation; `TSGate` `arXiv:2609.34539` shows early DiT text collapse). | **Unverified** — requires `A5` + `E0_same_state_x0`. | Literature only. |
| **H6 — Preview artifact** | **CONFIRMED mechanism (intentional):** `Latent2RGBPreviewer` linear `16×3` projection on pre-update normalized `Wan21` `x_0_hat`; `sa_solver_pece` skips corrector previews. | Needs side-by-side `Latent2RGB` vs VAE decode. | `latent_preview.py:60-83,120-138`; `sampling.py:1920-1923`. |
| **H7 — Acceleration / solver interaction** | **CONFIRMED edge-case gaps:** Spectrum keeps `k=0..4` actual on `SIMPLE(8)` (`r=0.5`), **but** ER-SDE lacks `sa_isolation`, `bootstrap=True` holds `H_0`, `PR #31` `25%` collides with `SIMPLE(8)` `k=2` & omits non-SA Spectrum block, ModeExplorer `full_spectrum=True` retains cross-boundary anchors. | Needs `D0`–`D5` GPU runs. | `forecast.py:71-103`; `adapter.py:196-208,282-351`; `sampling.py:270-275`. |

---

## 11. Identified Root Causes and Contributing Factors (Ranked)

1. **`mass_policy = "preserve_text_mass"` + low ref `gain = 1.5` (H2, intentional design ceiling in ref workflows).**
2. **Stage-role partitioning (`refinement_only` on `material`/`texture`/`color`, `planner_only` on `subject`/`setting`/`lighting`) (H1/H4, ref workflow policy).**
3. **Competition-only positive-anchored ASAG + length-changing counterfactual removal (H3, intentional basis + confound).**
4. **Low direct linear Euler weight at `k=0..1` (`11.11%` in `C_release`) + inert `k=0` on rise schedules + `2.88×` / `1.55×` dose asymmetry (H1/H2/H4).**
5. **Linear `Latent2RGBPreviewer` on pre-update high-noise `Wan21` `x_0_hat` (H6).**
6. **Cross-subsystem edge gaps (H7 defects/drift):** `PR #31` `25%` shared-endpoint collision, ER-SDE lacking `sa_isolation`, `bootstrap=True` hold, DoRA/SLRD `#97`/`#30` validation & pin drift.
7. **TDM-distilled model-intrinsic timing (H5, unverified).**

---

## 12. Cross-Subsystem Effects & Primary Literature

- **ModeExplorer (`main` / `pr-4`):** Diversity/dispersion only (FSG / DetNO / ReDiverse `Conc=TV/PR`), not semantic concept adherence. Upstream ReDiverse GenEval tables reproduced in `ModeExplorer/docs/rediverse.md:46-53` show slight CLIPScore/ImageReward drops as diversity increases. `main` skips `PR #31` timed conditioning; `pr-4` skips shared endpoint `k=2` (`SIMPLE(8)`). Prior qualitative logs note duplication with ASAG + ModeExplorer.
- **Spectrum-Krea2 (`cc66c10`):** Compatible with SLRD `#29, #30, #32, #33`; partial mismatch with `#31` (blocks SA-Solver only, splits UUID streams without resetting multistep state on other 8 solvers). Archived 3920×5888 ER-SDE timing showed `114.88 s` vs `112.35 s` native.
- **ComfyUI / DoRA / Impact:** Pair `SLRD #30` + `DoRA #97/#98` + `Impact #25` (not `#26`/`Main`) for `mode="selected"` spans over wildcards. Reconcile `DoRA #97` pin SHA.
- **Primary literature:** *FSG* (`arXiv:2606.27371`), *ReDiverse* (`arXiv:2611.18550`), *DivIn* (`arXiv:2606.02453`), *DetNO* (`arXiv:2610.22267`) address diversity collapse rather than concept adherence. *Guidance Interval* (`arXiv:2404.07724`), *Generation Phases of Flow Matching* (`arXiv:2510.24830`), *TSGate* (`arXiv:2609.34539` — template sinks & collapsed early image-to-text attention), *TIDE* (`arXiv:2603.08928`), *Getting Your Guidance Weights Right* (`arXiv:2610.03503`), *Coupled Guidance for Flow Matching* (`arXiv:2610.40109`), and *Annealing Guidance Scale* (`arXiv:2506.24108`) motivate phase-aware probing and matched-dose schedules. *Krea 2 Technical Report* (June 2026) documents TDM 8-step distillation over K2 Raw.

---

## 13. Ranked Architectural Recommendations

*(Proposed only — NOT implemented on this branch.)*

1. **A/B `mass_policy="coupled"` vs `"preserve_text_mass"` and `stage=all` (0 extra DiT calls; config only; check duplication risk).**
2. **A/B matched-length counterfactual `content_strength > 0` (disables LSE-only / Triton full fusion; isolates H3).**
3. **Dose-matched `constant`/`linear_decay` vs `linear_rise` schedules (`B1`, `B6`, `B7`; avoids inert `k=0`).**
4. **Small contract PRs for confirmed defects/drift:** `PR #31` knot-aware split warning, `Spectrum` `nag_regime_reset` & ER-SDE guard/warning, `DoRA #97` validation & pin SHA sync, `docs/krea2-prompt-weighting.md` nested regime key doc fix.
5. **Responsiveness-gated adaptive guidance** *(only if Phase 0 confirms H2/H5 after #1–#3)*.
6. **Band-/structure-aware decomposition** *(only if `7E` shows high-freq noise dominates early `Δx_0_hat`; low freq ≠ semantics/geometry)*.
7. **Internal feature/gate steering (e.g., TSGate-style)** *(only if `A5`/`E0` prove output-space guidance fails at `k=0..2`)*.

---

## 14. Proposed Implementation Plan (Gated)

- **Phase 0 (current):** Export your **actual** WSL ComfyUI API workflow, generate `7A`–`7D` via [`build_experiment_workflows.py`](./build_experiment_workflows.py) (zero checkout edits), run `7E` via [`krea2_early_semantic_probe.py`](./krea2_early_semantic_probe.py) (`patch_slrd_runtime` + `same_state_counterfactual`), collect `Wan 2.1` VAE contact sheets and landmark tables.
- **Phase 1 (conditional):** Apply only the minimal workflow/contract PR fixes justified by Phase 0 data, landing on the correct PR (`#29`–`#33` / `DoRA #97` / `Spectrum`).
- **Phase 2 (conditional):** Consider adaptive or internal-feature interventions only if residual H5 persists after Phase 1.

---

## 15. Regression Risks & Validation Requirements

- Preserve neutral-strength bitwise identity (`gain=1.0`, `strength=0.0`, `residual_coefficient=0.0`).
- Verify passive probe RNG preservation (`rng_preserved=True` in `SameStateDeltaRecord`) and compare against a `diagnostics=False` baseline (SLRD's built-in `diagnostics=True` disables `anchored_fast_path` and Triton full fusion).
- Keep `spark_partition_witness()` 5-tuple contract intact for Spectrum and preserve `#29 → #30 → #31 → #32 → #33` independence.
- Never extrapolate empirical image quality from CPU tests, synthetic tensors, or single CLIP scores.

---

## 16. Reproducible Kit & Evidence Index

See [`README.md`](./README.md) for zero-edit WSL integration points and step-by-step execution commands. Files in this directory:
`INVESTIGATION_REPORT.md`, `README.md`, `source_revisions.json`, `analyze_schedules_and_math.py`, `analytical_results.json`, `generate_svgs.py`, `sigma_schedules_and_locks.svg`, `semantic_saturation_curves.svg`, `experiment_matrix.json`, `krea2_early_semantic_probe.py`, `build_experiment_workflows.py`.

---

## 17. Explicit Limitations & Unresolved Questions

- No GPU, PyTorch, CUDA/Triton kernels, or Krea 2 checkpoint weights available during this audit.
- Live WSL workflow JSON (`mass_policy`, `content_strength`, `group_overrides`, `sigma_schedule`, `first_stage_source`, active PR overlay SHAs) not inspected directly.
- `ComfyUI` clone was `4bfeebc`, not ref-manifest `5be6a55 + #18371`.
- Open Phase 0 questions: actual `p_0(σ)` / `r_k(σ)` on template sink vs target tokens; explicit ordinary `"achondroplasia dwarfism"` `Δx_0_hat` at `k=0`; earliest `σ` where `E1` branching stops shifting skeletal ratios without ghosting.

---

## Direct Answers to the 10 Closing Questions

1. **Is semantic enhancement actually active during the first model evaluation?**  
   **Yes** under `constant` windows containing `1.0`, non-neutral gain, and planner-eligible groups (`t = 1000·σ`, `offset_first_sigma_for_snr = 0.999968`). **No** under `linear_rise`/`smooth_rise` (`w=0` at `k=0`), **no** for `stage=refinement_only` groups (as in the reference workflows' `material`/`texture`/`color`), and **no** at neutral defaults.
2. **Does it produce a meaningful correction at high sigma?**  
   **Unverified in model-output space (`Δx_0_hat`).** In attention-allocation space, `preserve_text_mass` freezes `p` and `p − q` and caps shift strictly below `p_0(1 − r_k)` (`+0.46%` at `p_0=0.20, r_k=0.05, gain=1.5`).
3. **Is that correction integrated into the accepted latent trajectory?**  
   **Yes** for every active actual forward (`k=0..4` on `SIMPLE(8)` even with default Spectrum), **except** `bootstrap=True` holds `H_0` at `k=1` and `first_stage_source="trajectory"` discards post-release planner steps (`k=6,7`). Direct linear Euler weight of `k=0..1` in `C_release` is `11.11%` (excluding nonlinear indirect propagation through `x_{k+1}`).
4. **Does it influence global anatomical structure before composition locking?**  
   **Implementation-wise yes; empirically unverified.** Historical qualitative notes suggest early positive-anchored guidance helps dwarfism proportions vs rise schedules, but lacked dose matching and archives.
5. **Is the apparent delay attributable to the preview mechanism?**  
   **Partially plausible, unverified.** `Latent2RGBPreviewer` linearly projects pre-update normalized `Wan21` `x_0_hat` (and `sa_solver_pece` skips corrector previews). Matched VAE decodes are required to isolate preview lag.
6. **Does SLRD suppress, preserve or overwrite early semantic corrections?**  
   Preserves pre-release planner predictions (`anchors_x0[:release]` under `trajectory`, or completed planner under `completed_planner_*`, zero band locks when `coarse=mid=0`); discards post-release planner steps under `trajectory`; turns off `planner_only` groups in refinement and excludes `refinement_only` groups from the planner. Refinement overwrite without anchors is **unverified**.
7. **Are structural concepts and appearance concepts responding differently?**  
   Forced to differ in reference workflows (`subject=planner_only`, `material`/`texture`/`color=refinement_only`). Intrinsic Krea 2 sensitivity differences under identical `stage=all` settings are **unverified**.
8. **Is the existing architecture mathematically correct but empirically insufficient?**  
   Core math is exact and clean; reference policy choices (`preserve_text_mass`, `content_strength=0`, `anchor=1`, `refinement_only`, low `gain=1.5`) intentionally limit mass amplification and content contrast. Whether fixing policy alone suffices vs TDM distillation rigidity (H5) is **unverified**.
9. **Would earlier or differently targeted semantic enhancement materially improve final adherence?**  
   **Unverified empirically.** Top testable candidates: `mass_policy="coupled"`, length-matched `content_strength > 0`, `stage=all` on appearance groups, and dose-matched schedules (`B1`/`B6`/`B7`).
10. **Can the improvement be achieved without compromising image quality, diversity or generation performance?**  
    **Unverified empirically.** `coupled` and `stage=all` add zero DiT calls (content contrast adds a reference partition and disables Triton full fusion), but elevated early `p'` carries duplication/over-guidance/diversity risks (`arXiv:2404.07724`). Multi-seed VAE/landmark/diversity checks are mandatory.
