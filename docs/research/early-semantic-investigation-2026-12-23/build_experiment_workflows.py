#!/usr/bin/env python3
"""Zero-edit ComfyUI API workflow generator & optional HTTP submitter for matrix 7A-7D.

Requires ONLY Python 3.10+ stdlib. Never modifies any file in your ComfyUI or
SLRD checkout. Export your ACTUAL installed workflow from ComfyUI as API JSON
(`File -> Export (API)`), then generate matched-seed counterfactual variants:

  python3 build_experiment_workflows.py \\
      --base-workflow /path/to/my_exported_workflow.api.json \\
      --matrix experiment_matrix.json \\
      --probe dwarfism_structural \\
      --out-dir ./generated_workflows

Optionally submit sequentially to a running ComfyUI server:

  python3 build_experiment_workflows.py ... --submit http://127.0.0.1:8188

Safety rules:
- If `Krea2TokenGuidance` receives a linked `semantic_policy` (or
  `Krea2SemanticTextEncode` receives a linked `semantic_selection`) from
  `State Manager Text Box`, manual widgets are ignored by SLRD PR #30.
  This script detects those links and either fails loudly (default) or
  explicitly detaches them ONLY inside the emitted JSON copies when
  `--detach-state-manager-links` is passed (never touching your saved graph).
- Records `base_workflow_snapshot.json` and `effective_manifest.json` so
  reference-workflow defaults are never confused with your actual settings.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple


def _find_nodes(graph: Dict[str, Any], class_types: Tuple[str, ...]) -> List[str]:
    return [
        nid for nid, node in graph.items()
        if isinstance(node, dict) and node.get("class_type") in class_types
    ]


def _is_link(val: Any) -> bool:
    return isinstance(val, list) and len(val) == 2 and isinstance(val[0], str)


def _apply_probe_prompts(
    graph: Dict[str, Any],
    enc_id: str,
    prompt_text: str,
    targets_text: str,
    *,
    detach_sm: bool,
) -> None:
    inp = graph[enc_id].setdefault("inputs", {})
    if _is_link(inp.get("semantic_selection")) and not detach_sm:
        raise SystemExit(
            f"Node {enc_id} (Krea2SemanticTextEncode) has a linked semantic_selection "
            "(likely State Manager Text Box). SLRD PR #30 ignores manual widgets when "
            "linked. Re-run with --detach-state-manager-links to override in emitted "
            "diagnostic JSON copies only."
        )
    if detach_sm:
        inp.pop("semantic_selection", None)
    inp["text"] = prompt_text
    inp["targets"] = targets_text
    inp["wildcard_provenance"] = inp.get("wildcard_provenance") if detach_sm is False else None
    if inp["wildcard_provenance"] is None:
        inp.pop("wildcard_provenance", None)


def _apply_arm(
    base: Dict[str, Any],
    arm: Dict[str, Any],
    probe_cfg: Dict[str, Any],
    *,
    seed: int,
    detach_sm: bool,
    enable_handoff_diag: bool,
    enable_token_diag: bool,
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    notes: List[str] = []
    if arm.get("node") == "KSampler":
        notes.append("Skipped auto-build: requires manual native single-res KSampler graph (arm C0).")
        return None, notes
    if any(isinstance(v, str) and v.startswith("sweep:") for v in arm.values()):
        notes.append("Expand sweep:[...] manually or via wrapper loop.")
        return None, notes

    g = copy.deepcopy(base)
    slrd_ids = _find_nodes(g, ("Krea2TurboFlowAlignedRegenerate",))
    asag_ids = _find_nodes(g, ("Krea2ASAGSettings",))
    tok_ids = _find_nodes(g, ("Krea2TokenGuidance",))
    enc_ids = _find_nodes(g, ("Krea2SemanticTextEncode",))
    spec_ids = _find_nodes(g, ("SpectrumApplyKrea2",))
    me_ids = _find_nodes(g, ("ModeExplorerKrea2",))

    if len(slrd_ids) != 1:
        raise SystemExit(f"Expected 1 Krea2TurboFlowAlignedRegenerate node, found {len(slrd_ids)}: {slrd_ids}")
    slrd = g[slrd_ids[0]].setdefault("inputs", {})
    slrd["seed"] = int(seed)
    if enable_handoff_diag:
        slrd["handoff_diagnostics"] = "log_and_save_latents"

    if enc_ids:
        enc_id = enc_ids[0]
        prompt_key = arm.get("prompt_key", "target_prompt")
        if prompt_key not in probe_cfg:
            raise SystemExit(f"Unknown prompt_key {prompt_key!r} for arm {arm['id']}")
        _apply_probe_prompts(g, enc_id, probe_cfg[prompt_key], probe_cfg.get("targets", ""), detach_sm=detach_sm)

    if tok_ids:
        tok_inp = g[tok_ids[0]].setdefault("inputs", {})
        if _is_link(tok_inp.get("semantic_policy")) and not detach_sm:
            raise SystemExit(
                f"Node {tok_ids[0]} (Krea2TokenGuidance) has a linked semantic_policy "
                "(likely State Manager Text Box). Re-run with --detach-state-manager-links "
                "to override inside emitted JSON copies only."
            )
        if detach_sm:
            tok_inp.pop("semantic_policy", None)
        if enable_token_diag:
            tok_inp["diagnostics"] = True
        for k in ("mode", "gain", "strength", "mass_policy", "sigma_start", "sigma_end", "schedule", "stage_scope"):
            if k in arm:
                tok_inp[k] = arm[k]
        if "token_enabled" in arm:
            tok_inp["enabled"] = bool(arm["token_enabled"])
        if arm.get("group_stage") == "all":
            tok_inp["group_overrides"] = ""
            tok_inp["stage_scope"] = "all"
        elif arm.get("group_stage") in ("planner_only", "refinement_only"):
            tok_inp["group_overrides"] = ""
            tok_inp["stage_scope"] = arm["group_stage"]

    if asag_ids:
        asag_inp = g[asag_ids[0]].setdefault("inputs", {})
        if "asag_enabled" in arm:
            asag_inp["enabled"] = bool(arm["asag_enabled"])
        for k in ("content_strength", "competition_strength", "reference_mode", "sigma_start", "sigma_end", "sigma_schedule"):
            if k in arm:
                asag_inp[k] = arm[k]

    for k in (
        "first_stage_source", "composition_lock_sigma", "coarse_lock_strength",
        "mid_lock_strength", "sampler_name", "sa_planner_spectrum_forecasts",
    ):
        if k in arm:
            slrd[k] = arm[k]

    if spec_ids:
        spec_inp = g[spec_ids[0]].setdefault("inputs", {})
        for k in ("warmup", "bootstrap", "extrapolation_guard_enabled", "max_extrapolation_span_ratio", "sa_pece_forecast_policy"):
            if k in arm:
                spec_inp[k] = arm[k]
        if "spectrum_enabled" in arm:
            spec_inp["enabled"] = bool(arm["spectrum_enabled"])

    if me_ids and "mode_explorer_enabled" in arm:
        g[me_ids[0]].setdefault("inputs", {})["enabled"] = bool(arm["mode_explorer_enabled"])

    if "seed_variance_enabled" in arm and arm["seed_variance_enabled"]:
        notes.append("Arm requires Krea2SemanticSeedVariance (SLRD PR #31) inserted on positive conditioning.")

    save_ids = _find_nodes(g, ("SaveImage",))
    for sid in save_ids:
        g[sid].setdefault("inputs", {})["filename_prefix"] = f"EarlySemanticDiag/{arm['id']}_s{seed}"
    return g, notes


def _submit_and_wait(server: str, prompt_graph: Dict[str, Any], timeout_s: int = 900) -> Dict[str, Any]:
    url = server.rstrip("/") + "/prompt"
    data = json.dumps({"prompt": prompt_graph}).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as resp:
        queued = json.loads(resp.read().decode("utf-8"))
    pid = queued["prompt_id"]
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        with urllib.request.urlopen(server.rstrip("/") + f"/history/{pid}", timeout=30) as hresp:
            hist = json.loads(hresp.read().decode("utf-8"))
        if pid in hist:
            return {"prompt_id": pid, "status": "completed", "history": hist[pid]}
        time.sleep(1.5)
    return {"prompt_id": pid, "status": "timeout"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-workflow", type=Path, required=True, help="Exported ComfyUI API workflow JSON.")
    p.add_argument("--matrix", type=Path, required=True, help="experiment_matrix.json path.")
    p.add_argument("--probe", choices=("dwarfism_structural", "fish_skin_appearance"), required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="*", default=[42], help="Matched seeds (default: 42).")
    p.add_argument("--groups", nargs="*", default=["7A_conditioning_controls", "7B_temporal_controls", "7C_architecture_controls", "7D_acceleration_controls"])
    p.add_argument("--detach-state-manager-links", action="store_true", help="Detach semantic_selection/semantic_policy links in emitted JSON copies only.")
    p.add_argument("--handoff-diagnostics", action="store_true", help="Set handoff_diagnostics='log_and_save_latents'.")
    p.add_argument("--token-diagnostics", action="store_true", help="Set Krea2TokenGuidance diagnostics=True.")
    p.add_argument("--submit", type=str, default=None, help="Optional ComfyUI server URL, e.g. http://127.0.0.1:8188")
    args = p.parse_args()

    base = json.loads(args.base_workflow.read_text(encoding="utf-8"))
    matrix = json.loads(args.matrix.read_text(encoding="utf-8"))
    probe_cfg = matrix["probes"][args.probe]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "base_workflow_snapshot.json").write_text(json.dumps(base, indent=2), encoding="utf-8")

    manifest: List[Dict[str, Any]] = []
    for grp in args.groups:
        arms = matrix["matrix"].get(grp, [])
        for arm in arms:
            for seed in args.seeds:
                wf, notes = _apply_arm(
                    base, arm, probe_cfg,
                    seed=seed,
                    detach_sm=args.detach_state_manager_links,
                    enable_handoff_diag=args.handoff_diagnostics,
                    enable_token_diag=args.token_diagnostics,
                )
                entry: Dict[str, Any] = {
                    "group": grp,
                    "arm_id": arm["id"],
                    "seed": seed,
                    "probe": args.probe,
                    "notes": notes,
                    "path": None,
                }
                if wf is not None:
                    out_file = args.out_dir / f"{grp}__{arm['id']}__s{seed}.api.json"
                    out_file.write_text(json.dumps(wf, indent=2), encoding="utf-8")
                    entry["path"] = str(out_file.name)
                    if args.submit:
                        entry["submission"] = _submit_and_wait(args.submit, wf)
                manifest.append(entry)

    (args.out_dir / "effective_manifest.json").write_text(json.dumps({
        "base_workflow": str(args.base_workflow),
        "probe": args.probe,
        "detached_state_manager_links": bool(args.detach_state_manager_links),
        "handoff_diagnostics": bool(args.handoff_diagnostics),
        "token_diagnostics": bool(args.token_diagnostics),
        "generated_count": sum(1 for m in manifest if m["path"] is not None),
        "skipped_count": sum(1 for m in manifest if m["path"] is None),
        "arms": manifest,
    }, indent=2), encoding="utf-8")
    print(
        f"Wrote {sum(1 for m in manifest if m['path'] is not None)} workflow(s) "
        f"({sum(1 for m in manifest if m['path'] is None)} skipped) to {args.out_dir}"
    )


if __name__ == "__main__":
    main()
