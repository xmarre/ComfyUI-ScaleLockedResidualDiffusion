// Krea 2 Token Guidance: grey out controls that have no effect for the chosen mode.
// Display only: stored values are never changed. The node treats the stored value of an inactive
// control (projection outside independent_residual with an independent budget, a non-coupled
// mass_policy or a forced selective_route outside selective_log_odds, residual coefficients outside
// residual_parameterization=signed_coefficient, gains and strengths with it) as inactive, logs it,
// and applies it again when the mode makes the control active. Backend validation stays
// authoritative for active controls.
import { app } from "../../scripts/app.js";

const RESIDUAL_ONLY = ["normalization", "correction_limit", "budget", "mass_basis", "projection"];
const ATTENTION_ODDS = ["gain", "group_gains", "strength", "group_strengths"];
const COEFFICIENTS = ["residual_coefficient", "group_coefficients"];
const RETENTIONS = ["orthogonal_retention", "parallel_retention", "expansive_retention", "contractive_retention"];

function widget(node, name) {
    return (node.widgets || []).find((w) => w.name === name);
}

function setActive(node, name, active) {
    const w = widget(node, name);
    if (!w) return;
    w.disabled = !active;
}

function refresh(node) {
    const mode = widget(node, "mode")?.value;
    const residual = mode === "independent_residual";
    for (const name of RESIDUAL_ONLY) setActive(node, name, residual);
    const independent = residual && widget(node, "budget")?.value === "independent";
    setActive(node, "normalization", independent);
    setActive(node, "correction_limit", independent);
    setActive(node, "projection", independent);
    const projected = independent && widget(node, "projection")?.value === true;
    for (const name of RETENTIONS) setActive(node, name, projected);
    setActive(node, "mass_policy", !residual);
    setActive(node, "selective_route", !residual);
    setActive(node, "residual_parameterization", residual);
    const signed = residual && widget(node, "residual_parameterization")?.value === "signed_coefficient";
    for (const name of COEFFICIENTS) setActive(node, name, signed);
    for (const name of ATTENTION_ODDS) setActive(node, name, !signed);
    node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
    name: "ScaleLocked.Krea2SemanticWidgets",
    nodeCreated(node) {
        if (node.comfyClass !== "Krea2TokenGuidance") return;
        for (const name of ["mode", "budget", "projection", "residual_parameterization"]) {
            const w = widget(node, name);
            if (!w) continue;
            const original = w.callback;
            w.callback = function (...args) {
                const result = original?.apply(this, args);
                refresh(node);
                return result;
            };
        }
        const configure = node.onConfigure;
        node.onConfigure = function (...args) {
            const result = configure?.apply(this, args);
            refresh(node);
            return result;
        };
        refresh(node);
    },
});
