// Krea 2 Token Guidance / Prompt Weighting: grey out controls that have no effect for the chosen mode.
// Display only: values are never changed, and the backend validation stays authoritative.
import { app } from "../../scripts/app.js";

const RESIDUAL_ONLY = ["normalization", "correction_limit", "budget", "mass_basis", "projection"];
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
    node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
    name: "ScaleLocked.Krea2SemanticWidgets",
    nodeCreated(node) {
        if (node.comfyClass !== "Krea2TokenGuidance") return;
        for (const name of ["mode", "budget", "projection"]) {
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
