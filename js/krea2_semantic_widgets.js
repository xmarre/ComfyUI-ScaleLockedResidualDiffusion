// Krea 2 Token Guidance: grey out controls that have no effect for the chosen mode.
// Display only: stored values are never changed. The node treats the stored value of an inactive
// control (projection outside independent_residual with an independent budget, a non-coupled
// mass_policy or a forced selective_route outside selective_log_odds, residual coefficients outside
// residual_parameterization=signed_coefficient, gains and strengths with it) as inactive, logs it,
// and applies it again when the mode makes the control active. Backend validation stays
// authoritative for active controls.
import { app } from "../../scripts/app.js";
import { ComfyWidgets } from "../../scripts/widgets.js";

const RESIDUAL_ONLY = ["normalization", "correction_limit", "budget", "mass_basis", "projection"];
const ATTENTION_ODDS = ["gain", "group_gains", "strength", "group_strengths"];
const COEFFICIENTS = ["residual_coefficient", "group_coefficients"];
const RETENTIONS = ["orthogonal_retention", "parallel_retention", "expansive_retention", "contractive_retention"];

// Expansion controls of the encoder: they stay active when a Text Box supplies the selection.
const EXPANSION = ["semantic_expand", "semantic_seed", "expand_pool_mode", "expand_reject_duplicates"];
const EXPANSION_RESULT = "expansion_result";

// The seed's "control after generate" widget has a translated label but belongs to the seed widget.
function isExpansionControl(node, w) {
    return EXPANSION.includes(w.name) || w.name === EXPANSION_RESULT
        || EXPANSION.some((name) => widget(node, name)?.linkedWidgets?.includes(w));
}

// Read-only text with the names that the encoder chose in the last run. Never saved with the workflow.
function showExpansion(node, lines) {
    let w = widget(node, EXPANSION_RESULT);
    if (!lines?.length) {
        if (w) node.widgets.splice(node.widgets.indexOf(w), 1);
        return;
    }
    if (!w) {
        w = ComfyWidgets.STRING(node, EXPANSION_RESULT, ["STRING", {multiline: true}], app).widget;
        w.serialize = false;
        w.options = {...w.options, serialize: false};
        w.serializeValue = () => undefined;
        if (w.inputEl) w.inputEl.readOnly = true;
    }
    w.value = lines.join("\n");
    node.setDirtyCanvas?.(true, true);
}

function widget(node, name) {
    return (node.widgets || []).find((w) => w.name === name);
}

function setActive(node, name, active) {
    const w = widget(node, name);
    if (!w) return;
    w.disabled = !active;
}

function refresh(node) {
    const encoder = node.comfyClass === "Krea2SemanticTextEncode";
    const port = encoder ? "semantic_selection" : "semantic_policy";
    const linked = node.inputs?.some(input => input.name === port && input.link != null);
    for (const w of node.widgets || []) {
        if (encoder && (w.name === "text" || isExpansionControl(node, w))) continue;
        if (linked && !w.__semanticBackup) {
            w.__semanticBackup = {label: w.label, disabled: w.disabled};
            w.label = (w.label || w.name) + " (Text Box)";
            w.disabled = true;
        } else if (!linked && w.__semanticBackup) {
            Object.assign(w, w.__semanticBackup);
            delete w.__semanticBackup;
        }
    }
    if (linked || encoder) {
        node.setDirtyCanvas?.(true, true);
        return;
    }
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
        if (!["Krea2TokenGuidance", "Krea2SemanticTextEncode"].includes(node.comfyClass)) return;
        const connections = node.onConnectionsChange;
        node.onConnectionsChange = function (...args) {
            const result = connections?.apply(this, args);
            queueMicrotask(() => refresh(node));
            return result;
        };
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
        if (node.comfyClass === "Krea2SemanticTextEncode") {
            const executed = node.onExecuted;
            node.onExecuted = function (output, ...args) {
                const result = executed?.call(this, output, ...args);
                showExpansion(this, output?.semantic_expansion);
                return result;
            };
            const enabled = widget(node, "semantic_expand");
            if (enabled) {
                const toggled = enabled.callback;
                enabled.callback = function (value, ...args) {
                    const result = toggled?.call(this, value, ...args);
                    if (!value) showExpansion(node, null);
                    return result;
                };
            }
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
