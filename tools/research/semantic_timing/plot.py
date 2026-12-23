import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
r = json.load(open("out/same_state.json")); print(len(r))
A = (("c4", "coupled, gain 4", "#257de0"), ("c16", "coupled, gain 16", "#f47230"), ("r16", "independent_residual, gain 16", "#00b894"))
plt.rcParams.update({"font.size": 10, "text.color": "#191919", "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666"})
f, ax = plt.subplots(2, 2, figsize=(9.5, 6.4), sharex=True, sharey="row")
for c, (k, t) in enumerate((("dwarf", "dwarfism"), ("fish", "fish-like skin"))):
    for q, (m, l) in enumerate((("rel", "correction RMS / x0 RMS"), ("integrated", "correction integrated by the step (RMS)"))):
        a = ax[q][c]
        for n, lab, col in A:
            p = sorted((d["sigma"], d[m]) for d in r if d["concept"] == k and d["arm"] == n); a.plot([x for x, _ in p], [y for _, y in p], "-o", color=col, lw=2, ms=6, label=lab)
        a.grid(axis="y", color="#e6e6e6", lw=.8); a.set_axisbelow(True); [a.spines[s].set_visible(False) for s in ("top", "right", "left")]; a.set_ylim(0)
        if q == 0: a.set_title(t, loc="left", fontsize=11)
        else: a.set_xlabel("sigma (sampling runs left to right)")
        if c == 0: a.set_ylabel(l)
ax[0][0].invert_xaxis(); h, l = ax[0][0].get_legend_handles_labels(); f.legend(h, l, loc="upper center", ncol=3, frameon=False); f.tight_layout(rect=(0, 0, 1, .95)); f.savefig("out/img/correction.png", dpi=150)
