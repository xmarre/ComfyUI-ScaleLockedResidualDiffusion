SV = S["krea2_seed_variance"].Krea2SemanticSeedVariance()
def noisy(C, seed): return SV.apply(CONDS[C]["cond"], 50., 1., 20., "noise on all steps", 25., seed, "beginning", 0., False)[0]
for C in ("dwarf", "fish"):
    for k in (0, 1): CONDS[f"{C}N{k}"] = dict(CONDS[C], cond=noisy(C, k))
sg = sigmas(STEPS); rows = []
dot = lambda a, b: float((a.double() * b.double()).sum())
for C in ("dwarf", "fish"):
    xs, _ = run(sg, noise(HW, 1), C)
    for i in (0, 1):
        x, s = xs[i], float(sg[i]); base = ev(x, s, C); none = ev(x, s, f"{C}:none"); dc = base - none
        for a in (f"{C}:c16", f"{C}N0", f"{C}N1", f"{C}N0:c16"):
            p = ev(x, s, a); rows.append(dict(concept=C, step=i, sigma=s, arm=a, rel=rms(p - base) / rms(base), noise_over_concept=rms(p - base) / rms(dc),
                concept_projection=dot(p - none, dc) / dot(dc, dc), cos_total=cos(p - none, dc))); print(rows[-1], flush=True)
    json.dump(rows, open(f"{OUT}/seed_variance.json", "w"), indent=1)
R = {}
for C in ("dwarf", "fish"):
    for n, a in {"noisy_first2": lambda i: f"{C}N0" if i < 2 else C, "noisy_first2_c16": lambda i: f"{C}N0:c16" if i < 2 else f"{C}:c16"}.items():
        xs, d = run(sg, noise(HW, 1), a); R[f"{C}_{n}"] = {"x": xs, "x0": d}; torch.save({"sigmas": sg, "runs": R}, f"{OUT}/traj_seedvar.pt")
