# Diagnostics on versus off: bitwise x0, global RNG; then per-block text/target mass by sigma.
sg = sigmas(STEPS); res = {}
for C in ("dwarf", "fish"):
    xs, _ = run(sg, noise(HW, 1), C)
    for i in (0, 2, 4, 6):
        ref = ev(xs[i], float(sg[i]), f"{C}:c16"); cond, st = arm(f"{C}:c16", diagnostics=True); r0 = torch.get_rng_state()
        d, info = x0_at(xs[i], sg[i], cond, st); res[f"{C}@{i}"] = {"sigma": float(sg[i]), "bitwise": bool(torch.equal(d, ref)), "rng": bool(torch.equal(r0, torch.get_rng_state())), "diag": info["diag"]}
        print(C, i, res[f"{C}@{i}"]["bitwise"], res[f"{C}@{i}"]["rng"], str(info["diag"]["overall"])[:400], flush=True)
        json.dump(res, open(f"{OUT}/diag.json", "w"), indent=1, default=str)
