sg = sigmas(STEPS); rows = []
for C in ("dwarf", "fish"):
    xs, _ = run(sg, noise(HW, 1), C)
    for i in (0, 1, 2, 4, 6):
        x, s, sn = xs[i], float(sg[i]), float(sg[i + 1]); base = ev(x, s, C); none = ev(x, s, f"{C}:none"); dc = base - none
        for a in ("none", "desc", "c4", "c16", "c256", "p16", "r4", "r16"):
            d = ev(x, s, f"{C}:{a}") - base
            rows.append(dict(concept=C, step=i, sigma=s, arm=a, rel=rms(d) / rms(base), rms=rms(d), weight=(s - sn) / s, integrated=rms(d) * (s - sn) / s,
                cos_concept=cos(d, dc) if a != "none" else cos(-d, dc), ratio_concept=rms(d) / rms(dc), low=bands(d), vrel=rms(d) / s / rms((x - base) / s),
                chan=[round(float(v), 5) for v in d.double().square().mean((0, 2, 3)).sqrt()]))
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items() if k != "chan"}, flush=True)
        json.dump(rows, open(f"{OUT}/same_state.json", "w"), indent=1)
