# Long multi-group prompt: concept only, or every semantic group raised together.
sg = sigmas(STEPS); R = {}; rows = []
A = {"none": "long:none", "neutral": "long", "concept_c16": "long:c16@concept", "all_groups_c16": "long:c16", "all_groups_p16": "long:p16"}
for n, a in A.items():
    print(n, flush=True); xs, d = run(sg, noise(HW, 1), a); R[n] = {"x": xs, "x0": d}; torch.save({"sigmas": sg, "runs": R}, f"{OUT}/traj_long_s1.pt")
xs = R["neutral"]["x"]
for i in (0, 1, 2):
    x, s = xs[i], float(sg[i]); base = ev(x, s, "long"); dc = base - ev(x, s, "long:none")
    for a in list(A.values())[2:]:
        d = ev(x, s, a) - base; rows.append(dict(concept="long", step=i, sigma=s, arm=a, rel=rms(d) / rms(base), ratio_concept=rms(d) / rms(dc), cos_concept=cos(d, dc),
            projection=float((d.double() * dc.double()).sum() / dc.double().square().sum()))); print(rows[-1], flush=True)
    json.dump(rows, open(f"{OUT}/long.json", "w"), indent=1)
