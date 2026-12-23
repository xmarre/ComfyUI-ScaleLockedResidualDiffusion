sg = sigmas(STEPS)
for C in ("dwarf", "fish"):
    R = {}
    for n, a in ({"none": f"{C}:none", "neutral": C, "c16": f"{C}:c16", "early16": lambda i: f"{C}:c16" if i < 3 else C, "late16": lambda i: f"{C}:c16" if i >= 3 else C, "desc": f"{C}:desc"} if C == "dwarf" else {"none": f"{C}:none", "neutral": C, "c16": f"{C}:c16"}).items():
        print(n, flush=True); xs, d = run(sg, noise(HW, 2), a); R[n] = {"x": xs, "x0": d}
        torch.save({"sigmas": sg, "runs": R}, f"{OUT}/traj_{C}_s2.pt")
