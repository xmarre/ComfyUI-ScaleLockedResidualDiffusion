C, SEED = "dwarf", 1
sg = sigmas(STEPS); x = noise(HW, SEED)
import time as _t
A = {"none": f"{C}:none", "neutral": C, "desc": f"{C}:desc", "c4": f"{C}:c4", "c16": f"{C}:c16",
     "early16": lambda i: f"{C}:c16" if i < 3 else C, "late16": lambda i: f"{C}:c16" if i >= 3 else C, "r16": f"{C}:r16"}
R = {}
for n, a in A.items():
    print(n, flush=True); xs, d = run(sg, x, a); R[n] = {"x": xs, "x0": d}
    torch.save({"sigmas": sg, "runs": R}, f"{OUT}/traj_{C}_s{SEED}.pt")
