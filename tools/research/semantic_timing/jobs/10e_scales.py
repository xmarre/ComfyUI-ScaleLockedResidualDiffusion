sg = sigmas(STEPS); R = {}
for n, a in {"neutral": "scale", "c4": "scale:c4", "c16": "scale:c16"}.items():
    print(n, flush=True); xs, d = run(sg, noise(HW, 1), a); R[n] = {"x": xs, "x0": d}; torch.save({"sigmas": sg, "runs": R}, f"{OUT}/traj_scale_s1.pt")
# Commitment: switch the descriptive prompt on (or off) at step k of the fish run; same for the gain on dwarfism.
R = {}
for C, on in (("fish", "fish:desc"), ("dwarf", "dwarf:c16")):
    for k in (1, 2, 3, 4):
        for tag, f in ((f"{C}_first{k}", lambda i: on if i < k else C), (f"{C}_from{k}", lambda i: on if i >= k else C)):
            print(tag, flush=True); xs, d = run(sg, noise(HW, 1), f); R[tag] = {"x": xs, "x0": d}; torch.save({"sigmas": sg, "runs": R}, f"{OUT}/traj_switch_s1.pt")
