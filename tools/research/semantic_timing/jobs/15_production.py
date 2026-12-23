# Production two-pass sampler: planner 576x384 -> 768x512, Euler, composition lock 0.60 versus no lock, stage scopes of the guidance.
import inspect
N = S["nodes"].Krea2TurboFlowAlignedRegenerate; sig = N.INPUT_TYPES(); dflt = {}
for grp in ("required", "optional"):
    for k, v in sig.get(grp, {}).items():
        if isinstance(v[0], (list, tuple)): dflt[k] = v[1].get("default", v[0][0]) if len(v) > 1 else v[0][0]
        elif len(v) > 1 and "default" in v[1]: dflt[k] = v[1]["default"]
accepted = set(inspect.signature(N.sample).parameters)
R = {}
for C in ("dwarf",):
    cond = CONDS[C]["cond"]
    for n, scope, lock in (("neutral", None, .6), ("all", "all", .6), ("planner_only", "planner_only", .6), ("refinement_only", "refinement_only", .6),
                           ("neutral_nolock", None, 1.0), ("all_nolock", "all", 1.0)):
        args = {k: v for k, v in dflt.items() if k in accepted}
        args.update(model=model(), positive=cond, negative=negative(cond), latent_image={"samples": torch.zeros(1, 16, 96, 64)}, seed=1, steps=8, cfg=1.0,
                    sampler_name="euler", scheduler="simple", planner_megapixels=576 * 384 / 1e6, composition_lock_sigma=lock, stage_megapixels="",
                    stage_planning="manual" if "manual" in str(sig) else dflt.get("stage_planning"), regeneration_mode="trajectory", latent_upscale_method="interpolate",
                    asag=None if scope is None else guidance(cond, gain=16., stage_scope=scope))
        t = time.time(); out = N().sample(**{k: v for k, v in args.items() if k in accepted})
        R[n] = {"out": out[0]["samples"], "planner": out[1]["samples"], "x0": out[2]["samples"]}
        print(n, round(time.time() - t, 1), [tuple(v.shape) for v in R[n].values()], flush=True); torch.save(R, f"{OUT}/production_{C}.pt")
