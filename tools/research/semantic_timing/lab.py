"""Experiment primitives. Every model call goes through slrd_runtime.create_cfg_guider (production install path)."""
from common import *
import json, math
S = slrd(); RT, NAG, SN, SEM = S["slrd_runtime"], S["krea2_nag"], S["semantic_nodes"], S["krea2_semantic"]
CONDS = torch.load(OUT + "/conds.pt", weights_only=False)
TG_DEFAULTS = dict(enabled=True, mode="selective_log_odds", gain=1.0, group_gains="", groups="", sigma_start=1.0, sigma_end=0.0,
    schedule="constant", stage_scope="all", blocks="all", normalization="correction_l2", correction_limit=1.0, budget="independent",
    mass_basis="adjusted", diagnostics=False, execution="partitioned", consolidation="exact_equal_gain", mass_policy="coupled")
def guidance(cond, asag=None, **kw):
    return SN.Krea2TokenGuidance().apply(cond, asag=asag, **{**TG_DEFAULTS, **kw})[0]
import fastlut; fastlut.install()
MODEL = None
def model():
    global MODEL
    if MODEL is None:
        MODEL = load_dit(); print('pinned GiB', fastlut.pin(MODEL.model.diffusion_model), flush=True)
    return MODEL
def negative(cond): return [[torch.zeros_like(t), {k: v for k, v in o.items() if k != SEM.METADATA_KEY}] for t, o in cond]
def noise(hw, seed): return RT.prepare_noise(torch.zeros(1, 16, hw[0] // 8, hw[1] // 8), seed=seed)
def sigmas(steps, scheduler="simple"): return RT.calculate_sigmas(model(), scheduler, steps, 1.0)
def guider(cond, settings, role):
    """(guider, owner) with the guidance installed exactly as the Scale-Locked sampler installs it."""
    with RT.krea2_nag_scope(settings) as req:
        g = RT.create_cfg_guider(model(), cond, negative(cond), 1.0, spectrum_stage="planner" if role == "planner" else "highres", nag_stage=role)
    return g, (req.owners[0] if req and req.owners else None)
def x0_at(x, sigma, cond, settings=None, role="planner"):
    """Clean-latent prediction of the production guider at one frozen internal-space state x."""
    g, owner = guider(cond, settings, role); box = {}
    def fn(m, _x, s, extra_args=None, callback=None, disable=None):
        box["x0"] = m(x.to(_x), torch.full((x.shape[0],), float(sigma)), **(extra_args or {})).detach().float().clone(); return _x
    t = time.time()
    g.sample(torch.zeros_like(x), torch.zeros_like(x), comfy.samplers.KSAMPLER(fn), torch.tensor([float(sigma), 0.0]), disable_pbar=True, seed=0)
    diag = NAG.report_token_guidance(owner, "lab") if owner is not None and settings.asag.token_guidance is not None and settings.asag.token_guidance.diagnostics else None
    return box["x0"], {"sec": round(time.time() - t, 1), "guided": None if owner is None else owner.stats.token_guided_calls, "diag": diag}
def euler(x, x0, s, sn): return x + (x - x0) / s * (sn - s)
def trajectory(cond, sg, x, settings=None, role="planner", hook=None):
    """Native Euler; ``settings`` may be a callable sigma -> settings (temporal arms)."""
    xs, x0s = [x.clone()], []
    for i in range(len(sg) - 1):
        s, sn = float(sg[i]), float(sg[i + 1])
        d, info = x0_at(x, s, cond, settings(s) if callable(settings) else settings, role)
        x = euler(x, d, s, sn); xs.append(x.clone()); x0s.append(d)
        print(f"  step {i} sigma={s:.4f} guided={info['guided']} {info['sec']}s", flush=True)
    return {"x": xs, "x0": x0s, "sigmas": [float(v) for v in sg]}

# ---- memoised arms -------------------------------------------------------------------------------------------
import hashlib
CACHE = OUT + "/x0"; os.makedirs(CACHE, exist_ok=True)
def arm(name, diagnostics=False, **extra):
    """``concept[:none|desc]`` or ``concept:<mode><gain>``; modes c=coupled p=preserve_text_mass m=mass_only r=independent_residual."""
    concept, _, spec = name.partition(":"); spec, _, only = spec.partition("@")
    if spec in ("none", "desc"): return CONDS[f"{concept}_{spec}"]["cond"], None
    cond = CONDS[concept]["cond"]
    if not spec: return cond, None
    kw = {"c": dict(mass_policy="coupled"), "p": dict(mass_policy="preserve_text_mass"), "m": dict(mass_policy="mass_only"),
          "r": dict(mode="independent_residual")}[spec[0]]
    if only: kw.update(group_gains=f"{only}={spec[1:]}")  # one group; the others stay neutral
    return cond, guidance(cond, gain=1.0 if only else float(spec[1:]), diagnostics=diagnostics, **kw, **extra)
def ev(x, sigma, name, role="planner"):
    """Memoised x0 of arm ``name`` at the frozen state x."""
    key = hashlib.sha256(x.contiguous().numpy().tobytes() + f"|{float(sigma):.9g}|{name}|{role}".encode()).hexdigest()[:24]
    path = f"{CACHE}/{key}.pt"
    if os.path.exists(path): return torch.load(path)
    cond, st = arm(name); x0, info = x0_at(x, sigma, cond, st, role)
    torch.save(x0, path); print(f"  {name} sigma={float(sigma):.4f} guided={info['guided']} {info['sec']}s", flush=True)
    return x0
def run(sg, x, schedule, start=0, role="planner"):
    """Euler run from step ``start``; ``schedule`` is an arm name or step -> arm name. Returns the states and x0 predictions."""
    xs, x0s = [x], []
    for i in range(start, len(sg) - 1):
        s, sn = float(sg[i]), float(sg[i + 1]); d = ev(x, s, schedule if isinstance(schedule, str) else schedule(i), role)
        x = euler(x, d, s, sn); xs.append(x); x0s.append(d)
    return xs, x0s
def bands(d, cut=6):
    """Energy split of a latent difference at ``cut`` cycles per short side."""
    H, W = d.shape[-2:]; f = torch.fft.fft2(d.double(), norm="ortho").abs().square()
    fy, fx = torch.fft.fftfreq(H) * H, torch.fft.fftfreq(W) * W; r = (fy[:, None] * min(H, W) / H).square() + (fx[None] * min(H, W) / W).square()
    low = f[..., r.sqrt() <= cut].sum(); return float(low / f.sum())
def cos(a, b): return float((a.double() * b.double()).sum() / (a.double().norm() * b.double().norm() + 1e-30))
def rms(a): return float(a.double().square().mean().sqrt())
HW = (768, 512); STEPS = 8
_VAE = None
def decode(x0):
    """[1,16,h,w] internal-space clean latent -> uint8 HWC through the production VAE."""
    global _VAE
    if _VAE is None: _VAE = load_vae()
    z = model().model.latent_format.process_out(x0)
    im = _VAE.decode(z if z.ndim == 5 else z.unsqueeze(2)).float(); im = im.reshape(-1, *im.shape[-3:])[0]
    return (im.clamp(0, 1) * 255).round().byte().numpy()
