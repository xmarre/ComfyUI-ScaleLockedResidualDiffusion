"""Decoded clean predictions of all arms at identical latents (neutral-arm states)."""
from common import *; import hashlib, sheet
from PIL import Image, ImageDraw, ImageFont
def cached(x, sigma, name, role="planner"):
    k = hashlib.sha256(x.contiguous().numpy().tobytes() + f"|{float(sigma):.9g}|{name}|{role}".encode()).hexdigest()[:24]
    p = f"{OUT}/x0/{k}.pt"; return torch.load(p) if os.path.exists(p) else None
C, SEED = os.environ["C"], int(os.environ.get("SEED", 1)); steps = [int(i) for i in os.environ["STEPS"].split(",")]; arms = os.environ["ARMS"].split(","); w = int(os.environ.get("W", 220))
import comfy.model_sampling as ms
m = ms.ModelSamplingFlux(); m.set_parameters(shift=1.15); sg = comfy.samplers.simple_scheduler(m, 8)
x = comfy.sample.prepare_noise(torch.zeros(1, 16, 96, 64), SEED); xs = []
for i in range(max(steps) + 1):
    xs.append(x); d = cached(x, sg[i], C); s, sn = float(sg[i]), float(sg[i + 1]); x = x + (x - d) / s * (sn - s)
h = w * 3 // 2; F = ImageFont.load_default(15); I = Image.new("RGB", (110 + len(steps) * (w + 4), 24 + len(arms) * (h + 4)), "white"); D = ImageDraw.Draw(I)
for c, i in enumerate(steps): D.text((114 + c * (w + 4), 4), f"eval {i} sigma {float(sg[i]):.3f}", fill="black", font=F)
for r, a in enumerate(arms):
    D.text((4, 30 + r * (h + 4)), a or "neutral", fill="black", font=F)
    for c, i in enumerate(steps):
        d = cached(xs[i], sg[i], C + (":" + a if a else ""))
        if d is not None: I.paste(sheet.dec(d, f"{sheet.IMG}/ss_{C}_s{SEED}_{a or 'neutral'}_{i}.png").resize((w, h), Image.LANCZOS), (110 + c * (w + 4), 24 + r * (h + 4)))
I.save(os.environ["O"]); print(os.environ["O"], I.size)
