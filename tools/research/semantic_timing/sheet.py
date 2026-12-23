"""Contact sheets of decoded clean predictions: rows are arms, columns are evaluations. Separate low-priority process."""
from common import *
import numpy as np
from PIL import Image, ImageDraw, ImageFont
torch.set_num_threads(int(os.environ.get("T", "2")))
import comfy.latent_formats
VAE = load_vae(); FMT = comfy.latent_formats.Wan21()
IMG = OUT + "/img"; os.makedirs(IMG, exist_ok=True)
def dec(x0, path):
    if not os.path.exists(path):
        z = FMT.process_out(x0 if x0.ndim == 5 else x0.unsqueeze(2)); im = VAE.decode(z).float(); im = im.reshape(-1, *im.shape[-3:])[0]
        Image.fromarray((im.clamp(0, 1) * 255).round().byte().numpy()).save(path)
    return Image.open(path)
def sheet(file, arms, steps, out, width=256):
    d = torch.load(file); sg = d["sigmas"]; F = ImageFont.load_default(15); tag = os.path.basename(file)[:-3]
    rows = [a for a in arms if a in d["runs"] and len(d["runs"][a]["x0"]) > max(steps)]
    ims = [[dec(d["runs"][a]["x0"][i], f"{IMG}/{tag}_{a}_{i}.png") for i in steps] for a in rows]
    h = int(width * ims[0][0].height / ims[0][0].width); W = 110 + len(steps) * (width + 4); S = Image.new("RGB", (W, 24 + len(rows) * (h + 4)), "white"); D = ImageDraw.Draw(S)
    for j, i in enumerate(steps): D.text((114 + j * (width + 4), 4), f"eval {i}  sigma {float(sg[i]):.3f}", fill="black", font=F)
    for r, a in enumerate(rows):
        D.text((4, 30 + r * (h + 4)), a, fill="black", font=F)
        for j, im in enumerate(ims[r]): S.paste(im.resize((width, h), Image.LANCZOS), (110 + j * (width + 4), 24 + r * (h + 4)))
    S.save(out); print(out, S.size)
if __name__ == "__main__":
    a = sys.argv  # common.py truncated argv; arguments come from the environment
    sheet(os.environ["F"], os.environ["ARMS"].split(","), [int(i) for i in os.environ["STEPS"].split(",")], os.environ["O"], int(os.environ.get("W", 256)))
