"""Native Latent2RGB preview against the VAE decode of the same clean prediction."""
from common import *
import latent_preview, comfy.latent_formats
from PIL import Image, ImageDraw, ImageFont
f = comfy.latent_formats.Wan21(); P = latent_preview.Latent2RGBPreviewer(f.latent_rgb_factors, f.latent_rgb_factors_bias, f.latent_rgb_factors_reshape)
d = torch.load(OUT + "/traj_dwarf_s1.pt"); F = ImageFont.load_default(15); w, h = 200, 300
S_ = Image.new("RGB", (110 + 6 * (w + 4), 24 + 3 * (h + 4)), "white"); D = ImageDraw.Draw(S_)
for r, a in enumerate(("none", "neutral", "c16")):
    D.text((4, 30 + r * (h + 4)), a, fill="black", font=F)
    for c, i in enumerate((0, 1, 2)):
        x0 = d["runs"][a]["x0"][i]; p = P.decode_latent_to_preview_image("JPEG", x0 if x0.ndim == 4 else x0[:, :, 0])[1]
        for k, im in enumerate((p, Image.open(f"{OUT}/img/traj_dwarf_s1_{a}_{i}.png"))):
            S_.paste(im.convert("RGB").resize((w, h), Image.BICUBIC), (110 + (2 * c + k) * (w + 4), 24 + r * (h + 4)))
            D.text((114 + (2 * c + k) * (w + 4), 4), f"eval {i} {'preview' if k == 0 else 'VAE'}", fill="black", font=F)
S_.save(OUT + "/img/preview_vs_vae.png")
