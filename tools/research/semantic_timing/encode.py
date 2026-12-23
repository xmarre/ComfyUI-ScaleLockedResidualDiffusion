from common import *
S = slrd()
clip = comfy.sd.load_clip([f"{MODELS}/text_encoders/qwen3vl_4b_fp8_scaled.safetensors"], clip_type=comfy.sd.CLIPType.KREA2)
tail = ("standing upright facing the camera, arms relaxed at the sides, wearing a plain gray t-shirt and dark shorts, barefoot, "
        "next to an ordinary wooden kitchen chair, plain light gray studio background, soft even lighting, entire body in frame from head to feet")
P = {
 "dwarf_none": (f"Full-body photograph of an adult man, {tail}", ""),
 "dwarf": (f"Full-body photograph of an adult man with dwarfism, {tail}", "concept: dwarfism"),
 "dwarf_desc": (f"Full-body photograph of an adult man with achondroplasia dwarfism, very short stature, disproportionately short upper arms and "
                f"short legs, average-size torso, large head with a prominent forehead, {tail}", ""),
 "fish_none": (f"Full-body photograph of an adult woman, {tail}", ""),
 "fish": (f"Full-body photograph of an adult woman with fish-like skin, {tail}", "concept: fish-like skin"),
 "fish_desc": (f"Full-body photograph of an adult woman whose skin is completely covered in shiny overlapping fish scales, iridescent teal and silver "
               f"scales on her face, arms and legs, {tail}", ""),
}
out = {}
for k, (text, targets) in P.items():
    t = time.time()
    cond, cf, report, clean = S["semantic_nodes"].encode_semantic(clip, text, targets, counterfactual="remove" if targets else "none")
    out[k] = {"cond": cond, "cf": cf, "report": report, "text": text}
    print(k, tuple(cond[0][0].shape), cond[0][0].dtype, round(time.time() - t, 1), report[:600].replace("\n", " ") if targets else "", flush=True)
torch.save(out, OUT + "/conds.pt")
