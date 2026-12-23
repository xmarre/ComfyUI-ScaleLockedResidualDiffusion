from common import *
S = slrd()
clip = comfy.sd.load_clip([f"{MODELS}/text_encoders/qwen3vl_4b_fp8_scaled.safetensors"], clip_type=comfy.sd.CLIPType.KREA2)
out = torch.load(OUT + "/conds.pt", weights_only=False); tail = out["fish_none"]["text"].split("adult woman, ")[1]
for k, text, targets in (("scale", f"Full-body photograph of an adult woman with skin covered in fish scales, {tail}", "concept: skin covered in fish scales"),
                         ("scalew", f"Full-body photograph of an adult woman with fish-like skin, {tail}", "concept: adult woman with fish-like skin")):
    cond, cf, report, clean = S["semantic_nodes"].encode_semantic(clip, text, targets, counterfactual="none"); out[k] = {"cond": cond, "cf": cf, "report": report, "text": text}; print(k, tuple(cond[0][0].shape), flush=True)
out["scale_none"] = out["scalew_none"] = out["fish_none"]; torch.save(out, OUT + "/conds.pt")
