from common import *
S = slrd()
clip = comfy.sd.load_clip([f"{MODELS}/text_encoders/qwen3vl_4b_fp8_scaled.safetensors"], clip_type=comfy.sd.CLIPType.KREA2)
L = ("Full-body editorial photograph in a sunlit artisan workshop. An adult man{c} stands upright facing the camera beside a wooden workbench, arms relaxed at the "
     "sides, calm confident expression, short dark hair. He wears a dark green linen shirt with rolled sleeves, a brown leather apron with brass rivets, sturdy indigo denim trousers and worn "
     "leather boots. An ordinary wooden kitchen chair stands next to him. Shelves with ceramic jars, coiled ropes and hand tools fill the brick wall behind him. Warm late afternoon light "
     "falls through tall factory windows, soft long shadows, floating dust, muted earth tones, shallow depth of field, 50mm lens, fine natural detail, entire body in frame from head to feet.")
T = "concept: dwarfism\nsetting: artisan workshop | brick wall | tall factory windows\nclothing: dark green linen shirt | brown leather apron | indigo denim trousers | leather boots\nlighting: Warm late afternoon light | soft long shadows"
out = torch.load(OUT + "/conds.pt", weights_only=False)
for k, text, targets in (("long_none", L.format(c=""), ""), ("long", L.format(c=" with dwarfism"), T)):
    cond, cf, report, clean = S["semantic_nodes"].encode_semantic(clip, text, targets, counterfactual="none")
    out[k] = {"cond": cond, "cf": cf, "report": report, "text": text}; print(k, tuple(cond[0][0].shape), report[:900], flush=True)
torch.save(out, OUT + "/conds.pt")
