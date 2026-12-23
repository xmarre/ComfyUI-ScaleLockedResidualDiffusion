"""Shared loader: production SLRD package on native ComfyUI, CPU, real Krea 2 Turbo weights."""
import importlib, importlib.util, os, sys, time, logging
sys.argv = [sys.argv[0], "--cpu"]
COMFY = os.environ.get("COMFY", "/home/user/stack/comfy")
SLRD = os.environ.get("SLRD", "/home/user/stack/slrd")
MODELS = os.environ.get("KREA2_MODELS", "/home/user/models")
OUT = os.environ.get("LAB_OUT", "/home/user/lab/out"); os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, COMFY)
import torch
torch.set_num_threads(4)
import comfy.options; comfy.options.enable_args_parsing()
import comfy.sd, comfy.utils, comfy.samplers, comfy.sample, comfy.model_management
logging.basicConfig(level=logging.INFO)
PKG = "slrd_pkg"
def slrd():
    if PKG not in sys.modules:
        spec = importlib.util.spec_from_file_location(PKG, SLRD + "/__init__.py", submodule_search_locations=[SLRD])
        m = importlib.util.module_from_spec(spec); sys.modules[PKG] = m; spec.loader.exec_module(m)
    return {n: importlib.import_module(f"{PKG}.{n}") for n in
            ("krea2_semantic", "semantic_nodes", "krea2_nag", "krea2_asag", "slrd_runtime", "slrd_core", "krea2_seed_variance", "nodes")}
def load_dit(dtype=torch.bfloat16):
    t = time.time()
    m = comfy.sd.load_diffusion_model(f"{MODELS}/diffusion_models/krea2_turbo_fp8_scaled.safetensors", model_options={})
    m.set_model_compute_dtype(dtype)
    print("dit loaded", round(time.time() - t, 1), flush=True)
    return m
def load_vae():
    sd = comfy.utils.load_torch_file(f"{MODELS}/vae/qwen_image_vae.safetensors")
    return comfy.sd.VAE(sd=sd)
