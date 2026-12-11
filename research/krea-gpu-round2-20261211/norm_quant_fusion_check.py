"""Does folding Krea 2's RMSNorm + modulation + shift into the INT8 ConvRot quantizer stay inside quantization noise?

Current path (comfy/ldm/krea2/model.py):
    pre = (1 + scale) * RMSNorm(x) + shift     RMSNorm in FP32, cast to the model dtype; modulation in the model dtype
    int8_linear(pre): Hadamard rotation (groups of 256), per-row absmax INT8, CUTLASS GEMM
Fused candidate: the same arithmetic in FP32 up to the INT8 rounding.

Reports, against an FP64 reference of the same quantized operator:
- the fraction of INT8 codes that differ between the two paths;
- the RMS error each path adds over FP64, relative to the INT8 quantization noise.
Synthetic heavy-tailed rows; CPU; the Hadamard is the Sylvester matrix scaled by 1/sqrt(256).
"""
import torch

torch.manual_seed(0)
K, G, ROWS = 6144, 256, 4096


def hadamard(n, dtype):
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return (h / n ** 0.5).to(dtype)


def rotate(x, h):
    return (x.reshape(*x.shape[:-1], -1, G) @ h).reshape(x.shape)


def quant(x):
    scale = x.abs().amax(-1, keepdim=True) / 127.0
    return torch.round(x / scale).clamp(-127, 127), scale


def run(dtype):
    # residual-stream-like rows: Gaussian bulk, a few large channels, per-row magnitude spread
    x = torch.randn(ROWS, K, dtype=torch.float64) * torch.exp(torch.randn(ROWS, 1) * 0.5)
    hot = torch.randint(0, K, (24,))
    x[:, hot] *= 40.0
    w = 1 + 0.2 * torch.randn(K, dtype=torch.float64)
    sc = 0.3 * torch.randn(K, dtype=torch.float64)
    sh = 0.5 * torch.randn(K, dtype=torch.float64)
    xd = x.to(dtype)
    h64 = hadamard(G, torch.float64)
    h32 = hadamard(G, torch.float32)

    def norm(v, ftype):
        return torch.nn.functional.rms_norm(v.to(ftype), (K,), weight=w.to(ftype), eps=1e-6)

    # current: FP32 norm -> model dtype; modulation in model dtype; rotation of the model-dtype row in FP32
    pre = norm(xd, torch.float32).to(dtype)
    pre = (1 + sc.to(dtype)) * pre + sh.to(dtype)
    q_cur, s_cur = quant(rotate(pre.float(), h32))
    # fused: everything in FP32 until INT8
    pre32 = (1 + sc.float()) * norm(xd, torch.float32) + sh.float()
    q_fus, s_fus = quant(rotate(pre32, h32))
    # FP64 reference of the unquantized rotated row
    ref = rotate((1 + sc) * norm(xd, torch.float64) + sh, h64)
    noise = ((q_fus.double() * s_fus.double()) - ref)
    q_err = lambda q, s: ((q.double() * s.double() - ref).square().mean().sqrt() / ref.square().mean().sqrt()).item()
    return {
        "dtype": str(dtype),
        "codes_differ_fraction": (q_cur != q_fus).double().mean().item(),
        "max_code_delta": (q_cur - q_fus).abs().max().item(),
        "current_rel_rms_vs_fp64": q_err(q_cur, s_cur),
        "fused_rel_rms_vs_fp64": q_err(q_fus, s_fus),
        "quant_step_over_row_rms": (s_fus / ref.square().mean(-1, keepdim=True).sqrt()).mean().item(),
        "_noise_check": noise.square().mean().sqrt().item() > 0,
    }


if __name__ == "__main__":
    for dt in (torch.float16, torch.bfloat16):
        print(run(dt))
