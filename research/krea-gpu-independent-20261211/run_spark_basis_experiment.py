"""Synthetic qualification of principal-basis solvers for Spark grouping (CPU).

Usage: python run_spark_basis_experiment.py [tokens] [heads]
Synthetic keys only: this measures solver accuracy and grouping sensitivity, not Krea 2 quality.
"""
import math
import sys
import time

import torch

import spark_basis_prototype as sb

torch.manual_seed(0)
D, R = 128, 16


def make_qk(n, heads, case, seed):
    g = torch.Generator().manual_seed(seed)
    qs, ks = [], []
    for _ in range(heads):
        if case == "low_rank":
            basis = torch.linalg.qr(torch.randn(D, 8, generator=g))[0]
            lat = torch.randn(n, 8, generator=g) * torch.linspace(3, 0.5, 8)
            k = lat @ basis.T + 1e-4 * torch.randn(n, D, generator=g)
            q = torch.randn(n, 8, generator=g) @ basis.T + 1e-4 * torch.randn(n, D, generator=g)
        else:
            # spatially clustered keys: cluster centres + anisotropic power-law noise + mean offset
            spec = torch.arange(1, D + 1, dtype=torch.float32).pow(-0.8)
            if case == "near_degenerate":
                spec[15] = spec[16] = 0.5 * (spec[15] + spec[16])
            rot = torch.linalg.qr(torch.randn(D, D, generator=g))[0]
            centres = torch.randn(256, D, generator=g) * spec * 3.0
            lab = torch.randint(0, 256, (n,), generator=g)
            k = (centres[lab] + torch.randn(n, D, generator=g) * spec) @ rot.T + 0.5 * torch.randn(D, generator=g)
            q = (torch.randn(n, D, generator=g) * spec.flip(0).sqrt()) @ rot.T + 2.0 * torch.randn(D, generator=g)
        qs.append(q)
        ks.append(k)
    return torch.stack(qs), torch.stack(ks)


def run(n, heads, case):
    q, k = make_qk(n, heads, case, seed=hash(case) % 1000)
    v = torch.randn_like(k)
    step = max(1, n // 4096)
    out = {"case": case}
    solvers = {
        "lapack64": sb.solver_lapack64,
        "lapack32": sb.solver_lapack32,
        "jacobi12": sb.solver_jacobi,
        "subspace12": sb.solver_subspace,
    }
    ws = {}
    for name, fn in solvers.items():
        t0 = time.time()
        w, gram = sb.feature_basis(q[:, ::step].clone(), k[:, ::step].clone(), R, fn)
        ws[name] = w
        out[f"{name}_s"] = time.time() - t0
    # the same reference solver on a different (equally valid) row sample: natural sensitivity
    ws["lapack64_resample"], _ = sb.feature_basis(q[:, 1::step].clone(), k[:, 1::step].clone(), R, sb.solver_lapack64)
    _, gram = sb.whitened_gram(q[:, ::step].clone(), k[:, ::step].clone())
    ev, evec = torch.linalg.eigh(gram.double())
    out["gap16"] = ((ev[:, -16] - ev[:, -17]) / ev[:, -16]).min().item()
    ref_u = evec[:, :, -R:].float()
    for name in ("lapack32", "jacobi12", "subspace12"):
        u = solvers[name](gram, R)
        u = torch.linalg.qr(u)[0]
        out[f"{name}_proj"] = sb.projector_distance(u, ref_u).max().item()
    _, _, used = sb.jacobi_eigh(gram, sweeps=30, tol=1e-7)
    out["jacobi_sweeps_tol1e-7"] = used
    labels = {}
    for name, w in ws.items():
        feat = sb.features(k, w)
        labels[name] = sb.block_labels(sb.group_rows(feat))
    _, chol_full = None, None
    chol, _ = sb.whitened_gram(q[:, ::step].clone(), k[:, ::step].clone())
    xw = k @ chol
    xw = xw / xw.norm(dim=-1, keepdim=True)
    for name, lab in labels.items():
        out[f"{name}_agree"] = sb.comembership_agreement(labels["lapack64"], lab)
        out[f"{name}_coh"] = sb.block_coherence(xw, lab)
        out[f"{name}_attn_err"] = sb.proxy_attention_error(q, k, v, lab)
    rand = torch.stack([torch.randperm(n) // 64 for _ in range(heads)])
    out["random_coh"] = sb.block_coherence(xw, rand)
    out["random_attn_err"] = sb.proxy_attention_error(q, k, v, rand)
    return out


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 24576
    heads = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    for case in ("clustered", "near_degenerate", "low_rank"):
        res = run(n, heads, case)
        print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in res.items()}, flush=True)
