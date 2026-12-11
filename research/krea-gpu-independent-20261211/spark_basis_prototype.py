"""Independent prototype: sync-free principal-basis solvers for Spark key grouping.

Reference algorithms (vectorized torch, CPU-runnable) for two candidate replacements of
``torch.linalg.eigh`` inside Comfy Kitchen's ``_feature_basis`` / ``_group_rows``:

* ``jacobi_eigh``: batched two-sided cyclic Jacobi with parallel (round-robin) ordering.
  Every rotation round updates n/2 disjoint pairs, the same data flow a one-CTA-per-matrix
  device kernel would use. A fixed sweep budget or a device-side off-norm test needs no host
  synchronization.
* ``subspace_basis``: block subspace iteration with CholeskyQR2 orthonormalization and a
  Rayleigh-Ritz step; returns an orthonormal basis of the leading r-dimensional subspace.

Also a CPU emulation of ``_group_rows`` (top levels as in Python, leaf levels as the
``group_leaves`` CUDA kernel computes them: int8 features, 16-step power iteration, bitonic
order by (score, slot)) to measure grouping agreement and block coherence.

This file is a research artifact, not production code.
"""
from __future__ import annotations

import math

import torch

# ---------------------------------------------------------------------------
# Solvers
# ---------------------------------------------------------------------------


def _round_robin(n: int):
    """n - 1 rounds of n / 2 disjoint pairs covering every pair once (n even)."""
    players = list(range(n))
    rounds = []
    for _ in range(n - 1):
        p = [players[i] for i in range(n // 2)]
        q = [players[n - 1 - i] for i in range(n // 2)]
        rounds.append((torch.tensor([min(a, b) for a, b in zip(p, q)]),
                       torch.tensor([max(a, b) for a, b in zip(p, q)])))
        players = [players[0]] + [players[-1]] + players[1:-1]
    return rounds


def jacobi_eigh(a: torch.Tensor, sweeps: int = 12, tol: float | None = None):
    """Batched symmetric eigendecomposition, ascending like torch.linalg.eigh.

    ``a`` [B, n, n] symmetric (n even). Returns (values [B, n], vectors [B, n, n], sweeps_used).
    ``tol``: stop after a sweep once off(A) <= tol * ||A||_F for every matrix (device-side
    test in a kernel; here a host loop condition for measurement only).
    """
    a = a.clone()
    bsz, n, _ = a.shape
    assert n % 2 == 0
    v = torch.eye(n, dtype=a.dtype).expand(bsz, n, n).clone()
    rounds = _round_robin(n)
    eps = torch.finfo(a.dtype).tiny
    used = 0
    for _ in range(sweeps):
        used += 1
        for p, q in rounds:
            app, aqq, apq = a[:, p, p], a[:, q, q], a[:, p, q]
            # Rutishauser rotation: t = sgn(theta) / (|theta| + sqrt(theta^2 + 1)), theta = (aqq - app) / (2 apq)
            live = apq.abs() > eps
            theta = (aqq - app) / torch.where(live, 2.0 * apq, torch.ones_like(apq))
            t = torch.sign(theta) / (theta.abs() + torch.sqrt(theta * theta + 1.0))
            t = torch.where(theta == 0, torch.ones_like(t), t)
            t = torch.where(live, t, torch.zeros_like(t))
            c = torch.rsqrt(t * t + 1.0)
            s = t * c
            # rows p, q
            rp, rq = a[:, p, :].clone(), a[:, q, :].clone()
            a[:, p, :] = c[..., None] * rp - s[..., None] * rq
            a[:, q, :] = s[..., None] * rp + c[..., None] * rq
            # columns p, q
            cp, cq = a[:, :, p].clone(), a[:, :, q].clone()
            a[:, :, p] = c[:, None, :] * cp - s[:, None, :] * cq
            a[:, :, q] = s[:, None, :] * cp + c[:, None, :] * cq
            vp, vq = v[:, :, p].clone(), v[:, :, q].clone()
            v[:, :, p] = c[:, None, :] * vp - s[:, None, :] * vq
            v[:, :, q] = s[:, None, :] * vp + c[:, None, :] * vq
        if tol is not None:
            off = (a - torch.diag_embed(a.diagonal(dim1=1, dim2=2))).square().sum((1, 2)).sqrt()
            if bool((off <= tol * a.square().sum((1, 2)).sqrt()).all()):
                break
    w = a.diagonal(dim1=1, dim2=2)
    order = w.argsort(-1)
    w = w.gather(1, order)
    v = v.gather(2, order[:, None, :].expand(-1, n, -1))
    return w, v, used


def canonical_signs(v: torch.Tensor) -> torch.Tensor:
    """Deterministic column signs: the largest-magnitude entry of each column is positive."""
    idx = v.abs().argmax(1, keepdim=True)
    sign = torch.sign(v.gather(1, idx))
    sign = torch.where(sign == 0, torch.ones_like(sign), sign)
    return v * sign


def _cholqr(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal columns spanning x [B, n, k] (CholeskyQR, applied twice by callers)."""
    g = x.transpose(1, 2) @ x
    k = g.shape[-1]
    g = g + (1e-7 * g.diagonal(dim1=1, dim2=2).mean(-1).clamp_min(1e-30))[:, None, None] * torch.eye(k)
    l = torch.linalg.cholesky_ex(g)[0]
    return torch.linalg.solve_triangular(l, x.transpose(1, 2), upper=False).transpose(1, 2)


def subspace_basis(a: torch.Tensor, r: int, block: int = 32, iters: int = 12, seed: int = 0):
    """Orthonormal [B, n, r] basis of the leading r-subspace by block subspace iteration and Rayleigh-Ritz."""
    bsz, n, _ = a.shape
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(bsz, n, block, generator=gen, dtype=a.dtype)
    x = _cholqr(_cholqr(x))
    for _ in range(iters):
        x = _cholqr(_cholqr(a @ x))
    t = x.transpose(1, 2) @ a @ x
    _, y, _ = jacobi_eigh(0.5 * (t + t.transpose(1, 2)), sweeps=10)
    return x @ y[:, :, -r:]


# ---------------------------------------------------------------------------
# _feature_basis with a pluggable solver (mirrors comfy_kitchen at e713151)
# ---------------------------------------------------------------------------


def whitened_gram(qs: torch.Tensor, ks: torch.Tensor):
    qs = qs - qs.mean(1, keepdim=True)
    d = qs.shape[-1]
    m2 = qs.transpose(1, 2) @ qs / qs.shape[1]
    ridge = (1e-3 * m2.diagonal(dim1=1, dim2=2).mean(-1)).clamp_min(1e-12)
    m2 = m2 + ridge[:, None, None] * torch.eye(d, dtype=m2.dtype)
    chol = torch.linalg.cholesky_ex(m2)[0]
    xs = ks @ chol
    xs = xs / xs.norm(2.0, -1, keepdim=True).clamp_min(1e-12)
    return chol, xs.transpose(1, 2) @ xs


def feature_basis(qs, ks, r, solver):
    chol, gram = whitened_gram(qs, ks)
    return chol @ solver(gram, r), gram


def solver_lapack32(gram, r):
    return torch.linalg.eigh(gram)[1][:, :, -r:]


def solver_lapack64(gram, r):
    return torch.linalg.eigh(gram.double())[1][:, :, -r:].to(gram.dtype)


def solver_jacobi(gram, r, sweeps=12):
    return canonical_signs(jacobi_eigh(gram, sweeps=sweeps)[1][:, :, -r:])


def solver_subspace(gram, r, iters=12):
    return subspace_basis(gram, r, iters=iters)


def projector_distance(u: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """||U U^T - W W^T||_2 for orthonormal column blocks (sin of the largest principal angle)."""
    return torch.linalg.matrix_norm(u @ u.transpose(1, 2) - w @ w.transpose(1, 2), ord=2)


# ---------------------------------------------------------------------------
# _group_rows emulation (Python top levels as at e713151; group_leaves emulated on CPU)
# ---------------------------------------------------------------------------
GROUP_DIRS, GROUP_SAMPLES, SCORE_MAX = 4, 1024, 32766
LEAF_ROWS, LEAF_ITERS, BLK = 1024, 16, 64


def _group_leaves(feat: torch.Tensor, perm: torch.Tensor, n: int, size: int) -> torch.Tensor:
    bh, total = perm.shape
    perm = perm.clone()
    for b in range(bh):
        fr = feat[b]
        for p0 in range(0, total, size):
            m = min(n - p0, size)
            if m <= BLK or m > LEAF_ROWS:
                continue
            ids = perm[b, p0:p0 + m].clone()
            sf = torch.round(fr[ids].float().clamp(-1, 1) * 127.0)          # int8 features by slot
            keys = list(range(m))                                           # slot per position
            w_ = LEAF_ROWS
            while w_ > BLK:
                new_keys = []
                for a in range(0, m, w_):
                    cnt = min(m - a, w_)
                    win = keys[a:a + cnt]
                    if cnt > BLK:
                        x = sf[win]
                        g = x.T @ x
                        sm = x.sum(0)
                        md = sm / cnt
                        cv = (g - md[:, None] * sm[None, :]) / (127.0 * 127.0)
                        v = cv.sum(1)
                        for _ in range(LEAF_ITERS):
                            nv = cv @ v
                            v = nv / nv.square().sum().clamp_min(1e-30).sqrt()
                        dot = x @ v
                        sc = torch.clamp(torch.round(dot * (32000.0 / 127.0)) + 32768, 0, 65535).long()
                        k = sc * 1024 + torch.tensor(win)
                        win = [win[i] for i in torch.argsort(k).tolist()]
                    new_keys.extend(win)
                keys = new_keys
                w_ //= 2
            perm[b, p0:p0 + m] = ids[torch.tensor(keys)]
    return perm


def group_rows(feat: torch.Tensor, split_solver=None) -> torch.Tensor:
    """feat [BH, n + 1, r] unit rows (row n zero) -> [BH, n] row per position."""
    split_solver = split_solver or (lambda g: torch.linalg.eigh(g)[1])
    bh, n, r = feat.shape[0], feat.shape[1] - 1, feat.shape[2]
    nb = (n + 63) // 64
    levels = max(0, (nb - 1).bit_length() - 4)
    size = -(-nb // (1 << levels)) * 64
    total = size << levels
    perm = torch.arange(total).clamp_(max=n).expand(bh, total).contiguous()
    carried = []
    for level in range(levels):
        w = total >> level
        if not carried:
            nd = min(GROUP_DIRS, levels - level)
            xg = feat.gather(1, perm.unsqueeze(-1).expand(-1, -1, r)).view(-1, w, r)
            stride = max(2, -(-w // GROUP_SAMPLES))
            xsm = xg[:, ::stride].float()
            cnt = (perm.view(-1, w)[:, ::stride] < n).sum(1).clamp(min=1).float()[:, None, None]
            mean = xsm.sum(1)
            gram = xsm.transpose(1, 2) @ xsm - (mean[:, :, None] * mean[:, None, :]) / cnt
            dirs = split_solver(gram)[:, :, -nd:].flip(-1)
            projs = (xg @ dirs.to(xg.dtype)).float().mul_(SCORE_MAX)
            projs = projs.clamp_(-SCORE_MAX, SCORE_MAX).to(torch.int16)
            score = projs[:, :, 0].masked_fill(perm.view(-1, w) == n, SCORE_MAX + 1)
            for j in range(1, nd):
                by_row = torch.empty(bh, n + 1, dtype=torch.int16)
                by_row.scatter_(1, perm, projs[:, :, j].reshape(bh, total))
                by_row[:, n] = SCORE_MAX + 1
                carried.append(by_row)
        else:
            score = carried.pop(0).gather(1, perm).view(-1, w)
        perm = perm.view(-1, w).gather(1, score.argsort(dim=1, stable=True)).view(bh, total)
    out = _group_leaves(feat.to(torch.bfloat16), perm.to(torch.int64), n, size)
    return out[:, :n]


def features(k: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """[BH, n, D] keys, [BH, D, r] map -> [BH, n + 1, r] bf16 unit features (row n zero)."""
    f = (k.to(torch.bfloat16) @ w.to(torch.bfloat16)).float()
    f = f / f.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    out = torch.zeros(k.shape[0], k.shape[1] + 1, w.shape[-1], dtype=torch.bfloat16)
    out[:, :-1] = f.to(torch.bfloat16)
    return out


def block_labels(order: torch.Tensor) -> torch.Tensor:
    """[BH, n] row per position -> block index per row."""
    bh, n = order.shape
    lab = torch.empty_like(order)
    lab.scatter_(1, order, (torch.arange(n) // 64).expand(bh, n).contiguous())
    return lab


def comembership_agreement(lab_a: torch.Tensor, lab_b: torch.Tensor, pairs: int = 400_000, seed: int = 1) -> float:
    """Fraction of sampled same-block pairs under A that are also same-block under B (per head mean)."""
    gen = torch.Generator().manual_seed(seed)
    vals = []
    for a, b in zip(lab_a, lab_b):
        n = a.numel()
        i = torch.randint(0, n, (pairs,), generator=gen)
        # partner in the same A block: random member of that block
        order = a.argsort()
        start = torch.searchsorted(a[order], a[i])
        size = torch.bincount(a)[a[i]]
        j = order[start + (torch.rand(pairs, generator=gen) * size).long().clamp(max=size - 1)]
        keep = i != j
        vals.append((b[i[keep]] == b[j[keep]]).float().mean().item())
    return sum(vals) / len(vals)


def block_coherence(x: torch.Tensor, lab: torch.Tensor) -> float:
    """Mean squared norm of block means of unit rows x [BH, n, D] (1 = identical rows in every block)."""
    vals = []
    for xb, lb in zip(x, lab):
        nb = int(lb.max()) + 1
        s = torch.zeros(nb, xb.shape[-1]).index_add_(0, lb, xb)
        c = torch.bincount(lb, minlength=nb).clamp(min=1)[:, None]
        vals.append(((s / c).square().sum(-1)).mean().item())
    return sum(vals) / len(vals)


def proxy_attention_error(q, k, v, lab, topk_ratio=0.25, queries=512, seed=2):
    """Relative output error of a block-sparse proxy: per query, exact top blocks by mean score + one
    weighted mean key/value per remaining block (Spark-like summary), against dense attention."""
    gen = torch.Generator().manual_seed(seed)
    errs = []
    for qb, kb, vb, lb in zip(q, k, v, lab):
        n, d = kb.shape
        nb = int(lb.max()) + 1
        qi = qb[torch.randint(0, n, (queries,), generator=gen)]
        s = (qi @ kb.T) / math.sqrt(d)
        dense = torch.softmax(s, -1) @ vb
        cnt = torch.bincount(lb, minlength=nb).float()
        kmean = torch.zeros(nb, d).index_add_(0, lb, kb) / cnt[:, None]
        vmean = torch.zeros(nb, d).index_add_(0, lb, vb) / cnt[:, None]
        bscore = (qi @ kmean.T) / math.sqrt(d)
        keep = bscore.topk(max(1, int(topk_ratio * nb)), -1).indices
        mask = torch.zeros(queries, nb, dtype=torch.bool).scatter_(1, keep, True)
        exact = mask[:, lb]
        logits = torch.cat([s.masked_fill(~exact, -math.inf), (bscore + cnt.log()).masked_fill(mask, -math.inf)], -1)
        p = torch.softmax(logits, -1)
        out = p[:, :n] @ vb + p[:, n:] @ vmean
        errs.append(((out - dense).norm() / dense.norm()).item())
    return sum(errs) / len(errs)
