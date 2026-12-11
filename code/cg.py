"""Column generation for minimum R-norm interpolation (two-layer ReLU, unpenalised affine part).

Primal:  min sum_m |a_m|  s.t.  sum_m a_m ((x_i - x_{k_m}) . w_m)_+ + beta_0 + beta . x_i = y_i.
Every atom is a hyperplane through a data point (anchored), which is no loss of generality:
for fixed w the dual certificate b -> eta(w,b) is piecewise linear with kinks at w.x_k.
Pricing (= dual separation) is EXACT in d = 2 (sweep over the arcs of the angle circle) and
heuristic in d = 3 (dense direction grid + fixed-point refinement).  The dual vector c,
rescaled by the largest certificate value found, gives a certified lower bound in d = 2.
"""
import math, time
import numpy as np
import torch
from scipy.optimize import linprog

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
TD = torch.float64


def sample_ball(n, d, rng):
    g = rng.standard_normal((n, d))
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    return g * rng.random((n, 1)) ** (1.0 / d)


# ----------------------------------------------------------------------------- separation
def separate_2d(X, c, top=1):
    """Exact max over (anchor k, angle theta) of |sum_i c_i ((x_i-x_k).w_theta)_+|.
    Returns arrays (val, k, w) of the best `top` candidates per anchor (val = signed value)."""
    Xt = torch.as_tensor(X, dtype=TD, device=DEV)
    ct = torch.as_tensor(c, dtype=TD, device=DEV)
    n = Xt.shape[0]
    D = Xt[None, :, :] - Xt[:, None, :]                      # D[k,i] = x_i - x_k
    V = ct[None, :, None] * D                                # contribution vectors
    act0 = D[..., 0] > 0
    phi = torch.atan2(D[..., 1], D[..., 0])
    t = torch.remainder(phi + math.pi / 2, math.pi)
    eye = torch.eye(n, dtype=torch.bool, device=DEV)
    t = torch.where(eye, torch.full_like(t, math.pi), t)     # self: never toggles
    act0 = act0 & ~eye
    s = torch.where(act0, -1.0, 1.0).to(TD)
    s = torch.where(eye, torch.zeros_like(s), s)
    A0 = (V * act0[..., None]).sum(1)                        # (k,2) at theta = 0
    ts, order = torch.sort(t, dim=1)
    Vs = torch.gather(V * s[..., None], 1, order[..., None].expand(-1, -1, 2))
    AB = A0[:, None, :] + torch.cumsum(Vs, dim=1)            # vector after l-th toggle
    AB = torch.cat([A0[:, None, :], AB[:, :-1, :]], dim=1)   # vector on arc l: [t_{l-1}, t_l]
    lo = torch.cat([torch.zeros(n, 1, dtype=TD, device=DEV), ts[:, :-1]], dim=1)
    hi = ts
    th0 = torch.remainder(torch.atan2(AB[..., 1], AB[..., 0]), math.pi)
    inside = (th0 >= lo) & (th0 <= hi)
    nrm = torch.linalg.norm(AB, dim=-1)
    def val(th):
        return AB[..., 0] * torch.cos(th) + AB[..., 1] * torch.sin(th)
    cand_th = torch.stack([lo, hi, th0], 0)
    cand_v = torch.stack([val(lo), val(hi), torch.where(inside, val(th0), torch.zeros_like(nrm))], 0)
    av = cand_v.abs()
    best_idx = av.argmax(0)                                  # (k, arcs)
    bv = torch.gather(cand_v, 0, best_idx[None]).squeeze(0)
    bt = torch.gather(cand_th, 0, best_idx[None]).squeeze(0)
    vals, arc = bv.abs().topk(top, dim=1)
    sv = torch.gather(bv, 1, arc)
    th = torch.gather(bt, 1, arc)
    k = torch.arange(n, device=DEV)[:, None].expand(-1, top)
    W = torch.stack([torch.cos(th), torch.sin(th)], -1)
    return sv.reshape(-1).cpu().numpy(), k.reshape(-1).cpu().numpy(), W.reshape(-1, 2).cpu().numpy()


def fib_sphere(m):
    i = np.arange(m) + 0.5
    phi = np.arccos(1 - 2 * i / m); th = math.pi * (1 + 5 ** 0.5) * i
    W = np.c_[np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)]
    return W[W[:, 2] >= 0]                                    # half sphere suffices (eta(-w,-b)=eta(w,b))


def separate_3d(X, c, ndir=3000, refine=6, chunk=64):
    Xt = torch.as_tensor(X, dtype=TD, device=DEV); ct = torch.as_tensor(c, dtype=TD, device=DEV)
    n = Xt.shape[0]
    Wg = torch.as_tensor(fib_sphere(2 * ndir), dtype=TD, device=DEV)
    out_v, out_k, out_w = [], [], []
    for k0 in range(0, n, chunk):
        ks = torch.arange(k0, min(n, k0 + chunk), device=DEV)
        D = Xt[None, :, :] - Xt[ks][:, None, :]               # (K, n, 3)
        P = torch.einsum('kid,md->kmi', D, Wg)                # (K, M, n)
        G = (torch.clamp(P, min=0) * ct).sum(-1)             # (K, M)
        j = G.abs().argmax(1)
        w = Wg[j]
        sg = torch.sign(G[torch.arange(len(ks)), j])[:, None]  # g(-w) = g(w): the sign is that of g
        for _ in range(refine):                              # fixed point w <- sg*v_active/|v_active|
            act = (torch.einsum('kid,kd->ki', D, w) > 0).to(TD)
            v = torch.einsum('ki,i,kid->kd', act, ct, D)
            w_new = sg * v / torch.linalg.norm(v, dim=1, keepdim=True).clamp_min(1e-300)
            g_old = sg[:, 0] * (torch.clamp(torch.einsum('kid,kd->ki', D, w), min=0) * ct).sum(1)
            g_new = sg[:, 0] * (torch.clamp(torch.einsum('kid,kd->ki', D, w_new), min=0) * ct).sum(1)
            w = torch.where((g_new > g_old)[:, None], w_new, w)
        g = (torch.clamp(torch.einsum('kid,kd->ki', D, w), min=0) * ct).sum(1)
        out_v.append(g); out_k.append(ks); out_w.append(w)
    return torch.cat(out_v).cpu().numpy(), torch.cat(out_k).cpu().numpy(), torch.cat(out_w).cpu().numpy()


# ----------------------------------------------------------------------------- LP
def features(X, K, W):
    return np.maximum(np.einsum('imd,md->im', X[:, None, :] - X[K][None, :, :], W), 0.0)


def solve_restricted(X, y, K, W):
    n, d = X.shape
    Phi = features(X, K, W)
    m = Phi.shape[1]
    A = np.hstack([Phi, -Phi, np.ones((n, 1)), X])
    cost = np.r_[np.ones(2 * m), np.zeros(d + 1)]
    bnd = [(0, None)] * (2 * m) + [(None, None)] * (d + 1)
    res = linprog(cost, A_eq=A, b_eq=y, bounds=bnd, method='highs-ipm')
    if res.status != 0:                                       # rare numerical failure: dual simplex
        res = linprog(cost, A_eq=A, b_eq=y, bounds=bnd, method='highs-ds')
    if res.status != 0:
        raise RuntimeError(res.message)
    a = res.x[:m] - res.x[m:2 * m]
    return res.fun, a, res.x[2 * m:], res.eqlin.marginals     # dual c with V = c.y


def min_norm_interpolant(X, y, tol=1e-7, max_rounds=400, verbose=False, init=None, top=8, age_max=3):
    n, d = X.shape
    rng = np.random.default_rng(0)
    if init is None:                                          # start: a few anchored atoms per point
        m0 = 8 if d == 2 else 4
        K = np.repeat(np.arange(n), m0)
        if d == 2:
            th = (np.arange(m0) + 0.5) * np.pi / m0
            W = np.tile(np.c_[np.cos(th), np.sin(th)], (n, 1))
        else:
            W = rng.standard_normal((m0 * n, d)); W /= np.linalg.norm(W, axis=1, keepdims=True)
    else:
        K, W = init
    age = np.zeros(len(K), int)
    t0 = time.time(); hist = []
    for it in range(max_rounds):
        V, a, beta, c = solve_restricted(X, y, K, W)
        if d == 2:
            sv, sk, sw = separate_2d(X, c, top=top)
        else:
            sv, sk, sw = separate_3d(X, c)
        mx = float(np.abs(sv).max())
        lower = float(c @ y) / max(mx, 1.0)
        hist.append((V, lower, mx))
        if verbose:
            print(f'  round {it:3d}  V={V:.4f}  lower={lower:.4f}  maxviol={mx:.6f}  cols={len(K)}  {time.time()-t0:.0f}s', flush=True)
        if mx <= 1 + tol:
            break
        used = np.abs(a) > 1e-12                              # keep used columns and recent ones
        age = np.where(used, 0, age + 1)
        keep = age <= age_max
        new = np.abs(sv) > 1 + tol
        K = np.r_[K[keep], sk[new]]; W = np.vstack([W[keep], sw[new]])
        age = np.r_[age[keep], np.zeros(int(new.sum()), int)]
        a = np.r_[a[keep], np.zeros(int(new.sum()))]
    keep = np.abs(a) > 1e-12
    return dict(V=V, lower=lower, maxviol=mx, K=K[keep], W=W[keep], a=a[keep], beta=beta,
                c=c, rounds=it + 1, secs=time.time() - t0)


def evaluate(sol, X, G, chunk=20000):
    Xa = torch.as_tensor(X[sol['K']], dtype=TD, device=DEV)
    Wt = torch.as_tensor(sol['W'], dtype=TD, device=DEV)
    at = torch.as_tensor(sol['a'], dtype=TD, device=DEV)
    beta = sol['beta']
    out = []
    for s in range(0, len(G), chunk):
        g = torch.as_tensor(G[s:s + chunk], dtype=TD, device=DEV)
        P = torch.clamp((g[:, None, :] - Xa[None, :, :]).mul(Wt[None]).sum(-1), min=0)
        out.append((P @ at).cpu().numpy())
    return np.concatenate(out) + beta[0] + G @ beta[1:]


def ball_grid(h, d):
    g = np.arange(-1 + h / 2, 1, h)
    G = np.stack(np.meshgrid(*([g] * d), indexing='ij'), -1).reshape(-1, d)
    return G[(G ** 2).sum(1) <= 1]
