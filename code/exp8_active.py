"""Experiment 8: approximation power of the active basis of the exact minimiser.
fhat = I_act(y), where I_act interpolates data on X by the atoms of fhat plus affine functions.
For every interpolant f_ref of the data, fhat - f* = (f_ref - f*) - (I - I_act) f_ref.
We measure, for saved minimisers:
  Lam1  : mean over the ball of the Lebesgue function sum_k |ell_k(x)| of I_act;
  e_act : worst-case L2(B) error of I_act over F in span{K(., z_j)} with ||F||_H <= 1,
          K the Matern-3/2 kernel (native space H^{(d+3)/2});
  e_ker : the same for kernel interpolation on X (optimal-rate benchmark);
  typ   : median L2 error of I_act and of kernel interpolation for random F = sum a_j K(., z_j).
usage: python exp8_active.py '{"d":2,"n":[100,200,400],"seeds":[2,2,2],"out":"out8_d2.json"}'
"""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cg import ball_grid

cfg = json.loads(sys.argv[1]); d = cfg['d']
ell_k = cfg.get('ell', 0.5)


def matern(A, Bm):
    r = np.sqrt(np.maximum(((A[:, None, :] - Bm[None, :, :]) ** 2).sum(-1), 0.0))
    s = np.sqrt(3.0) * r / ell_k
    return (1 + s) * np.exp(-s)


def active(P, X, K, W):
    return np.hstack([np.maximum(np.einsum('pmd,md->pm', P[:, None, :] - X[K][None], W), 0.0),
                      np.ones((len(P), 1)), P])


rows = json.load(open(cfg['out'])) if os.path.exists(cfg['out']) else []
for n, S in zip(cfg['n'], cfg['seeds']):
    G = ball_grid(0.025 if d == 2 else 0.07, d); wG = 1.0 / len(G)          # averages over B
    for s in range(S):
        z = np.load(f'sol/d{d}_n{n}_s{s}.npz'); X, K, W = z['X'], z['K'], z['W']
        B = active(X, X, K, W)                                              # n x n
        Binv = np.linalg.inv(B)
        PhiG = active(G, X, K, W)
        L = PhiG @ Binv                                                     # Lagrange functions on G
        lam1 = float(np.abs(L).sum(1).mean())
        rng = np.random.default_rng(3 + s)
        Nz = int(cfg.get('zfac', 3) * n)
        Z = rng.standard_normal((Nz, d)); Z /= np.linalg.norm(Z, axis=1, keepdims=True)
        Z *= rng.random((Nz, 1)) ** (1.0 / d)
        Kzz = matern(Z, Z) + 1e-10 * np.eye(Nz)
        C = np.linalg.cholesky(Kzz)
        KGZ, KXZ, KXX = matern(G, Z), matern(X, Z), matern(X, X) + 1e-10 * np.eye(n)
        M_act = KGZ - L @ KXZ
        M_ker = KGZ - matern(G, X) @ np.linalg.solve(KXX, KXZ)
        out = {}
        for name, M in (('act', M_act), ('ker', M_ker)):
            T = np.linalg.solve(C, (M * np.sqrt(wG)).T).T                    # M C^{-T}
            sv = np.linalg.svd(T, compute_uv=False)
            A = rng.standard_normal((Nz, 20)); A = np.linalg.solve(C.T, A)  # random unit-norm F
            nrm = np.sqrt(np.einsum('ij,ij->j', A, Kzz @ A))
            errs = np.sqrt(wG * ((M @ A) ** 2).sum(0)) / nrm
            out[name] = (float(sv[0]), float(np.median(errs)))
        row = dict(d=d, n=n, seed=s, Lam1=lam1, e_act=out['act'][0], e_ker=out['ker'][0],
                   typ_act=out['act'][1], typ_ker=out['ker'][1], Nz=Nz)
        rows.append(row); json.dump(rows, open(cfg['out'], 'w'))
        print(json.dumps(row), flush=True)
