"""Experiment 6: the solution path of the fresh-point problem (mechanism of stiffness).
For a saved d = 2 sample and fresh points x0: W(m+e) and the dual weight c0(e) = W'(m+e) on a
fine grid of e (warm-started along the path), the number of atoms that change between grid
points, and the kink slopes T_+- of W at e = 0, computed from the edge of the dual optimal face:
  c(t) = (t, chat + t g),  g = -(Lagrange coefficients of the active basis at x0),
  T_+ = max{t >= 0: |eta_{c(t)}| <= 1},  T_- likewise for t <= 0  (exact arc-sweep check).
usage: python exp6_path.py '{"n":200,"seed":0,"fresh":3,"emax":3.0,"de":0.1,"out":"out6.json"}'
"""
import sys, os, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cg import min_norm_interpolant, evaluate, sample_ball, separate_2d, features


def kink_slopes(X, K, W, c, x0, Tmax):
    n = len(X)
    Phi = features(X, K, W)                                   # n x m (m = n-3 atoms)
    B = np.hstack([Phi, np.ones((n, 1)), X])                  # active basis on the data
    phi0 = np.maximum(((x0[None, :] - X[K]) * W).sum(1), 0.0)  # anchored atoms evaluated at x0
    b0 = np.r_[phi0, 1.0, x0]                                 # active basis at x0
    ell = np.linalg.solve(B.T, b0)                            # Lagrange coefficients at x0
    Xa = np.vstack([X, x0])
    out = []
    for sgn in (+1, -1):
        lo, hi = 0.0, Tmax
        for _ in range(40):                                   # bisection on feasibility
            t = 0.5 * (lo + hi)
            ca = np.r_[c - sgn * t * ell, sgn * t]
            sv, _, _ = separate_2d(Xa, ca, top=1)
            if np.abs(sv).max() <= 1 + 1e-9:
                lo = t
            else:
                hi = t
        out.append(lo)
    return out, float(np.abs(ell).sum()), float(np.abs(ell).max())


cfg = json.loads(sys.argv[1])
n, s = cfg['n'], cfg['seed']
z = np.load(f'sol/d2_n{n}_s{s}.npz')
X, y = z['X'], z['y']
base = dict(K=z['K'], W=z['W'], a=z['a'], beta=z['beta'])
Vn = float(np.abs(z['a']).sum()); eps = n ** -0.5
kap = n ** (1.25 - 1) / np.sqrt(np.log(n))                   # kappa_n of (S), sigma = 1
rng = np.random.default_rng(5 + 1000 * n + s)
rows = []
for f, x0 in enumerate(sample_ball(cfg['fresh'], 2, rng) * 0.8):
    m = float(evaluate(base, X, x0[None])[0])
    rho0 = float(np.linalg.norm(X - x0, axis=1).min())
    (Tp, Tm), l1, lmax = kink_slopes(X, z['K'], z['W'], z['c'], x0, Tmax=2.0 / rho0)
    th = (np.arange(8) + 0.5) * np.pi / 8
    Wn = np.c_[np.cos(th), np.sin(th)]
    Xa = np.vstack([X, x0])
    for sgn in (+1, -1):
        init = (np.r_[z['K'], np.full(8, n)], np.vstack([z['W'], Wn]))
        prev = None
        es = np.arange(cfg['de'], cfg['emax'] + 1e-9, cfg['de'])
        for e in es:
            sol = min_norm_interpolant(Xa, np.r_[y, m + sgn * e], init=init)
            init = (sol['K'], sol['W'])
            key = set(zip(sol['K'].tolist(), np.round(sol['W'], 9).ravel().tolist()[::2]))
            changes = None if prev is None else len(key ^ prev)
            prev = key
            row = dict(n=n, seed=s, fresh=f, rho0_over_eps=rho0 / eps, m=m, sign=sgn, e=float(e),
                       D=sol['V'] - Vn, c0=float(sol['c'][n]), Tplus=Tp, Tminus=Tm,
                       kappa=kap, ell_l1=l1, ell_max=lmax, changes=changes,
                       atoms=int(len(sol['a'])), lower=sol['lower'])
            rows.append(row)
            json.dump(rows, open(cfg['out'], 'w'))
        print(f'fresh {f} sign {sgn:+d}: rho0/eps={rho0/eps:.2f} T+={Tp:.3f} T-={Tm:.3f} '
              f'kappa={kap:.3f} |ell|_1={l1:.2f} c0(e)=' +
              ' '.join(f'{r["c0"]:.2f}' for r in rows if r['fresh'] == f and r['sign'] == sgn),
              flush=True)
