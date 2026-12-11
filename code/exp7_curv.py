"""Experiment 7: second-order structure of the fresh-point cost at its minimum (d = 2).
Prediction (sliding atoms): W''(m) = 1/S(x0),
  S(x0) = sum over smooth atoms a of |mu_a| (d_theta E_a)^2 / H_a,
  E_a(theta) = (w_theta.(x0-x_k))_+ - sum_j ell_j(x0) (w_theta.(x_j-x_k))_+   (anchor x_k of atom a),
  H_a = |d^2_theta eta_hat| at the atom (= 1 for a sinusoidal arc peak).
Compared with W'(m+e)/e for small e (W'(m) = 0 when the edge is blocked).
"""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cg import min_norm_interpolant, evaluate, sample_ball, features

cfg = json.loads(sys.argv[1])
n, s = cfg['n'], cfg['seed']
z = np.load(f'sol/d2_n{n}_s{s}.npz')
X, y, K, W, a, c = z['X'], z['y'], z['K'], z['W'], z['a'], z['c']
base = dict(K=K, W=W, a=a, beta=z['beta'])
Phi = features(X, K, W)
B = np.hstack([Phi, np.ones((n, 1)), X])
gap = np.array([np.min(np.abs(np.delete((X - X[k]) @ w, k))) for k, w in zip(K, W)])
smooth = gap > 1e-9
rng = np.random.default_rng(5 + 1000 * n + s)
rows = []
for f, x0 in enumerate(sample_ball(cfg['fresh'], 2, rng) * 0.8):
    m = float(evaluate(base, X, x0[None])[0])
    phi0 = np.maximum(((x0[None] - X[K]) * W).sum(1), 0.0)
    ell = np.linalg.solve(B.T, np.r_[phi0, 1.0, x0])
    S = 0.0; H = []
    for j in np.where(smooth)[0]:
        k, w = K[j], W[j]
        wp = np.array([-w[1], w[0]])
        V = X - X[k]
        act = (V @ w) > 0
        eta2 = -float(c[act] @ (V[act] @ w))                  # second theta-derivative of eta_hat
        dE = (wp @ (x0 - X[k])) * float((x0 - X[k]) @ w > 0) - float(ell[:n][act] @ (V[act] @ wp))
        Ha = abs(eta2)
        H.append(Ha)
        S += abs(a[j]) * dE ** 2 / Ha
    th = (np.arange(8) + 0.5) * np.pi / 8
    init = (np.r_[K, np.full(8, n)], np.vstack([W, np.c_[np.cos(th), np.sin(th)]]))
    Xa = np.vstack([X, x0])
    meas = {}
    for e in cfg['e']:
        sol = min_norm_interpolant(Xa, np.r_[y, m + e], init=init, tol=1e-10)
        meas[e] = (float(sol['c'][n]), sol['V'] - float(np.abs(a).sum()))
    row = dict(n=n, fresh=f, nsmooth=int(smooth.sum()), natoms=len(K), S=S, pred_slope=1 / S,
               H_median=float(np.median(H)), slopes={str(e): meas[e][0] / e for e in cfg['e']},
               D={str(e): meas[e][1] for e in cfg['e']})
    rows.append(row)
    print(json.dumps(row), flush=True)
json.dump(rows, open(cfg['out'], 'w'))
