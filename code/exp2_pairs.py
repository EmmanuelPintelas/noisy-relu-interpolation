"""Experiment 2: response of the exact minimiser to a planted close pair (dipole vs fault).
Background: n-2 uniform points with a hole of radius 0.6*eps around the origin, Gaussian labels.
Pair at +-(delta/2) e1, delta = eps/r, labels ybar +- Delta/2.
 (a) linear response: Delta = c/r (small), response R = max_{B(0,eps)} |f_+ - f_-| / 2, normalised by Delta/2;
 (b) unit-size difference: Delta = 2 sigma, overshoot max_{B(0,eps)} |f| for labels +-1.
usage: python exp2_pairs.py '{"d":2,"n":400,"seeds":4,"r":[1,2,4,8,16,32,64],"out":"out2_d2.json"}'
"""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cg import sample_ball, min_norm_interpolant, evaluate

cfg = json.loads(sys.argv[1])
d, n, S = cfg['d'], cfg['n'], cfg['seeds']
eps = n ** (-1.0 / d)
rng0 = np.random.default_rng(7)
G = rng0.standard_normal((6000, d)); G /= np.linalg.norm(G, axis=1, keepdims=True)
G *= eps * rng0.random((6000, 1)) ** (1.0 / d)                 # uniform test points in B(0, eps)
rows = []
for s in range(S):
    rng = np.random.default_rng(500 + 31 * s + 1000 * d)
    X0 = sample_ball(n - 2, d, rng)
    while True:
        bad = (X0 ** 2).sum(1) < (0.6 * eps) ** 2
        if not bad.any():
            break
        X0[bad] = sample_ball(int(bad.sum()), d, rng)
    y0 = rng.standard_normal(n - 2); ybar = rng.standard_normal()
    for r in cfg['r']:
        delta = eps / r
        e1 = np.zeros(d); e1[0] = 1.0
        X = np.vstack([X0, delta / 2 * e1, -delta / 2 * e1])
        D = cfg.get('c', 1.0) / r
        F = {}
        V = {}
        for sg in (+1, -1):
            sol = min_norm_interpolant(X, np.r_[y0, ybar + sg * D / 2, ybar - sg * D / 2])
            F[sg] = evaluate(sol, X, G); V[sg] = sol['V']
        resp = float(np.abs(F[1] - F[-1]).max() / 2)
        sol = min_norm_interpolant(X, np.r_[y0, 1.0, -1.0])
        Fu = evaluate(sol, X, G)
        row = dict(d=d, n=n, seed=s, r=r, lin_resp_over_halfDelta=resp / (D / 2),
                   overshoot_unit=float(np.abs(Fu).max()), V_unit=sol['V'], V_lin=(V[1] + V[-1]) / 2)
        rows.append(row)
        json.dump(rows, open(cfg['out'], 'w'))
        print(json.dumps(row), flush=True)
print('SUMMARY (mean over seeds): r, linear response/(Delta/2), overshoot for labels +-1')
for r in cfg['r']:
    R = [x for x in rows if x['r'] == r]
    print(r, round(float(np.mean([x['lin_resp_over_halfDelta'] for x in R])), 2),
          round(float(np.mean([x['overshoot_unit'] for x in R])), 2))
