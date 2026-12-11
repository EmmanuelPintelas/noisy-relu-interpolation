"""Experiment 4: the price of a planted pair and the saturation ratio.
Background: a saved exp1 sample (f* = 0, sigma = 1) with the points of B(0, 0.6 eps) removed;
a pair is planted at +-(delta/2) e1, delta = eps/r, with labels +1 and -1 (Delta = 2).
Records the pair price J' = (delta/2)(c_+ - c_-) of the dual vector (Proposition "pair test":
a fault through the pair forces J_w = 2), the overshoot max_{B(0,eps)} |f| and the tilt
T = (mean of d f/d x1 over B(0, eps/2)) * delta / Delta (T ~ 1: dipole, T ~ 0: fault).
Heuristic prediction: J' ~ (Delta/sigma) r / r_sat with r_sat = n^{(d-1)/(2d)}, capped at 2.
usage: python exp4_jprice.py '{"d":2,"n":[100,200],"seeds":[3,3],"r":[1,2,4,8,16,32,64,128],"out":"out4_d2.json"}'
"""
import sys, os, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cg import min_norm_interpolant, evaluate

cfg = json.loads(sys.argv[1])
d = cfg['d']
rows = json.load(open(cfg['out'])) if os.path.exists(cfg['out']) else []
done = {(r['n'], r['seed'], r['r']) for r in rows}
rng0 = np.random.default_rng(7)
U = rng0.standard_normal((20000, d)); U /= np.linalg.norm(U, axis=1, keepdims=True)
U *= rng0.random((20000, 1)) ** (1.0 / d)                    # uniform in the unit ball
for n, S in zip(cfg['n'], cfg['seeds']):
    eps = n ** (-1.0 / d)
    r_sat = n ** ((d - 1) / (2 * d))
    for s in range(S):
        z = np.load(f'sol/d{d}_n{n}_s{s}.npz')
        keep = (z['X'] ** 2).sum(1) >= (0.6 * eps) ** 2
        idx = -np.ones(len(keep), int); idx[keep] = np.arange(keep.sum())
        X0, y0 = z['X'][keep], z['y'][keep]
        ok = keep[z['K']]
        K, W = idx[z['K'][ok]], z['W'][ok]
        m = len(X0)                                           # pair indices m (label +1), m+1 (label -1)
        if d == 2:
            th = (np.arange(8) + 0.5) * np.pi / 8
            Wn = np.c_[np.cos(th), np.sin(th)]
        else:
            g = np.random.default_rng(s).standard_normal((16, d)); Wn = g / np.linalg.norm(g, axis=1, keepdims=True)
        init = (np.r_[K, np.full(len(Wn), m), np.full(len(Wn), m + 1)], np.vstack([W, Wn, Wn]))
        for r in cfg['r']:
            if (n, s, r) in done:
                continue
            delta = eps / r
            e1 = np.zeros(d); e1[0] = 1.0
            X = np.vstack([X0, delta / 2 * e1, -delta / 2 * e1])
            t0 = time.time()
            sol = min_norm_interpolant(X, np.r_[y0, 1.0, -1.0], init=init)
            init = (sol['K'], sol['W'])
            Jp = delta / 2 * (sol['c'][m] - sol['c'][m + 1])
            F = evaluate(sol, X, eps * U)
            h = 1e-4 * delta
            P = 0.5 * eps * U
            slope = (evaluate(sol, X, P + h * e1) - evaluate(sol, X, P - h * e1)) / (2 * h)
            row = dict(d=d, n=n, seed=s, r=r, r_over_rsat=r / r_sat, V=sol['V'], lower=sol['lower'],
                       Jp=float(Jp), overshoot=float(np.abs(F).max()),
                       mean_abs_ball=float(np.abs(F).mean()),
                       tilt=float(slope.mean() * delta / 2.0), atoms=int(len(sol['a'])),
                       rounds=sol['rounds'], secs=time.time() - t0)
            rows.append(row)
            json.dump(rows, open(cfg['out'], 'w'))
            print(json.dumps(row), flush=True)
print("SUMMARY: n, r, r/r_sat, mean J', mean overshoot, mean tilt")
for n in cfg['n']:
    for r in cfg['r']:
        R = [x for x in rows if x['n'] == n and x['r'] == r]
        if R:
            f = lambda k: round(float(np.mean([x[k] for x in R])), 3)
            print(n, r, round(r / n ** ((d - 1) / (2 * d)), 2), f('Jp'), f('overshoot'), f('tilt'), flush=True)
