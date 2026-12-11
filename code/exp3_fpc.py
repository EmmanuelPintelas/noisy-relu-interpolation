"""Experiment 3: the fresh-point cost W(s) = min{||f||_R : f(X) = y, f(x0) = s}.
For saved base solutions (exp1, f* = 0, sigma = 1) and fresh points x0 uniform in B(0, 0.8):
m = fhat(x0), D(e) = W(m + e) - V_n, and the dual weight c0 = W'(m + e) of the fresh point.
Normalisations: k_mean = 2 n D / (V_n e^2)  (curvature relative to the mean curvature V_n/n),
                k_eps  = D V_n eps^3 / e^2    (the blueprint's kappa_n = eps^-3 / V_n),
r0 = max(1, eps / dist(x0, X)).
usage: python exp3_fpc.py '{"d":2,"n":[100,200],"seeds":[3,3],"fresh":4,"e":[-2,-1,1,2],"out":"out3_d2.json"}'
"""
import sys, os, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cg import min_norm_interpolant, evaluate, sample_ball

cfg = json.loads(sys.argv[1])
d = cfg['d']
rows = json.load(open(cfg['out'])) if os.path.exists(cfg['out']) else []
done = {(r['n'], r['seed'], r['fresh'], r['e']) for r in rows}
for n, S in zip(cfg['n'], cfg['seeds']):
    eps = n ** (-1.0 / d)
    for s in range(S):
        z = np.load(f'sol/d{d}_n{n}_s{s}.npz')
        X, y = z['X'], z['y']
        base = dict(K=z['K'], W=z['W'], a=z['a'], beta=z['beta'])
        Vn = float(np.abs(z['a']).sum())
        rng = np.random.default_rng(77 + 1000 * n + s)
        X0 = sample_ball(cfg['fresh'], d, rng) * 0.8
        for f, x0 in enumerate(X0):
            m = float(evaluate(base, X, x0[None])[0])
            rho0 = float(np.linalg.norm(X - x0, axis=1).min())
            Xa = np.vstack([X, x0])
            if d == 2:
                th = (np.arange(8) + 0.5) * np.pi / 8
                Wn = np.c_[np.cos(th), np.sin(th)]
            else:
                Wn = rng.standard_normal((16, d)); Wn /= np.linalg.norm(Wn, axis=1, keepdims=True)
            init = (np.r_[z['K'], np.full(len(Wn), n)], np.vstack([z['W'], Wn]))
            if all((n, s, f, e) in done for e in cfg['e']):
                continue
            # consistent baseline: the enlarged problem with s = m has value V_n in exact
            # arithmetic; solving it with the same warm start makes D insensitive to the
            # (uncertified, d = 3) accuracy of the saved base solution.
            sol0 = min_norm_interpolant(Xa, np.r_[y, m], init=init)
            W0 = sol0['V']
            init = (np.r_[sol0['K'], np.full(len(Wn), n)], np.vstack([sol0['W'], Wn]))
            for e in cfg['e']:
                if (n, s, f, e) in done:
                    continue
                t0 = time.time()
                sol = min_norm_interpolant(Xa, np.r_[y, m + e], init=init)
                D = sol['V'] - W0
                row = dict(d=d, n=n, seed=s, fresh=f, e=e, m=m, rho0_over_eps=rho0 / eps,
                           r0=max(1.0, eps / rho0), Vn=Vn, W0=W0, W=sol['V'], lower=sol['lower'], D=D,
                           c0=float(sol['c'][n]), k_mean=2 * n * D / (Vn * e * e),
                           k_eps=D * Vn * eps ** 3 / (e * e), atoms=int(len(sol['a'])),
                           rounds=sol['rounds'], secs=time.time() - t0)
                rows.append(row)
                json.dump(rows, open(cfg['out'], 'w'))
                print(json.dumps(row), flush=True)
print('SUMMARY: n, #, median k_mean, min k_mean, median k_mean/r0^2, min k_mean/r0^2')
for n in cfg['n']:
    R = [r for r in rows if r['n'] == n]
    if R:
        k = np.array([r['k_mean'] for r in R]); q = np.array([r['k_mean'] / r['r0'] ** 2 for r in R])
        print(n, len(R), round(float(np.median(k)), 3), round(float(k.min()), 3),
              round(float(np.median(q)), 3), round(float(q.min()), 3), flush=True)
