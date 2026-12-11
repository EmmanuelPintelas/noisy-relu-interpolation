"""Experiment 1: pure noise (f* = 0, sigma = 1), exact (d=2) / heuristic (d=3) minimum R-norm
interpolant. Records V_n, the certified lower bound, number of atoms, and L_p risks on a grid
of the ball (averages over the ball), p = 1,...,6, plus the sup.
usage: python exp1_scaling.py '{"d":2,"n":[100,200],"seeds":[4,4],"h_over_eps":0.2,"out":"out1_d2.json"}'
"""
import sys, os, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cg import sample_ball, min_norm_interpolant, evaluate, ball_grid

cfg = json.loads(sys.argv[1])
d = cfg['d']
rows = []
if os.path.exists(cfg['out']):
    rows = json.load(open(cfg['out']))
done = {(r['n'], r['seed']) for r in rows}
for n, S in zip(cfg['n'], cfg['seeds']):
    eps = n ** (-1.0 / d)
    G = ball_grid(cfg.get('h_over_eps', 0.2) * eps if d == 2 else cfg.get('h3', 0.04), d)
    for s in range(S):
        if (n, s) in done:
            continue
        rng = np.random.default_rng(10_000 * d + 100 * n + s)
        X = sample_ball(n, d, rng); y = rng.standard_normal(n)
        sol = min_norm_interpolant(X, y, verbose=False)
        F = evaluate(sol, X, G)
        a = np.abs(F)
        inner = (G ** 2).sum(1) <= 0.8 ** 2
        os.makedirs('sol', exist_ok=True)
        np.savez_compressed(f'sol/d{d}_n{n}_s{s}.npz', X=X, y=y, K=sol['K'], W=sol['W'], a=sol['a'], beta=sol['beta'], c=sol['c'])
        row = dict(d=d, n=n, seed=s, V=sol['V'], lower=sol['lower'], maxviol=sol['maxviol'],
                   atoms=int(len(sol['a'])), rounds=sol['rounds'], secs=sol['secs'], sup=float(a.max()),
                   L={str(p): float((a ** p).mean()) for p in range(1, 7)},
                   tail={str(t): float((a > t).mean()) for t in (2, 3, 4, 6, 8)},
                   Lin={str(p): float((a[inner] ** p).mean()) for p in range(1, 7)},
                   tailin={str(t): float((a[inner] > t).mean()) for t in (2, 3, 4, 6, 8)},
                   grid=int(len(G)))
        rows.append(row)
        json.dump(rows, open(cfg['out'], 'w'))
        print(json.dumps(row), flush=True)
print('SUMMARY')
for n in cfg['n']:
    R = [r for r in rows if r['n'] == n]
    if not R:
        continue
    m = lambda f: float(np.mean([f(r) for r in R]))
    print(n, len(R), 'V=%.1f lower=%.1f atoms=%.0f sup=%.2f L1=%.3f L2=%.3f L3=%.3f L4=%.3f L6=%.2f secs=%.0f' % (
        m(lambda r: r['V']), m(lambda r: r['lower']), m(lambda r: r['atoms']), m(lambda r: r['sup']),
        m(lambda r: r['L']['1']), m(lambda r: r['L']['2']), m(lambda r: r['L']['3']), m(lambda r: r['L']['4']),
        m(lambda r: r['L']['6']), m(lambda r: r['secs'])), flush=True)
