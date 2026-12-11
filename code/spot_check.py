"""Quick evidence that the raw results in results/ were produced by the code in code/.

Part 1 (under a minute, no optimisation). Regenerates every random input from its seed and compares
it with the stored data: the sample and the labels of every base solution in results/sol/, the value
V_n of every stored minimiser, and the fresh points of the stiffness, path and sliding-atom
experiments (through their distance to the sample and the prediction of the stored minimiser).

Part 2 (about a quarter of an hour). Re-solves a sample of the published cases from scratch with the
unchanged experiment scripts, in a temporary folder, and compares every stored field (except the
wall-clock time and the iteration count) with the new values. Optimal values of the linear programmes
must agree to 1e-6 relative in d = 2 (exact pricing) and to 1e-4 in d = 3 (heuristic pricing). All
other fields depend on the particular minimiser or dual vector that the solver returns, and must agree
to 1e-2. The output gives the largest differences, and says when a case is reproduced bit for bit.

usage:  python code/spot_check.py [--part 1|2|all]
"""
import argparse, json, os, shutil, sys, tempfile, time
import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(CODE, '..', 'results')
sys.path.insert(0, CODE)
from runtools import run_script

ap = argparse.ArgumentParser()
ap.add_argument('--part', default='all', choices=['1', '2', 'all'])
args = ap.parse_args()
load = lambda f: [r for r in json.load(open(os.path.join(RES, f))) if not r.get('_placeholder')]
sol = lambda d, n, s: np.load(os.path.join(RES, 'sol', f'd{d}_n{n}_s{s}.npz'))
npass = nfail = 0


def n_fresh(d, n, s, f, e):
    """number of fresh points per sample in the run that produced a stiffness case"""
    return 4 if n <= 200 else 3


def report(ok, text):
    global npass, nfail
    npass += bool(ok)
    nfail += not ok
    print(f'{"PASS" if ok else "FAIL"}  {text}', flush=True)


# ---------------------------------------------------------------------------------------- part 1
def part1():
    from cg import sample_ball, evaluate
    for d in (2, 3):                                   # base solutions of the scaling experiment
        rows = load(f'out1_d{d}.json')
        worst_x = worst_v = 0.0
        bad = []
        for r in rows:
            n, s = r['n'], r['seed']
            rng = np.random.default_rng(10_000 * d + 100 * n + s)     # as in exp1_scaling.py
            X = sample_ball(n, d, rng); y = rng.standard_normal(n)
            z = sol(d, n, s)
            worst_x = max(worst_x, float(np.abs(z['X'] - X).max()), float(np.abs(z['y'] - y).max()))
            V = float(np.abs(z['a']).sum())
            worst_v = max(worst_v, abs(V - r['V']) / r['V'])
            if len(z['a']) != r['atoms']:
                bad.append((n, s))
        report(worst_x == 0 and worst_v < 1e-12 and not bad,
               f'd={d}: samples and labels of all {len(rows)} base solutions regenerate exactly from their '
               f'seeds (max difference {worst_x:.1e}); V_n and the neuron counts match the stored minimisers '
               f'(max relative difference {worst_v:.1e})')
    for d in (2, 3):                                   # fresh points of the stiffness experiment
        rows = load(f'out3_d{d}.json')
        worst = 0.0
        for r in rows:
            n, s, f = r['n'], r['seed'], r['fresh']
            z = sol(d, n, s)
            rng = np.random.default_rng(77 + 1000 * n + s)            # as in exp3_fpc.py
            x0 = sample_ball(n_fresh(d, n, s, f, r['e']), d, rng)[f] * 0.8
            base = dict(K=z['K'], W=z['W'], a=z['a'], beta=z['beta'])
            m = float(evaluate(base, z['X'], x0[None])[0])
            rho = float(np.linalg.norm(z['X'] - x0, axis=1).min()) / n ** (-1.0 / d)
            worst = max(worst, abs(m - r['m']), abs(rho - r['rho0_over_eps']))
        report(worst < 1e-9, f'd={d}: the fresh points of all {len(rows)} stiffness cases regenerate from their seeds '
                             f'(distance to the sample and prediction, max difference {worst:.1e})')
    rows = load('out6_n100.json')                      # path experiment
    z = sol(2, 100, 0)
    rng = np.random.default_rng(5 + 1000 * 100 + 0)                  # as in exp6_path.py
    X0 = sample_ball(3, 2, rng) * 0.8
    base = dict(K=z['K'], W=z['W'], a=z['a'], beta=z['beta'])
    worst = 0.0
    for r in rows:
        x0 = X0[r['fresh']]
        m = float(evaluate(base, z['X'], x0[None])[0])
        rho = float(np.linalg.norm(z['X'] - x0, axis=1).min()) / 100 ** -0.5
        worst = max(worst, abs(m - r['m']), abs(rho - r['rho0_over_eps']))
    report(worst < 1e-9, f'path experiment: the three fresh points regenerate from their seed (max difference {worst:.1e})')
    rows = load('out7_n100.json')
    report(all(r['natoms'] == len(z['a']) for r in rows),
           f'sliding atoms: the active set analysed has the {len(z["a"])} neurons of the stored minimiser')


# ---------------------------------------------------------------------------------------- part 2
E3 = (-2, -1, 1, 2)
CASES = [
    # label, script, config (without "out"), output file, key fields, cases to skip, base solutions needed
    ('scaling, d=2, n=50 and 100, all 20 samples', 'exp1_scaling.py',
     {"d": 2, "n": [50, 100], "seeds": [10, 10]}, 'out1_d2.json', ('n', 'seed'), [], []),
    ('scaling, d=3, n=50 and 100, all 16 samples', 'exp1_scaling.py',
     {"d": 3, "n": [50, 100], "seeds": [8, 8]}, 'out1_d3.json', ('n', 'seed'), [], []),
    ('planted pair, d=2, n=200, sample 0, r=4', 'exp2_pairs.py',
     {"d": 2, "n": 200, "seeds": 1, "r": [4]}, 'out2_d2.json', ('seed', 'r'), [], []),
    ('stiffness, d=2, n=100, sample 0, fresh point 0, e=-2,-1,1,2', 'exp3_fpc.py',
     {"d": 2, "n": [100], "seeds": [1], "fresh": 4, "e": list(E3)}, 'out3_d2.json', ('n', 'seed', 'fresh', 'e'),
     [(100, 0, f, e) for f in (1, 2, 3) for e in E3], ['d2_n100_s0.npz']),
    ('stiffness, d=3, n=400, sample 0, fresh point 0, e=2 (enlarged baseline)', 'exp3_fpc.py',
     {"d": 3, "n": [400], "seeds": [1], "fresh": 3, "e": [-2, 2]}, 'out3_d3.json', ('n', 'seed', 'fresh', 'e'),
     [(400, 0, 0, -2)] + [(400, 0, f, e) for f in (1, 2) for e in (-2, 2)], ['d3_n400_s0.npz']),
    ('pair price, d=2, n=100, sample 0, all eight ratios', 'exp4_jprice.py',
     {"d": 2, "n": [100], "seeds": [1], "r": [1, 2, 4, 8, 16, 32, 64, 128]}, 'out4_d2.json', ('n', 'seed', 'r'), [],
     ['d2_n100_s0.npz']),
    ('pair price, d=3, n=100, sample 0, all eight ratios', 'exp4_jprice.py',
     {"d": 3, "n": [100], "seeds": [1], "r": [1, 2, 4, 8, 16, 32, 64, 128]}, 'out4_d3.json', ('n', 'seed', 'r'), [],
     ['d3_n100_s0.npz']),
    ('path, d=2, n=100, first three steps of all six paths', 'exp6_path.py',
     {"n": 100, "seed": 0, "fresh": 3, "emax": 0.3, "de": 0.1}, 'out6_n100.json', ('fresh', 'sign', 'e'), [],
     ['d2_n100_s0.npz']),
    ('sliding atoms, d=2, n=100, complete', 'exp7_curv.py',
     {"n": 100, "seed": 0, "fresh": 3, "e": [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1]}, 'out7_n100.json', ('fresh',), [],
     ['d2_n100_s0.npz']),
    ('active basis, d=2, n=100, sample 0', 'exp8_active.py',
     {"d": 2, "n": [100], "seeds": [1]}, 'out8_d2.json', ('n', 'seed'), [], ['d2_n100_s0.npz']),
    ('active basis, d=3, n=100, sample 0', 'exp8_active.py',
     {"d": 3, "n": [100], "seeds": [1]}, 'out8_d3.json', ('n', 'seed'), [], ['d3_n100_s0.npz']),
]
IGNORE = {'secs', 'rounds'}            # wall-clock time and iteration count
# Optimal values of linear programmes (and their differences). They are determined up to the stopping
# tolerance of cg.py; all other fields depend on the particular minimiser or dual vector the solver returns.
VALUES = {'V', 'W', 'W0', 'Vn', 'lower', 'D', 'V_lin', 'V_unit'}
RTOL_VALUE = {2: 1e-6, 3: 1e-4}        # exact pricing (certified) in d = 2, heuristic pricing in d = 3
RTOL_OTHER = 1e-2                      # below the precision of every number that the paper quotes


def key_of(r, keys):
    return tuple(round(r[k], 9) if isinstance(r[k], float) else r[k] for k in keys)


def differences(a, b, out, field=None):
    """largest relative difference between two stored rows, per class ('value' or 'other')"""
    if isinstance(a, dict):
        for k in a:
            if k not in IGNORE:
                differences(a[k], b.get(k) if isinstance(b, dict) else None, out, k if field is None else field)
        return
    cls = 'value' if field in VALUES else 'other'
    if isinstance(a, list):
        if not isinstance(b, list) or len(a) != len(b):
            out[cls] = np.inf
            return
        for x, y in zip(a, b):
            differences(x, y, out, field)
        return
    if a is None or b is None or isinstance(a, str):
        if a != b:
            out[cls] = np.inf
        return
    a, b = float(a), float(b)
    rel = 0.0 if a == b or abs(a - b) <= 1e-12 else abs(a - b) / max(abs(a), abs(b))
    out[cls] = max(out[cls], rel)


def part2():
    tmp = tempfile.mkdtemp(prefix='spotcheck_')
    os.makedirs(os.path.join(tmp, 'sol'))
    log = os.path.join(tmp, 'spot_check.log')
    for label, script, cfg, out, keys, skip, need in CASES:
        for f in need:
            shutil.copy(os.path.join(RES, 'sol', f), os.path.join(tmp, 'sol', f))
        name = 'new_' + out
        if os.path.exists(os.path.join(tmp, name)):
            os.remove(os.path.join(tmp, name))
        t0 = time.time()
        expect = None
        if skip:                       # the stiffness cases that are to be re-solved
            expect = [(n, s, f, e) for n, S in zip(cfg['n'], cfg['seeds']) for s in range(S)
                      for f in range(cfg['fresh']) for e in cfg['e'] if (n, s, f, e) not in skip]
        code = run_script(script, dict(cfg, out=name), tmp, log, skip=skip, keys=keys, expect=expect)
        new = [r for r in json.load(open(os.path.join(tmp, name)))] if code == 0 else []
        pub = {key_of(r, keys): r for r in load(out)}
        d = cfg.get('d', 2)
        worst = {'value': 0.0, 'other': 0.0}
        matched = 0
        for r in new:
            if key_of(r, keys) in pub:
                matched += 1
                differences(pub[key_of(r, keys)], r, worst)
        ok = (code == 0 and matched == len(new) > 0
              and worst['value'] <= RTOL_VALUE[d] and worst['other'] <= RTOL_OTHER)
        if matched and worst['value'] == worst['other'] == 0:
            what = 'all stored fields identical to the published ones (bit for bit)'
        else:
            what = (f'optimal values agree to {worst["value"]:.1e} (tolerance {RTOL_VALUE[d]:.0e}), '
                    f'the other fields to {worst["other"]:.1e} (tolerance {RTOL_OTHER:.0e})')
        report(ok, f'{label}: {matched} case(s) re-solved in {time.time() - t0:.0f} s; {what}')
    print(f'(console output of the re-solves: {log})')


if args.part in ('1', 'all'):
    print('Part 1: random inputs regenerated from their seeds', flush=True)
    part1()
if args.part in ('2', 'all'):
    print('Part 2: published cases re-solved from scratch', flush=True)
    part2()
print(f'{npass + nfail} checks: {npass} pass, {nfail} fail.')
sys.exit(1 if nfail else 0)
