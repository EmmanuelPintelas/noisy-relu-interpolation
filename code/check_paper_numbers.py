"""Recomputes every number that the paper and its supplementary materials quote from the experiments,
and compares it with the printed value.

usage:  python code/check_paper_numbers.py [--results DIR] [--outputs DIR]

The defaults are results/ and outputs/ of this repository. Each line of the output starts with PASS or
FAIL, followed by the place in the paper, the claim as printed, and the recomputed value. Printed
numbers are compared after rounding the recomputed value to the printed number of digits; verbal
claims ("about", "at most", "does not decrease") are checked with the tolerance stated next to them
in this file. The last lines compare the regenerated tables and figures with the published ones.
"""
import argparse, collections, json, math, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('--results', default=os.path.join(HERE, '..', 'results'))
ap.add_argument('--outputs', default=os.path.join(HERE, '..', 'outputs'))
args = ap.parse_args()
RES, OUT = args.results, args.outputs
PUB = os.path.join(HERE, '..', 'outputs', 'published')


def load(f):                        # placeholder rows can only remain after an interrupted re-run
    return [r for r in json.load(open(os.path.join(RES, f))) if not r.get('_placeholder')]


lam = lambda d, n: math.sqrt(math.log(n)) if d == 2 else 1.0     # lambda_d(n)
beta = lambda d: (d + 3) / (2 * d)                                 # beta_d
rsat = lambda d, n: n ** ((d - 1) / (2 * d))                       # r_sat
kap = lambda d, n: n ** (beta(d) - 1) / lam(d, n)                  # kappa_n of (S), sigma = 1
f0 = lambda x: f'{x:.0f}'
f1 = lambda x: f'{x:.1f}'
f2 = lambda x: f'{x:.2f}'


def by_n(rows):
    g = collections.defaultdict(list)
    for r in rows:
        g[r['n']].append(r)
    return dict(sorted(g.items()))


def mean_by_n(rows, fn):
    return {n: float(np.mean([fn(r) for r in R])) for n, R in by_n(rows).items()}


def loglog_slope(xs, ys):
    return float(np.polyfit(np.log(np.asarray(xs, float)), np.log(np.asarray(ys, float)), 1)[0])


E1 = {d: load(f'out1_d{d}.json') for d in (2, 3)}     # scaling
E2 = {d: load(f'out2_d{d}.json') for d in (2, 3)}     # planted pair
E3 = {d: load(f'out3_d{d}.json') for d in (2, 3)}     # stiffness of the fresh-point cost
E4 = {d: load(f'out4_d{d}.json') for d in (2, 3)}     # pair price
E6 = load('out6_n100.json')                           # path of the fresh-point problem
E7 = load('out7_n100.json')                           # sliding atoms
E8 = {d: load(f'out8_d{d}.json') for d in (2, 3)}     # active basis

CLAIMS = []


def claim(place, text):
    def deco(fn):
        CLAIMS.append((place, text, fn))
        return fn
    return deco


# ------------------------------------------------------------------ derived quantities
def kcurv(r):                       # curvature k = D / (kappa_n e^2)
    return r['D'] / (kap(r['d'], r['n']) * r['e'] ** 2)


def typical2(d):                    # typical fresh points (rho_0 > eps/1.2) at |e| = 2 sigma
    return [r for r in E3[d] if r['rho0_over_eps'] > 1 / 1.2 and abs(r['e']) == 2]


def weight2(d):                     # |W_n'| / kappa_n at |e| = 2 sigma
    return [abs(r['c0']) / kap(d, r['n']) for r in E3[d] if abs(r['e']) == 2]


def pairs_resp(d):                  # r -> (response / r, overshoot) of Table SM3
    g = collections.defaultdict(list)
    for r in E2[d]:
        g[r['r']].append(r)
    return {r: (np.mean([x['lin_resp_over_halfDelta'] for x in g[r]]) / r,
                np.mean([x['overshoot_unit'] for x in g[r]])) for r in sorted(g)}


def jcurve(d, n, key='Jp'):         # r -> seed mean of key
    g = collections.defaultdict(list)
    for r in E4[d]:
        if r['n'] == n:
            g[r['r']].append(r[key])
    return {r: float(np.mean(v)) for r, v in sorted(g.items())}


def crossing(rs, J, level):         # as in make_new.py
    for k in range(1, len(rs)):
        if J[k - 1] < level <= J[k]:
            t = (level - J[k - 1]) / (J[k] - J[k - 1])
            return math.exp(math.log(rs[k - 1]) + t * (math.log(rs[k]) - math.log(rs[k - 1])))
    return None


def rc_values(d):
    out = {}
    for n in sorted({r['n'] for r in E4[d]}):
        J = jcurve(d, n)
        v = crossing(list(J), list(J.values()), 1.5)
        if v is not None:
            out[n] = v
    return out


def path(fresh, sign):              # exp6: (e, |c0|/kappa) along one path, from e = 0
    P = sorted([r for r in E6 if r['fresh'] == fresh and r['sign'] == sign], key=lambda r: r['e'])
    k = P[0]['kappa']
    return P, np.r_[0.0, [r['e'] for r in P]], np.r_[0.0, [abs(r['c0']) / k for r in P]]


def longest_slow(e, c, rate=0.5):   # longest interval on which |W_n'| grows by less than rate*kappa_n per sigma
    best = 0.0
    for i in range(len(e)):
        for j in range(i + 1, len(e)):
            if (c[j] - c[i]) / (e[j] - e[i]) < rate:
                best = max(best, e[j] - e[i])
    return best


PATHS = [(f, s) for f in sorted({r['fresh'] for r in E6}) for s in (1, -1)]


def med8(d, key):                   # n -> median over samples (Table SM5)
    return {n: float(np.median([r[key] for r in R])) for n, R in by_n(E8[d]).items()}


def sol_X(d, n):
    import glob
    return [np.load(f)['X'] for f in sorted(glob.glob(os.path.join(RES, 'sol', f'd{d}_n{n}_s*.npz')))]


def close_pairs(X, t):
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    return int((D[np.triu_indices(len(X), 1)] <= t).sum())


def macro(name):
    s = open(os.path.join(OUT, 'numerics_new_auto.tex'), encoding='utf-8').read()
    return re.search(r'\\newcommand\{\\' + name + r'\}\{([^}]*)\}', s).group(1)


# ------------------------------------------------------------------ main paper, Section 6
M6 = 'main Sec. 6'


@claim(M6, 'd=2: certified lower bound agrees with the primal value to seven digits in all runs')
def _():
    gaps = [abs(r['V'] - r['lower']) / r['V'] for r in E1[2] + E4[2]]
    gaps += [abs(r['W'] - r['lower']) / r['W'] for r in E3[2]]
    return max(gaps) < 1e-7, f'max relative gap {max(gaps):.2e} over {len(gaps)} solves'


@claim(M6, 'V_n/n^beta_d stays of order one for n between 50 and 800')
def _():
    ok, txt = True, []
    for d in (2, 3):
        v = mean_by_n(E1[d], lambda r: r['V'] / r['n'] ** beta(d))
        ok &= sorted(v) == [50, 100, 200, 400, 800] and 2 <= min(v.values()) and max(v.values()) <= 5
        txt.append(f'd={d}: n={min(v)}..{max(v)}, mean V_n/n^beta in [{min(v.values()):.2f}, {max(v.values()):.2f}]')
    return ok, '; '.join(txt)


def l1_band():
    vals = [m for d in (2, 3) for m in mean_by_n(E1[d], lambda r: r['Lin']['1']).values()]
    return 0.75 <= min(vals) and max(vals) <= 1.1, f'mean inner L1 risk in [{min(vals):.2f}, {max(vals):.2f}]'


claim(M6, 'the L1 risk stays between 0.75 sigma and 1.1 sigma in both dimensions')(l1_band)


def j_at_1():
    v = [jcurve(d, n)[1] for d in (2, 3) for n in sorted({r['n'] for r in E4[d]}) if 1 in jcurve(d, n)]
    return all(0.5 <= x <= 1.0 for x in v), 'J\' at r=1: ' + ', '.join(f2(x) for x in v)


claim(M6, 'the pair price J\' rises from between 0.5 and 1 at r=1')(j_at_1)


@claim(M6, 'd=3: fitted exponent of r_c is 0.51 +- 0.14')
def _():
    g, s = macro('gammahatB'), macro('gammaerrB')
    return (g, s) == ('0.51', '0.14'), f'{g} +- {s} (outputs/numerics_new_auto.tex)'


def k_medians(lo, hi, dims=(2, 3)):
    v = {(d, n): float(np.median([kcurv(r) for r in R])) for d in dims for n, R in by_n(typical2(d)).items()}
    ok = all(lo <= float(f1(x)) <= hi for x in v.values())
    return ok, ', '.join(f'd={d} n={n}: {x:.2f}' for (d, n), x in v.items())


claim(M6, 'curvature at distance 2 sigma: median between about 0.6 and 1.1 at typical fresh points')(
    lambda: k_medians(0.6, 1.1))


def w_min():
    m = min(weight2(2) + weight2(3))
    return m >= 1.44, f'min |W_n\'|/(kappa_n sigma) at |e|=2 sigma: {m:.4f}'


def cs_half():
    m = min(weight2(2) + weight2(3))
    return m >= 1.0, f'min |W_n\'(2 sigma)|/(kappa_n sigma) = {m:.3f} >= c_S * 2 = 1'


claim(M6, 'the dual weight at that distance is at least 1.44 kappa_n sigma in every computed case')(w_min)
claim(M6, '(S) holds with c_S = 1/2 at every computed fresh point')(cs_half)

# ------------------------------------------------------------------ supplement, Section SM9 (scaling, risk, mechanism)
S9 = 'suppl. Sec. SM9'


@claim(S9, 'd=2: fitted exponent above beta_2 = 1.25 and close to 1.35, the effective exponent of n^{5/4} sqrt(log n)')
def _():
    v = mean_by_n(E1[2], lambda r: r['V'])
    s = loglog_slope(list(v), list(v.values()))
    eff = loglog_slope(list(v), [n ** 1.25 * math.sqrt(math.log(n)) for n in v])
    return s > 1.25 and f2(eff) == '1.35' and abs(s - eff) < 0.02, f'slope {s:.3f}, effective exponent {eff:.3f}'


@claim(S9, 'd=2: two samples at n = 800')
def _():
    k = len(by_n(E1[2])[800])
    return k == 2, f'{k} samples'


@claim(S9, 'd=3: fitted exponent slightly above beta_3 = 1')
def _():
    v = mean_by_n(E1[3], lambda r: r['V'])
    s = loglog_slope(list(v), list(v.values()))
    return 1.0 < s < 1.15, f'slope {s:.3f}'


@claim(S9, 'd=3: V_n/n increases by about 3.5% from n = 400 to n = 800')
def _():
    v = mean_by_n(E1[3], lambda r: r['V'] / r['n'])
    x = 100 * (v[800] / v[400] - 1)
    return f1(x) == '3.5', f'{x:.2f}%'


@claim(S9, 'd=3, n=400: about a third of the sample lies within distance eps of the sphere')
def _():
    eps = 400 ** (-1 / 3)
    fr = [float(np.mean(np.linalg.norm(X, axis=1) > 1 - eps)) for X in sol_X(3, 400)]
    return 0.30 <= np.mean(fr) <= 0.37, f'fraction {np.mean(fr):.3f} (mean over {len(fr)} samples)'


claim(S9, 'the L1 risk on the inner ball stays between 0.75 sigma and 1.1 sigma')(l1_band)


@claim(S9, 'n >= 100: per-sample E_6 (inner) ranges from about 10 to 2300 in the plane (tolerance: 10 in [9.5, 12.5], 2300 in [2250, 2350])')
def _():
    v = [r['Lin']['6'] for r in E1[2] if r['n'] >= 100]
    return 9.5 <= min(v) <= 12.5 and 2250 <= max(v) <= 2350, f'{min(v):.2f} to {max(v):.1f}'


@claim(S9, 'n >= 100: per-sample E_6 (inner) ranges from about 3 to 65 in d = 3')
def _():
    v = [r['Lin']['6'] for r in E1[3] if r['n'] >= 100]
    return f0(min(v)) == '3' and f0(max(v)) == '65', f'{min(v):.2f} to {max(v):.1f}'


@claim(S9, 'd=2: means of E_4, E_6 and of the tail fraction are largest at the largest sample size')
def _():
    am = [max(m, key=m.get) for m in (mean_by_n(E1[2], lambda r: r['Lin']['4']),
                                      mean_by_n(E1[2], lambda r: r['Lin']['6']),
                                      mean_by_n(E1[2], lambda r: r['tailin']['6']))]
    return am == [800, 800, 800], f'argmax n: {am}'


@claim(S9, 'd=3: for n >= 100 they increase only slowly; the mean of E_6 grows from 21 to 28')
def _():
    m = {n: v for n, v in mean_by_n(E1[3], lambda r: r['Lin']['6']).items() if n >= 100}
    vals = list(m.values())
    ok = f0(m[100]) == '21' and f0(m[800]) == '28' and all(a <= b for a, b in zip(vals, vals[1:]))
    return ok, 'mean E_6: ' + ', '.join(f'{n}: {v:.2f}' for n, v in m.items())


@claim(S9, 'd=3, n >= 100: no point of the inner evaluation grid has |f| > 6')
def _():
    v = [r['tailin']['6'] for r in E1[3] if r['n'] >= 100]
    return max(v) == 0, f'max tail fraction {max(v)} over {len(v)} samples'


def pair_counts(t_of_n):
    return [close_pairs(X, t_of_n(n)) for n in (50, 100, 200, 400, 800) for X in sol_X(3, n)]


@claim(S9, 'd=3, n <= 800: each sample has at most ten pairs of ratio at least 4')
def _():
    c = pair_counts(lambda n: n ** (-1 / 3) / 4)
    return max(c) <= 10, f'max {max(c)} over {len(c)} samples'


@claim(S9, 'd=3, n <= 800: each sample has at most two pairs of ratio at least r_sat')
def _():
    c = pair_counts(lambda n: n ** (-1 / 3) / rsat(3, n))
    return max(c) <= 2, f'max {max(c)} over {len(c)} samples'


@claim(S9, 'd=2: response/r stays between 0.87 and 1.08 for 2 <= r <= 64')
def _():
    v = [a for r, (a, _) in pairs_resp(2).items() if 2 <= r <= 64]
    return min(v) >= 0.87 and max(v) <= 1.08, f'{min(v):.4f} to {max(v):.4f}'


@claim(S9, 'd=3: for r >= 8 response/r lies between 0.37 and 0.49')
def _():
    v = [a for r, (a, _) in pairs_resp(3).items() if r >= 8]
    return min(v) >= 0.37 and max(v) <= 0.49, f'{min(v):.4f} to {max(v):.4f}'


@claim(S9, 'd=2: the overshoot grows by a factor of about 2.4 between r = 1 and r = 64')
def _():
    o = pairs_resp(2)
    x = o[64][1] / o[1][1]
    return f1(x) == '2.4', f'{x:.3f}'


@claim(S9, 'd=3: the overshoot levels off from r = 8 (tolerance: max/min over r >= 8 at most 1.1), r_sat = 5.8')
def _():
    v = [b for r, (_, b) in pairs_resp(3).items() if r >= 8]
    x = max(v) / min(v)
    return x <= 1.1 and f1(rsat(3, 200)) == '5.8', f'max/min {x:.3f}, r_sat {rsat(3, 200):.3f}'


# ------------------------------------------------------------------ supplement, Section SM9.1 (exact minimality)
S91 = 'suppl. Sec. SM9.1'


@claim(S91, 'all stiffness cases measure D from the enlarged problem with the value fhat(x_0) (field W0)')
def _():
    k = [sum('W0' in r for r in E3[d]) for d in (2, 3)]
    return k == [len(E3[2]), len(E3[3])], f'{k[0]} of {len(E3[2])} cases (d=2), {k[1]} of {len(E3[3])} cases (d=3)'


@claim(S91, 'the enlarged baseline agrees with V_n to ten digits in the plane, and to 7.7e-5 V_n in d = 3')
def _():
    x = {d: max(abs(r['W0'] - r['Vn']) / r['Vn'] for r in E3[d]) for d in (2, 3)}
    return x[2] <= 1e-10 and x[3] <= 7.7e-5, f'd=2: {x[2]:.2e}, d=3: {x[3]:.3e}'


claim(S91, 'typical fresh points: median of k at |e| = 2 sigma between about 0.6 and 1.1 in the plane')(
    lambda: k_medians(0.6, 1.1, (2,)))
claim(S91, 'typical fresh points: median of k at |e| = 2 sigma between about 0.9 and 1.1 in d = 3')(
    lambda: k_medians(0.9, 1.1, (3,)))


@claim(S91, 'the values at n = 400, namely 0.79 and 0.93, rest on three and two typical cases')
def _():
    a = [kcurv(r) for r in typical2(2) if r['n'] == 400]
    b = [kcurv(r) for r in typical2(3) if r['n'] == 400]
    ok = (f2(np.median(a)), len(a), f2(np.median(b)), len(b)) == ('0.79', 3, '0.93', 2)
    return ok, f'd=2: {np.median(a):.3f} ({len(a)} cases); d=3: {np.median(b):.3f} ({len(b)} cases)'


@claim(S91, 'the smallest values are 0.28 and 0.53')
def _():
    a, b = min(kcurv(r) for r in typical2(2)), min(kcurv(r) for r in typical2(3))
    return (f2(a), f2(b)) == ('0.28', '0.53'), f'{a:.3f}, {b:.3f}'


def qvals(R):
    return [r['D'] / (r['c0'] * r['e']) for r in R]


@claim(S91, 'shape ratio q: medians between 0.46 and 0.58')
def _():
    m = [float(np.median(qvals(R))) for d in (2, 3) for R in by_n(E3[d]).values()]
    return min(m) >= 0.46 and max(m) <= 0.58, f'{min(m):.4f} to {max(m):.4f}'


@claim(S91, 'shape ratio q: minimum 0.26')
def _():
    m = min(qvals(E3[2]) + qvals(E3[3]))
    return f2(m) == '0.26', f'{m:.3f}'


claim(S91, '|W_n\'| at distance 2 sigma is at least 1.44 kappa_n sigma in every case')(w_min)


@claim(S91, 'its median is 10 kappa_n sigma in the plane and 5.9 kappa_n sigma in d = 3')
def _():
    a, b = np.median(weight2(2)), np.median(weight2(3))
    return (f0(a), f1(b)) == ('10', '5.9'), f'{a:.2f}, {b:.2f}'


claim(S91, '(S) holds with c_S = 1/2 at every computed fresh point')(cs_half)


def t_zero():
    v = {(r['Tplus'], r['Tminus']) for r in E6}
    return v == {(0.0, 0.0)}, f'(T+, T-) values: {sorted(v)}'


claim(S91, 'path: in all six cases T_+ = T_- = 0')(t_zero)


@claim(S91, 'path: about a quarter of the atoms are sliding atoms (tolerance [0.2, 0.3])')
def _():
    v = [r['nsmooth'] / r['natoms'] for r in E7]
    return all(0.2 <= x <= 0.3 for x in v), ', '.join(f'{r["nsmooth"]}/{r["natoms"]}' for r in E7)


@claim(S91, 'path: curvature exactly 1 at the sliding atoms')
def _():
    v = [abs(r['H_median'] - 1) for r in E7]
    return max(v) < 1e-9, f'max |H - 1| = {max(v):.1e}'


@claim(S91, 'path: between consecutive steps about 40% of the atoms change (tolerance [0.35, 0.45])')
def _():
    ch = [r['changes'] for r in E6 if r['changes'] is not None]
    x = np.mean(ch) / np.mean([r['atoms'] for r in E6])
    return 0.35 <= x <= 0.45, f'{x:.3f}'


def at_sigma():
    return [c[np.argmin(abs(e - 1.0))] for e, c in (path(f, s)[1:] for f, s in PATHS)]


def avg_slope():
    return [c[-1] / e[-1] for e, c in (path(f, s)[1:] for f, s in PATHS)]


@claim(S91, 'path: at distance sigma, |W_n\'| lies between about 1.4 kappa_n sigma and 26 kappa_n sigma')
def _():
    v = at_sigma()
    return (f1(min(v)), f0(max(v))) == ('1.4', '26'), f'{min(v):.2f} to {max(v):.2f}'


@claim(S91, 'path: average slope of |W_n\'| over [0, 3 sigma] between 1.0 kappa_n and 12 kappa_n')
def _():
    v = avg_slope()
    return min(v) >= 1.0 and max(v) <= 12, f'{min(v):.3f} to {max(v):.3f}'


@claim(S91, 'path: largest values at the fresh point closest to a sample point (rho_0 = 0.32 eps), (eps/rho_0)^2 about 10')
def _():
    v = avg_slope()
    f_max = PATHS[int(np.argmax(v))][0]
    rho = {f: next(r['rho0_over_eps'] for r in E6 if r['fresh'] == f) for f, _ in PATHS}
    f_close = min(rho, key=rho.get)
    ok = f_max == f_close and f2(rho[f_close]) == '0.32' and f0(rho[f_close] ** -2) == '10'
    return ok, f'argmax at fresh point {f_max}, rho_0/eps = {rho[f_close]:.3f}, (eps/rho_0)^2 = {rho[f_close] ** -2:.2f}'


@claim(S91, 'path: on four of six paths no stretch with growth below kappa_n/2 is longer than 0.3 sigma; on the others 0.8 sigma and 1.2 sigma')
def _():
    L = sorted(longest_slow(*path(f, s)[1:]) for f, s in PATHS)
    ok = all(x <= 0.3 + 1e-9 for x in L[:4]) and (f1(L[4]), f1(L[5])) == ('0.8', '1.2')
    return ok, 'longest slow stretches: ' + ', '.join(f'{x:.2f}' for x in L)


@claim(S91, 'path: on those two paths |W_n\'| exceeds 1.3 kappa_n sigma beyond distance sigma')
def _():
    L = {(f, s): longest_slow(*path(f, s)[1:]) for f, s in PATHS}
    two = sorted(L, key=L.get)[4:]
    m = min(min(c[e >= 1 - 1e-9]) for e, c in (path(f, s)[1:] for f, s in two))
    return m > 1.3, f'min over e >= sigma: {m:.3f}'


claim(S91, 'pair price: rises from between 0.5 and 1 at r = 1')(j_at_1)


@claim(S91, 'pair price comes within 5% of 2 at a ratio between about 5 r_sat and 10 r_sat, n <= 200 (tolerance [4.5, 10.5])')
def _():
    v = []
    for d in (2, 3):
        for n in (100, 200):
            J = jcurve(d, n)
            v.append(next(r for r, j in J.items() if j >= 1.9) / rsat(d, n))
    return all(4.5 <= x <= 10.5 for x in v), 'first r/r_sat with J\' >= 1.9: ' + ', '.join(f'{x:.2f}' for x in v)


@claim(S91, 'tilt about 1 at r = 1 (tolerance [0.85, 1.05])')
def _():
    v = [jcurve(d, n, 'tilt')[1] for d in (2, 3) for n in sorted({r['n'] for r in E4[d]}) if 1 in jcurve(d, n)]
    return all(0.85 <= x <= 1.05 for x in v), ', '.join(f2(x) for x in v)


@claim(S91, 'tilt between about 2/r and 3.4/r at r = 128 (tolerance: r T in [1.95, 3.45], largest rounds to 3.4)')
def _():
    v = [128 * jcurve(d, n, 'tilt')[128] for d in (2, 3) for n in (100, 200)]
    return all(1.95 <= x <= 3.45 for x in v) and f1(max(v)) == '3.4', 'r T: ' + ', '.join(f'{x:.2f}' for x in v)


@claim(S91, 'd=3: r_c = 7.4, 9.4 and 15.0 for n = 100, 200 and 400')
def _():
    rc = rc_values(3)
    return [f1(rc[n]) for n in (100, 200, 400)] == ['7.4', '9.4', '15.0'], ', '.join(f'{rc[n]:.3f}' for n in rc)


@claim(S91, 'd=3: r_c/r_sat = 1.60, 1.61 and 2.03')
def _():
    rc = rc_values(3)
    v = [rc[n] / rsat(3, n) for n in (100, 200, 400)]
    return [f2(x) for x in v] == ['1.60', '1.61', '2.03'], ', '.join(f'{x:.4f}' for x in v)


@claim(S91, 'd=2: r_c = 8.4, 7.4, 15.2 and 7.8 for n = 100, 200, 400 and 800')
def _():
    rc = rc_values(2)
    return [f1(rc[n]) for n in (100, 200, 400, 800)] == ['8.4', '7.4', '15.2', '7.8'], ', '.join(f'{rc[n]:.3f}' for n in rc)


@claim(S91, 'd=2: two samples at n = 400 and one at n = 800')
def _():
    k = [len({r['seed'] for r in E4[2] if r['n'] == n}) for n in (400, 800)]
    return k == [2, 1], f'{k}'


@claim(S91, 'fitted exponents of r_c (bootstrap over samples) match the printed macros')
def _():
    def fit(table):
        return float(np.polyfit([math.log(n) for n in table], [math.log(table[n]) for n in table], 1)[0])
    txt, ok = [], True
    for d, L in ((2, 'A'), (3, 'B')):
        rows, rc = E4[d], rc_values(d)
        rng, G = np.random.default_rng(1), []
        for _ in range(400):
            tb = {}
            for n in rc:
                seeds = sorted({r['seed'] for r in rows if r['n'] == n})
                pick = rng.choice(seeds, len(seeds))
                sub = [r for s in pick for r in rows if r['n'] == n and r['seed'] == s]
                g = collections.defaultdict(list)
                for r in sub:
                    g[r['r']].append(r['Jp'])
                rs = sorted(g)
                v = crossing(rs, [np.mean(g[r]) for r in rs], 1.5)
                if v is not None:
                    tb[n] = v
            if len(tb) == len(rc):
                G.append(fit(tb))
        got = (f2(fit(rc)), f2(float(np.std(G))))
        ok &= got == (macro('gammahat' + L), macro('gammaerr' + L))
        txt.append(f'd={d}: {got[0]} +- {got[1]}')
    return ok, '; '.join(txt)


@claim(S91, 'predicted growth over the range of n is the factor 8^{1/4} = 1.7')
def _():
    return f1(8 ** 0.25) == '1.7', f'{8 ** 0.25:.4f}'


def lam_slopes():
    return {d: loglog_slope(list(med8(d, 'Lam1')), list(med8(d, 'Lam1').values())) for d in (2, 3)}


@claim(S91, 'active basis: mean Lebesgue function grows faster than linearly, like n^1.3 (d=2) and n^1.4 (d=3)')
def _():
    s = lam_slopes()
    return (f1(s[2]), f1(s[3])) == ('1.3', '1.4'), f'slopes {s[2]:.3f}, {s[3]:.3f}'


def eact_no_decrease():
    ok, txt = True, []
    for d in (2, 3):
        m = med8(d, 'e_act')
        ok &= m[max(m)] >= m[min(m)]
        txt.append(f'd={d}: ' + ', '.join(f'{v:.2f}' for v in m.values()))
    return ok, 'median worst-case error ' + '; '.join(txt)


claim(S91, 'active basis: worst-case error on the unit ball of H^{(d+3)/2} does not decrease')(eact_no_decrease)


@claim(S91, 'active basis: random-element error decreases like n^{-1/2} in the plane (tolerance [-0.6, -0.4]), hardly at all in d=3 ([-0.2, 0.05])')
def _():
    s = {d: loglog_slope(list(med8(d, 'typ_act')), list(med8(d, 'typ_act').values())) for d in (2, 3)}
    return -0.6 <= s[2] <= -0.4 and -0.2 <= s[3] <= 0.05, f'slopes {s[2]:.3f}, {s[3]:.3f}'


@claim(S91, 'kernel interpolation: worst-case error like n^{-1} in the plane (tolerance [-1.1, -0.9]) and n^{-0.55} in d=3')
def _():
    s = {d: loglog_slope(list(med8(d, 'e_ker')), list(med8(d, 'e_ker').values())) for d in (2, 3)}
    return -1.1 <= s[2] <= -0.9 and f2(s[3]) == '-0.55', f'slopes {s[2]:.3f}, {s[3]:.3f}'


@claim(S91, 'kernel interpolation: random-element error like n^{-1.2} and n^{-0.9}')
def _():
    s = {d: loglog_slope(list(med8(d, 'typ_ker')), list(med8(d, 'typ_ker').values())) for d in (2, 3)}
    return (f1(s[2]), f1(s[3])) == ('-1.2', '-0.9'), f'slopes {s[2]:.3f}, {s[3]:.3f}'


# ------------------------------------------------------------------ supplement, Section SM8 and main Section 5
S8 = 'suppl. Sec. SM8'


@claim(S8 + '.9', 'sum_k |l_k(x_0)| between about 10 and 100 already at n = 100 (tolerance [9.5, 100])')
def _():
    v = [r['ell_l1'] for r in E6]
    return 9.5 <= min(v) and max(v) <= 100, f'{min(v):.1f} to {max(v):.1f}'


claim(S8 + '.9', 'the kink slopes T_+- are exactly zero')(t_zero)


@claim(S8 + '.9', 'average rate between one and four times kappa_n at the two fresh points not close to a sample point, about twelve times at the third')
def _():
    rho = {f: next(r['rho0_over_eps'] for r in E6 if r['fresh'] == f) for f, _ in PATHS}
    close = min(rho, key=rho.get)
    v = dict(zip(PATHS, avg_slope()))
    far = [x for (f, s), x in v.items() if f != close]
    near = [x for (f, s), x in v.items() if f == close]
    ok = all(0.95 <= x <= 4.05 for x in far) and all(f0(x) == '12' for x in near)
    return ok, 'far: ' + ', '.join(f'{x:.2f}' for x in far) + '; near: ' + ', '.join(f'{x:.2f}' for x in near)


@claim(S8 + '.5', 'Lebesgue function grows faster than linearly; in the plane from between 36 and 120 at n = 100 to about 700 at n = 800 (tolerance [650, 750])')
def _():
    a = [r['Lam1'] for r in E8[2] if r['n'] == 100]
    m800 = med8(2, 'Lam1')[800]
    s = lam_slopes()
    ok = min(a) >= 36 and max(a) <= 120 and 650 <= m800 <= 750 and min(s.values()) > 1
    return ok, f'n=100: {min(a):.1f} to {max(a):.1f}; n=800 median {m800:.1f}; slopes {s[2]:.2f}, {s[3]:.2f}'


@claim(S8 + '.5', 'worst-case error of I_act does not decrease; that of kernel interpolation decreases steadily')
def _():
    ok1, t1 = eact_no_decrease()
    ok2 = all(all(a > b for a, b in zip(list(med8(d, 'e_ker').values()), list(med8(d, 'e_ker').values())[1:])) for d in (2, 3))
    return ok1 and ok2, t1 + '; kernel: ' + '; '.join(', '.join(f'{v:.4f}' for v in med8(d, 'e_ker').values()) for d in (2, 3))


@claim('main Sec. 5', 'the Lebesgue function of the active basis grows faster than linearly; its worst-case error does not decrease')
def _():
    s = lam_slopes()
    ok, t = eact_no_decrease()
    return ok and min(s.values()) > 1, f'slopes {s[2]:.2f}, {s[3]:.2f}; ' + t


# ------------------------------------------------------------------ supplement, Section SM9 (set-up)
@claim(S9, 'iteration stops when the certificate is at most 1 + 1e-7')
def _():
    src = open(os.path.join(HERE, 'cg.py'), encoding='utf-8').read()
    m = max(r['maxviol'] for d in (2, 3) for r in E1[d])
    return 'tol=1e-7' in src and m <= 1 + 1e-7, f'max certificate {m:.10f}; tol=1e-7 in cg.py'


@claim(S9, 'd=3: the check maximises over 3000 directions per anchor')
def _():
    src = open(os.path.join(HERE, 'cg.py'), encoding='utf-8').read()
    return 'ndir=3000' in src, 'ndir=3000 in cg.py'


@claim(S9, 'the minimiser has exactly n - d - 1 neurons')
def _():
    bad = [(d, r['n'], r['seed']) for d in (2, 3) for r in E1[d] if r['atoms'] != r['n'] - d - 1]
    bad += [(d, r['n'], 'fresh') for d in (2, 3) for r in E3[d] if r['atoms'] != r['n'] - d]
    k = sum(len(E1[d]) + len(E3[d]) for d in (2, 3))
    return not bad, f'{k} solves checked, exceptions: {bad}'


@claim(S9, 'risks on a regular grid of spacing 0.2 eps (d=2) and 0.04 (d=3)')
def _():
    sys.path.insert(0, HERE)
    from cg import ball_grid
    ok, txt = True, []
    for d in (2, 3):
        for n in sorted({r['n'] for r in E1[d]}):
            h = 0.2 * n ** (-1 / d) if d == 2 else 0.04
            g = len(ball_grid(h, d))
            ok &= all(r['grid'] == g for r in E1[d] if r['n'] == n)
            txt.append(f'{d}/{n}:{g}')
    return ok, 'grid sizes ' + ' '.join(txt)


@claim(S9, 'planted pair: n - 2 background points outside B(0, 0.6 eps); response at 6000 points of B(0, eps)')
def _():
    src = open(os.path.join(HERE, 'exp2_pairs.py'), encoding='utf-8').read()
    ok = 'sample_ball(n - 2, d, rng)' in src and '(0.6 * eps) ** 2' in src and '(6000, d)' in src
    return ok, 'constants in exp2_pairs.py'


# ------------------------------------------------------------------ run
npass = nfail = ninfo = 0
for place, text, fn in CLAIMS:
    try:
        ok, shown = fn()
    except Exception as exc:                     # a missing file or field is a failure, not a crash
        ok, shown = False, f'error: {exc!r}'
    if ok is None:                               # a statement about the published runs only (see README)
        ninfo += 1
        print(f'INFO  [{place}] {text}  ->  {shown}')
        continue
    npass += bool(ok)
    nfail += not ok
    print(f'{"PASS" if ok else "FAIL"}  [{place}] {text}  ->  {shown}')

for f in ('numerics_tables_auto.tex', 'numerics_new_auto.tex'):
    a, b = os.path.join(OUT, f), os.path.join(PUB, f)
    ok = os.path.exists(a) and open(a, 'rb').read() == open(b, 'rb').read()
    npass += ok
    nfail += not ok
    print(f'{"PASS" if ok else "FAIL"}  [tables] outputs/{f} is identical to the published table file')

same = [f for f in ('fig_phase.pdf', 'fig_scaling.pdf', 'fig_pair.pdf', 'fig_jprice.pdf')
        if os.path.exists(os.path.join(OUT, f))
        and open(os.path.join(OUT, f), 'rb').read() == open(os.path.join(PUB, f), 'rb').read()]
print(f'INFO  [figures] {len(same)} of 4 figure files are byte-identical to the published ones: {same}')
print(f'{npass + nfail} claims checked: {npass} pass, {nfail} fail.' + (f' ({ninfo} on INFO lines)' if ninfo else ''))
sys.exit(1 if nfail else 0)
