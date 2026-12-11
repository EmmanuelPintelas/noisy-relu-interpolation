"""Builds outputs/numerics_new_auto.tex (Tables SM4 and SM5 and the crossover exponents) and
outputs/fig_jprice.pdf (Figure SM2) from the raw outputs in results/."""
import json, math, os, collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

H = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get('RESULTS_DIR') or os.path.join(H, '..', 'results')
P = os.environ.get('FIG_OUT') or os.path.join(H, '..', 'outputs')
# the pair-price figure is drawn at the SIAM text width, so the fonts print at their nominal size
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7,
                     'ytick.labelsize': 7, 'legend.fontsize': 6.5,
                     # SIAM: lines must be one point or thicker
                     'lines.linewidth': 1.2, 'axes.linewidth': 1.0, 'patch.linewidth': 1.0,
                     'xtick.major.width': 1.0, 'ytick.major.width': 1.0,
                     'xtick.minor.width': 1.0, 'ytick.minor.width': 1.0})
load = lambda f: json.load(open(os.path.join(DATA, f))) if os.path.exists(os.path.join(DATA, f)) else []
lam = lambda d, n: math.sqrt(math.log(n)) if d == 2 else 1.0
beta = lambda d: (d + 3) / (2 * d)
rsat = lambda d, n: n ** ((d - 1) / (2 * d))


def crossing(rs, J, level):
    """ratio at which the (r-sorted) curve J(r) first reaches `level` (log-linear interpolation)."""
    for k in range(1, len(rs)):
        if J[k - 1] < level <= J[k]:
            t = (level - J[k - 1]) / (J[k] - J[k - 1])
            return math.exp(math.log(rs[k - 1]) + t * (math.log(rs[k]) - math.log(rs[k - 1])))
    return None


def crossover_fit(rows, level=1.5, B=400):
    """r_c(n): ratio at which the seed-averaged pair price reaches `level`; fitted exponent
    gamma of r_c ~ n^gamma, with a bootstrap over seeds within each n."""
    ns = sorted({r['n'] for r in rows})
    def rc_of(sub):
        agg = collections.defaultdict(list)
        for r in sub:
            agg[r['r']].append(r['Jp'])
        rs = sorted(agg)
        return crossing(rs, [np.mean(agg[r]) for r in rs], level)
    def fit(table):
        x = [math.log(n) for n in table]; y = [math.log(table[n]) for n in table]
        return float(np.polyfit(x, y, 1)[0]) if len(x) >= 2 else None
    rc = {}
    for n in ns:
        v = rc_of([r for r in rows if r['n'] == n])
        if v is not None:
            rc[n] = v
    g = fit(rc)
    rng = np.random.default_rng(1); G = []
    for _ in range(B):
        tb = {}
        for n in rc:
            seeds = sorted({r['seed'] for r in rows if r['n'] == n})
            pick = rng.choice(seeds, len(seeds))
            v = rc_of([r for s in pick for r in rows if r['n'] == n and r['seed'] == s])
            if v is not None:
                tb[n] = v
        if len(tb) == len(rc):
            G.append(fit(tb))
    return rc, g, (float(np.std(G)) if G else None)


out = []
# ---------------------------------------------------------------- Table: stiffness (exp3)
out.append(r'\begin{table}[t]\centering\small')
out.append(r'\caption{Stiffness of the fresh-point cost. For fresh points $x_0$ '
           r'uniform in $B(0,0.8)$ and $e=\pm1,\pm2$: $k:=D/(\kappa_ne^2)$ with '
           r'$D=W_n(\hat f(x_0)+e)-V_n$ and $\kappa_n=n^{\beta_d-1}/(\sigma\lambda_d(n))$ as in '
           r'(S); quantiles over all samples, fresh points and $e$. $k/r_0^2$ uses '
           r'$r_0=\max\{1,\eps/\rho(x_0)\}$; $k_{\mathrm{mean}}:=2nD/(V_ne^2)$ compares with the '
           r'mean curvature of \cref{prop:curv}.}\label{tab:stiff}')
out.append(r'\begin{tabular}{@{}rrrrrrrrr@{}}\toprule')
out.append(r'$d$ & $n$ & cases & median $k$ & $10\%$ of $k$ & min $k$ & median '
           r'$k_{\mathrm{mean}}$ & median $q$ & min $q$\\\midrule')
for d in (2, 3):
    rows = load(f'out3_d{d}.json')
    for n in sorted({r['n'] for r in rows}):
        R = [r for r in rows if r['n'] == n]
        k = np.array([r['D'] * lam(d, n) / (n ** (beta(d) - 1) * r['e'] ** 2) for r in R])
        km = np.array([r['k_mean'] for r in R])
        q = np.array([r['D'] / (r['c0'] * r['e']) for r in R])
        out.append(f'{d} & {n} & {len(R)} & {np.median(k):.2f} & {np.quantile(k, .1):.2f} & '
                   f'{k.min():.2f} & {np.median(km):.2f} & {np.median(q):.2f} & {q.min():.2f}\\\\')
out.append(r'\bottomrule\end{tabular}\end{table}')

# ---------------------------------------------------------------- Table: active basis (exp8)
out.append(r'\begin{table}[t]\centering\small')
out.append(r'\caption{The active basis as an interpolation scheme. Medians over '
           r'samples of: the mean Lebesgue function $\Lambda_1=\avg_\B\sum_k|\ell_k|$ of '
           r'$I_{\mathrm{act}}$; the worst-case $L^2(\B)$ error on the unit ball of the native space '
           r'of the Mat\'ern-$\frac32$ kernel ($=H^{(d+3)/2}$), restricted to the span of $3n$ random '
           r'kernel translates, for $I_{\mathrm{act}}$ and for kernel interpolation on the same points; '
           r'and the median error for random elements of that span.}\label{tab:active}')
out.append(r'\begin{tabular}{@{}rrrrrrrr@{}}\toprule')
out.append(r'$d$ & $n$ & samples & $\Lambda_1$ & worst, active & worst, kernel & typical, active & '
           r'typical, kernel\\\midrule')
for d in (2, 3):
    rows = load(f'out8_d{d}.json')
    for n in sorted({r['n'] for r in rows}):
        R = [r for r in rows if r['n'] == n]
        md = lambda k: float(np.median([r[k] for r in R]))
        out.append(f'{d} & {n} & {len(R)} & {md("Lam1"):.0f} & {md("e_act"):.2f} & {md("e_ker"):.3f} & '
                   f'{md("typ_act"):.3f} & {md("typ_ker"):.4f}\\\\')
out.append(r'\bottomrule\end{tabular}\end{table}')

# ---------------------------------------------------------------- crossover exponents (exp4)
gam = {}
for d in (2, 3):
    rows = load(f'out4_d{d}.json')
    if not rows:
        continue
    rc, g, s = crossover_fit(rows)
    gam[d] = (g, s)
    print(f'd={d}: r_c(n) at J\'=1.5:', {n: round(v, 2) for n, v in rc.items()},
          ' r_c/r_sat:', {n: round(v / rsat(d, n), 2) for n, v in rc.items()}, ' gamma =', g, '+-', s)
    if g is not None:
        L = 'AB'[d - 2]
        out.append(f'\\newcommand{{\\gammahat{L}}}{{{g:.2f}}}')
        out.append(f'\\newcommand{{\\gammaerr{L}}}{{{s:.2f}}}')
        out.append(f'\\newcommand{{\\rcrange{L}}}{{{min(v / rsat(d, n) for n, v in rc.items()):.2f}'
                   f'\\text{{--}}{max(v / rsat(d, n) for n, v in rc.items()):.2f}}}')
open(os.path.join(P, 'numerics_new_auto.tex'), 'w').write('\n'.join(out) + '\n')

# ---------------------------------------------------------------- figure: pair price collapse
fig, ax = plt.subplots(1, 3, figsize=(6.3, 2.5))
mk = {100: 'o', 200: 's', 400: '^', 800: 'D'}
col = {100: 'C0', 200: 'C1', 400: 'C2', 800: 'C3'}  # one colour per n in all three panels
for j, d in enumerate((2, 3)):
    rows = load(f'out4_d{d}.json')
    for n in sorted({r['n'] for r in rows}):
        agg = collections.defaultdict(list)
        for r in rows:
            if r['n'] == n:
                agg[r['r']].append(r)
        rs = sorted(agg)
        x = [r / rsat(d, n) for r in rs]
        ax[j].plot(x, [np.mean([q['Jp'] for q in agg[r]]) for r in rs], marker=mk.get(n, 'x'),
                   color=col.get(n), ms=3, lw=1.1, label=f'$n={n}$')
        ax[2].plot(x, [np.mean([q['tilt'] for q in agg[r]]) for r in rs], marker=mk.get(n, 'x'),
                   color=col.get(n), ms=3, lw=1.1, ls='-' if d == 2 else ':')
    ax[j].axhline(2, color='k', lw=1.0, ls='--')
    ax[j].set_xscale('log'); ax[j].set_xlabel(r'$r/r_{\mathrm{sat}}$'); ax[j].set_ylabel(r"pair price $J'$")
    g = gam.get(d, (None, None))[0]
    t = f'$d={d}$' + (f', crossover exponent ${g:.2f}$' if g is not None else '')
    ax[j].set_title(t); ax[j].legend()
ax[2].set_xscale('log'); ax[2].set_yscale('log'); ax[2].set_xlabel(r'$r/r_{\mathrm{sat}}$')
ax[2].set_ylabel('tilt $T$'); ax[2].set_title('tilt of $B(0,\\varepsilon/2)$')
# colours and markers encode n as in the first two panels; the line style encodes d
leg_d = ax[2].legend(handles=[matplotlib.lines.Line2D([], [], color='0.3', lw=1.1, ls='-', label='$d=2$'),
                              matplotlib.lines.Line2D([], [], color='0.3', lw=1.1, ls=':', label='$d=3$')],
                     loc='upper right')
ax[2].add_artist(leg_d)
ax[2].legend(handles=[matplotlib.lines.Line2D([], [], color=col[n], marker=mk[n], ms=3, lw=1.1, label=f'$n={n}$')
                      for n in (100, 200, 400, 800)], loc='lower left')
fig.tight_layout(); fig.savefig(os.path.join(P, 'fig_jprice.pdf'), metadata={'CreationDate': None})
print(open(os.path.join(P, 'numerics_new_auto.tex')).read())
print('gamma fits:', gam)
