"""Builds outputs/numerics_tables_auto.tex (Tables SM1 to SM3) and outputs/fig_scaling.pdf (Figure 2)
from the raw outputs in results/."""
import json, os, math
import numpy as np
from collections import defaultdict
import matplotlib
import matplotlib.ticker
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get('RESULTS_DIR') or os.path.join(HERE, '..', 'results')
PAPER = os.environ.get('FIG_OUT') or os.path.join(HERE, '..', 'outputs')
# the scaling figure is drawn at the SIAM text width, so the fonts print at their nominal size
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'xtick.labelsize': 7,
                     'ytick.labelsize': 7, 'legend.fontsize': 7,
                     # SIAM: lines must be one point or thicker
                     'lines.linewidth': 1.3, 'axes.linewidth': 1.0, 'patch.linewidth': 1.0,
                     'xtick.major.width': 1.0, 'ytick.major.width': 1.0,
                     'xtick.minor.width': 1.0, 'ytick.minor.width': 1.0})


def load(name):
    p = os.path.join(DATA, name)
    return json.load(open(p)) if os.path.exists(p) else []


def by_n(rows):
    g = defaultdict(list)
    for r in rows:
        g[r['n']].append(r)
    return dict(sorted(g.items()))


def mean_se(v):
    v = np.asarray(v, float)
    return v.mean(), (v.std(ddof=1) / math.sqrt(len(v)) if len(v) > 1 else float('nan'))


def fit_slope(ns, vs):
    x, y = np.log(ns), np.log(vs)
    return float(np.polyfit(x, y, 1)[0])


out = []
PCOL = {1: 'C2', 2: 'C4', 4: 'C3'}   # right panel: one colour and marker per p
PMK = {1: 'o', 2: 's', 4: '^'}
fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.7))
for d, fname in [(2, 'out1_d2.json'), (3, 'out1_d3.json')]:
    G = by_n(load(fname))
    if not G:
        continue
    beta = (d + 3) / (2 * d)
    ns = np.array(list(G.keys()), float)
    Vm = np.array([np.mean([r['V'] for r in G[n]]) for n in G])
    slope = fit_slope(ns, Vm)
    cap = ('certified minimum (exact pricing)' if d == 2 else 'heuristic pricing')
    out.append(r'\begin{table}[t]\centering\small')
    out.append(r'\caption{$d=%d$, pure noise ($f^*=0$, $\sigma=1$), %s. Means over seeds (standard errors in '
               r'parentheses). $\Ep_p^{\circ}$: risk averaged over the inner ball of radius $0.8$; $\P^\circ_{>6}$: fraction of the inner ball where $|\hat f|>6$; $\Ep_p$: risk over the whole ball. '
               r'Least-squares slope of $\log V_n$ against $\log n$: $%.3f$ (prediction $\beta_%d=%.3f$%s).}'
               % (d, cap, slope, d, beta, r', plus $\sqrt{\log n}$' if d == 2 else ''))
    out.append(r'\label{tab:d%d}' % d)
    out.append(r'\begin{tabular}{@{}rr rr rrrrr r rr@{}}\toprule')
    out.append(r'$n$ & seeds & $V_n/n^{\beta_d}$ & atoms & $\Ep_1^\circ$ & $\Ep_2^\circ$ & $\Ep_3^\circ$ & $\Ep_4^\circ$ & $\Ep_6^\circ$ & $10^3\P^\circ_{>6}$ & $\Ep_1$ & $\Ep_2$\\\midrule')
    for n, R in G.items():
        f = lambda key, p: mean_se([r[key][str(p)] for r in R])
        vn = mean_se([r['V'] / n ** beta for r in R])
        cells = [str(n), str(len(R)), '%.2f (%.2f)' % vn, '%.0f' % np.mean([r['atoms'] for r in R])]
        for p in (1, 2, 3, 4, 6):
            m, s = f('Lin', p)
            cells.append(('%.2f' % m) if m < 100 else ('%.0f' % m))
        cells.append('%.2f' % (1e3 * np.mean([r['tailin']['6'] for r in R])))
        for p in (1, 2):
            m, s = f('L', p)
            cells.append('%.2f' % m)
        out.append(' & '.join(cells) + r'\\')
    out.append(r'\bottomrule\end{tabular}\end{table}')
    ax = axes[0]
    ax.loglog(ns, Vm, 'o-', label=r'$d=%d$' % d)
    ax.loglog(ns, Vm[0] * (ns / ns[0]) ** beta, '--', lw=1.1, color='gray')
    ax = axes[1]
    for p in (1, 2, 4):  # colour and marker encode p, the line style encodes d
        E = [np.mean([r['Lin'][str(p)] for r in G[n]]) for n in G]
        ax.loglog(ns, E, marker=PMK[p], color=PCOL[p], ls='-' if d == 2 else ':')
for ax in axes:
    ticks = sorted({n for d_, f_ in [(2, 'out1_d2.json'), (3, 'out1_d3.json')] for n in by_n(load(f_))})
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xticks(ticks); ax.set_xticklabels([str(t) for t in ticks])
axes[0].set_xlabel('$n$'); axes[0].set_ylabel('$V_n$'); axes[0].set_title(r'price $V_n$ (dashed: $n^{\beta_d}$)')
axes[0].legend(frameon=False)
axes[1].set_xlabel('$n$'); axes[1].set_ylabel(r'inner risk $\mathcal{E}_p^\circ$'); axes[1].set_title('risk of the minimiser')
handles = [matplotlib.lines.Line2D([], [], color=PCOL[p], marker=PMK[p], label='$p=%d$' % p)
           for p in (1, 2, 4)]
handles += [matplotlib.lines.Line2D([], [], color='0.3', ls=s, label='$d=%d$' % d)
            for d, s in ((2, '-'), (3, ':'))]
axes[1].set_ylim(top=70)   # headroom, so that the legend does not cover the curves
axes[1].legend(handles=handles, frameon=False, fontsize=6.5, ncol=2, loc='upper left')
fig.tight_layout()
fig.savefig(os.path.join(PAPER, 'fig_scaling.pdf'), metadata={'CreationDate': None})

blocks = []
for d, fname in [(2, 'out2_d2.json'), (3, 'out2_d3.json')]:
    P = load(fname)
    if not P:
        continue
    g = defaultdict(list)
    for r in P:
        g[r['r']].append(r)
    blocks.append((d, P[0]['n'], dict(sorted(g.items()))))
if blocks:
    rs = sorted({r for _, _, g in blocks for r in g})
    out.append(r'\begin{table}[t]\centering\small')
    desc = '; '.join(r'$d=%d$: $n=%d$, %d background samples, $r_{\mathrm{sat}}=n^{(d-1)/(2d)}\approx%.1f$'
                     % (d, n, min(len(v) for v in g.values()), n ** ((d - 1) / (2 * d))) for d, n, g in blocks)
    out.append(r'\caption{Planted pair at the centre (%s). Ratio $r=\eps/\delta$. Linear response: '
               r'$\max_{B(0,\eps)}|\hat f_+-\hat f_-|/\Delta$ for labels $\bar y\pm\Delta/2$ with $\Delta=1/r$. '
               r'Overshoot: $\max_{B(0,\eps)}|\hat f|$ for labels $\pm1$. Exact minimisers in $d=2$, heuristic '
               r'pricing in $d=3$.}' % desc)
    out.append(r'\label{tab:pairs}')
    out.append(r'\begin{tabular}{@{}ll' + 'r' * len(rs) + r'@{}}\toprule')
    out.append(r' & $r$ & ' + ' & '.join(str(r) for r in rs) + r'\\\midrule')
    for d, n, g in blocks:
        lr = lambda r: ('%.2f' % (np.mean([x['lin_resp_over_halfDelta'] for x in g[r]]) / r)) if r in g else '--'
        ov = lambda r: ('%.2f' % np.mean([x['overshoot_unit'] for x in g[r]])) if r in g else '--'
        out.append(r'$d=%d$ & linear response$/r$ & ' % d + ' & '.join(lr(r) for r in rs) + r'\\')
        out.append(r' & overshoot, labels $\pm1$ & ' + ' & '.join(ov(r) for r in rs) + r'\\')
    out.append(r'\bottomrule\end{tabular}\end{table}')

open(os.path.join(PAPER, 'numerics_tables_auto.tex'), 'w').write('\n'.join(out) + '\n')
print('\n'.join(out))
