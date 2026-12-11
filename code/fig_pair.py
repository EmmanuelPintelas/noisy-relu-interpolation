"""Figure: exact minimiser (d=2) around a planted pair with labels +-1, for two ratios r.
Writes outputs/fig_pair.pdf (Figure SM1)."""
import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cg import sample_ball, min_norm_interpolant, evaluate

PAPER = os.environ.get('FIG_OUT') or os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'outputs')
# drawn at its printed size (0.92 of the SIAM text width), so the fonts print at their nominal size
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7,
                     'ytick.labelsize': 7,
                     # SIAM: lines must be one point or thicker
                     'axes.linewidth': 1.0, 'xtick.major.width': 1.0, 'ytick.major.width': 1.0,
                     'xtick.minor.width': 1.0, 'ytick.minor.width': 1.0})
n = 200; eps = n ** -0.5
rng = np.random.default_rng(2024)
X0 = sample_ball(n - 2, 2, rng)
while True:
    bad = (X0 ** 2).sum(1) < (0.6 * eps) ** 2
    if not bad.any():
        break
    X0[bad] = sample_ball(int(bad.sum()), 2, rng)
y0 = rng.standard_normal(n - 2)
L = 3 * eps
g = np.linspace(-L, L, 241)
GX, GY = np.meshgrid(g, g)
G = np.c_[GX.ravel(), GY.ravel()]
fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.55))
for ax, r in zip(axes, [4, 64]):
    d = eps / r
    X = np.vstack([X0, [[d / 2, 0], [-d / 2, 0]]])
    sol = min_norm_interpolant(X, np.r_[y0, 1.0, -1.0])
    F = evaluate(sol, X, G).reshape(GX.shape)
    vmax = np.abs(F).max()
    im = ax.imshow(F, extent=[-3, 3, -3, 3], origin='lower', cmap='RdBu_r', vmin=-vmax, vmax=vmax)
    near = (np.abs(X0) < L).all(1)
    ax.plot(X0[near, 0] / eps, X0[near, 1] / eps, 'k.', ms=2.5)
    ax.plot([0.5 / r, -0.5 / r], [0, 0], 'o', mfc='white', mec='k', ms=4, mew=1.0)
    ax.set_title(r'$r=%d$: $\max|\hat f|=%.2f$' % (r, vmax))
    ax.set_xlabel(r'$x_1/\varepsilon$'); ax.set_ylabel(r'$x_2/\varepsilon$')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig.tight_layout()
fig.savefig(os.path.join(PAPER, 'fig_pair.pdf'), metadata={'CreationDate': None})
print('ok')
