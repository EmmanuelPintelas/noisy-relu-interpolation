"""Schematic (d, p) diagram of the main theorem and the conjecture -> outputs/fig_phase.pdf (Figure 1)"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PAPER = os.environ.get('FIG_OUT') or os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'outputs')
# drawn at its printed size (0.8 of the SIAM text width), so the fonts print at their nominal size
plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
                     'legend.fontsize': 8,
                     # SIAM: lines must be one point or thicker
                     'lines.linewidth': 1.3, 'axes.linewidth': 1.0, 'patch.linewidth': 1.0,
                     'xtick.major.width': 1.0, 'ytick.major.width': 1.0,
                     'xtick.minor.width': 1.0, 'ytick.minor.width': 1.0})
ds = np.arange(1, 7)
fig, ax = plt.subplots(figsize=(4.9, 3.9))
pmax = 7.2   # top of the arrows and of the red band
ptop = 8.0   # top of the axes; the label of part (D) sits between pmax and ptop
# worst near-minimiser: catastrophic above 2d/(d+1) (d >= 2, part (E))
d2 = ds[ds >= 2]
ax.plot(d2, 2 * d2 / (d2 + 1), 'v--', color='tab:red', label=r'$2d/(d+1)$: some near-minimiser catastrophic above (E)')
# exact minimisers: conjectured threshold, d=1 known
ax.plot([1], [2], 's', color='black', ms=7, label=r'$d=1$: threshold $2$ for exact minimisers (Joshi et al.)')
ax.plot(d2, d2, 'o:', color='tab:blue', mfc='white', label=r'conjectured threshold $p^*(d)=d$ of exact minimisers')
# proved: d=2 every near-minimiser catastrophic above 2 (part (C))
ax.fill_between([1.85, 2.15], [2, 2], [ptop, ptop], color='tab:red', alpha=0.18, lw=0)
ax.text(2.18, 5.2, 'every near-minimiser\ncatastrophic (C)', fontsize=8, color='tab:red', va='center')
# d>=3: best near-minimiser tempered for all p (part (D))
for d in ds[ds >= 3]:
    # a plain segment plus a filled triangular head renders identically in every PDF viewer
    ax.plot([d + 0.12, d + 0.12], [1.1, pmax - 0.1], color='tab:green', lw=1.2)
    ax.plot([d + 0.12], [pmax - 0.1], marker='^', color='tab:green', ms=5, mew=0)
ax.text(4.62, 7.62, 'some near-minimiser tempered for every $p$ (D)', fontsize=8, color='tab:green',
        ha='center', va='center')
ax.set_xlim(0.6, 6.6); ax.set_ylim(1, ptop)
ax.set_xticks(ds); ax.set_xlabel('dimension $d$'); ax.set_ylabel('$p$')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.18), frameon=False, ncol=1)
fig.tight_layout()
fig.savefig(os.path.join(PAPER, 'fig_phase.pdf'), bbox_inches='tight', pad_inches=0.03, metadata={'CreationDate': None})
print('ok')
