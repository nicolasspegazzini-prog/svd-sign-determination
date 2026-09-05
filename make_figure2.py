"""make_figure2.py -- three rules, three failure regimes (simulated data).

(a) concentration seed 7, primary sweep: diagnostics and agreement of the three
    named rules              -- benchmark_table1.csv (run_benchmark.py)
(b) seven concentration seeds: each rule at the amplitude minimising its own
    diagnostic               -- benchmark_table1b.csv (run_table1b.py)
(c) concentration seed 2, complete sweep: agreement, reconciliation margin and
    the fraction of realisations in which the observation mode governs the
    reconciliation           -- sweep_seed2.csv (run_sweep.py)
sigma is known by construction in every panel.
"""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from style import BLUE, ORANGE, GREEN, BOX, apply_style, save_rgb

apply_style()
GREY = '0.45'
R = pd.read_csv('benchmark_table1.csv')
B = pd.read_csv('benchmark_table1b.csv')
C = pd.read_csv('sweep_seed2.csv')
RULES = [('maxabs', 'maximum magnitude', BLUE, 'o-'),
         ('bro_printed', 'Bro as printed', ORANGE, 's--'),
         ('bro_corrected', 'Bro corrected', GREEN, '^-')]

fig = plt.figure(figsize=(7.0, 7.6))
outer = fig.add_gridspec(2, 1, height_ratios=[1, 1], hspace=0.30)
top = outer[0].subgridspec(2, 2, width_ratios=[1.25, 1], hspace=0.10, wspace=0.28)
bot = outer[1].subgridspec(2, 1, hspace=0.10)
a1 = fig.add_subplot(top[0, 0]); a2 = fig.add_subplot(top[1, 0], sharex=a1)
b = fig.add_subplot(top[:, 1])
c1 = fig.add_subplot(bot[0]); c2 = fig.add_subplot(bot[1], sharex=c1)

# ------------------------------------------------------------------ (a)
a1.plot(R.amplitude, R.mu, 'o-', c=BLUE, ms=3, lw=1.0, label=r'$\mu_4$')
a1.plot(R.amplitude, R.pi1, 's--', c=ORANGE, ms=3, lw=1.0, label=r'$\pi_1$')
a1.plot(R.amplitude, R.pi2, '^-', c=GREEN, ms=3, lw=1.0, label=r'$\pi_2$')
a1.set_ylim(-0.02, 0.65); a1.set_ylabel('diagnostic')
a1.legend(loc='upper right', fontsize=6.5, ncol=3, handlelength=1.5, columnspacing=0.8)
a1.tick_params(labelbottom=False)
a1.text(0.02, 0.95, '(a)', transform=a1.transAxes, fontweight='bold', va='top')
for key, lab, col, fmt in RULES:
    a2.errorbar(R.amplitude, R[f'{key}_mean'], yerr=R[f'{key}_sd'], fmt=fmt, c=col,
                ms=3, lw=1.0, capsize=1.8, label=lab)
a2.axhline(50, color='0.55', lw=0.7, ls=':')
a2.set_ylim(20, 108); a2.set_xlim(0.375, 0.825)
a2.set_ylabel('agreement (%)'); a2.set_xlabel('amplitude of fourth component, seed 7')
a2.legend(loc='lower right', fontsize=6.3, ncol=1, handlelength=1.5)

# ------------------------------------------------------------------ (b)
seeds = B.conc_seed.unique()
x = np.arange(len(seeds)); w = 0.26
own = {'low_mu': 'maxabs', 'low_pi1': 'bro_printed', 'low_mu_rec': 'bro_corrected'}
for j, (point, key) in enumerate(own.items()):
    col = dict(RULES=None)
    lab, colr = [(l, c) for k, l, c, f in RULES if k == key][0]
    sub = B[B.point == point].set_index('conc_seed').loc[seeds]
    b.bar(x + (j - 1) * w, sub[f'{key}_mean'], w, yerr=sub[f'{key}_sd'], color=colr,
          capsize=1.5, error_kw=dict(lw=0.7), label=f'{lab} at min ' +
          {'maxabs': r'$\mu_4$', 'bro_printed': r'$\pi_1$', 'bro_corrected': r'$\mu_{\rm rec}$'}[key])
b.axhline(50, color='0.55', lw=0.7, ls=':')
b.set_xticks(x); b.set_xticklabels([str(s) for s in seeds])
b.set_ylim(0, 128); b.set_xlabel('concentration seed'); b.set_ylabel('agreement at own minimum (%)')
b.legend(loc='upper center', fontsize=6.3, handlelength=1.2, bbox_to_anchor=(0.5, 1.0))
b.text(0.02, 0.95, '(b)', transform=b.transAxes, fontweight='bold', va='top')

# ------------------------------------------------------------------ (c)
for key, lab, col, fmt in RULES:
    c1.plot(C.amp, C[key], fmt, c=col, ms=3, lw=1.0, label=lab)
c1.axhline(50, color='0.55', lw=0.7, ls=':')
# zero crossings of the two projection sums (sign change between grid points)
def crossings(sign_col):
    s = C[sign_col].values; a = C.amp.values
    return [(a[i] + a[i + 1]) / 2 for i in range(len(s) - 1) if s[i] * s[i + 1] < 0]
for xc in crossings('sign_s_right'):
    for ax in (c1, c2): ax.axvline(xc, color=ORANGE, lw=0.8, ls='--', zorder=0)
    c1.text(xc, 104, r'$s_R\!=\!0$', ha='center', fontsize=6.5, color=ORANGE)
for xc in crossings('sign_s_left'):
    for ax in (c1, c2): ax.axvline(xc, color=GREY, lw=0.8, ls='--', zorder=0)
    c1.text(xc, 104, r'$s_L\!=\!0$', ha='center', fontsize=6.5, color=GREY)
imin = C.mu_rec.idxmin()
for ax in (c1, c2): ax.axvline(C.amp[imin], color=GREEN, lw=0.8, ls='--', zorder=0)
c1.text(C.amp[imin], 104, r'$|s_L|\!=\!|s_R|$', ha='center', fontsize=6.5, color=GREEN)
c1.set_ylim(30, 114); c1.set_ylabel('agreement (%)')
c1.legend(loc='center right', fontsize=6.5, ncol=1, handlelength=1.5)
c1.tick_params(labelbottom=False)
c1.text(0.01, 0.95, '(c)', transform=c1.transAxes, fontweight='bold', va='top')
c2.plot(C.amp, C.mu_rec, 'D-', c=GREEN, ms=2.8, lw=1.0, label=r'$\mu_{\rm rec}$ (where defined)')
c2.plot(C.amp, C.frac_left_wins, 'x-', c=GREY, ms=3.5, lw=0.9,
        label='observation mode governs (fraction)')
c2.set_ylim(-0.03, 1.08); c2.set_xlim(0.29, 1.01)
c2.set_xlabel('amplitude of fourth component, seed 2'); c2.set_ylabel('margin / fraction')
c2.legend(loc='lower right', fontsize=6.5, handlelength=1.5, bbox_to_anchor=(0.995, 0.08))
save_rgb(fig, 'figure2.png')
print('figure2.png written')
