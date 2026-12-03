"""make_figure2.py -- three rules, three failure regimes (simulated data).

(a) concentration seed 7, primary sweep: diagnostics and agreement of the three
    named rules              -- benchmark_table1.csv (run_benchmark.py)
(b) seven concentration seeds: each rule at the amplitude minimising its own
    diagnostic               -- benchmark_table1b.csv (run_table1b.py)
(c) concentration seed 2, complete sweep: agreement, reconciliation margin and
    the fraction of realisations in which the observation mode governs the
    reconciliation           -- sweep_seed2.csv (run_sweep.py)
sigma is known by construction in every panel.

Drawn at scale 1 of style.apply_style: the lettering stays legible when the
figure is reduced to one journal column.  The three rules keep one colour, one
marker and one line style throughout, so they are named once, in the legend
above the panels; panel (b) states only the amplitude at which each rule is
evaluated.  Panel frames are placed explicitly, in inches.
"""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from style import (BLUE, ORANGE, GREEN, GREY, apply_style, axes_inches, label_above,
                   panel_label, save_rgb)

apply_style()
REF = dict(color='0.5', lw=1.2, ls=':')                 # the 50% line
MARK = dict(lw=1.4, ls='--', zorder=0)                  # marked amplitudes in (c)
R = pd.read_csv('benchmark_table1.csv')
B = pd.read_csv('benchmark_table1b.csv')
C = pd.read_csv('sweep_seed2.csv')
RULES = [('maxabs', 'maximum magnitude', BLUE, 'o-'),
         ('bro_printed', 'Bro as printed', ORANGE, 's--'),
         ('bro_corrected', 'Bro corrected', GREEN, '^-')]

# ---------------------------------------------------------------- layout (inches)
W, H = 7.0, 8.4
XL, XR = 0.82, 6.93          # left edge of (a) and (c); right edge of (b) and (c)
XA, XB = 3.72, 4.72          # right edge of (a); left edge of (b)
HP, GAP = 1.33, 0.30         # height of one frame; gap between stacked frames
Y_C2 = 0.56; Y_C1 = Y_C2 + HP + GAP
Y_A2 = 4.76; Y_A1 = Y_A2 + HP + GAP
fig = plt.figure(figsize=(W, H))
a1 = axes_inches(fig, XL, Y_A1, XA - XL, HP)
a2 = axes_inches(fig, XL, Y_A2, XA - XL, HP, sharex=a1)
b = axes_inches(fig, XB, Y_A2, XR - XB, 2 * HP + GAP)
c1 = axes_inches(fig, XL, Y_C1, XR - XL, HP)
c2 = axes_inches(fig, XL, Y_C2, XR - XL, HP, sharex=c1)

# the three rules, named once for panels (a), (b) and (c)
fig.legend(handles=[Line2D([], [], color=col, marker=fmt[0], ls=fmt[1:], label=lab)
                    for key, lab, col, fmt in RULES],
           loc='upper center', bbox_to_anchor=((XL + XR) / 2 / W, 1.0), borderaxespad=0.25,
           ncol=3, handlelength=1.9, columnspacing=1.1)

# ------------------------------------------------------------------ (a)
a1.plot(R.amplitude, R.mu, 'o-', c=BLUE, label=r'$\mu_4$')
a1.plot(R.amplitude, R.pi1, 's--', c=ORANGE, label=r'$\pi_1$')
a1.plot(R.amplitude, R.pi2, '^-', c=GREEN, label=r'$\pi_2$')
a1.set_ylim(-0.04, 0.76); a1.set_yticks([0.0, 0.2, 0.4, 0.6]); a1.set_ylabel('Diagnostic')
a1.legend(loc='upper right', ncol=3, handlelength=1.5, columnspacing=0.8)
a1.tick_params(labelbottom=False)
panel_label(a1, '(a)')
for key, lab, col, fmt in RULES:
    a2.errorbar(R.amplitude, R[f'{key}_mean'], yerr=R[f'{key}_sd'], fmt=fmt, c=col,
                capsize=3.2, elinewidth=1.3, capthick=1.3)
a2.axhline(50, **REF)
a2.set_ylim(20, 108); a2.set_yticks([20, 40, 60, 80, 100])
a2.set_xlim(0.375, 0.825); a2.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8])
a2.set_ylabel('Agreement (%)'); a2.set_xlabel('Amplitude of fourth\ncomponent, seed 7')

# ------------------------------------------------------------------ (b)
seeds = B.conc_seed.unique()
x = np.arange(len(seeds)); w = 0.26
own = {'low_mu': 'maxabs', 'low_pi1': 'bro_printed', 'low_mu_rec': 'bro_corrected'}
at = {'maxabs': r'$\mu_4$', 'bro_printed': r'$\pi_1$', 'bro_corrected': r'$\mu_{\rm rec}$'}
for j, (point, key) in enumerate(own.items()):
    colr = [c for k, l, c, f in RULES if k == key][0]
    sub = B[B.point == point].set_index('conc_seed').loc[seeds]
    b.bar(x + (j - 1) * w, sub[f'{key}_mean'], w, yerr=sub[f'{key}_sd'], color=colr,
          edgecolor='white', linewidth=0.8, capsize=2.6,
          error_kw=dict(lw=1.2, capthick=1.2), label='at min ' + at[key])
b.axhline(50, **REF)
b.set_xticks(x); b.set_xticklabels([str(s) for s in seeds])
b.set_ylim(0, 128); b.set_xlabel('Concentration seed'); b.set_ylabel('Agreement at own minimum (%)')
b.legend(loc='upper center', handlelength=1.2, labelspacing=0.2, borderpad=0.2, borderaxespad=0.3)
panel_label(b, '(b)')

# ------------------------------------------------------------------ (c)
for key, lab, col, fmt in RULES:
    c1.plot(C.amp, C[key], fmt, c=col)
c1.axhline(50, **REF)
# zero crossings of the two projection sums (sign change between grid points)
def crossings(sign_col):
    s = C[sign_col].values; a = C.amp.values
    return [(a[i] + a[i + 1]) / 2 for i in range(len(s) - 1) if s[i] * s[i + 1] < 0]
def mark(xc, name, col):
    for ax in (c1, c2): ax.axvline(xc, color=col, **MARK)
    label_above(c1, name, x=xc, xcoords='data', ha='center')
for xc in crossings('sign_s_right'):
    mark(xc, r'$s_R\!=\!0$', ORANGE)
for xc in crossings('sign_s_left'):
    mark(xc, r'$s_L\!=\!0$', GREY)
imin = C.mu_rec.idxmin()
mark(C.amp[imin], r'$|s_L|\!=\!|s_R|$', GREEN)
c1.set_ylim(30, 108); c1.set_yticks([40, 60, 80, 100]); c1.set_ylabel('Agreement (%)')
c1.tick_params(labelbottom=False)
panel_label(c1, '(c)')
c2.plot(C.amp, C.mu_rec, 'D-', c=GREEN, ms=6.0, label=r'$\mu_{\rm rec}$' + '\n(where defined)')
c2.plot(C.amp, C.frac_left_wins, 'x-', c=GREY, ms=7.0, mew=1.6, lw=1.7,
        label='observation\nmode governs\n(fraction)')
c2.set_ylim(-0.06, 1.08); c2.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); c2.set_xlim(0.29, 1.01)
c2.set_xlabel('Amplitude of fourth component, seed 2'); c2.set_ylabel('Margin / fraction')
leg = c2.legend(loc='upper right', handlelength=1.1, labelspacing=0.55, borderaxespad=0.15)
for t in leg.get_texts(): t.set_linespacing(1.0)
fig.align_ylabels([a1, a2, c1, c2])
save_rgb(fig, 'figure2.png')
print('figure2.png written')
