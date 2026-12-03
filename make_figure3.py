"""make_figure3.py -- experimental diagnostics and resolution (FTIR).

Panel (b) plots the diagnostics ONLY for components with an individually defined
singular vector.  Panel (c) supplies the reason the others are absent: the
separation of each component from its neighbours in units of the noise operator
norm, with the C = 1 condition drawn.  The gap in (b) and the crossing in (c)
occur at the same component by construction.

Drawn at scale 1 of style.apply_style: the lettering stays legible when the
figure is reduced to one journal column.  Panel frames are placed explicitly,
in inches; the key of panel (b) sits above its frame so that it covers neither
the curves nor the shaded region.
"""
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from sign_diagnostics import margin, pi_one_sided, pi_two_sided, sign_maxabs
from ftir_analysis import load, C_NOISE
from resolution import resolution_table, sigma_mp, noise_operator_norm
from style import (BLUE, ORANGE, GREEN, BOX, INK, apply_style, axes_inches, panel_label,
                   save_rgb)

FS, FS_SMALL, FS_PANEL = apply_style()
X, time, wn = load()
n, m = X.shape
U, s, Vt = np.linalg.svd(X, full_matrices=False)
mu = np.array([margin(Vt[k]) for k in range(8)])
pi1 = np.array([pi_one_sided(Vt, X, k) for k in range(8)])
pi2 = np.array([pi_two_sided(U, Vt, X, k) for k in range(8)])

E = noise_operator_norm(sigma_mp(s, n, m), n, m)
res, _ = resolution_table(s, n, m, 8, noise=E, C=C_NOISE)
ok = res["defined"].values
gap = res["gap_over_noise"].values
k = np.arange(1, 9)
first_bad = k[~ok][0]

# ---------------------------------------------------------------- layout (inches)
W, H = 7.1, 5.95
XA0, XA1 = 0.42, 3.56        # panel (a)
XB0, XB1 = 4.72, 7.00        # panels (b) and (c)
Y0, HB = 0.62, 1.98          # bottom edge of (a) and (c); height of (b) and of (c)
Y_B = Y0 + HB + 0.40         # bottom edge of (b)
Y_TOP = 5.60                 # top edge of (a); the key of (b) fills the space beside it
fig = plt.figure(figsize=(W, H))
a = axes_inches(fig, XA0, Y0, XA1 - XA0, Y_TOP - Y0)
b = axes_inches(fig, XB0, Y_B, XB1 - XB0, HB)
c = axes_inches(fig, XB0, Y0, XB1 - XB0, HB, sharex=b)

off = 0
for kk, col in [(1, BLUE), (2, BLUE), (4, ORANGE)]:
    v = Vt[kk] * sign_maxabs(Vt[kk])
    v = v / np.max(np.abs(v))
    a.plot(wn, v + off, lw=1.3, c=col)
    a.axhline(off, c='0.72', lw=0.9, zorder=0)
    a.text(1798, off + 1.34,
           f'$k$ = {kk+1}    $\\mu$ = {mu[kk]:.3f}    $\\pi_2$ = {pi2[kk]:.3f}',
           fontsize=FS_SMALL, va='center', ha='left', bbox=BOX, color=INK)
    off -= 2.7
a.set_xlim(1815, 590); a.set_ylim(off + 1.95, 1.75)
a.set_xticks([1800, 1500, 1200, 900, 600]); a.xaxis.set_minor_locator(MultipleLocator(100))
a.set_xlabel('Wavenumber (cm$^{-1}$)')
a.set_ylabel('Normalized right singular vector')
a.set_yticks([])
panel_label(a, '(a)')

b.axvspan(first_bad - 0.5, 8.5, color='0.88', zorder=0)
b.semilogy(k[ok], mu[ok], 'o-', c=BLUE, ms=7.5, label=r'margin  $\mu_k$')
b.semilogy(k[ok], pi1[ok], 's--', c=ORANGE, ms=7.5, label=r'one-sided  $\pi_1$')
b.semilogy(k[ok], pi2[ok], '^-', c=GREEN, ms=8.0, label=r'two-sided  $\pi_2$')
b.text((first_bad - 0.5 + 8.5) / 2, 0.17, 'no individually\ndefined vector', rotation=90,
       ha='center', va='center', fontsize=FS_SMALL, color=INK, linespacing=1.15)
b.set_ylim(1e-2, 3.0); b.set_xlim(0.5, 8.5)
b.set_ylabel('Diagnostic')
b.legend(loc='lower right', bbox_to_anchor=(1.0, 1.0), borderaxespad=0.35)
b.tick_params(labelbottom=False)
panel_label(b, '(b)')

c.axvspan(first_bad - 0.5, 8.5, color='0.88', zorder=0)
c.bar(k[ok], gap[ok], width=0.62, color=GREEN, zorder=2)
c.bar(k[~ok], gap[~ok], width=0.62, color='white', edgecolor=GREEN,
      hatch='////', linewidth=1.3, zorder=2)
c.axhline(C_NOISE, c=ORANGE, lw=1.9, ls='--', zorder=3)
c.text(8.35, C_NOISE * 1.6, f'$C$ = {C_NOISE:g}', fontsize=FS_SMALL, color=INK,
       ha='right', va='bottom')
c.set_yscale('log'); c.set_ylim(0.2, 2e4)
c.set_xlim(0.5, 8.5); c.set_xticks(k)
c.set_xlabel('Component index $k$')
c.set_ylabel(r'$g_k\,/\,\|\mathbf{E}\|_2$')
panel_label(c, '(c)')
fig.align_ylabels([b, c])

save_rgb(fig, 'figure3.png')
print(f'figure3.png written   ||E||_2 = {E:.5f}   defined = {list(k[ok])}')
print('  mu  : ' + '  '.join(f'{v:.3f}' for v in mu[ok]))
print('  pi1 : ' + '  '.join(f'{v:.3f}' for v in pi1[ok]))
print('  pi2 : ' + '  '.join(f'{v:.3f}' for v in pi2[ok]))
