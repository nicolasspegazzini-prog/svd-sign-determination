"""make_figure3.py -- experimental diagnostics and resolution (FTIR).

Panel (b) plots the diagnostics ONLY for components with an individually defined
singular vector.  Panel (c) supplies the reason the others are absent: the
separation of each component from its neighbours in units of the noise operator
norm, with the C = 1 condition drawn.  The gap in (b) and the crossing in (c)
occur at the same component by construction.
"""
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sign_diagnostics import margin, pi_one_sided, pi_two_sided, sign_maxabs
from ftir_analysis import load, C_NOISE
from resolution import resolution_table, sigma_mp, noise_operator_norm
from style import BLUE, ORANGE, GREEN, BOX, apply_style, save_rgb

apply_style()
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

fig = plt.figure(figsize=(6.9, 4.4))
gs = fig.add_gridspec(2, 2, width_ratios=[1.55, 1], height_ratios=[1, 1],
                      hspace=0.15, wspace=0.28)
a = fig.add_subplot(gs[:, 0])
b = fig.add_subplot(gs[0, 1])
c = fig.add_subplot(gs[1, 1], sharex=b)

off = 0
for kk, col in [(1, BLUE), (2, BLUE), (4, ORANGE)]:
    v = Vt[kk] * sign_maxabs(Vt[kk])
    v = v / np.max(np.abs(v))
    a.plot(wn, v + off, lw=0.7, c=col)
    a.axhline(off, c='0.78', lw=0.5, zorder=0)
    a.text(1798, off + 1.18,
           f'$k$ = {kk+1}    $\\mu$ = {mu[kk]:.3f}    $\\pi_2$ = {pi2[kk]:.3f}',
           fontsize=7, va='center', ha='left', bbox=BOX, color='0.15')
    off -= 2.7
a.set_xlim(1815, 590); a.set_ylim(off + 1.5, 2.1)
a.set_xlabel('wavenumber (cm$^{-1}$)')
a.set_ylabel('normalised right singular vector')
a.set_yticks([])
a.text(0.012, 0.975, '(a)', transform=a.transAxes, fontweight='bold', va='top')

b.axvspan(first_bad - 0.5, 8.5, color='0.88', zorder=0)
b.semilogy(k[ok], mu[ok], 'o-', c=BLUE, ms=4, lw=1.1, label=r'margin  $\mu_k$')
b.semilogy(k[ok], pi1[ok], 's--', c=ORANGE, ms=4, lw=1.1, label=r'one-sided  $\pi_1$')
b.semilogy(k[ok], pi2[ok], '^-', c=GREEN, ms=4, lw=1.1, label=r'two-sided  $\pi_2$')
b.text((first_bad - 0.5 + 8.5) / 2, 0.30, 'no individually\ndefined vector',
       ha='center', va='center', fontsize=6.3, color='0.35')
b.set_ylim(1e-2, 3.0); b.set_xlim(0.5, 8.5)
b.set_ylabel('diagnostic')
b.legend(loc='lower right', fontsize=6.0, handlelength=1.6)
b.tick_params(labelbottom=False)
b.text(0.03, 0.94, '(b)', transform=b.transAxes, fontweight='bold', va='top')

c.axvspan(first_bad - 0.5, 8.5, color='0.88', zorder=0)
c.bar(k[ok], gap[ok], width=0.62, color=GREEN, zorder=2)
c.bar(k[~ok], gap[~ok], width=0.62, color='white', edgecolor=GREEN,
      hatch='////', linewidth=0.7, zorder=2)
c.axhline(C_NOISE, c=ORANGE, lw=1.0, ls='--', zorder=3)
c.text(8.35, C_NOISE * 1.6, f'$C$ = {C_NOISE:g}', fontsize=6.5, color=ORANGE,
       ha='right', va='bottom')
c.set_yscale('log'); c.set_ylim(0.2, 2e4)
c.set_xlim(0.5, 8.5); c.set_xticks(k)
c.set_xlabel('component index $k$')
c.set_ylabel(r'$g_k\,/\,\|\mathbf{E}\|_2$')
c.text(0.03, 0.94, '(c)', transform=c.transAxes, fontweight='bold', va='top')

save_rgb(fig, 'figure3.png')
print(f'figure3.png written   ||E||_2 = {E:.5f}   defined = {list(k[ok])}')
print('  mu  : ' + '  '.join(f'{v:.3f}' for v in mu[ok]))
print('  pi1 : ' + '  '.join(f'{v:.3f}' for v in pi1[ok]))
print('  pi2 : ' + '  '.join(f'{v:.3f}' for v in pi2[ok]))
