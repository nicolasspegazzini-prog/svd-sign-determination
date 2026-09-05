"""make_figure4.py -- augmentation of the NIR data (Section 4.3).

(a) Right singular vectors involved in the dispersion of component 3 of D: the
    direction itself and the three directions of M over which its energy is
    distributed.  Shown so the reader sees what the affected loadings look like.
    Correspondence is NOT to be judged from these traces -- similar-looking
    loadings are exactly what the energy fractions in (c) are needed to
    disentangle, and that is the argument of Section 4.3.

(b) Singular values of D and of M.  Augmentation inserts a new direction at
    position 3 of M, so index k of M and index k of D refer to different objects
    from k = 3 onward.  This is why components must be matched by subspace
    overlap rather than by index.  No correspondence arrows are drawn between
    the two curves: a component does not travel from one decomposition to the
    other, and an arrow would suggest exactly the migration this section argues
    against.  The mapping is quantitative and belongs in panel (c).

(c) Energy fractions ||V_A V_B^T||^2_F of each direction of D onto the
    components of M.  Each bar sums to unity because the rows of D are rows of
    M, so the panel displays the row-space containment check as well as the
    result.  Only the four components whose match is stable under both estimates
    of sigma are shown; the partners of D5 to D8 move with that estimate.
"""
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from nir_analysis import load, table, NK, WAVELENGTH_NM
from resolution import sigma_mp, noise_operator_norm
from sign_diagnostics import sign_maxabs
from style import BLUE, ORANGE, GREEN, BOX, apply_style, save_rgb

apply_style()
D, M = load()
E_D = noise_operator_norm(sigma_mp(np.linalg.svd(D, compute_uv=False), *D.shape),
                          *D.shape)
E_M = noise_operator_norm(sigma_mp(np.linalg.svd(M, compute_uv=False), *M.shape),
                          *M.shape)
tD, VtD, sD, _ = table(D, E_D)
tM, VtM, sM, _ = table(M, E_M)

Efull = np.abs(VtD[:NK] @ VtM.T) ** 2
Ek = Efull[:, :NK]
tail = Efull[:, NK:].sum(axis=1)
assert np.allclose(Ek.sum(1) + tail, 1.0, atol=1e-8), "closure identity failed"
wl = WAVELENGTH_NM                                  # NIR axis, defined once in nir_analysis.py
assert wl.size == D.shape[1]

fig, ax = plt.subplots(1, 3, figsize=(7.1, 3.05),
                       gridspec_kw={'width_ratios': [1.20, 1.00, 1.00],
                                    'wspace': 0.30})

# ------------------------------------------------- (a) loadings in question
a = ax[0]
rows = [(r'$\mathbf{v}_{D3}$', VtD[2], BLUE, Ek[2].sum()),
        (r'$\mathbf{v}_{M3}$', VtM[2], GREEN, Ek[2, 2]),
        (r'$\mathbf{v}_{M4}$', VtM[3], ORANGE, Ek[2, 3]),
        (r'$\mathbf{v}_{M5}$', VtM[4], ORANGE, Ek[2, 4])]
off = 0
for i, (lab, v, col, frac) in enumerate(rows):
    v = v * sign_maxabs(v)
    v = v / np.max(np.abs(v))
    a.plot(wl, v + off, lw=0.7, c=col)
    a.axhline(off, c='0.78', lw=0.5, zorder=0)
    txt = lab if i == 0 else f'{lab}    {frac:.3f}'
    a.text(1125, off + 1.22, txt, fontsize=8, va='center', ha='left', bbox=BOX,
           color='0.15')
    off -= 2.7
a.set_xlim(1080, 2520); a.set_ylim(off + 1.5, 2.1)
a.set_xticks([1200, 1600, 2000, 2400])
a.set_xlabel('wavelength (nm)')
a.set_ylabel('normalised right singular vector')
a.set_yticks([])
a.text(0.03, 0.035, '(a)', transform=a.transAxes, fontweight='bold',
       fontsize=8, va='bottom')

# ---------------------------------------------------------- (b) singular values
b = ax[1]
k = np.arange(1, NK + 1)
b.semilogy(k, sD[:NK], 'o-', c=BLUE, ms=4, lw=1.1, label=r'$\mathbf{D}$')
b.semilogy(k, sM[:NK], 's--', c=ORANGE, ms=4, lw=1.1, label=r'$\mathbf{M}$')
b.plot(3, sM[2], 's', c=GREEN, ms=8, mfc='none', mew=1.4, zorder=5)
b.annotate('new direction\ninserted at $k$ = 3', xy=(3.15, sM[2]),
           xytext=(5.5, 22), fontsize=7, color='0.2', ha='center',
           arrowprops=dict(arrowstyle='-|>', lw=0.7, color='0.35',
                           connectionstyle='arc3,rad=0.25', shrinkA=2, shrinkB=3))
b.set_xticks(k); b.set_xlim(0.5, 8.5); b.set_ylim(2e-2, 1.2e3)
b.set_xlabel('component index $k$'); b.set_ylabel('singular value $s_k$')
b.legend(loc='upper right', fontsize=7.5, handlelength=1.8)
b.text(0.03, 0.035, '(b)', transform=b.transAxes, fontweight='bold',
       fontsize=8, va='bottom')

# ------------------------------------------------------------ (c) stacked bars
c = ax[2]
SHOWN = [1, 2, 3, 4]
cols = plt.cm.viridis(np.linspace(0.12, 0.92, NK))
x = np.arange(len(SHOWN))
bottom = np.zeros(len(SHOWN))
for j in range(NK):
    h = np.array([Ek[kk - 1, j] for kk in SHOWN])
    if h.max() < 0.004:
        bottom += h
        continue
    c.bar(x, h, 0.68, bottom=bottom, color=cols[j], edgecolor='white',
          linewidth=0.6, label=f'$\\mathbf{{M}}_{{{j+1}}}$')
    for i, (hi, bi) in enumerate(zip(h, bottom)):
        if hi > 0.10:
            c.text(x[i], bi + hi / 2, f'{hi:.3f}', ha='center', va='center',
                   fontsize=7, color='white', fontweight='bold', rotation=90)
    bottom += h
c.axhline(1.0, c='0.5', lw=0.7, ls=':')
c.set_xticks(x)
c.set_xticklabels([f'$\\mathbf{{D}}_{{{kk}}}$' for kk in SHOWN])
c.set_xlabel('component of $\\mathbf{D}$')
c.set_ylabel('energy fraction')
c.set_ylim(0, 1.06); c.set_xlim(-0.55, len(SHOWN) - 0.45)
c.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=7,
         handlelength=1.0, labelspacing=0.3)
c.text(0.03, 0.035, '(c)', transform=c.transAxes, fontweight='bold',
       fontsize=8, va='bottom')

save_rgb(fig, 'figure4.png')
print('figure4.png written')
print('  s_D[1:8] ' + ' '.join(f'{v:.4g}' for v in sD[:NK]))
print('  s_M[1:8] ' + ' '.join(f'{v:.4g}' for v in sM[:NK]))
print('  D3 energy onto M3/M4/M5: '
      f'{Ek[2,2]:.4f} {Ek[2,3]:.4f} {Ek[2,4]:.4f}   sum {Ek[2].sum()+tail[2]:.6f}')
