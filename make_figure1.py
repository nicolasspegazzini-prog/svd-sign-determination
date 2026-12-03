"""make_figure1.py -- theory figure: unisign k=1 vs mixed sign k>=2.

Panel (b) plots nu for BOTH experimental datasets, and for all eight components
including those without an individually defined singular vector.  Both choices
are deliberate.

Two datasets.  The corollary of the Theory section ("No subsequent component is
determined") assumes elementwise non-negativity.  The near-infrared matrix D
satisfies that hypothesis exactly; the mid-infrared matrix does not, carrying
5.2% negative entries from a structured baseline artefact.
Plotting the two together shows the theorem holding exactly where the hypothesis
holds exactly, and surviving where it is violated at 0.41% of full scale.

All eight components.  Unlike mu and pi, which quantify one specific vector and
are therefore gated in Figure 3, the statement nu > 0 holds for EVERY vector
orthogonal to a strictly positive v1, hence for every rotation within a
near-degenerate block.  Its positivity is rotation invariant even where its
particular value is not.  Bars are hatched where the value is rotation
dependent, which is the conservative union of the unresolved sets under the two
estimates of sigma in the Implementation section.

Layout.  Three panels in a row, drawn for the full page width (style scale
below 1); frames are placed explicitly, in inches.  Each loading carries one
label, the component index and its minority-sign fraction, set in the clear
strip above the trace so that it covers no band.
"""
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from sign_diagnostics import nu, sign_maxabs, sign_perron
from ftir_analysis import load, C_NOISE
from nir_analysis import load as load_nir, WAVELENGTH_NM
from resolution import (resolution_table, sigma_mp, sigma_channel_diff,
                        noise_operator_norm)
from style import BLUE, ORANGE, GREEN, BOX, INK, apply_style, axes_inches, save_rgb

NK = 8
FS, FS_SMALL, FS_PANEL = apply_style(0.85)


def nu_and_mask(A, cd_rank):
    """nu for the leading NK components, plus the conservative unresolved mask."""
    n, m = A.shape
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    nus = np.array([100 * nu(Vt[k]) for k in range(NK)])
    bad = np.zeros(NK, bool)
    for sig in (sigma_mp(s, n, m), sigma_channel_diff(A, cd_rank)):
        E = noise_operator_norm(sig, n, m)
        bad |= ~resolution_table(s, n, m, NK, noise=E, C=C_NOISE)[0]["defined"].values
    return nus, bad, Vt, s


X, time, wn = load()
D, _ = load_nir()
nuF, badF, VtF, sF = nu_and_mask(X, 3)      # r/n = 0.06, inside the admissible range
nuD, badD, VtD, sD = nu_and_mask(D, 3)
wl = WAVELENGTH_NM                          # NIR axis, defined once in nir_analysis.py
assert wl.size == D.shape[1]

# ---------------------------------------------------------------- layout (inches)
W, H = 7.1, 3.50
WA, WC = 2.05, 1.73          # width of (a) and of (b); width of (c)
XA = 0.32                    # left edge of (a)
XB = XA + WA + 0.22          # left edge of (b), close to (a): the two share the vertical axis
XC = XB + WA + 0.72          # left edge of (c), with room for its own axis label
Y0, HF = 0.62, 2.80          # bottom edge and height of the three frames
fig = plt.figure(figsize=(W, H))
ax = [axes_inches(fig, XA, Y0, WA, HF), axes_inches(fig, XB, Y0, WA, HF),
      axes_inches(fig, XC, Y0, WC, HF)]

# ---------------------------------------- (a) mid-IR and (b) NIR loadings
STEP = 2.6                   # vertical offset between successive loadings
YLAB = 1.48                  # height of each label above the baseline of its own loading:
                             # just above a full-height band, just below the loading above it


def loadings(axis, Vt, axisvals, nus, xlim, xlabel, tag, xlab, xtag=0.5):
    V = Vt.T.copy()
    V[:, 0] *= sign_perron(V[:, 0])          # k=1: the determined orientation
    for k in range(1, NK):
        V[:, k] *= sign_maxabs(V[:, k])      # k>=2: maximum-magnitude convention
    off = 0
    for k in range(4):
        v = V[:, k] / np.max(np.abs(V[:, k]))
        axis.fill_between(axisvals, off, v + off, where=(v >= 0), color=BLUE,
                          lw=0, alpha=.85)
        axis.fill_between(axisvals, off, v + off, where=(v < 0), color=ORANGE,
                          lw=0, alpha=.85)
        axis.plot(axisvals, v + off, lw=0.8, c='0.25')
        axis.axhline(off, c='0.75', lw=0.7, zorder=0)
        d = 2 if nus[k] < 1 else 1          # 0.00% needs two places, others one
        axis.text(xlab, off + YLAB, f'$k$ = {k+1}    ' + r'$\nu$ = ' + f'{nus[k]:.{d}f}%',
                  fontsize=FS_SMALL, va='center', ha='center', color=INK)
        off -= STEP
    axis.set_xlim(*xlim); axis.set_ylim(off + 1.05, 2.1)
    axis.set_xlabel(xlabel); axis.set_yticks([])
    axis.text(xtag, 0.022, tag, transform=axis.transAxes, fontweight='bold',
              fontsize=FS_SMALL, va='bottom', ha='center', bbox=BOX)


a = ax[0]
loadings(a, VtF, wn, nuF, (1815, 590), 'Wavenumber (cm$^{-1}$)',
         '(a)  Mid-IR  $\\mathbf{X}$', 1202,
         xtag=0.54)          # centred, this tag would lie on a band of k = 4; its left edge stays clear
a.set_ylabel('Normalized right singular vector')
a.set_xticks([1600, 1200, 800]); a.xaxis.set_minor_locator(MultipleLocator(100))
loadings(ax[1], VtD, wl, nuD, (1080, 2520), 'Wavelength (nm)',
         '(b)  NIR  $\\mathbf{D}$', 1596)
ax[1].set_xticks([1200, 1600, 2000, 2400]); ax[1].xaxis.set_minor_locator(MultipleLocator(100))

# ------------------------------------------- (c) minority-sign fraction, both
b = ax[2]
k = np.arange(1, NK + 1)
w = 0.38
for xoff, vals, bad, col, lab in ((-w / 2, nuF, badF, ORANGE, 'Mid-IR  $\\mathbf{X}$'),
                                  (+w / 2, nuD, badD, GREEN, 'NIR  $\\mathbf{D}$')):
    b.bar(k[~bad] + xoff, vals[~bad], w, color=col, edgecolor='none', label=lab)
    b.bar(k[bad] + xoff, vals[bad], w, color='white', edgecolor=col,
          hatch='////', linewidth=1.0)
b.axhline(0, c='0.6', lw=0.9)
b.set_xlabel('Component index $k$')
b.set_ylabel(r'Minority-sign fraction $\nu_k$ (%)')
b.set_xticks(k); b.set_ylim(0, 78); b.set_xlim(0.4, 8.6)
b.legend(loc='upper right', handlelength=1.1, ncol=1, borderpad=0.3, labelspacing=0.3)
b.text(4.5, 58.5, r'$\nu_k > 0$ for all $k \geq 2$', fontsize=FS_SMALL,
       color=INK, ha='center', va='center')
b.set_yticks([0, 10, 20, 30, 40, 50])
b.text(0.03, 0.965, '(c)', transform=b.transAxes, fontweight='bold',
       fontsize=FS_SMALL, va='top')

save_rgb(fig, 'figure1.png')
print('figure1.png written')
print('  FTIR nu (%):', '  '.join(f'{v:.2f}' for v in nuF),
      '  unresolved:', list(k[badF]))
print('  NIR  nu (%):', '  '.join(f'{v:.2f}' for v in nuD),
      '  unresolved:', list(k[badD]))
