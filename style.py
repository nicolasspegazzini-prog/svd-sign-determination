"""Shared plotting style for all figures."""
import matplotlib.pyplot as plt

# Blue, orange and green.  All three pairs clear a categorical-palette check under
# normal vision and under protan, deutan and tritan simulation; each colour has at
# least 3.3:1 contrast on white; and the grey levels differ (CIE L* 34 / 59 / 46),
# so the series stay apart in greyscale print as well.
BLUE, ORANGE, GREEN = '#204ca4', '#e16c10', '#037c58'
GREY = '0.27'                      # fourth, neutral series
INK = '0.15'                       # lettering placed inside or beside the plots
BOX = dict(facecolor='white', alpha=0.88, edgecolor='none', pad=1.2)

# Lettering (pt) at scale 1.  The canvas is 7 in wide, so at scale 1 every size is
# halved when the figure is reduced to one journal column (3.5 in): 13 pt -> 6.5 pt.
FS, FS_SMALL, FS_PANEL = 13.0, 12.5, 15.0
_size = dict(base=FS, small=FS_SMALL, panel=FS_PANEL)


def apply_style(scale=1.0):
    """Set the shared style; return the lettering sizes (base, small, panel label) in pt.

    scale 1.0   Figures 2 and 3, drawn to stay legible at one column.
    scale < 1   Figures 1 and 4, three panels in a row, drawn for the full page width.
    Lettering, line weights, markers and ticks all follow the same factor.
    """
    s = float(scale)
    _size.update(base=FS * s, small=FS_SMALL * s, panel=FS_PANEL * s)
    # Lettering in a plain sans-serif face, as Applied Spectroscopy asks for figure labels.
    # DejaVu Sans ships with matplotlib, so the figures regenerate identically on any machine.
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
                         'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'xtick.direction': 'in', 'ytick.direction': 'in',
                         'legend.frameon': False,
                         'font.size': FS * s, 'axes.labelsize': FS * s,
                         'xtick.labelsize': FS * s, 'ytick.labelsize': FS * s,
                         'legend.fontsize': FS_SMALL * s,
                         'axes.linewidth': 1.2 * s, 'axes.labelpad': 5.0 * s,
                         'lines.linewidth': 1.9 * s, 'lines.markersize': 6.5 * s,
                         'hatch.linewidth': 1.3 * s,
                         'xtick.major.width': 1.2 * s, 'ytick.major.width': 1.2 * s,
                         'xtick.major.size': 5.5 * s, 'ytick.major.size': 5.5 * s,
                         'xtick.minor.width': 0.9 * s, 'ytick.minor.width': 0.9 * s,
                         'xtick.minor.size': 3.0 * s, 'ytick.minor.size': 3.0 * s,
                         'xtick.major.pad': 4.5 * s, 'ytick.major.pad': 4.5 * s,
                         'legend.handlelength': 1.7, 'legend.handletextpad': 0.5,
                         'legend.labelspacing': 0.35, 'legend.borderpad': 0.3,
                         'legend.borderaxespad': 0.4, 'legend.columnspacing': 1.2})
    return _size['base'], _size['small'], _size['panel']


def save_rgb(fig, path, dpi=400):
    """Save a figure as an RGB PNG (no alpha channel), so pdflatex embeds no SMask."""
    from PIL import Image
    import io
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight')
    buf.seek(0)
    im = Image.open(buf)
    dpi_info = im.info.get('dpi', (dpi, dpi))
    im.convert('RGB').save(path, dpi=dpi_info)


def axes_inches(fig, left, bottom, width, height, **kw):
    """Add an axes whose frame is given in inches from the bottom-left corner of the figure.

    Panels are placed explicitly, so the spacing between them and the alignment
    of their edges are fixed by construction."""
    W, H = fig.get_size_inches()
    return fig.add_axes([left / W, bottom / H, width / W, height / H], **kw)


def label_above(ax, text, x=0.0, xcoords='axes fraction', ha='left', **kw):
    """Lettering just above the top edge of an axes, outside the frame.

    Used for panel labels and for the names of marked positions, so that
    neither can collide with the data."""
    kw.setdefault('fontsize', _size['small'])
    kw.setdefault('color', INK)
    return ax.annotate(text, xy=(x, 1.0), xycoords=(xcoords, 'axes fraction'),
                       xytext=(0, 5), textcoords='offset points',
                       ha=ha, va='bottom', annotation_clip=False, **kw)


def panel_label(ax, text):
    """Bold panel label above the top-left corner of an axes."""
    return label_above(ax, text, fontsize=_size['panel'], fontweight='bold', color='black')
