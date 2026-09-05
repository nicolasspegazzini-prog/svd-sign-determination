"""Shared plotting style for all figures."""
import matplotlib.pyplot as plt
BLUE, ORANGE, GREEN = '#1f5c9e', '#d1622b', '#2e7d5b'
BOX = dict(facecolor='white', alpha=0.88, edgecolor='none', pad=1.2)
def apply_style():
    plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.linewidth': 0.8,
                         'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'xtick.direction': 'in', 'ytick.direction': 'in',
                         'legend.frameon': False,
                         'xtick.major.width': 0.8, 'ytick.major.width': 0.8})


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
