"""export_tiff.py -- journal upload copies of the four figures.

The submission system of Applied Spectroscopy takes figures as .tif or .jpg and
asks for line art at 800 dpi or more.  This script re-runs the four figure
scripts and writes, beside each figureN.png used by the manuscript build, a
FigureN.tif: RGB, no alpha channel, LZW-compressed, rendered at 800 dpi or more
and at least 5600 pixels wide, which is 800 dpi at the full two-column width
(7 in) and 1600 dpi at one column (3.5 in).  The drawing is the same as in the PNG; only the raster
resolution and the container differ.
"""
import io, math, runpy
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import style

MIN_DPI, MIN_WIDTH_PX = 800, 5600
Image.MAX_IMAGE_PIXELS = None          # the rasters are large on purpose
_save_png = style.save_rgb


def save_png_and_tiff(fig, path, dpi=400):
    _save_png(fig, path, dpi)
    width_in = Image.open(path).size[0] / dpi
    tdpi = max(MIN_DPI, int(math.ceil(MIN_WIDTH_PX / width_in / 10.0) * 10))
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=tdpi, bbox_inches='tight')
    buf.seek(0)
    im = Image.open(buf).convert('RGB')
    out = 'Figure' + ''.join(ch for ch in path if ch.isdigit()) + '.tif'
    im.save(out, compression='tiff_lzw', dpi=(tdpi, tdpi))
    print(f'{out} written   {im.size[0]} x {im.size[1]} px   {tdpi} dpi   RGB, LZW')


style.save_rgb = save_png_and_tiff
for n in (1, 2, 3, 4):
    plt.rcdefaults()                   # each figure script starts from matplotlib's defaults
    runpy.run_path(f'make_figure{n}.py', run_name='__main__')
    plt.close('all')
