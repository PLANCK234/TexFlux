"""Shared figure style for the paper: Times-like serif text with STIX math (matching the ICCV template), sizes for a 3.25 in
column and a 6.875 in text width, no chart junk, one palette for transports and one for the texture components.
Import before creating figures:  from paperstyle import *"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

COL, FULL = 3.25, 6.875  # inches: ICCV column width and text width

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'STIXGeneral', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
    'font.size': 7.5, 'axes.titlesize': 7.5, 'axes.labelsize': 7.5, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
    'legend.fontsize': 6.5, 'legend.frameon': False, 'legend.handlelength': 1.6, 'legend.borderaxespad': 0.3,
    'axes.linewidth': 0.6, 'axes.edgecolor': '#444444', 'axes.labelcolor': '#111111', 'axes.titlepad': 3,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': False,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'xtick.color': '#333333', 'ytick.color': '#333333', 'xtick.direction': 'out', 'ytick.direction': 'out',
    'lines.linewidth': 1.2, 'lines.markersize': 3, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'savefig.bbox': 'tight', 'savefig.pad_inches': 0.01,
})

# transports (Okabe-Ito, colour-blind safe); the same colour means the same transport in every figure
PAL = {'L': '#0072B2', 'C': '#E69F00', 'B': '#009E73', 'BC': '#CC79A7', 'OGc': '#56B4E9', 'LZ': '#D55E00', 'LZl': '#F0A07A',
       'MC': '#000000', 'BA': '#7FBF9F', 'in': '#888888'}
NAME = {'L': 'bilinear', 'C': 'cubic (OpenCV)', 'B': 'limited BFECC', 'BC': 'BFECC cubic', 'OGc': 'OGWM (DGAF-VSR)',
        'LZ': 'Lanczos-4', 'LZl': 'Lanczos-4 + limiter', 'MC': 'MacCormack + limiter', 'BA': 'adaptive BFECC', 'in': 'no filtering'}
# texture components, shared by the overview figure and the energy budget
TRUE, HALL, FLICK = '#2E8B57', '#E08A1E', '#C8423A'            # true texture, coherent (persistent) texture, flicker
COH_KEPT, COH_LOST, INC_KEPT, INC_GONE = '#C76A12', '#F6CB98', '#B8332B', '#F3B9B1'
MUTED = '#666666'


def save(fig, out, name, dpi=300):
    fig.savefig(out / f'{name}.pdf'); fig.savefig(out / f'{name}.png', dpi=dpi); plt.close(fig)


def badge(ax, text, loc='tl', fs=6.3):
    """Small label inside an image panel: white text on a translucent dark box (no rotated axis labels)."""
    x, ha = (0.03, 'left') if loc[1] == 'l' else (0.97, 'right')
    y, va = (0.97, 'top') if loc[0] == 't' else (0.03, 'bottom')
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=fs, color='white',
            bbox=dict(boxstyle='round,pad=0.22', fc='black', ec='none', alpha=0.62))


def clean_image_axes(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.4); sp.set_color('#999999')
