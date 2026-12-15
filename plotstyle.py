"""Figure style: sans-serif type, greyscale with one muted accent, open axes,
no gridlines, no titles inside figures, direct labels in place of legends.
Figures are written as vector PDF (figures/) and as 400-dpi PNG (figures/png/)."""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

INK = '#1A1A1A'      # observed series and primary marks
GREY = '#6B6B6B'     # secondary series and annotation text
LIGHT = '#BDBDBD'    # comparator and placebo series
FAINT = '#EBEBEB'    # shaded windows
ACCENT = '#2E6A8E'   # one muted accent

MM = 1 / 25.4
FULL = 183 * MM
SINGLE = 89 * MM

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'],
    'font.size': 7,
    'axes.labelsize': 7,
    'xtick.labelsize': 7,
    'ytick.labelsize': 7,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.5,
    'axes.edgecolor': INK,
    'axes.labelcolor': INK,
    'xtick.color': INK,
    'ytick.color': INK,
    'xtick.major.width': 0.5,
    'ytick.major.width': 0.5,
    'xtick.major.size': 2.5,
    'ytick.major.size': 2.5,
    'xtick.direction': 'out',
    'ytick.direction': 'out',
    'lines.linewidth': 0.8,
    'lines.markersize': 3,
    'axes.grid': False,
    'legend.frameon': False,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'savefig.dpi': 400,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.03,
})


def letter(ax, s, dx=-0.19, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=8, fontweight='bold',
            va='bottom', ha='left', color=INK)


def vline(ax, when, ls=(0, (1.5, 1.5))):
    ax.axvline(pd.Timestamp(when), color=GREY, lw=0.5, ls=ls, zorder=1)


def zero(ax, y=0):
    ax.axhline(y, color=GREY, lw=0.4, zorder=1)


def years(ax):
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))


def save(fig, stem, keep=False):
    os.makedirs('figures/png', exist_ok=True)
    fig.savefig(f'figures/{stem}.pdf')
    fig.savefig(f'figures/png/{stem}.png')
    if not keep:
        plt.close(fig)
    return fig
