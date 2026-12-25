#!/usr/bin/env python3
"""Draw the repeated-run six-benchmark accuracy figure.

This figure is separate from Fig. 2. It uses the Table 3 repeated pair:
MVLT 93.49% and CASCADE at iteration 18,000, 94.16% in the summary count.
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
import numpy as np

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
    'font.size': 10,
    'axes.titlesize': 13,
    'axes.labelsize': 10.5,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

C_MVLT = '#8E9BAA'
C_CASCADE = '#2F6FED'
C_LINE = '#D5DDE6'
C_POS = '#1F7A4D'
C_NEG = '#B3403A'
C_TEXT = '#2C333A'
C_MUTED = '#6B7280'
C_GRID = '#E6EBF0'

DATASETS = ['IIIT5k', 'SVT', 'IC13', 'IC15', 'SVTP', 'CUTE80']
COUNTS = np.array([3000, 647, 857, 1811, 645, 288], dtype=np.float64)
MVLT_REP = np.array([95.40, 96.75, 96.50, 88.85, 91.78, 90.28])
CASCADE_REP = np.array([96.20, 97.06, 98.25, 88.68, 92.09, 93.40])


def weighted(values):
    return float(np.sum(values * COUNTS) / np.sum(COUNTS))


def draw_paper_bars(out_dirs):
    """Grouped bars in the same layout as Fig. 2(c)."""
    fig, ax = plt.subplots(figsize=(7.8, 4.5))
    xpos = np.arange(len(DATASETS))
    width = 0.34
    base_color = '#90A4AE'
    cascade_color = '#1A73E8'

    ax.bar(
        xpos - width / 2, MVLT_REP, width,
        color=base_color, edgecolor='white', linewidth=0.6,
        label='MVLT (repeated)',
    )
    ax.bar(
        xpos + width / 2, CASCADE_REP, width,
        color=cascade_color, edgecolor='white', linewidth=0.6,
        label='CASCADE (repeated)',
    )

    for i, (base, cascade) in enumerate(zip(MVLT_REP, CASCADE_REP)):
        delta = cascade - base
        top = max(base, cascade)
        ax.text(
            xpos[i], top + 0.45, f'{delta:+.2f}',
            ha='center', va='bottom', fontsize=8.5,
            color='#188038' if delta >= 0 else '#D93025',
            fontweight='bold',
        )

    ax.set_xticks(xpos)
    ax.set_xticklabels(DATASETS, fontsize=10)
    ax.set_ylabel('Word accuracy (%)')
    ax.set_ylim(84, 102)
    ax.yaxis.set_major_locator(ticker.MultipleLocator(2))
    ax.grid(True, axis='y', alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(
        loc='lower center', bbox_to_anchor=(0.5, 1.01),
        ncol=2, frameon=False, fontsize=9.5,
    )
    fig.tight_layout()

    for out_dir in out_dirs:
        os.makedirs(out_dir, exist_ok=True)
        for ext in ('pdf', 'png'):
            path = os.path.join(out_dir, f'fig_repeated_bars.{ext}')
            fig.savefig(path, bbox_inches='tight', facecolor='white')
            print(f'wrote {path}')
    plt.close(fig)


def draw(out_dirs):
    fig, ax = plt.subplots(figsize=(8.6, 5.15))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')

    y = np.arange(len(DATASETS))[::-1]
    deltas = CASCADE_REP - MVLT_REP

    for yi, base, cascade in zip(y, MVLT_REP, CASCADE_REP):
        ax.plot([base, cascade], [yi, yi], color=C_LINE, lw=3.2,
                solid_capstyle='round', zorder=1)
        ax.scatter([base], [yi], s=78, color=C_MVLT, zorder=3,
                   edgecolors='white', linewidths=1.1)
        ax.scatter([cascade], [yi], s=78, color=C_CASCADE, zorder=4,
                   edgecolors='white', linewidths=1.1)

    ax.set_yticks(y)
    ax.set_yticklabels(DATASETS, fontsize=11, color=C_TEXT)
    ax.set_xlabel('Word accuracy (%)', color=C_TEXT)
    ax.set_xlim(87.4, 99.6)
    ax.set_ylim(-0.55, len(DATASETS) - 0.45)
    ax.set_xticks([88, 90, 92, 94, 96, 98])
    ax.tick_params(axis='x', colors=C_MUTED, length=0, pad=6)
    ax.tick_params(axis='y', length=0, pad=8)
    ax.grid(True, axis='x', color=C_GRID, lw=0.9, zorder=0)
    ax.set_axisbelow(True)

    for spine in ('top', 'right', 'left'):
        ax.spines[spine].set_visible(False)
    ax.spines['bottom'].set_color('#D5DDE6')
    ax.spines['bottom'].set_linewidth(0.8)

    for yi, delta in zip(y, deltas):
        ax.text(
            1.035, yi, f'{delta:+.2f}',
            transform=ax.get_yaxis_transform(),
            ha='left', va='center', fontsize=10.5,
            color=C_POS if delta >= 0 else C_NEG,
            clip_on=False,
        )
    ax.text(
        1.035, 1.045, 'Change',
        transform=ax.transAxes, ha='left', va='bottom',
        fontsize=9, color=C_MUTED, clip_on=False,
    )

    handles = [
        Line2D([0], [0], marker='o', color='none', markerfacecolor=C_MVLT,
               markeredgecolor='white', markersize=8.5, label='MVLT (repeated)'),
        Line2D([0], [0], marker='o', color='none', markerfacecolor=C_CASCADE,
               markeredgecolor='white', markersize=8.5, label='CASCADE (repeated)'),
    ]
    legend = ax.legend(
        handles=handles, loc='lower center', bbox_to_anchor=(0.46, 1.02),
        ncol=2, frameon=False, fontsize=10, handletextpad=0.4, columnspacing=1.6,
    )
    for text in legend.get_texts():
        text.set_color(C_TEXT)

    fig.suptitle(
        'Repeated-run accuracy on the six benchmarks',
        fontsize=13.5, fontweight='bold', color=C_TEXT, y=1.08,
    )
    fig.text(
        0.5, 1.015,
        f'Weighted accuracy    MVLT {weighted(MVLT_REP):.2f}%     CASCADE {weighted(CASCADE_REP):.2f}%',
        ha='center', va='bottom', fontsize=9.5, color=C_MUTED,
    )

    fig.tight_layout()
    fig.subplots_adjust(right=0.86, top=0.82)

    for out_dir in out_dirs:
        os.makedirs(out_dir, exist_ok=True)
        for ext in ('pdf', 'png'):
            path = os.path.join(out_dir, f'fig_repeated.{ext}')
            fig.savefig(path, bbox_inches='tight', facecolor='white', pad_inches=0.18)
            print(f'wrote {path}')
    plt.close(fig)


if __name__ == '__main__':
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    out_dirs = [
        os.path.join(root, 'respons', 'fig'),
        os.path.join(root, 'manuscript', 'figures'),
    ]
    draw(out_dirs)
    draw_paper_bars(out_dirs)
