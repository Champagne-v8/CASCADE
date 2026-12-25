#!/usr/bin/env python3
"""Redraw Fig. 2, Fig. 4, and Fig. 5 from the 17K ``test_full`` forward (per_image.npz).

Panels (a)--(c) of Fig. 2 use the logged training series. The marker on
panel (b) is the logged maximum, iteration 17000, not the maximum of the
every-2K samples. Panel (d), Fig. 4, and Fig. 5 read revision_measure
per_image.npz. Gate numbers are copied from that file. This script does
not run the recognizer again.

Fig. 4 and Fig. 5 also load the test image at the recorded dataset index.
The index is the order produced by hierarchical_dataset on each benchmark
folder, the same order as revision_forward.py.
"""

import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea
import numpy as np
from PIL import Image

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
    'font.size': 9,
    'axes.titlesize': 11,
    'axes.labelsize': 9.5,
    'figure.dpi': 300,
    'savefig.dpi': 300,
})

C_ALPHA = '#1A73E8'
C_BETA = '#E8710A'
C_DELTA = '#188038'
C_GREEN = '#188038'
C_GREY = '#5F6368'
C_FIG4_TEXT = '#252525'
C_FIG4_MUTED = '#454545'
C_FIG4_BAR = '#1E1E1E'
C_FIG4_WRONG = '#B3261E'
C_FIG4_PANEL_BG = '#FAFBFC'
C_RED = '#D93025'
C_BASE = '#90A4AE'
DATASET_COLORS = {
    'IIIT5k_3000': '#1A73E8',
    'SVT': '#E8710A',
    'IC13_857': '#188038',
    'IC15_1811': '#A142F4',
    'SVTP': '#D93025',
    'CUTE80': '#5F6368',
}

ITERS = np.array([0, 2000, 4000, 6000, 8000, 10000, 12000, 14000, 16000, 18000, 20000])
ALPHA_MEAN = np.array([0.289, 0.321, 0.332, 0.314, 0.310, 0.301, 0.266, 0.264, 0.266, 0.264, 0.264])
ALPHA_STD = np.array([0.013, 0.011, 0.015, 0.020, 0.022, 0.025, 0.024, 0.026, 0.024, 0.027, 0.027])
BETA_MEAN = np.array([0.520, 0.557, 0.572, 0.572, 0.573, 0.578, 0.573, 0.567, 0.574, 0.567, 0.569])
BETA_STD = np.array([0.012, 0.010, 0.016, 0.020, 0.024, 0.024, 0.031, 0.032, 0.035, 0.036, 0.034])
DELTA_MEAN = np.array([0.263, 0.173, 0.134, 0.118, 0.109, 0.101, 0.095, 0.086, 0.086, 0.083, 0.077])
DELTA_STD = np.array([0.014, 0.003, 0.003, 0.003, 0.003, 0.003, 0.002, 0.002, 0.002, 0.002, 0.002])
VAL_ACC = np.array([33.4, 92.2, 93.5, 93.9, 93.9, 93.9, 94.0, 94.0, 93.9, 94.1, 93.8])
DATASETS = ['IIIT5k', 'SVT', 'IC13', 'IC15', 'SVTP', 'CUTE80']
BASELINE_PT = [96.80, 94.70, 97.30, 87.20, 90.90, 91.30]
CASCADE_PT = [96.20, 97.06, 98.02, 88.35, 92.25, 93.06]


def save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    for ext in ('pdf', 'png'):
        path = os.path.join(out_dir, f'{name}.{ext}')
        fig.savefig(path, bbox_inches='tight')
        print(f'wrote {path}')
    plt.close(fig)


def pearson(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x = x - x.mean()
    y = y - y.mean()
    den = np.sqrt((x * x).sum() * (y * y).sum())
    if den == 0:
        return float('nan')
    return float((x * y).sum() / den)


def load_records(path):
    data = np.load(path, allow_pickle=True)
    rows = []
    for i in range(len(data['dataset'])):
        rows.append({
            'dataset': str(data['dataset'][i]),
            'index': int(data['index'][i]),
            'gt': str(data['gt'][i]),
            'pred': str(data['pred'][i]),
            'correct': int(data['correct'][i]),
            'alpha': float(data['alpha'][i]),
            'beta': float(data['beta'][i]),
            'delta': float(data['delta'][i]),
            'iters': [str(data[f'iter{s}'][i]) for s in range(3)],
            'ia': [float(data['iter_alpha'][s, i]) for s in range(3)],
            'ib': [float(data['iter_beta'][s, i]) for s in range(3)],
            'idlt': [float(data['iter_delta'][s, i]) for s in range(3)],
            'mvlt_correct': int(data['mvlt_correct'][i]) if 'mvlt_correct' in data.files else -1,
            'mvlt_pred': str(data['mvlt_pred'][i]) if 'mvlt_pred' in data.files else '',
        })
    return rows


def string_changed(row):
    texts = row['iters']
    return any(texts[i] != texts[i - 1] for i in range(1, len(texts)))


def regressed_from_correct(row):
    """Some step matches GT, then the final string does not (e.g. jur -> jub -> jub)."""
    it = row['iters']
    gt = row['gt'].lower()
    if it[-1].lower() == gt:
        return False
    return any(t.lower() == gt for t in it[:-1])


def final_prediction_ok(row):
    gt = row['gt'].lower()
    final = row['iters'][-1].lower()
    if final != gt:
        return False
    if row.get('correct', -1) in (0, 1):
        return int(row['correct']) == 1
    return row.get('pred', '').lower() == gt


def fig4_eligible(row):
    return (
        string_changed(row)
        and not regressed_from_correct(row)
        and final_prediction_ok(row)
    )


def pick_fig4_row(rows, name):
    """One row per benchmark: iter change, no regress-from-correct, final = GT."""
    pool = [r for r in rows if r['dataset'] == name and fig4_eligible(r)]
    if not pool:
        return None
    # Prefer wrong iter-0 → correct final (correction), then lowest index.
    pool.sort(
        key=lambda r: (
            0 if r['iters'][0].lower() != r['gt'].lower() else 1,
            r['index'],
        ))
    return pool[0]


def count_fig4_eligible(rows, name):
    return sum(1 for r in rows if r['dataset'] == name and fig4_eligible(r))


def _edit_distance(a: str, b: str) -> int:
    """Levenshtein distance (lowercase)."""
    a, b = a.lower(), b.lower()
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            ins = prev[j] + 1
            delete = cur[j - 1] + 1
            sub = prev[j - 1] + (ca != cb)
            cur.append(min(ins, delete, sub))
        prev = cur
    return prev[-1]


def closer_to_gt(new: str, old: str, gt: str) -> bool:
    """True when *new* is strictly nearer to *gt* than *old* (edit distance)."""
    return _edit_distance(new, gt) < _edit_distance(old, gt)


def iter_step_label(new: str, old: str, gt: str) -> str:
    if new == old:
        return 'unchanged'
    return 'correction' if closer_to_gt(new, old, gt) else 'iter. change'


def draw_fig2(out_dir, rows):
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    (ax1, ax2), (ax3, ax4) = axes
    x = ITERS / 1000

    ax1.plot(x, ALPHA_MEAN, 'o-', color=C_ALPHA, lw=2.2, ms=4.5, label=r'$\alpha$ mean')
    ax1.fill_between(x, ALPHA_MEAN - ALPHA_STD, ALPHA_MEAN + ALPHA_STD, color=C_ALPHA, alpha=0.15)
    ax1.plot(x, BETA_MEAN, 's-', color=C_BETA, lw=2.2, ms=4.5, label=r'$\beta$ (conditioning score)')
    ax1.fill_between(x, BETA_MEAN - BETA_STD, BETA_MEAN + BETA_STD, color=C_BETA, alpha=0.15)
    ax1.plot(x, DELTA_MEAN, '^-', color=C_DELTA, lw=2.2, ms=4.5, label=r'$\delta$ (residual scaling)')
    ax1.fill_between(x, DELTA_MEAN - DELTA_STD, DELTA_MEAN + DELTA_STD, color=C_DELTA, alpha=0.15)
    ax1.set_xlabel('Training iterations (x 1000)')
    ax1.set_ylabel('Gate value')
    ax1.set_title('(a) Gate signal during training', fontweight='bold')
    ax1.legend(loc='center right', fontsize=8, framealpha=0.9)
    ax1.set_ylim(0, 0.65)
    ax1.set_xlim(-0.5, 21)
    ax1.grid(True, alpha=0.25)

    ax2.plot(x[1:], VAL_ACC[1:], 'o-', color=C_ALPHA, lw=2.5, ms=5, label='Logged accuracy, every 2K')
    ax2.scatter([17], [94.1], s=42, color=C_RED, zorder=5, label='Logged maximum')
    ax2.annotate('17K, 94.1%', xy=(17, 94.1), xytext=(10.5, 93.15),
                 fontsize=8.5, color=C_RED, ha='center',
                 arrowprops=dict(arrowstyle='->', color=C_RED, lw=1.2))
    ax2.set_xlabel('Training iterations (x 1000)')
    ax2.set_ylabel('Accuracy on the six test sets (%)')
    ax2.set_title('(b) Logged selection accuracy', fontweight='bold')
    ax2.legend(loc='lower right', fontsize=8)
    ax2.set_xlim(-0.5, 21)
    ax2.set_ylim(91.0, 95.0)
    ax2.yaxis.set_major_locator(ticker.MultipleLocator(0.5))
    ax2.grid(True, alpha=0.3)
    ax2.text(0.02, 0.05, '94.05% is 0.94054 to two decimals.\nIt is not a separate point.',
             transform=ax2.transAxes, fontsize=7.5, color=C_GREY)

    xpos = np.arange(len(DATASETS))
    w = 0.30
    ax3.bar(xpos - w / 2, BASELINE_PT, w, color=C_BASE, edgecolor='white', label='MVLT')
    ax3.bar(xpos + w / 2, CASCADE_PT, w, color=C_ALPHA, edgecolor='white', label='MVLT+CASCADE')
    for i, (b, c) in enumerate(zip(BASELINE_PT, CASCADE_PT)):
        d = c - b
        ax3.text(xpos[i] + w / 2, c + (0.6 if d > 0 else -1.1), f'{d:+.2f}',
                 ha='center', fontsize=7.5, color=C_GREEN if d > 0 else C_RED, weight='bold')
    ax3.set_xticks(xpos)
    ax3.set_xticklabels(DATASETS, fontsize=9)
    ax3.set_ylabel('Word accuracy (%)')
    ax3.set_title('(c) Six-benchmark accuracy', fontweight='bold')
    ax3.legend(fontsize=8, loc='lower right')
    ax3.set_ylim(84, 102)
    ax3.grid(True, axis='y', alpha=0.25)

    if rows is None:
        ax4.text(0.5, 0.5, 'per_image.npz was not provided', ha='center', va='center')
        ax4.set_axis_off()
    else:
        alpha = np.array([r['alpha'] for r in rows])
        beta = np.array([r['beta'] for r in rows])
        r_value = pearson(alpha, beta)
        for name, color in DATASET_COLORS.items():
            mask = np.array([r['dataset'] == name for r in rows])
            ax4.scatter(alpha[mask], beta[mask], s=8, alpha=0.35, c=color,
                        label=name.replace('_3000', '').replace('_857', '').replace('_1811', ''),
                        linewidths=0)
        ax4.set_xlabel(r'$\alpha$')
        ax4.set_ylabel(r'$\beta$ (conditioning score)')
        ax4.set_title(f'(d) Test set at the 17K checkpoint, r={r_value:.2f}', fontweight='bold')
        ax4.legend(fontsize=7, markerscale=2, framealpha=0.9)
        ax4.grid(True, alpha=0.25)
    fig.tight_layout()
    save(fig, out_dir, 'fig2')


def tensor_to_uint8(img):
    arr = img.detach().float().permute(1, 2, 0).numpy()
    return ((arr + 1.0) * 127.5).clip(0, 255).astype(np.uint8)


def image_loader(data_path):
    import dataset as dataset_mod
    cache = {}

    class Opt:
        eval = True
        sensitive = False
        label_max_length = 25
        imgH = 112
        imgW = 448
        character = '0123456789abcdefghijklmnopqrstuvwxyz'

    def fetch(name, index):
        if name not in cache:
            root = os.path.join(data_path, name)
            ds, _log = dataset_mod.hierarchical_dataset(root, Opt(), data_filtering_off=False)
            cache[name] = ds
        img, label = cache[name][index]
        return tensor_to_uint8(img), label

    return fetch


FIG_SELECT_REV = '2025-11-26-regress-filter-v2'
FIG4_STYLE_REV = '2025-11-27-gt-grey-layout'


def _dataset_accent(name: str) -> str:
    return DATASET_COLORS.get(name, C_GREY)


def _fig4_prefix_suffix(pred: str, gt: str):
    """Split *pred* into a GT-matching prefix and the remainder (from first mismatch)."""
    pred_l, gt_l = pred.lower(), gt.lower()
    n = 0
    while n < len(pred_l) and n < len(gt_l) and pred_l[n] == gt_l[n]:
        n += 1
    return pred[:n], pred[n:]


def _fig4_missing_underscores(pred: str, gt: str) -> str:
    """Red '_' for each GT character still missing after a matching shorter *pred*."""
    if len(pred) >= len(gt):
        return ''
    if pred.lower() != gt[: len(pred)].lower():
        return ''
    return '_' * (len(gt) - len(pred))


def _fig4_draw_trajectory(ax, y_anchor, iters, gt: str):
    """Grey GT prefix; red from first wrong char; red '_' for missing tail."""
    tp = dict(fontsize=7.2, fontfamily='sans-serif', fontweight='medium')
    children = []
    for j, text in enumerate(iters):
        if j:
            children.append(TextArea(' → ', textprops={**tp, 'color': C_FIG4_MUTED}))
        prefix, suffix = _fig4_prefix_suffix(text, gt)
        missing = _fig4_missing_underscores(text, gt)
        if prefix:
            children.append(TextArea(prefix, textprops={**tp, 'color': C_FIG4_MUTED}))
        if suffix:
            children.append(TextArea(suffix, textprops={**tp, 'color': C_FIG4_WRONG}))
        if missing:
            children.append(TextArea(missing, textprops={**tp, 'color': C_FIG4_WRONG}))
        if not prefix and not suffix and not missing:
            children.append(TextArea(text, textprops={**tp, 'color': C_FIG4_WRONG}))
    packed = HPacker(children=children, align='baseline', pad=0, sep=2)
    ax.add_artist(AnchoredOffsetbox(
        loc='center',
        child=packed,
        frameon=False,
        pad=0,
        borderpad=0,
        bbox_to_anchor=(0.5, y_anchor),
        bbox_transform=ax.transAxes,
    ))


def _fig4_panel_caption(ax, row):
    """GT (grey bold) + trajectory (mid) + gate line."""
    gt = row['gt']
    y_gt = -0.040
    y_gates = -0.162
    y_traj = (y_gt + y_gates) / 2 - 0.024
    ax.text(
        0.5, y_gt, f'GT  {gt}',
        transform=ax.transAxes, ha='center', va='top',
        fontsize=7.5, color=C_FIG4_MUTED, fontweight='bold')
    _fig4_draw_trajectory(ax, y_traj, row['iters'], gt)
    gates = (
        f'α={row["alpha"]:.3f}   '
        f'β={row["beta"]:.3f}   '
        f'δ={row["delta"]:.3f}'
    )
    ax.text(
        0.5, y_gates, gates,
        transform=ax.transAxes, ha='center', va='top',
        fontsize=7.0, color=C_FIG4_TEXT, fontweight='medium')


def draw_fig4(out_dir, rows, fetch, log):
    picked = []
    for name in DATASET_COLORS:
        row = pick_fig4_row(rows, name)
        if row is not None:
            picked.append(row)
    if len(picked) < 6:
        used = {id(r) for r in picked}
        for row in sorted(rows, key=lambda r: (r['dataset'], r['index'])):
            if id(row) in used or not fig4_eligible(row):
                continue
            picked.append(row)
            used.add(id(row))
            if len(picked) == 6:
                break
    if len(picked) < 6:
        missing = [
            n for n in DATASET_COLORS
            if not any(r['dataset'] == n for r in picked)]
        counts = ', '.join(f'{n}={count_fig4_eligible(rows, n)}' for n in missing)
        raise SystemExit(
            f'Fig. 4: only {len(picked)}/6 panels; missing {missing}. '
            f'Eligible counts: {counts}')
    for row in picked:
        if regressed_from_correct(row) or not final_prediction_ok(row):
            raise SystemExit(
                f"Fig. 4 invariant failed on {row['dataset']}[{row['index']}] "
                f"iters={row['iters']!r} gt={row['gt']!r}")
    print('Fig.4 selection:', [
        f"{r['dataset']}[{r['index']}] {r['iters']}" for r in picked])

    n = len(picked)
    cols = 3
    rows_n = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows_n, cols, figsize=(10.5, 3.05 * rows_n))
    axes = np.atleast_2d(axes)
    fig.patch.set_facecolor('white')
    log.append('Fig. 4 examples (eligible: string change, final=GT, no regress-from-correct)')
    log.append(f'Fig. 4 style rev {FIG4_STYLE_REV}')
    for i, row in enumerate(picked):
        ax = axes[i // cols, i % cols]
        image, label = fetch(row['dataset'], row['index'])
        if label != row['gt']:
            raise SystemExit(
                f"index mismatch on {row['dataset']}[{row['index']}]: "
                f"dataset label {label!r}, record {row['gt']!r}")
        ax.set_facecolor(C_FIG4_PANEL_BG)
        ax.imshow(image, aspect='auto')
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        short = row['dataset'].replace('_3000', '').replace('_857', '').replace('_1811', '')
        ax.set_title(
            short, fontsize=8.5, color=C_FIG4_TEXT, fontweight='normal', pad=10)
        _fig4_panel_caption(ax, row)
        log.append(
            f"  {short}[{row['index']}] gt={row['gt']} iters={row['iters']} "
            f"a={row['alpha']:.5f} b={row['beta']:.5f} d={row['delta']:.5f}")
    for ax in axes.ravel()[n:]:
        ax.set_axis_off()
    fig.tight_layout(h_pad=1.55, w_pad=0.28, rect=(0, 0.01, 1, 0.98))
    save(fig, out_dir, 'fig4')


def draw_fig5(out_dir, rows, fetch, log):
    candidates = [
        r for r in rows
        if r['mvlt_correct'] == 0 and r['correct'] == 1 and string_changed(r)
    ]
    candidates.sort(key=lambda r: (-sum(r['iters'][i] != r['iters'][i - 1] for i in range(1, 3)), -len(r['gt'])))
    if len(candidates) < 2:
        raise SystemExit(f'Fig. 5 needs two corrected cases with a string change, found {len(candidates)}')
    chosen = candidates[:2]
    fig, axes = plt.subplots(2, 4, figsize=(11.2, 3.4))
    titles = ['Input', 'Iter 0', 'Iter 1', 'Iter 2']
    for ci, title in enumerate(titles):
        axes[0, ci].set_title(title, fontsize=9, weight='bold')
    log.append('Fig. 5 examples, iterative gates from per_image.npz')
    for ri, row in enumerate(chosen):
        image, label = fetch(row['dataset'], row['index'])
        if label != row['gt']:
            raise SystemExit(
                f"index mismatch on {row['dataset']}[{row['index']}]: "
                f"dataset label {label!r}, record {row['gt']!r}")
        cells = [(image, f"MVLT: {row['mvlt_pred']}\nGT: {row['gt']}")]
        prev = None
        for s, text in enumerate(row['iters']):
            if prev is None:
                flag = 'unchanged'
            else:
                flag = iter_step_label(text, prev, row['gt'])
            cells.append((
                image,
                f"α={row['ia'][s]:.3f}, β={row['ib'][s]:.3f}, δ={row['idlt'][s]:.3f}\n"
                f"\"{text}\"  {flag}",
            ))
            prev = text
        for ci, (im, text) in enumerate(cells):
            ax = axes[ri, ci]
            ax.imshow(im, aspect='auto')
            ax.set_xticks([])
            ax.set_yticks([])
            color = C_GREEN if text.rstrip().endswith('correction') else C_GREY
            ax.set_xlabel(text, fontsize=7, color=color)
        log.append(
            f"  {row['dataset']}[{row['index']}] mvlt={row['mvlt_pred']} gt={row['gt']} "
            f"iters={row['iters']} "
            f"a={row['ia']} b={row['ib']} d={row['idlt']}")
    fig.tight_layout()
    save(fig, out_dir, 'fig5')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--npz', required=True)
    p.add_argument('--data_path_val', default='./data/evaluation')
    p.add_argument('--output_dir', default='revision_figures')
    args = p.parse_args()
    print(f'draw_response_figures.py (Fig.4 rev {FIG_SELECT_REV})')
    rows = load_records(args.npz)
    log = [f'draw_response_figures Fig.4 selection rev {FIG_SELECT_REV}']
    draw_fig2(args.output_dir, rows)
    fetch = image_loader(args.data_path_val)
    draw_fig4(args.output_dir, rows, fetch, log)
    draw_fig5(args.output_dir, rows, fetch, log)
    path = os.path.join(args.output_dir, 'figure_examples.txt')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(log) + '\n')
    print(f'wrote {path}')


if __name__ == '__main__':
    main()
