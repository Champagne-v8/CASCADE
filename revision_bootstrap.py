#!/usr/bin/env python3
"""E2: bootstrap 95% CI for weighted word accuracy (CASCADE vs MVLT).

Usage:
  python revision_bootstrap.py --npz revision_measure/step1/per_image.npz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

WEIGHTS = {
    'IIIT5k_3000': 3000,
    'SVT': 647,
    'IC13_857': 857,
    'IC15_1811': 1811,
    'SVTP': 645,
    'CUTE80': 288,
}


def weighted_acc(correct_flags: list[int], dataset_names: list[str] | None = None) -> float:
    """Sample-weighted (micro-averaged) accuracy over the 7,248 evaluation images.

    Because per_image.npz already contains n_d rows per dataset d (7,248 total),
    each image has unit weight. Multiplying by WEIGHTS[d] again would weight
    datasets by n_d^2 rather than n_d.
    """
    n = len(correct_flags)
    return sum(correct_flags) / n if n else 0.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--npz', required=True)
    p.add_argument('--n_boot', type=int, default=5000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', default='')
    args = p.parse_args()

    data = np.load(args.npz, allow_pickle=True)
    if 'correct' not in data or 'mvlt_correct' not in data or 'dataset' not in data:
        raise SystemExit('npz must contain correct, mvlt_correct, dataset (from revision_forward.py)')
    c_ok = data['correct'].astype(np.int32)
    m_ok = data['mvlt_correct'].astype(np.int32)
    if (m_ok < 0).any():
        raise SystemExit('npz missing mvlt pairing; re-run revision_forward with --mvlt')
    datasets = [str(x) for x in data['dataset']]

    rng = np.random.default_rng(args.seed)
    n = len(c_ok)
    diffs = []
    for _ in range(args.n_boot):
        idx = rng.integers(0, n, size=n)
        acc_c = weighted_acc(c_ok[idx].tolist(), [datasets[i] for i in idx])
        acc_m = weighted_acc(m_ok[idx].tolist(), [datasets[i] for i in idx])
        diffs.append((acc_c - acc_m) * 100.0)

    diffs = np.array(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    obs = weighted_acc(c_ok.tolist(), datasets) - weighted_acc(m_ok.tolist(), datasets)
    obs_pp = obs * 100.0

    lines = [
        f'n_images={n}  bootstrap={args.n_boot}',
        f'observed weighted gain (pp): {obs_pp:.4f}',
        f'95% CI for gain (pp): [{lo:.4f}, {hi:.4f}]',
    ]
    text = '\n'.join(lines) + '\n'
    print(text)
    out = Path(args.out) if args.out else Path(args.npz).with_name('bootstrap_ci.txt')
    out.write_text(text, encoding='utf-8')
    print(f'wrote {out}')


if __name__ == '__main__':
    main()