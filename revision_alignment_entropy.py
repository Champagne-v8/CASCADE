#!/usr/bin/env python3
"""Eq. (6) alignment weights: entropy, normalized entropy, and KL to uniform.

Run on the six-benchmark test split with the Table~1 CASCADE checkpoint::

  python revision_alignment_entropy.py \\
    --cascade output/step1_full/checkpoint-best.pth \\
    --output_dir revision_measure/E7

  # Or pass a run directory; the script prefers checkpoint-best.pth::
  python revision_alignment_entropy.py --cascade output/step1_full

Writes ``alignment_entropy.txt`` and ``alignment_entropy_snippet.tex`` (paste into Table R4-5.5).
"""

import argparse
import math
import os
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import util.token_converter as token_converter
from checkpoint_gate_compat import extract_model_state
from dataset import AlignCollate, hierarchical_dataset
from revision_forward import EXPECTED, build_cascade, load_state


def entropy_kl(p: torch.Tensor, eps: float = 1e-12):
    """p: [..., N] probability vector along last dim."""
    n = p.shape[-1]
    log_n = math.log(n)
    p = p.clamp_min(eps)
    h = -(p * p.log()).sum(dim=-1)
    h_norm = h / log_n
    kl = log_n - h
    return h, h_norm, kl


def weights_from_attn(attn_v2t: torch.Tensor, mode: str) -> torch.Tensor:
    """attn_v2t [B, L_v, L_t] -> p [B, L_t, L_v]."""
    rows = attn_v2t.transpose(1, 2).float()
    if mode == 'softmax':
        return F.softmax(rows, dim=-1)
    return rows / (rows.sum(dim=-1, keepdim=True) + 1e-8)


def summarize_block(name: str, h: np.ndarray, hn: np.ndarray, kl: np.ndarray) -> str:
    def pct(x, q):
        return float(np.percentile(x, q)) if x.size else float('nan')

    return '\n'.join([
        f'[{name}]',
        f'  count={h.size}',
        f'  H mean={h.mean():.4f}  median={np.median(h):.4f}  p10={pct(h, 10):.4f}  p90={pct(h, 90):.4f}',
        f'  H_norm mean={hn.mean():.4f}  median={np.median(hn):.4f}',
        f'  D_KL mean={kl.mean():.4f}  median={np.median(kl):.4f}',
        '',
    ])


_CASCADE_SEARCH_DIRS = (
    'output/step1_full',
    'output/multiseed/seed_0',
    'output/cascade',
)


def resolve_cascade_checkpoint(cascade_arg: str) -> str:
    """``cascade_arg`` may be a .pth file or a training output directory."""
    p = Path(cascade_arg).expanduser()
    if p.is_file() and p.suffix == '.pth':
        return str(p.resolve())

    if p.is_dir():
        for name in ('checkpoint-best.pth', 'checkpoint-19999.pth', 'checkpoint-17000.pth'):
            cand = p / name
            if cand.is_file():
                return str(cand.resolve())
        numbered = sorted(
            p.glob('checkpoint-*.pth'),
            key=lambda x: int(m.group(1)) if (m := re.search(r'checkpoint-(\d+)\.pth$', x.name)) else -1,
            reverse=True,
        )
        if numbered:
            return str(numbered[0].resolve())

    if not cascade_arg:
        for d in _CASCADE_SEARCH_DIRS:
            try:
                return resolve_cascade_checkpoint(d)
            except FileNotFoundError:
                continue

    hint = []
    if p.is_dir():
        hint = [x.name for x in sorted(p.glob('*.pth'))[:12]]
    elif p.parent.is_dir():
        hint = [x.name for x in sorted(p.parent.glob('*.pth'))[:12]]
    msg = f'CASCADE checkpoint not found: {cascade_arg!r}'
    if hint:
        msg += f'\n  .pth files here: {", ".join(hint)}'
    msg += (
        '\n  Typical paths: output/step1_full/checkpoint-best.pth'
        '\n  List runs: ls output/step1_full/*.pth'
        '\n  Best iter: python revision_checkpoint.py --log output/step1_full/log.txt'
    )
    raise FileNotFoundError(msg)


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--cascade', default='',
                   help='checkpoint .pth or run dir (default: auto under output/step1_full)')
    p.add_argument('--data_path_val', default='./data/evaluation')
    p.add_argument('--output_dir', default='revision_measure/E7')
    p.add_argument('--batch_size', default=32, type=int)
    p.add_argument('--num_workers', default=0, type=int)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--imgH', default=112, type=int)
    p.add_argument('--imgW', default=448, type=int)
    p.add_argument('--label_max_length', default=25, type=int)
    p.add_argument('--character', default='0123456789abcdefghijklmnopqrstuvwxyz')
    p.add_argument('--iter_correct', default=3, type=int)
    p.add_argument('--align_renorm', default='l1', choices=['l1', 'softmax'],
                   help='Checkpoint training setting (default l1 = shipped).')
    return p.parse_args()


def main():
    args = get_args()
    ckpt_path = resolve_cascade_checkpoint(args.cascade or '')
    args.cascade = ckpt_path
    print(f'Using checkpoint: {ckpt_path}')
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device)
    args.eval = True
    args.sensitive = False
    args.data_filtering_off = False
    converter = token_converter.TokenLabelConverter(args)
    collate = AlignCollate(imgH=args.imgH, imgW=args.imgW, opt=args, is_eval=True)

    ckpt = torch.load(args.cascade, map_location='cpu')
    state = extract_model_state(ckpt)
    global_scalar = any('g_raw_alpha' in k for k in state)
    model = build_cascade(args, global_scalar_gates=global_scalar,
                          align_renorm=args.align_renorm).to(device).eval()
    load_state(model, args.cascade, ckpt=ckpt)

    h_l1, hn_l1, kl_l1 = [], [], []
    h_soft, hn_soft, kl_soft = [], [], []
    n_tokens = None
    iter_key = f'iterative_{args.iter_correct - 1}'

    with torch.no_grad():
        for name, n_exp in EXPECTED:
            root = os.path.join(args.data_path_val, name)
            dataset, _ = hierarchical_dataset(root=root, opt=args, data_filtering_off=False)
            if len(dataset) != n_exp:
                raise SystemExit(f'{name}: expected {n_exp}, got {len(dataset)}')
            loader = torch.utils.data.DataLoader(
                dataset, batch_size=args.batch_size, shuffle=False,
                num_workers=args.num_workers, collate_fn=collate, pin_memory=True)
            for images, labels, _wm in loader:
                images = images.to(device)
                target = torch.zeros(
                    images.shape[0], converter.batch_max_length,
                    dtype=torch.long, device=device)
                target[:, 0] = converter.dict[converter.GO]
                _ = model(images, target)
                info = model.get_last_gate_info()
                block = info.get(iter_key) or info.get('decoder') or {}
                attn = block.get('attn_v2t')
                if attn is None:
                    continue
                if n_tokens is None:
                    n_tokens = attn.shape[1]
                for mode, buckets in (('l1', (h_l1, hn_l1, kl_l1)),
                                      ('softmax', (h_soft, hn_soft, kl_soft))):
                    p = weights_from_attn(attn, mode)
                    h, hn, kl = entropy_kl(p)
                    buckets[0].extend(h.cpu().numpy().ravel().tolist())
                    buckets[1].extend(hn.cpu().numpy().ravel().tolist())
                    buckets[2].extend(kl.cpu().numpy().ravel().tolist())

    h_l1 = np.asarray(h_l1)
    hn_l1 = np.asarray(hn_l1)
    kl_l1 = np.asarray(kl_l1)
    h_soft = np.asarray(h_soft)
    hn_soft = np.asarray(hn_soft)
    kl_soft = np.asarray(kl_soft)
    log_n = math.log(n_tokens or 196)

    report = [
        f'checkpoint={args.cascade}',
        f'align_renorm_forward={args.align_renorm}',
        f'iter_block={iter_key}',
        f'visual_tokens_N={n_tokens or 196}',
        f'H_uniform={log_n:.6f}',
        '',
        summarize_block('L1 row-normalization (deployed)', h_l1, hn_l1, kl_l1),
        summarize_block('Counterfactual 2nd softmax (same M^T rows)', h_soft, hn_soft, kl_soft),
    ]
    text = '\n'.join(report)
    out_txt = os.path.join(args.output_dir, 'alignment_entropy.txt')
    with open(out_txt, 'w', encoding='utf-8') as f:
        f.write(text)
    snippet = os.path.join(args.output_dir, 'alignment_entropy_snippet.tex')
    with open(snippet, 'w', encoding='utf-8') as f:
        f.write(
            f'% Paste into Table R4-5.5 (means over all char positions, test_full)\n'
            f'% L1: H={h_l1.mean():.3f} H_norm={hn_l1.mean():.3f} D_KL={kl_l1.mean():.3f}\n'
            f'% Counterfactual softmax: H_norm={hn_soft.mean():.3f} D_KL={kl_soft.mean():.3f}\n')
    print(text)
    print(f'Wrote {out_txt}')


if __name__ == '__main__':
    main()