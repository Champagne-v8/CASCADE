#!/usr/bin/env python3
"""One forward pass over the six test sets. No training.

Experiment 1 writes per-image gates from the same forward as the scored
prediction, then the four summaries. Experiment 2 adds the MVLT checkpoint
and the continuity-corrected McNemar statistic.

Word accuracy follows engine_mvlt_cascade.accuracy: the scored logits are
the last iterative step, and LmdbDataset lowercases labels when --sensitive
is off. The script stops before the quintile table if the six folders are
not 3000, 647, 857, 1811, 645 and 288 images.
"""

import argparse
import os
from math import erfc, sqrt
from pathlib import Path

import numpy as np
import torch

import models_mvlt_cascade
import models_mvlt_finetune
from checkpoint_gate_compat import extract_model_state
import util.token_converter as token_converter
from dataset import AlignCollate, hierarchical_dataset

EXPECTED = [
    ('IIIT5k_3000', 3000),
    ('SVT', 647),
    ('IC13_857', 857),
    ('IC15_1811', 1811),
    ('SVTP', 645),
    ('CUTE80', 288),
]
def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--cascade', default='', help='Table 1 CASCADE checkpoint')
    p.add_argument('--from_npz', default='', help='Rebuild the report from an existing per_image.npz')
    p.add_argument('--mvlt', default='', help='Table 1 MVLT checkpoint, for McNemar')
    p.add_argument('--data_path_val', default='./data/evaluation')
    p.add_argument('--output_dir', default='revision_measure')
    p.add_argument('--batch_size', default=32, type=int)
    p.add_argument('--num_workers', default=0, type=int)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--imgH', default=112, type=int)
    p.add_argument('--imgW', default=448, type=int)
    p.add_argument('--label_max_length', default=25, type=int)
    p.add_argument('--character', default='0123456789abcdefghijklmnopqrstuvwxyz')
    p.add_argument('--iter_correct', default=3, type=int)
    return p.parse_args()


def load_state(model, path, ckpt=None):
    if ckpt is None:
        ckpt = torch.load(path, map_location='cpu')
    state = ckpt.get('model', ckpt)
    if any(k.startswith('module.') for k in state):
        state = {k.replace('module.', '', 1): v for k, v in state.items()}
    model.load_state_dict(state, strict=False)
    return ckpt


def decode_batch(logits, converter, device):
    """Same truncation as engine_mvlt_cascade.accuracy."""
    batch = logits.shape[0]
    _, index = logits.topk(1, dim=-1, largest=True, sorted=True)
    index = index.view(batch, converter.batch_max_length)
    length = torch.IntTensor([converter.batch_max_length - 1] * batch).to(device)
    texts = converter.decode(index[:, 1:], length)
    out = []
    for pred in texts:
        eos = pred.find('[s]')
        out.append(pred[:eos])
    return out, index


def length_norm_confidence(logits, index):
    """exp(mean log-prob of the predicted tokens, including the EOS token)."""
    logp = torch.log_softmax(logits.float(), dim=-1)
    conf = []
    eos_id = 1  # [GO]=0, [s]=1 in TokenLabelConverter
    for b in range(logits.shape[0]):
        chosen = []
        for t in range(1, index.shape[1]):
            tok = int(index[b, t])
            chosen.append(logp[b, t, tok])
            if tok == eos_id:
                break
        if chosen:
            conf.append(float(torch.exp(torch.stack(chosen).mean())))
        else:
            conf.append(float('nan'))
    return conf


def laplacian_variance(images):
    """Variance of the Laplacian of the grayscale model input. Smaller is blurrier."""
    x = images.detach().float()
    gray = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
    gray = (gray + 1.0) * 127.5
    kernel = gray.new_tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]]).view(1, 1, 3, 3)
    lap = torch.nn.functional.conv2d(gray.unsqueeze(1), kernel, padding=1)
    return lap.var(dim=(1, 2, 3)).cpu().numpy()


def gate_from_last_iter(model, batch):
    info = model.get_last_gate_info()
    key = f'iterative_{model.iter_correct - 1}'
    src = info.get(key) or info.get('decoder') or {}
    out = {}
    for name in ('alpha', 'beta', 'delta'):
        value = src.get(name)
        if torch.is_tensor(value):
            flat = value.detach().float().reshape(batch, -1).mean(dim=1)
            out[name] = flat.cpu().numpy()
        else:
            out[name] = np.full(batch, np.nan)
    steps = []
    for i in range(3):
        block = info.get(f'iterative_{i}', {})
        one = {}
        for name in ('alpha', 'beta', 'delta'):
            value = block.get(name)
            if torch.is_tensor(value):
                one[name] = value.detach().float().reshape(batch, -1).mean(dim=1).cpu().numpy()
            else:
                one[name] = np.full(batch, np.nan)
        steps.append(one)
    return out, steps


def rankdata(values):
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind='mergesort')
    ranks = np.empty(len(values), dtype=np.float64)
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and values[order[j + 1]] == values[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def spearman(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    n = int(mask.sum())
    if n < 3:
        return float('nan'), n
    rx = rankdata(x[mask])
    ry = rankdata(y[mask])
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    den = np.sqrt((rx * rx).sum() * (ry * ry).sum())
    if den == 0:
        return float('nan'), n
    return float((rx * ry).sum() / den), n


def build_cascade(args, global_scalar_gates=False, align_renorm='l1'):
    nclass = len(args.character) + 2
    model = models_mvlt_cascade.mvlt_vit_base_patch16_cascade(
        img_size=(args.imgH, args.imgW),
        txt_max_len=args.label_max_length + 2,
        num_char_class=nclass,
        iter_correct=args.iter_correct,
        iter_train=4,
        use_cascade=True,
        cascade_position='both',
        use_cross_attention=True,
        use_difficulty_estimator=True,
        use_delta_refinement=True,
        global_scalar_gates=global_scalar_gates,
        align_renorm=align_renorm,
    )
    return model


def build_mvlt(args):
    nclass = len(args.character) + 2
    return models_mvlt_finetune.mvlt_vit_base_patch16_dec512d4b(
        img_size=(args.imgH, args.imgW),
        txt_max_len=args.label_max_length + 2,
        num_char_class=nclass,
        iter_correct=args.iter_correct,
    )


def run_model(model, loader, converter, device, kind):
    rows = []
    offset = 0
    for images, labels, _word_mask in loader:
        images = images.to(device, non_blocking=True)
        target = torch.zeros(images.shape[0], converter.batch_max_length, dtype=torch.long, device=device)
        target[:, 0] = converter.dict[converter.GO]
        preds, preds_iter = model(images, target)
        scored = preds_iter[-1] if len(preds_iter) else preds
        texts, index = decode_batch(scored, converter, device)
        conf = length_norm_confidence(scored, index)
        sharp = laplacian_variance(images)
        gates, steps = (None, None)
        iter_text = []
        if kind == 'cascade':
            gates, steps = gate_from_last_iter(model, images.shape[0])
            for step_logits in preds_iter[:3]:
                step_text, _ = decode_batch(step_logits, converter, device)
                iter_text.append(step_text)
        for i, (gt, pred) in enumerate(zip(labels, texts)):
            item = {
                'gt': gt,
                'pred': pred,
                'correct': int(pred == gt),
                'confidence': conf[i],
                'sharpness': float(sharp[i]),
            }
            if kind == 'cascade':
                item.update({
                    'alpha': float(gates['alpha'][i]),
                    'beta': float(gates['beta'][i]),
                    'delta': float(gates['delta'][i]),
                })
                for s in range(3):
                    item[f'iter{s}'] = iter_text[s][i] if s < len(iter_text) else ''
                    for name in ('alpha', 'beta', 'delta'):
                        item[f'iter{s}_{name}'] = float(steps[s][name][i]) if s < len(steps) else float('nan')
            rows.append(item)
        offset += images.shape[0]
    return rows


def weighted_acc(parts):
    correct = sum(int(r['correct']) for rows in parts.values() for r in rows)
    total = sum(len(rows) for rows in parts.values())
    return correct / total if total else float('nan'), correct, total


def mcnemar(b, c):
    if b + c == 0:
        return float('nan'), float('nan')
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    # chi-square survival with 1 degree of freedom
    p = erfc(sqrt(stat / 2.0))
    return stat, p


def parts_from_npz(npz_path):
    data = np.load(npz_path, allow_pickle=True)
    names = [str(x) for x in data['dataset']]
    mvlt_correct = data['mvlt_correct'] if 'mvlt_correct' in data.files else None
    has_mvlt = mvlt_correct is not None and np.any(mvlt_correct >= 0)
    cascade_parts = {name: [] for name, _ in EXPECTED}
    mvlt_parts = {name: [] for name, _ in EXPECTED} if has_mvlt else None
    for i, name in enumerate(names):
        if name not in cascade_parts:
            raise SystemExit(f'unexpected dataset name in npz: {name}')
        cascade_parts[name].append({
            'correct': int(data['correct'][i]),
            'alpha': float(data['alpha'][i]),
            'beta': float(data['beta'][i]),
            'delta': float(data['delta'][i]),
            'confidence': float(data['confidence'][i]),
            'sharpness': float(data['sharpness'][i]),
        })
        if has_mvlt:
            mvlt_parts[name].append({'correct': int(mvlt_correct[i])})
    return cascade_parts, mvlt_parts


def write_report(path, cascade_parts, mvlt_parts):
    path = Path(path)
    lines = []
    acc, n_correct, n = weighted_acc(cascade_parts)
    lines.append(f'CASCADE weighted accuracy {acc:.5f}  ({n_correct}/{n})')
    lines.append(f'Table 1 target 0.94050 prints as 94.05% at two decimals: {round(acc * 100, 2) == 94.05}')
    lines.append('')
    lines.append('Counts')
    for name, expect in EXPECTED:
        got = len(cascade_parts[name])
        lines.append(f'  {name}: {got}  expected {expect}')
    counts_ok = all(len(cascade_parts[name]) == expect for name, expect in EXPECTED)
    if not counts_ok:
        lines.append('Counts do not match 7248. Quintiles were not written.')
        path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        return False

    rows = [r for name, _ in EXPECTED for r in cascade_parts[name]]
    beta = np.array([r['beta'] for r in rows])
    alpha = np.array([r['alpha'] for r in rows])
    delta = np.array([r['delta'] for r in rows])
    correct = np.array([r['correct'] for r in rows])
    sharp = np.array([r['sharpness'] for r in rows])
    conf = np.array([r['confidence'] for r in rows])
    order = np.argsort(beta, kind='mergesort')
    parts = np.array_split(order, 5)

    lines.append('')
    lines.append('Beta quintiles (equal count, low beta first)')
    lines.append('quintile\tword_acc\tmean_alpha\tmean_delta\tn\tmean_confidence')
    q_acc = []
    for i, idx in enumerate(parts, start=1):
        word = correct[idx].mean()
        q_acc.append(word)
        lines.append(
            f'Q{i}\t{word:.5f}\t{alpha[idx].mean():.5f}\t{delta[idx].mean():.5f}\t'
            f'{len(idx)}\t{np.nanmean(conf[idx]):.5f}'
        )
    falls = all(q_acc[i] >= q_acc[i + 1] for i in range(4))
    lines.append('')
    if falls and q_acc[0] > q_acc[-1]:
        lines.append('Word accuracy falls from Q1 to Q5. A qualified use of difficulty is available for beta.')
    else:
        lines.append('Word accuracy does not fall from low beta to high beta. Keep the name learned conditioning score.')
        lines.append('Do not write "We have shown". Interpretability stays with alpha and delta in Eq. (10).')

    lines.append('')
    lines.append('Spearman of beta with is_wrong, inside each dataset (R4-5.7 / E3)')
    for name, _ in EXPECTED:
        block = cascade_parts[name]
        rho, used = spearman(
            [r['beta'] for r in block],
            [1 - r['correct'] for r in block],
        )
        lines.append(f'  {name}: rho_beta_wrong={rho:.5f}  n={used}')
    lines.append('')
    lines.append('Spearman of alpha with is_wrong, inside each dataset')
    for name, _ in EXPECTED:
        block = cascade_parts[name]
        rho, used = spearman(
            [r['alpha'] for r in block],
            [1 - r['correct'] for r in block],
        )
        lines.append(f'  {name}: rho_alpha_wrong={rho:.5f}  n={used}')

    def group_line(title, chosen):
        if not chosen:
            lines.append(f'{title}: n=0')
            return
        lines.append(
            f'{title}: n={len(chosen)}  '
            f'alpha={np.mean([r["alpha"] for r in chosen]):.5f}  '
            f'beta={np.mean([r["beta"] for r in chosen]):.5f}  '
            f'delta={np.mean([r["delta"] for r in chosen]):.5f}'
        )

    lines.append('')
    group_line('CASCADE correct', [r for r in rows if r['correct'] == 1])
    group_line('CASCADE wrong', [r for r in rows if r['correct'] == 0])
    if mvlt_parts is not None:
        fixed = []
        for name, _ in EXPECTED:
            for c_row, m_row in zip(cascade_parts[name], mvlt_parts[name]):
                if c_row['correct'] == 1 and m_row['correct'] == 0:
                    fixed.append(c_row)
        group_line('MVLT wrong and CASCADE correct', fixed)
        b = len(fixed)
        c = 0
        for name, _ in EXPECTED:
            for c_row, m_row in zip(cascade_parts[name], mvlt_parts[name]):
                if m_row['correct'] == 1 and c_row['correct'] == 0:
                    c += 1
        stat, pval = mcnemar(b, c)
        lines.append('')
        lines.append(f'McNemar b (CASCADE only) = {b}')
        lines.append(f'McNemar c (MVLT only) = {c}')
        lines.append(f'statistic (|b-c|-1)^2/(b+c) = {stat:.6f}')
        lines.append(f'p (chi-square df=1) = {pval:.6g}')
        lines.append('This compares this pair of checkpoints. It is not a multi-seed standard deviation.')

    lines.append('')
    lines.append('Spearman of each gate with Laplacian variance')
    for name, values in (('alpha', alpha), ('beta', beta), ('delta', delta)):
        rho, used = spearman(values, sharp)
        lines.append(f'  {name}: rho={rho:.5f}  n={used}')

    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return True


def main():
    args = get_args()
    os.makedirs(args.output_dir, exist_ok=True)
    if args.from_npz:
        cascade_parts, mvlt_parts = parts_from_npz(args.from_npz)
        report = os.path.join(args.output_dir, 'revision_stats.txt')
        ok = write_report(report, cascade_parts, mvlt_parts)
        print(f'wrote {report}')
        if not ok:
            raise SystemExit(2)
        return
    if not args.cascade:
        raise SystemExit('--cascade is required unless --from_npz is set')
    device = torch.device(args.device)
    args.eval = True
    args.sensitive = False
    args.data_filtering_off = False
    converter = token_converter.TokenLabelConverter(args)
    collate = AlignCollate(imgH=args.imgH, imgW=args.imgW, opt=args, is_eval=True)

    ckpt = torch.load(args.cascade, map_location='cpu')
    ckpt_state = extract_model_state(ckpt)
    global_scalar = any('g_raw_alpha' in k for k in ckpt_state)
    cascade = build_cascade(
        args, global_scalar_gates=global_scalar,
    ).to(device).eval()
    load_state(cascade, args.cascade, ckpt=ckpt)
    mvlt = None
    if args.mvlt:
        mvlt = build_mvlt(args).to(device).eval()
        load_state(mvlt, args.mvlt)

    cascade_parts = {}
    mvlt_parts = {} if mvlt is not None else None
    for name, _expect in EXPECTED:
        root = os.path.join(args.data_path_val, name)
        dataset, _log = hierarchical_dataset(root=root, opt=args, data_filtering_off=False)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=args.batch_size, shuffle=False,
            sampler=torch.utils.data.SequentialSampler(dataset),
            num_workers=args.num_workers, collate_fn=collate,
            pin_memory=True, drop_last=False,
        )
        with torch.no_grad():
            cascade_parts[name] = run_model(cascade, loader, converter, device, 'cascade')
            if mvlt is not None:
                mvlt_parts[name] = run_model(mvlt, loader, converter, device, 'mvlt')
        print(f'{name}: {len(cascade_parts[name])}')

    flat = []
    for name, _expect in EXPECTED:
        for i, row in enumerate(cascade_parts[name]):
            row = dict(row)
            row['dataset'] = name
            row['index'] = i
            if mvlt_parts is not None:
                row['mvlt_correct'] = mvlt_parts[name][i]['correct']
                row['mvlt_pred'] = mvlt_parts[name][i]['pred']
            flat.append(row)

    np.savez(
        os.path.join(args.output_dir, 'per_image.npz'),
        dataset=np.array([r['dataset'] for r in flat], dtype=object),
        index=np.array([r['index'] for r in flat]),
        correct=np.array([r['correct'] for r in flat]),
        alpha=np.array([r['alpha'] for r in flat]),
        beta=np.array([r['beta'] for r in flat]),
        delta=np.array([r['delta'] for r in flat]),
        confidence=np.array([r['confidence'] for r in flat]),
        sharpness=np.array([r['sharpness'] for r in flat]),
        pred=np.array([r['pred'] for r in flat], dtype=object),
        gt=np.array([r['gt'] for r in flat], dtype=object),
        iter0=np.array([r['iter0'] for r in flat], dtype=object),
        iter1=np.array([r['iter1'] for r in flat], dtype=object),
        iter2=np.array([r['iter2'] for r in flat], dtype=object),
        iter_alpha=np.stack([np.array([r[f'iter{s}_alpha'] for r in flat]) for s in range(3)]),
        iter_beta=np.stack([np.array([r[f'iter{s}_beta'] for r in flat]) for s in range(3)]),
        iter_delta=np.stack([np.array([r[f'iter{s}_delta'] for r in flat]) for s in range(3)]),
        mvlt_correct=np.array([r.get('mvlt_correct', -1) for r in flat]),
        mvlt_pred=np.array([r.get('mvlt_pred', '') for r in flat], dtype=object),
    )
    report = os.path.join(args.output_dir, 'revision_stats.txt')
    ok = write_report(report, cascade_parts, mvlt_parts)
    print(f'wrote {report}')
    if not ok:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
