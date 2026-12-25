#!/usr/bin/env python3
# ============================================================================
# CASCADE 门控数据采集脚本
#
# 用途: 在 6 个基准数据集上运行推理，收集每个样本的 α (视觉信赖度)
#       和 β (场景难度) 值，保存为 NPZ 文件供可视化使用。
#
# 用法:
#   python collect_gate_data.py \
#       --model mvlt_vit_base_patch16_cascade \
#       --resume output/cascade/checkpoint-best.pth \
#       --output cascade_gate_data.npz
#
# 输出文件结构:
#   cascade_gate_data.npz:
#     - alpha:          [N,]  所有样本的 α 值
#     - beta:           [N,]  所有样本的 β 值
#     - dataset_idx:    [N,]  数据集索引 (0=IIIT5k, 1=SVT, ...)
#     - dataset_names:  [6]   数据集名称列表
#     - correct:        [N,]  预测是否正确 (0/1)
# ============================================================================

import argparse
import re
import numpy as np
import os
import sys
from pathlib import Path

import torch
import torch.backends.cudnn as cudnn

import util.misc as misc
import util.token_converter as token_converter
from dataset import hierarchical_dataset, AlignCollate
import models_mvlt_cascade


# ── 数据集配置 ─────────────────────────────────────────────
DATASET_CONFIGS = [
    # (folder_name, display_name, 子文件夹)
    ('IIIT5k_3000', 'IIIT5k',  'IIIT5k_3000'),
    ('SVT',         'SVT',     'SVT'),
    ('IC13_857',    'IC13',    'IC13_857'),
    ('IC15_1811',   'IC15',    'IC15_1811'),
    ('SVTP',        'SVTP',    'SVTP'),
    ('CUTE80',      'CUTE80',  'CUTE80'),
]


def get_args_parser():
    parser = argparse.ArgumentParser(
        'CASCADE Gate Data Collection', add_help=False)

    # 模型
    parser.add_argument('--model', default='mvlt_vit_base_patch16_cascade',
                        type=str, help='Model name')
    parser.add_argument('--imgH', default=112, type=int)
    parser.add_argument('--imgW', default=448, type=int)
    parser.add_argument('--patch_size', default=16, type=int)
    parser.add_argument('--txt_max_len', default=27, type=int)
    parser.add_argument('--num_char_class', default=38, type=int)
    parser.add_argument('--iter_correct', default=3, type=int)
    parser.add_argument('--iter_train', default=4, type=int)

    # CASCADE
    parser.add_argument('--use_cascade', action='store_true', default=True)
    parser.add_argument('--cascade_reduction', default=4, type=int)
    parser.add_argument('--cascade_position', default='both', type=str)
    parser.add_argument('--use_cross_attention', action='store_true', default=True)
    parser.add_argument('--cascade_num_heads', default=8, type=int)
    parser.add_argument('--cascade_attn_dropout', default=0.1, type=float)
    parser.add_argument('--use_difficulty_estimator', action='store_true', default=True)
    parser.add_argument('--use_delta_refinement', action='store_true', default=True)

    # 数据
    parser.add_argument('--data_path', default='./data/training', type=str)
    parser.add_argument('--data_path_val', default='./data/evaluation', type=str)
    parser.add_argument('--label_max_length', default=25, type=int)
    parser.add_argument('--character',
                        default='0123456789abcdefghijklmnopqrstuvwxyz', type=str)
    parser.add_argument('--sensitive', action='store_true')
    parser.add_argument('--data_filtering_off', action='store_true')
    parser.add_argument('--abinet_augment', action='store_true')

    # 其他
    parser.add_argument('--batch_size', default=32, type=int)
    parser.add_argument('--num_workers', default=0, type=int)
    parser.add_argument('--device', default='cuda', type=str)
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--resume', default='', type=str, help='Checkpoint path')
    parser.add_argument('--output', default='cascade_gate_data.npz', type=str)
    parser.add_argument('--pin_mem', action='store_true')
    parser.set_defaults(pin_mem=True)

    # ★ Gate Temperature Override (不重训即可扩展动态范围)
    parser.add_argument('--alpha_temp', type=float, default=1.0,
                        help='Temperature for alpha sigmoid. >1.0 stretches α range')
    parser.add_argument('--alpha_bias', type=float, default=0.0,
                        help='Bias shift for alpha operating point')
    parser.add_argument('--beta_temp', type=float, default=1.0,
                        help='Temperature for beta sigmoid')
    parser.add_argument('--beta_bias', type=float, default=0.0,
                        help='Bias shift for beta operating point')
    parser.add_argument('--delta_temp', type=float, default=1.0,
                        help='Temperature for delta sigmoid')
    parser.add_argument('--delta_bias', type=float, default=0.0,
                        help='Bias shift for delta operating point')

    return parser


def _pearson(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if x.size < 3:
        return float('nan')
    x = x - x.mean()
    y = y - y.mean()
    den = np.sqrt((x * x).sum() * (y * y).sum())
    if den <= 0:
        return float('nan')
    return float((x * y).sum() / den)


def _spearman(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if x.size < 3:
        return float('nan')
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    return _pearson(rx, ry)


def _mean(x, mask):
    if mask.sum() == 0:
        return float('nan')
    return float(np.asarray(x)[mask].mean())


@torch.no_grad()
def collect_gate_data(args):
    """在全部测试数据集上收集 per-sample α, β 值"""
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"[Device] {device}")

    # 随机种子
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cudnn.benchmark = True

    # ── 构建模型 ──────────────────────────────────────────
    import string
    if args.sensitive:
        args.character = string.printable[:-38]

    num_char_class = len(args.character) + 2
    txt_max_len = args.label_max_length + 2

    model = models_mvlt_cascade.__dict__[args.model](
        img_size=(args.imgH, args.imgW),
        txt_max_len=txt_max_len,
        num_char_class=num_char_class,
        iter_correct=args.iter_correct,
        iter_train=args.iter_train,
        use_cascade=args.use_cascade,
        cascade_reduction=args.cascade_reduction,
        cascade_position=args.cascade_position,
        use_cross_attention=args.use_cross_attention,
        use_difficulty_estimator=args.use_difficulty_estimator,
        use_delta_refinement=args.use_delta_refinement,
        cascade_num_heads=args.cascade_num_heads,
        cascade_attn_dropout=args.cascade_attn_dropout,
    )

    # 加载权重
    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu')
        print(f"[Checkpoint] {args.resume}")
        checkpoint_model = checkpoint.get('model', checkpoint)
        msg = model.load_state_dict(checkpoint_model, strict=False)
        print(f"  Missing keys: {len(msg.missing_keys)}")
        print(f"  Unexpected keys: {len(msg.unexpected_keys)}")
    else:
        print("[WARNING] No checkpoint provided, using random weights!")

    # ★ Override gate temperature/bias — α/β/δ 独立控制
    gate_overrides = {
        'alpha_temp': args.alpha_temp, 'alpha_bias': args.alpha_bias,
        'beta_temp':  args.beta_temp,  'beta_bias':  args.beta_bias,
        'delta_temp': args.delta_temp, 'delta_bias': args.delta_bias,
    }
    if any(v != (0.0 if 'bias' in k else 1.0) for k, v in gate_overrides.items()):
        print(f"\n[Gate Override]")
        for k, v in gate_overrides.items():
            print(f"  {k} = {v}")

        for c_name, cascade in [
            ('cascade_decoder', getattr(model, 'cascade_decoder', None)),
            ('cascade_iterative', getattr(model, 'cascade_iterative', None)),
        ]:
            if cascade is None:
                continue
            for param_name, value in gate_overrides.items():
                if hasattr(cascade, param_name):
                    param = getattr(cascade, param_name)
                    param.data.fill_(value)
            print(f"  [{c_name}] override applied")

    # ★ 诊断模式: 显示 pre-sigmoid 统计 (帮助校准 temp/bias)
    print(f"\n[Gate Diag] 当前门控参数 (sigmoid(temp * raw + bias)):")
    for cascade_name in ['cascade_decoder', 'cascade_iterative']:
        cascade = getattr(model, cascade_name, None)
        if cascade is None:
            continue
        print(f"  [{cascade_name}]:")
        for p in ['alpha_temp', 'alpha_bias', 'beta_temp', 'beta_bias',
                  'delta_temp', 'delta_bias']:
            val = getattr(cascade, p).item() if hasattr(cascade, p) else 'N/A'
            print(f"    {p} = {val}")

    model.to(device)
    model.eval()

    converter = token_converter.TokenLabelConverter(args)

    # ── 收集数据 ──────────────────────────────────────────
    all_alpha = []
    all_beta = []
    all_delta = []
    all_conf = []
    all_raw_alpha = []
    all_raw_beta = []
    all_dataset_idx = []
    all_correct = []
    dataset_names = []

    args.eval = True

    for idx, (folder_name, display_name, subfolder) in enumerate(DATASET_CONFIGS):
        print(f"\n{'='*60}")
        print(f"[{display_name}] Loading from {args.data_path_val}/{subfolder} ...")

        # 检查路径是否存在
        eval_path = os.path.join(args.data_path_val, subfolder)
        if not os.path.exists(eval_path):
            print(f"  [SKIP] Path not found: {eval_path}")
            continue

        dataset_names.append(display_name)

        # 构建单数据集 DataLoader
        try:
            ds, _ = hierarchical_dataset(
                root=args.data_path_val, opt=args,
                data_filtering_off=True, global_rank=0,
                select_data=subfolder.replace('_', '-'))
        except Exception:
            # 备选: 直接以文件夹名加载
            try:
                ds, _ = hierarchical_dataset(
                    root=eval_path, opt=args,
                    data_filtering_off=True, global_rank=0)
            except Exception as e:
                print(f"  [ERROR] Failed to load dataset: {e}")
                dataset_names.pop()
                continue

        sampler = torch.utils.data.SequentialSampler(ds)
        collate = AlignCollate(
            imgH=args.imgH, imgW=args.imgW, opt=args, is_eval=True)

        loader = torch.utils.data.DataLoader(
            ds, sampler=sampler,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            collate_fn=collate,
            pin_memory=args.pin_mem,
            drop_last=False)

        n_samples = 0
        n_correct = 0

        for images, labels, _ in loader:
            batch_size = images.size(0)
            images = images.to(device)
            target = converter.encode(labels)

            with torch.cuda.amp.autocast():
                preds, preds_iter_list = model(images, target)

            # 与词准确率一致: 有迭代修正时用最后一轮预测
            if args.iter_correct > 0 and len(preds_iter_list) > 0:
                pred_logits = preds_iter_list[-1]
            else:
                pred_logits = preds
            conf_batch = torch.softmax(pred_logits, dim=-1).max(dim=-1).values.mean(dim=-1)
            conf_batch = conf_batch.detach().float().cpu().numpy()

            # 提取门控值 (含 pre-sigmoid raw 值用于诊断)
            gate_info = model.get_last_gate_info()
            if 'decoder' in gate_info:
                info = gate_info['decoder']
            elif 'iterative_0' in gate_info:
                info = gate_info['iterative_0']
            else:
                info = None

            if info is not None:
                alpha_batch = info['alpha'].detach().float().cpu().numpy().flatten()
                beta_batch = info['beta'].detach().float().cpu().numpy().flatten()
                delta_t = info.get('delta')
                if isinstance(delta_t, torch.Tensor):
                    delta_batch = delta_t.detach().float().cpu().numpy().flatten()
                else:
                    delta_batch = np.full(batch_size, np.nan)
                raw_alpha_t = info.get('raw_alpha', info['alpha'])
                raw_beta_t = info.get('raw_beta', info['beta'])
                raw_alpha_batch = raw_alpha_t.detach().float().cpu().numpy().flatten()
                raw_beta_batch = raw_beta_t.detach().float().cpu().numpy().flatten()
            else:
                print(f"  [WARN] No gate info in batch, using NaN")
                alpha_batch = np.full(batch_size, np.nan)
                beta_batch = np.full(batch_size, np.nan)
                delta_batch = np.full(batch_size, np.nan)
                raw_alpha_batch = np.full(batch_size, np.nan)
                raw_beta_batch = np.full(batch_size, np.nan)

            # 计算正确性
            _, preds_index = pred_logits.topk(1, dim=-1, largest=True, sorted=True)
            preds_index = preds_index.view(-1, converter.batch_max_length)
            length_for_pred = torch.IntTensor(
                [converter.batch_max_length - 1] * batch_size).to(device)
            preds_str = converter.decode(preds_index[:, 1:], length_for_pred)

            for gt, pred in zip(labels, preds_str):
                pred_EOS = pred.find('[s]')
                pred = pred[:pred_EOS] if pred_EOS != -1 else pred
                if args.sensitive:
                    pred = pred.lower()
                    gt = gt.lower()
                    alnum = '0123456789abcdefghijklmnopqrstuvwxyz'
                    pred = re.sub(f'[^{alnum}]', '', pred)
                    gt = re.sub(f'[^{alnum}]', '', gt)
                is_correct = 1 if pred == gt else 0
                all_correct.append(is_correct)
                if is_correct:
                    n_correct += 1

            all_alpha.append(alpha_batch)
            all_beta.append(beta_batch)
            all_delta.append(delta_batch)
            all_conf.append(conf_batch)
            all_raw_alpha.append(raw_alpha_batch)
            all_raw_beta.append(raw_beta_batch)
            all_dataset_idx.append(np.full(batch_size, idx))
            n_samples += batch_size

        acc = n_correct / n_samples * 100 if n_samples > 0 else 0.0
        print(f"  Samples: {n_samples}, Acc: {acc:.2f}%")

    # ── 合并并保存 ────────────────────────────────────────
    alpha_all = np.concatenate(all_alpha) if all_alpha else np.array([])
    beta_all = np.concatenate(all_beta) if all_beta else np.array([])
    delta_all = np.concatenate(all_delta) if all_delta else np.array([])
    conf_all = np.concatenate(all_conf) if all_conf else np.array([])
    raw_alpha_all = np.concatenate(all_raw_alpha) if all_raw_alpha else np.array([])
    raw_beta_all = np.concatenate(all_raw_beta) if all_raw_beta else np.array([])
    dataset_idx_all = np.concatenate(all_dataset_idx) if all_dataset_idx else np.array([])
    correct_all = np.array(all_correct)
    dataset_names_arr = np.array(dataset_names, dtype=object)

    print(f"\n{'='*60}")
    print(f"Total samples: {len(alpha_all)}")
    for i, name in enumerate(dataset_names):
        mask = dataset_idx_all == i
        n = mask.sum()
        acc = correct_all[mask].sum() / n * 100 if n > 0 else 0
        a_mean = alpha_all[mask].mean() if n > 0 else 0
        b_mean = beta_all[mask].mean() if n > 0 else 0
        if n > 0:
            correct_mask = correct_all[mask] == 1
            a_correct_mean = alpha_all[mask][correct_mask].mean() if correct_mask.sum() > 0 else 0
            b_correct_mean = beta_all[mask][correct_mask].mean() if correct_mask.sum() > 0 else 0
        else:
            a_correct_mean = b_correct_mean = 0
        d_mean = delta_all[mask].mean() if n > 0 else 0
        print(f"  {name:>8s}: N={n:5d}  Acc={acc:5.2f}%  "
              f"α_mean={a_mean:.4f}  β_mean={b_mean:.4f}  δ_mean={d_mean:.4f}  "
              f"α_correct={a_correct_mean:.4f}  β_correct={b_correct_mean:.4f}")

    ok = correct_all == 1
    bad = correct_all == 0
    lines = [
        "gate analysis (final iterative prediction)",
        f"N={len(correct_all)}  correct={int(ok.sum())}  incorrect={int(bad.sum())}",
        f"pearson(alpha, beta)={_pearson(alpha_all, beta_all):.4f}",
        f"spearman(alpha, beta)={_spearman(alpha_all, beta_all):.4f}",
        f"spearman(beta, correct)={_spearman(beta_all, correct_all):.4f}",
        f"spearman(alpha, correct)={_spearman(alpha_all, correct_all):.4f}",
        f"spearman(beta, confidence)={_spearman(beta_all, conf_all):.4f}",
        f"spearman(alpha, confidence)={_spearman(alpha_all, conf_all):.4f}",
        f"correct    alpha={_mean(alpha_all, ok):.4f}  beta={_mean(beta_all, ok):.4f}  "
        f"delta={_mean(delta_all, ok):.4f}  conf={_mean(conf_all, ok):.4f}",
        f"incorrect  alpha={_mean(alpha_all, bad):.4f}  beta={_mean(beta_all, bad):.4f}  "
        f"delta={_mean(delta_all, bad):.4f}  conf={_mean(conf_all, bad):.4f}",
    ]
    # 数据集难度代理: 用该数据集词错误率，看 β 是否随错误率上升
    if len(dataset_names) >= 3:
        err_rates, beta_means = [], []
        for i in range(len(dataset_names)):
            mask = dataset_idx_all == i
            if mask.sum() == 0:
                continue
            err_rates.append(1.0 - correct_all[mask].mean())
            beta_means.append(beta_all[mask].mean())
        lines.append(
            f"spearman(dataset_error_rate, beta_mean)="
            f"{_spearman(err_rates, beta_means):.4f}")
    report = "\n".join(lines)
    print(f"\n{'='*60}\n[Gate vs correctness]\n{report}")

    np.savez_compressed(
        args.output,
        alpha=alpha_all,
        beta=beta_all,
        delta=delta_all,
        confidence=conf_all,
        raw_alpha=raw_alpha_all,
        raw_beta=raw_beta_all,
        dataset_idx=dataset_idx_all,
        dataset_names=dataset_names_arr,
        correct=correct_all,
    )
    report_path = os.path.splitext(args.output)[0] + '_analysis.txt'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report + '\n')
    print(f"\n[SAVED] → {args.output}")
    print(f"[SAVED] → {report_path}")
    print(f"  Keys: alpha, beta, delta, confidence, raw_alpha, raw_beta, "
          f"dataset_idx, correct")

    # ── 校准诊断: 帮助选择合适的 temp/bias ──────────────
    print(f"\n{'='*60}")
    print(f"[Calibration Guide] 基于 pre-sigmoid raw 值选择 temp/bias:")
    print(f"  sigmoid(temp * raw + bias) = gate output")
    print(f"  raw_alpha  range: [{raw_alpha_all.min():.3f}, {raw_alpha_all.max():.3f}]")
    print(f"                         mean={raw_alpha_all.mean():.3f} std={raw_alpha_all.std():.3f}")
    print(f"  raw_beta   range: [{raw_beta_all.min():.3f}, {raw_beta_all.max():.3f}]")
    print(f"                         mean={raw_beta_all.mean():.3f} std={raw_beta_all.std():.3f}")
    print()
    print(f"  建议: 设 bias = -mean(temp≈1时), 使得操作点移到 sigmoid 线性区(≈0)")
    print(f"        raw_alpha 建议: --alpha_bias {raw_alpha_all.mean():.1f}  --alpha_temp 3.0")
    print(f"        raw_beta  建议: --beta_bias  {raw_beta_all.mean():.1f}  --beta_temp  0.5")
    print(f"        (beta 的均值偏大, 需要负 bias 往回拉; 或减小 temp)")
    print("Done.")


if __name__ == '__main__':
    parser = get_args_parser()
    args = parser.parse_args()
    collect_gate_data(args)
