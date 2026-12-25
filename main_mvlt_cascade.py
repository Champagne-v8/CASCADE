# Copyright (c)  Westone Information Industry Inc.
# --------------------------------------------------------
# CASCADE: Cross-modal Adaptive Semantic Context-Aware Dynamic Ensemble
# 训练 / 测试入口
#
# 用法:
#   # 训练 (单卡)
#   python main_mvlt_cascade.py --model mvlt_vit_base_patch16_cascade \
#       --resume models/MVLT_star_pretrained.pth --output_dir output/cascade
#
#   # 训练 (多卡)
#   python -m torch.distributed.launch --nproc_per_node=4 main_mvlt_cascade.py \
#       --model mvlt_vit_base_patch16_cascade \
#       --resume models/MVLT_star_pretrained.pth --output_dir output/cascade
#
#   # 测试
#   python main_mvlt_cascade.py --model mvlt_vit_base_patch16_cascade \
#       --resume output/cascade/checkpoint-best.pth --test
#
#   # 消融: 关闭 Difficulty Estimator
#   python main_mvlt_cascade.py --model mvlt_vit_base_patch16_cascade \
#       --no_difficulty_estimator ...
# --------------------------------------------------------

import argparse
import datetime
import json
import numpy as np
import os
import time
from pathlib import Path

import torch
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter

import timm

print(f"Using timm version: {timm.__version__}")

import util.lr_decay as lrd
import util.misc as misc
from util.misc import NativeScalerWithGradNormCount as NativeScaler

import models_mvlt_cascade
from engine_mvlt_cascade import train, test_full
from dataset import Batch_Balanced_Dataset, hierarchical_dataset, AlignCollate


def get_args_parser():
    parser = argparse.ArgumentParser(
        'MVLT with CASCADE training/evaluation', add_help=False)

    # ═══════════════════════════════════════════════════════════
    # 模型参数
    # ═══════════════════════════════════════════════════════════
    parser.add_argument('--model', default='mvlt_vit_base_patch16_cascade',
                        type=str, metavar='MODEL',
                        help='Name of model to train')
    parser.add_argument('--imgH', default=112, type=int,
                        help='the height of the input image')
    parser.add_argument('--imgW', default=448, type=int,
                        help='the width of the input image')
    parser.add_argument('--patch_size', default=16, type=int,
                        help='patch size')
    parser.add_argument('--txt_max_len', default=27, type=int,
                        help='maximum text length')
    parser.add_argument('--num_char_class', default=38, type=int,
                        help='number of character classes')
    parser.add_argument('--iter_correct', default=3, type=int,
                        help='number of correction iterations during inference')
    parser.add_argument('--iter_train', default=4, type=int,
                        help='number of correction iterations during training')

    # ═══════════════════════════════════════════════════════════
    # CASCADE 模块参数 (★ 核心创新)
    # ═══════════════════════════════════════════════════════════
    parser.add_argument('--use_cascade', action='store_true', default=True,
                        help='Use CASCADE module (★ proposed method)')
    parser.add_argument('--no_cascade', action='store_false', dest='use_cascade',
                        help='Disable CASCADE module (baseline mode)')

    parser.add_argument('--cascade_reduction', default=4, type=int,
                        help='CASCADE bottleneck reduction ratio (default: 4)')
    parser.add_argument('--cascade_position', default='both', type=str,
                        choices=['decoder', 'iterative', 'both', 'none'],
                        help='Where to apply CASCADE: decoder/iterative/both/none')

    # P1: Cross-Attention (细粒度视觉↔语义对齐)
    parser.add_argument('--use_cross_attention', action='store_true', default=True,
                        help='Use Cross-Attention in CASCADE (P1)')
    parser.add_argument('--no_cross_attention', action='store_false',
                        dest='use_cross_attention',
                        help='Disable Cross-Attention (ablation)')
    parser.add_argument('--cascade_num_heads', default=8, type=int,
                        help='Number of heads in Cross-Attention')
    parser.add_argument('--cascade_attn_dropout', default=0.1, type=float,
                        help='Dropout in Cross-Attention')

    # P2: Difficulty Estimator (显式场景难度建模)
    parser.add_argument('--use_difficulty_estimator', action='store_true',
                        default=True,
                        help='Use Difficulty Estimator in CASCADE (P2)')
    parser.add_argument('--no_difficulty_estimator', action='store_false',
                        dest='use_difficulty_estimator',
                        help='Disable Difficulty Estimator (ablation)')

    # P3: δ-Refiner (非线性修正)
    parser.add_argument('--use_delta_refinement', action='store_true',
                        default=True,
                        help='Use delta refinement in CASCADE (P3)')
    parser.add_argument('--no_delta_refinement', action='store_false',
                        dest='use_delta_refinement',
                        help='Disable delta refinement (ablation)')

    # 返修消融: 显式让高难度压低视觉信赖 α_eff = α·(1-β)
    parser.add_argument('--beta_modulate_alpha', action='store_true',
                        default=False,
                        help='Modulate alpha by (1-beta). Off by default.')
    # DE 关闭时 β 的来源。旧实验用 cls_norm；干净消融用 constant。
    parser.add_argument('--de_fallback', default='cls_norm',
                        choices=['cls_norm', 'constant'],
                        help='Beta source when Difficulty Estimator is disabled')

    parser.add_argument(
        '--global_scalar_gates',
        action='store_true',
        default=False,
        help='Learnable global alpha/beta/delta scalars (C_fix; no per-image gates)',
    )
    parser.add_argument(
        '--align_renorm',
        default='l1',
        choices=['l1', 'softmax'],
        help='Renormalize M_{V→S}^T over visual tokens (Eq. 6): l1 (default) or softmax',
    )

    # §4.1 / 消融脚本仍传 --no_cls_gate；当前 α/δ MLP 输入为 2D+1，不含 CLS 维（见 checkpoint_gate_compat）。
    parser.add_argument('--use_cls_gate', action='store_true', default=False,
                        help='Legacy flag (unused in current CASCADE build)')
    parser.add_argument('--no_cls_gate', action='store_false', dest='use_cls_gate',
                        help='Default; script compatibility only')

    # 辅助损失 (可选)
    parser.add_argument('--cascade_align_loss_weight', type=float, default=0.0,
                        help='Weight for contrastive alignment loss '
                             '(0.0=off, 0.01~0.1 recommended if enabled)')

    # CASCADE 学习率放大
    parser.add_argument('--cascade_lr_mult', type=float, default=10.0,
                        help='LR multiplier for CASCADE parameters '
                             '(default 10x, set 1.0 to disable)')

    # ═══════════════════════════════════════════════════════════
    # 训练参数
    # ═══════════════════════════════════════════════════════════
    parser.add_argument('--batch_size', default=32, type=int,
                        help='Batch size per GPU')
    parser.add_argument('--num_iter', default=20000, type=int,
                        help='Total training iterations')
    parser.add_argument('--accum_iter', default=1, type=int,
                        help='Accumulate gradient iterations')
    parser.add_argument('--use_gradient_checkpointing', action='store_true',
                        default=False,
                        help='Use gradient checkpointing to save GPU memory')

    # 优化器
    parser.add_argument('--clip_grad', type=float, default=2.0,
                        help='Clip gradient norm')
    parser.add_argument('--layer_decay', type=float, default=0.75,
                        help='Layer-wise learning rate decay')
    parser.add_argument('--weight_decay', type=float, default=0.05,
                        help='weight decay')
    parser.add_argument('--lr', type=float, default=None, metavar='LR',
                        help='learning rate (absolute lr)')
    parser.add_argument('--blr', type=float, default=2.5e-6, metavar='LR',
                        help='base learning rate: absolute_lr = base_lr * total_batch_size / 256')
    parser.add_argument('--min_lr', type=float, default=5e-7, metavar='LR',
                        help='lower lr bound for cyclic schedulers')
    parser.add_argument('--warmup_iters', type=int, default=2000, metavar='N',
                        help='iters to warmup LR')
    parser.add_argument('--val_interval', default=1000, type=int,
                        help='validation interval (in iterations)')

    # ═══════════════════════════════════════════════════════════
    # 数据集参数
    # ═══════════════════════════════════════════════════════════
    parser.add_argument('--data_path', default='./data/training', type=str,
                        help='dataset path')
    parser.add_argument('--data_path_val', default='./data/evaluation', type=str,
                        help='validation dataset path')
    parser.add_argument('--select_data', default='MJ-ST', type=str,
                        help='select training data (default is MJ-ST)')
    parser.add_argument('--batch_ratio', default='0.5-0.5', type=str,
                        help='assign ratio for each selected data in the batch')
    parser.add_argument('--label_max_length', default=25, type=int,
                        help='maximum-label-length')
    parser.add_argument('--character',
                        default='0123456789abcdefghijklmnopqrstuvwxyz',
                        type=str, help='character label')
    parser.add_argument('--sensitive', action='store_true',
                        help='for sensitive character mode')
    parser.add_argument('--data_filtering_off', action='store_true',
                        help='for data_filtering_off mode')
    parser.add_argument('--random_crop', action='store_true',
                        help='Image random_crop')
    parser.add_argument('--abinet_augment', action='store_true',
                        help='Use ABINet data augmentation')

    # ═══════════════════════════════════════════════════════════
    # 分布式 / 环境参数
    # ═══════════════════════════════════════════════════════════
    parser.add_argument('--world_size', default=1, type=int,
                        help='number of distributed processes')
    parser.add_argument('--local_rank', default=-1, type=int)
    parser.add_argument('--dist_on_itp', action='store_true')
    parser.add_argument('--dist_url', default='env://',
                        help='url used to set up distributed training')

    # ═══════════════════════════════════════════════════════════
    # 日志 / 保存 / 测试
    # ═══════════════════════════════════════════════════════════
    parser.add_argument('--output_dir', default='./output/cascade',
                        help='path where to save, empty for no saving')
    parser.add_argument('--log_dir', default='./output/cascade/logs',
                        help='path where to tensorboard log')
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--resume', default='',
                        help='resume training: weights + optimizer + iteration')
    parser.add_argument('--init_from', default='',
                        help='load weights only; do not restore optimizer or iteration')
    parser.add_argument('--start_iter', default=0, type=int, metavar='N',
                        help='start iteration')
    parser.add_argument('--test', action='store_true',
                        help='Test mode: full evaluation on 6 benchmarks')
    parser.add_argument('--eval', action='store_true',
                        help='Perform evaluation only (single dataset)')
    parser.add_argument('--dist_eval', action='store_true', default=False,
                        help='Enabling distributed evaluation')
    parser.add_argument('--num_workers', default=0, type=int,
                        help='Number of DataLoader workers (0 avoids LMDB segfault)')
    parser.add_argument('--pin_mem', action='store_true',
                        help='Pin CPU memory in DataLoader')
    parser.set_defaults(pin_mem=True)

    return parser


def _infer_global_scalar_gates_from_ckpt(path: str) -> bool:
    if not path or not os.path.isfile(path):
        return False
    try:
        ckpt = torch.load(path, map_location='cpu')
        state = ckpt.get('model', ckpt) if isinstance(ckpt, dict) else ckpt
        if not isinstance(state, dict):
            return False
        return any('g_raw_alpha' in k for k in state)
    except Exception:
        return False


def main(args):
    import string
    misc.init_distributed_mode(args)

    weight_hint = args.resume or args.init_from
    if weight_hint and not args.global_scalar_gates and _infer_global_scalar_gates_from_ckpt(weight_hint):
        args.global_scalar_gates = True
        if misc.is_main_process():
            print('[checkpoint] Inferred global_scalar_gates=True (C_fix weights)')

    print('job dir: {}'.format(os.path.dirname(os.path.realpath(__file__))))
    print("{}".format(args).replace(', ', ',\n'))

    device = torch.device(args.device)

    # 随机种子
    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    cudnn.benchmark = True

    # 敏感字符处理
    if args.sensitive:
        args.character = string.printable[:-38]

    num_tasks = misc.get_world_size()
    global_rank = misc.get_rank()

    # ═══════════════════════════════════════════════════════════
    # 数据集构建
    # ═══════════════════════════════════════════════════════════
    args.eval = False
    args.pretrain = False
    data_loader_train = Batch_Balanced_Dataset(args, num_tasks, global_rank)

    args.eval = True
    dataset_val, dataset_val_log = hierarchical_dataset(
        root=args.data_path_val, opt=args,
        data_filtering_off=True, global_rank=global_rank)

    if True:
        if args.dist_eval:
            if len(dataset_val) % num_tasks != 0:
                print('Warning: Enabling distributed evaluation with an '
                      'eval dataset not divisible by process number.')
            sampler_val = torch.utils.data.DistributedSampler(
                dataset_val, num_replicas=num_tasks,
                rank=global_rank, shuffle=True)
        else:
            sampler_val = torch.utils.data.SequentialSampler(dataset_val)
    else:
        sampler_val = torch.utils.data.SequentialSampler(dataset_val)

    # TensorBoard + 日志
    if global_rank == 0 and args.log_dir is not None and not args.test:
        os.makedirs(args.log_dir, exist_ok=True)
        log_writer = SummaryWriter(log_dir=args.log_dir)
        log = open(f'{args.output_dir}/log_dataset.txt', 'a')
        log.write(dataset_val_log)
        print('-' * 80)
        log.write('-' * 80 + '\n')
        log.close()
    else:
        log_writer = None

    # 验证集 DataLoader
    collate_val = AlignCollate(
        imgH=args.imgH, imgW=args.imgW, opt=args, is_eval=True)

    data_loader_val = torch.utils.data.DataLoader(
        dataset_val, sampler=sampler_val,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        collate_fn=collate_val,
        pin_memory=args.pin_mem,
        drop_last=False
    )

    # ═══════════════════════════════════════════════════════════
    # 模型构建
    # ═══════════════════════════════════════════════════════════
    # 动态计算字符类数: 原始字符集 + [GO] + [s] (对齐 TokenLabelConverter)
    num_char_class = len(args.character) + 2
    txt_max_len = args.label_max_length + 2  # +2 for [GO] and [s]
    print(f"Character set size: {len(args.character)}, num_class: {num_char_class}")
    print(f"Label max length: {args.label_max_length}, txt_max_len: {txt_max_len}")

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
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        beta_modulate_alpha=args.beta_modulate_alpha,
        de_fallback=args.de_fallback,
        global_scalar_gates=args.global_scalar_gates,
        align_renorm=args.align_renorm,
    )

    print(model)

    # 权重只加载一次。--init_from 只加载参数；--resume 另外恢复优化器和迭代。
    loaded_ckpt = None
    weight_path = args.resume or args.init_from
    if weight_path:
        loaded_ckpt = torch.load(weight_path, map_location='cpu')
        print("Load checkpoint from: %s" % weight_path)
        checkpoint_model = loaded_ckpt['model'] if isinstance(loaded_ckpt, dict) and 'model' in loaded_ckpt else loaded_ckpt
        msg = model.load_state_dict(checkpoint_model, strict=False)
        print(msg)
        if args.init_from and not args.resume:
            print("[init_from] weights only; optimizer and iteration stay at the start")
        if isinstance(loaded_ckpt, dict):
            ckpt_iter = loaded_ckpt.get('iteration', None)
            ckpt_best = loaded_ckpt.get('best_acc', None)
            print(f"CHECKPOINT_PROTOCOL file={weight_path} "
                  f"stored_iter={ckpt_iter} stored_best_acc={ckpt_best}")

    model.to(device)

    model_without_ddp = model
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("Model = %s" % str(model_without_ddp))
    print('number of params (M): %.2f' % (n_parameters / 1.e6))
    if hasattr(model_without_ddp, 'cascade_parameter_count'):
        n_cascade = model_without_ddp.cascade_parameter_count()
        ratio = 100.0 * n_cascade / max(n_parameters, 1)
        print('CASCADE params (M): %.3f (%.2f%% of trainable)' % (n_cascade / 1.e6, ratio))

    # 有效 batch size
    eff_batch_size = args.batch_size * args.accum_iter * misc.get_world_size()

    if args.lr is None:
        args.lr = args.blr * eff_batch_size / 256

    print("base lr: %.2e" % (args.lr * 256 / eff_batch_size))
    print("actual lr: %.2e" % args.lr)
    print("accumulate grad iterations: %d" % args.accum_iter)
    print("effective batch size: %d" % eff_batch_size)

    # 分布式包装
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[args.gpu], find_unused_parameters=True)
        model_without_ddp = model.module

    # 优化器 (分层学习率衰减)
    param_groups = lrd.param_groups_lrd(
        model_without_ddp, args.weight_decay,
        no_weight_decay_list=model_without_ddp.no_weight_decay(),
        layer_decay=args.layer_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr)
    loss_scaler = NativeScaler()

    # ★ CASCADE LR 放大: 门控网络随机初始化, 需要比预训练 backbone 更高的 LR
    cascade_lr_mult = getattr(args, 'cascade_lr_mult', 10.0)

    # 收集所有 CASCADE 参数的 id
    cascade_param_ids = set()
    for n, p in model_without_ddp.named_parameters():
        if 'cascade' in n and p.requires_grad:
            cascade_param_ids.add(id(p))

    if cascade_lr_mult != 1.0 and cascade_param_ids:
        for pg in optimizer.param_groups:
            has_cascade = any(id(p) in cascade_param_ids for p in pg['params'])
            if has_cascade:
                pg['lr_scale'] = pg.get('lr_scale', 1.0) * cascade_lr_mult
                pg['initial_lr'] = args.lr * pg['lr_scale']

    print(f"[CASCADE LR] multiplier: {cascade_lr_mult}x")
    for i, pg in enumerate(optimizer.param_groups):
        lr_val = args.lr * pg.get('lr_scale', 1.0)
        n_params = sum(p.numel() for p in pg['params'])
        has_cas = any(id(p) in cascade_param_ids for p in pg['params'])
        tag = ' [CASCADE]' if has_cas else ''
        print(f"  group {i}: lr={lr_val:.2e}, params={n_params/1e6:.2f}M{tag}")

    print("optimizer = %s" % str(optimizer))

    # 断点续训: 仅 --resume 且 checkpoint 含 iteration 时恢复优化器
    if args.resume and isinstance(loaded_ckpt, dict) and not args.test:
        if 'optimizer' in loaded_ckpt and 'iteration' in loaded_ckpt:
            optimizer.load_state_dict(loaded_ckpt['optimizer'])
            args.start_iter = int(loaded_ckpt['iteration']) + 1
            if 'scaler' in loaded_ckpt:
                loss_scaler.load_state_dict(loaded_ckpt['scaler'])
            print(f"Resumed optimizer from iter {args.start_iter}")
        else:
            print("[resume] checkpoint has no iteration; training starts at iter 0")

    # ═══════════════════════════════════════════════════════════
    # 测试模式: 在全部 6 个基准数据集上评估
    # ═══════════════════════════════════════════════════════════
    if args.test:
        test_full(data_loader_val, model, device, args, global_rank=global_rank)
        return

    # ═══════════════════════════════════════════════════════════
    # 训练模式
    # ═══════════════════════════════════════════════════════════
    print(f"Start training for {args.num_iter} iterations")
    start_time = time.time()

    train_stats = train(
        model, data_loader_train, data_loader_val,
        optimizer, device, loss_scaler,
        log_writer=log_writer,
        args=args,
        is_main_process=misc.is_main_process()
    )

    log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                 'n_parameters': n_parameters}

    if args.output_dir and misc.is_main_process():
        if log_writer is not None:
            log_writer.flush()
        with open(os.path.join(args.output_dir, "log.txt"), mode="a",
                  encoding="utf-8") as f:
            f.write(json.dumps(log_stats) + "\n")

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))


if __name__ == '__main__':
    args = get_args_parser()
    args = args.parse_args()

    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    main(args)
