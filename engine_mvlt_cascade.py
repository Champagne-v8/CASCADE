# Copyright (c)  Westone Information Industry Inc.
# --------------------------------------------------------
# CASCADE Training & Evaluation Engine
#
# Cross-modal Adaptive Semantic Context-Aware Dynamic Ensemble
#
# 特点 (vs engine_mvlt_asa.py):
#   1. 自包含 — 不依赖 engine_mvlt_finetune 或 engine_mvlt_asa
#   2. CASCADE 感知 — 训练/验证时记录 α/β/δ 门控统计
#   3. 可选对比对齐损失 — L_align 鼓励 visual↔semantic 对齐
#   4. 迭代式训练 — 对齐 MVLT baseline 的 num_iter 驱动循环
# --------------------------------------------------------

import math
import sys
import os
import re
from typing import Iterable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

import util.misc as misc
import util.lr_sched as lr_sched
import util.token_converter as token_converter
from dataset import hierarchical_dataset, AlignCollate


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  训练                                                                   ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def train(model: torch.nn.Module,
          data_loader,
          data_loader_val,
          optimizer: torch.optim.Optimizer,
          device: torch.device,
          loss_scaler,
          log_writer=None,
          args=None,
          is_main_process=False):
    """
    迭代式训练循环 (对齐 MVLT baseline 的 engine_mvlt_finetune.train).

    参数:
        model:             MVLT_CASCADE 模型
        data_loader:       Batch_Balanced_Dataset (iteration-based)
        data_loader_val:   validation DataLoader
        optimizer:         AdamW
        device:            cuda
        loss_scaler:       NativeScaler (AMP)
        log_writer:        TensorBoard SummaryWriter
        args:              argparse.Namespace
        is_main_process:   bool
    """
    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(
        window_size=1, fmt='{value:.6f}'))
    print_freq = 2

    converter = token_converter.TokenLabelConverter(args)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=0)

    accum_iter = args.accum_iter
    num_iter = args.num_iter

    # 可选: 对比对齐损失权重
    align_loss_weight = getattr(args, 'cascade_align_loss_weight', 0.0)

    optimizer.zero_grad()

    if log_writer is not None:
        print('log_dir: {}'.format(log_writer.log_dir))

    if is_main_process:
        log = open(f'{args.output_dir}/log.txt', 'a')

    max_accuracy = 0.0
    best_iter = -1
    last_acc = 0.0
    for data_iter_step, (images, words) in enumerate(
            metric_logger.log_every_iter(data_loader, num_iter,
                                         args.start_iter, print_freq),
            args.start_iter):

        # LR schedule (per-iteration)
        if data_iter_step % accum_iter == 0:
            lr_sched.adjust_learning_rate_iter(optimizer, data_iter_step, args)

        images = images.to(device, non_blocking=True)
        target = converter.encode(words)

        with torch.cuda.amp.autocast():
            model_outputs = model(images, target, training=True)

            # 兼容 2 或 3 个返回值
            if len(model_outputs) == 3:
                outputs, outputs_iter_list, visual_feat = model_outputs
            else:
                outputs, outputs_iter_list = model_outputs
                visual_feat = None

            # CE loss: 初始预测 + 迭代修正平均
            loss = criterion(
                outputs.view(-1, outputs.shape[-1]),
                target.contiguous().view(-1))

            if len(outputs_iter_list) > 0:
                loss_iter = 0
                for res in outputs_iter_list:
                    loss_iter += criterion(
                        res.view(-1, outputs.shape[-1]),
                        target.contiguous().view(-1))
                loss_iter /= len(outputs_iter_list)
                loss = loss * 0.5 + loss_iter * 0.5

            # 可选: 对比对齐损失 (visual_feat 与 semantic 特征对齐)
            if align_loss_weight > 0 and visual_feat is not None:
                loss_align = torch.tensor(0.0, device=device)
                # visual_feat 是编码器输出的均值池化 [B, D]
                # 用最后一步迭代输出的均值作为 semantic 代理
                if len(outputs_iter_list) > 0:
                    semantic_proxy = outputs_iter_list[-1].mean(dim=1)
                    semantic_proxy = F.normalize(
                        semantic_proxy[:, :visual_feat.shape[-1]], dim=-1)
                    loss_align = F.mse_loss(visual_feat, semantic_proxy)
                elif outputs.shape[-1] >= visual_feat.shape[-1]:
                    semantic_proxy = outputs.mean(dim=1)
                    semantic_proxy = F.normalize(
                        semantic_proxy[:, :visual_feat.shape[-1]], dim=-1)
                    loss_align = F.mse_loss(visual_feat, semantic_proxy)
                loss = loss + align_loss_weight * loss_align

        loss_value = loss.item()

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1)

        loss /= accum_iter
        loss_scaler(loss, optimizer, clip_grad=args.clip_grad,
                    parameters=model.parameters(), create_graph=False,
                    update_grad=(data_iter_step + 1) % accum_iter == 0)
        if (data_iter_step + 1) % accum_iter == 0:
            optimizer.zero_grad()

        torch.cuda.synchronize()

        metric_logger.update(loss=loss_value)
        min_lr = 10.
        max_lr = 0.
        for group in optimizer.param_groups:
            min_lr = min(min_lr, group["lr"])
            max_lr = max(max_lr, group["lr"])
        metric_logger.update(lr=max_lr)

        loss_value_reduce = misc.all_reduce_mean(loss_value)
        if log_writer is not None and (data_iter_step + 1) % accum_iter == 0:
            log_writer.add_scalar('loss', loss_value_reduce, data_iter_step)
            log_writer.add_scalar('lr', max_lr, data_iter_step)

        # 定期保存 checkpoint (最终迭代)
        if args.output_dir and data_iter_step + 1 == args.num_iter:
            misc.save_model_iter(
                args=args, model=model,
                model_without_ddp=model.module if hasattr(model, 'module') else model,
                optimizer=optimizer, loss_scaler=loss_scaler,
                iteration=data_iter_step,
                best_acc=max_accuracy, best_iter=best_iter)

        # 验证
        if (data_iter_step % (args.val_interval * args.accum_iter) == 0 or
                data_iter_step + 1 == args.num_iter):
            test_stats = evaluate(data_loader_val, model, device, converter, args)
            last_acc = test_stats['acc']

            # ── CASCADE 特有: 记录门控统计 ──
            cascade_gate_stats = _collect_gate_stats(model)

            if is_main_process:
                print(f"Accuracy of the network on the test images: "
                      f"{test_stats['acc']:.5f}")
                log.write(f"[{data_iter_step}/{num_iter}] iter "
                          f"Accuracy: {test_stats['acc']:.5f}\n")

                # 记录门控值
                if cascade_gate_stats:
                    gate_str = " | ".join(
                        f"{k}={v:.4f}" for k, v in cascade_gate_stats.items())
                    print(f"[CASCADE gates] {gate_str}")
                    log.write(f"[CASCADE gates] {gate_str}\n")

            if max_accuracy < test_stats["acc"]:
                max_accuracy = test_stats["acc"]
                best_iter = data_iter_step
                if args.output_dir:
                    misc.save_model_iter(
                        args=args, model=model,
                        model_without_ddp=model.module if hasattr(model, 'module') else model,
                        optimizer=optimizer, loss_scaler=loss_scaler,
                        iteration=data_iter_step, is_best=True,
                        best_acc=max_accuracy, best_iter=best_iter)

            if is_main_process:
                print(f'Max accuracy: {max_accuracy:.5f}')
                log.write(f"Max accuracy: {max_accuracy:.5f}\n")
                log.flush()

            model.train(True)

            # TensorBoard: 记录门控值
            if log_writer is not None:
                log_writer.add_scalar('perf/test_acc', test_stats['acc'],
                                      data_iter_step)
                log_writer.add_scalar('perf/test_loss', test_stats['loss'],
                                      data_iter_step)
                for k, v in cascade_gate_stats.items():
                    log_writer.add_scalar(f'cascade/{k}', v, data_iter_step)

    if is_main_process:
        protocol = (
            f"selection=best_validation_accuracy\n"
            f"best_iter={best_iter}\n"
            f"best_acc={max_accuracy:.5f}\n"
            f"final_iter={num_iter - 1}\n"
            f"final_acc={last_acc:.5f}\n"
            f"num_iter={num_iter}\n"
            "note=Use checkpoint-best.pth for reported numbers. "
            "It is the highest validation accuracy and can occur before the final iteration.\n"
        )
        print("[CHECKPOINT_PROTOCOL]\n" + protocol)
        if args.output_dir:
            with open(os.path.join(args.output_dir, 'checkpoint_protocol.txt'), 'w', encoding='utf-8') as pf:
                pf.write(protocol)
            log.write("[CHECKPOINT_PROTOCOL]\n" + protocol)
        log.close()

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  评估 (单数据集)                                                        ║
# ╚══════════════════════════════════════════════════════════════════════════╝

@torch.no_grad()
def evaluate(data_loader, model, device, converter, opt, name=""):
    """
    单数据集验证/评估.

    返回:
        dict: {'acc': ..., 'loss': ..., 'acc_v': ... (if iter_correct>0)}
    """
    criterion = torch.nn.CrossEntropyLoss()

    metric_logger = misc.MetricLogger(delimiter="  ")
    header = 'Test: ' + name
    print(header)

    model.eval()
    for i, (image_tensors, labels, _) in enumerate(data_loader):
        batch_size = image_tensors.size(0)
        image = image_tensors.to(device)
        target = converter.encode(labels)

        with torch.cuda.amp.autocast():
            preds, preds_iter_list = model(image, target)

        loss = criterion(preds.contiguous().view(-1, preds.shape[-1]),
                         target.contiguous().view(-1))
        metric_logger.update(loss=loss.item())

        if opt.iter_correct > 0:
            acc_v = accuracy(preds, labels, converter, device,
                             batch_size, opt)
            metric_logger.meters['acc_v'].update(acc_v, n=batch_size)
            acc_iter = accuracy(preds_iter_list[-1], labels, converter,
                                device, batch_size, opt)
            metric_logger.meters['acc'].update(acc_iter, n=batch_size)
        else:
            acc = accuracy(preds, labels, converter, device,
                           batch_size, opt)
            metric_logger.meters['acc'].update(acc, n=batch_size)

    metric_logger.synchronize_between_processes()

    if opt.iter_correct > 0:
        print('* Acc {acc.global_avg:.5f} Acc_iter0 {acc_v.global_avg:.4f} '
              'loss {losses.global_avg:.3f}'
              .format(acc=metric_logger.acc, acc_v=metric_logger.acc_v,
                      losses=metric_logger.loss))
    else:
        print('* Acc {acc.global_avg:.5f} loss {losses.global_avg:.3f}'
              .format(acc=metric_logger.acc, losses=metric_logger.loss))

    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  字符级准确率                                                           ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def accuracy(preds, labels, converter, device, batch_size, opt):
    """
    计算 batch 内的字符级准确率 (大小写敏感/不敏感).

    参数:
        preds:     [B, L, num_class] logits
        labels:    原始文本标签列表 (e.g. ['hello', 'world'])
        converter: TokenLabelConverter
        device:    torch.device
        batch_size: int
        opt:       argparse.Namespace (sensitive, data_filtering_off)

    返回:
        acc: float (0.0 ~ 1.0) — batch 内完全匹配率
    """
    _, preds_index = preds.topk(1, dim=-1, largest=True, sorted=True)
    preds_index = preds_index.view(-1, converter.batch_max_length)

    length_for_pred = torch.IntTensor(
        [converter.batch_max_length - 1] * batch_size).to(device)
    preds_str = converter.decode(preds_index[:, 1:], length_for_pred)

    n_correct = 0
    for gt, pred in zip(labels, preds_str):
        pred_EOS = pred.find('[s]')
        pred = pred[:pred_EOS]  # 截断到 [EOS]

        # 大小写敏感模式
        if opt.sensitive:
            pred = pred.lower()
            gt = gt.lower()
            alphanumeric_case_insensitive = \
                '0123456789abcdefghijklmnopqrstuvwxyz'
            out_of_alphanumeric = f'[^{alphanumeric_case_insensitive}]'
            pred = re.sub(out_of_alphanumeric, '', pred)
            gt = re.sub(out_of_alphanumeric, '', gt)

        if pred == gt:
            n_correct += 1

    acc = n_correct / float(batch_size)
    return acc


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  完整测试 (6 基准数据集)                                                ║
# ╚══════════════════════════════════════════════════════════════════════════╝

@torch.no_grad()
def test_full(data_loader, model, device, opt, global_rank=0):
    """
    在全部 6 个基准数据集上评估:
      IIIT5k_3000, SVT, IC13_857, IC15_1811, SVTP, CUTE80

    输出每个数据集和总体的准确率到 log_all_evaluation.txt.
    """
    eval_data_list = ['IIIT5k_3000', 'SVT',
                      'IC13_857', 'IC15_1811', 'SVTP', 'CUTE80']

    converter = token_converter.TokenLabelConverter(opt)

    # 先跑传入的 data_loader (通常是合并的验证集)
    evaluate(data_loader, model, device, converter, opt)

    evaluation_batch_size = opt.batch_size

    # 兼容 imgH/imgW 和 img_size 两种参数格式
    if hasattr(opt, 'img_size') and isinstance(opt.img_size, tuple):
        eval_imgH = opt.img_size[0]
        eval_imgW = opt.img_size[1]
    else:
        eval_imgH = opt.imgH
        eval_imgW = opt.imgW

    list_accuracy = []
    total_evaluation_data_number = 0
    total_correct_number = 0

    if global_rank == 0:
        log = open(f'{opt.output_dir}/log_all_evaluation.txt', 'a')
        dashed_line = '-' * 80
        print(dashed_line)
        log.write(dashed_line + '\n')

    for eval_data in eval_data_list:
        eval_data_path = os.path.join(opt.data_path_val, eval_data)
        AlignCollate_evaluation = AlignCollate(
            imgH=eval_imgH, imgW=eval_imgW, opt=opt, is_eval=True)
        eval_dataset, eval_data_log = hierarchical_dataset(
            root=eval_data_path, opt=opt, global_rank=global_rank)
        sampler_val = torch.utils.data.SequentialSampler(eval_dataset)
        evaluation_loader = torch.utils.data.DataLoader(
            eval_dataset, batch_size=evaluation_batch_size,
            shuffle=False,
            sampler=sampler_val,
            num_workers=int(opt.num_workers),
            collate_fn=AlignCollate_evaluation,
            pin_memory=True,
            drop_last=False,
        )

        test_state = evaluate(evaluation_loader, model, device, converter, opt)
        accuracy_by_best_model = test_state['acc']
        list_accuracy.append(accuracy_by_best_model)
        total_evaluation_data_number += len(eval_dataset)
        total_correct_number += accuracy_by_best_model * len(eval_dataset)

        # ── CASCADE 门控统计 ──
        cascade_gate_stats = _collect_gate_stats(model)

        if global_rank == 0:
            log.write(eval_data_log)
            print(f'Acc {accuracy_by_best_model:0.5f}')
            log.write(f'Acc {accuracy_by_best_model:0.5f}\n')
            if cascade_gate_stats:
                gate_str = " | ".join(
                    f"{k}={v:.4f}" for k, v in cascade_gate_stats.items())
                print(f'  [CASCADE] {gate_str}')
                log.write(f'  [CASCADE] {gate_str}\n')
            print(dashed_line)
            log.write(dashed_line + '\n')

    if global_rank == 0:
        total_accuracy = total_correct_number / total_evaluation_data_number
        evaluation_log = 'accuracy: '
        for name, accuracy in zip(eval_data_list, list_accuracy):
            evaluation_log += f'{name}: {accuracy:0.5f}\t'
        evaluation_log += f'total_accuracy: {total_accuracy:0.5f}\t'
        print(evaluation_log)
        log.write(evaluation_log + '\n')
        log.close()

    return None


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  CASCADE 门控统计收集                                                   ║
# ╚══════════════════════════════════════════════════════════════════════════╝

@torch.no_grad()
def _collect_gate_stats(model):
    """
    从 CASCADE 模型中收集最新的门控统计 (用于日志和可视化).

    在分布式训练中, 通过 unwrap DDP 获取底层模型.

    返回:
        dict: {'alpha_mean': ..., 'beta_mean': ..., 'delta_mean': ...}
              如果没有 CASCADE 模块则返回空 dict
    """
    # Unwrap DDP
    if hasattr(model, 'module'):
        base_model = model.module
    else:
        base_model = model

    if not hasattr(base_model, 'get_last_gate_info'):
        return {}

    gate_info = base_model.get_last_gate_info()
    if not gate_info:
        return {}

    stats = {}
    # 收集 decoder 位置的统计 (优先)
    if 'decoder' in gate_info:
        info = gate_info['decoder']
        for key in ['alpha', 'beta', 'delta']:
            if key in info and info[key] is not None:
                val = info[key]
                if isinstance(val, torch.Tensor):
                    stats[f'{key}_mean'] = val.mean().item()
                    stats[f'{key}_std'] = val.std().item() if val.numel() > 1 else 0.0
        alpha = info.get('alpha')
        beta = info.get('beta')
        if isinstance(alpha, torch.Tensor) and isinstance(beta, torch.Tensor) and alpha.numel() > 1:
            a = alpha.detach().float().reshape(-1)
            b = beta.detach().float().reshape(-1)
            a = a - a.mean()
            b = b - b.mean()
            den = torch.sqrt((a * a).sum() * (b * b).sum())
            if float(den) > 0:
                stats['alpha_beta_corr'] = float((a * b).sum() / den)

    # 如果有 iterative, 收集第一次迭代的统计
    if 'iterative_0' in gate_info:
        info = gate_info['iterative_0']
        for key in ['alpha', 'beta', 'delta']:
            if key in info and info[key] is not None:
                val = info[key]
                if isinstance(val, torch.Tensor):
                    stats[f'{key}_iter_mean'] = val.mean().item()

    return stats
