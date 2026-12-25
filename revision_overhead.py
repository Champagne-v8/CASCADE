#!/usr/bin/env python3
"""Parameter count, FLOPs and latency at 112x448. No training.

The difference row is MVLT+CASCADE minus MVLT. CASCADE parameters include
both inserted modules (decoder and iterative) and therefore the cross
attention, alpha-Net, delta-Net and FusionMLP. The CLS MLP is reported
separately and is not the module overhead.

FLOPs and latency use iter_correct = 3, so the residual branch runs as
many times as it does at test time. Latency is the median after warmup.
Batch 1024 is attempted and skipped if the device runs out of memory.
"""

import argparse

import torch

import models_mvlt_cascade
import models_mvlt_finetune


def count_named(model, pred):
    return sum(p.numel() for n, p in model.named_parameters() if pred(n))


def make_models():
    common = dict(img_size=(112, 448), txt_max_len=27, num_char_class=38, iter_correct=3)
    mvlt = models_mvlt_finetune.mvlt_vit_base_patch16_dec512d4b(**common)
    cascade = models_mvlt_cascade.mvlt_vit_base_patch16_cascade(
        iter_train=4, use_cascade=True, cascade_position='both',
        use_cross_attention=True, use_difficulty_estimator=True,
        use_delta_refinement=True, **common)
    return mvlt, cascade


def _conv_flops(mod, inputs, output):
    n, c_out, h, w = output.shape
    c_in = mod.in_channels // mod.groups
    k_h, k_w = mod.kernel_size
    return 2 * n * c_out * h * w * c_in * k_h * k_w


def _linear_flops(mod, inputs, output):
    return 2 * output.numel() * mod.in_features


def _attention_flops(mod, inputs, output):
    """Score and context matmuls only. The qkv and out projections are Linear hooks.

    MultiheadAttention is called with keywords, and this PyTorch build does not
    pass keywords into the forward hook, so the length comes from the output.
    """
    attn_out = output[0] if isinstance(output, tuple) else output
    weights = output[1] if isinstance(output, tuple) and len(output) > 1 else None
    if not torch.is_tensor(attn_out):
        return 0
    if attn_out.dim() == 3:
        batch, q_len, embed = attn_out.shape
    else:
        batch, embed = attn_out.shape[0], attn_out.shape[-1]
        q_len = 1
    if torch.is_tensor(weights):
        k_len = weights.shape[-1]
    elif inputs and torch.is_tensor(inputs[0]):
        query = inputs[0]
        key = inputs[1] if len(inputs) > 1 and torch.is_tensor(inputs[1]) else query
        k_len = key.shape[1] if key.dim() == 3 and key.shape[-1] == embed else q_len
    else:
        k_len = q_len
    heads = mod.num_heads
    score = 4 * batch * heads * q_len * k_len * (embed // heads)
    # nn.MultiheadAttention stores QKV in in_proj_weight and calls F.linear.
    # Those projections are not nn.Linear, so the Linear hook never sees them.
    # out_proj is an nn.Linear and is already counted.
    proj = 0
    if isinstance(mod, torch.nn.MultiheadAttention) and mod.in_proj_weight is not None:
        proj = 2 * batch * embed * embed * (q_len + 2 * k_len)
    return score + proj


def flops_of(model, images, target):
    """Multiply-add FLOPs at the real K=3 forward. Softmax, GELU and LayerNorm are omitted."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except ImportError:
        FlopCounterMode = None
    model.eval()
    if FlopCounterMode is not None:
        with torch.no_grad():
            with FlopCounterMode(display=False) as counter:
                model(images, target)
        return counter.get_total_flops(), 'FlopCounterMode'
    total = {'n': 0}
    handles = []

    def add(fn):
        def hook(mod, inputs, output):
            value = output[0] if isinstance(output, tuple) else output
            if not torch.is_tensor(value):
                return
            total['n'] += fn(mod, inputs, value if fn is not _attention_flops else output)
        return hook

    for mod in model.modules():
        if isinstance(mod, torch.nn.Conv2d):
            handles.append(mod.register_forward_hook(add(_conv_flops)))
        elif isinstance(mod, torch.nn.Linear):
            handles.append(mod.register_forward_hook(add(_linear_flops)))
        elif isinstance(mod, torch.nn.MultiheadAttention) or mod.__class__.__name__ == 'Attention':
            handles.append(mod.register_forward_hook(
                lambda mod, inputs, output, fn=_attention_flops: total.__setitem__(
                    'n', total['n'] + fn(mod, inputs, output))))
    with torch.no_grad():
        model(images, target)
    for handle in handles:
        handle.remove()
    return total['n'], 'conv+linear+attention matmul'


def median_latency_ms(model, images, target, warmup, repeats):
    model.eval()
    device = images.device
    starter = torch.cuda.Event(enable_timing=True) if device.type == 'cuda' else None
    ender = torch.cuda.Event(enable_timing=True) if device.type == 'cuda' else None
    with torch.no_grad():
        for _ in range(warmup):
            model(images, target)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        samples = []
        for _ in range(repeats):
            if starter is not None:
                starter.record()
                model(images, target)
                ender.record()
                torch.cuda.synchronize()
                samples.append(starter.elapsed_time(ender))
            else:
                import time
                t0 = time.perf_counter()
                model(images, target)
                samples.append((time.perf_counter() - t0) * 1000.0)
    samples.sort()
    return samples[len(samples) // 2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--warmup', default=10, type=int)
    p.add_argument('--repeats', default=30, type=int)
    p.add_argument('--flops_only', action='store_true',
                   help='Skip latency. Use after a previous run already recorded it.')
    args = p.parse_args()
    device = torch.device(args.device)
    mvlt, cascade = make_models()

    def cascade_part(name):
        return any(token in name for token in (
            'cross_attn', 'alpha_net', 'delta_net', 'fusion_mlp', 'difficulty_estimator'))

    n_mvlt = count_named(mvlt, lambda n: True)
    n_cascade = count_named(cascade, lambda n: True)
    n_module = count_named(cascade, cascade_part)
    n_cls = count_named(cascade, lambda n: 'difficulty_estimator' in n)
    print(f'MVLT params (M): {(n_mvlt / 1e6):.3f}')
    print(f'MVLT+CASCADE params (M): {(n_cascade / 1e6):.3f}')
    print(f'difference (M): {((n_cascade - n_mvlt) / 1e6):.3f}')
    print(f'cross-attention + alpha-Net + delta-Net + FusionMLP + CLS MLP (M): {(n_module / 1e6):.3f}')
    print(f'CLS MLP alone (M): {(n_cls / 1e6):.3f}')
    print('The 0.13M figure is only the CLS MLP. It is not the module overhead.')

    def dummy(batch):
        images = torch.randn(batch, 3, 112, 448, device=device)
        target = torch.zeros(batch, 27, dtype=torch.long, device=device)
        target[:, 0] = 0
        return images, target

    measured = {}
    for model, title in ((mvlt, 'MVLT'), (cascade, 'MVLT+CASCADE')):
        model.to(device).eval()
        images, target = dummy(1)
        flops, how = flops_of(model, images, target)
        measured[title] = flops
        print(f'{title} FLOPs (G) at K=3, batch 1: {flops / 1e9:.3f}  [{how}]')
        if args.flops_only:
            continue
        lat = median_latency_ms(model, images, target, args.warmup, args.repeats)
        print(f'{title} latency median (ms), batch 1: {lat:.3f}')
        try:
            images1024, target1024 = dummy(1024)
            lat1024 = median_latency_ms(model, images1024, target1024, max(2, args.warmup // 5), 5)
            print(f'{title} latency median (ms), batch 1024: {lat1024:.3f}')
        except RuntimeError as exc:
            print(f'{title} batch 1024 skipped: {exc}')
    diff = measured['MVLT+CASCADE'] - measured['MVLT']
    print(f'difference FLOPs (G) at K=3, batch 1: {diff / 1e9:.3f}')

    print('Do not write lightweight until these three rows are copied into Section 4.6.')
    print('Plug-in text stays limited to the MVLT encoder-decoder and the iterative loop.')


if __name__ == '__main__':
    main()
