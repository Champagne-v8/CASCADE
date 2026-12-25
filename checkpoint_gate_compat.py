"""Infer CASCADE architecture options from a saved checkpoint."""

from __future__ import annotations

import torch

ARCH_FIELDS = (
    'use_cascade',
    'cascade_reduction',
    'cascade_position',
    'use_cross_attention',
    'use_difficulty_estimator',
    'use_delta_refinement',
    'cascade_num_heads',
    'cascade_attn_dropout',
    'beta_modulate_alpha',
    'de_fallback',
    'global_scalar_gates',
    'align_renorm',
)


def _find_alpha_in_features(state_dict) -> int | None:
    if not isinstance(state_dict, dict):
        return None
    for key, tensor in state_dict.items():
        if not isinstance(tensor, torch.Tensor):
            continue
        if key.endswith("alpha_net.0.weight") or ".alpha_net.0.weight" in key:
            if tensor.ndim == 2:
                return int(tensor.shape[1])
    return None


def infer_use_cls_gate(state_dict, decoder_dim: int = 512) -> bool | None:
    """Return use_cls_gate implied by alpha_net input dim, or None if unknown."""
    in_f = _find_alpha_in_features(state_dict)
    if in_f is None:
        return None
    legacy = decoder_dim * 2 + 1
    with_cls = decoder_dim * 3 + 1
    if in_f == legacy:
        return False
    if in_f == with_cls:
        return True
    raise ValueError(
        f"Unexpected alpha_net in_features={in_f} "
        f"(expected {legacy} without CLS or {with_cls} with CLS)"
    )


def extract_model_state(loaded_ckpt):
    if isinstance(loaded_ckpt, dict) and "model" in loaded_ckpt:
        return loaded_ckpt["model"]
    return loaded_ckpt


def _checkpoint_args(loaded_ckpt):
    if not isinstance(loaded_ckpt, dict) or 'args' not in loaded_ckpt:
        return None
    saved = loaded_ckpt['args']
    if isinstance(saved, dict):
        return saved
    return vars(saved) if hasattr(saved, '__dict__') else None


def infer_cascade_arch(state_dict, decoder_dim: int = 512) -> dict:
    """Recover ablation switches from parameter names and tensor shapes."""
    keys = list(state_dict.keys()) if isinstance(state_dict, dict) else []
    has_decoder = any('cascade_decoder.' in k for k in keys)
    has_iterative = any('cascade_iterative.' in k for k in keys)
    arch = {
        'use_cascade': has_decoder or has_iterative,
        'cascade_position': (
            'both' if has_decoder and has_iterative else
            'decoder' if has_decoder else
            'iterative' if has_iterative else
            'none'
        ),
        'use_cross_attention': any('cross_attn_v2t.' in k for k in keys),
        'use_difficulty_estimator': any('difficulty_estimator.' in k for k in keys),
        'use_delta_refinement': any('delta_net.' in k for k in keys),
        'global_scalar_gates': any('g_raw_alpha' in k for k in keys),
    }
    hidden = None
    for key, tensor in state_dict.items():
        if key.endswith('alpha_net.0.weight') and isinstance(tensor, torch.Tensor) and tensor.ndim == 2:
            hidden = int(tensor.shape[0])
            break
    if hidden:
        if decoder_dim % hidden != 0:
            raise ValueError(f'Cannot infer cascade_reduction from hidden width {hidden}')
        arch['cascade_reduction'] = decoder_dim // hidden
    return arch


def apply_checkpoint_architecture(args, loaded_ckpt, decoder_dim: int = 512) -> list[str]:
    """Copy training-time CASCADE switches onto test/resume args.

    Saved argparse values win. If an older checkpoint has no args, the
    switches are inferred from the weight names. de_fallback cannot be
    inferred from weights and stays at the command-line value in that case.
    """
    notes = []
    state = extract_model_state(loaded_ckpt)
    if not isinstance(state, dict):
        return notes
    saved = _checkpoint_args(loaded_ckpt)
    inferred = infer_cascade_arch(state, decoder_dim=decoder_dim)
    source = saved if saved is not None else inferred
    for field in ARCH_FIELDS:
        if field not in source or source[field] is None:
            continue
        old = getattr(args, field, None)
        new = source[field]
        if old != new:
            setattr(args, field, new)
            notes.append(f'{field}: {old} -> {new}')
    if saved is None and not inferred.get('use_difficulty_estimator', True):
        notes.append(
            'de_fallback kept from the command line because this checkpoint has no saved args'
        )
    return notes
