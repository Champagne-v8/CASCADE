"""Infer CASCADE gate options from checkpoint weight shapes (legacy vs CLS-conditioned)."""

from __future__ import annotations

import torch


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