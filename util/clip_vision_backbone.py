# -*- coding: utf-8 -*-
"""用 CLIP 图像编码器替换 MVLT 的视觉骨干。

CLIP ViT-B/16 的补丁大小与 MVLT 相同。224 方图上的 14×14 位置编码
会插值到 112×448 文本行的 7×28 网格。输出仍是 [B, 1+7*28, 768]，
后面的字符解码器不用改。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def interpolate_pos_embed(pos_weight, old_h, old_w, new_h, new_w):
    """把 CLS + old_h×old_w 的位置编码插值到 new_h×new_w。"""
    cls_token = pos_weight[:1]
    patches = pos_weight[1:]
    channels = patches.shape[-1]
    patches = patches.reshape(1, old_h, old_w, channels).permute(0, 3, 1, 2).float()
    patches = F.interpolate(
        patches, size=(new_h, new_w), mode='bicubic', align_corners=False)
    patches = patches.permute(0, 2, 3, 1).reshape(new_h * new_w, channels)
    return torch.cat([cls_token.to(patches.dtype), patches], dim=0)


class ClipVisionBackbone(nn.Module):
    def __init__(self, model_name, grid_h, grid_w):
        super().__init__()
        from transformers import CLIPVisionModel
        print('loading CLIP vision encoder: %s' % model_name, flush=True)
        self.clip = CLIPVisionModel.from_pretrained(model_name)
        vision = self.clip.vision_model if hasattr(self.clip, 'vision_model') else self.clip
        embeddings = vision.embeddings
        old = int(embeddings.patch_embedding.kernel_size[0])
        if old != 16:
            raise SystemExit('CLIP vision patch size must be 16, got %s' % old)
        old_grid = int((embeddings.position_embedding.num_embeddings - 1) ** 0.5)
        hidden = embeddings.class_embedding.shape[-1]
        if hidden != 768:
            raise SystemExit('CLIP vision width must be 768, got %s' % hidden)

        pos = interpolate_pos_embed(
            embeddings.position_embedding.weight.detach(),
            old_grid, old_grid, grid_h, grid_w)
        self.pos_embed = nn.Parameter(pos.unsqueeze(0))
        self.grid_h = grid_h
        self.grid_w = grid_w

        embeddings.position_embedding.weight.requires_grad = False
        for param in vision.post_layernorm.parameters():
            param.requires_grad = False

        self.register_buffer('clip_mean', torch.tensor(CLIP_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('clip_std', torch.tensor(CLIP_STD).view(1, 3, 1, 1), persistent=False)
        print('CLIP vision pos embed: %d x %d -> %d x %d' % (
            old_grid, old_grid, grid_h, grid_w), flush=True)

    def train(self, mode=True):
        super().train(mode)
        # 未使用的位置编码和最终 LayerNorm 保持冻结。
        self._vision().embeddings.position_embedding.eval()
        self._vision().post_layernorm.eval()
        return self

    def _vision(self):
        return self.clip.vision_model if hasattr(self.clip, 'vision_model') else self.clip

    def forward(self, images):
        """images 是 MVLT 的 [-1, 1] 归一化。返回 [B, 1+H*W, 768]。"""
        pixels = (images.float() + 1.0) * 0.5
        pixels = (pixels - self.clip_mean) / self.clip_std
        vision = self._vision()
        embeddings = vision.embeddings
        patches = embeddings.patch_embedding(pixels)
        if patches.shape[-2] != self.grid_h or patches.shape[-1] != self.grid_w:
            raise RuntimeError(
                'CLIP patch grid is %s x %s, expected %s x %s' % (
                    patches.shape[-2], patches.shape[-1], self.grid_h, self.grid_w))
        tokens = patches.flatten(2).transpose(1, 2)
        cls = embeddings.class_embedding.view(1, 1, -1).expand(tokens.shape[0], -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)
        tokens = tokens + self.pos_embed.to(dtype=tokens.dtype)
        pre_ln = getattr(vision, 'pre_layrnorm', None)
        if pre_ln is None:
            pre_ln = vision.pre_layernorm
        tokens = pre_ln(tokens)
        encoded = vision.encoder(tokens)
        if hasattr(encoded, 'last_hidden_state'):
            return encoded.last_hidden_state
        return encoded[0]
