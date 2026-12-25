# Copyright (c)  Westone Information Industry Inc.
# --------------------------------------------------------
# MVLT with CASCADE Module
# CASCADE: Cross-modal Adaptive Semantic Context-Aware Dynamic Ensemble
# --------------------------------------------------------

from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint

from timm.models.vision_transformer import PatchEmbed, Block

from util.pos_embed import get_2d_sincos_pos_embed

class CASCADE(nn.Module):
    """Cross-modal Adaptive Semantic Context-Aware Dynamic Ensemble."""

    def __init__(self, dim, reduction_ratio=4,
                 num_heads=8, attn_dropout=0.1,
                 use_cross_attention=True,
                 use_difficulty_estimator=True,
                 use_delta_refinement=True,
                 beta_modulate_alpha=False,
                 de_fallback='cls_norm',
                 global_scalar_gates=False,
                 align_renorm='l1'):
        super().__init__()

        self.dim = dim
        if align_renorm not in ('l1', 'softmax'):
            raise ValueError(f'align_renorm must be l1 or softmax, got {align_renorm!r}')
        self.align_renorm = align_renorm
        self.global_scalar_gates = global_scalar_gates
        self.use_cross_attention = use_cross_attention
        self.use_difficulty_estimator = use_difficulty_estimator
        self.use_delta_refinement = use_delta_refinement
        self.beta_modulate_alpha = beta_modulate_alpha
        self.de_fallback = de_fallback

        if use_cross_attention:
            self.cross_attn_v2t = nn.MultiheadAttention(
                embed_dim=dim, num_heads=num_heads,
                dropout=attn_dropout, batch_first=True)
            self.cross_attn_t2v = nn.MultiheadAttention(
                embed_dim=dim, num_heads=num_heads,
                dropout=attn_dropout, batch_first=True)
            self.ca_norm_v = nn.LayerNorm(dim)
            self.ca_norm_t = nn.LayerNorm(dim)
        else:
            self.cross_attn_v2t = None
            self.cross_attn_t2v = None
            self.ca_norm_v = None
            self.ca_norm_t = None

        if use_difficulty_estimator:
            self.difficulty_estimator = nn.Sequential(  
                nn.Linear(dim, dim // reduction_ratio),
                nn.GELU(),
                nn.LayerNorm(dim // reduction_ratio),
                nn.Linear(dim // reduction_ratio, 1),
            )
        else:
            self.difficulty_estimator = None

        alpha_input_dim = dim * 2 + 1  # vis_pool + sem_pool + beta
        self.alpha_net = nn.Sequential(  
            nn.Linear(alpha_input_dim, dim // reduction_ratio),
            nn.GELU(),
            nn.LayerNorm(dim // reduction_ratio),
            nn.Linear(dim // reduction_ratio, 1),
        )

        if use_delta_refinement:
            self.delta_net = nn.Sequential(  
                nn.Linear(alpha_input_dim, dim // reduction_ratio),
                nn.GELU(),
                nn.LayerNorm(dim // reduction_ratio),
                nn.Linear(dim // reduction_ratio, 1),
            )
        else:
            self.delta_net = None

        self.alpha_temp = nn.Parameter(torch.tensor(1.0))
        self.alpha_bias = nn.Parameter(torch.tensor(0.0))
        self.beta_temp  = nn.Parameter(torch.tensor(1.0))
        self.beta_bias  = nn.Parameter(torch.tensor(0.0))
        if use_delta_refinement:
            self.delta_temp = nn.Parameter(torch.tensor(1.0))
            self.delta_bias = nn.Parameter(torch.tensor(0.0))

        if global_scalar_gates:
            self.g_raw_alpha = nn.Parameter(torch.tensor(0.0))
            self.g_raw_delta = nn.Parameter(torch.tensor(0.0))
            self.g_raw_beta = nn.Parameter(torch.tensor(0.0))

        self.fusion_mlp = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
        )

        self.output_proj = nn.Linear(dim, dim)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if m is self.output_proj:
                    nn.init.constant_(m.weight, 0)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
                elif hasattr(m, 'out_features') and m.out_features == 1 and m.bias is not None:
                    nn.init.normal_(m.weight, mean=0.0, std=0.01)
                    nn.init.constant_(m.bias, 0.0)
                else:
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)
            elif isinstance(m, nn.MultiheadAttention):
                if hasattr(m, 'in_proj_weight') and m.in_proj_weight is not None:
                    nn.init.xavier_uniform_(m.in_proj_weight)
                if hasattr(m, 'in_proj_bias') and m.in_proj_bias is not None:
                    nn.init.constant_(m.in_proj_bias, 0)
                if hasattr(m, 'out_proj') and hasattr(m.out_proj, 'weight'):
                    nn.init.constant_(m.out_proj.weight, 0)
                    if m.out_proj.bias is not None:
                        nn.init.constant_(m.out_proj.bias, 0)

        if hasattr(self, 'alpha_net'):
            last_linear = self.alpha_net[-1]  
            if hasattr(last_linear, 'bias') and last_linear.bias is not None:
                nn.init.constant_(last_linear.bias, -1.0)

        if hasattr(self, 'delta_net') and self.delta_net is not None:
            last_linear = self.delta_net[-1]
            if hasattr(last_linear, 'bias') and last_linear.bias is not None:
                nn.init.constant_(last_linear.bias, -1.0)

        pass

    def forward(self, visual_feat, semantic_feat, cls_feat=None):
        """Return fused features and gate_info with alpha, beta, delta, and attention."""
        original_shape = semantic_feat.shape
        is_sequence = len(original_shape) == 3

        if is_sequence:
            B, L_t, D = semantic_feat.shape
            L_v = visual_feat.shape[1]
        else:
            B, D = semantic_feat.shape
            L_v = 1
            L_t = 1

        attn_v2t = None
        attn_t2v = None

        if self.use_cross_attention and is_sequence:
            visual_enhanced, attn_v2t = self.cross_attn_v2t(
                query=visual_feat,
                key=semantic_feat,
                value=semantic_feat
            )
            semantic_enhanced, attn_t2v = self.cross_attn_t2v(
                query=semantic_feat,
                key=visual_feat,
                value=visual_feat
            )

            visual_feat = self.ca_norm_v(visual_feat + visual_enhanced)
            semantic_feat = self.ca_norm_t(semantic_feat + semantic_enhanced)

        if attn_v2t is not None and is_sequence:
            attn_aligned = attn_v2t.transpose(1, 2)              # [B, L_t, L_v]
            if self.align_renorm == 'softmax':
                attn_aligned = F.softmax(attn_aligned, dim=-1)
            else:
                attn_aligned = attn_aligned / (
                    attn_aligned.sum(dim=-1, keepdim=True) + 1e-8)
            visual_aligned = torch.bmm(attn_aligned, visual_feat)  # [B, L_t, D]
        elif is_sequence:
            visual_aligned = visual_feat.mean(
                dim=1, keepdim=True).expand(-1, L_t, -1)         # [B, L_t, D]
        else:
            visual_aligned = visual_feat.unsqueeze(1)            # [B, 1, D]

        if is_sequence:
            v_pool = visual_aligned.mean(dim=1)   # [B, D]
            s_pool = semantic_feat.mean(dim=1)    # [B, D]
        else:
            v_pool = visual_aligned.squeeze(1)    # [B, D]
            s_pool = semantic_feat                # [B, D]

        if self.global_scalar_gates:
            raw_beta = self.g_raw_beta.view(1, 1).expand(B, 1)
            beta = torch.sigmoid(self.beta_temp * raw_beta + self.beta_bias)
        elif self.use_difficulty_estimator and cls_feat is not None:
            raw_beta = self.difficulty_estimator(cls_feat)          # [B, 1] logit
            beta = torch.sigmoid(self.beta_temp * raw_beta + self.beta_bias)
        elif (not self.use_difficulty_estimator) and self.de_fallback == 'constant':
            raw_beta = torch.zeros(B, 1, device=semantic_feat.device)
            beta = torch.full((B, 1), 0.5, device=semantic_feat.device)
        elif cls_feat is not None:
            raw_beta = cls_feat.norm(dim=-1, keepdim=True) / (cls_feat.shape[-1] ** 0.5) - 3.0
            beta = torch.sigmoid(raw_beta)
        else:
            raw_beta = torch.zeros(B, 1, device=semantic_feat.device)
            beta = torch.full((B, 1), 0.5, device=semantic_feat.device)

        gate_input = torch.cat([v_pool, s_pool, beta], dim=-1)  # [B, 2D+1]

        if self.global_scalar_gates:
            raw_alpha = self.g_raw_alpha.view(1, 1).expand(B, 1)
        else:
            raw_alpha = self.alpha_net(gate_input)                     # [B, 1] logit
        alpha = torch.sigmoid(self.alpha_temp * raw_alpha + self.alpha_bias)
        alpha_free = alpha
        if self.beta_modulate_alpha:
            alpha = alpha * (1.0 - beta)

        if self.global_scalar_gates and self.use_delta_refinement:
            raw_delta = self.g_raw_delta.view(1, 1).expand(B, 1)
            delta = torch.sigmoid(self.delta_temp * raw_delta + self.delta_bias)
        elif self.use_delta_refinement and self.delta_net is not None:
            raw_delta = self.delta_net(gate_input)                 # [B, 1] logit
            delta = torch.sigmoid(self.delta_temp * raw_delta + self.delta_bias)
        else:
            raw_delta = None
            delta = torch.full((B, 1), 0.0, device=semantic_feat.device)

        #   fused = α·visual_aligned + (1-α)·semantic + δ·f_nonlin
        if is_sequence:
            L_aligned = visual_aligned.shape[1]
            if L_aligned != L_t:
                visual_aligned = visual_aligned.mean(
                    dim=1, keepdim=True).expand(-1, L_t, -1)
                L_aligned = L_t

            visual_aligned_flat = visual_aligned.reshape(B * L_t, D)
            semantic_flat = semantic_feat.reshape(B * L_t, D)

            concat_feats = torch.cat(
                [visual_aligned_flat, semantic_flat], dim=-1)  # [B*L_t, 2D]
            f_nonlin = self.fusion_mlp(concat_feats)           # [B*L_t, D]

            alpha_exp = alpha.repeat_interleave(L_t, dim=0)  # [B*L_t, 1]
            delta_exp = delta.repeat_interleave(L_t, dim=0)  # [B*L_t, 1]

            fused_flat = (alpha_exp * visual_aligned_flat +
                          (1.0 - alpha_exp) * semantic_flat +
                          delta_exp * f_nonlin)               # [B*L_t, D]

            fused_feat = fused_flat.reshape(B, L_t, D)        # [B, L_t, D]
        else:
            concat_feats = torch.cat([v_pool, s_pool], dim=-1)        # [B, 2D]
            f_nonlin = self.fusion_mlp(concat_feats)                   # [B, D]
            fused_feat = (alpha * v_pool +
                          (1.0 - alpha) * s_pool +
                          delta * f_nonlin)                            # [B, D]

        fused_feat = self.output_proj(fused_feat) + fused_feat

        gate_info = {
            'alpha': alpha,                
            'alpha_free': alpha_free,      
            'beta': beta,                  
            'delta': delta,                
            'v_pool': v_pool,              
            's_pool': s_pool,              
            'raw_alpha': raw_alpha,        # [B, 1] — pre-sigmoid
            'raw_beta': raw_beta,          # [B, 1] — pre-sigmoid
            'raw_delta': raw_delta,        
            'attn_v2t': attn_v2t,          
            'attn_t2v': attn_t2v,          
        }

        return fused_feat, gate_info

class MVLT_CASCADE(nn.Module):
    """MVLT with CASCADE (Cross-modal Adaptive Semantic Context-Aware Dynamic Ensemble)."""

    def __init__(self, img_size=(112, 448), patch_size=16, in_chans=3,
                 embed_dim=1024, depth=24, num_heads=16,
                 decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16,
                 mlp_ratio=4., norm_layer=nn.LayerNorm,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.,
                 txt_max_len=27, num_char_class=38,
                 iter_correct=3,
                 iter_train=4,
                 qkv_bias=True,
                 use_cascade=True,
                 cascade_reduction=4,
                 cascade_position='both',
                 use_cross_attention=True,
                 use_difficulty_estimator=True,
                 use_delta_refinement=True,
                 cascade_num_heads=8,
                 cascade_attn_dropout=0.1,
                 use_gradient_checkpointing=False,
                 beta_modulate_alpha=False,
                 de_fallback='cls_norm',
                 global_scalar_gates=False,
                 align_renorm='l1',
                 ):
        super().__init__()

        self.img_size = img_size
        self.num_patches_h = img_size[0] // patch_size
        self.num_patches_w = img_size[1] // patch_size
        self.txt_max_len = txt_max_len
        self.num_char_class = num_char_class
        self.decoder_embed_dim = decoder_embed_dim
        self.iter_correct = iter_correct
        self.iter_train = iter_train
        self.use_cascade = use_cascade
        self.cascade_position = cascade_position
        self.use_cross_attention = use_cross_attention
        self.use_difficulty_estimator = use_difficulty_estimator
        self.use_delta_refinement = use_delta_refinement
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.beta_modulate_alpha = beta_modulate_alpha
        self.de_fallback = de_fallback
        self.global_scalar_gates = global_scalar_gates
        self.align_renorm = align_renorm

        # ------------------------------------------------------------------
        # ------------------------------------------------------------------
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(
            1, num_patches + 1, embed_dim), requires_grad=False)
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([
            Block(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio,
                  qkv_bias=qkv_bias, drop_path=dpr[i], norm_layer=norm_layer)
            for i in range(depth)])

        self.norm = norm_layer(embed_dim)

        # ------------------------------------------------------------------
        # ------------------------------------------------------------------
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim, bias=True)

        self.text_mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.text_proj = nn.Linear(self.num_char_class, decoder_embed_dim, False)

        decoder_token_num = num_patches + 1 + self.txt_max_len
        self.decoder_pos_embed = nn.Parameter(torch.zeros(
            1, decoder_token_num, decoder_embed_dim), requires_grad=False)

        decoder_dpr = [x.item() for x in torch.linspace(0, drop_path_rate, decoder_depth)]
        self.decoder_blocks = nn.ModuleList([
            Block(dim=decoder_embed_dim, num_heads=decoder_num_heads,
                  mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                  drop_path=decoder_dpr[i], norm_layer=norm_layer)
            for i in range(decoder_depth)])

        self.decoder_norm = norm_layer(decoder_embed_dim)
        self.decoder_text_pred = nn.Linear(decoder_embed_dim, self.num_char_class, bias=True)

        self._init_pos_embed_and_tokens()
        self.apply(self._init_weights)  

        if self.use_cascade and self.cascade_position != 'none':
            cascade_kwargs = dict(
                dim=decoder_embed_dim,
                reduction_ratio=cascade_reduction,
                num_heads=cascade_num_heads,
                attn_dropout=cascade_attn_dropout,
                use_cross_attention=use_cross_attention,
                use_difficulty_estimator=use_difficulty_estimator,
                use_delta_refinement=use_delta_refinement,
                beta_modulate_alpha=beta_modulate_alpha,
                de_fallback=de_fallback,
                global_scalar_gates=global_scalar_gates,
                align_renorm=align_renorm,
            )

            if self.cascade_position in ['decoder', 'both']:
                self.cascade_decoder = CASCADE(**cascade_kwargs)
                print(f"[CASCADE] decoder position: "
                      f"CA={use_cross_attention}, "
                      f"DiffEst={use_difficulty_estimator}, "
                      f"Delta={use_delta_refinement}")

            if self.cascade_position in ['iterative', 'both']:
                self.cascade_iterative = CASCADE(**cascade_kwargs)
                print(f"[CASCADE] iterative position: "
                      f"CA={use_cross_attention}, "
                      f"DiffEst={use_difficulty_estimator}, "
                      f"Delta={use_delta_refinement}")
        else:
            print(f"[CASCADE] disabled "
                  f"(use_cascade={use_cascade}, cascade_position={cascade_position})")

        self._last_gate_info = {}

    def _init_pos_embed_and_tokens(self):
        pos_embed = get_2d_sincos_pos_embed(
            self.pos_embed.shape[-1],
            (self.num_patches_h, self.num_patches_w), cls_token=True)
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        append_len = self.txt_max_len
        decoder_pos_embed = get_2d_sincos_pos_embed(
            self.decoder_pos_embed.shape[-1],
            (self.num_patches_h, self.num_patches_w),
            cls_token=True, append_len=append_len)
        self.decoder_pos_embed.data.copy_(
            torch.from_numpy(decoder_pos_embed).float().unsqueeze(0))

        w = self.patch_embed.proj.weight.data
        torch.nn.init.xavier_uniform_(w.view([w.shape[0], -1]))

        torch.nn.init.normal_(self.cls_token, std=.02)
        torch.nn.init.normal_(self.text_mask_token, std=.02)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'pos_embed', 'cls_token', 'decoder_pos_embed', 'text_mask_token'}

    def get_last_gate_info(self):
        return self._last_gate_info

    def cascade_parameter_count(self):
        return sum(p.numel() for n, p in self.named_parameters()
                   if p.requires_grad and 'cascade' in n)

    def forward_encoder(self, x):
        x = self.patch_embed(x)
        x = x + self.pos_embed[:, 1:, :]
        cls_token = self.cls_token + self.pos_embed[:, :1, :]
        cls_tokens = cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        for blk in self.blocks:
            if self.use_gradient_checkpointing and self.training:
                x = checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)
        x = self.norm(x)

        return x

    def forward_decoder(self, x, text, training=False):
        batch_size = x.shape[0]
        x = self.decoder_embed(x)  # [B, num_patches+1, decoder_embed_dim]

        text_mask_tokens = self.text_mask_token.expand(
            batch_size, self.txt_max_len, -1)

        v = x                                  # [B, num_patches+1, D]
        v_cls = x[:, 0:1, :]                   # [B, 1, D] — CLS token
        v_patches = x[:, 1:, :]                 

        t = text_mask_tokens
        x_full = torch.cat([v, t], dim=1)
        x_full = x_full + self.decoder_pos_embed

        for blk in self.decoder_blocks:
            if self.use_gradient_checkpointing and self.training:
                x_full = checkpoint.checkpoint(blk, x_full)
            else:
                x_full = blk(x_full)

        t = x_full[:, -self.txt_max_len:, :]
        t = self.decoder_norm(t)

        if self.use_cascade and self.cascade_position in ['decoder', 'both']:
            t_fused, gate_info = self.cascade_decoder(
                visual_feat=v_patches,       # [B, N, D]
                semantic_feat=t,             # [B, txt_max_len, D]
                cls_feat=v_cls.squeeze(1)    # [B, D]
            )
            t = t_fused
            self._last_gate_info['decoder'] = {k: v for k, v in gate_info.items()}

        t = self.decoder_text_pred(t)
        res = t
        res_iter_list = []

        max_iters = self.iter_train if training else self.iter_correct

        for i in range(max_iters):
            tokens = torch.softmax(t, dim=-1)
            tokens = tokens.detach()
            embed = self.text_proj(tokens)

            out = (tokens.argmax(dim=-1) == 1)
            cum = out.cumsum(-1) < 1
            cum = out.cumsum(-1) < 2
            cum[:, 0] = False
            cum = cum.unsqueeze(-1)
            cum = cum.expand(-1, -1, self.decoder_embed_dim)

            embed = torch.where(cum, embed, text_mask_tokens)

            x_full = torch.cat((v, embed), 1)
            x_full = x_full + self.decoder_pos_embed

            for blk in self.decoder_blocks:
                if self.use_gradient_checkpointing and self.training:
                    x_full = checkpoint.checkpoint(blk, x_full)
                else:
                    x_full = blk(x_full)

            t = x_full[:, -self.txt_max_len:, :]
            t = self.decoder_norm(t)

            if (self.use_cascade and
                    hasattr(self, 'cascade_iterative') and
                    self.cascade_position in ['iterative', 'both']):
                t_fused, gate_info = self.cascade_iterative(
                    visual_feat=v_patches,
                    semantic_feat=t,
                    cls_feat=v_cls.squeeze(1)
                )
                t = t_fused
                self._last_gate_info[f'iterative_{i}'] = {
                    k: v for k, v in gate_info.items()
                }

            t = self.decoder_text_pred(t)
            res_iter_list.append(t)

        return res, res_iter_list

    def forward(self, imgs, text, training=False):
        """Return (res, res_iter_list, visual_feat) in training and (res, res_iter_list) otherwise."""
        latent = self.forward_encoder(imgs)
        res, res_iter_list = self.forward_decoder(latent, text, training=training)
        if training:
            visual_feat = latent.mean(dim=1)
            visual_feat = F.normalize(visual_feat, dim=-1)
            return res, res_iter_list, visual_feat
        return res, res_iter_list

def mvlt_vit_base_patch16_cascade(**kwargs):
    model = MVLT_CASCADE(
        patch_size=16, embed_dim=768, depth=12, num_heads=12,
        decoder_embed_dim=512, decoder_depth=4, decoder_num_heads=8,
        mlp_ratio=4, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model

def mvlt_vit_large_patch16_cascade(**kwargs):
    """MVLT-Large + CASCADE"""
    model = MVLT_CASCADE(
        patch_size=16, embed_dim=1024, depth=24, num_heads=16,
        decoder_embed_dim=512, decoder_depth=4, decoder_num_heads=8,
        mlp_ratio=4, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model

def mvlt_vit_huge_patch14_cascade(**kwargs):
    """MVLT-Huge + CASCADE"""
    model = MVLT_CASCADE(
        patch_size=14, embed_dim=1280, depth=32, num_heads=16,
        decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16,
        mlp_ratio=4, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model

mvlt_vit_base_patch16_cascade = mvlt_vit_base_patch16_cascade
mvlt_vit_large_patch16_cascade = mvlt_vit_large_patch16_cascade
mvlt_vit_huge_patch14_cascade = mvlt_vit_huge_patch14_cascade
