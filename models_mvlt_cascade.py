# Copyright (c)  Westone Information Industry Inc.
# --------------------------------------------------------
# MVLT with CASCADE Module
# CASCADE: Cross-modal Adaptive Semantic Context-Aware Dynamic Ensemble
#
# 核心设计 (与 ASA 的关键区别):
#   1. Difficulty Estimator — 显式建模场景难度 β ∈ [0,1]
#   2. 可学习 Cross-Attention — 保留完整梯度, 端到端优化视觉↔语义对齐
#   3. 解耦 α/δ 融合 — α 控制视觉/语义比例, δ 控制非线性修正强度
#   4. 高可解释性 — α/β/δ 各有明确语义, 支持可视化和难度分层分析
# --------------------------------------------------------

from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint

from timm.models.vision_transformer import PatchEmbed, Block

from util.pos_embed import get_2d_sincos_pos_embed


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║                    CASCADE 核心模块                                      ║
# ╚══════════════════════════════════════════════════════════════════════════╝

class CASCADE(nn.Module):
    """
    Cross-modal Adaptive Semantic Context-Aware Dynamic Ensemble

    三个核心设计原则:
      P1 — 细粒度可学习对齐: Cross-Attention (保留梯度) 实现视觉↔语义逐位置对应
      P2 — 显式场景自适应: Difficulty Estimator 从 CLS token 预测图像复杂度
      P3 — 解耦可解释融合: α (线性混合比例) + δ (非线性修正强度) 分离控制

    Forward 输入:
      visual_feat  — [B, L_v, D] 视觉 patch 序列 (不含 CLS)
      semantic_feat — [B, L_t, D] 语义字符序列
      cls_feat      — [B, D] ViT CLS token (全局图像上下文)

    Forward 输出:
      fused_feat — [B, L_t, D] 自适应融合特征
      gate_info  — dict {'alpha', 'beta', 'delta', 'attn_weights'} 用于可视化
    """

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
        # beta_modulate_alpha: 显式约束 α_eff = α·(1-β)，
        # 使高难度降低视觉信赖。默认关闭，作为返修消融。
        self.beta_modulate_alpha = beta_modulate_alpha
        # DE 关闭时的 β 来源。cls_norm 保持旧消融可复现；
        # constant 把 β 固定为 0.5，难度通道不再携带信息。
        self.de_fallback = de_fallback

        # ─────────────────────────────────────────────────────────────
        # 组件 1: 双向 Cross-Attention (P1 — 梯度保留!)
        #   visual (query) ↔ semantic (key/value), 不同序列长度互操作
        #   注意: out_proj 零初始化, 使 CASCADE 初始接近恒等映射
        # ─────────────────────────────────────────────────────────────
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

        # ─────────────────────────────────────────────────────────────
        # 组件 2: Difficulty Estimator (P2 — 显式难度建模)
        #   输入: CLS token [B, D] (全局图像信息)
        #   输出: β ∈ [0,1] (0=简单→信赖视觉, 1=困难→依赖语义)
        #   β 是可解释的中间表示, 用于难度分层分析
        # ─────────────────────────────────────────────────────────────
        if use_difficulty_estimator:
            self.difficulty_estimator = nn.Sequential(  # 不含 Sigmoid: 外部温度缩放
                nn.Linear(dim, dim // reduction_ratio),
                nn.GELU(),
                nn.LayerNorm(dim // reduction_ratio),
                nn.Linear(dim // reduction_ratio, 1),
            )
        else:
            self.difficulty_estimator = None

        # ─────────────────────────────────────────────────────────────
        # 组件 3: α-Blender (P3 — 可解释的线性混合)
        #   输入: [v_pool | s_pool | β]  →  α ∈ [0,1]
        #   语义:
        #     α → 1: 视觉特征可靠, 直接使用视觉
        #     α → 0: 视觉特征不可靠, 依赖语义先验
        # ─────────────────────────────────────────────────────────────
        alpha_input_dim = dim * 2 + 1  # vis_pool + sem_pool + beta
        self.alpha_net = nn.Sequential(  # 不含 Sigmoid: 外部温度缩放
            nn.Linear(alpha_input_dim, dim // reduction_ratio),
            nn.GELU(),
            nn.LayerNorm(dim // reduction_ratio),
            nn.Linear(dim // reduction_ratio, 1),
        )

        # ─────────────────────────────────────────────────────────────
        # 组件 4: δ-Refiner (P3 — 独立的非线性修正)
        #   与 α 解耦: δ 控制非线性融合的"注入量"
        #   避免 α 承担两个不可调和的任务
        # ─────────────────────────────────────────────────────────────
        if use_delta_refinement:
            self.delta_net = nn.Sequential(  # 不含 Sigmoid: 外部温度缩放
                nn.Linear(alpha_input_dim, dim // reduction_ratio),
                nn.GELU(),
                nn.LayerNorm(dim // reduction_ratio),
                nn.Linear(dim // reduction_ratio, 1),
            )
        else:
            self.delta_net = None

        # ★ 可学习的门控动态范围参数 (Sigmoid 前: σ(temp · raw + bias))
        #   temp > 1  → 放大样本间差异, temp < 1 → 压缩 (默认 1.0 = 兼容旧权重)
        #   bias 调节操作点 (默认 0.0 = 兼容旧权重)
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

        # ─────────────────────────────────────────────────────────────
        # 组件 5: 非线性融合 MLP
        #   输入: 拼接的 visual_aligned + semantic  →  D 维融合特征
        # ─────────────────────────────────────────────────────────────
        self.fusion_mlp = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
        )

        # 输出投影 (零初始化 → 初始为恒等映射, 不破坏预训练特征)
        self.output_proj = nn.Linear(dim, dim)

        # 权重初始化
        self._init_weights()

    def _init_weights(self):
        """精心设计的初始化策略, 确保 CASCADE 初始接近恒等映射.

        初始化语义:
          - α ≈ 0.12 (sigmoid(-2)): 初始时偏向语义特征 (~88% semantic)
          - δ ≈ 0.12 (sigmoid(-2)): 初始时非线性修正很小
          - β ≈ 0.5  (sigmoid(0)):  初始时不预设场景难度
          - Cross-Attn out_proj = 0:  attention 残差路径初始为零
          - output_proj = 0:         最终输出初始为恒等
        这样 CASCADE 在训练初期 ≈ 恒等映射, 不会破坏预训练特征.
        """
        # ---- Phase 1: 通用初始化 ----
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if m is self.output_proj:
                    # 零初始化 → 残差路径 = 恒等
                    nn.init.constant_(m.weight, 0)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
                elif hasattr(m, 'out_features') and m.out_features == 1 and m.bias is not None:
                    # α / β / δ 输出层 (Sigmoid 前的 Linear):
                    #   小权重 + 偏置=0 (后续 Phase 2 精确设置)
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
                # Zero out_proj → attention 输出归零, 残差保持恒等
                if hasattr(m, 'out_proj') and hasattr(m.out_proj, 'weight'):
                    nn.init.constant_(m.out_proj.weight, 0)
                    if m.out_proj.bias is not None:
                        nn.init.constant_(m.out_proj.bias, 0)

        # ---- Phase 2: 精确设置 α/δ 输出层偏置 ----
        # α_net 最后一层 Linear (Sigmoid 前, 注意已移除 Sequential 内 Sigmoid):
        #   默认 temp=1.0, bias=0.0 → 等价原始 Sigmoid
        #   sigmoid(-1.0) ≈ 0.27 → α ≈ 0.27, 约 73% 语义 + 27% 视觉
        if hasattr(self, 'alpha_net'):
            last_linear = self.alpha_net[-1]  # Sequential: ...→Linear (Sigmoid 已外部化)
            if hasattr(last_linear, 'bias') and last_linear.bias is not None:
                nn.init.constant_(last_linear.bias, -1.0)

        # δ_net 同理: sigmoid(-1.0) ≈ 0.27, 给非线性修正初期更多探索空间
        if hasattr(self, 'delta_net') and self.delta_net is not None:
            last_linear = self.delta_net[-1]
            if hasattr(last_linear, 'bias') and last_linear.bias is not None:
                nn.init.constant_(last_linear.bias, -1.0)

        # difficulty_estimator: 偏置=0 → sigmoid(0)=0.5, 中性难度 (已是默认)

        # ★ Gate Range Parameters (phase 3): 初始保持兼容旧行为
        #   训练中 temp 会逐渐增大 (受 loss 驱动), 扩大动态范围
        #   手动调大 temp + bias 可在不重训的情况下立即扩展 α/β 范围
        pass

    def forward(self, visual_feat, semantic_feat, cls_feat=None):
        """
        Args:
            visual_feat:  [B, L_v, D] — 视觉 patch 特征 (不含 CLS)
            semantic_feat: [B, L_t, D] — 语义字符特征
            cls_feat:     [B, D] 或 None — CLS token 全局上下文

        Returns:
            fused_feat: [B, L_t, D] — 自适应融合特征
            gate_info:  dict with keys {'alpha', 'beta', 'delta', 'attn_v2t', 'attn_t2v'}
        """
        original_shape = semantic_feat.shape
        is_sequence = len(original_shape) == 3

        if is_sequence:
            B, L_t, D = semantic_feat.shape
            L_v = visual_feat.shape[1]
        else:
            B, D = semantic_feat.shape
            L_v = 1
            L_t = 1

        # ════════════════════════════════════════════════════════════
        # Step 1: 双向 Cross-Attention (P1 — 梯度保留!)
        #   CA 关闭时: 跳过, visual/semantic 各自保留原特征
        # ════════════════════════════════════════════════════════════
        attn_v2t = None
        attn_t2v = None

        if self.use_cross_attention and is_sequence:
            # 视觉 → 语义: visual 查询 semantic, 将语义信息注入视觉
            visual_enhanced, attn_v2t = self.cross_attn_v2t(
                query=visual_feat,
                key=semantic_feat,
                value=semantic_feat
            )
            # 语义 → 视觉: semantic 查询 visual, 将视觉信息注入语义
            semantic_enhanced, attn_t2v = self.cross_attn_t2v(
                query=semantic_feat,
                key=visual_feat,
                value=visual_feat
            )

            # 残差连接 + LayerNorm
            visual_feat = self.ca_norm_v(visual_feat + visual_enhanced)
            semantic_feat = self.ca_norm_t(semantic_feat + semantic_enhanced)

        # ════════════════════════════════════════════════════════════
        # Step 2: 视觉→语义对齐
        #   CA 开启: 通过 Cross-Attention 权重投影 (保留梯度!)
        #   CA 关闭: 均值池化后广播 (与 ASA v1 相同)
        # ════════════════════════════════════════════════════════════
        if attn_v2t is not None and is_sequence:
            # 通过注意力权重投影: attn_v2t [B, L_v, L_t] → [B, L_t, L_v]
            attn_aligned = attn_v2t.transpose(1, 2)              # [B, L_t, L_v]
            if self.align_renorm == 'softmax':
                attn_aligned = F.softmax(attn_aligned, dim=-1)
            else:
                attn_aligned = attn_aligned / (
                    attn_aligned.sum(dim=-1, keepdim=True) + 1e-8)
            visual_aligned = torch.bmm(attn_aligned, visual_feat)  # [B, L_t, D]
        elif is_sequence:
            # 均值池化 + 广播 (降级方案)
            visual_aligned = visual_feat.mean(
                dim=1, keepdim=True).expand(-1, L_t, -1)         # [B, L_t, D]
        else:
            visual_aligned = visual_feat.unsqueeze(1)            # [B, 1, D]

        # ════════════════════════════════════════════════════════════
        # Step 3: 池化 → 门控输入准备
        # ════════════════════════════════════════════════════════════
        if is_sequence:
            v_pool = visual_aligned.mean(dim=1)   # [B, D]
            s_pool = semantic_feat.mean(dim=1)    # [B, D]
        else:
            v_pool = visual_aligned.squeeze(1)    # [B, D]
            s_pool = semantic_feat                # [B, D]

        # ════════════════════════════════════════════════════════════
        # Step 4: Difficulty Estimator (P2 — 显式难度)
        # ════════════════════════════════════════════════════════════
        if self.global_scalar_gates:
            raw_beta = self.g_raw_beta.view(1, 1).expand(B, 1)
            beta = torch.sigmoid(self.beta_temp * raw_beta + self.beta_bias)
        elif self.use_difficulty_estimator and cls_feat is not None:
            raw_beta = self.difficulty_estimator(cls_feat)          # [B, 1] logit
            beta = torch.sigmoid(self.beta_temp * raw_beta + self.beta_bias)
        elif (not self.use_difficulty_estimator) and self.de_fallback == 'constant':
            # 干净消融: 不注入 CLS 范数，β 通道为常数，梯度不经过难度代理
            raw_beta = torch.zeros(B, 1, device=semantic_feat.device)
            beta = torch.full((B, 1), 0.5, device=semantic_feat.device)
        elif cls_feat is not None:
            # 旧行为 (de_fallback=cls_norm): CLS 范数代理。会让 “无 DE” 仍带难度信号。
            raw_beta = cls_feat.norm(dim=-1, keepdim=True) / (cls_feat.shape[-1] ** 0.5) - 3.0
            beta = torch.sigmoid(raw_beta)
        else:
            raw_beta = torch.zeros(B, 1, device=semantic_feat.device)
            beta = torch.full((B, 1), 0.5, device=semantic_feat.device)

        # ════════════════════════════════════════════════════════════
        # Step 5: α-Blender + δ-Refiner (P3 — 解耦融合)
        # ════════════════════════════════════════════════════════════
        gate_input = torch.cat([v_pool, s_pool, beta], dim=-1)  # [B, 2D+1]

        # α: 视觉信赖度 (0 = 全靠语义, 1 = 全靠视觉)
        if self.global_scalar_gates:
            raw_alpha = self.g_raw_alpha.view(1, 1).expand(B, 1)
        else:
            raw_alpha = self.alpha_net(gate_input)                     # [B, 1] logit
        alpha = torch.sigmoid(self.alpha_temp * raw_alpha + self.alpha_bias)
        alpha_free = alpha
        if self.beta_modulate_alpha:
            # 高 β (更难) 压低视觉权重，使 α 与 β 的语义一致
            alpha = alpha * (1.0 - beta)

        # δ: 非线性修正强度
        if self.global_scalar_gates and self.use_delta_refinement:
            raw_delta = self.g_raw_delta.view(1, 1).expand(B, 1)
            delta = torch.sigmoid(self.delta_temp * raw_delta + self.delta_bias)
        elif self.use_delta_refinement and self.delta_net is not None:
            raw_delta = self.delta_net(gate_input)                 # [B, 1] logit
            delta = torch.sigmoid(self.delta_temp * raw_delta + self.delta_bias)
        else:
            raw_delta = None
            delta = torch.full((B, 1), 0.0, device=semantic_feat.device)

        # ════════════════════════════════════════════════════════════
        # Step 6: 融合 (可解释的 α-blending)
        #   fused = α·visual_aligned + (1-α)·semantic + δ·f_nonlin
        # ════════════════════════════════════════════════════════════
        if is_sequence:
            # ★ 显式确定对齐后的序列长度 (防御性编程)
            # visual_aligned 经过 Step 2 应对齐到语义序列长度 L_t
            L_aligned = visual_aligned.shape[1]
            if L_aligned != L_t:
                # 异常情况: 通过均值池化强制对齐
                visual_aligned = visual_aligned.mean(
                    dim=1, keepdim=True).expand(-1, L_t, -1)
                L_aligned = L_t

            # 展平: [B, L_t, D] → [B*L_t, D]
            visual_aligned_flat = visual_aligned.reshape(B * L_t, D)
            semantic_flat = semantic_feat.reshape(B * L_t, D)

            # 非线性融合 MLP: 逐位置拼接
            concat_feats = torch.cat(
                [visual_aligned_flat, semantic_flat], dim=-1)  # [B*L_t, 2D]
            f_nonlin = self.fusion_mlp(concat_feats)           # [B*L_t, D]

            # α-blending 权重广播: [B*L_t, 1] × [B*L_t, D] → [B*L_t, D]
            alpha_exp = alpha.repeat_interleave(L_t, dim=0)  # [B*L_t, 1]
            delta_exp = delta.repeat_interleave(L_t, dim=0)  # [B*L_t, 1]

            # 核心融合公式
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

        # 输出投影 + 残差 (零初始化 → 初始为恒等)
        fused_feat = self.output_proj(fused_feat) + fused_feat

        # 组装门控信息用于可视化和日志
        gate_info = {
            'alpha': alpha,                # [B, 1] — 实际用于融合的视觉信赖度
            'alpha_free': alpha_free,      # [B, 1] — 调制前的 α
            'beta': beta,                  # [B, 1] — 场景难度
            'delta': delta,                # [B, 1] — 非线性修正强度
            'v_pool': v_pool,              # [B, D] — 池化后的视觉特征
            's_pool': s_pool,              # [B, D] — 池化后的语义特征
            'raw_alpha': raw_alpha,        # [B, 1] — pre-sigmoid
            'raw_beta': raw_beta,          # [B, 1] — pre-sigmoid
            'raw_delta': raw_delta,        # [B, 1] 或 None
            'attn_v2t': attn_v2t,          # [B, L_v, L_t] 或 None
            'attn_t2v': attn_t2v,          # [B, L_t, L_v] 或 None
        }

        return fused_feat, gate_info


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║                    MVLT + CASCADE 完整模型                               ║
# ╚══════════════════════════════════════════════════════════════════════════╝

class MVLT_CASCADE(nn.Module):
    """
    MVLT with CASCADE (Cross-modal Adaptive Semantic Context-Aware Dynamic Ensemble)

    改进点 (vs ASA):
      1. Difficulty Estimator — 显式建模场景难度 β
      2. 可学习 Cross-Attention — 保留梯度, 端到端优化
      3. 解耦 α/δ 融合 — 线性混合和非线性修正式分离
      4. 高可解释性 — 每个门控信号有明确语义

    消融开关:
      --use_cross_attention      控制 P1 (Cross-Attention 细粒度对齐)
      --use_difficulty_estimator 控制 P2 (Difficulty Estimator 场景难度)
      --use_delta_refinement     控制 P3 (δ-Refiner 非线性修正)
      --cascade_position         控制插入位置 (decoder/iterative/both/none)
    """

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
        # MAE Encoder (与原始 MVLT 相同)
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
        # MAE Decoder (与原始 MVLT 相同)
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

        # ══════════════════════════════════════════════════════════════
        # 初始化 Encoder/Decoder (在创建 CASCADE 前)
        #   CRITICAL: 必须先用 self.apply 初始化 encoder/decoder,
        #   再创建 CASCADE 子模块。否则 self.apply 会覆盖 CASCADE 的
        #   精心设置的偏置 (如 α_net 的 bias=-2.0 → 0.0)。
        # ══════════════════════════════════════════════════════════════
        self._init_pos_embed_and_tokens()
        self.apply(self._init_weights)  # 仅初始化 encoder/decoder, CASCADE 尚未创建

        # ══════════════════════════════════════════════════════════════
        # CASCADE 模块 (★ 核心创新) — 在 encoder/decoder 初始化后创建
        # ══════════════════════════════════════════════════════════════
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

        # 用于记录最新的门控值 (TensorBoard 日志)
        self._last_gate_info = {}

    def _init_pos_embed_and_tokens(self):
        """初始化位置编码、CLS token 和 patch embedding (不调用 self.apply).

        CRITICAL: self.apply(self._init_weights) 在 __init__ 中 CASCADE 创建前调用,
        确保不会覆盖 CASCADE 子模块的偏置.
        """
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
        """返回最近一次前向的门控信息, 用于 TensorBoard 日志"""
        return self._last_gate_info

    def cascade_parameter_count(self):
        """CASCADE 子模块参数量，用于开销报告。"""
        return sum(p.numel() for n, p in self.named_parameters()
                   if p.requires_grad and 'cascade' in n)

    # ╔════════════════════════════════════════════════════════════════════╗
    # ║  Forward 方法                                                      ║
    # ╚════════════════════════════════════════════════════════════════════╝

    def forward_encoder(self, x):
        """编码器前向 (与原始 MVLT 相同)"""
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
        """
        解码器前向 (含 CASCADE 模块)

        Args:
            x: 编码器输出 [B, num_patches+1, embed_dim]
            text: 文本标签
            training: 是否训练模式

        Returns:
            res: 初始预测 [B, txt_max_len, num_class]
            res_iter_list: 迭代修正预测列表
        """
        batch_size = x.shape[0]
        x = self.decoder_embed(x)  # [B, num_patches+1, decoder_embed_dim]

        text_mask_tokens = self.text_mask_token.expand(
            batch_size, self.txt_max_len, -1)

        # 分离 CLS token 和 patch 特征
        v = x                                  # [B, num_patches+1, D]
        v_cls = x[:, 0:1, :]                   # [B, 1, D] — CLS token
        v_patches = x[:, 1:, :]                 # [B, N, D] — patch 特征

        # 拼接视觉 + 文本掩码 → Decoder 输入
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

        # ══════════════════════════════════════════════════════════
        # CASCADE-Decoder: 首次解码后的跨模态对齐
        # ══════════════════════════════════════════════════════════
        if self.use_cascade and self.cascade_position in ['decoder', 'both']:
            t_fused, gate_info = self.cascade_decoder(
                visual_feat=v_patches,       # [B, N, D]
                semantic_feat=t,             # [B, txt_max_len, D]
                cls_feat=v_cls.squeeze(1)    # [B, D]
            )
            # 软更新: t = t + fused (通过 output_proj 的零初始化, 初始≈恒等)
            t = t_fused
            self._last_gate_info['decoder'] = {k: v for k, v in gate_info.items()}

        # 文本预测
        t = self.decoder_text_pred(t)
        res = t
        res_iter_list = []

        max_iters = self.iter_train if training else self.iter_correct

        for i in range(max_iters):
            # 自回归: softmax → 取最大值 → embed → 回填 decoder
            tokens = torch.softmax(t, dim=-1)
            tokens = tokens.detach()
            embed = self.text_proj(tokens)

            # Mask: 找到 [EOS] 位置, 之后的 token 用 text_mask_token 填充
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

            # ══════════════════════════════════════════════════════
            # CASCADE-Iterative: 迭代修正中的跨模态对齐
            # ══════════════════════════════════════════════════════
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
        """
        完整前向传播

        Returns:
            training=True:  (res, res_iter_list, visual_feat)
            training=False: (res, res_iter_list)
        """
        latent = self.forward_encoder(imgs)
        res, res_iter_list = self.forward_decoder(latent, text, training=training)
        if training:
            visual_feat = latent.mean(dim=1)
            visual_feat = F.normalize(visual_feat, dim=-1)
            return res, res_iter_list, visual_feat
        return res, res_iter_list


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║                    模型构建函数 (兼容 timm 风格)                         ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def mvlt_vit_base_patch16_cascade(**kwargs):
    """MVLT-Base + CASCADE (推荐配置)"""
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


# 推荐架构别名
mvlt_vit_base_patch16_cascade = mvlt_vit_base_patch16_cascade
mvlt_vit_large_patch16_cascade = mvlt_vit_large_patch16_cascade
mvlt_vit_huge_patch14_cascade = mvlt_vit_huge_patch14_cascade
