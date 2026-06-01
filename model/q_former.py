import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.0):
        super().__init__()
        assert d_model % nhead == 0, f"d_model {d_model} not divisible by nhead {nhead}"
        self.d_model = d_model
        self.nhead = nhead
        self.d_head = d_model // nhead
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, key_padding_mask=None):
        B, Lq, D = q.shape
        _, Lk, _ = k.shape
        q = self.q_proj(q).view(B, Lq, self.nhead, self.d_head).transpose(1, 2)  # B,h,Lq,d
        k = self.k_proj(k).view(B, Lk, self.nhead, self.d_head).transpose(1, 2)  # B,h,Lk,d
        v = self.v_proj(v).view(B, Lk, self.nhead, self.d_head).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)               # B,h,Lq,Lk
        if key_padding_mask is not None:
            # key_padding_mask: (B, Lk), True for pads
            mask = key_padding_mask[:, None, None, :].bool()
            att = att.masked_fill(mask, float('-inf'))
        att = F.softmax(att, dim=-1)
        att = self.dropout(att)
        out = att @ v                                                           # B,h,Lq,d
        out = out.transpose(1, 2).contiguous().view(B, Lq, self.d_model)        # B,Lq,D
        return self.o_proj(out)

class TransformerBlock(nn.Module):
    """Self-Attention + FFN"""
    def __init__(self, d_model, nhead, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.mha = MultiHeadAttention(d_model, nhead, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, int(d_model * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(d_model * mlp_ratio), d_model),
        )

    def forward(self, x):
        x = x + self.mha(self.ln1(x), self.ln1(x), self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x

class CrossAttentionBlock(nn.Module):
    """Queries 与 ViT 特征交互的 cross-attn + 自注意"""
    def __init__(self, d_model, nhead=8, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.ln_q = nn.LayerNorm(d_model)
        self.ln_kv = nn.LayerNorm(d_model)
        self.cross = MultiHeadAttention(d_model, nhead, dropout)
        self.self_blk = TransformerBlock(d_model, nhead, mlp_ratio, dropout)

    def forward(self, queries, kv_feats, key_padding_mask=None):
        q = self.ln_q(queries)
        kv = self.ln_kv(kv_feats)
        queries = queries + self.cross(q, kv, kv, key_padding_mask=key_padding_mask)  # cross-attn
        queries = self.self_blk(queries)                                              # self-attn
        return queries

class QFormerPerScale(nn.Module):
    """
    每个UNet尺度一个Q-Former: learnable queries 与 ViT token 交互，输出 Lq 个Q-token。
    """
    def __init__(self, d_model, nhead=8, depth=2, num_queries=16, dropout=0.0):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, num_queries, d_model) / math.sqrt(d_model))
        self.blocks = nn.ModuleList([
            CrossAttentionBlock(d_model, nhead=nhead, mlp_ratio=4.0, dropout=dropout)
            for _ in range(depth)
        ])

    def forward(self, vit_tokens, key_padding_mask=None):
        B = vit_tokens.shape[0]
        q = self.queries.expand(B, -1, -1).contiguous()
        for blk in self.blocks:
            q = blk(q, vit_tokens, key_padding_mask=key_padding_mask)
        return q  # (B, Lq, D)

class FusionBlock(nn.Module):
    """
    使用 FiLM(γ, β) + 门控残差把 Q-token 注入到 UNet (B,C,H,W) 特征。
    d_model: ViT/Q-Former 表达维度（=ViT embed_dim）
    out_channels: 当前UNet层的通道数
    """
    def __init__(self, d_model, out_channels):
        super().__init__()
        self.proj = nn.Linear(d_model, 2 * out_channels)  # 生成 gamma, beta
        self.gate = nn.Sequential(nn.Conv2d(out_channels, out_channels, 1), nn.Sigmoid())
        self.align = nn.Conv2d(out_channels, out_channels, 1)

    def forward(self, x, q_tokens):
        # x: (B,C,H,W), q_tokens: (B,Lq,D)
        B, C, H, W = x.shape
        q_mean = q_tokens.mean(dim=1)                # (B, D)
        gb = self.proj(q_mean).view(B, 2, C)         # (B, 2, C)
        gamma, beta = gb[:, 0], gb[:, 1]             # (B, C)

        x_mod = x * (1 + gamma[:, :, None, None]) + beta[:, :, None, None]
        g = self.gate(x_mod)
        out = x + self.align(g * x_mod)              # 门控残差
        return out

class WeightedSumFusion(nn.Module):
    """
    最简单的加权和融合：
    - 将 Q-tokens 沿 token 维求均值并线性投影到 C
    - 扩展为 (B, C, H, W) 后，与 x 做 out = α·x + (1-α)·q_map
    - α 为可学习通道权重，经 Sigmoid 约束到 (0,1)
    """
    def __init__(self, d_model, out_channels, init_alpha=0.5):
        super().__init__()
        self.q_proj = nn.Linear(d_model, out_channels)
        # 通道级可学习权重，初始为 0 => sigmoid(0)=0.5
        self.alpha = nn.Parameter(torch.full((out_channels,), init_alpha))

    def forward(self, x, q_tokens):
        # x: (B,C,H,W), q_tokens: (B,Lq,D)
        B, C, H, W = x.shape
        q_mean = q_tokens.mean(dim=1)                  # (B, D)
        q_feat = self.q_proj(q_mean)                   # (B, C)
        q_map = q_feat[:, :, None, None].expand(-1, -1, H, W)  # (B, C, H, W)

        w = torch.sigmoid(self.alpha)[None, :, None, None]     # (1, C, 1, 1)
        out = w * x + (1.0 - w) * q_map
        return out

class MultiScaleQFormer(nn.Module):
    """
    封装：给每个UNet下采样层一个独立的Q-Former + Fusion。
    """
    def __init__(self, vit_dim, unet_channels, nhead=8, depth=2, num_queries=16, dropout=0.0):
        super().__init__()
        self.per_scale_q = nn.ModuleList([
            QFormerPerScale(vit_dim, nhead=nhead, depth=depth, num_queries=num_queries, dropout=dropout)
            for _ in unet_channels
        ])
        # self.fusions = nn.ModuleList([
        #     FusionBlock(d_model=vit_dim, out_channels=c) for c in unet_channels
        # ])
        self.fusions = nn.ModuleList([
            WeightedSumFusion(d_model=vit_dim, out_channels=c) for c in unet_channels
        ])


    @staticmethod
    def _flatten_vit(v):
        # 支持 (B,N,D) 或 (B,D,H,W) 两种输入，统一成 (B,N,D)
        if v.dim() == 3:
            return v
        elif v.dim() == 4:
            B, D, H, W = v.shape
            return v.permute(0, 2, 3, 1).reshape(B, H * W, D).contiguous()
        else:
            raise ValueError(f"Unexpected ViT feature shape: {tuple(v.shape)}")

    def forward(self, feats_unet, feats_vit_list):
        """
        feats_unet: List[Tensor]  每层UNet下采样特征 [x2, x3, x4, x5]
        feats_vit_list: List[Tensor]  对应尺度的ViT特征（(B,N,D)或(B,D,H,W)）长度需匹配
        """
        assert len(feats_unet) == len(feats_vit_list) == len(self.per_scale_q)
        out = []
        for i, (x, fvit, qmod, fuse) in enumerate(zip(feats_unet, feats_vit_list, self.per_scale_q, self.fusions)):
            vit_tokens = self._flatten_vit(fvit)
            q_tokens = qmod(vit_tokens)         # (B, Lq, D)
            x_fused = fuse(x, q_tokens)         # (B, C, H, W)
            out.append(x_fused)
        return out

    def _init_weights(self):
        """初始化模型参数"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        
        # 初始化查询参数
        nn.init.normal_(self.qformer.queries, std=0.02)

