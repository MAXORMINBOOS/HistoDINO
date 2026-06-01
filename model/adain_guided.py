import torch
import torch.nn as nn
import torch.nn.functional as F
import math

def _best_hw_from_target(N: int, target_hw):
    """
    给定 token 个数 N 和目标特征图尺寸 target_hw=(H,W)，选择一个 (h,w)，满足 h*w=N 且 h/w 接近 H/W。
    若找不到更优解，回退到最靠近 sqrt(N) 的因子。
    """
    Ht, Wt = target_hw
    ratio = (Ht / max(Wt, 1)) if (Ht > 0 and Wt > 0) else 1.0
    ideal_h = int(max(1, round(math.sqrt(N * ratio))))
    # 在 ideal_h 附近搜索一个能整除 N 的 h
    best_h, best_cost = 1, float('inf')
    for dh in range(0, min(ideal_h, N) + 1):
        for h in (ideal_h - dh, ideal_h + dh):
            if h < 1 or h > N:
                continue
            if N % h != 0:
                continue
            w = N // h
            cost = abs((h / max(w, 1)) - ratio)
            if cost < best_cost:
                best_cost = cost
                best_h = h
        if best_cost == 0:
            break
    return best_h, N // best_h


def _ensure_vit_nchw(vit_feat: torch.Tensor, expected_c: int, target_hw=None):
    """
    将 ViT 特征统一为 NCHW，通道数为 expected_c。
    支持形状：
      - [B, C, H, W]（若 C=expected_c，直接返回）
      - [B, H, W, C]（若 C=expected_c，permute -> NCHW）
      - [B, N, D]    （若 D=expected_c，重排成 [B, D, h, w]）
      - [B, D]       （若 D=expected_c，全局特征扩展为 [B, D, 1, 1]）
    """
    if vit_feat.dim() == 4:
        B, A, B2, C_or_W = vit_feat.shape
        # Case 1: 已是 [B, C, H, W]
        if vit_feat.shape[1] == expected_c:
            return vit_feat
        # Case 2: 是 [B, H, W, C]
        if vit_feat.shape[-1] == expected_c:
            return vit_feat.permute(0, 3, 1, 2).contiguous()
        # 其它情况不支持（通道维既不是第2维也不是最后一维）
        raise RuntimeError(f"Unexpected 4D ViT feature shape {tuple(vit_feat.shape)} for expected channel {expected_c}.")
    elif vit_feat.dim() == 3:
        B, N, D = vit_feat.shape
        if D != expected_c:
            raise RuntimeError(f"Token feature dim D={D} != expected {expected_c}. 请确保 vit_channels 与 ViT 的 embed_dim 一致。")
        if target_hw is not None:
            h, w = _best_hw_from_target(N, target_hw)
        else:
            h = int(round(math.sqrt(N)))
            while h > 1 and N % h != 0:
                h -= 1
            w = N // h
        return vit_feat.transpose(1, 2).contiguous().reshape(B, D, h, w)
    else:
        raise RuntimeError(f"Unsupported ViT feature dim={vit_feat.dim()}, expected 2, 3 or 4.")

class AdaINGuided(nn.Module):
    def __init__(self, in_channels, vit_channels, use_spatial=False):
        super().__init__()
        self.use_spatial = use_spatial
        self.proj = nn.Conv2d(vit_channels, in_channels, 1, bias=False)
        self.gamma_beta = nn.Conv2d(in_channels, 2 * in_channels, 3, padding=1)

    def forward(self, x, vit_feat):
        if x.dim() == 2 and vit_feat.dim() == 2:
            if vit_feat.shape[-1] != self.proj.in_channels:
                if not hasattr(self, '_dim_calibrator') or self._dim_calibrator.in_features != vit_feat.shape[-1]:
                    self._dim_calibrator = nn.Linear(vit_feat.shape[-1], self.proj.in_channels, bias=False)
                    nn.init.xavier_uniform_(self._dim_calibrator.weight)
                    self._dim_calibrator = self._dim_calibrator.to(vit_feat.device)
                vit_feat = self._dim_calibrator(vit_feat)
            
            proj_weight_2d = self.proj.weight.squeeze(-1).squeeze(-1)  # [out_channels, in_channels]
            v = F.linear(vit_feat, proj_weight_2d, self.proj.bias)
            
            # 对于gamma_beta层（3x3卷积），取中心权重
            gamma_beta_weight_2d = self.gamma_beta.weight[:, :, 1, 1]  # [2*in_channels, in_channels]
            gb = F.linear(v, gamma_beta_weight_2d, self.gamma_beta.bias)
            gamma, beta = gb.chunk(2, dim=1)
            
            mu = x.mean(dim=1, keepdim=True)
            var = x.var(dim=1, keepdim=True, unbiased=False)
            x_norm = (x - mu) / (var + 1e-5).sqrt()
            
            return gamma * x_norm + beta
        
        # 原有的多维处理路径
        v = _ensure_vit_nchw(vit_feat, expected_c=self.proj.in_channels, target_hw=x.shape[-2:])
        v = self.proj(v)  # [N,C,H',W']
        if v.shape[-2:] != x.shape[-2:]:
            v = F.interpolate(v, size=x.shape[-2:], mode='bilinear', align_corners=False)

        gb = self.gamma_beta(v)
        gamma, beta = gb.chunk(2, dim=1)
        
        mu = x.mean(dim=(2,3), keepdim=True)
        var = x.var(dim=(2,3), keepdim=True, unbiased=False)
        x_norm = (x - mu) / (var + 1e-5).sqrt()

        return gamma * x_norm + beta