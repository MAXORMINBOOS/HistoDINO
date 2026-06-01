import torch
import torch.nn as nn
import torch.nn.functional as F

class AdaINGuided(nn.Module):
    def __init__(self, in_channels, vit_channels, use_spatial=False):
        super().__init__()
        self.use_spatial = use_spatial
        self.adapter = nn.Sequential(
            nn.Conv2d(vit_channels, vit_channels//4, 1, bias=False),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(vit_channels//4, vit_channels, 1, bias=False),
        )
        self.norm = nn.BatchNorm2d(vit_channels)
        self.proj = nn.Conv2d(vit_channels, in_channels, 1, bias=False)
        self.gamma_beta = nn.Conv2d(in_channels, 2 * in_channels, 1, bias=False)

        self.alpha = nn.Parameter(torch.tensor(0.8))

        self._init_weights()

    def forward(self, x, vit_feat, cls_feat):
        # Local
        vit_feat = self.norm(self.adapter(vit_feat) + vit_feat)
        vit_feat = self.proj(vit_feat)
        gb = self.gamma_beta(vit_feat)
        gamma, beta = torch.chunk(gb, chunks=2, dim=1)

        if gb.shape[-2:] != x.shape[-2:]:
            gamma = F.interpolate(gamma, size=x.shape[2:], mode='bilinear', align_corners=False)
            beta = F.interpolate(beta, size=x.shape[2:], mode='bilinear', align_corners=False)

        # Gobal
        mu_cls = cls_feat.mean(dim=1, keepdim=True).unsqueeze(-1).unsqueeze(-1)  # [B, 1, 1, 1]
        var_cls = cls_feat.var(dim=1, keepdim=True, unbiased=False).unsqueeze(-1).unsqueeze(-1)  # [B, 1, 1, 1]
        x_norm_cls = (x - mu_cls) / (var_cls + 1e-5).sqrt()

        return (1 - self.alpha) * x_norm_cls + self.alpha * (gamma * x + beta) + x

        # 使用原有特征归一化 (sota with seg)
        # mu = x.mean(dim=(2,3), keepdim=True)
        # var = x.var(dim=(2,3), keepdim=True, unbiased=False)
        # x_norm = (x - mu) / (var + 1e-5).sqrt()
        # return (1 - self.alpha) * x_norm_cls + self.alpha * (gamma * x_norm_cls + beta)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                if m is self.gamma_beta:
                    nn.init.zeros_(m.weight)
                else:
                    nn.init.kaiming_normal_(m.weight, a=0.01, mode='fan_out', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        
