import torch
import torch.nn as nn
from .dinov3_encoder import Dinov3_encoder
# from .q_former import MultiScaleQFormer
from .q_former1 import MultiScaleQFormer

class DoubleConv(nn.Module):
    """双重卷积模块"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class Down(nn.Module):
    """下采样模块"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)

class Up(nn.Module):
    """上采样模块"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # 输入尺寸不匹配时进行处理
        diff_y = x2.size()[2] - x1.size()[2]
        diff_x = x2.size()[3] - x1.size()[3]
        
        x1 = nn.functional.pad(x1, [diff_x // 2, diff_x - diff_x // 2,
                                  diff_y // 2, diff_y - diff_y // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class UNet(nn.Module):
    def __init__(self, n_channels=3, n_classes=1, backbone_type='vitl16', use_cls=True,
                 freeze_backbone=True, q_num_queries=128, q_nhead=8, q_depth=2,
                 guidance_layers=(1,2,3,4), dropout=0.0, use_lora=True):
        super(UNet, self).__init__()
        
        self.guidance_layers = set(guidance_layers)
        self.use_lora = use_lora
        
        # ViT编码器
        self.dinov3_encoder = Dinov3_encoder(
            backbone_type=backbone_type,
            freeze_backbone=freeze_backbone,
            use_cls=use_cls,
            use_lora=use_lora,
        )
        
        # UNet编码器路径
        self.inc = (DoubleConv(n_channels, 64))
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        self.down4 = Down(512, 1024)

        vit_dim = self.dinov3_encoder.embed_dim
        unet_channels = [128, 256, 512, 1024]  # 对应down1-down4的输出通道数
        
        self.qformer = MultiScaleQFormer(
            vit_dim=vit_dim,
            unet_channels=unet_channels,
            nhead=q_nhead,
            depth=q_depth,
            num_queries=q_num_queries,
            dropout=dropout
        )
        
        # self.global_align = GlobalAlignModule(in_channels=1024, vit_dim=vit_dim, out_channels=1024)

        self.up1 = Up(1024, 512)
        self.up2 = Up(512, 256)
        self.up3 = Up(256, 128)
        self.up4 = Up(128, 64)
        self.outc = nn.Conv2d(64, n_classes, kernel_size=1)
        
        self._init_trainable_params()

    def _init_trainable_params(self):
        from torch import nn as _nn
        for m in self.modules():
            if isinstance(m, (_nn.Conv2d, _nn.ConvTranspose2d)):
                if m.weight is not None and m.weight.requires_grad:
                    _nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None and m.bias.requires_grad:
                    _nn.init.zeros_(m.bias)

            elif isinstance(m, _nn.BatchNorm2d):
                if m.weight is not None and m.weight.requires_grad:
                    _nn.init.ones_(m.weight)
                if m.bias is not None and m.bias.requires_grad:
                    _nn.init.zeros_(m.bias)

    @staticmethod
    def _flatten_vit(v):
        """将ViT特征转换为token序列格式"""
        if len(v.shape) == 4:  # (B,C,H,W)
            B, C, H, W = v.shape
            return v.flatten(2).transpose(1, 2)  # (B, H*W, C)
        elif len(v.shape) == 3:  # (B,N,D)
            return v
        else:
            raise ValueError(f"Unsupported ViT feature shape: {v.shape}")
            
    def forward(self, x):
        dinov3_features = self.dinov3_encoder(x)  # dict '1'..'4' and 'cls'

        x1 = self.inc(x)        # 原始尺寸, 64通道
        x2 = self.down1(x1)     # 2倍下采样, 128通道
        x3 = self.down2(x2)     # 4倍下采样, 256通道
        x4 = self.down3(x3)     # 8倍下采样, 512通道
        x5 = self.down4(x4)     # 16倍下采样, 1024通道（最深层）

        feats_unet = [x2, x3, x4, x5]
        feats_vit = [
            dinov3_features["1"],
            dinov3_features["2"],
            dinov3_features["3"],
            dinov3_features["4"],
        ]
        feats_fused = self.qformer(feats_unet, feats_vit)
        x2, x3, x4, x5 = feats_fused

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        return logits

def get_unet_qformer(
    n_channels=3,
    n_classes=1,
    backbone_type='vitl16',
    freeze_backbone=True,
    q_num_queries=128,
    q_nhead=8,
    q_depth=2,
    guidance_layers=(1,2,3,4),
    dropout=0.0,
    use_lora=True,
):
    return UNet(
        n_channels=n_channels,
        n_classes=n_classes,
        backbone_type=backbone_type,
        freeze_backbone=freeze_backbone,
        q_num_queries=q_num_queries,
        q_nhead=q_nhead,
        q_depth=q_depth,
        guidance_layers=guidance_layers,
        dropout=dropout,
        use_lora=use_lora,
    )