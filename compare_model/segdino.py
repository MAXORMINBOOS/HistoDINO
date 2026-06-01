import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from dinov3.hub.backbones import dinov3_vits16, dinov3_vitb16, dinov3_vitl16, dinov3_vit7b16

def _make_scratch(in_shape, out_shape, groups=1, expand=False):
    scratch = nn.Module()
    out_shape1 = out_shape
    out_shape2 = out_shape
    out_shape3 = out_shape
    out_shape4 = out_shape
    scratch.layer1_rn = nn.Conv2d(in_shape[0], out_shape1, kernel_size=3, stride=1, padding=1, bias=False, groups=groups)
    scratch.layer2_rn = nn.Conv2d(in_shape[1], out_shape2, kernel_size=3, stride=1, padding=1, bias=False, groups=groups)
    scratch.layer3_rn = nn.Conv2d(in_shape[2], out_shape3, kernel_size=3, stride=1, padding=1, bias=False, groups=groups)
    scratch.layer4_rn = nn.Conv2d(in_shape[3], out_shape4, kernel_size=3, stride=1, padding=1, bias=False, groups=groups)
    return scratch

class DPTHead(nn.Module):
    def __init__(
        self, 
        nclass,
        in_channels, 
        features=256, 
        use_bn=False, 
        out_channels=[256, 512, 1024],
    ):
        super(DPTHead, self).__init__()
        self.projects = nn.ModuleList([
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channel,
                kernel_size=1,
                stride=1,
                padding=0,
            ) for out_channel in out_channels
        ])
        
        self.scratch = _make_scratch(
            out_channels,
            features,
            groups=1,
            expand=False,
        )
        self.scratch.stem_transpose = None
        self.scratch.output_conv = nn.Conv2d(features*4, nclass, kernel_size=1, stride=1, padding=0)  
    
    def forward(self, out_features, patch_h, patch_w):
        out = []
        for i, x in enumerate(out_features):
            x = x.permute(0, 2, 1).reshape((x.shape[0], x.shape[-1], patch_h, patch_w))
            x = self.projects[i](x)
            out.append(x)
        
        layer_1, layer_2, layer_3, layer_4 = out
        layer_1_rn = self.scratch.layer1_rn(layer_1)
        layer_2_rn = self.scratch.layer2_rn(layer_2)
        layer_3_rn = self.scratch.layer3_rn(layer_3)
        layer_4_rn = self.scratch.layer4_rn(layer_4)
        target_hw = layer_1_rn.shape[-2:]  
        layer_2_up = F.interpolate(layer_2_rn, size=target_hw, mode="bilinear", align_corners=True)
        layer_3_up = F.interpolate(layer_3_rn, size=target_hw, mode="bilinear", align_corners=True)
        layer_4_up = F.interpolate(layer_4_rn, size=target_hw, mode="bilinear", align_corners=True)
        fused = torch.cat([layer_1_rn, layer_2_up, layer_3_up, layer_4_up], dim=1)
        out = self.scratch.output_conv(fused)
        return out

class Dinov3_encoder(nn.Module):
    def __init__(self, backbone_type='vitb16', freeze_backbone=True):
        super().__init__()
        self.backbone_type = backbone_type
        self.interaction_indexes = {
            'vits16': [2, 5, 8, 11],
            'vitb16': [2, 5, 8, 11], 
            'vitl16': [4, 11, 17, 23],
            'vit7b16': [9, 19, 29, 39],
        }

        self.pretrained_path = {
            'vits16': '/root/autodl-tmp/Path_dinov3/checkpoints/dinov3_vits16_pretrain_lvd1689m-08c60483.pth',
            'vitb16': '/root/autodl-tmp/Path_dinov3/checkpoints/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth',
            'vitl16': '/root/autodl-tmp/Path_dinov3/checkpoints/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth',
            'vit7b16': '/root/autodl-fs/dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth',
        }

        if backbone_type == 'vits16':
            self.backbone = dinov3_vits16(pretrained=False)
        elif backbone_type == 'vitb16':
            self.backbone = dinov3_vitb16(pretrained=False)
        elif backbone_type == 'vitl16':
            self.backbone = dinov3_vitl16(pretrained=False)
        elif backbone_type == 'vit7b16':
            self.backbone = dinov3_vit7b16(pretrained=False)
        else:
            raise ValueError(f"Unsupported backbone type: {backbone_type}")
        
        self.backbone.load_state_dict(torch.load(self.pretrained_path[backbone_type], map_location='cuda'), strict=True)
        print(f"Loaded pretrained weights from {self.pretrained_path[backbone_type]}")

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

    def forward(self, x):
        features = self.backbone.get_intermediate_layers(x, n=self.interaction_indexes[self.backbone_type])
        # 返回字典格式的特征
        return features


class DPT(nn.Module):
    def __init__(
        self, 
        encoder_size='base', 
        nclass=2,
        features=128, 
        out_channels=[96, 192, 384, 768], 
        use_bn=False,
        backbone_type = 'vits16'
    ):
        super(DPT, self).__init__()
        
        self.encoder = Dinov3_encoder(backbone_type)
        
        DINOV3_MODEL_INFO = {
            "vits16": {"embed_dim": 384},
            "vitb16": {"embed_dim": 768},
            "vitl16": {"embed_dim": 1024},
            "vit7b16": {"embed_dim": 4096},
        }
        # self.encoder_size = encoder_size
        # self.backbone = backbone
        self.head = DPTHead(nclass, DINOV3_MODEL_INFO[backbone_type]['embed_dim'], features, use_bn, out_channels=out_channels)
        
    def lock_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False
    
    def forward(self, x):
        patch_h, patch_w = x.shape[-2] // 16, x.shape[-1] // 16
        
        features = self.encoder(x)

        out = self.head(features, patch_h, patch_w)
        out = F.interpolate(out, (patch_h * 16, patch_w * 16), mode='bilinear', align_corners=True)
        return out