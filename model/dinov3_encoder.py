import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dinov3.hub.backbones import dinov3_vits16, dinov3_vitb16, dinov3_vitl16, dinov3_vit7b16

class Dinov3_encoder(nn.Module):
    def __init__(self, backbone_type='vitb16', freeze_backbone=True, use_cls=False,
                 use_lora=False, lora_rank=4, lora_alpha=8, lora_dropout=0.0):
        super().__init__()
        self.backbone_type = backbone_type
        self.use_lora = use_lora
        self.use_cls = use_cls
        self.freeze_backbone = freeze_backbone
        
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
            'vit7b16': '',
        }

        DINOV3_MODEL_INFO = {
            "vits16": {"embed_dim": 384},
            "vitb16": {"embed_dim": 768},
            "vitl16": {"embed_dim": 1024},
            "vit7b16": {"embed_dim": 4096},
        }

        if backbone_type == 'vits16':
            self.backbone = dinov3_vits16(pretrained=False, use_lora=use_lora)
        elif backbone_type == 'vitb16':
            self.backbone = dinov3_vitb16(pretrained=False, use_lora=use_lora)      
        elif backbone_type == 'vitl16':
            self.backbone = dinov3_vitl16(pretrained=False, use_lora=use_lora)
        elif backbone_type == 'vit7b16':
            self.backbone = dinov3_vit7b16(pretrained=False, use_lora=use_lora)
        else:
            raise ValueError(f"Unsupported backbone type: {backbone_type}")
        
        try:
            state = torch.load(self.pretrained_path[backbone_type], map_location='cpu')
            self.backbone.load_state_dict(state, strict=False)
            print(f"Successfully loaded pretrained weights for {backbone_type}")
        except Exception as e:
            print(f"Warning: Could not load pretrained weights for {backbone_type}: {e}")
        
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        if freeze_backbone and use_lora:
            for name, param in self.backbone.named_parameters():
                param.requires_grad = (not freeze_backbone) or (use_lora and ("lora_" in name))

        if use_cls:
            for name, param in self.backbone.named_parameters():
                if 'cls_token' in name:
                    param.requires_grad = True

        self.embed_dim = DINOV3_MODEL_INFO[backbone_type]["embed_dim"]
        
        # 打印参数冻结/训练状态
        # print("=" * 60)
        # print(f"Backbone: {backbone_type}, freeze_backbone: {freeze_backbone}, use_lora: {use_lora}")
        # for name, param in self.backbone.named_parameters():
        #     status = "冻结" if not param.requires_grad else "训练"
        #     print(f"{name}: {status}")
        # print("=" * 60)
    
    def forward(self, x):
        if self.use_cls:
            result = self.backbone.get_intermediate_layers(
                x, n=self.interaction_indexes[self.backbone_type], reshape=True, return_class_token=True
            )
            feats, cls_tokens = zip(*result)
            return {"1": feats[0], "2": feats[1], "3": feats[2], "4": feats[3]}, {"cls1": cls_tokens[0], "cls2": cls_tokens[1], "cls3": cls_tokens[2], "cls4": cls_tokens[3]}
        else:
            feats = self.backbone.get_intermediate_layers(x, n=self.interaction_indexes[self.backbone_type], reshape=False)
            return {"1": feats[0], "2": feats[1], "3": feats[2], "4": feats[3]}