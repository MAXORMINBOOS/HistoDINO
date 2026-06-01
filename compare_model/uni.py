import os
import torch
from torchvision import transforms
import torch.nn as nn
import timm # 0.9.8

class UniModel(nn.Module):
    def __init__(self, num_class=2):
        super().__init__()
        self.encoder = self.get_encoder()
        self.classifier = nn.Linear(1536, num_class)
        
    def forward(self, x):
        # encoder输出: torch.Size([batch_size, 1536])
        features = self.encoder(x)
        # 通过分类头: torch.Size([batch_size, num_class])
        output = self.classifier(features)
        return output
    
    def get_encoder(self):
        timm_kwargs = {
            'model_name': 'vit_giant_patch14_224',
            'img_size': 224, 
            'patch_size': 14, 
            'depth': 24,
            'num_heads': 24,
            'init_values': 1e-5, 
            'embed_dim': 1536,
            'mlp_ratio': 2.66667*2,
            'num_classes': 0, 
            'no_embed_class': True,
            'mlp_layer': timm.layers.SwiGLUPacked, 
            'act_layer': torch.nn.SiLU, 
            'reg_tokens': 8, 
            'dynamic_img_size': True
        }
        encoder = timm.create_model(**timm_kwargs)
        encoder.load_state_dict(torch.load("/root/autodl-tmp/Path_dinov3/checkpoints/pytorch_model.bin", map_location="cpu"), strict=True)
        return encoder

def get_uni(num_classes=2):
    return UniModel(num_classes)

# 测试代码
if __name__ == "__main__":
    model = UniModel(num_classes=6)  # 正确：传入类别数
    test_input = torch.rand(1, 3, 224, 224)  # 创建测试输入
    output = model(test_input)  # 进行前向传播
    print(f"输出形状: {output.shape}")  # 打印输出形状



