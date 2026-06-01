import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.model_zoo as model_zoo
from .dinov3_encoder import Dinov3_encoder
from .adain_guided2_cos import AdaINGuided

class Bottleneck(nn.Module):
    """ResNet Bottleneck block"""
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, dilation=1, downsample=None):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
                               dilation=dilation, padding=dilation, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * 4)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride
        self.dilation = dilation

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out

class ResNet50Encoder(nn.Module):
    """ResNet50 encoder for DeepLabv3"""
    
    def __init__(self, output_stride=16, pretrained=True):
        super(ResNet50Encoder, self).__init__()
        self.inplanes = 64
        
        # Configure strides and dilations based on output_stride
        if output_stride == 16:
            strides = [1, 2, 2, 1]
            dilations = [1, 1, 1, 2]
        elif output_stride == 8:
            strides = [1, 2, 1, 1]
            dilations = [1, 1, 2, 4]
        else:
            raise NotImplementedError(f"Output stride {output_stride} not supported")

        # Initial layers
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # ResNet layers (ResNet50: [3, 4, 6, 3])
        self.layer1 = self._make_layer(Bottleneck, 64, 3, stride=strides[0], dilation=dilations[0])
        self.layer2 = self._make_layer(Bottleneck, 128, 4, stride=strides[1], dilation=dilations[1])
        self.layer3 = self._make_layer(Bottleneck, 256, 6, stride=strides[2], dilation=dilations[2])
        self.layer4 = self._make_layer(Bottleneck, 512, 3, stride=strides[3], dilation=dilations[3])
        
        self._init_weight()
        
        if pretrained:
            self._load_pretrained_model()

    def _make_layer(self, block, planes, blocks, stride=1, dilation=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, dilation, downsample))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes, dilation=dilation))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x1 = self.layer1(x)  # 256 channels
        x2 = self.layer2(x1)  # 512 channels  
        x3 = self.layer3(x2)  # 1024 channels
        x4 = self.layer4(x3)  # 2048 channels
        
        return x4, x1, [x1, x2, x3, x4]  # high_level_feat, low_level_feat, layer_feats

    def _init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def _load_pretrained_model(self):
        """Load pretrained ResNet50 weights"""
        try:
            pretrain_dict = model_zoo.load_url('https://download.pytorch.org/models/resnet50-19c8e357.pth')
            model_dict = {}
            state_dict = self.state_dict()
            for k, v in pretrain_dict.items():
                if k in state_dict:
                    model_dict[k] = v
            state_dict.update(model_dict)
            self.load_state_dict(state_dict)
            print("Successfully loaded ResNet50 pretrained weights")
        except Exception as e:
            print(f"Warning: Could not load pretrained weights: {e}")

class ASPPModule(nn.Module):
    """Atrous Spatial Pyramid Pooling module"""
    
    def __init__(self, inplanes, planes, kernel_size, padding, dilation):
        super(ASPPModule, self).__init__()
        self.atrous_conv = nn.Conv2d(inplanes, planes, kernel_size=kernel_size,
                                   stride=1, padding=padding, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self._init_weight()

    def forward(self, x):
        x = self.atrous_conv(x)
        x = self.bn(x)
        return self.relu(x)

    def _init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                torch.nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling"""
    
    def __init__(self, output_stride=16):
        super(ASPP, self).__init__()
        inplanes = 2048  # ResNet50 output channels
        
        if output_stride == 16:
            dilations = [1, 6, 12, 18]
        elif output_stride == 8:
            dilations = [1, 12, 24, 36]
        else:
            raise NotImplementedError

        self.aspp1 = ASPPModule(inplanes, 256, 1, padding=0, dilation=dilations[0])
        self.aspp2 = ASPPModule(inplanes, 256, 3, padding=dilations[1], dilation=dilations[1])
        self.aspp3 = ASPPModule(inplanes, 256, 3, padding=dilations[2], dilation=dilations[2])
        self.aspp4 = ASPPModule(inplanes, 256, 3, padding=dilations[3], dilation=dilations[3])

        self.global_avg_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(inplanes, 256, 1, stride=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )
        
        self.conv1 = nn.Conv2d(1280, 256, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(256)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(0.5)
        self._init_weight()

    def forward(self, x):
        x1 = self.aspp1(x)
        x2 = self.aspp2(x)
        x3 = self.aspp3(x)
        x4 = self.aspp4(x)
        x5 = self.global_avg_pool(x)
        x5 = F.interpolate(x5, size=x4.size()[2:], mode='bilinear', align_corners=True)
        
        x = torch.cat((x1, x2, x3, x4, x5), dim=1)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        
        return self.dropout(x)

    def _init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                torch.nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

class Decoder(nn.Module):
    """DeepLabv3 Decoder"""
    
    def __init__(self, num_classes, low_level_inplanes=256):
        super(Decoder, self).__init__()
        self.conv1 = nn.Conv2d(low_level_inplanes, 48, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(48)
        self.relu = nn.ReLU(inplace=True)
        
        self.last_conv = nn.Sequential(
            nn.Conv2d(304, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Conv2d(256, num_classes, kernel_size=1, stride=1)
        )
        self._init_weight()

    def forward(self, x, low_level_feat):
        low_level_feat = self.conv1(low_level_feat)
        low_level_feat = self.bn1(low_level_feat)
        low_level_feat = self.relu(low_level_feat)

        x = F.interpolate(x, size=low_level_feat.size()[2:], mode='bilinear', align_corners=True)
        x = torch.cat((x, low_level_feat), dim=1)
        x = self.last_conv(x)

        return x

    def _init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                torch.nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

class DeepLabV3ResNet50(nn.Module):
    """DeepLabv3 with ResNet50 backbone enhanced with DINOv3"""
    
    def __init__(self, num_classes=21, output_stride=16, pretrained=True, 
                 vit_name='vitb16', use_lora=False, freeze_backbone=True):
        super(DeepLabV3ResNet50, self).__init__()
        
        # DINOv3 encoder
        self.dinov3_encoder = Dinov3_encoder(
            backbone_type=vit_name,
            freeze_backbone=freeze_backbone,
            use_cls=True,
            use_lora=use_lora,
        )
        
        # ResNet50 backbone
        self.backbone = ResNet50Encoder(output_stride=output_stride, pretrained=pretrained)
        
        # Feature fusion modules
        resnet_channels = [256, 512, 1024, 2048]  # ResNet50 layer channels
        self.stat_mods = nn.ModuleList()
        for c in resnet_channels:
            self.stat_mods.append(
                AdaINGuided(in_channels=c, vit_channels=self.dinov3_encoder.embed_dim, use_spatial=False)
            )
        
        self.aspp = ASPP(output_stride=output_stride)
        self.decoder = Decoder(num_classes=num_classes, low_level_inplanes=256)
        
    def forward(self, x):
        input_size = x.size()[2:]
        
        # DINOv3 feature extraction
        dinov3_features, cls_tokens = self.dinov3_encoder(x)  # dict '1'..'4' and 'cls'
        feats_vit = [
            dinov3_features["1"],
            dinov3_features["2"],
            dinov3_features["3"],
            dinov3_features["4"],
        ]
        vfs_cls = [
            cls_tokens["cls1"],
            cls_tokens["cls2"],
            cls_tokens["cls3"],
            cls_tokens["cls4"],
        ]
        
        # ResNet encoder
        high_level_feat, low_level_feat, layer_feats = self.backbone(x)
        
        # Feature fusion with DINOv3
        feats_fused = []
        for i, (xf, vf, vf_cls) in enumerate(zip(layer_feats, feats_vit, vfs_cls)):
            feats_fused.append(self.stat_mods[i](xf, vf, vf_cls))

        # Use the fused high-level features for ASPP
        # fused_high_level = feats_fused[-1]  # Last layer (2048 channels)
        
        # Use the fused low-level features for Decoder
        fused_low_level = feats_fused[0]  # First layer (256 channels)
        
        # ASPP
        features = self.aspp(fused_high_level)
        
        # Decoder (use DINOv3-enhanced low-level features)
        x = self.decoder(features, fused_low_level)
        
        # Upsample to input size
        x = F.interpolate(x, size=input_size, mode='bilinear', align_corners=True)
        
        return x
    
    def freeze_bn(self):
        """Freeze BatchNorm layers"""
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
    
    def get_1x_lr_params(self):
        """Get parameters that should use 1x learning rate (backbone)"""
        modules = [self.backbone]
        for i in range(len(modules)):
            for m in modules[i].named_modules():
                if isinstance(m[1], (nn.Conv2d, nn.BatchNorm2d)):
                    for p in m[1].parameters():
                        if p.requires_grad:
                            yield p

    def get_10x_lr_params(self):
        """Get parameters that should use 10x learning rate (ASPP, decoder)"""
        modules = [self.aspp, self.decoder]
        for i in range(len(modules)):
            for m in modules[i].named_modules():
                if isinstance(m[1], (nn.Conv2d, nn.BatchNorm2d)):
                    for p in m[1].parameters():
                        if p.requires_grad:
                            yield p

def get_deeplabv3_resnet50(num_classes=21, output_stride=16, pretrained=True,
                          vit_name='vitb16', use_lora=False, freeze_backbone=True):
    """
    Create DeepLabv3 model with ResNet50 backbone enhanced with DINOv3
    
    Args:
        num_classes (int): Number of output classes
        output_stride (int): Output stride for the network (8 or 16)
        pretrained (bool): Whether to use pretrained ResNet50 weights
        vit_name (str): DINOv3 model variant ('vits16', 'vitb16', 'vitl16')
        use_lora (bool): Whether to use LoRA for DINOv3
        freeze_backbone (bool): Whether to freeze DINOv3 backbone
    
    Returns:
        DeepLabV3ResNet50: The model instance
    """
    return DeepLabV3ResNet50(num_classes=num_classes, 
                           output_stride=output_stride, 
                           pretrained=pretrained,
                           vit_name=vit_name,
                           use_lora=use_lora,
                           freeze_backbone=freeze_backbone)

if __name__ == "__main__":
    # Test the DINOv3-enhanced DeepLabv3 model
    model = get_deeplabv3_resnet50(
        num_classes=21, 
        output_stride=16, 
        pretrained=True,
        vit_name='vitb16',
        use_lora=False,
        freeze_backbone=True
    )
    model.eval()
    
    # Test input
    input_tensor = torch.rand(2, 3, 512, 512)
    
    with torch.no_grad():
        output = model(input_tensor)
    
    print(f"Input shape: {input_tensor.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"DINOv3 backbone: {model.dinov3_encoder.backbone_type}")
    print(f"DINOv3 embed_dim: {model.dinov3_encoder.embed_dim}")
    
    # Test different configurations
    print("\n--- Testing different configurations ---")
    configs = [
        {'vit_name': 'vits16', 'use_lora': False},
        {'vit_name': 'vitb16', 'use_lora': True},
        {'vit_name': 'vitl16', 'use_lora': False},
    ]
    
    for config in configs:
        try:
            test_model = get_deeplabv3_resnet50(num_classes=21, **config)
            test_model.eval()
            with torch.no_grad():
                test_output = test_model(input_tensor)
            print(f"✓ {config['vit_name']} (LoRA: {config['use_lora']}): {test_output.shape}")
        except Exception as e:
            print(f"✗ {config['vit_name']} (LoRA: {config['use_lora']}): {e}")