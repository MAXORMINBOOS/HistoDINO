import math
import torch
import torch.nn as nn
import torch.utils.model_zoo as model_zoo
from .dinov3_encoder import Dinov3_encoder
from .adain_guided1 import AdaINGuided

def conv3x3(in_planes, out_planes, stride=1):
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=False)

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes, 1)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)

        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class ResNet(nn.Module):
    def __init__(self, block, layers, num_classes=1000, pretrained=False, use_cls=True,
                 backbone_type='vitb16', freeze_backbone=True, guidance_layers=(1,2,3,4),
                 use_lora=True):
        """
        Args:
            block: BasicBlock 或 Bottleneck
            layers: 每个 layer 的 block 数量，例如 ResNet-101 为 [3, 4, 23, 3]
            num_classes: 分类类别数（默认 1000，如果做二分类可设为 2）
            pretrained: 是否加载 ImageNet 预训练权重（仅卷积/BN层，fc在类别不匹配时跳过）
        """
        super(ResNet, self).__init__()

        self.guidance_layers = set(guidance_layers)
        self.use_lora = use_lora
        
        self.dinov3_encoder = Dinov3_encoder(
            backbone_type=backbone_type,
            freeze_backbone=freeze_backbone,
            use_cls=use_cls,
            use_lora=use_lora,
        )

        vit_dim = self.dinov3_encoder.embed_dim
        resnet50_channels = [256, 512, 1024, 2048]
 
        self.stat_mods = nn.ModuleList()
        for c in resnet50_channels:
            self.stat_mods.append(
                AdaINGuided(in_channels=c, vit_channels=vit_dim)
            )

        self.inplanes = 64

        # stem
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3,
                               bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)

        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)


        # body
        self.layer1 = self._make_layer(block, 64, layers[0], stride=1)  # /4
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2) # /8
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2) # /16
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2) # /32

        # head
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        self._init_weight()

        if pretrained:
            arch = self._infer_arch(layers, block)
            self._load_pretrained_model(arch, num_classes)

    def _infer_arch(self, layers, block):
        """根据 layers 配置推断架构名称字符串"""
        cfg = (tuple(layers), block.expansion)  # 将 list 转为 tuple
        mapping = {
            ((2, 2, 2, 2), 1): 'resnet18',
            ((3, 4, 6, 3), 1): 'resnet34',
            ((3, 4, 6, 3), 4): 'resnet50',
            ((3, 4, 23, 3), 4): 'resnet101',
            ((3, 8, 36, 3), 4): 'resnet152',
        }
        return mapping.get(cfg, 'resnet101')

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride=stride, downsample=downsample))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, stride=1))

        return nn.Sequential(*layers)

    def forward(self, x):
        dinov3_features, cls_tokens = self.dinov3_encoder(x)
        
        # stem
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        # body
        x = self.layer1(x)
        # x = self.stat_mods[0](x, dinov3_features["1"], cls_tokens["cls1"])
        x = self.layer2(x)
        # x = self.stat_mods[1](x, dinov3_features["2"], cls_tokens["cls2"])
        x = self.layer3(x)
        # x = self.stat_mods[2](x, dinov3_features["3"], cls_tokens["cls3"])
        x = self.layer4(x)
        x = self.stat_mods[3](x, dinov3_features["4"], cls_tokens["cls4"])

        # head
        x = self.avgpool(x)          # [N, C, 1, 1]
        x = torch.flatten(x, 1)      # [N, C]
        x = self.fc(x)               # [N, num_classes]
        return x

    def _init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # Kaiming初始化（fan_out）
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2.0 / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1.0)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def _load_pretrained_model(self, arch: str, num_classes: int):
        """加载 ImageNet 预训练权重。
        当 num_classes != 1000 时，自动跳过 fc 层权重以避免 shape 不匹配。
        """
        pretrain_dict = torch.load('/root/autodl-tmp/Path_dinov3/checkpoints/resnet50-0676ba61.pth', map_location='cpu')
        state_dict = self.state_dict()
        new_state_dict = {}

        for k, v in pretrain_dict.items():
            if (k.startswith('fc.') and num_classes != 1000):
                continue
            if k in state_dict and state_dict[k].shape == v.shape:
                new_state_dict[k] = v

        missing = [k for k in state_dict.keys() if k not in new_state_dict]
        print(f'Loaded {len(new_state_dict)} params, missing {len(missing)} (expected when num_classes != 1000)')

        state_dict.update(new_state_dict)
        self.load_state_dict(state_dict)


def resnet18(pretrained=False, num_classes=1000):
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes=num_classes, pretrained=pretrained)


def resnet34(pretrained=False, num_classes=1000):
    return ResNet(BasicBlock, [3, 4, 6, 3], num_classes=num_classes, pretrained=pretrained)


def resnet50(pretrained=False, num_classes=1000):
    return ResNet(Bottleneck, [3, 4, 6, 3], num_classes=num_classes, pretrained=pretrained)


def resnet101(pretrained=False, num_classes=1000):
    return ResNet(Bottleneck, [3, 4, 23, 3], num_classes=num_classes, pretrained=pretrained)


def resnet152(pretrained=False, num_classes=1000):
    return ResNet(Bottleneck, [3, 8, 36, 3], num_classes=num_classes, pretrained=pretrained)