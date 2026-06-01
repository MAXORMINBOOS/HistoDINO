import math
import torch
import torch.nn as nn
import torch.utils.model_zoo as model_zoo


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
    def __init__(self, block, layers, num_classes=1000, pretrained=False):
        """
        Args:
            block: BasicBlock 或 Bottleneck
            layers: 每个 layer 的 block 数量，例如 ResNet-101 为 [3, 4, 23, 3]
            num_classes: 分类类别数（默认 1000，如果做二分类可设为 2）
            pretrained: 是否加载 ImageNet 预训练权重（仅卷积/BN层，fc在类别不匹配时跳过）
        """
        super(ResNet, self).__init__()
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
            # 依据网络层数选择默认预训练权重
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
        # 维度或步幅变化时做下采样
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
        # stem
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        # body
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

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
        url_map = {
            'resnet18':  'https://download.pytorch.org/models/resnet18-f37072fd.pth',
            'resnet34':  'https://download.pytorch.org/models/resnet34-b627a593.pth',
            'resnet50':  'https://download.pytorch.org/models/resnet50-0676ba61.pth',
            'resnet101': 'https://download.pytorch.org/models/resnet101-5d3b4d8f.pth',
            'resnet152': 'https://download.pytorch.org/models/resnet152-0d43d698.pth',
        }
        if arch not in url_map:
            raise ValueError(f'Unsupported arch for pretrained weights: {arch}')

        print(f'Loading pre-trained weights for {arch} from {url_map[arch]}')
        pretrain_dict = model_zoo.load_url(url_map[arch], progress=True)

        state_dict = self.state_dict()
        new_state_dict = {}

        for k, v in pretrain_dict.items():
            # 当类别不等于1000时，跳过fc层权重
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


# 使用 torchvision 的官方 ResNet
try:
    import torchvision.models as models
    _HAS_TV = True
except Exception:
    _HAS_TV = False


def build_resnet(model: str = 'resnet50', num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    """
    构建一个简单可用的 ResNet，并支持加载 ImageNet 预训练权重。
    参数：
        model: ResNet 模型名称，支持 resnet18/34/50/101/152
        num_classes: 分类类别数（默认 2 用于二分类）
        pretrained: 是否加载 ImageNet 预训练权重
    返回：
        nn.Module: 构建好的 ResNet 模型
    """
    if not _HAS_TV:
        raise ImportError("未检测到 torchvision，请先安装：pip install torchvision")

    # 兼容不同版本的 torchvision（新旧 API）
    constructors = {
        'resnet18': models.resnet18,
        'resnet34': models.resnet34,
        'resnet50': models.resnet50,
        'resnet101': models.resnet101,
        'resnet152': models.resnet152,
    }
    
    if model not in constructors:
        raise ValueError(f"不支持的 model={model}，请选择 resnet18/34/50/101/152")

    constructor = constructors[model]

    model_name = model
    model = None
    if hasattr(models, f"{model_name.upper()}_Weights"):
        weights_map = {
            'resnet18': getattr(models, "ResNet18_Weights").DEFAULT,
            'resnet34': getattr(models, "ResNet34_Weights").DEFAULT,
            'resnet50': getattr(models, "ResNet50_Weights").DEFAULT,
            'resnet101': getattr(models, "ResNet101_Weights").DEFAULT,
            'resnet152': getattr(models, "ResNet152_Weights").DEFAULT,
        }
        weights = weights_map[model_name] if pretrained else None
        model = constructor(weights=weights)
    else:
        # 旧版 torchvision 风格
        model = constructor(pretrained=pretrained)

    in_features = model.fc.in_features
    if model.fc.out_features != num_classes:
        model.fc = nn.Linear(in_features, num_classes)

    return model