import torch
import torch.nn.functional as F
from torch import nn
from typing import Union, List, Tuple, Type
import os
import pydoc

# DINOv3相关导入
from dinov3.models.vision_transformer import DinoVisionTransformer
from dinov3.eval.segmentation.models.backbone.dinov3_adapter import DINOv3_Adapter
from dinov3.hub.backbones import dinov3_vits16, dinov3_vitb16, dinov3_vitl16, dinov3_vit7b16

# 动态网络架构相关导入
from dynamic_network_architectures.building_blocks.helper import get_matching_convtransp
from dynamic_network_architectures.building_blocks.simple_conv_blocks import StackedConvBlocks
from dynamic_network_architectures.initialization.weight_init import InitWeights_He
from torch.nn.modules.conv import _ConvNd
from torch.nn.modules.dropout import _DropoutNd

# DINOv3模型配置
DINOV3_MODEL_FACTORIES = {
    "dinov3_vits16": dinov3_vits16,
    "dinov3_vitb16": dinov3_vitb16,
    "dinov3_vitl16": dinov3_vitl16,
    "dinov3_vit7b16": dinov3_vit7b16,
}

DINOV3_INTERACTION_INDEXES = {
    "dinov3_vits16": [2, 5, 8, 11],
    "dinov3_vitb16": [2, 5, 8, 11],
    "dinov3_vitl16": [4, 11, 17, 23],
    "dinov3_vit7b16": [9, 19, 29, 39],
}

DINOV3_MODEL_INFO = {
    "dinov3_vits16": {"embed_dim": 384, "depth": 12, "num_heads": 6, "params": "~22M"},
    "dinov3_vitb16": {"embed_dim": 768, "depth": 12, "num_heads": 12, "params": "~86M"},
    "dinov3_vitl16": {"embed_dim": 1024, "depth": 24, "num_heads": 16, "params": "~300M"},
    "dinov3_vit7b16": {"embed_dim": 4096, "depth": 40, "num_heads": 32, "params": "~7B"},
}

DINOV3_PRETRAINED_PATH = {
    'dinov3_vits16': '/root/autodl-tmp/Path_dinov3/checkpoints/dinov3_vits16_pretrain_lvd1689m-08c60483.pth',
    'dinov3_vitb16': '/root/autodl-tmp/Path_dinov3/checkpoints/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth',
    'dinov3_vitl16': '/root/autodl-tmp/Path_dinov3/checkpoints/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth',
    'dinov3_vit7b16': '/root/autodl-fs/dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth',
}

def load_dinov3_model(model_name: str, pretrained_path: str = None) -> DinoVisionTransformer:
    """加载DINOv3模型及预训练权重"""
    
    if model_name not in DINOV3_MODEL_FACTORIES:
        supported_models = list(DINOV3_MODEL_FACTORIES.keys())
        raise ValueError(f"不支持的模型: {model_name}. 支持的模型: {supported_models}")
    
    model_factory = DINOV3_MODEL_FACTORIES[model_name]
    
    # 如果提供了预训练路径，使用自定义权重
    if pretrained_path and os.path.exists(pretrained_path):
        print(f"从 {pretrained_path} 加载自定义预训练权重")
        # 先创建模型
        model = model_factory(pretrained=False)
        # 加载自定义权重
        state_dict = torch.load(pretrained_path, map_location="cpu")
        model.load_state_dict(state_dict, strict=True)
        print("成功加载自定义预训练权重")
    else:
        # 使用默认预训练权重
        print(f"为 {model_name} 加载默认预训练权重")
        model = model_factory(pretrained=True)
        print("成功加载默认预训练权重")

    return model


# ========================= 辅助模块 ========================= #

class SqueezeExcitation(nn.Module):
    """挤压激励模块"""
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        reduced = max(1, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, reduced, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.pool(x)
        w = self.fc(w)
        return x * w


class DepthwiseSeparableConv(nn.Module):
    """深度可分离卷积"""
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1, padding: int = 1,
                 bias: bool = False, norm: Type[nn.Module] = nn.BatchNorm2d, act: Type[nn.Module] = nn.ReLU,
                 norm_kwargs: dict = None, act_kwargs: dict = None):
        super().__init__()
        norm_kwargs = {} if norm_kwargs is None else norm_kwargs
        act_kwargs = {'inplace': True} if act_kwargs is None else act_kwargs
        self.depthwise = nn.Conv2d(in_ch, in_ch, kernel_size=kernel_size, stride=stride, padding=padding,
                                   groups=in_ch, bias=bias)
        self.pointwise = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=bias)
        self.bn = norm(out_ch, **norm_kwargs) if norm is not None else nn.Identity()
        self.act = act(**act_kwargs) if act is not None else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.act(x)
        return x


class LearnableUpsampleBlock(nn.Module):
    """可学习上采样块"""
    def __init__(self, channels: int):
        super().__init__()
        self.up2 = nn.ConvTranspose2d(channels, channels, kernel_size=2, stride=2, bias=True)

    def forward(self, x: torch.Tensor, target_size: Tuple[int, int]) -> torch.Tensor:
        h, w = x.shape[2], x.shape[3]
        out = x
        # 按2倍因子上采样直到达到或超过目标尺寸，然后双线性插值到精确尺寸
        while h * 2 <= target_size[0] and w * 2 <= target_size[1]:
            out = self.up2(out)
            h, w = out.shape[2], out.shape[3]
        if (h, w) != target_size:
            out = F.interpolate(out, size=target_size, mode='bilinear', align_corners=False)
        return out

class GatedChannelSelection(nn.Module):
    """Soft gating before projection to suppress redundant channels."""
    def __init__(self, in_ch: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, in_ch, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.gate(x)
        return x * w


class DINOv3EncoderAdapter(nn.Module):
    """DINOv3_Adapter适配器，使其兼容PlainConvEncoder接口，集成FAPM模块"""
    
    def __init__(self,
                 dinov3_adapter: DINOv3_Adapter,
                 target_channels: List[int],
                 rank: int = 256,
                 conv_op: Type[_ConvNd] = nn.Conv2d,
                 norm_op: Union[None, Type[nn.Module]] = nn.BatchNorm2d,
                 norm_op_kwargs: dict = None,
                 dropout_op: Union[None, Type[_DropoutNd]] = None,
                 dropout_op_kwargs: dict = None,
                 nonlin: Union[None, Type[torch.nn.Module]] = nn.ReLU,
                 nonlin_kwargs: dict = None,
                 conv_bias: bool = False):
        super().__init__()

        self.dinov3_adapter = dinov3_adapter
        self.target_channels = target_channels

        # 存储编码器属性以兼容UNetDecoder
        self.conv_op = conv_op
        self.norm_op = norm_op if norm_op is not None else nn.BatchNorm2d
        self.norm_op_kwargs = norm_op_kwargs if norm_op_kwargs is not None else {}
        self.dropout_op = dropout_op
        self.dropout_op_kwargs = dropout_op_kwargs if dropout_op_kwargs is not None else {}
        self.nonlin = nonlin if nonlin is not None else nn.ReLU
        self.nonlin_kwargs = nonlin_kwargs if nonlin_kwargs is not None else {'inplace': True}
        self.conv_bias = conv_bias

        # DINOv3_Adapter输出embed_dim特征
        in_ch = self.dinov3_adapter.backbone.embed_dim

        # 使用FAPM模块替代简单投影
        self.fapm = FAPM(in_ch, rank, target_channels,
                        norm=self.norm_op, act=self.nonlin,
                        norm_kwargs=self.norm_op_kwargs, 
                        act_kwargs=self.nonlin_kwargs,
                        bias=conv_bias)
        
        # 可学习上采样用于空间对齐
        self.ups = nn.ModuleList()
        for oc in target_channels:
            self.ups.append(LearnableUpsampleBlock(oc))

        # 设置输出通道和步长以兼容性
        self.output_channels = target_channels
        self.strides = [[2, 2]] * len(target_channels)
        self.kernel_sizes = [[3, 3]] * len(target_channels)
        self._debug = False  # 新增：调试开关

    def forward(self, x):
        """前向传播，返回PlainConvEncoder格式的跳跃连接"""
        
        B, C, H, W = x.shape

        # 处理单通道输入：DINOv3需要3通道输入
        if C == 1:
            x = x.repeat(1, 3, 1, 1)
        elif C != 3:
            if C < 3:
                x = x.repeat(1, 3 // C + (1 if 3 % C != 0 else 0), 1, 1)[:, :3, :, :]
            else:
                x = x[:, :3, :, :]
                
        # 从DINOv3_Adapter获取特征
        features_dict = self.dinov3_adapter(x)

        feature_keys = ["1", "2", "3", "4"]
        if self._debug:
            print(f"[Adapter] Input: {x.shape}")
            for k in feature_keys:
                print(f"[Adapter] Feat {k}: {features_dict[k].shape}")

        x_list = [features_dict[k] for k in feature_keys]
        ys = self.fapm(x_list)
        
        skips = []
        for i, y in enumerate(ys):
            target = (H // (2 ** i), W // (2 ** i))
            y = self.ups[i](y, target)
            if self._debug:
                print(f"[Adapter] Skip {i} -> {y.shape} (target={target})")
            skips.append(y)
        return skips

    def compute_conv_feature_map_size(self, input_size):
        """兼容性的虚拟实现"""
        return 0

    def enable_debug(self, enabled: bool = True):
        """开启/关闭调试信息打印（与训练脚本一致）"""
        self._debug = enabled


class UNetDecoder(nn.Module):
    """标准UNet解码器"""
    
    def __init__(self,
                 encoder,
                 num_classes: int,
                 n_conv_per_stage: Union[int, Tuple[int, ...], List[int]],
                 deep_supervision: bool = False,
                 nonlin_first: bool = False,
                 norm_op: Union[None, Type[nn.Module]] = None,
                 norm_op_kwargs: dict = None,
                 dropout_op: Union[None, Type[_DropoutNd]] = None,
                 dropout_op_kwargs: dict = None,
                 nonlin: Union[None, Type[torch.nn.Module]] = None,
                 nonlin_kwargs: dict = None,
                 conv_bias: bool = None):
        super().__init__()
        
        self.deep_supervision = deep_supervision
        self.encoder = encoder
        self.num_classes = num_classes
        n_stages_encoder = len(encoder.output_channels)
        
        if isinstance(n_conv_per_stage, int):
            n_conv_per_stage = [n_conv_per_stage] * (n_stages_encoder - 1)
        assert len(n_conv_per_stage) == n_stages_encoder - 1, \
            f"n_conv_per_stage必须有 {n_stages_encoder - 1} 个条目"

        transpconv_op = get_matching_convtransp(conv_op=encoder.conv_op)
        conv_bias = encoder.conv_bias if conv_bias is None else conv_bias
        norm_op = encoder.norm_op if norm_op is None else norm_op
        norm_op_kwargs = encoder.norm_op_kwargs if norm_op_kwargs is None else norm_op_kwargs
        dropout_op = encoder.dropout_op if dropout_op is None else dropout_op
        dropout_op_kwargs = encoder.dropout_op_kwargs if dropout_op_kwargs is None else dropout_op_kwargs
        nonlin = encoder.nonlin if nonlin is None else nonlin
        nonlin_kwargs = encoder.nonlin_kwargs if nonlin_kwargs is None else nonlin_kwargs

        # 从瓶颈开始向上构建
        stages = []
        transpconvs = []
        seg_layers = []
        
        for s in range(1, n_stages_encoder):
            input_features_below = encoder.output_channels[-s]
            input_features_skip = encoder.output_channels[-(s + 1)]
            stride_for_transpconv = encoder.strides[-s]
            
            transpconvs.append(transpconv_op(
                input_features_below, input_features_skip, stride_for_transpconv, stride_for_transpconv,
                bias=conv_bias
            ))
            
            # 卷积的输入特征是2倍input_features_skip（连接input_features_skip与transpconv输出）
            stages.append(StackedConvBlocks(
                n_conv_per_stage[s-1], encoder.conv_op, 2 * input_features_skip, input_features_skip,
                encoder.kernel_sizes[-(s + 1)], 1,
                conv_bias,
                norm_op,
                norm_op_kwargs,
                dropout_op,
                dropout_op_kwargs,
                nonlin,
                nonlin_kwargs,
                nonlin_first
            ))

            # 构建深度监督输出
            seg_layers.append(encoder.conv_op(input_features_skip, num_classes, 1, 1, 0, bias=True))

        self.stages = nn.ModuleList(stages)
        self.transpconvs = nn.ModuleList(transpconvs)
        self.seg_layers = nn.ModuleList(seg_layers)

    def forward(self, skips):
        """前向传播"""
        lres_input = skips[-1]
        seg_outputs = []
        
        for s in range(len(self.stages)):
            x = self.transpconvs[s](lres_input)
            x = torch.cat((x, skips[-(s+2)]), 1)
            x = self.stages[s](x)
            
            if self.deep_supervision:
                seg_outputs.append(self.seg_layers[s](x))
            elif s == (len(self.stages) - 1):
                seg_outputs.append(self.seg_layers[-1](x))
            lres_input = x

        # 反转分割输出，使最大的分割预测首先返回
        seg_outputs = seg_outputs[::-1]

        if not self.deep_supervision:
            return seg_outputs[0]
        else:
            return seg_outputs


class DinoUNet(nn.Module):
    """使用DINOv3_Adapter作为编码器的U-Net，集成FAPM模块"""
    
    def __init__(self,
                 input_channels: int = 3,
                 num_classes: int = 2,
                 dinov3_pretrained_path: str = None,
                 dinov3_model_name: str = "dinov3_vitb16",
                 features_per_stage: List[int] = None,
                 fapm_rank: int = 256,
                 n_conv_per_stage_decoder: Union[int, List[int]] = 2,
                 conv_op: Type[_ConvNd] = nn.Conv2d,
                 norm_op: Union[None, Type[nn.Module]] = nn.BatchNorm2d,
                 norm_op_kwargs: dict = None,
                 dropout_op: Union[None, Type[_DropoutNd]] = None,
                 dropout_op_kwargs: dict = None,
                 nonlin: Union[None, Type[torch.nn.Module]] = nn.ReLU,
                 nonlin_kwargs: dict = None,
                 deep_supervision: bool = False,
                 conv_bias: bool = False):
        super().__init__()
        
        # 默认参数设置
        if features_per_stage is None:
            features_per_stage = [32, 64, 128, 256]
        if norm_op_kwargs is None:
            norm_op_kwargs = {}
        if dropout_op_kwargs is None:
            dropout_op_kwargs = {}
        if nonlin_kwargs is None:
            nonlin_kwargs = {'inplace': True}
            
        # 确保有4个阶段以匹配DINOv3_Adapter输出
        if len(features_per_stage) != 4:
            print(f"警告: DINOv3_Adapter输出4个尺度，但features_per_stage长度为{len(features_per_stage)}。调整为4。")
            if len(features_per_stage) < 4:
                base_features = features_per_stage[0] if features_per_stage else 32
                features_per_stage = [base_features * (2**i) for i in range(4)]
            else:
                features_per_stage = features_per_stage[:4]

        # 创建DINOv3编码器（集成FAPM）
        self.encoder = self._create_dinov3_encoder(
            dinov3_pretrained_path,
            dinov3_model_name,
            features_per_stage,
            fapm_rank,
            conv_op, norm_op, norm_op_kwargs,
            dropout_op, dropout_op_kwargs,
            nonlin, nonlin_kwargs, conv_bias
        )

        # 创建解码器
        if isinstance(n_conv_per_stage_decoder, int):
            n_conv_per_stage_decoder = [n_conv_per_stage_decoder] * 3  # 3个解码器阶段
            
        self.decoder = UNetDecoder(
            self.encoder, num_classes, n_conv_per_stage_decoder, deep_supervision
        )

    def _create_dinov3_encoder(self, pretrained_path, model_name, features_per_stage, fapm_rank,
                              conv_op, norm_op, norm_op_kwargs,
                              dropout_op, dropout_op_kwargs,
                              nonlin, nonlin_kwargs, conv_bias):
        """创建DINOv3编码器（集成FAPM）"""

        # 获取模型信息
        if model_name not in DINOV3_MODEL_INFO:
            raise ValueError(f"未知模型: {model_name}")
        
        model_info = DINOV3_MODEL_INFO[model_name]
        interaction_indexes = DINOV3_INTERACTION_INDEXES[model_name]
        
        print(f"🔧 创建DINOv3编码器（集成FAPM）: {model_name}")
        print(f"   嵌入维度: {model_info['embed_dim']}")
        print(f"   FAPM秩: {fapm_rank}")
        print(f"   目标通道: {features_per_stage}")
        print(f"   交互层索引: {interaction_indexes}")
        
        # 加载DINOv3骨干网络
        dinov3_backbone = load_dinov3_model(model_name, pretrained_path)
        
        # 创建DINOv3_Adapter
        dinov3_adapter = DINOv3_Adapter(
            backbone=dinov3_backbone,
            interaction_indexes=interaction_indexes,
            pretrain_size=512,
            conv_inplane=64,
            n_points=4,
            deform_num_heads=16,
            drop_path_rate=0.3,
            init_values=0.0,
            with_cffn=True,
            cffn_ratio=0.25,
            deform_ratio=0.5,
            add_vit_feature=True,
            use_extra_extractor=True,
            with_cp=True,
        )

        encoder_adapter = DINOv3EncoderAdapter(
            dinov3_adapter=dinov3_adapter,
            target_channels=features_per_stage,
            rank=fapm_rank,
            conv_op=conv_op,
            norm_op=norm_op,
            norm_op_kwargs=norm_op_kwargs,
            dropout_op=dropout_op,
            dropout_op_kwargs=dropout_op_kwargs,
            nonlin=nonlin,
            nonlin_kwargs=nonlin_kwargs,
            conv_bias=conv_bias
        )

        return encoder_adapter

    def forward(self, x):
        """前向传播"""
        skips = self.encoder(x)
        output = self.decoder(skips)
        return output

    @staticmethod
    def initialize(module):
        """权重初始化"""
        InitWeights_He(1e-2)(module)

class DualBranchSharedBasis(nn.Module):
    """
    Dual-branch shared basis module.
    - Shared Branch: Captures cross-scale common information.
    - Specific Branch: Captures scale-specific information.
    """
    def __init__(self, in_ch: int, shared_rank: int, specific_rank: int, num_scales: int, bias: bool = False):
        super().__init__()
        self.num_scales = num_scales
        self.shared_branch = nn.Conv2d(in_ch, shared_rank, kernel_size=1, bias=bias)
        self.specific_branches = nn.ModuleList([
            nn.Conv2d(in_ch, specific_rank, kernel_size=1, bias=bias) for _ in range(num_scales)
        ])

    def forward(self, x: torch.Tensor, scale_idx: int) -> torch.Tensor:
        z_shared = self.shared_branch(x)
        z_specific = self.specific_branches[scale_idx](x)
        z_combined = torch.cat([z_shared, z_specific], dim=1)
        return z_combined


class SharedBasisProjector(nn.Module):
    """Low-rank shared basis across scales: x -> U (shared) -> V_s (per-scale) -> target."""
    def __init__(self, in_ch: int, rank: int, out_ch_list: List[int],
                 norm: Type[nn.Module] = nn.BatchNorm2d, act: Type[nn.Module] = nn.ReLU,
                 norm_kwargs: dict = None, act_kwargs: dict = None, bias: bool = False):
        super().__init__()
        norm_kwargs = {} if norm_kwargs is None else norm_kwargs
        act_kwargs = {'inplace': True} if act_kwargs is None else act_kwargs
        self.shared = nn.Conv2d(in_ch, rank, kernel_size=1, bias=bias)
        self.projs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(rank, oc, kernel_size=1, bias=bias),
                norm(oc, **norm_kwargs) if norm is not None else nn.Identity(),
                act(**act_kwargs) if act is not None else nn.Identity(),
            ) for oc in out_ch_list
        ])

    def forward(self, x_list: List[torch.Tensor]) -> List[torch.Tensor]:
        out = []
        for i, x in enumerate(x_list):
            z = self.shared(x)
            out.append(self.projs[i](z))
        return out


class FAPM(nn.Module):
    """
    特征自适应投影模块 (Feature Adaptive Projection Module)
    
    该模块通过双分支特征提取和FiLM调制机制，实现更强的特征自适应投影能力：
    1. 共享分支：捕获跨尺度的通用信息
    2. 特定分支：捕获尺度特定的信息
    3. FiLM调制：通过gamma和beta参数调制特征
    4. 渐进式细化：通过深度可分离卷积和SE模块细化特征
    """
    def __init__(self, 
                 in_ch: int, 
                 rank: int,
                 out_ch_list: List[int],
                 norm: Type[nn.Module] = nn.BatchNorm2d, 
                 act: Type[nn.Module] = nn.ReLU,
                 norm_kwargs: dict = None, 
                 act_kwargs: dict = None, 
                 bias: bool = False):
        super().__init__()
        norm_kwargs = {} if norm_kwargs is None else norm_kwargs
        act_kwargs = {'inplace': True} if act_kwargs is None else act_kwargs
        
        # --- 阶段1：双分支特征提取 ---
        self.shared_basis = nn.Conv2d(in_ch, rank, kernel_size=1, bias=bias)
        self.specific_bases = nn.ModuleList([
            nn.Conv2d(in_ch, rank, kernel_size=1, bias=bias)
            for _ in out_ch_list
        ])

        # --- FiLM参数生成器 ---
        self.film_generators = nn.ModuleList([
            nn.Conv2d(rank, rank * 2, kernel_size=1, bias=bias)
            for _ in out_ch_list
        ])
        
        # --- 阶段2：尺度级渐进式细化 ---
        self.refinement_blocks = nn.ModuleList()
        # --- 残差连接的快捷投影层 ---
        self.shortcut_projections = nn.ModuleList()

        for oc in out_ch_list:
            # --- 细化模块主干 ---
            reduce = nn.Conv2d(rank, oc, kernel_size=1, bias=bias)
            dw = DepthwiseSeparableConv(oc, oc, kernel_size=3, stride=1, padding=1,
                                        bias=bias, norm=norm, act=act,
                                        norm_kwargs=norm_kwargs, act_kwargs=act_kwargs)
            refine = nn.Conv2d(oc, oc, kernel_size=1, bias=bias)
            se = SqueezeExcitation(oc)
            
            self.refinement_blocks.append(nn.Sequential(
                reduce,
                norm(oc, **norm_kwargs) if norm is not None else nn.Identity(),
                act(**act_kwargs) if act is not None else nn.Identity(),
                dw,
                refine,
                se
            ))

            # --- 快捷分支 ---
            # 如果细化块输入/输出通道数不同，需要1x1卷积匹配维度
            if rank != oc:
                self.shortcut_projections.append(
                    nn.Conv2d(rank, oc, kernel_size=1, bias=bias)
                )
            else:
                # 如果维度相同，不需要操作
                self.shortcut_projections.append(nn.Identity())

    def forward(self, x_list: List[torch.Tensor]) -> List[torch.Tensor]:
        out = []
        for i, x in enumerate(x_list):
            # --- 阶段1：获取上下文特征和主要特征 ---
            z_shared = self.shared_basis(x)
            z_specific = self.specific_bases[i](x)
            
            # --- FiLM调制过程 ---
            gamma_beta = self.film_generators[i](z_shared)
            gamma, beta = torch.chunk(gamma_beta, 2, dim=1)
            z_modulated = gamma * z_specific + beta
            
            # --- 阶段2：细化调制后的特征 ---
            refined = self.refinement_blocks[i](z_modulated)
            
            # --- 正确的残差连接 ---
            # 1. 投影输入（快捷路径）以匹配维度
            shortcut = self.shortcut_projections[i](z_modulated)
            # 2. 将投影的快捷路径与细化块输出相加
            final_output = refined + shortcut
            
            out.append(final_output)
        return out

# 便捷函数
def create_dinov3_unet(num_classes: int = 1,
                      dinov3_model_name: str = "dinov3_vitb16",
                      features_per_stage: List[int] = None,
                      fapm_rank: int = 256,
                      deep_supervision: bool = False):
    """创建DINOv3 UNet模型的便捷函数（集成FAPM）"""
    
    if features_per_stage is None:
        features_per_stage = [32, 64, 128, 256]
    
    model = DinoUNet(
        num_classes=num_classes,
        dinov3_model_name=dinov3_model_name,
        dinov3_pretrained_path=DINOV3_PRETRAINED_PATH[dinov3_model_name],
        features_per_stage=features_per_stage,
        fapm_rank=fapm_rank,
        deep_supervision=deep_supervision
    )
    
    # 初始化权重
    model.apply(DinoUNet.initialize)
    
    return model