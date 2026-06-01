# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import math
from typing import Callable, List, Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from dinov3.utils import cat_keep_shapes, uncat_with_shapes


class ListForwardMixin(object):
    def forward(self, x: Tensor):
        raise NotImplementedError

    def forward_list(self, x_list: List[Tensor]) -> List[Tensor]:
        x_flat, shapes, num_tokens = cat_keep_shapes(x_list)
        x_flat = self.forward(x_flat)
        return uncat_with_shapes(x_flat, shapes, num_tokens)


class Mlp(nn.Module, ListForwardMixin):
    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer: Callable[..., nn.Module] = nn.GELU,
        drop: float = 0.0,
        bias: bool = True,
        device=None,
        use_lora: bool = False,
        lora_rank: int = 4,
        lora_alpha: int = 8,
        lora_dropout: float = 0.05,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        
        # Standard layers
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias, device=device)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias, device=device)
        self.drop = nn.Dropout(drop)
        
        # Store LoRA parameters
        self.use_lora = use_lora
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout

        # ===== LoRA 模块与缩放（仅在启用且 rank>0 时生效）=====
        self._lora_enabled = bool(self.use_lora and isinstance(self.lora_rank, int) and self.lora_rank > 0)
        if self._lora_enabled:
            # print(f"LoRA enabled for Mlp with rank {self.lora_rank}")
            self.lora_scaling = float(self.lora_alpha) / float(self.lora_rank)
            self.lora_drop = nn.Dropout(self.lora_dropout) if self.lora_dropout and self.lora_dropout > 0 else nn.Identity()
            
            # LoRA for fc1
            self.lora_fc1_A = nn.Linear(in_features, self.lora_rank, bias=False, device=device)
            self.lora_fc1_B = nn.Linear(self.lora_rank, hidden_features, bias=False, device=device)
            
            # LoRA for fc2
            self.lora_fc2_A = nn.Linear(hidden_features, self.lora_rank, bias=False, device=device)
            self.lora_fc2_B = nn.Linear(self.lora_rank, out_features, bias=False, device=device)
            
            # 初始化：A 用 kaiming，B 为 0（初始不改变输出）
            nn.init.kaiming_uniform_(self.lora_fc1_A.weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_fc1_B.weight)
            nn.init.kaiming_uniform_(self.lora_fc2_A.weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_fc2_B.weight)
        else:
            self.lora_scaling = 1.0
            self.lora_drop = nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        # fc1 with LoRA
        fc1_input = x  # 保存fc1的输入用于LoRA
        x = self.fc1(x)
        # ===== LoRA: fc1 增量 =====
        if self._lora_enabled:
            x = x + self.lora_fc1_B(self.lora_fc1_A(self.lora_drop(fc1_input))) * self.lora_scaling
        
        x = self.act(x)
        x = self.drop(x)
        
        # fc2 with LoRA
        fc2_input = x  # 保存fc2的输入用于LoRA
        x = self.fc2(x)
        # ===== LoRA: fc2 增量（注意输入为 fc2_input）=====
        if self._lora_enabled:
            x = x + self.lora_fc2_B(self.lora_fc2_A(self.lora_drop(fc2_input))) * self.lora_scaling
        
        x = self.drop(x)
        return x


class SwiGLUFFN(nn.Module, ListForwardMixin):
    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer: Optional[Callable[..., nn.Module]] = None,
        drop: float = 0.0,
        bias: bool = True,
        align_to: int = 8,
        device=None,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        d = int(hidden_features * 2 / 3)
        swiglu_hidden_features = d + (-d % align_to)
        self.w1 = nn.Linear(in_features, swiglu_hidden_features, bias=bias, device=device)
        self.w2 = nn.Linear(in_features, swiglu_hidden_features, bias=bias, device=device)
        self.w3 = nn.Linear(swiglu_hidden_features, out_features, bias=bias, device=device)

    def forward(self, x: Tensor) -> Tensor:
        x1 = self.w1(x)
        x2 = self.w2(x)
        hidden = F.silu(x1) * x2
        return self.w3(hidden)
