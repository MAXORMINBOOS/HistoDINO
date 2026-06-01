import math
import random
from typing import Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import scipy.ndimage as ndi


# -------------- 工具与通用组件 --------------

class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        for t in self.transforms:
            x = t(x)
        return x


class ToCanonical:
    # 对 2D 自然图像无操作，占位保持与原管线一致
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return x


class ZNormalization:
    def __init__(self, eps: float = 1e-6, p: float = 1.0):
        self.eps = eps
        self.p = p

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return x
        # x: C,H,W
        c_mean = x.mean(dim=(1, 2), keepdim=True)
        c_std = x.std(dim=(1, 2), keepdim=True).clamp_min(self.eps)
        return (x - c_mean) / c_std


def _rand_uniform_pair(rng: Tuple[float, float]) -> float:
    return random.uniform(rng[0], rng[1])


def _apply_per_channel_numpy(x: torch.Tensor, fn):
    # 对每个通道独立应用 numpy 变换后返回 torch 张量
    device = x.device
    dtype = x.dtype
    c, h, w = x.shape
    out = []
    for ch in range(c):
        arr = x[ch].detach().cpu().numpy()
        arr = fn(arr)
        out.append(torch.from_numpy(np.asarray(arr)))
    y = torch.stack(out, dim=0).to(device=device, dtype=dtype)
    return y


# -------------- BigAug 变换实现 --------------

class RandomBlur:
    def __init__(self, std: Tuple[float, float] = (0.25, 1.5), p: float = 0.5):
        self.std = std
        self.p = p

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return x
        sigma = _rand_uniform_pair(self.std)

        def fn(arr):
            return ndi.gaussian_filter(arr, sigma=sigma)
        return _apply_per_channel_numpy(x, fn)


class RandomSharpen:
    """
    基于两次不同 std 高斯滤波的反差增强:
    y = blur1 + alpha * (blur1 - blur2)
    """
    def __init__(
        self,
        alpha: Tuple[float, float],
        std1: Tuple[float, float] = (0.0, 2.0),
        std2: Tuple[float, float] = (0.0, 2.0),
        p: float = 0.5
    ):
        self.std1 = std1
        self.std2 = std2
        self.alpha = alpha
        self.p = p

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return x
        s1 = _rand_uniform_pair(self.std1)
        s2 = _rand_uniform_pair(self.std2)
        a = random.uniform(self.alpha[0], self.alpha[1])

        def fn(arr):
            b1 = ndi.gaussian_filter(arr, sigma=s1)
            b2 = ndi.gaussian_filter(b1, sigma=s2)
            y = b1 + a * (b1 - b2)
            return y
        return _apply_per_channel_numpy(x, fn)


class RandomNoise:
    def __init__(self, std: Tuple[float, float] = (0.1, 1.0), p: float = 0.5):
        self.std = std
        self.p = p

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return x
        s = _rand_uniform_pair(self.std)
        noise = torch.randn_like(x) * s
        return x + noise


class RandomBrightnessShift:
    def __init__(self, shift_range: Tuple[float, float], p: float = 0.5):
        self.shift_range = shift_range
        self.p = p

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return x
        shift_val = _rand_uniform_pair(self.shift_range)
        return x + shift_val


class RandomGamma:
    """
    log_gamma: 传入 (log(a), log(b)), 将采样 gamma=exp(u) 应用到 [0,1] 区间
    """
    def __init__(self, log_gamma: Tuple[float, float], p: float = 0.5):
        self.log_gamma = log_gamma
        self.p = p

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return x
        u = _rand_uniform_pair(self.log_gamma)
        gamma = math.exp(u)
        # 为避免负值带来的不确定性，这里对图像截断到 [0,1] 再做 gamma
        x_min = x.amin(dim=(1, 2), keepdim=True)
        x_max = x.amax(dim=(1, 2), keepdim=True)
        # 简单归一化到 [0,1]
        denom = (x_max - x_min).clamp_min(1e-6)
        x01 = (x - x_min) / denom
        y01 = x01.clamp(0, 1) ** gamma
        # 还原到原有范围
        y = y01 * denom + x_min
        return y


class RandomIntensityPerturbation:
    """
    y = shift + scale * x
    """
    def __init__(
        self,
        shift_range: Tuple[float, float],
        scale_range: Tuple[float, float],
        p: float = 0.5
    ):
        self.shift_range = shift_range
        self.scale_range = scale_range
        self.p = p

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return x
        shift_val = _rand_uniform_pair(self.shift_range)
        scale_val = _rand_uniform_pair(self.scale_range)
        return shift_val + scale_val * x


class RandomAffine:
    """
    2D 仿射：支持 degrees 与 scales（各自可选），居中旋转与缩放。
    """
    def __init__(
        self,
        degrees: Optional[Tuple[float, float]] = None,
        scales: Optional[Tuple[float, float]] = None,
        p: float = 0.5,
        mode: str = 'bilinear',
        padding_mode: str = 'border'
    ):
        self.degrees = degrees
        self.scales = scales
        self.p = p
        self.mode = mode
        self.padding_mode = padding_mode

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return x
        angle = 0.0
        scale = 1.0
        if self.degrees is not None:
            angle = _rand_uniform_pair(self.degrees)
        if self.scales is not None:
            scale = _rand_uniform_pair(self.scales)

        c, h, w = x.shape
        theta = self._build_theta(angle_deg=angle, scale=scale, device=x.device, dtype=x.dtype)
        grid = F.affine_grid(theta, size=(1, c, h, w), align_corners=False)
        y = F.grid_sample(x.unsqueeze(0), grid, mode=self.mode, padding_mode=self.padding_mode, align_corners=False)
        return y.squeeze(0)

    @staticmethod
    def _build_theta(angle_deg: float, scale: float, device, dtype):
        rad = math.radians(angle_deg)
        cos_a = math.cos(rad) * scale
        sin_a = math.sin(rad) * scale
        # 2x3
        theta = torch.tensor([[cos_a, -sin_a, 0.0],
                              [sin_a,  cos_a, 0.0]], device=device, dtype=dtype)
        return theta.unsqueeze(0)


class RandomElasticDeformation:
    """
    2D 弹性形变（经典高斯平滑位移场方案），参数接口与原来大致对齐：
      - num_control_points: (nx, ny) 用于决定位移场平滑尺度（近似意义）
      - locked_borders: 锁边宽度（像素）——这里近似处理，为边界区域置零位移
    """
    def __init__(
        self,
        num_control_points: Tuple[int, int] = (7, 7),
        locked_borders: int = 2,
        p: float = 0.5,
        alpha: Optional[float] = None,  # 位移幅度，可选；不传则根据图像尺寸估计
    ):
        self.num_control_points = num_control_points
        self.locked_borders = locked_borders
        self.p = p
        self.alpha = alpha

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return x
        c, h, w = x.shape
        # 估计平滑尺度与幅度
        nx, ny = self.num_control_points
        sigma = max(min(h, w) / max(nx, ny) / 2.5, 1.0)
        alpha = self.alpha if self.alpha is not None else max(h, w) * 0.02

        # 生成随机位移并高斯平滑
        dx = torch.randn((h, w), device=x.device, dtype=x.dtype)
        dy = torch.randn((h, w), device=x.device, dtype=x.dtype)

        def _gauss(arr):
            return torch.from_numpy(ndi.gaussian_filter(arr.cpu().numpy(), sigma=sigma)).to(device=x.device, dtype=x.dtype)

        dx = _gauss(dx) * alpha
        dy = _gauss(dy) * alpha

        # 锁边（近似）：边界若干像素位移置零
        if self.locked_borders > 0:
            lb = self.locked_borders
            dx[:lb, :] = 0
            dx[-lb:, :] = 0
            dx[:, :lb] = 0
            dx[:, -lb:] = 0

            dy[:lb, :] = 0
            dy[-lb:, :] = 0
            dy[:, :lb] = 0
            dy[:, -lb:] = 0

        # 构建采样网格并形变
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, h, device=x.device, dtype=x.dtype),
            torch.linspace(-1, 1, w, device=x.device, dtype=x.dtype),
            indexing='ij'
        )
        # 将像素位移映射到 [-1,1] 归一化坐标系
        dx_n = dx / (w / 2.0)
        dy_n = dy / (h / 2.0)

        grid = torch.stack((xx + dx_n, yy + dy_n), dim=-1)  # H,W,2
        grid = grid.unsqueeze(0)  # 1,H,W,2
        y = F.grid_sample(x.unsqueeze(0), grid, mode='bilinear', padding_mode='border', align_corners=True)
        return y.squeeze(0)