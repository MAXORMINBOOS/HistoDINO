import os, random
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# ========== 基础工具 ==========
def _list_sample_dirs(fold_dir: Path) -> List[Path]:
    """列出某个fold下所有样本子目录（00000, 00001, ...）"""
    return sorted([p for p in fold_dir.iterdir() if p.is_dir()])

def _load_png(path: Path, mode: str = "RGB") -> np.ndarray:
    img = Image.open(path)
    if mode is not None:
        img = img.convert(mode)
    return np.array(img)

def _resize(arr: np.ndarray, size: int, interpolation: int) -> np.ndarray:
    """统一方形resize，图像双线性，标签最近邻。"""
    img = Image.fromarray(arr)
    img = img.resize((size, size), interpolation)
    return np.array(img)

# ========== Dataset ==========
class PanNukeFoldDataset(Dataset):
    """
    读取 prepare 阶段产出的样本：
      - image.png  -> 输入
      - fg.png     -> 监督通道0
      - boundary.png -> 监督通道1
      - inst.npy   -> 评估/可视化（非训练监督）
    支持：训练时轻量增强 + 统一resize。
    """
    def __init__(
        self,
        prepared_root: str,
        folds: List[str],
        split: str,                 # "train" | "val" | "test"
        img_size: int = 256,
        augment: bool = True,
        seed: int = 42,
        normalize: bool = True,
    ):
        super().__init__()
        self.prepared_root = Path(prepared_root)
        self.folds = folds
        self.split = split
        self.img_size = img_size
        self.augment = (augment and split == "train")
        self.normalize = normalize

        # 收集样本目录
        sample_dirs = []
        for f in folds:
            fold_dir = self.prepared_root / f
            assert fold_dir.exists(), f"找不到fold目录: {fold_dir}"
            sample_dirs += _list_sample_dirs(fold_dir)

        # 固定打乱顺序 -> 保证可复现
        rng = random.Random(seed + hash(split) % 9973)
        rng.shuffle(sample_dirs)
        self.samples = sample_dirs

        # 变换：ToTensor + 可选Normalize
        self.to_tensor = transforms.ToTensor()
        if self.normalize:
            # 简单 ImageNet 风格归一化（可根据需要改动）
            self.normalize_tf = transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        else:
            self.normalize_tf = None

    def __len__(self) -> int:
        return len(self.samples)

    def _augment_inplace(self, img: np.ndarray, fg: np.ndarray, bd: np.ndarray):
        """极简数据增强：水平/垂直翻转 + 亮度/对比扰动。"""
        if random.random() < 0.5:
            img = np.ascontiguousarray(img[:, ::-1, :])
            fg = fg[:, ::-1]
            bd = bd[:, ::-1]
        if random.random() < 0.5:
            img = np.ascontiguousarray(img[::-1, :, :])
            fg = fg[::-1, :]
            bd = bd[::-1, :]

        # 亮度/对比（线性）
        if random.random() < 0.8:
            alpha = 0.9 + 0.3 * random.random()   # 对比
            beta  = -10 + 20 * random.random()    # 亮度
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        return img, fg, bd

    def __getitem__(self, idx: int):
        d: Path = self.samples[idx]
        # 读文件
        img = _load_png(d / "image.png", mode="RGB")         # (H,W,3) uint8
        fg  = _load_png(d / "fg.png", mode="L")              # (H,W) uint8
        bd  = _load_png(d / "boundary.png", mode="L")        # (H,W) uint8
        inst_path = d / "inst.npy"

        # resize
        img = _resize(img, self.img_size, Image.BILINEAR)
        fg  = _resize(fg,  self.img_size, Image.NEAREST)
        bd  = _resize(bd,  self.img_size, Image.NEAREST)

        # train增强
        if self.augment:
            img, fg, bd = self._augment_inplace(img, fg, bd)

        # to tensor
        x = self.to_tensor(img)                 # [3,H,W] 0..1
        if self.normalize_tf is not None:
            x = self.normalize_tf(x)

        # 监督：0/1
        y = torch.from_numpy(
            np.stack([(fg > 127).astype(np.float32),
                      (bd > 127).astype(np.float32)], axis=0)
        )  # [2,H,W]

        meta = {
            "inst_path": str(inst_path),
            "sample_dir": str(d),
            "fold": d.parent.name
        }
        return x, y, meta


# ========== 构建多折数据加载器 ==========
def build_pannuke_loaders(
    prepared_root: str,
    fold_splits: Dict[str, List[str]],
    img_size: int = 256,
    batch_size: int = 8,
    num_workers: int = 4,
    seed: int = 42,
    normalize: bool = True,
) -> Dict[str, DataLoader]:
    """
    fold_splits 形如：
      {
        "train": ["fold1", "fold2"],
        "val":   ["fold3"],
        "test":  ["fold3"]   # 也可以和 val 不同，例如 ["fold2"]
      }
    返回：{"train": dl_train, "val": dl_val, "test": dl_test}
    """
    assert "train" in fold_splits and len(fold_splits["train"]) > 0, "需要指定train folds"
    # val / test 可选
    splits_present = [k for k in ["train", "val", "test"] if k in fold_splits and len(fold_splits[k]) > 0]

    loaders = {}
    for split in splits_present:
        ds = PanNukeFoldDataset(
            prepared_root=prepared_root,
            folds=fold_splits[split],
            split=split,
            img_size=img_size,
            augment=True if split == "train" else False,
            seed=seed,
            normalize=normalize,
        )
        dl = DataLoader(
            ds,
            batch_size=batch_size if split == "train" else max(1, batch_size // 2),
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=(num_workers > 0),
            drop_last=(split == "train"),
        )
        loaders[split] = dl
    return loaders


# ========== 便捷配置：三折互换 ==========
def make_three_fold_protocol(which_case: int) -> Dict[str, List[str]]:
    """
    三折互换设置（给出三种典型划分）：
      case=1: train: fold1+fold2, val: fold3, test: fold3
      case=2: train: fold1+fold3, val: fold2, test: fold2
      case=3: train: fold2+fold3, val: fold1, test: fold1
    """
    assert which_case in [1,2,3]
    if which_case == 1:
        return {"train": ["fold1","fold2"], "val": ["fold3"], "test": ["fold3"]}
    if which_case == 2:
        return {"train": ["fold1","fold3"], "val": ["fold2"], "test": ["fold2"]}
    return {"train": ["fold2","fold3"], "val": ["fold1"], "test": ["fold1"]}


# ========== 使用示例 ==========
if __name__ == "__main__":
    # 举例：使用方案1（fold1+fold2训练；fold3做验证和测试）
    prepared_root = "/root/autodl-fs/Pannuke"
    fold_splits = make_three_fold_protocol(which_case=1)

    loaders = build_pannuke_loaders(
        prepared_root=prepared_root,
        fold_splits=fold_splits,
        img_size=256,
        batch_size=8,
        num_workers=4,
        seed=42,
        normalize=True,
    )

    # 取一批看看形状是否正确
    for split, dl in loaders.items():
        xb, yb, mb = next(iter(dl))
        print(split, xb.shape, yb.shape, mb["fold"][0])
        # 预期：xb -> [B,3,256,256]; yb -> [B,2,256,256]