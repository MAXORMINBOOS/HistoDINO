import os
import sys
import math
import argparse
from typing import List, Tuple, Dict, Any

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from torchvision import transforms as T
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

# 让 Python 能找到本工程的 "model" 包
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.append(CURRENT_DIR)

from model.unet_qformer_lora import Dinov3_encoder  # noqa: E402


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def is_image_file(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in IMG_EXTS


def list_images(root: str, limit: int = None) -> List[Tuple[str, str]]:
    """
    返回 (image_path, label_name)
    label_name: 若目录结构为 root/class_x/xxx.jpg，则 label_name = class_x；否则为 ""。
    """
    paths = []
    if os.path.isdir(root):
        for dirpath, _, filenames in os.walk(root):
            for fn in filenames:
                if is_image_file(fn):
                    full = os.path.join(dirpath, fn)
                    parent = os.path.basename(os.path.dirname(full))
                    label = parent if os.path.abspath(os.path.dirname(full)) != os.path.abspath(root) else ""
                    paths.append((full, label))
    elif os.path.isfile(root) and is_image_file(root):
        paths = [(root, "")]
    else:
        raise FileNotFoundError(f"Data path not found or not an image: {root}")

    # 稳定排序，且可裁剪数量
    paths.sort()
    if limit is not None and limit > 0:
        paths = paths[:limit]
    return paths


class ImageFolderLite(Dataset):
    def __init__(self, img_label_pairs: List[Tuple[str, str]], size: int = 224):
        self.samples = img_label_pairs
        self.size = size
        self.label_names = sorted(list({label for _, label in img_label_pairs}))
        self.label_to_idx = {name: i for i, name in enumerate(self.label_names)}
        # torchvision transforms
        self.tf = T.Compose([
            T.Resize(self.size, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(self.size),
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406),
                        std=(0.229, 0.224, 0.225))
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label_name = self.samples[idx]
        img = Image.open(path).convert("RGB")
        x = self.tf(img)
        # label index, 若没有类名则置为 0
        y = self.label_to_idx.get(label_name, 0)
        return x, y, path, label_name


def is_perfect_square(n: int) -> bool:
    if n <= 0:
        return False
    r = int(math.isqrt(n))
    return r * r == n


def maybe_drop_cls(tokens: torch.Tensor) -> torch.Tensor:
    """
    对形如 (B, N, D) 的序列，若 N-1 是完全平方数，启发式地认为第 1 个 token 是 CLS，则丢弃。
    """
    if tokens.dim() != 3:
        return tokens
    B, N, D = tokens.shape
    if N > 1 and is_perfect_square(N - 1):
        return tokens[:, 1:, :]
    return tokens


def features_to_tokens(feat: torch.Tensor) -> torch.Tensor:
    """
    将 ViT 特征统一成 (B, N, D):
    - 若 (B, N, D) 直接返回
    - 若 (B, D, H, W) -> (B, H*W, D)
    """
    if feat.dim() == 3:
        return feat
    elif feat.dim() == 4:
        B, D, H, W = feat.shape
        return feat.permute(0, 2, 3, 1).contiguous().view(B, H * W, D)
    else:
        raise ValueError(f"Unexpected feature shape: {tuple(feat.shape)}")


def aggregate_image_level(tokens: torch.Tensor, drop_cls: bool = True) -> torch.Tensor:
    """
    tokens: (B, N, D)
    返回 (B, D)，用 token mean 作为全局表征。
    """
    if drop_cls:
        tokens = maybe_drop_cls(tokens)
    return tokens.mean(dim=1)


def sample_tokens(tokens: torch.Tensor, max_tokens: int, rng: np.random.RandomState) -> Tuple[torch.Tensor, np.ndarray]:
    """
    从 (B, N, D) 中抽样不超过 max_tokens 个 token。返回 (M, D) 和 token 对应的 batch 索引（用于标签继承）。
    """
    B, N, D = tokens.shape
    total = B * N
    flat = tokens.reshape(total, D)
    if total <= max_tokens:
        # 全部保留
        idx = np.arange(total, dtype=np.int64)
        return flat, idx // N
    # 随机抽样
    sel = rng.choice(total, size=max_tokens, replace=False)
    sel.sort()
    return flat[sel], sel // N


def run_tsne(X: np.ndarray, perplexity: float, seed: int = 42) -> np.ndarray:
    tsne = TSNE(
        n_components=2,
        init="pca",
        learning_rate="auto",
        perplexity=perplexity,
        n_iter=1000,
        random_state=seed,
        verbose=1,
        square_distances=True,
    )
    Y = tsne.fit_transform(X)
    return Y


def plot_scatter(Y: np.ndarray, labels: np.ndarray, label_names: List[str], title: str, save_path: str):
    plt.figure(figsize=(8, 6))
    if len(label_names) <= 10:
        # 分类数量不多时，用不同颜色
        classes = np.unique(labels)
        for c in classes:
            idx = labels == c
            plt.scatter(Y[idx, 0], Y[idx, 1], s=12, label=label_names[c] if c < len(label_names) else str(c), alpha=0.8)
        plt.legend(loc="best", fontsize=8, markerscale=1.5)
    else:
        # 类别较多时颜色复用
        plt.scatter(Y[:, 0], Y[:, 1], s=8, c=labels, cmap="tab20", alpha=0.8)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


@torch.no_grad()
def extract_features(
    encoder: Dinov3_encoder,
    loader: DataLoader,
    device: torch.device,
    mode: str = "image",
    max_tokens: int = 10000,
    seed: int = 42,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, List[str]]:
    """
    返回:
      stage2emb: dict["1".."4"] -> (N_samples, D) for image 模式 或 (M_tokens, D) for token 模式
      labels: 对应的标签 id（image 模式是图像标签；token 模式是 token 所属图像标签）
      label_names: 标签名列表（可能为空字符串）
    """
    encoder.eval()
    rng = np.random.RandomState(seed)

    all_emb: Dict[str, List[np.ndarray]] = {"1": [], "2": [], "3": [], "4": []}
    all_labels: List[int] = []
    all_label_names: List[str] = []

    # 我们也要保留 token 模式下的 label 对齐
    token_labels_per_stage: Dict[str, List[np.ndarray]] = {"1": [], "2": [], "3": [], "4": []}

    for images, labels, paths, label_names in loader:
        images = images.to(device, non_blocking=True)
        # forward Dinov3_encoder -> dict("1".."4")
        feats = encoder(images)  # {"1": (B, N, D) or (B, D, H, W), ...}

        if mode == "image":
            for k in ("1", "2", "3", "4"):
                tokens = features_to_tokens(feats[k])
                pooled = aggregate_image_level(tokens, drop_cls=True)  # (B, D)
                all_emb[k].append(pooled.cpu().numpy())
            all_labels.append(labels.numpy())
            all_label_names.extend(label_names)
        else:
            # token 模式：对每个阶段单独抽样 token
            for k in ("1", "2", "3", "4"):
                tokens = features_to_tokens(feats[k])
                tokens = maybe_drop_cls(tokens)
                sampled, src_img_idx = sample_tokens(tokens, max_tokens=max_tokens, rng=rng)  # (M, D) & (M,)
                all_emb[k].append(sampled.cpu().numpy())
                token_labels_per_stage[k].append(src_img_idx.cpu().numpy() if torch.is_tensor(src_img_idx) else src_img_idx)
            # 为保持标签映射，我们累积图像标签，后面会按 src_img_idx 去索引
            all_labels.append(labels.numpy())
            all_label_names.extend(label_names)

    # 汇总
    label_names_unique = sorted(list({n for n in all_label_names})) if len(all_label_names) > 0 else []
    # 构建 label_name -> id 的稳定映射（训练集已经在 Dataset 内有一份；这里再稳妥处理）
    name_to_id = {n: i for i, n in enumerate(label_names_unique)}
    # 将 all_labels（每 batch 的图像标签 id）展开
    img_labels = np.concatenate(all_labels, axis=0) if len(all_labels) else np.array([], dtype=np.int64)

    if mode == "image":
        stage2emb_np = {k: np.concatenate(v, axis=0) if len(v) else np.zeros((0, 1), dtype=np.float32) for k, v in all_emb.items()}
        return stage2emb_np, img_labels, label_names_unique

    # token 模式
    stage2emb_np = {}
    stage2labels = {}
    # 将每个阶段的抽样 token 以及它们来源图像的 label 对齐
    for k in ("1", "2", "3", "4"):
        if len(all_emb[k]) == 0:
            stage2emb_np[k] = np.zeros((0, 1), dtype=np.float32)
            stage2labels[k] = np.zeros((0,), dtype=np.int64)
            continue
        emb = np.concatenate(all_emb[k], axis=0)  # (M, D)
        src_idx = np.concatenate(token_labels_per_stage[k], axis=0)  # (M,)
        # 将 token 的图像索引映射到其图像标签
        labels_tokens = img_labels[src_idx]
        stage2emb_np[k] = emb
        stage2labels[k] = labels_tokens

    # 为了统一输出格式，这里返回 token 模式下第一阶段的标签；后续画图时按阶段使用对应的 labels
    return stage2emb_np, stage2labels, label_names_unique


def main():
    parser = argparse.ArgumentParser(description="t-SNE visualization for DINOv3 intermediate features")
    parser.add_argument("--data", type=str, required=True, help="Image file or directory")
    parser.add_argument("--backbone", type=str, default="vitb16", choices=["vits16", "vitb16", "vitl16", "vit7b16"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-images", type=int, default=256, help="limit number of images to load (for speed)")
    parser.add_argument("--size", type=int, default=224, help="resize and center crop size")
    parser.add_argument("--mode", type=str, default="image", choices=["image", "token"], help="t-SNE on image-level vectors or tokens")
    parser.add_argument("--max-tokens", type=int, default=12000, help="max tokens sampled per stage for token mode")
    parser.add_argument("--perplexity", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="./tsne_out")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    # 数据
    pairs = list_images(args.data, limit=args.num_images)
    if len(pairs) == 0:
        print(f"No images found in {args.data}")
        return
    dataset = ImageFolderLite(pairs, size=args.size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    # 模型（仅用 Dinov3_encoder，不使用 LoRA）
    device = torch.device(args.device)
    encoder = Dinov3_encoder(
        backbone_type=args.backbone,
        freeze_backbone=True,
        use_lora=False
    ).to(device).eval()

    # 提取特征
    print(f"Extracting features in mode={args.mode} ...")
    if args.mode == "image":
        stage2emb_np, labels, label_names = extract_features(
            encoder, loader, device, mode=args.mode, max_tokens=args.max_tokens, seed=args.seed
        )
        # 每个阶段单独做 t-SNE
        for stage in ("1", "2", "3", "4"):
            X = stage2emb_np[stage]
            if X.shape[0] < 3:
                print(f"Stage {stage}: not enough samples ({X.shape[0]}) for t-SNE, skip.")
                continue
            print(f"Running t-SNE for stage {stage} on {X.shape[0]} samples (dim={X.shape[1]}) ...")
            Y = run_tsne(X, perplexity=args.perplexity, seed=args.seed)
            np.save(os.path.join(args.output, f"tsne_stage{stage}.npy"), Y)
            plot_scatter(
                Y,
                labels=labels,
                label_names=label_names if len(label_names) > 0 else ["data"],
                title=f"DINOv3 stage {stage} (image-level)",
                save_path=os.path.join(args.output, f"tsne_stage{stage}.png"),
            )
            print(f"Saved: {os.path.join(args.output, f'tsne_stage{stage}.png')}")
    else:
        # token 模式
        stage2emb_np, stage2labels, label_names = extract_features(
            encoder, loader, device, mode=args.mode, max_tokens=args.max_tokens, seed=args.seed
        )
        for stage in ("1", "2", "3", "4"):
            X = stage2emb_np[stage]
            if X.shape[0] < 3:
                print(f"Stage {stage}: not enough tokens ({X.shape[0]}) for t-SNE, skip.")
                continue
            print(f"Running t-SNE for stage {stage} on {X.shape[0]} tokens (dim={X.shape[1]}) ...")
            Y = run_tsne(X, perplexity=args.perplexity, seed=args.seed)
            np.save(os.path.join(args.output, f"tsne_stage{stage}.npy"), Y)
            labels_tokens = stage2labels[stage]
            plot_scatter(
                Y,
                labels=labels_tokens,
                label_names=label_names if len(label_names) > 0 else ["data"],
                title=f"DINOv3 stage {stage} (token-level)",
                save_path=os.path.join(args.output, f"tsne_stage{stage}.png"),
            )
            print(f"Saved: {os.path.join(args.output, f'tsne_stage{stage}.png')}")

    print("Done.")


if __name__ == "__main__":
    main()