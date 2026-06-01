import cv2
import numpy as np


def get_foreground(image: np.ndarray, luminance_threshold: float = 0.8):
    """Get tissue area (foreground)
    Args:
        image: Image in RGB (H, W, C)
        luminance_threshold: cutoff for L

    Return:
        Tissue foreground mask (H, W)
    """
    image_lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    L = image_lab[:, :, 0] / 255.
    return L < luminance_threshold


def rgb_to_od(image):
    od = -np.log(np.maximum(image.astype(np.float32), 1.0) / 255)
    return np.maximum(od, 0)


def od_to_rgb(od):
    image = np.minimum(np.exp(-od) * 255, 255).astype(np.uint8)
    return image


def get_stain_matrix(
    image: np.ndarray,
    lambda1: float = 0.1
):
    """
    Stain matrix estimation (Macenko-like, no third-party deps)
    """
    # 保证 numpy 数组 (H, W, 3), uint8
    if not isinstance(image, np.ndarray):
        image = np.asarray(image)
    if image.dtype != np.uint8:
        image = image.astype(np.uint8)

    tissue_mask = get_foreground(image).reshape((-1, ))

    # Convert image to OD (and remove background)
    optical_density = rgb_to_od(image).reshape((-1, 3))
    optical_density = optical_density[tissue_mask]

    # 去除过小 OD 像素（近背景），提升稳健性
    beta = 0.15
    keep = (optical_density > beta).any(axis=1)
    optical_density = optical_density[keep]
    if optical_density.shape[0] < 10:
        # 回退：若像素太少，使用单位正交基的前两行
        stain_matrix = np.array([[1.0, 0.0, 0.0],
                                 [0.0, 1.0, 0.0]], dtype=np.float32)
        return stain_matrix

    # PCA (基于协方差特征分解)
    cov = np.cov(optical_density.T)
    w, v = np.linalg.eigh(cov)            # v 的列为特征向量
    idx = np.argsort(w)[::-1]             # 降序
    v = v[:, idx]
    v12 = v[:, :2]                         # 取前两个主成分 (3,2)

    # 投影到 2D，取角度分位数的极值方向作为两种染色基
    proj = optical_density @ v12           # (N,2)
    angles = np.arctan2(proj[:, 1], proj[:, 0])
    min_phi = np.percentile(angles, 1)
    max_phi = np.percentile(angles, 99)

    v1 = v12 @ np.array([np.cos(min_phi), np.sin(min_phi)], dtype=np.float64)
    v2 = v12 @ np.array([np.cos(max_phi), np.sin(max_phi)], dtype=np.float64)

    # 归一化并堆叠
    v1 = v1 / (np.linalg.norm(v1) + 1e-8)
    v2 = v2 / (np.linalg.norm(v2) + 1e-8)
    stain_matrix = np.stack([v1, v2], axis=0).astype(np.float32)  # (2,3)

    # Assure H on first row, E on second row
    if len(stain_matrix) == 2 and stain_matrix[0, 0] < stain_matrix[1, 0]:
        stain_matrix = stain_matrix[[1, 0], :]

    stain_matrix /= (np.linalg.norm(stain_matrix, axis=1, keepdims=True) + 1e-8)
    return stain_matrix


def get_concentration(
    image: np.ndarray,
    stain_matrix: np.ndarray,
    lambda1: float = 0.01,
):
    # 保证 numpy 数组 (H, W, 3)
    if not isinstance(image, np.ndarray):
        image = np.asarray(image)
    if image.dtype != np.uint8:
        image = image.astype(np.uint8)

    H, W = image.shape[:2]
    optical_density = rgb_to_od(image).reshape((-1, 3))  # (N,3)

    # 向量化最小二乘（非负截断）：求解 C 使 C @ D ≈ OD
    # D: (2,3), C: (N,2), OD: (N,3)
    D = stain_matrix.astype(np.float32)                   # (2,3)
    DT = D.T                                              # (3,2)
    G = D @ DT                                            # (2,2)
    G_inv = np.linalg.inv(G + 1e-6 * np.eye(2, dtype=np.float32))
    C = (optical_density @ DT) @ G_inv                    # (N,2)
    C = np.clip(C, 0.0, None)
    C = C.reshape(H, W, -1).astype(np.float32)
    return C
