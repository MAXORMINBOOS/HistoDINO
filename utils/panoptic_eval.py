# panoptic_eval.py
import numpy as np
import torch
from scipy import ndimage as ndi
from typing import Dict, Optional, Tuple

# --------- 后处理：fg/boundary -> 实例ID图 ----------
@torch.no_grad()
def logits_to_instances(logits: torch.Tensor, thr_fg=0.5, thr_bd=0.5, use_watershed=False) -> np.ndarray:
    """
    logits: [1 or B, C, H, W] (C=2: [fg, boundary] 或 C=1: 仅fg)
    返回单张图的实例ID np.int32（若B>1，此函数请在外层循环逐张处理）
    """
    if logits.ndim == 4:
        probs = torch.sigmoid(logits)[0].detach().cpu().numpy()  # [C,H,W]
    else:
        probs = torch.sigmoid(logits).detach().cpu().numpy()
    C, H, W = probs.shape
    if C == 1:
        fg = (probs[0] > thr_fg).astype(np.uint8)
        seeds = fg
    else:
        fg = (probs[0] > thr_fg).astype(np.uint8)
        bd = (probs[1] > thr_bd).astype(np.uint8)
        seeds = (fg & (bd == 0)).astype(np.uint8)

    if not use_watershed:
        labeled, _ = ndi.label(seeds, structure=np.ones((3,3), dtype=np.uint8))
        return labeled.astype(np.int32)

    # 简化“伪分水岭”：先连通域，再有限次膨胀贴合 fg
    inst, _ = ndi.label(seeds, structure=np.ones((3,3), dtype=np.uint8))
    for _ in range(12):
        if np.all((inst > 0) == (fg > 0)): break
        inst = ndi.grey_dilation(inst, size=(3,3))
        inst[fg == 0] = 0
    return inst.astype(np.int32)


# --------- PQ 核心：按类别匹配并计算 ---------
def _relabel_consecutive(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """把实例ID重映射为 0..K；返回 (new_arr, id_list) 其中 id_list[k] 是原ID"""
    ids = np.unique(arr)
    ids = ids[ids > 0]
    if ids.size == 0:
        return np.zeros_like(arr, dtype=np.int32), np.array([], dtype=np.int32)
    lut = {int(i): idx+1 for idx, i in enumerate(ids)}  # 0 保留给背景
    out = np.zeros_like(arr, dtype=np.int32)
    for old, new in lut.items():
        out[arr == old] = new
    id_list = np.array([0] + [int(i) for i in ids], dtype=np.int32)  # 索引->原ID
    return out, id_list

def _pairwise_intersection(gt_ids_img: np.ndarray, pred_ids_img: np.ndarray, max_gt: int, max_pr: int) -> np.ndarray:
    """
    根据 (gt_id_index, pred_id_index) 生成交集像素计数矩阵 [max_gt+1, max_pr+1]
    这里 gt_ids_img/pred_ids_img 是“索引图”，0=背景，1..K 对应第k个实例
    """
    valid = (gt_ids_img > 0) | (pred_ids_img > 0)
    if not np.any(valid):
        return np.zeros((max_gt+1, max_pr+1), dtype=np.int64)
    gt_idx = gt_ids_img[valid]
    pr_idx = pred_ids_img[valid]
    pair = gt_idx.astype(np.int64) * (max_pr+1) + pr_idx.astype(np.int64)
    binc = np.bincount(pair, minlength=(max_gt+1)*(max_pr+1))
    inter = binc.reshape((max_gt+1, max_pr+1))
    return inter

def _compute_pq_for_class(gt_inst: np.ndarray, gt_type: np.ndarray,
                          pr_inst: np.ndarray, pr_type: np.ndarray,
                          cls: int, iou_thr: float = 0.5) -> Tuple[float,int,int,int]:
    """
    针对单一类别 cls 计算：PQ_c，以及 TP/FP/FN。
    gt_inst, pr_inst: 实例ID图 (H,W)，0=背景
    gt_type, pr_type: 类型图 (H,W)，0=背景或未定义
    """
    gt_mask = (gt_type == cls) & (gt_inst > 0)
    pr_mask = (pr_type == cls) & (pr_inst > 0)

    if not np.any(gt_mask) and not np.any(pr_mask):
        return np.nan, 0, 0, 0  # 该类别在本图不存在

    # 只保留该类的实例像素，其他置0
    gt_ids = gt_inst.copy(); gt_ids[~gt_mask] = 0
    pr_ids = pr_inst.copy(); pr_ids[~pr_mask] = 0

    gt_idx_img, gt_id_list = _relabel_consecutive(gt_ids)   # 0..G
    pr_idx_img, pr_id_list = _relabel_consecutive(pr_ids)   # 0..P
    G = int(gt_idx_img.max()); P = int(pr_idx_img.max())

    if G == 0 and P == 0:
        return np.nan, 0, 0, 0
    # 面积
    gt_areas = np.bincount(gt_idx_img.ravel(), minlength=G+1).astype(np.int64)  # [0..G]
    pr_areas = np.bincount(pr_idx_img.ravel(), minlength=P+1).astype(np.int64)  # [0..P]
    # 交集矩阵
    inter = _pairwise_intersection(gt_idx_img, pr_idx_img, G, P)  # [G+1, P+1]
    # 只看非背景（索引>=1）
    inter = inter[1:, 1:]
    if inter.size == 0:
        TP = 0; FP = P; FN = G
        pq = 0.0 if (TP + 0.5*FP + 0.5*FN) > 0 else np.nan
        return pq, TP, FP, FN

    # IoU 矩阵
    gt_areas_nb = gt_areas[1:][:, None]   # [G,1]
    pr_areas_nb = pr_areas[1:][None, :]   # [1,P]
    union = gt_areas_nb + pr_areas_nb - inter
    iou = np.where(union > 0, inter / union, 0.0)

    # 匹配：IoU>thr 的最大匹配（贪心：从大到小）
    gid, pid = np.where(iou > iou_thr)
    if gid.size == 0:
        TP = 0; FP = P; FN = G
        pq = 0.0 if (TP + 0.5*FP + 0.5*FN) > 0 else np.nan
        return pq, TP, FP, FN

    pairs = list(zip(gid.tolist(), pid.tolist(), iou[gid, pid].tolist()))
    pairs.sort(key=lambda x: x[2], reverse=True)
    used_g = set(); used_p = set()
    sum_iou = 0.0; TP = 0
    for g, p, v in pairs:
        if g in used_g or p in used_p: 
            continue
        used_g.add(g); used_p.add(p)
        TP += 1
        sum_iou += float(v)

    FP = P - TP
    FN = G - TP
    denom = TP + 0.5*FP + 0.5*FN
    pq = (sum_iou / denom) if denom > 0 else np.nan
    return pq, TP, FP, FN


# --------- bPQ / mPQ 计算入口 ---------
def compute_binary_pq(gt_inst: np.ndarray, pr_inst: np.ndarray, iou_thr: float = 0.5) -> float:
    """
    bPQ：不分类型，所有实例同一类
    """
    # 类型图都设为1（nucleus）
    gt_type = (gt_inst > 0).astype(np.int32)
    pr_type = (pr_inst > 0).astype(np.int32)
    pq, TP, FP, FN = _compute_pq_for_class(gt_inst, gt_type, pr_inst, pr_type, cls=1, iou_thr=iou_thr)
    return 0.0 if np.isnan(pq) else float(pq)

def compute_multiclass_pq(gt_inst: np.ndarray, gt_type: np.ndarray,
                          pr_inst: np.ndarray, pr_type: np.ndarray,
                          classes: Tuple[int, ...] = (1,2,3,4,5),
                          iou_thr: float = 0.5) -> Dict[str, float]:
    """
    严格 mPQ：使用预测类型 pr_type
    返回：{"PQ": meanPQ, "PQ_c1":..., "PQ_c2":...}（仅对在GT中出现过的类别求平均）
    """
    per_cls = {}
    valid = []
    for c in classes:
        pq, TP, FP, FN = _compute_pq_for_class(gt_inst, gt_type, pr_inst, pr_type, cls=c, iou_thr=iou_thr)
        if not np.isnan(pq):
            per_cls[f"PQ_c{c}"] = float(pq)
            valid.append(pq)
    mean_pq = float(np.mean(valid)) if len(valid) > 0 else 0.0
    per_cls["PQ"] = mean_pq
    return per_cls

def assign_types_by_max_iou(gt_inst: np.ndarray, gt_type: np.ndarray,
                            pr_inst: np.ndarray, classes=(1,2,3,4,5)) -> np.ndarray:
    """
    ORACLE 分配：对每个预测实例，找与之 IoU 最大的 GT 实例并取其类别（无匹配则0）
    仅用于估计 mPQ 的上界，不可当正式成绩。
    """
    pr_idx, pr_ids = _relabel_consecutive(pr_inst)
    gt_idx, gt_ids = _relabel_consecutive(gt_inst)
    P = int(pr_idx.max()); G = int(gt_idx.max())
    if P == 0:
        return np.zeros_like(pr_inst, dtype=np.int32)

    gt_areas = np.bincount(gt_idx.ravel(), minlength=G+1).astype(np.int64)
    pr_areas = np.bincount(pr_idx.ravel(), minlength=P+1).astype(np.int64)
    inter = _pairwise_intersection(gt_idx, pr_idx, G, P)[1:,1:]  # [G,P]
    gt_areas_nb = gt_areas[1:][:, None]
    pr_areas_nb = pr_areas[1:][None, :]
    union = gt_areas_nb + pr_areas_nb - inter
    iou = np.where(union > 0, inter/union, 0.0)  # [G,P]

    # 每个预测实例找最大 IoU 的 GT
    best_gt = iou.argmax(axis=0) if G>0 else np.full((P,), -1, dtype=np.int64)
    pr_type = np.zeros_like(pr_inst, dtype=np.int32)
    for p in range(P):
        g = int(best_gt[p])
        if G == 0 or pr_areas[p+1] == 0:
            continue
        if iou[g, p] <= 0:
            continue
        # 取该 GT 的类别（多数像素投票）
        g_id = gt_ids[g+1]
        g_mask = (gt_inst == g_id)
        # 多数投票（其实 gt_type 在 g_mask 内应一致）
        vals, cnts = np.unique(gt_type[g_mask], return_counts=True)
        cls = int(vals[np.argmax(cnts)]) if vals.size > 0 else 0
        pr_type[pr_idx == (p+1)] = cls
    return pr_type
