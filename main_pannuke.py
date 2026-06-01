# 系统相关
import os
import time
import random
import warnings
import argparse

# 机器学习相关
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

# 自定义模块
from utils.common import print_trainable_parameters

from utils.dataset import SegmentationDataset
from utils.loss_function import get_criterion
from utils.evaluation import eval_mask_slice

warnings.filterwarnings('ignore', category=UserWarning)

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

from scipy import ndimage as ndi

# ========= Fast instance & PQ utils =========
import numpy as np, torch, os
import cv2
from typing import Tuple, Dict

@torch.no_grad()
def fast_logits_to_instances(logits: torch.Tensor, thr_fg=0.5, thr_bd=0.5) -> np.ndarray:
    """
    logits: [1 or B, C, H, W] (C=2: [fg, boundary] | C=1: fg)
    返回: 实例ID图 (np.int32)
    用 OpenCV connectedComponents(8-neigh) 代替 scipy.ndimage.label，并移除“伪分水岭”膨胀循环。
    """
    if logits.ndim == 4:
        probs = torch.sigmoid(logits)[0].detach().cpu().numpy()
    else:
        probs = torch.sigmoid(logits).detach().cpu().numpy()
    C, H, W = probs.shape
    if C == 1:
        seeds = (probs[0] > thr_fg).astype(np.uint8)
    else:
        fg = (probs[0] > thr_fg).astype(np.uint8)
        bd = (probs[1] > thr_bd).astype(np.uint8)
        seeds = (fg & (bd == 0)).astype(np.uint8)

    # OpenCV: 8-connected components, background=0, labels in [0..K]
    K, labels = cv2.connectedComponents(seeds, connectivity=8)
    return labels.astype(np.int32)  # 0=bg, 1..K-1 instances

def _relabel_consecutive(arr: np.ndarray):
    ids = np.unique(arr); ids = ids[ids>0]
    if ids.size == 0: return np.zeros_like(arr, np.int32), np.array([], np.int32)
    lut = {int(i): k+1 for k,i in enumerate(ids)}   # 1..K
    out = np.zeros_like(arr, np.int32)
    for old,new in lut.items(): out[arr==old] = new
    id_list = np.array([0]+[int(i) for i in ids], np.int32)
    return out, id_list

def _pairwise_intersection(gt_idx_img: np.ndarray, pr_idx_img: np.ndarray, G: int, P: int) -> np.ndarray:
    valid = (gt_idx_img>0) | (pr_idx_img>0)
    if not np.any(valid): return np.zeros((G+1,P+1), np.int64)
    gt = gt_idx_img[valid].astype(np.int64); pr = pr_idx_img[valid].astype(np.int64)
    pair = gt*(P+1) + pr
    binc = np.bincount(pair, minlength=(G+1)*(P+1))
    return binc.reshape((G+1,P+1))

def _greedy_match_sum_iou(inter: np.ndarray, gt_areas: np.ndarray, pr_areas: np.ndarray, thr: float) -> Tuple[float,int,int,int]:
    """对给定类别的 inter 子矩阵做贪心匹配（IoU>thr），返回 sumIoU, TP, FP, FN"""
    if inter.size == 0:
        return 0.0, 0, inter.shape[1], inter.shape[0]
    union = gt_areas[:,None] + pr_areas[None,:] - inter
    iou = np.where(union>0, inter/union, 0.0)
    gid, pid = np.where(iou > thr)
    if gid.size == 0:
        return 0.0, 0, inter.shape[1], inter.shape[0]
    pairs = sorted(zip(gid.tolist(), pid.tolist(), iou[gid,pid].tolist()), key=lambda x:x[2], reverse=True)
    used_g, used_p = set(), set()
    TP = 0; sum_iou = 0.0
    for g,p,v in pairs:
        if g in used_g or p in used_p: continue
        used_g.add(g); used_p.add(p)
        TP += 1; sum_iou += float(v)
    FP = inter.shape[1] - TP
    FN = inter.shape[0] - TP
    return sum_iou, TP, FP, FN

def fast_bPQ(gt_inst: np.ndarray, pr_inst: np.ndarray, thr=0.5) -> float:
    gt_idx, _ = _relabel_consecutive(gt_inst)
    pr_idx, _ = _relabel_consecutive(pr_inst)
    G = int(gt_idx.max()); P = int(pr_idx.max())
    if G==0 and P==0: return 0.0
    inter = _pairwise_intersection(gt_idx, pr_idx, G, P)[1:,1:]   # [G,P]
    gt_areas = np.bincount(gt_idx.ravel(), minlength=G+1)[1:].astype(np.int64)
    pr_areas = np.bincount(pr_idx.ravel(), minlength=P+1)[1:].astype(np.int64)
    sum_iou, TP, FP, FN = _greedy_match_sum_iou(inter, gt_areas, pr_areas, thr)
    denom = TP + 0.5*FP + 0.5*FN
    return float(sum_iou/denom) if denom>0 else 0.0

def fast_mPQ(
    gt_inst: np.ndarray, gt_type: np.ndarray,
    pr_inst:  np.ndarray, pr_type:  np.ndarray,
    classes=(1,2,3,4,5), thr=0.5
) -> Dict[str,float]:
    """
    关键加速：一次性构造 G/P 索引图和 inter，全局算完，然后按类别子集切片。
    需要为每个实例准备“实例->类别”的索引映射（多数投票），随后对 inter 做子矩阵切片。
    """
    # 1) 编号为 0..G / 0..P
    gt_idx, gt_ids = _relabel_consecutive(gt_inst)
    pr_idx, pr_ids = _relabel_consecutive(pr_inst)
    G = int(gt_idx.max()); P = int(pr_idx.max())
    if G==0 and P==0:
        return {"PQ": 0.0}
    # 2) 全局 inter / areas
    inter_full = _pairwise_intersection(gt_idx, pr_idx, G, P)[1:,1:]  # [G,P]
    gt_areas   = np.bincount(gt_idx.ravel(), minlength=G+1)[1:].astype(np.int64)
    pr_areas   = np.bincount(pr_idx.ravel(), minlength=P+1)[1:].astype(np.int64)

    # 3) 实例 -> 类别（多数投票）
    gt_inst_cls = np.zeros(G, np.int32)  # 索引 0..G-1
    pr_inst_cls = np.zeros(P, np.int32)
    # GT
    for g in range(G):
        gid = gt_ids[g+1]
        vals, cnts = np.unique(gt_type[gt_inst==gid], return_counts=True)
        gt_inst_cls[g] = int(vals[np.argmax(cnts)]) if vals.size>0 else 0
    # Pred
    for p in range(P):
        pid = pr_ids[p+1]
        vals, cnts = np.unique(pr_type[pr_inst==pid], return_counts=True)
        pr_inst_cls[p] = int(vals[np.argmax(cnts)]) if vals.size>0 else 0

    # 4) 按类别切片匹配
    per_cls = {}
    valid = []
    for c in classes:
        g_sel = np.where(gt_inst_cls == c)[0]
        p_sel = np.where(pr_inst_cls == c)[0]
        if g_sel.size==0 and p_sel.size==0: 
            continue
        inter_c = inter_full[np.ix_(g_sel, p_sel)]
        gt_a_c  = gt_areas[g_sel]
        pr_a_c  = pr_areas[p_sel]
        sum_iou, TP, FP, FN = _greedy_match_sum_iou(inter_c, gt_a_c, pr_a_c, thr)
        denom = TP + 0.5*FP + 0.5*FN
        pq_c = float(sum_iou/denom) if denom>0 else 0.0
        per_cls[f"PQ_c{c}"] = pq_c
        valid.append(pq_c)

    per_cls["PQ"] = float(np.mean(valid)) if len(valid)>0 else 0.0
    return per_cls

def fast_oracle_assign(gt_inst: np.ndarray, gt_type: np.ndarray, pr_inst: np.ndarray) -> np.ndarray:
    """ 上界：给每个预测实例赋予与其 IoU 最大的 GT 实例类别（O(G+P) 匹配基于 inter_full） """
    pr_idx, pr_ids = _relabel_consecutive(pr_inst)
    gt_idx, gt_ids = _relabel_consecutive(gt_inst)
    G = int(gt_idx.max()); P = int(pr_idx.max())
    if P==0: return np.zeros_like(pr_inst, np.int32)

    inter = _pairwise_intersection(gt_idx, pr_idx, G, P)[1:,1:]  # [G,P]
    # 每列取最大交集（与 IoU 最大等价，分母固定时）
    best_g = inter.argmax(axis=0) if G>0 else np.full((P,), -1, np.int64)

    pr_type = np.zeros_like(pr_inst, np.int32)
    for p in range(P):
        g = int(best_g[p]); 
        if G==0: continue
        gid = gt_ids[g+1]
        vals, cnts = np.unique(gt_type[gt_inst==gid], return_counts=True)
        cls = int(vals[np.argmax(cnts)]) if vals.size>0 else 0
        pr_type[pr_idx==(p+1)] = cls
    return pr_type


# ========================= 损失与指标 =========================
import torch.nn.functional as F

class DiceLoss(torch.nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps
    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        dims = (0,2,3)
        inter = (probs*targets).sum(dim=dims)
        denom = probs.sum(dim=dims) + targets.sum(dim=dims) + self.eps
        dice = (2*inter)/denom
        return 1.0 - dice.mean()

dice_criterion = DiceLoss()

def seg_loss(logits, targets, cls_weights=(1.0, 2.0), bce_w=0.5, dice_w=0.5):
    # logits: [B,C,H,W] raw; targets: [B,C,H,W] {0,1}
    C = logits.shape[1]
    if C == 1:
        # 单通道：只训练前景
        bce = F.binary_cross_entropy_with_logits(logits[:,0], targets[:,0])
        dice = DiceLoss()(logits[:,0:1], targets[:,0:1])
        return bce_w*bce + dice_w*dice
    else:
        w = torch.tensor(cls_weights, device=logits.device, dtype=logits.dtype).view(1,2,1,1)
        bce  = F.binary_cross_entropy_with_logits(logits, targets, weight=w)
        dice = DiceLoss()(logits, targets)
        return bce_w*bce + dice_w*dice

@torch.no_grad()
def dice_per_channel(logits, targets, thr=0.5):
    probs = torch.sigmoid(logits)
    preds = (probs > thr).float()
    C = logits.shape[1]
    metrics = []
    for c in range(C):
        p = preds[:,c]; g = targets[:,c]
        inter = (p*g).sum(dim=(1,2))
        denom = p.sum(dim=(1,2)) + g.sum(dim=(1,2)) + 1e-6
        metrics.append((2*inter/denom).mean().item())
    return metrics  # len=C

def train_one_epoch(epoch, model, train_loader, optimizer, scheduler, scaler, max_norm):
    model.train()
    loss_sum = 0.0
    n = 0
    for x, y, _ in train_loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', enabled=(args.device.startswith("cuda"))):
            logits = model(x)
            # 若模型是单通道，则只取 y 的前景通道
            if out_channels == 1 and y.shape[1] > 1:
                y = y[:,0:1]
            loss = seg_loss(logits, y)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        scaler.step(optimizer)
        scaler.update()

        bs = x.size(0)
        loss_sum += loss.item() * bs
        n += bs

    if scheduler is not None:
        scheduler.step()

    return loss_sum / max(1, n)

@torch.no_grad()
def evaluate(split_name, loader, model):
    model.eval()
    total_loss = 0.0
    n = 0
    dice_list = []  # 每个 batch 的 per-channel dice

    bPQ_list = []
    mPQ_list = []
    per_class_accum = {1: [], 2: [], 3: [], 4: [], 5: []}

    for x, y, meta in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(x)
        # 对齐通道
        y_used = y[:,0:1] if (out_channels == 1 and y.shape[1] > 1) else y

        loss = seg_loss(logits, y_used)
        total_loss += loss.item() * x.size(0)
        n += x.size(0)

        dpc = dice_per_channel(logits, y_used)  # len=C
        dice_list.append(dpc)

        # -------- bPQ / mPQ 计算（逐张）--------
        B = x.size(0)
        for b in range(B):
            # 实例化（快）
            inst_pred = fast_logits_to_instances(logits[b:b+1], thr_fg=0.5, thr_bd=0.5)

            # 读取 GT
            gt_inst_path = meta["inst_path"][b]
            gt_inst = np.load(gt_inst_path)
            gt_type_path = gt_inst_path.replace("inst.npy", "type.npy")
            gt_type = np.load(gt_type_path) if os.path.isfile(gt_type_path) else (gt_inst>0).astype(np.int32)

            # bPQ
            bpq = fast_bPQ(gt_inst, inst_pred, thr=args.pq_iou_thr)
            bPQ_list.append(bpq)

            # mPQ（无类型头 → oracle 上界或退化单类）
            if args.mpq_oracle:
                pr_type = fast_oracle_assign(gt_inst, gt_type, inst_pred)
            else:
                pr_type = (inst_pred>0).astype(np.int32)

            mpq_dict = fast_mPQ(gt_inst, gt_type, inst_pred, pr_type, classes=(1,2,3,4,5), thr=args.pq_iou_thr)
            mPQ_list.append(mpq_dict["PQ"])
            for c in range(1,6):
                k = f"PQ_c{c}"
                if k in mpq_dict: per_class_accum[c].append(mpq_dict[k])


    avg_loss = total_loss / max(1, n)

    # Dice 汇总
    if len(dice_list) > 0:
        arr = np.array(dice_list, dtype=np.float32)
        mean_per_c = arr.mean(axis=0).tolist()
    else:
        mean_per_c = []

    metrics = {"loss": avg_loss}
    if out_channels == 1:
        metrics.update({"fg_dice": float(mean_per_c[0]) if mean_per_c else 0.0})
    else:
        metrics.update({
            "fg_dice": float(mean_per_c[0]) if mean_per_c else 0.0,
            "bd_dice": float(mean_per_c[1]) if len(mean_per_c) > 1 else 0.0
        })

    # PQ 汇总
    metrics["bPQ"] = float(np.mean(bPQ_list)) if len(bPQ_list)>0 else 0.0
    metrics["mPQ"] = float(np.mean(mPQ_list)) if len(mPQ_list)>0 else 0.0
    for c in range(1,6):
        vals = per_class_accum[c]
        if len(vals)>0:
            metrics[f"mPQ_c{c}"] = float(np.mean(vals))

    return metrics

def main():
    #  ============================================================================= parameters setting ====================================================================================
    parser = argparse.ArgumentParser(description='Networks')
    parser.add_argument('--modelname', default='Pannuke', type=str, help='type of model')
    parser.add_argument('--epochs', type=int, default=100, help='epochs')
    parser.add_argument('--vit_name', type=str, default='vitb16', help='select the vit model for the image encoder of dinov3')
    parser.add_argument('--dino_ckpt', type=str, default='', help='Pretrained checkpoint of DINOv3')
    parser.add_argument('--batch_size', type=int, default=128, help='batch_size per gpu')
    parser.add_argument('--n_gpu', type=int, default=1, help='total gpu')
    parser.add_argument('--base_lr', type=float, default=0.001, help='segmentation network learning rate')
    parser.add_argument('--warmup', type=bool, default=True, help='If activated, warp up the learning from a lower lr to the base_lr') 
    parser.add_argument('--warmup_period', type=int, default=25, help='Warp up iterations, only valid whrn warmup is activated')
    parser.add_argument('--keep_log', type=bool, default=True, help='keep the loss&lr&dice during training or not')
    parser.add_argument('--device', type=str, default='cuda', help='device for training')
    parser.add_argument('--freeze_backbone', type=bool, default=True, help='freeze or no')
    parser.add_argument('--save_path', type=str, default='/root/autodl-tmp/Path_dinov3/work_dir_pannuke', help='save root path')
    parser.add_argument('--pq_iou_thr', type=float, default=0.5, help='IoU threshold for PQ matching')
    parser.add_argument('--mpq_oracle', action='store_true', default=True, help='If set, assign predicted instance class by max-IoU GT (upper bound mPQ)')

    args = parser.parse_args()

    device = torch.device(args.device)

    #  =============================================================== add the seed to make sure the results are reproducible ==============================================================

    seed_value = 42 # the number of seed
    np.random.seed(seed_value)  # set random seed for numpy
    random.seed(seed_value)  # set random seed for python
    os.environ['PYTHONHASHSEED'] = str(seed_value)  # avoid hash random
    torch.manual_seed(seed_value)  # set random seed for CPU
    torch.cuda.manual_seed(seed_value)  # set random seed for one GPU
    torch.cuda.manual_seed_all(seed_value)  # set random seed for all GPU
    torch.backends.cudnn.deterministic = True  # set random seed for convolution

    #  =========================================================================== model and data preparation ============================================================================

    #  ====Q-Dino with Unet===== 
    from model.UNet_with_dino import get_unet_qformer   
    model = get_unet_qformer(
        n_channels=3,
        n_classes=2,
        backbone_type=args.vit_name,   # vits16 / vitb16 / vitl16 / vit7b16
        freeze_backbone=args.freeze_backbone,     # 建议冻结以保留域稳健性
        q_num_queries=128,         # 每层 query 数，16~32 足够
        q_nhead=8,
        q_depth=2,
        guidance_layers=(1,2,3,4),
        dropout=0.1,
        use_lora=True,         # 启用 LoRA
    )

    from utils.dataset_pannuke import build_pannuke_loaders

    loaders = build_pannuke_loaders(
        prepared_root="/root/autodl-fs/Pannuke",
        fold_splits={"train": ["fold1"], "val": ["fold2"], "test": ["fold3"]},
        img_size=256,
        batch_size=args.batch_size,
        num_workers=4,
        seed=42,
        normalize=True,
    )
    train_loader = loaders["train"]
    val_loader   = loaders.get("val", None)
    test_loader  = loaders.get("test", None)
    
    model = model.to(device)
    # print(model)
    print_trainable_parameters(model)

    # ========================= 训练配置 =========================
    os.makedirs(args.save_path, exist_ok=True)
    device = torch.device(args.device)
    optimizer = optim.Adam(model.parameters(), lr=args.base_lr, weight_decay=1e-5)

    # 线性 warmup 到 base_lr；若不需要可 --warmup False
    if args.warmup:
        def lr_lambda(epoch):
            if epoch < args.warmup_period:
                return float(epoch + 1) / float(max(1, args.warmup_period))
            return 1.0
        scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    else:
        scheduler = None

    scaler = torch.cuda.amp.GradScaler(enabled=(args.device.startswith("cuda")))
    max_norm = 1.0   # 梯度裁剪

    sample_x, sample_y, _ = next(iter(train_loader))
    sample_x = sample_x.to(device)
    with torch.no_grad():
        sample_logits = model(sample_x)
    out_channels = sample_logits.shape[1] if sample_logits.dim() == 4 else 1
    if out_channels not in (1,2):
        raise ValueError(f"模型输出通道数为 {out_channels}，不符合期望（应为1或2）。建议将 model 的 n_classes 设为 2（fg+boundary）。")
    if out_channels == 1:
        print("[警告] 检测到 model 输出通道=1，将仅训练前景通道（fg）。建议把模型改成 n_classes=2 以获得更好的实例分离。")

    # ========================= 训练主循环 =========================
    best_key = "fg_dice"   # 以前景 Dice 作为选择最优模型的指标
    best_metric = -1.0
    best_ckpt = os.path.join(args.save_path, f"{args.modelname}_best.pth")

    print("\n==== Start Training ====")
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss = train_one_epoch(epoch, model, train_loader, optimizer, scheduler, scaler, max_norm)
        print(f"[Epoch {epoch:03d}] train_loss={tr_loss:.4f}")
        val_metrics = evaluate("val", val_loader, model)
        lr_now = optimizer.param_groups[0]["lr"]

        if out_channels == 1:
            log_str = (f"[Epoch {epoch:03d}] lr={lr_now:.6f} | train_loss={tr_loss:.4f} "
                       f"| val_loss={val_metrics['loss']:.4f} | val_fg_dice={val_metrics['fg_dice']:.4f} "
                       f"| val_bPQ={val_metrics['bPQ']:.4f} | val_mPQ={val_metrics['mPQ']:.4f} "
                       f"| time={time.time()-t0:.1f}s")
            score = val_metrics["fg_dice"]
        else:
            log_str = (f"[Epoch {epoch:03d}] lr={lr_now:.6f} | train_loss={tr_loss:.4f} "
                       f"| val_loss={val_metrics['loss']:.4f} | val_fg_dice={val_metrics['fg_dice']:.4f} "
                       f"| val_bd_dice={val_metrics['bd_dice']:.4f} "
                       f"| val_bPQ={val_metrics['bPQ']:.4f} | val_mPQ={val_metrics['mPQ']:.4f} "
                       f"| time={time.time()-t0:.1f}s")
            score = val_metrics["fg_dice"]


        print(log_str)

        # 保存最优
        if score > best_metric:
            best_metric = score
            torch.save({"epoch": epoch,
                        "state_dict": model.state_dict(),
                        "best_metric": best_metric,
                        "out_channels": out_channels},
                       best_ckpt)
            if args.keep_log:
                with open(os.path.join(args.save_path, "best_log.txt"), "w", encoding="utf-8") as f:
                    f.write(log_str + "\n")

    print(f"\n==== Training done. Best {best_key}={best_metric:.4f}. Saved: {best_ckpt}")

    # ========================= 测试集评估 =========================
    if test_loader is not None:
        # 加载最优
        ckpt = torch.load(best_ckpt, map_location=device)
        model.load_state_dict(ckpt["state_dict"])
        test_metrics = evaluate("test", test_loader)
        test_metrics = evaluate("test", test_loader)
        if out_channels == 1:
            print(f"[Test] loss={test_metrics['loss']:.4f} | fg_dice={test_metrics['fg_dice']:.4f} "
                  f"| bPQ={test_metrics['bPQ']:.4f} | mPQ={test_metrics['mPQ']:.4f}")
        else:
            print(f"[Test] loss={test_metrics['loss']:.4f} | fg_dice={test_metrics['fg_dice']:.4f} "
                  f"| bd_dice={test_metrics['bd_dice']:.4f} | bPQ={test_metrics['bPQ']:.4f} | mPQ={test_metrics['mPQ']:.4f}")


        # 可选：保存一份测试日志
        if args.keep_log:
            with open(os.path.join(args.save_path, "test_log.txt"), "w", encoding="utf-8") as f:
                f.write(str(test_metrics) + "\n")

    

if __name__ == '__main__':
    main()