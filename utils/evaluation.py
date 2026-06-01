from torch.autograd import Variable
from torch.utils.data import DataLoader
import os
import numpy as np
import torch
import torch.nn.functional as F
import utils.metrics as metrics
from hausdorff import hausdorff_distance
from scipy.spatial.distance import directed_hausdorff
import time
import pandas as pd

def compute_hd95(pred_mask, gt_mask):
    """
    计算 HD95 (95th percentile Hausdorff Distance)
    """
    # 转换为二值掩码
    pred_binary = (pred_mask > 0).astype(np.uint8)
    gt_binary = (gt_mask > 0).astype(np.uint8)
    
    # 检查是否有空掩码
    if np.sum(pred_binary) == 0 and np.sum(gt_binary) == 0:
        return 0.0  # 两个都为空，距离为0
    if np.sum(pred_binary) == 0 or np.sum(gt_binary) == 0:
        return float('inf')  # 一个为空一个不为空，距离为无穷大
    
    # 获取边界点
    pred_points = np.argwhere(pred_binary)
    gt_points = np.argwhere(gt_binary)
    
    # 计算所有点对之间的距离
    distances_pred_to_gt = []
    distances_gt_to_pred = []
    
    for pred_point in pred_points:
        min_dist = np.min(np.sqrt(np.sum((gt_points - pred_point) ** 2, axis=1)))
        distances_pred_to_gt.append(min_dist)
    
    for gt_point in gt_points:
        min_dist = np.min(np.sqrt(np.sum((pred_points - gt_point) ** 2, axis=1)))
        distances_gt_to_pred.append(min_dist)
    
    # 合并所有距离并计算95th percentile
    all_distances = distances_pred_to_gt + distances_gt_to_pred
    hd95 = np.percentile(all_distances, 95)
    
    return hd95

def hd95_edt(seg_bool: np.ndarray, gt_bool: np.ndarray, spacing=None) -> float:
    """
    使用表面距离 + 欧氏距离变换（EDT）快速计算 HD95（二维）。
    seg_bool / gt_bool: 二值布尔掩码 (H, W)
    spacing: (sy, sx) 或 None（像素为单位 1）
    """
    from scipy.ndimage import binary_erosion, distance_transform_edt

    # 空掩码边界处理
    if not seg_bool.any() and not gt_bool.any():
        return 0.0
    if not seg_bool.any() or not gt_bool.any():
        H, W = seg_bool.shape
        if spacing is None:
            return float(np.hypot(H - 1, W - 1))
        sy, sx = spacing if isinstance(spacing, (list, tuple)) else (spacing, spacing)
        return float(np.sqrt(((H - 1) * sy) ** 2 + ((W - 1) * sx) ** 2))

    # 计算表面（边界）点
    footprint = np.ones((3, 3), dtype=bool)
    seg_er = binary_erosion(seg_bool, structure=footprint, border_value=0)
    gt_er = binary_erosion(gt_bool, structure=footprint, border_value=0)
    seg_surf = seg_bool ^ seg_er
    gt_surf = gt_bool ^ gt_er
    if not seg_surf.any():
        seg_surf = seg_bool
    if not gt_surf.any():
        gt_surf = gt_bool

    # 到“对方表面”的距离变换（对方表面为0，其它为1）
    dt_gt = distance_transform_edt(~gt_surf, sampling=spacing)
    dt_seg = distance_transform_edt(~seg_surf, sampling=spacing)

    d1 = dt_gt[seg_surf]
    d2 = dt_seg[gt_surf]
    if d1.size == 0 and d2.size == 0:
        return 0.0
    all_d = np.concatenate([d1, d2]) if (d1.size and d2.size) else (d1 if d1.size else d2)
    return float(np.percentile(all_d, 95))

def eval_mask_slice(val_loader, model, criterion, mode, args):
    model.eval()
    val_losses, mean_dice = 0, 0
    dices = []
    hds = []
    ious, accs, ses, sps = [], [], [], []
    eval_number = 0
    sum_time = 0
    pred_all = []
    for batch_idx, (datapack) in enumerate(val_loader):
        imgs = datapack['image'].to(dtype = torch.float32, device=args.device)
        masks = datapack['mask'].to(dtype = torch.float32, device=args.device)

        with torch.no_grad():
            start_time = time.time()
            pred = model(imgs)
            sum_time =  sum_time + (time.time()-start_time)
            pred_all.append(pred)

        val_loss = criterion(pred, masks)
        val_losses += val_loss.item()

        gt = masks.detach().cpu().numpy()
        gt = gt[:, 0, :, :]
        predict = torch.sigmoid(pred)
        predict = predict.detach().cpu().numpy()  # (b, c, h, w)
        seg = predict[:, 0, :, :] > 0.5  # (b, h, w)
        b, h, w = seg.shape
        for j in range(0, b):
            pred_i = np.zeros((1, h, w))
            pred_i[seg[j:j+1, :, :] == 1] = 255
            gt_i = np.zeros((1, h, w))
            gt_i[gt[j:j+1, :, :] == 1] = 255
            dice_i = metrics.dice_coefficient(pred_i, gt_i)
            dices.append(dice_i)
            iou, acc, se, sp = metrics.sespiou_coefficient2(pred_i, gt_i, all=False)
            ious.append(iou)
            accs.append(acc)
            ses.append(se)
            sps.append(sp)

            # 使用 EDT 快速计算 HD95（显著加速）
            try:
                seg_bool = seg[j].astype(bool)
                gt_bool = (gt[j] > 0.5).astype(bool)
                hd95_val = hd95_edt(seg_bool, gt_bool, spacing=None)
                hds.append(hd95_val)
            except Exception as e:
                print(f"HD95 calculation failed: {e}")
                hds.append(0.0)

            del pred_i, gt_i
        eval_number = eval_number + b

    mean_dice = np.mean(dices)
    std_dice = np.std(dices)
    mean_hds = np.mean(hds)
    std_hds = np.std(hds)
    mean_iou, mean_acc, mean_se, mean_sp = np.mean(ious), np.mean(accs), np.mean(ses), np.mean(sps)
    std_iou, std_acc, std_se, std_sp = np.std(ious), np.std(accs), np.std(ses), np.std(sps)

    val_losses = val_losses / (batch_idx + 1)

    print("test speed", eval_number/sum_time)
    if mode == "train":
        del pred_all
        return dices, mean_dice, std_dice, mean_iou, std_iou, mean_hds, std_hds, val_losses
    elif mode == "test":
        del pred_all
        return mean_dice, mean_hds, mean_iou, mean_acc, mean_se, mean_sp, std_dice, std_hds, std_iou, std_acc, std_se, std_sp

def eval_mask_slice_compare_dino(val_loader, model, mode, save_dir):
    model.eval()
    mean_dice = 0, 0
    dices = []
    hds = []
    ious, accs, ses, sps = [], [], [], []
    eval_number = 0
    sum_time = 0
    pred_all = []
    imgs_all = []  # 保存原始图像
    masks_all = []  # 保存真实标注
    
    for batch_idx, (datapack) in enumerate(val_loader):
        imgs = datapack['image'].to(dtype = torch.float32, device='cuda')
        masks = datapack['mask'].to(dtype = torch.float32, device='cuda')
        
        # 保存原始图像和标注用于可视化
        imgs_all.append(imgs.detach().cpu())
        masks_all.append(masks.detach().cpu())

        with torch.no_grad():
            start_time = time.time()
            pred = model(imgs)
            sum_time =  sum_time + (time.time()-start_time)
            pred_all.append(pred)

        # val_loss = criterion(pred, masks)
        # val_losses += val_loss.item()

        gt = masks.detach().cpu().numpy()
        gt = gt[:, 0, :, :]
        predict = torch.sigmoid(pred)
        predict = predict.detach().cpu().numpy()  # (b, c, h, w)
        seg = predict[:, 0, :, :] > 0.5  # (b, h, w)
        b, h, w = seg.shape
        for j in range(0, b):
            pred_i = np.zeros((1, h, w))
            pred_i[seg[j:j+1, :, :] == 1] = 255
            gt_i = np.zeros((1, h, w))
            gt_i[gt[j:j+1, :, :] == 1] = 255
            dice_i = metrics.dice_coefficient(pred_i, gt_i)
            #print("name:", name[j], "coord:", coords_torch[j], "dice:", dice_i)
            dices.append(dice_i)
            iou, acc, se, sp = metrics.sespiou_coefficient2(pred_i, gt_i, all=False)
            ious.append(iou)
            accs.append(acc)
            ses.append(se)
            sps.append(sp)
            
            # 使用 EDT 快速计算 HD95（替换原先基于点对距离/hausdorff的实现）
            try:
                seg_bool = seg[j].astype(bool)
                gt_bool = (gt[j] > 0.5).astype(bool)
                hd95_val = hd95_edt(seg_bool, gt_bool, spacing=None)
                hds.append(hd95_val)
            except Exception as e:
                print(f"HD95 calculation failed: {e}")
                hds.append(0.0)
            
            del pred_i, gt_i
        eval_number = eval_number + b

    mean_dice = np.mean(dices)
    std_dice = np.std(dices)
    mean_hds = np.mean(hds)
    std_hds = np.std(hds)
    mean_iou, mean_acc, mean_se, mean_sp = np.mean(ious), np.mean(accs), np.mean(ses), np.mean(sps)
    std_iou, std_acc, std_se, std_sp = np.std(ious), np.std(accs), np.std(ses), np.std(sps)

    # import matplotlib.pyplot as plt

    # os.makedirs(save_dir, exist_ok=True)
    
    # # 修改可视化部分：显示原图、预测结果和真实标注
    # for batch_idx, (pred_batch, img_batch, mask_batch) in enumerate(zip(pred_all, imgs_all, masks_all)):
    #     # 将预测结果转换为numpy数组
    #     pred_batch = torch.sigmoid(pred_batch).detach().cpu().numpy()
    #     img_batch = img_batch.numpy()
    #     mask_batch = mask_batch.numpy()
        
    #     # 遍历batch中的每个样本
    #     for i in range(pred_batch.shape[0]):
    #         plt.figure(figsize=(15, 5))
            
    #         # 原始图像
    #         plt.subplot(131)
    #         if img_batch.shape[1] == 3:  # RGB图像
    #             plt.imshow(np.transpose(img_batch[i], (1, 2, 0)))
    #         else:  # 灰度图像
    #             plt.imshow(img_batch[i, 0], cmap='gray')
    #         plt.title('Original Image')
    #         plt.axis('off')
            
    #         # 预测结果
    #         plt.subplot(132)
    #         plt.imshow(pred_batch[i, 0] > 0.5, cmap='gray')
    #         plt.title('Prediction Result')
    #         plt.axis('off')
            
    #         # 真实标注
    #         plt.subplot(133)
    #         plt.imshow(mask_batch[i, 0], cmap='gray')
    #         plt.title('Ground Truth')
    #         plt.axis('off')
            
    #         plt.tight_layout()
    #         plt.savefig(os.path.join(save_dir, f'batch_{batch_idx}_sample_{i}.png'), dpi=150, bbox_inches='tight')
    #         plt.close()

    print("test speed", eval_number/sum_time)
    if mode == "train":
        del pred_all, imgs_all, masks_all
        return dices, mean_dice, mean_hds, val_losses
    elif mode == "test":
        del pred_all, imgs_all, masks_all
        return mean_dice, mean_hds, mean_iou, mean_acc, mean_se, mean_sp, std_dice, std_hds, std_iou, std_acc, std_se, std_sp

def eval_mask_slice_compare(val_loader, model, criterion, mode, args):
    model.eval()
    val_losses, mean_dice = 0, 0
    dices = []
    hds = []
    ious, accs, ses, sps = [], [], [], []
    eval_number = 0
    sum_time = 0
    pred_all = []
    for batch_idx, (datapack) in enumerate(val_loader):
        imgs = datapack['image'].to(dtype = torch.float32, device=args.device)
        masks = datapack['mask'].to(dtype = torch.float32, device=args.device)

        with torch.no_grad():
            start_time = time.time()
            pred = model(imgs)
            sum_time =  sum_time + (time.time()-start_time)
            pred_all.append(pred)

        val_loss = criterion(pred, masks)
        val_losses += val_loss.item()

        gt = masks.detach().cpu().numpy()
        gt = gt[:, 0, :, :]
        predict = torch.sigmoid(pred)
        predict = predict.detach().cpu().numpy()  # (b, c, h, w)
        seg = predict[:, 0, :, :] > 0.5  # (b, h, w)
        b, h, w = seg.shape
        for j in range(0, b):
            pred_i = np.zeros((1, h, w))
            pred_i[seg[j:j+1, :, :] == 1] = 255
            gt_i = np.zeros((1, h, w))
            gt_i[gt[j:j+1, :, :] == 1] = 255
            dice_i = metrics.dice_coefficient(pred_i, gt_i)
            #print("name:", name[j], "coord:", coords_torch[j], "dice:", dice_i)
            dices.append(dice_i)
            iou, acc, se, sp = metrics.sespiou_coefficient2(pred_i, gt_i, all=False)
            ious.append(iou)
            accs.append(acc)
            ses.append(se)
            sps.append(sp)
            hds.append(hausdorff_distance(pred_i[0, :, :], gt_i[0, :, :], distance="manhattan"))
            del pred_i, gt_i
        eval_number = eval_number + b

    mean_dice = np.mean(dices)
    std_dice = np.std(dices)
    mean_hds = np.mean(hds)
    std_hds = np.std(hds)
    mean_iou, mean_acc, mean_se, mean_sp = np.mean(ious), np.mean(accs), np.mean(ses), np.mean(sps)
    std_iou, std_acc, std_se, std_sp = np.std(ious), np.std(accs), np.std(ses), np.std(sps)

    val_losses = val_losses / (batch_idx + 1)

    print("test speed", eval_number/sum_time)
    if mode == "train":
        del pred_all
        return dices, mean_dice, mean_hds, val_losses
    elif mode == "test":
        del pred_all
        return mean_dice, mean_hds, mean_iou, mean_acc, mean_se, mean_sp, std_dice, std_hds, std_iou, std_acc, std_se, std_sp
    

def eval_mask_sam(val_loader, model, criterion, mode, args):
    model.eval()
    val_losses, mean_dice = 0, 0
    dices = []
    hds = []
    ious, accs, ses, sps = [], [], [], []
    eval_number = 0
    sum_time = 0
    pred_all = []
    for batch_idx, (datapack) in enumerate(val_loader):
        imgs = datapack['image'].to(dtype = torch.float32, device=args.device)
        masks = datapack['mask'].to(dtype = torch.float32, device=args.device)
        bbox = datapack['bbox'].to(dtype=torch.float32, device=args.device)
        points_prompts = datapack['points_prompts'].to(dtype=torch.float32, device=args.device)
        points_labels = datapack['points_labels'].to(dtype=torch.float32, device=args.device)

        with torch.no_grad():
            start_time = time.time()
            pred = model(imgs, None, bbox, points_prompts, points_labels)
            sum_time =  sum_time + (time.time()-start_time)
            pred_all.append(pred)

        val_loss = criterion(pred, masks)
        val_losses += val_loss.item()

        gt = masks.detach().cpu().numpy()
        gt = gt[:, 0, :, :]
        predict = torch.sigmoid(pred)
        predict = predict.detach().cpu().numpy()  # (b, c, h, w)
        seg = predict[:, 0, :, :] > 0.5  # (b, h, w)
        b, h, w = seg.shape
        for j in range(0, b):
            pred_i = np.zeros((1, h, w))
            pred_i[seg[j:j+1, :, :] == 1] = 255
            gt_i = np.zeros((1, h, w))
            gt_i[gt[j:j+1, :, :] == 1] = 255
            dice_i = metrics.dice_coefficient(pred_i, gt_i)
            #print("name:", name[j], "coord:", coords_torch[j], "dice:", dice_i)
            dices.append(dice_i)
            iou, acc, se, sp = metrics.sespiou_coefficient2(pred_i, gt_i, all=False)
            ious.append(iou)
            accs.append(acc)
            ses.append(se)
            sps.append(sp)
            hds.append(hausdorff_distance(pred_i[0, :, :], gt_i[0, :, :], distance="manhattan"))
            del pred_i, gt_i
        eval_number = eval_number + b

    mean_dice = np.mean(dices)
    std_dice = np.std(dices)
    mean_hds = np.mean(hds)
    std_hds = np.std(hds)
    mean_iou, mean_acc, mean_se, mean_sp = np.mean(ious), np.mean(accs), np.mean(ses), np.mean(sps)
    std_iou, std_acc, std_se, std_sp = np.std(ious), np.std(accs), np.std(ses), np.std(sps)

    val_losses = val_losses / (batch_idx + 1)

    print("test speed", eval_number/sum_time)
    if mode == "train":
        del pred_all
        return dices, mean_dice, mean_hds, val_losses
    elif mode == "test":
        del pred_all
        return mean_dice, mean_hds, mean_iou, mean_acc, mean_se, mean_sp, std_dice, std_hds, std_iou, std_acc, std_se, std_sp