# 系统相关
import os
import time
import random
import warnings
import argparse
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from utils.common import print_trainable_parameters
from utils.dataset import SegmentationDataset
from utils.loss_function import get_criterion
from utils.evaluation import eval_mask_slice
import torch.nn.functional as F

warnings.filterwarnings('ignore', category=UserWarning)

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

def adjust_conv(output, uncertainty, feat, num_class):
        uncertainty = (uncertainty<0.2) * uncertainty
        temp_pred = torch.argmax(output, dim=1, keepdim=True)  # D1x1xHxW
        weight_volume = []
        for c in range(num_class):
            uncertainty_temp = F.interpolate((temp_pred == c) * (1 - uncertainty), size=feat.size()[2:], mode="bilinear", align_corners=True)  # D1x1x(H/16)x(W/16)
            weight_volume_temp = F.normalize(torch.mean(uncertainty_temp * feat, dim=(0, 2, 3), keepdim=True), dim=1)  # 1x256x1x1
            weight_volume.append(weight_volume_temp)
        weight_volume = torch.cat(weight_volume, dim=0)
        return weight_volume

# 新增：基于当前2D训练流程的验证函数（兼容原eval_mask_slice的返回签名）
def validate_volume(model, val_loader, device, bceloss, edl_loss_fn, args):
    # 可选：HD95/ASD所需工具，若无SciPy自动降级
    try:
        from scipy.ndimage import distance_transform_edt, binary_erosion
        has_scipy = True
    except Exception:
        has_scipy = False

    def dice_coef(pred, gt, eps=1e-6):
        # pred/gt 都是{0,1}的二值numpy
        inter = np.logical_and(pred, gt).sum()
        denom = pred.sum() + gt.sum()
        return (2.0 * inter + eps) / (denom + eps)

    def iou_coef(pred, gt, eps=1e-6):
        inter = np.logical_and(pred, gt).sum()
        union = np.logical_or(pred, gt).sum()
        return (inter + eps) / (union + eps)

    def surface_distances(pred, gt):
        # 使用对称表面距离
        # pred/gt: {0,1} numpy
        if pred.sum() == 0 and gt.sum() == 0:
            return np.array([0.0])
        if pred.sum() == 0 or gt.sum() == 0:
            # 一个空，定义为较差的距离
            return np.array([np.inf])

        pred = pred.astype(bool)
        gt = gt.astype(bool)

        selem = np.ones((3, 3), dtype=bool)
        pred_edge = np.logical_xor(pred, binary_erosion(pred, structure=selem, iterations=1, border_value=0))
        gt_edge = np.logical_xor(gt, binary_erosion(gt, structure=selem, iterations=1, border_value=0))

        dt_pred = distance_transform_edt(~pred_edge)
        dt_gt = distance_transform_edt(~gt_edge)

        dist_gt_to_pred = dt_pred[gt_edge]
        dist_pred_to_gt = dt_gt[pred_edge]
        return np.hstack([dist_gt_to_pred, dist_pred_to_gt])

    def hd95_asd(pred, gt):
        if not has_scipy:
            return np.nan, np.nan
        dists = surface_distances(pred, gt)
        if not np.isfinite(dists).any():
            return np.nan, np.nan
        hd95 = np.percentile(dists, 95)
        asd = np.mean(dists)
        return hd95, asd

    was_training = model.training
    model.eval()

    running_loss = 0.0
    dices, ious, hds, asds = [], [], [], []

    with torch.no_grad():
        for batch_idx, datapack in enumerate(val_loader):
            imgs = datapack['image'].to(dtype=torch.float32, device=device)
            target_map = datapack['mask'].to(dtype=torch.float32, device=device)
            B, C, H, W = imgs.shape

            # forward（与训练一致）
            output, feat = model(imgs)  # Bx1xhxw, Bx256xh/16xw/16
            num_class = 1
            logits = output
            prob1 = torch.sigmoid(logits)

            # 仅用于 EDL 损失
            evidence = torch.exp(torch.tanh(logits) * num_class)
            alpha = evidence + 1
            S = torch.sum(alpha, dim=1, keepdim=True)
            uncertainty = num_class / S

            feat = F.normalize(feat, dim=1)
            weight_volume = adjust_conv(prob1, uncertainty, feat, num_class)
            output2 = F.conv2d(feat, weight_volume, stride=1, padding=0)
            output2 = F.interpolate(output2, size=prob1.size()[2:], mode="bilinear", align_corners=True)
            prob2 = torch.sigmoid(output2)

            upsample = torch.nn.Upsample(size=(H, W), mode='bilinear', align_corners=True)
            prob1 = upsample(prob1)
            prob2 = upsample(prob2)
            evidence = upsample(evidence)

            # 验证损失（与训练相同的组成）
            bce_loss = bceloss(output, target_map) + bceloss(output2, target_map)
            evidence_ce = edl_loss_fn(evidence, target_map, args.epochs, num_class, 50)
            # 新增：Dice 验证损失
            dice_loss = soft_dice_loss(output, target_map) + soft_dice_loss(output2, target_map)

            loss = bce_loss + evidence_ce + args.dice_weight * dice_loss
            running_loss += loss.item()

            # 预测融合：两路平均
            prob = 0.5 * (prob1 + prob2)
            prob_np = prob.detach().cpu().numpy()
            gt_np = target_map.detach().cpu().numpy()

            # 逐样本计算指标
            for i in range(B):
                p = (prob_np[i, 0] >= 0.5).astype(np.uint8)
                g = (gt_np[i, 0] >= 0.5).astype(np.uint8)
                dices.append(dice_coef(p, g))
                ious.append(iou_coef(p, g))
                hd, ad = hd95_asd(p, g)
                hds.append(hd)
                asds.append(ad)

    n_batches = max(1, len(val_loader))
    val_loss = running_loss / n_batches

    dices_np = np.array(dices, dtype=float) if len(dices) else np.array([0.0])
    ious_np = np.array(ious, dtype=float) if len(ious) else np.array([0.0])
    hds_np = np.array(hds, dtype=float) if len(hds) else np.array([np.nan])
    asds_np = np.array(asds, dtype=float) if len(asds) else np.array([np.nan])

    mean_dice, std_dice = float(np.nanmean(dices_np)), float(np.nanstd(dices_np))
    mean_iou, std_iou = float(np.nanmean(ious_np)), float(np.nanstd(ious_np))
    mean_hds, std_hds = float(np.nanmean(hds_np)), float(np.nanstd(hds_np))
    mean_asd = float(np.nanmean(asds_np))  # 若需要可返回

    # 与原eval_mask_slice返回签名对齐（第一个占位）
    return None, mean_dice, std_dice, mean_iou, std_iou, mean_hds, std_hds, val_loss

def soft_dice_loss(pred_prob, target, smooth: float = 1e-6):
    """
    二分类 Soft Dice Loss，pred_prob/target 形状: (N,1,H,W)，pred_prob为概率[0,1]
    """
    N = pred_prob.size(0)
    pred_flat = pred_prob.view(N, -1)
    target_flat = target.view(N, -1)
    intersection = (pred_flat * target_flat).sum(dim=1)
    denom = pred_flat.sum(dim=1) + target_flat.sum(dim=1)
    dice = (2.0 * intersection + smooth) / (denom + smooth)
    return 1.0 - dice.mean()

def main():
    #  ============================================================================= parameters setting ====================================================================================
    parser = argparse.ArgumentParser(description='Networks')
    parser.add_argument('--modelname', default='UniAda', type=str, help='type of model')
    parser.add_argument('--epochs', type=int, default=100, help='epochs')
    parser.add_argument('--vit_name', type=str, default='UniAda', help='select the vit model for the image encoder of dinov3')
    parser.add_argument('--dino_ckpt', type=str, default='', help='Pretrained checkpoint of DINOv3')
    parser.add_argument('--batch_size', type=int, default=32, help='batch_size per gpu')
    parser.add_argument('--n_gpu', type=int, default=1, help='total gpu')
    parser.add_argument('--base_lr', type=float, default=0.001, help='segmentation network learning rate')
    parser.add_argument('--warmup', type=bool, default=True, help='If activated, warp up the learning from a lower lr to the base_lr') 
    parser.add_argument('--warmup_period', type=int, default=25, help='Warp up iterations, only valid whrn warmup is activated')
    parser.add_argument('--keep_log', type=bool, default=True, help='keep the loss&lr&dice during training or not')
    parser.add_argument('--device', type=str, default='cuda', help='device for training')
    parser.add_argument('--freeze_backbone', type=bool, default=True, help='freeze or no')
    parser.add_argument('--save_path', type=str, default='/root/autodl-tmp/Path_dinov3/work_dir', help='save root path')
    parser.add_argument('--task', type=str, default='cross_n_to_1', help='local, cross_n_to_1 or cross_1_to_n')
    parser.add_argument('--train_data', type=str, default='TNBC', help='CoNSeP, CryoNuSeg, MoNuSeg2018, TNBC')
    parser.add_argument('--val_data', type=str, default='TNBC', help='if task is cross_n_to_1')
    parser.add_argument('--dice_weight', type=float, default=0.5, help='weight for soft dice loss in total loss')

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

    # ====UniAda====
    from compare_model.uniada.deeplabv3 import DeepLab    
    model = DeepLab(num_classes=1).cuda()
    
    model = model.to(device)
    print_trainable_parameters(model)

    if args.n_gpu > 1:
        model = torch.nn.DataParallel(model)
        args.batch_size = args.batch_size * args.n_gpu
    
    ALL_DATA_DIR = ['CoNSeP', 'CryoNuSeg', 'MoNuSeg2018', 'TNBC']

    if args.task == 'local':
        dataset_train = SegmentationDataset(data_dir=[args.train_data], mode='train')
        dataset_val = SegmentationDataset(data_dir=[args.train_data], mode='test')
    elif args.task == 'cross_n_to_1':
        train_data = [d for d in ALL_DATA_DIR if d != args.val_data]
        dataset_train = SegmentationDataset(data_dir=train_data, mode='train')
        dataset_val = SegmentationDataset(data_dir=[args.val_data], mode='test')
    elif args.task == 'cross_1_to_n':
        val_data = [d for d in ALL_DATA_DIR if d != args.train_data]
        dataset_train = SegmentationDataset(data_dir=[args.train_data], mode='train')
        val_dict = {}
        total_val_samples = 0
        for d in val_data:
            dataset_val = SegmentationDataset(data_dir=[d], mode='test')
            val_loader = DataLoader(dataset_val, batch_size=args.batch_size, shuffle=True, num_workers=8, pin_memory=True)
            val_dict[d] = {'loader': val_loader, 'dataset': dataset_val}
            total_val_samples += len(dataset_val)
    else:
        raise ValueError(f'args.task: {args.task} is not supported')
    
    # 添加数据集分配信息打印
    print("=" * 60)
    print(f"任务模式: {args.task}")
    if args.task == 'local':
        if args.train_data != 'CryoNuSeg':
            print(f"训练数据集: {args.train_data}")
            print(f"验证数据集: {args.train_data} (测试集)")
    elif args.task == 'cross_n_to_1':
        print(f"训练数据集: {train_data}")
        print(f"验证数据集: {args.val_data}")
    elif args.task == 'cross_1_to_n':
        print(f"训练数据集: {args.train_data}")
        print(f"验证数据集: {val_data}")
    
    print(f"训练集样本数: {len(dataset_train)}")
    if args.task == 'cross_1_to_n':
        print(f"验证集总样本数: {total_val_samples}")
        for d in val_data:
            print(f"  - {d}: {len(val_dict[d]['dataset'])} 样本")
    else:
        print(f"验证集样本数: {len(dataset_val)}")
    print("=" * 60)
    
    train_loader = DataLoader(dataset_train, batch_size=args.batch_size, shuffle=True, num_workers=8, pin_memory=True)
    
    # 只在非cross_1_to_n任务中创建单一val_loader
    if args.task != 'cross_1_to_n':
        val_loader = DataLoader(dataset_val, batch_size=args.batch_size, shuffle=True, num_workers=8, pin_memory=True)

    if args.warmup:
        b_lr = args.base_lr / args.warmup_period
        optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=b_lr, betas=(0.9, 0.999), weight_decay=0.1)
    else:
        b_lr = args.base_lr
        optimizer = optim.Adam(model.parameters(), lr=args.base_lr, betas=(0.9, 0.999), eps=1e-08, weight_decay=0, amsgrad=False)
    
    from compare_model.uniada.e_losses import edl_digamma_loss
    bceloss = torch.nn.BCELoss()
    celoss = torch.nn.CrossEntropyLoss()
    mseloss = torch.nn.MSELoss()
    softmax = torch.nn.Softmax(-1)

    #  ====================================== begin to train the model ============================================================
    iter_num = 0
    max_iterations = args.epochs * len(train_loader)
    best_dice, loss_log, dice_log = 0.5, np.zeros(args.epochs+1), np.zeros(args.epochs+1)
    for epoch in range(args.epochs):
        #  --------------------------------------------------------- training ---------------------------------------------------------
        model.train()
        train_losses = 0
        for batch_idx, (datapack) in enumerate(train_loader):
            imgs = datapack['image'].to(dtype = torch.float32, device=args.device)
            target_map = datapack['mask'].to(dtype = torch.float32, device=args.device)
            
            B, C, H, W = imgs.shape
            # -------------------------------------------------------- forward --------------------------------------------------------
            output, feat = model(imgs)       
            
            num_class = 1
            logits = output
            prob1 = torch.sigmoid(logits)

            # 仅用于 EDL 损失：从 logits 构造 evidence 与不确定性
            evidence = torch.exp(torch.tanh(logits) * num_class)
            alpha = evidence + 1
            S = torch.sum(alpha, dim=1, keepdim=True)
            uncertainty = num_class / S
            
            feat = F.normalize(feat, dim=1)                          # D1x256x(H/16)x(W/16)
            weight_volume = adjust_conv(prob1, uncertainty, feat, num_class)

            # 修复：不要传 bias=False，改为不传（默认 None）
            output2 = F.conv2d(feat, weight_volume, stride=1, padding=0)           # D1x1x(H/16)x(W/16)
            output2 = F.interpolate(output2, size=prob1.size()[2:], mode="bilinear", align_corners=True)      # D1x1xHxW
            prob2 = torch.sigmoid(output2)

            # up-sampling
            upsample = torch.nn.Upsample(size=(H, W), mode='bilinear', align_corners=True)
            prob1 = upsample(prob1)
            prob2 = upsample(prob2)
            evidence = upsample(evidence)

            # 使用基于 logits 的概率做 BCE
            bce_loss = bceloss(prob1, target_map) + bceloss(prob2, target_map)
            evidence_ce = edl_digamma_loss(evidence, target_map, args.epochs, num_class, 50)

            # 新增：Dice 损失（对两路输出各计算一次，再相加）
            dice_loss = soft_dice_loss(output, target_map) + soft_dice_loss(output2, target_map)

            loss_seg = bce_loss + evidence_ce + args.dice_weight * dice_loss
            loss = loss_seg
            # -------------------------------------------------------- backward -------------------------------------------------------
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses += loss.item()
            # print(train_loss)
            # ------------------------------------------- adjust the learning rate when needed-----------------------------------------
            if args.warmup and iter_num < args.warmup_period:
                lr_ = args.base_lr * ((iter_num + 1) / args.warmup_period)
                for param_group in optimizer.param_groups:
                    param_group['lr'] = lr_
            else:
                if args.warmup:
                    shift_iter = iter_num - args.warmup_period
                    assert shift_iter >= 0, f'Shift iter is {shift_iter}, smaller than zero'
                    lr_ = args.base_lr * (1.0 - shift_iter / max_iterations) ** 0.9  # learning rate adjustment depends on the max iterations
                    for param_group in optimizer.param_groups:
                        param_group['lr'] = lr_
            iter_num = iter_num + 1

        #  -------------------------------------------------- log the train progress --------------------------------------------------
        print('epoch [{}/{}], train loss:{:.4f}'.format(epoch, args.epochs, train_losses / (batch_idx + 1)))
        #  --------------------------------------------------------- evaluation ----------------------------------------------------------
        if (epoch + 1) % 5 == 0:
            model.eval()
            
            if args.task == 'cross_1_to_n':
                all_dices = []
                all_ious = []
                all_hds = []
                all_losses = []
                print(f'\n=== Epoch [{epoch+1}/{args.epochs}] 各数据集评估结果 ===')
                for dataset_name, val_info in val_dict.items():
                    val_loader = val_info['loader']
                    _, mean_dice, std_dice, mean_iou, std_iou, mean_hds, std_hds, val_losses = validate_volume(
                        model, val_loader, device, bceloss, edl_digamma_loss, args
                    )
                    print(f'数据集 {dataset_name}:')
                    print(f'  - val loss: {val_losses:.4f}')
                    print(f'  - val dice: {mean_dice:.4f}(±{std_dice:.4f})')
                    print(f'  - val iou:  {mean_iou:.4f}(±{std_iou:.4f})')
                    print(f'  - val hds:  {mean_hds:.4f}(±{std_hds:.4f})')
                    all_dices.append(mean_dice)
                    all_ious.append(mean_iou)
                    all_hds.append(mean_hds)
                    all_losses.append(val_losses)
                overall_mean_dice = sum(all_dices) / len(all_dices)
                overall_mean_iou = sum(all_ious) / len(all_ious)
                overall_mean_hds = sum(all_hds) / len(all_hds)
                overall_mean_loss = sum(all_losses) / len(all_losses)
                print(f'\n=== 总体平均结果 ===')
                print('epoch [{}/{}], overall val loss:{:.4f}'.format(epoch+1, args.epochs, overall_mean_loss))
                print('epoch [{}/{}], overall val dice:{:.4f}'.format(epoch+1, args.epochs, overall_mean_dice))
                print('epoch [{}/{}], overall val iou:{:.4f}'.format(epoch+1, args.epochs, overall_mean_iou))
                print('epoch [{}/{}], overall val hds:{:.4f}'.format(epoch+1, args.epochs, overall_mean_hds))
                print('=' * 50)
                mean_dice = overall_mean_dice
            else:
                _, mean_dice, std_dice, mean_iou, std_iou, mean_hds, std_hds, val_losses = validate_volume(
                    model, val_loader, device, bceloss, edl_digamma_loss, args
                )
                print('epoch [{}/{}], val loss:{:.4f}'.format(epoch+1, args.epochs, val_losses))
                print('epoch [{}/{}], val dice:{:.4f}({:.4f})'.format(epoch+1, args.epochs, mean_dice, std_dice))
                print('epoch [{}/{}], val iou:{:.4f}({:.4f})'.format(epoch+1, args.epochs, mean_iou, std_iou))
                print('epoch [{}/{}], val hds:{:.4f}({:.4f})'.format(epoch+1, args.epochs, mean_hds, std_hds))

            if mean_dice > best_dice:
                best_dice = mean_dice
                timestr = time.strftime('%m%d%H%M')
                if not os.path.isdir(args.save_path):
                    os.makedirs(args.save_path)
                
                freeze_status = "frozen" if args.freeze_backbone else "unfrozen"
                task_dir = os.path.join(args.save_path, freeze_status, args.vit_name, args.task)
                if args.task == 'local':
                    dataset_dir = os.path.join(task_dir, args.train_data)
                elif args.task == 'cross_n_to_1':
                    dataset_dir = os.path.join(task_dir, f"val_{args.val_data}")
                elif args.task == 'cross_1_to_n':
                    dataset_dir = os.path.join(task_dir, f"train_{args.train_data}")
                
                if not os.path.isdir(dataset_dir):
                    os.makedirs(dataset_dir)
                
                # 构建完整的保存路径
                if args.vit_name=='vit7b16':
                    save_filename = "best_model"
                else:
                    save_filename = f"{args.modelname}_{timestr}_epoch{epoch+1}_dice{best_dice:.6f}"
                save_path = os.path.join(dataset_dir, save_filename)
                
                torch.save(model.state_dict(), save_path + ".pth", _use_new_zipfile_serialization=False)
                print(f"模型已保存至: {save_path}.pth")

if __name__ == '__main__':
    main()





