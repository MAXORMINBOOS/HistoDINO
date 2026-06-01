# 系统相关
import os
import time
import random
import warnings
import argparse
import csv
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from utils.common import print_trainable_parameters
from utils.dataset import SegmentationDataset
from utils.loss_function import get_criterion
from utils.evaluation import eval_mask_slice

warnings.filterwarnings('ignore', category=UserWarning)

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

def main():
    #  ============================================================================= parameters setting ====================================================================================
    parser = argparse.ArgumentParser(description='Networks')
    parser.add_argument('--modelname', default='Dino-AdaINGuided_cos-shard', type=str, help='type of model')
    parser.add_argument('--epochs', type=int, default=100, help='epochs')
    parser.add_argument('--vit_name', type=str, default='vitb16', help='select the vit model for the image encoder of dinov3')
    parser.add_argument('--dino_ckpt', type=str, default='', help='Pretrained checkpoint of DINOv3')
    parser.add_argument('--batch_size', type=int, default=16, help='batch_size per gpu')
    parser.add_argument('--n_gpu', type=int, default=1, help='total gpu')
    parser.add_argument('--base_lr', type=float, default=0.001, help='segmentation network learning rate')
    parser.add_argument('--warmup', type=bool, default=True, help='If activated, warp up the learning from a lower lr to the base_lr') 
    parser.add_argument('--warmup_period', type=int, default=25, help='Warp up iterations, only valid whrn warmup is activated')
    parser.add_argument('--keep_log', type=bool, default=True, help='keep the loss&lr&dice during training or not')
    parser.add_argument('--device', type=str, default='cuda', help='device for training')
    parser.add_argument('--freeze_backbone', type=bool, default=True, help='freeze or no')
    parser.add_argument('--save_path', type=str, default='/root/autodl-tmp/Path_dinov3/ablation', help='save root path')
    parser.add_argument('--task', type=str, default='local', help='local, cross_n_to_1 or cross_1_to_n')
    parser.add_argument('--train_data', type=str, default='TNBC', help='CoNSeP, CryoNuSeg, MoNuSeg2018, TNBC')
    parser.add_argument('--val_data', type=str, default='CryoNuSeg', help='if task is cross_n_to_1')

    args = parser.parse_args()

    metrics_dir = os.path.join(args.save_path, "metrics")
    os.makedirs(metrics_dir, exist_ok=True)
    metrics_csv = os.path.join(
        metrics_dir,
        "seg_alpha=0.1_metrics.csv"
    )
    with open(metrics_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch",
            "dataset",
            "val_loss",
            "mean_dice",
            "std_dice",
            "mean_iou",
            "std_iou",
            "mean_hd95",
            "std_hd95",
        ])

    def append_metrics_row(epoch_num, dataset_name, val_loss, mean_dice, std_dice, mean_iou, std_iou, mean_hd95, std_hd95):
        with open(metrics_csv, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch_num,
                dataset_name,
                val_loss,
                mean_dice,
                std_dice,
                mean_iou,
                std_iou,
                mean_hd95,
                std_hd95,
            ])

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
    torch.backends.cudnn.benchmark = False  # set random seed for convolution
    #  =========================================================================== model and data preparation ============================================================================
    
    DINOV3_INTERACTION_INDEXES = {
        "vits16": [2, 5, 8, 11],
        "vitb16": [2, 5, 8, 11],
        "vitl16": [4, 11, 17, 23],
        "vit7bl16": [9, 19, 29, 39],
    }

    DINOV3_MODEL_INFO = {
        "vits16": {"embed_dim": 384},
        "vitb16": {"embed_dim": 768},
        "vitl16": {"embed_dim": 1024},
        "vit7b16": {"embed_dim": 4096},
    }

    # ===baseline model U-net====
    # from model.unet1 import UNet
    # model = UNet(in_channels=3, out_channels=1)

    #=================================================DINOv3-base model===========================================

    # # ====SegDino====
    # from compare_model.segdino import DPT
    # model = DPT(
    #     nclass=1,
    #     backbone_type=args.vit_name,
    # )

    # # ====DinoUNet====
    # from compare_model.DinoUNet import create_dinov3_unet
    # model = create_dinov3_unet(
    #     num_classes=1,
    #     dinov3_model_name='dinov3_' + args.vit_name,
    # )
    # chkpt = torch.load(PRETRAINED_PATH[args.vit_name])
    # model.load_state_dict(chkpt, strict=False)

    # # ====Primus====
    # if args.vit_name == 'vits16':
    #     from dinov3.models.vision_transformer import vit_small
    #     encoder = vit_small(drop_path_rate=0.2, layerscale_init=1.0e-05)
    # elif args.vit_name == 'vitb16':
    #     from dinov3.models.vision_transformer import vit_base
    #     encoder = vit_base(drop_path_rate=0.2, layerscale_init=1.0e-05)
    # elif args.vit_name == 'vitl16':
    #     from dinov3.models.vision_transformer import vit_large
    #     encoder = vit_large(drop_path_rate=0.2, layerscale_init=1.0e-05)
    # elif args.vit_name == 'vit7b16':
    #     print('no vit7b16')
    
    # for param in encoder.parameters():
    #     param.requires_grad = False

    # from compare_model.primus import Primus, Primus_Multiscale

    # chkpt = torch.load(
    #     Pretrained_path[args.vit_name],
    #     map_location='cpu'
    # )

    # # Load with strict=False so it won’t crash on mismatches
    # missing, unexpected = encoder.load_state_dict(chkpt, strict=False)
    # print(f"Missing keys: {missing}")
    # print(f"Unexpected keys: {unexpected}")
    
    # model = Primus_Multiscale(
    #     embed_dim=DINOV3_MODEL_INFO[args.vit_name]['embed_dim'], 
    #     patch_embed_size=16, 
    #     num_classes=1, 
    #     dino_encoder=encoder,
    #     interaction_indices=DINOV3_INTERACTION_INDEXES[args.vit_name]
    # )

    #=================================================Domain Generlization===========================================
    # =====SPCN========
    # from compare_model.dataset_spcn import SegmentationDataset_SPCN
    # ALL_DATA_DIR = ['CoNSeP', 'CryoNuSeg', 'MoNuSeg2018', 'TNBC']
    # train_data = [d for d in ALL_DATA_DIR if d != args.val_data]
    # dataset_train = SegmentationDataset_SPCN(data_dir=train_data, mode='train', target_data=args.val_data)
    # dataset_val = SegmentationDataset(data_dir=[args.val_data], mode='test')

    # =====Stain Mix Up=====
    # from compare_model.dataset_satin_mix_up import SegmentationDataset_mixup
    # from utils.dataset import SegmentationDataset
    # # load target dataset
    # target_img_path = []
    # # 使用os.walk遍历目录树,获取所有图片路径
    # root_dir = f'/root/autodl-tmp/Path_dinov3/dataset/{args.val_data}/'
    # for root, dirs, files in os.walk(root_dir):
    #     for file in files:
    #         img_path = os.path.join(root, file)
    #         target_img_path.append(img_path)
    # ALL_DATA_DIR = ['CoNSeP', 'CryoNuSeg', 'MoNuSeg2018', 'TNBC']
    # train_data = [d for d in ALL_DATA_DIR if d != args.val_data]
    # dataset_train = SegmentationDataset_mixup(data_dir=train_data, mode='train', target_img=target_img_path[0:20])
    # dataset_val = SegmentationDataset(data_dir=[args.val_data], mode='test')

    # =====BigAug======
    # from compare_model.dataset_bigaug import SegmentationDataset_BigAug
    # ALL_DATA_DIR = ['CoNSeP', 'CryoNuSeg', 'MoNuSeg2018', 'TNBC']
    # train_data = [d for d in ALL_DATA_DIR if d != args.val_data]
    # dataset_train = SegmentationDataset_BigAug(data_dir=train_data, mode='train')
    # dataset_val = SegmentationDataset(data_dir=[args.val_data], mode='test')

    # ====MixStyle====
    # from compare_model.mixstyle import UNet
    # model = UNet()

    #=====RandStainNA========
    # from compare_model.dataset_randstainna import SegmentationDataset_Randstainna
    # ALL_DATA_DIR = ['CoNSeP', 'CryoNuSeg', 'MoNuSeg2018', 'TNBC']
    # train_data = [d for d in ALL_DATA_DIR if d != args.val_data]
    # dataset_train = SegmentationDataset_Randstainna(data_dir=train_data, mode='train')
    # dataset_val = SegmentationDataset_Randstainna(data_dir=[args.val_data], mode='test')
    
    # =====CycleGAN====
    # from compare_model.dataset_cyclegan import SegmentationDataset_Cyclegan
    # ALL_DATA_DIR = ['CoNSeP', 'CryoNuSeg', 'MoNuSeg2018', 'TNBC']
    # train_data = [d for d in ALL_DATA_DIR if d != args.val_data]
    # dataset_train = SegmentationDataset_Cyclegan(data_dir=train_data, mode='train', target_data=args.val_data)
    # dataset_val = SegmentationDataset(data_dir=[args.val_data], mode='test')
    
    # ====DoFE====
    # from compare_model.dofe.deeplabv3 import DeepLab
    # model = DeepLab(num_classes=1, num_domain=4, backbone='resnet', output_stride=16, lam=0.9)

    # ====UniAda====
    
    #  *********************************** ====Our model=====  ************************************
    from model.UNet_with_dino1 import get_unet_qformer   
    model = get_unet_qformer(
        n_channels=3,
        n_classes=1,
        backbone_type=args.vit_name,   # vits16 / vitb16 / vitl16 / vit7b16
        freeze_backbone=args.freeze_backbone,     # 建议冻结以保留域稳健性
        guidance_layers=(1,2,3,4),
        dropout=0.1,
        use_lora=True,         # 启用 LoRA
    )

    # ====DoFE_Q-Dino====
    # from model.deeplabv3_1 import get_deeplabv3_resnet50
    # model = get_deeplabv3_resnet50(
    #     num_classes=1, 
    #     output_stride=16, 
    #     pretrained=True,
    #     vit_name='vitb16',
    #     use_lora=True,
    #     freeze_backbone=True
    # )
    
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
    
    criterion = get_criterion('unet', dice_weight=0.8)

    #  ========================================================================= begin to train the model ============================================================================
    iter_num = 0
    max_iterations = args.epochs * len(train_loader)
    best_dice, loss_log, dice_log = 0.5, np.zeros(args.epochs+1), np.zeros(args.epochs+1)
    for epoch in range(args.epochs):
        #  --------------------------------------------------------- training ---------------------------------------------------------
        model.train()
        train_losses = 0
        for batch_idx, (datapack) in enumerate(train_loader):
            imgs = datapack['image'].to(dtype = torch.float32, device=args.device)
            masks = datapack['mask'].to(dtype = torch.float32, device=args.device)
           
            # -------------------------------------------------------- forward --------------------------------------------------------
            pred = model(imgs)            
            # print(imgs.shape, masks.shape, pred.shape) 
            # pred = torch.sigmoid(pred)
            train_loss = criterion(pred, masks) 
            
            # -------------------------------------------------------- backward -------------------------------------------------------
            optimizer.zero_grad()
            train_loss.backward()
            optimizer.step()
            train_losses += train_loss.item()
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
                # 为每个数据集分别测试
                all_dices = []
                all_ious = []
                all_hds = []
                all_losses = []
                
                print(f'\n=== Epoch [{epoch+1}/{args.epochs}] 各数据集评估结果 ===')
                
                for dataset_name, val_info in val_dict.items():
                    val_loader = val_info['loader']
                    _, mean_dice, std_dice, mean_iou, std_iou, mean_hds, std_hds, val_losses = eval_mask_slice(val_loader, model, criterion=criterion, mode='train', args=args)
                    
                    # 打印每个数据集的结果
                    print(f'数据集 {dataset_name}:')
                    print(f'  - val loss: {val_losses:.4f}')
                    print(f'  - val dice: {mean_dice:.4f}(±{std_dice:.4f})')
                    print(f'  - val iou:  {mean_iou:.4f}(±{std_iou:.4f})')
                    print(f'  - val hds:  {mean_hds:.4f}(±{std_hds:.4f})')
                    append_metrics_row(
                        epoch + 1,
                        dataset_name,
                        val_losses,
                        mean_dice,
                        std_dice,
                        mean_iou,
                        std_iou,
                        mean_hds,
                        std_hds,
                    )
                    
                    # 收集所有结果用于计算总平均值
                    all_dices.append(mean_dice)
                    all_ious.append(mean_iou)
                    all_hds.append(mean_hds)
                    all_losses.append(val_losses)
                
                # 计算所有数据集的平均值
                overall_mean_dice = sum(all_dices) / len(all_dices)
                overall_mean_iou = sum(all_ious) / len(all_ious)
                overall_mean_hds = sum(all_hds) / len(all_hds)
                overall_mean_loss = sum(all_losses) / len(all_losses)
                
                # 打印总体平均结果
                print(f'\n=== 总体平均结果 ===')
                print('epoch [{}/{}], overall val loss:{:.4f}'.format(epoch+1, args.epochs, overall_mean_loss))
                print('epoch [{}/{}], overall val dice:{:.4f}'.format(epoch+1, args.epochs, overall_mean_dice))
                print('epoch [{}/{}], overall val iou:{:.4f}'.format(epoch+1, args.epochs, overall_mean_iou))
                print('epoch [{}/{}], overall val hds:{:.4f}'.format(epoch+1, args.epochs, overall_mean_hds))
                print('=' * 50)
                
                # 使用总体平均dice作为保存模型的标准
                mean_dice = overall_mean_dice
                
            else:
                # 原有的单数据集评估逻辑
                _, mean_dice, std_dice, mean_iou, std_iou, mean_hds, std_hds, val_losses = eval_mask_slice(val_loader, model, criterion=criterion, mode='train', args=args)
                
                print('epoch [{}/{}], val loss:{:.4f}'.format(epoch+1, args.epochs, val_losses))
                print('epoch [{}/{}], val dice:{:.4f}({:.4f})'.format(epoch+1, args.epochs, mean_dice, std_dice))
                print('epoch [{}/{}], val iou:{:.4f}({:.4f})'.format(epoch+1, args.epochs, mean_iou, std_iou))
                print('epoch [{}/{}], val hds:{:.4f}({:.4f})'.format(epoch+1, args.epochs, mean_hds, std_hds))
                append_metrics_row(
                    epoch + 1,
                    args.train_data if args.task == "local" else args.val_data,
                    val_losses,
                    mean_dice,
                    std_dice,
                    mean_iou,
                    std_iou,
                    mean_hds,
                    std_hds,
                )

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
