import torch
from utils.evaluation import eval_mask_slice_compare_dino
from torch.utils.data import DataLoader
from utils.dataset import SegmentationDataset

def test1():

    from model.UNet_with_dino1 import get_unet_qformer   
    model = get_unet_qformer(
        n_channels=3,
        n_classes=1,
        backbone_type=args.vit_name,   # vits16 / vitb16 / vitl16 / vit7b16
        freeze_backbone=args.freeze_backbone,     # 建议冻结以保留域稳健性
        guidance_layers=(1,2,3,4),
        dropout=0.1,
        use_lora=True,         # 启用 LoRA
        reparam_mode='adain', 
        adain_spatial=True
    )
    # from model.unet1 import get_unet
    # model = get_unet(use_dinov3=False, backbone_type='vitl16', freeze_backbone=True)

    model = model.to('cuda')
    # print_trainable_parameters(model)

    state = torch.load('/root/autodl-tmp/Path_dinov3/work_dir/frozen/vitl16/cross_n_to_1/val_MoNuSeg2018/Dinov3_Q_num_queries=128_09081556_epoch40_dice0.763815.pth', map_location='cpu')
    model.load_state_dict(state, strict=True)

    dataset_val = SegmentationDataset(data_dir=['MoNuSeg2018'], mode='test')
    dataloader_val = DataLoader(dataset_val, batch_size=1, shuffle=False)

    mean_dice, mean_hds, mean_iou, mean_acc, mean_se, mean_sp, std_dice, std_hds, std_iou, std_acc, std_se, std_sp = eval_mask_slice_compare_dino(dataloader_val, model, 'test', save_dir='/root/autodl-tmp/Path_dinov3/work_dir/frozen/vitl16/cross_n_to_1/val_MoNuSeg2018/Dinov3_Q_09081534/')
    print('----------------------------------\n'
          f'Mean Metrics:\n'
          f'Dice: {mean_dice:.4f}\n'
          f'Hausdorff Distance: {mean_hds:.4f}\n'
          f'IoU: {mean_iou:.4f}\n'
          f'Accuracy: {mean_acc:.4f}\n'
          f'Sensitivity: {mean_se:.4f}\n'
          f'Specificity: {mean_sp:.4f}\n'
          '----------------------------------\n'
          f'\nStandard Deviation:\n'
          f'Dice STD: {std_dice:.4f}\n'
          f'Hausdorff Distance STD: {std_hds:.4f}\n'
          f'IoU STD: {std_iou:.4f}\n'
          f'Accuracy STD: {std_acc:.4f}\n'
          f'Sensitivity STD: {std_se:.4f}\n'
          f'Specificity STD: {std_sp:.4f}')

if __name__ == '__main__':
    test1()

