import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from utils.dataset_BC import Dataset_BC
import argparse
from tqdm import tqdm
import os
import numpy as np
import random

import warnings
warnings.filterwarnings("once", message=r".*Memory Efficient attention defaults to a non-deterministic algorithm.*", category=UserWarning)
warnings.filterwarnings("once", message=r".*upsample_bicubic2d_aa_backward_out_cuda does not have a deterministic implementation.*", category=UserWarning)


def parse_args():
    parser = argparse.ArgumentParser(description="K-fold CV")
    parser.add_argument("--data_path", type=str, default='/autodl-fs/data/TMC/all_image', help="数据根目录（子文件夹为类别名）")
    parser.add_argument("--batch_size", type=int, default=80)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", type=str, default='UNI', choices=['resnet50', 'ctranspath', 'PathoDuet', 'CONCH', 'UNI','resnet50_with_dino'])
    parser.add_argument("--num_classes", type=int, default=8)
    parser.add_argument("--pretrained", type=bool, default=True)
    parser.add_argument("--freeze", type=bool, default=False)
    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    parser.add_argument("--device", type=str, default=default_device, help="cuda 或 cpu")
    parser.add_argument("--output_dir", type=str, default="/root/autodl-tmp/Path_dinov3/work_dir_class/TMC_2-6", help="模型输出目录")
    args = parser.parse_args()
    return args

def create_model(args):
    from compare_model.resnet import build_resnet
    if args.model == 'resnet50':
        model = build_resnet(model=args.model, num_classes=args.num_classes, pretrained=args.pretrained)
    elif args.model == 'ctranspath':
        from compare_model.ctran import ctranspath
        model = ctranspath(num_classes=args.num_classes, freeze=args.freeze)
    elif args.model == 'PathoDuet':
        from compare_model.pathodute import VisionTransformerMoCo
        model = VisionTransformerMoCo(pretext_token=True)
        model.head = nn.Linear(768, args.num_classes)
        checkpoint = torch.load('/root/autodl-tmp/Path_dinov3/checkpoints/checkpoint_HE.pth', map_location="cpu")
        model.load_state_dict(checkpoint, strict=False)
    elif args.model == 'CONCH':
        from compare_model.conch_model import CONCHModel
        model = CONCHModel(num_classes=args.num_classes)
    elif args.model == 'UNI':
        from compare_model.uni import get_uni
        model = get_uni(num_classes=args.num_classes)
    elif args.model == 'resnet50_with_dino':
        from model.ResNet_with_dino import resnet50
        model = resnet50(num_classes=args.num_classes, pretrained=args.pretrained)
    else:
        raise ValueError(f"不支持的 model={args.model}，请选择 resnet50/ctranspath/PathoDuet/UNI/resnet50_with_dino")
    return model

def count_parameters(model):
    """统计模型参数信息"""
    # 统计总参数量
    total_params = sum(p.numel() for p in model.parameters())
    
    # 统计可训练参数量
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # 计算可训练参数占比
    trainable_percentage = 100. * trainable_params / total_params if total_params > 0 else 0
    
    print(f'{"="*50}')
    print(f'模型参数统计:')
    print(f'总参数量: {total_params:,}')
    print(f'可训练参数量: {trainable_params:,}')
    print(f'可训练参数占比: {trainable_percentage:.2f}%')
    print(f'{"="*50}')

def create_stratified_folds(dataset, k_folds, seed=42):
    """
    创建分层的K折交叉验证索引，保证每个折都包含所有类别的数据
    Args:
        dataset: 数据集对象
        k_folds: 折数
        seed: 随机种子
    Returns:
        fold_indices: 每个折的索引列表
    """
    np.random.seed(seed)
    
    # 获取所有标签
    labels = np.array(dataset.labels)
    unique_classes = np.unique(labels)
    
    # 为每个类别创建索引
    class_indices = {}
    for cls in unique_classes:
        class_indices[cls] = np.where(labels == cls)[0]
        np.random.shuffle(class_indices[cls])  # 打乱每个类别内的索引
    
    # 创建K个折的索引列表
    fold_indices = [[] for _ in range(k_folds)]
    
    # 为每个类别分配到各个折中
    for cls in unique_classes:
        cls_indices = class_indices[cls]
        cls_size = len(cls_indices)
        fold_size = cls_size // k_folds
        
        for fold in range(k_folds):
            start_idx = fold * fold_size
            if fold == k_folds - 1:  # 最后一折包含剩余的所有样本
                end_idx = cls_size
            else:
                end_idx = (fold + 1) * fold_size
            
            fold_indices[fold].extend(cls_indices[start_idx:end_idx])
    
    # 打乱每个折内的索引
    for fold in range(k_folds):
        np.random.shuffle(fold_indices[fold])
    
    return fold_indices

def create_fold_datasets_stratified(data_path, fold, fold_indices):
    """创建指定折的训练和验证数据集（分层版本）"""
    val_indices = fold_indices[fold]
    train_indices = []
    for i, indices in enumerate(fold_indices):
        if i != fold:
            train_indices.extend(indices)
    
    # 创建数据集
    train_dataset = torch.utils.data.Subset(Dataset_BC(data_path, mode='train'), train_indices)
    val_dataset = torch.utils.data.Subset(Dataset_BC(data_path, mode='val'), val_indices)
    
    return train_dataset, val_dataset

def main():
    args = parse_args()

    # 全局随机源与环境设置（必须尽早设置）
    import os, random
    os.environ['PYTHONHASHSEED'] = str(args.seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'  # CUDA 计算的确定性要求

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # torch.use_deterministic_algorithms(True)
    torch.use_deterministic_algorithms(True)

    
    # 获取数据集大小
    print("正在初始化数据集...")
    full_dataset = Dataset_BC(args.data_path)
    dataset_size = len(full_dataset)
    k_folds = 5
    
    # 创建分层的K折索引
    print("创建分层K折交叉验证索引...")
    fold_indices = create_stratified_folds(full_dataset, k_folds, args.seed)
    
    # 打印每个折的类别分布
    for fold in range(k_folds):
        val_labels = [full_dataset.labels[i] for i in fold_indices[fold]]
        class_counts = np.bincount(val_labels, minlength=args.num_classes)
        print(f"第 {fold + 1} 折验证集类别分布: {class_counts}")
    
    total_metrics = []
    
    print(f"开始 {k_folds} 折交叉验证，数据集大小: {dataset_size}")
    
    # 创建日志文件
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
    
    log_file = os.path.join(args.output_dir, args.model, 'cross_validation_results.txt')
    if not os.path.exists(os.path.dirname(log_file)):
        os.makedirs(os.path.dirname(log_file))
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write("="*60 + "\n")
        f.write("五折交叉验证结果记录（分层抽样）\n")
        f.write(f"训练设备: {torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU'}\n")
        f.write(f"数据集大小: {dataset_size}\n")
        f.write(f"训练参数: epochs={args.epochs}, batch_size={args.batch_size}, lr={args.learning_rate}\n")
        f.write("="*60 + "\n\n")
    
    for fold in range(k_folds):
        print(f'开始第 {fold + 1}/{k_folds} 折训练...')

        # # =====================================================
        if fold == 0 or fold == 1 or fold == 2:
            continue
        
        # 创建当前折的数据集（使用分层方法）
        train_dataset, val_dataset = create_fold_datasets_stratified(
            args.data_path, fold, fold_indices
        )
        
        # 创建数据加载器
        def worker_init_fn(worker_id):
            worker_seed = torch.initial_seed() % 2**32
            np.random.seed(worker_seed)
            random.seed(worker_seed)
        
        # 创建确定性的生成器：不同 fold 但可复现
        g = torch.Generator(device='cpu')
        g.manual_seed(args.seed + fold)
        
        # 训练集加载器（确定性）
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            worker_init_fn=worker_init_fn,
            generator=g,
            persistent_workers=False  # 避免 worker 状态跨 epoch
        )
        
        # 验证集加载器（确定性）
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            worker_init_fn=worker_init_fn,
            generator=g,
            persistent_workers=False
        )
        print(f'第 {fold + 1} 折训练集大小: {len(train_dataset)}, 验证集大小: {len(val_dataset)}')
        
        # 初始化模型
        model = create_model(args).to(args.device)
        count_parameters(model)

        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, betas=(0.9, 0.999), eps=1e-08, weight_decay=0, amsgrad=False)
        criterion = torch.nn.CrossEntropyLoss()
        
        decay_start_epoch = max(0, args.epochs-20)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)  # 每轮衰减10%
        
        # 训练循环
        best_val_acc = 0
        epoch_pbar = tqdm(range(args.epochs), desc=f'Fold {fold + 1}/{k_folds}', unit='epoch')
        
        for epoch in epoch_pbar:
            # 训练阶段
            model.train()
            train_loss = 0
            train_correct = 0
            train_total = 0
            
            # 训练进度条
            train_pbar = tqdm(train_loader, desc=f'Training Epoch {epoch + 1}', leave=False, unit='batch')
            
            for batch_idx, (inputs, targets) in enumerate(train_pbar):
                inputs, targets = inputs.to(args.device), targets.to(args.device)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                _, predicted = outputs.max(1)
                train_total += targets.size(0)
                train_correct += predicted.eq(targets).sum().item()
                
                # 更新训练进度条
                current_acc = 100. * train_correct / train_total
                current_lr = optimizer.param_groups[0]['lr']  # 获取当前学习率
                train_pbar.set_postfix({
                    'Loss': f'{loss.item():.3f}',
                    'Acc': f'{current_acc:.2f}%',
                    'LR': f'{current_lr:.2e}'  # 显示当前学习率
                })
            
            train_acc = 100. * train_correct / train_total
            
            # 验证阶段
            model.eval()
            val_loss = 0
            val_correct = 0
            val_total = 0
            
            # 验证进度条
            val_pbar = tqdm(val_loader, desc=f'Validation Epoch {epoch + 1}', 
                          leave=False, unit='batch')
            
            with torch.no_grad():
                for inputs, targets in val_pbar:
                    inputs, targets = inputs.to(args.device), targets.to(args.device)
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)
                    
                    val_loss += loss.item()
                    _, predicted = outputs.max(1)
                    val_total += targets.size(0)
                    val_correct += predicted.eq(targets).sum().item()
                    
                    # 更新验证进度条
                    current_acc = 100. * val_correct / val_total
                    val_pbar.set_postfix({
                        'Loss': f'{loss.item():.3f}',
                        'Acc': f'{current_acc:.2f}%'
                    })
            
            val_acc = 100. * val_correct / val_total
            
            # 学习率衰减 - 只在最后10轮进行衰减
            if epoch >= decay_start_epoch:
                scheduler.step()
            
            # 更新epoch进度条
            current_lr = optimizer.param_groups[0]['lr']
            epoch_pbar.set_postfix({
                'Train_Acc': f'{train_acc:.2f}%',
                'Val_Acc': f'{val_acc:.2f}%',
                'Best_Val': f'{max(best_val_acc, val_acc):.2f}%',
                'LR': f'{current_lr:.2e}'  # 显示当前学习率
            })
            
            with open(log_file, 'a', encoding='utf-8') as f:
                f.write(f"训练轮数: {epoch + 1}\n")
                f.write(f"训练准确率: {train_acc:.4f}%\n")
                f.write(f"验证准确率: {val_acc:.4f}%\n")
                f.write(f"当前学习率: {current_lr:.2e}\n")  # 记录学习率到日志

            # 保存最佳模型
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                if not os.path.exists(args.output_dir):
                    os.makedirs(args.output_dir)
                torch.save(model.state_dict(), 
                          os.path.join(args.output_dir, args.model, f'best_model_fold_{fold + 1}.pth'))
        
        total_metrics.append(best_val_acc)
        
        # 记录当前折的结果到日志文件
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(f"第 {fold + 1} 折训练完成\n")
            f.write(f"最佳验证准确率: {best_val_acc:.4f}%\n")
            f.write(f"模型保存路径: best_model_fold_{fold + 1}.pth\n")
            f.write("-" * 40 + "\n")
        
        print(f'第 {fold + 1} 折最佳验证准确率: {best_val_acc:.2f}%\n')
    
    # 输出最终结果
    avg_performance = sum(total_metrics) / len(total_metrics)
    std_dev = (sum([(acc - avg_performance)**2 for acc in total_metrics]) / len(total_metrics))**0.5
    
    # 创建日志文件路径
    log_file = os.path.join(args.output_dir, args.model, 'k_fold_cv_results.log')
    
    # 记录最终统计结果到日志文件
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write("\n" + "="*60 + "\n")
        f.write("最终统计结果\n")
        f.write("="*60 + "\n")
        f.write(f"各折最佳验证准确率:\n")
        for i, acc in enumerate(total_metrics, 1):
            f.write(f"  第 {i} 折: {acc:.4f}%\n")
        f.write(f"\n平均准确率: {avg_performance:.4f}%\n")
        f.write(f"标准差: {std_dev:.4f}%\n")
        f.write(f"最高准确率: {max(total_metrics):.4f}%\n")
        f.write(f"最低准确率: {min(total_metrics):.4f}%\n")
        f.write("="*60 + "\n")
    
    print(f'\n{"="*50}')
    print(f'五折交叉验证完成！')
    print(f'各折最佳验证准确率: {[f"{acc:.2f}%" for acc in total_metrics]}')
    print(f'平均准确率: {avg_performance:.2f}%')
    print(f'标准差: {std_dev:.2f}%')
    print(f'结果已保存到: {log_file}')
    print(f'{"="*50}')

if __name__ == '__main__':
    main()