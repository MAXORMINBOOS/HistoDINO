import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from utils.dataset_BC import Dataset_BC
from argparse import ArgumentParser
import argparse
from tqdm import tqdm
import os
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, roc_curve
import json
import pandas as pd

def parse_args():
    parser = argparse.ArgumentParser(description="K-fold CV Testing")
    parser.add_argument("--data_path", type=str, default='/root/autodl-fs/TMC/all_image', help="数据根目录（子文件夹为类别名）")
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", type=str, default='UNI', choices=['resnet50', 'ctranspath', 'PathoDuet', 'CONCH', 'UNI','resnet50_with_dino'])
    parser.add_argument("--num_classes", type=int, default=8)
    parser.add_argument("--pretrained", type=bool, default=True)
    parser.add_argument("--freeze", type=bool, default=False)
    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    parser.add_argument("--device", type=str, default=default_device, help="cuda 或 cpu")
    parser.add_argument("--model_dir", type=str, default="/root/autodl-tmp/Path_dinov3/work_dir_class/TMC_2-6", help="模型保存目录")
    parser.add_argument("--output_dir", type=str, default="/root/autodl-tmp/Path_dinov3/test_results_tmc", help="测试结果输出目录")
    args = parser.parse_args()
    return args

def create_model(args):
    from compare_model.resnet import build_resnet
    if args.model == 'resnet50':
        model = build_resnet(model=args.model,
                        num_classes=args.num_classes,
                        pretrained=args.pretrained)
    elif args.model == 'ctranspath':
        from compare_model.ctran import ctranspath
        model = ctranspath(num_classes=args.num_classes,
                        freeze=args.freeze)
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
        model = resnet50(num_classes=args.num_classes,
                        pretrained=args.pretrained)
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
    
    return {
        'total_params': total_params,
        'trainable_params': trainable_params,
        'trainable_percentage': trainable_percentage
    }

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
            
            # 保证使用原生 int，避免 numpy.int64 进入索引列表
            fold_indices[fold].extend([int(x) for x in cls_indices[start_idx:end_idx]])
    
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

def test_model(model, test_loader, device, dataset_indices=None):
    """测试模型并返回详细指标"""
    model.eval()
    all_predictions = []
    all_targets = []
    all_probabilities = []
    all_sample_indices = []
    test_loss = 0
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        sample_idx = 0
        for inputs, targets in tqdm(test_loader, desc="Testing", unit='batch'):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            test_loss += loss.item()

            probabilities = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)

            all_predictions.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())

            batch_size = inputs.size(0)
            if dataset_indices is not None:
                batch_indices = dataset_indices[sample_idx:sample_idx + batch_size]
                all_sample_indices.extend(batch_indices)
            else:
                all_sample_indices.extend(list(range(sample_idx, sample_idx + batch_size)))
            sample_idx += batch_size

    # ===== 关键修改：根据类别数选择 average =====
    unique_classes = np.unique(all_targets)
    n_classes_present = len(unique_classes)

    accuracy = accuracy_score(all_targets, all_predictions)

    if n_classes_present > 2:
        avg = "macro"
        precision = precision_score(all_targets, all_predictions, average=avg, zero_division=0)
        recall = recall_score(all_targets, all_predictions, average=avg, zero_division=0)
        f1 = f1_score(all_targets, all_predictions, average=avg, zero_division=0)
    else:
        # 二分类：默认以 label=1 作为正类
        avg = "binary"
        precision = precision_score(all_targets, all_predictions, average=avg, zero_division=0)
        recall = recall_score(all_targets, all_predictions, average=avg, zero_division=0)
        f1 = f1_score(all_targets, all_predictions, average=avg, zero_division=0)

    conf_matrix = confusion_matrix(all_targets, all_predictions)

    # ===== AUC 保持你原来的逻辑 =====
    try:
        if n_classes_present == 2:
            positive_probs = [prob[1] for prob in all_probabilities]
            auc_score = roc_auc_score(all_targets, positive_probs)
            fpr, tpr, thresholds = roc_curve(all_targets, positive_probs)
            roc_data = {'fpr': fpr.tolist(), 'tpr': tpr.tolist(), 'thresholds': thresholds.tolist()}
        else:
            auc_score = roc_auc_score(all_targets, all_probabilities, multi_class='ovr', average='macro')
            roc_data = None
    except Exception as e:
        print(f"计算AUC时出错: {e}")
        auc_score = 0.0
        roc_data = None

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'auc_score': auc_score,
        'roc_data': roc_data,
        'confusion_matrix': conf_matrix.tolist(),
        'test_loss': test_loss / len(test_loader),
        'predictions': all_predictions,
        'targets': all_targets,
        'probabilities': all_probabilities,
        'sample_indices': all_sample_indices,
        'average_mode': avg,                 # 可选：记录用了哪种平均
        'n_classes_present': n_classes_present # 可选：记录测试集实际类别数
    }


def save_model_outputs_to_excel(results, model_name, fold, output_dir, data_type):
    """保存模型输出到Excel文件"""
    # 检查结果是否为空
    if not results['predictions'] or not results['targets']:
        print(f"警告: {data_type}集结果为空，跳过Excel保存")
        return None
    
    # 创建DataFrame
    data = {
        'Sample_Index': results['sample_indices'],
        'True_Label': results['targets'],
        'Predicted_Label': results['predictions'],
        'Correct_Prediction': [1 if pred == target else 0 for pred, target in zip(results['predictions'], results['targets'])]
    }
    
    # 添加每个类别的概率
    if results['probabilities'] and len(results['probabilities']) > 0:
        num_classes = len(results['probabilities'][0])
        for i in range(num_classes):
            data[f'Probability_Class_{i}'] = [prob[i] for prob in results['probabilities']]
        
        # 添加预测置信度（最大概率值）
        data['Prediction_Confidence'] = [max(prob) for prob in results['probabilities']]
    else:
        # 如果没有概率信息，添加默认值
        data['Probability_Class_0'] = [0.0] * len(results['predictions'])
        data['Probability_Class_1'] = [0.0] * len(results['predictions'])
        data['Prediction_Confidence'] = [0.0] * len(results['predictions'])
    
    df = pd.DataFrame(data)
    
    # 创建Excel文件名
    excel_filename = f'{model_name}_fold_{fold}_{data_type}_outputs.xlsx'
    excel_path = os.path.join(output_dir, excel_filename)
    
    try:
        # 保存到Excel
        with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
            # 保存主要结果
            df.to_excel(writer, sheet_name='Model_Outputs', index=False)
            
            # 保存统计信息
            stats_data = {
                'Metric': ['Accuracy', 'Precision', 'Recall', 'F1_Score', 'AUC_Score', 'Test_Loss'],
                'Value': [
                    results['accuracy'],
                    results['precision'],
                    results['recall'],
                    results['f1_score'],
                    results['auc_score'],
                    results['test_loss']
                ]
            }
            stats_df = pd.DataFrame(stats_data)
            stats_df.to_excel(writer, sheet_name='Statistics', index=False)
            
            # 保存混淆矩阵
            conf_matrix = np.array(results['confusion_matrix'])
            conf_df = pd.DataFrame(conf_matrix, 
                                  columns=[f'Predicted_{i}' for i in range(conf_matrix.shape[1])],
                                  index=[f'True_{i}' for i in range(conf_matrix.shape[0])])
            conf_df.to_excel(writer, sheet_name='Confusion_Matrix')
            
            # 保存ROC曲线数据（如果存在）
            if results['roc_data'] is not None:
                roc_df = pd.DataFrame({
                    'FPR': results['roc_data']['fpr'],
                    'TPR': results['roc_data']['tpr'],
                    'Thresholds': results['roc_data']['thresholds']
                })
                roc_df.to_excel(writer, sheet_name='ROC_Curve', index=False)
        
        print(f'{data_type}集模型输出已保存到: {excel_path}')
        return excel_path
        
    except Exception as e:
        print(f"保存Excel文件时出错: {e}")
        print(f"数据形状信息:")
        print(f"  predictions长度: {len(results['predictions'])}")
        print(f"  targets长度: {len(results['targets'])}")
        print(f"  probabilities长度: {len(results['probabilities']) if results['probabilities'] else 0}")
        print(f"  sample_indices长度: {len(results['sample_indices'])}")
        return None

def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.deterministic = True
    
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
    
    # 创建输出目录
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
    
    model_results_dir = os.path.join(args.output_dir, args.model)
    if not os.path.exists(model_results_dir):
        os.makedirs(model_results_dir)
    
    all_fold_results = []
    
    for fold in range(k_folds):
        print(f'\n{"="*60}')
        print(f'测试第 {fold + 1}/{k_folds} 折模型...')
        print(f'{"="*60}')
        # if fold == 0 or fold == 1 :
        #     continue
        # 检查模型文件是否存在
        model_path = os.path.join(args.model_dir, args.model, f'best_model_fold_{fold + 1}.pth')
        if not os.path.exists(model_path):
            print(f"警告: 模型文件不存在: {model_path}")
            continue
        
        # # 创建当前折的数据集
        # train_dataset, val_dataset = create_fold_datasets_stratified(
        #     args.data_path, fold, k_folds, dataset_size, indices
        # )
        
        train_dataset, val_dataset = create_fold_datasets_stratified(
            args.data_path, fold, fold_indices
        )

        # 创建数据加载器
        train_loader = DataLoader(
            train_dataset, 
            batch_size=args.batch_size,
            shuffle=False,  # 测试时不需要shuffle
            num_workers=args.num_workers,
            pin_memory=True
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True
        )
        
        print(f'第 {fold + 1} 折训练集大小: {len(train_dataset)}, 验证集大小: {len(val_dataset)}')
        
        # 初始化模型并加载权重
        model = create_model(args).to(args.device)
        model.load_state_dict(torch.load(model_path, map_location=args.device))
        
        # 统计模型参数
        param_stats = count_parameters(model)
        print(f'模型参数统计:')
        print(f'  总参数量: {param_stats["total_params"]:,}')
        print(f'  可训练参数量: {param_stats["trainable_params"]:,}')
        print(f'  可训练参数占比: {param_stats["trainable_percentage"]:.2f}%')
        
        # 只测试验证集
        print("\n测试验证集...")
        val_results = test_model(model, val_loader, args.device, val_dataset.indices)
        
        # 保存验证集模型输出到Excel文件
        print("\n保存验证集模型输出到Excel文件...")
        val_excel_path = save_model_outputs_to_excel(
            val_results, args.model, fold + 1, model_results_dir, 'val'
        )
        
        # 整理当前折的结果
        fold_result = {
            'fold': int(fold + 1),
            'model_path': model_path,
            'excel_files': {
                'val_excel': val_excel_path
            },
            'dataset_info': {
                'train_size': int(len(train_dataset)),
                'val_size': int(len(val_dataset)),
                # 转为原生 int，避免 JSON 序列化错误
                'val_indices': [int(i) for i in val_dataset.indices]
            },
            'model_params': {
                'total_params': int(param_stats['total_params']),
                'trainable_params': int(param_stats['trainable_params']),
                'trainable_percentage': float(param_stats['trainable_percentage'])
            },
            'val_results': {
                'accuracy': float(val_results['accuracy']),
                'precision': float(val_results['precision']),
                'recall': float(val_results['recall']),
                'f1_score': float(val_results['f1_score']),
                'auc_score': float(val_results['auc_score']),
                'test_loss': float(val_results['test_loss']),
                'confusion_matrix': val_results['confusion_matrix']
            }
        }
        
        all_fold_results.append(fold_result)
        
        # 打印当前折的结果
        print(f'\n第 {fold + 1} 折测试结果:')
        print(f'验证集 - 准确率: {val_results["accuracy"]:.4f}, F1: {val_results["f1_score"]:.4f}, AUC: {val_results["auc_score"]:.4f}')
        
        # 保存当前折的详细结果
        fold_result_file = os.path.join(model_results_dir, f'fold_{fold + 1}_results.json')
        with open(fold_result_file, 'w', encoding='utf-8') as f:
            json.dump(fold_result, f, indent=2, ensure_ascii=False)
        
        print(f'第 {fold + 1} 折详细结果已保存到: {fold_result_file}')
    
    # 计算总体统计
    if all_fold_results:
        val_accuracies = [result['val_results']['accuracy'] for result in all_fold_results]
        val_f1_scores = [result['val_results']['f1_score'] for result in all_fold_results]
        val_auc_scores = [result['val_results']['auc_score'] for result in all_fold_results]
        val_precisions = [result['val_results']['precision'] for result in all_fold_results]
        val_recalls = [result['val_results']['recall'] for result in all_fold_results]
        
        summary_stats = {
            'model_name': args.model,
            'total_folds': int(len(all_fold_results)),
            'val_stats': {
                'mean_accuracy': float(np.mean(val_accuracies)),
                'std_accuracy': float(np.std(val_accuracies)),
                'mean_f1': float(np.mean(val_f1_scores)),
                'std_f1': float(np.std(val_f1_scores)),
                'mean_auc': float(np.mean(val_auc_scores)),
                'std_auc': float(np.std(val_auc_scores)),
                'mean_precision': float(np.mean(val_precisions)),
                'std_precision': float(np.std(val_precisions)),
                'mean_recall': float(np.mean(val_recalls)),
                'std_recall': float(np.std(val_recalls)),
                # 将列表内的可能 numpy.float64 转为原生 float
                'all_accuracies': [float(x) for x in val_accuracies],
                'all_f1_scores': [float(x) for x in val_f1_scores],
                'all_auc_scores': [float(x) for x in val_auc_scores],
                'all_precisions': [float(x) for x in val_precisions],
                'all_recalls': [float(x) for x in val_recalls]
            },
            'all_fold_results': all_fold_results
        }

        # 保存总体结果
        summary_file = os.path.join(model_results_dir, 'summary_results.json')
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary_stats, f, indent=2, ensure_ascii=False)
        
        # 创建总体Excel汇总文件
        summary_excel_path = os.path.join(model_results_dir, f'{args.model}_all_folds_summary.xlsx')
        with pd.ExcelWriter(summary_excel_path, engine='openpyxl') as writer:
            # 汇总所有折的统计信息
            summary_data = []
            for result in all_fold_results:
                summary_data.append({
                    'Fold': result['fold'],
                    'Val_Accuracy': result['val_results']['accuracy'],
                    'Val_F1': result['val_results']['f1_score'],
                    'Val_AUC': result['val_results']['auc_score'],
                    'Val_Precision': result['val_results']['precision'],
                    'Val_Recall': result['val_results']['recall'],
                    'Val_Excel_File': os.path.basename(result['excel_files']['val_excel'])
                })
            
            summary_df = pd.DataFrame(summary_data)
            summary_df.to_excel(writer, sheet_name='All_Folds_Summary', index=False)
            
            # 添加统计汇总
            stats_summary = {
                'Metric': ['Mean_Val_Accuracy', 'Std_Val_Accuracy', 'Mean_Val_F1', 'Std_Val_F1', 
                          'Mean_Val_AUC', 'Std_Val_AUC', 'Mean_Val_Precision', 'Std_Val_Precision',
                          'Mean_Val_Recall', 'Std_Val_Recall'],
                'Value': [
                    summary_stats['val_stats']['mean_accuracy'],
                    summary_stats['val_stats']['std_accuracy'],
                    summary_stats['val_stats']['mean_f1'],
                    summary_stats['val_stats']['std_f1'],
                    summary_stats['val_stats']['mean_auc'],
                    summary_stats['val_stats']['std_auc'],
                    summary_stats['val_stats']['mean_precision'],
                    summary_stats['val_stats']['std_precision'],
                    summary_stats['val_stats']['mean_recall'],
                    summary_stats['val_stats']['std_recall']
                ]
            }
            stats_summary_df = pd.DataFrame(stats_summary)
            stats_summary_df.to_excel(writer, sheet_name='Overall_Statistics', index=False)
        
        # 打印总体统计
        print(f'\n{"="*60}')
        print(f'总体测试结果统计 ({args.model})')
        print(f'{"="*60}')
        print(f'验证集统计:')
        print(f'  平均准确率: {summary_stats["val_stats"]["mean_accuracy"]:.4f} ± {summary_stats["val_stats"]["std_accuracy"]:.4f}')
        print(f'  平均F1分数: {summary_stats["val_stats"]["mean_f1"]:.4f} ± {summary_stats["val_stats"]["std_f1"]:.4f}')
        print(f'  平均AUC分数: {summary_stats["val_stats"]["mean_auc"]:.4f} ± {summary_stats["val_stats"]["std_auc"]:.4f}')
        print(f'  平均精确率: {summary_stats["val_stats"]["mean_precision"]:.4f} ± {summary_stats["val_stats"]["std_precision"]:.4f}')
        print(f'  平均召回率: {summary_stats["val_stats"]["mean_recall"]:.4f} ± {summary_stats["val_stats"]["std_recall"]:.4f}')
        print(f'\n各折验证集准确率: {[f"{acc:.4f}" for acc in val_accuracies]}')
        print(f'各折验证集F1分数: {[f"{f1:.4f}" for f1 in val_f1_scores]}')
        print(f'各折验证集AUC分数: {[f"{auc:.4f}" for auc in val_auc_scores]}')
        print(f'各折验证集精确率: {[f"{prec:.4f}" for prec in val_precisions]}')
        print(f'各折验证集召回率: {[f"{rec:.4f}" for rec in val_recalls]}')
        print(f'\n总体结果已保存到: {summary_file}')
        print(f'所有折汇总Excel文件已保存到: {summary_excel_path}')
        print(f'{"="*60}')
    else:
        print("没有找到任何可测试的模型文件！")

if __name__ == '__main__':
    main()