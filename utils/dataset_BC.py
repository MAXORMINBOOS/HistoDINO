import os
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms

class Dataset_BC(Dataset):
    """基础数据集类"""
    def __init__(self, data_path=None, mode='train'):
        """
        初始化数据集
        Args:
            data_path: 数据路径
            mode: 模式（train/val/test）
        """
        self.data_path = data_path
        self.mode = mode
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.augmentation = transforms.Compose(
            [
                transforms.GaussianBlur(3),
                transforms.RandomErasing(),
            ]
        )

        # 初始化存储列表
        self.imgs = []
        self.labels = []
        self.class_to_idx = {}
        
        if data_path and os.path.isdir(data_path):
            self._load_data()
        else:
            print(f"警告：数据目录无效或未设置：{data_path}")
    
    def _load_data(self):
        """加载数据路径和标签"""
        # 扫描子文件夹作为类别
        classes = sorted([d for d in os.listdir(self.data_path)
                          if os.path.isdir(os.path.join(self.data_path, d))])
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(classes)}
        
        self.imgs = []
        self.labels = []
        valid_exts = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')
        
        for cls in classes:
            cls_dir = os.path.join(self.data_path, cls)
            for file in os.listdir(cls_dir):
                fpath = os.path.join(cls_dir, file)
                if os.path.isfile(fpath) and file.lower().endswith(valid_exts):
                    self.imgs.append(fpath)
                    self.labels.append(self.class_to_idx[cls])
        
        if len(self.imgs) == 0:
            print(f"警告：在 {self.data_path} 下未找到任何图片。")

    def __len__(self):
        """返回数据集大小"""
        return len(self.imgs)
    
    def __getitem__(self, idx):
        """
        获取单个数据样本
        Args:
            idx: 数据索引
        Returns:
            sample: 图像张量
            label: 整型类别索引
        """
        img_path = self.imgs[idx]
        label = self.labels[idx]  # 已是整型索引
        
        # 读取图像并转换为 RGB
        img = Image.open(img_path).convert('RGB')
        
        # 应用变换
        if self.transform:
            img = self.transform(img)

        # if self.mode == 'train':
        #     img = self.augmentation(img)
        
        # 确保标签是 LongTensor
        label = torch.tensor(label, dtype=torch.long)
        
        return img, label
