import os
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms

class SegmentationDataset(Dataset):
    def __init__(self, data_dir, mode='train',size=512):
        self.data_dir = data_dir
        self.mode = mode

        self.img_paths, self.mask_paths = self.load_paths()
        self.resize512 = transforms.Resize((size, size))
        
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        self.augmentation = transforms.Compose(
            [
                transforms.GaussianBlur(3),
                transforms.RandomErasing(),
            ]
        )

    def load_paths(self):
        image_list = []
        mask_list = []
        # ALL = ['CoNSeP', 'CryoNuSeg', 'MoNuSAC', 'MoNuSeg2018', 'TNBC']
        for item in self.data_dir:
            if item == 'TNBC':
                if self.mode == 'train':
                    img_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'train folder', 'img')
                    mask_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'train folder', 'labelcol')
                    image_list.extend([os.path.join(img_dir, filename) for filename in os.listdir(img_dir)])
                    mask_list.extend([os.path.join(mask_dir, filename) for filename in os.listdir(mask_dir)])
                elif self.mode == 'val':
                    img_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'validation folder', 'img')        
                    mask_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'validation folder', 'labelcol')
                    image_list.extend([os.path.join(img_dir, filename) for filename in os.listdir(img_dir)])
                    mask_list.extend([os.path.join(mask_dir, filename) for filename in os.listdir(mask_dir)])
                else:
                    img_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'test folder', 'img')       
                    mask_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'test folder', 'labelcol')
                    image_list.extend([os.path.join(img_dir, filename) for filename in os.listdir(img_dir)])
                    mask_list.extend([os.path.join(mask_dir, filename) for filename in os.listdir(mask_dir)])
            elif item == 'CoNSeP':
                if self.mode == 'train':
                    img_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'Train', 'Images_cut')
                    mask_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'Train', 'mask_cut')
                    image_list.extend([os.path.join(img_dir, filename) for filename in os.listdir(img_dir)])
                    mask_list.extend([os.path.join(mask_dir, filename) for filename in os.listdir(mask_dir)])
                else:
                    img_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'Test', 'Images_cut')
                    mask_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'Test', 'mask_cut')
                    image_list.extend([os.path.join(img_dir, filename) for filename in os.listdir(img_dir)])
                    mask_list.extend([os.path.join(mask_dir, filename) for filename in os.listdir(mask_dir)])
            elif item == 'CryoNuSeg':
                if self.mode == 'train':
                    img_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'train', 'image')
                    mask_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'train', 'mask')
                    image_list.extend([os.path.join(img_dir, filename) for filename in os.listdir(img_dir)])
                    mask_list.extend([os.path.join(mask_dir, filename) for filename in os.listdir(mask_dir)])
                else:
                    img_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'test', 'image')
                    mask_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'test', 'mask')
                    image_list.extend([os.path.join(img_dir, filename) for filename in os.listdir(img_dir)])
                    mask_list.extend([os.path.join(mask_dir, filename) for filename in os.listdir(mask_dir)])
            elif item == 'MoNuSAC':
                if self.mode == 'train':
                    img_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'train', 'image')
                    mask_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'train', 'mask')
                    image_list.extend([os.path.join(img_dir, filename) for filename in os.listdir(img_dir)])
                    mask_list.extend([os.path.join(mask_dir, filename) for filename in os.listdir(mask_dir)])
                else:
                    img_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'test', 'image')
                    mask_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'test', 'mask')
                    image_list.extend([os.path.join(img_dir, filename) for filename in os.listdir(img_dir)])
                    mask_list.extend([os.path.join(mask_dir, filename) for filename in os.listdir(mask_dir)])
            elif item == 'MoNuSeg2018':
                if self.mode == 'train':
                    img_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'train', 'image_cut')
                    mask_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'train', 'mask_cut')
                    image_list.extend([os.path.join(img_dir, filename) for filename in os.listdir(img_dir)])
                    mask_list.extend([os.path.join(mask_dir, filename) for filename in os.listdir(mask_dir)])
                else:
                    img_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'test', 'image_cut')
                    mask_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'test', 'mask_cut')
                    image_list.extend([os.path.join(img_dir, filename) for filename in os.listdir(img_dir)])
                    mask_list.extend([os.path.join(mask_dir, filename) for filename in os.listdir(mask_dir)])
        
        print(len(image_list), len(mask_list))            
        image_list.sort()
        # # 遍历所有mask列表,移除文件名中的_mask字段
        # for i in range(len(mask_list)):
        #     filename = mask_list[i]
        #     if '_mask' in filename:
        #         new_filename = filename.replace('_mask', '')
        #         mask_list[i] = new_filename

        mask_list.sort()
        return image_list, mask_list

    # def load_paths(self):
    #     if self.mode == 'train':
    #         img_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', self.data_dir, 'train folder', 'img')
    #         mask_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', self.data_dir, 'train folder', 'labelcol')    
    #     elif self.mode == 'val':
    #         img_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', self.data_dir, 'validation folder', 'img')    
    #         mask_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', self.data_dir, 'validation folder', 'labelcol')
    #     else:
    #         img_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', self.data_dir, 'test folder', 'img')       
    #         mask_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', self.data_dir, 'test folder', 'labelcol')        

    #     img_paths = [os.path.join(img_dir, filename) for filename in os.listdir(img_dir)]
    #     mask_paths = [os.path.join(mask_dir, filename) for filename in os.listdir(mask_dir)]
    #     img_paths.sort()
    #     mask_paths.sort()
    #     return img_paths, mask_paths

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        mask_path = self.mask_paths[idx]

        # 获取不带扩展名的文件名进行比较
        img_name = os.path.splitext(img_path.split('/')[-1])[0]
        mask_name = os.path.splitext(mask_path.split('/')[-1])[0]
        assert img_name == mask_name, f'img:{img_path}, mask:{mask_path} Image and mask names do not match'

        img = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')

        img = self.resize512(img)
        img = self.to_tensor(img)
        if self.mode == 'train':
            img = self.augmentation(img)

        #img = self.normalize(img)
        mask = self.resize512(mask)

        mask = np.array(mask) / 255  # Convert to binary mask
        mask = self.to_tensor(mask)

        return {
            'image': img,
            'mask': mask,
        }


class SegmentationDataset_TNBC(Dataset):
    def __init__(self, data_dir, mode='train',size=512):
        self.data_dir = data_dir
        self.mode = mode

        self.img_paths, self.mask_paths = self.load_paths()
        self.resize512 = transforms.Resize((size, size))
        
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        self.augmentation = transforms.Compose(
            [
                transforms.GaussianBlur(3),
                transforms.RandomErasing(),
            ]
        )

    def load_paths(self):
        if self.mode == 'train':
            img_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', self.data_dir, 'train folder', 'img')
            mask_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', self.data_dir, 'train folder', 'labelcol')    
        elif self.mode == 'val':
            img_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', self.data_dir, 'validation folder', 'img')    
            mask_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', self.data_dir, 'validation folder', 'labelcol')
        else:
            img_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', self.data_dir, 'test folder', 'img')       
            mask_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', self.data_dir, 'test folder', 'labelcol')        

        img_paths = [os.path.join(img_dir, filename) for filename in os.listdir(img_dir)]
        mask_paths = [os.path.join(mask_dir, filename) for filename in os.listdir(mask_dir)]
        img_paths.sort()
        mask_paths.sort()
        return img_paths, mask_paths

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        mask_path = self.mask_paths[idx]

        assert img_path.split('/')[-1] == mask_path.split('/')[-1], f'img:{img_path}, mask:{mask_path}Image and mask names do not match'

        img = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')

        img = self.resize512(img)
        img = self.to_tensor(img)
        if self.mode == 'train':
            img = self.augmentation(img)

        #img = self.normalize(img)
        mask = self.resize512(mask)

        mask = np.array(mask) / 255  # Convert to binary mask
        mask = self.to_tensor(mask)

        return {
            'image': img,
            'mask': mask,
        }