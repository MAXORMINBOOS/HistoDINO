import os
from PIL import Image
import numpy as np
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from compare_model.stain_mixup.stain_mixup.utils import get_stain_matrix
from compare_model.stain_mixup.stain_mixup.augment import stain_mixup
import random

class SegmentationDataset_mixup(Dataset):
    def __init__(self, data_dir, mode='train',size=512, target_img=None):
        self.data_dir = data_dir
        self.mode = mode
        self.target_img = target_img

        self.img_paths, self.mask_paths = self.load_paths()
        self.resize512 = transforms.Resize((size, size))
        
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        # self.augmentation = 
        # 规范化 target_img：支持目录或路径列表，过滤非图像/不存在文件
        if isinstance(self.target_img, (list, tuple)):
            self.target_img = [p for p in self.target_img if isinstance(p, str) and os.path.exists(p) and is_image_file(p)]
        elif isinstance(self.target_img, str) and os.path.isdir(self.target_img):
            self.target_img = [
                os.path.join(self.target_img, f)
                for f in os.listdir(self.target_img)
                if is_image_file(f)
            ]

    def load_paths(self):
        image_list = []
        mask_list = []
        # ALL = ['CoNSeP', 'CryoNuSeg', 'MoNuSAC', 'MoNuSeg2018', 'TNBC']
        for item in self.data_dir:
            if item == 'TNBC':
                if self.mode == 'train':
                    img_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'train folder', 'img')
                    mask_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'train folder', 'labelcol')
                    image_list.extend([os.path.join(img_dir, filename) for filename in os.listdir(img_dir) if is_image_file(filename)])
                    mask_list.extend([os.path.join(mask_dir, filename) for filename in os.listdir(mask_dir) if is_image_file(filename)])
                elif self.mode == 'val':
                    img_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'validation folder', 'img')        
                    mask_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'validation folder', 'labelcol')
                    image_list.extend([os.path.join(img_dir, filename) for filename in os.listdir(img_dir) if is_image_file(filename)])
                    mask_list.extend([os.path.join(mask_dir, filename) for filename in os.listdir(mask_dir) if is_image_file(filename)])
                else:
                    img_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'test folder', 'img')       
                    mask_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'test folder', 'labelcol')
                    image_list.extend([os.path.join(img_dir, filename) for filename in os.listdir(img_dir) if is_image_file(filename)])
                    mask_list.extend([os.path.join(mask_dir, filename) for filename in os.listdir(mask_dir) if is_image_file(filename)])
            elif item == 'CoNSeP':
                if self.mode == 'train':
                    img_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'Train', 'Images_cut')
                    mask_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'Train', 'mask_cut')
                    image_list.extend([os.path.join(img_dir, filename) for filename in os.listdir(img_dir) if is_image_file(filename)])
                    mask_list.extend([os.path.join(mask_dir, filename) for filename in os.listdir(mask_dir) if is_image_file(filename)])
                else:
                    img_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'Test', 'Images_cut')
                    mask_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'Test', 'mask_cut')
                    image_list.extend([os.path.join(img_dir, filename) for filename in os.listdir(img_dir) if is_image_file(filename)])
                    mask_list.extend([os.path.join(mask_dir, filename) for filename in os.listdir(mask_dir) if is_image_file(filename)])
            elif item == 'CryoNuSeg':
                if self.mode == 'train':
                    img_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'train', 'image')
                    mask_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'train', 'mask')
                    image_list.extend([os.path.join(img_dir, filename) for filename in os.listdir(img_dir) if is_image_file(filename)])
                    mask_list.extend([os.path.join(mask_dir, filename) for filename in os.listdir(mask_dir) if is_image_file(filename)])
                else:
                    img_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'test', 'image')
                    mask_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'test', 'mask')
                    image_list.extend([os.path.join(img_dir, filename) for filename in os.listdir(img_dir) if is_image_file(filename)])
                    mask_list.extend([os.path.join(mask_dir, filename) for filename in os.listdir(mask_dir) if is_image_file(filename)])
            elif item == 'MoNuSAC':
                if self.mode == 'train':
                    img_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'train', 'image')
                    mask_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'train', 'mask')
                    image_list.extend([os.path.join(img_dir, filename) for filename in os.listdir(img_dir) if is_image_file(filename)])
                    mask_list.extend([os.path.join(mask_dir, filename) for filename in os.listdir(mask_dir) if is_image_file(filename)])
                else:
                    img_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'test', 'image')
                    mask_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'test', 'mask')
                    image_list.extend([os.path.join(img_dir, filename) for filename in os.listdir(img_dir) if is_image_file(filename)])
                    mask_list.extend([os.path.join(mask_dir, filename) for filename in os.listdir(mask_dir) if is_image_file(filename)])
            elif item == 'MoNuSeg2018':
                if self.mode == 'train':
                    img_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'train', 'image_cut')
                    mask_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'train', 'mask_cut')
                    image_list.extend([os.path.join(img_dir, filename) for filename in os.listdir(img_dir) if is_image_file(filename)])
                    mask_list.extend([os.path.join(mask_dir, filename) for filename in os.listdir(mask_dir) if is_image_file(filename)])
                else:
                    img_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'test', 'image_cut')
                    mask_dir = os.path.join('/root/autodl-tmp/Path_dinov3/dataset', item, 'test', 'mask_cut')
                    image_list.extend([os.path.join(img_dir, filename) for filename in os.listdir(img_dir) if is_image_file(filename)])
                    mask_list.extend([os.path.join(mask_dir, filename) for filename in os.listdir(mask_dir) if is_image_file(filename)])

        image_list.sort()

        mask_list.sort()
        return image_list, mask_list

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        mask_path = self.mask_paths[idx]

        img_name = os.path.splitext(img_path.split('/')[-1])[0]
        mask_name = os.path.splitext(mask_path.split('/')[-1])[0]
        assert img_name == mask_name, f'img:{img_path}, mask:{mask_path} Image and mask names do not match'

        img = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')
        # 随机生成一个0-1之间的值，用于决定是否进行增强
        random_value = random.random()
        if self.mode == 'train' and self.target_img and len(self.target_img) > 0 and random_value > 0.7:
            # 先转 numpy，再估计染色并做 mixup
            src_np = np.asarray(img)
            source_stain_matrix = get_stain_matrix(src_np)

            target_img_path = random.choice(self.target_img)
            tgt_np = np.asarray(Image.open(target_img_path).convert('RGB'))
            target_stain_matrix = get_stain_matrix(tgt_np)

            aug_np = stain_mixup(src_np, source_stain_matrix, target_stain_matrix)
            img = Image.fromarray(aug_np)

        img = self.resize512(img)
        img = self.to_tensor(img)

        #img = self.normalize(img)
        mask = self.resize512(mask)

        mask = np.array(mask) / 255  # Convert to binary mask
        mask = self.to_tensor(mask)

        return {
            'image': img,
            'mask': mask,
        }


VALID_IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}

def is_image_file(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in VALID_IMAGE_EXTS