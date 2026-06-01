import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        """
        Focal Loss implementation for addressing class imbalance
        alpha: weighting factor for rare class (default: 1)
        gamma: focusing parameter (default: 2)
        reduction: 'mean', 'sum' or 'none'
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        
    def forward(self, pred, target):
        # Apply sigmoid to get probabilities
        pred_sigmoid = torch.sigmoid(pred)
        
        # Calculate binary cross entropy
        bce_loss = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        
        # Calculate pt
        pt = torch.where(target == 1, pred_sigmoid, 1 - pred_sigmoid)
        
        # Calculate focal loss
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class DiceFocalLoss(nn.Module):
    def __init__(self, dice_weight=0.5, focal_weight=0.5, alpha=1, gamma=2, smooth=1.0):
        """
        Combined Dice Loss + Focal Loss
        dice_weight: weight for dice loss component
        focal_weight: weight for focal loss component
        alpha: focal loss alpha parameter
        gamma: focal loss gamma parameter
        smooth: dice loss smooth parameter
        """
        super(DiceFocalLoss, self).__init__()
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight
        self.dice_loss = DiceLoss(smooth=smooth)
        self.focal_loss = FocalLoss(alpha=alpha, gamma=gamma)
        
    def forward(self, pred, target):
        dice = self.dice_loss(pred, target)
        focal = self.focal_loss(pred, target)
        
        total_loss = self.dice_weight * dice + self.focal_weight * focal
        return total_loss

class UNetLoss(nn.Module):
    def __init__(self, dice_weights=None):
        """
        # 初始化UNet损失函数
        # weights: 各损失项的权重，默认为None时所有权重相等
        """
        super(UNetLoss, self).__init__()
        self.dice_weights = dice_weights
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.dice_loss = DiceLoss()
        self.iou_loss = IoULoss()  # Add missing iou_loss initialization
        
    def forward(self, pred, target):
        """
        # 计算总损失
        # pred: 模型预测输出
        # target: 真实标签
        """
        bce = self.bce_loss(pred, target)
        dice = self.dice_loss(pred, target)
        iou = self.iou_loss(pred, target)
        
        if self.dice_weights is not None:
            total_loss = (1-self.dice_weights) * iou + self.dice_weights * dice
        else:
            total_loss = bce + dice
            
        return total_loss

class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        """
        # 初始化Dice损失
        # smooth: 平滑项，防止分母为0
        """
        super(DiceLoss, self).__init__()
        self.smooth = smooth
        
    def forward(self, pred, target):
        """
        # 计算Dice损失
        # pred: 模型预测输出
        # target: 真实标签
        """
        pred = torch.sigmoid(pred)
        
        # 将预测值和目标值展平
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)
        
        # 计算交集和并集
        intersection = (pred_flat * target_flat).sum()
        union = pred_flat.sum() + target_flat.sum()
        
        # 计算Dice系数
        # 分子分母同时加入平滑项以防止除0
        dice = (2. * intersection + self.smooth) / (union + self.smooth)
        
        # 对每个batch取平均
        dice = dice.mean()
        
        return 1 - dice

class IoULoss(nn.Module):
    def __init__(self, smooth=1.0):
        super(IoULoss, self).__init__()
        self.smooth = smooth
        
    def forward(self, pred, target):
        pred = torch.sigmoid(pred)
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)
        
        intersection = (pred_flat * target_flat).sum()
        union = pred_flat.sum() + target_flat.sum() - intersection
        
        iou = (intersection + self.smooth) / (union + self.smooth)
        return 1 - iou

def get_criterion(loss_type='dice_focal', **kwargs):
    """
    Get loss function based on type
    loss_type: 'dice_focal', 'unet', 'dice', 'focal'
    **kwargs: additional parameters for loss functions
    """
    if loss_type == 'dice_focal':
        return DiceFocalLoss(
            dice_weight=kwargs.get('dice_weight', 0.5),
            focal_weight=kwargs.get('focal_weight', 0.5),
            alpha=kwargs.get('alpha', 1),
            gamma=kwargs.get('gamma', 2),
            smooth=kwargs.get('smooth', 1.0)
        )
    elif loss_type == 'unet':
        return UNetLoss(dice_weights=kwargs.get('dice_weights', None))
    elif loss_type == 'dice':
        return DiceLoss(smooth=kwargs.get('smooth', 1.0))
    elif loss_type == 'focal':
        return FocalLoss(
            alpha=kwargs.get('alpha', 1),
            gamma=kwargs.get('gamma', 2),
            reduction=kwargs.get('reduction', 'mean')
        )
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")
