import torch
import torch.nn as nn

class DoubleConv(nn.Module):
    """双重卷积模块"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1):
        super().__init__()
        
        # 下采样路径
        self.down_conv1 = DoubleConv(in_channels, 64)
        self.down_conv2 = DoubleConv(64, 128)
        self.down_conv3 = DoubleConv(128, 256)
        self.down_conv4 = DoubleConv(256, 512)
        self.down_conv5 = DoubleConv(512, 1024)
        
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # 上采样路径
        self.up_trans1 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.up_conv1 = DoubleConv(1024, 512)
        
        self.up_trans2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.up_conv2 = DoubleConv(512, 256)
        
        self.up_trans3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.up_conv3 = DoubleConv(256, 128)
        
        self.up_trans4 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.up_conv4 = DoubleConv(128, 64)
        
        self.final_conv = nn.Conv2d(64, out_channels, kernel_size=1)
        self._init_trainable_params()
    def forward(self, x):
        # 下采样路径
        x1 = self.down_conv1(x)
        x2 = self.maxpool(x1)
        
        x3 = self.down_conv2(x2)
        x4 = self.maxpool(x3)
        
        x5 = self.down_conv3(x4)
        x6 = self.maxpool(x5)
        
        x7 = self.down_conv4(x6)
        x8 = self.maxpool(x7)
        
        x9 = self.down_conv5(x8)
        
        # 上采样路径
        x = self.up_trans1(x9)
        x = torch.cat([x7, x], dim=1)
        x = self.up_conv1(x)
        
        x = self.up_trans2(x)
        x = torch.cat([x5, x], dim=1)
        x = self.up_conv2(x)
        
        x = self.up_trans3(x)
        x = torch.cat([x3, x], dim=1)
        x = self.up_conv3(x)
        
        x = self.up_trans4(x)
        x = torch.cat([x1, x], dim=1)
        x = self.up_conv4(x)
        
        x = self.final_conv(x)
        return x

    def _init_trainable_params(self):
            from torch import nn as _nn
            for m in self.modules():
                if isinstance(m, (_nn.Conv2d, _nn.ConvTranspose2d)):
                    if m.weight is not None and m.weight.requires_grad:
                        _nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                    if m.bias is not None and m.bias.requires_grad:
                        _nn.init.zeros_(m.bias)

                elif isinstance(m, _nn.BatchNorm2d):
                    if m.weight is not None and m.weight.requires_grad:
                        _nn.init.ones_(m.weight)
                    if m.bias is not None and m.bias.requires_grad:
                        _nn.init.zeros_(m.bias)    
