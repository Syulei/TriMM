import torch
import torch.nn as nn

class MultiScaleConvBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.conv3 = nn.Conv2d(in_channels, in_channels, kernel_size=3,
                               padding=1, groups=in_channels)
        self.conv5 = nn.Conv2d(in_channels, in_channels, kernel_size=5,
                               padding=2, groups=in_channels)
        self.attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // 4, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(in_channels // 4, in_channels, kernel_size=1),
            nn.Sigmoid()
        )
        self.norm = nn.LayerNorm(in_channels)

    def forward(self, x):
        shortcut = x
        x = self.conv1(x)
        x = self.conv3(x) + self.conv5(x)  # 多尺度特征融合
        attn = self.attn(x)
        x = x * attn  # 通道注意力重校准
        x = self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return x + shortcut