import torch
import torch.nn as nn



class MultiScaleBlocks(nn.Module):
    def __init__(self, num_blocks=4, in_channels=[], out_channels=[], dilations=1):
        super().__init__()
        self.conv_blocks = nn.ModuleList()
        for i in range(0, num_blocks):
            if i == 0:
                self.conv_blocks.append(MultiScaleConvBlock4x(in_channels[i], out_channels[i], dilation=dilations))
                continue
            self.conv_blocks.append(MultiScaleConvBlock(in_channels[i], out_channels[i], dilation=dilations))



class MultiScaleConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dilation=1):
        super().__init__()

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=2, bias=False)
        self.act = nn.GELU()

        self.conv3 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               dilation=dilation, padding=dilation, groups=out_channels, bias=False)
        self.conv5 = nn.Conv2d(out_channels, out_channels, kernel_size=5,
                               dilation=dilation, padding=dilation * 2, groups=out_channels, bias=False)

        self.fuse_conv = nn.Conv2d(out_channels * 2, out_channels, kernel_size=1, bias=False)
        self.fuse_act = nn.GELU()

        self.fc = nn.Linear(out_channels, out_channels)

        self.spatial_attn = nn.Sequential(
            nn.Conv2d(out_channels, out_channels // 4, kernel_size=7, padding=3),
            nn.BatchNorm2d(out_channels // 4),
            nn.ReLU(),
            nn.Conv2d(out_channels // 4, out_channels, kernel_size=7, padding=3),
            nn.Sigmoid()
        )

        self.norm = nn.BatchNorm2d(out_channels)

        self.downsample = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=2, bias=False)

    def forward(self, x):
        B, C, H, W = x.shape
        # shortcut 通过下采样分支调整尺寸
        shortcut = self.downsample(x)

        # 主分支：conv1 下采样并混合通道
        x = self.conv1(x)
        x = self.act(x)

        # 多尺度分支
        x3 = self.conv3(x)
        x5 = self.conv5(x)

        # 融合：拼接、1x1卷积融合、激活
        x_cat = torch.cat([x3, x5], dim=1)
        x_fused = self.fuse_conv(x_cat)
        x_fused = self.fuse_act(x_fused)

        # 全连接层处理，每个空间位置独立处理
        # B, C, H, W = x_fused.shape
        x_fc = x_fused.permute(0, 2, 3, 1)
        x_fc = self.fc(x_fc)
        x_fc = self.act(x_fc)
        x_fc = x_fc.permute(0, 3, 1, 2)

        # 空间注意力
        attn = self.spatial_attn(x_fc)
        x_attn = x_fc * attn

        # 归一化
        x_norm = self.norm(x_attn)

        # 残差连接
        out = x_norm + shortcut
        if out.shape[2] != H //2 or out.shape[3] != W // 2:
            out = out[:, :, :(H // 2), :(W // 2)]
        return out.permute(0, 2, 3, 1).contiguous()


class MultiScaleConvBlock4x(nn.Module):
    def __init__(self, in_channels, out_channels, dilation=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act = nn.GELU()

        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.conv3 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               dilation=dilation, padding=dilation, groups=out_channels, bias=False)
        self.conv5 = nn.Conv2d(out_channels, out_channels, kernel_size=5,
                               dilation=dilation, padding=dilation * 2, groups=out_channels, bias=False)

        self.fuse_conv = nn.Conv2d(out_channels * 2, out_channels, kernel_size=1, bias=False)
        self.fuse_act = nn.GELU()

        self.fc = nn.Linear(out_channels, out_channels)

        self.spatial_attn = nn.Sequential(
            nn.Conv2d(out_channels, out_channels // 4, kernel_size=7, padding=3),
            nn.BatchNorm2d(out_channels // 4),
            nn.ReLU(),
            nn.Conv2d(out_channels // 4, out_channels, kernel_size=7, padding=3),
            nn.Sigmoid()
        )

        self.norm = nn.BatchNorm2d(out_channels)

        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=4, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        shortcut = self.downsample(x)

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.act(x)
        x = self.pool(x)

        x3 = self.conv3(x)
        x5 = self.conv5(x)

        x_cat = torch.cat([x3, x5], dim=1)
        x_fused = self.fuse_conv(x_cat)
        x_fused = self.fuse_act(x_fused)

        B, C, H, W = x_fused.shape
        x_fc = x_fused.permute(0, 2, 3, 1)  # [B, H, W, C]
        x_fc = self.fc(x_fc)
        x_fc = self.act(x_fc)
        x_fc = x_fc.permute(0, 3, 1, 2)

        attn = self.spatial_attn(x_fc)
        x_attn = x_fc * attn

        x_norm = self.norm(x_attn)

        out = x_norm + shortcut
        return out.permute(0, 2, 3, 1).contiguous()


if __name__ == "__main__":
    x = torch.randn(1, 96, 480, 640)
    model = MultiScaleConvBlock(in_channels=96, out_channels=192, dilation=2)
    out = model(x)
    print("Output size：", out.shape)
