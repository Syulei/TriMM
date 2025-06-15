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



class MultiScaleConvBlockv0(nn.Module):
    def __init__(self, in_channels, out_channels, dilation=1):
        super().__init__()
        # 1x1 卷积用于通道混合，之后添加非线性激活
        self.conv1 = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.act = nn.GELU()

        # 深度卷积分支：conv3 和 conv5，均加入 dilation 参数
        # 对于3×3卷积，padding 设置为 dilation
        self.conv3 = nn.Conv2d(
            in_channels, in_channels, kernel_size=3,
            dilation=dilation, padding=dilation, groups=in_channels
        )
        # 对于5×5卷积，padding 设置为 dilation * 2（因为 (5-1)/2 = 2）
        self.conv5 = nn.Conv2d(
            in_channels, in_channels, kernel_size=5,
            dilation=dilation, padding=dilation * 2, groups=in_channels
        )

        # 多尺度融合策略：将两个分支的输出拼接后，再用 1x1 卷积融合
        self.fuse_conv = nn.Conv2d(in_channels * 2, in_channels, kernel_size=1)
        self.fuse_act = nn.GELU()

        # 在多尺度融合之后增加一次全连接层
        # 这里我们对每个空间位置的通道向量进行全连接变换
        self.fc = nn.Linear(in_channels, in_channels)

        # 空间注意力模块：基于大卷积核获取全局空间信息，使用 BatchNorm2d 和 ReLU 进行进一步激活
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 4, kernel_size=7, padding=3),
            nn.BatchNorm2d(in_channels // 4),
            nn.ReLU(),
            nn.Conv2d(in_channels // 4, in_channels, kernel_size=7, padding=3),
            nn.Sigmoid()
        )

        # 用 BatchNorm2d 替换 LayerNorm，用于规范化卷积特征
        self.norm = nn.BatchNorm2d(in_channels)

    def forward(self, x):
        # 保存残差连接信息
        shortcut = x

        # 通道混合：1x1卷积加非线性激活
        x = self.conv1(x)
        x = self.act(x)

        # 两个多尺度分支：深度卷积
        x3 = self.conv3(x)
        x5 = self.conv5(x)

        # 多尺度特征融合：拼接后利用 1x1 卷积融合，并进行非线性激活
        x_cat = torch.cat([x3, x5], dim=1)
        x_fused = self.fuse_conv(x_cat)
        x_fused = self.fuse_act(x_fused)

        # 增加全连接层，用于进一步提取和整合局部特征
        # 对每个空间位置都应用全连接层（先转换为 [B, H, W, C] 形式再处理）
        B, C, H, W = x_fused.shape
        x_fc = x_fused.permute(0, 2, 3, 1)  # 转换为 [B, H, W, C]
        x_fc = self.fc(x_fc)
        x_fc = self.act(x_fc)
        x_fc = x_fc.permute(0, 3, 1, 2)  # 还原为 [B, C, H, W]

        # 空间注意力模块：为每个空间位置赋予不同权重
        attn = self.spatial_attn(x_fc)
        x_attn = x_fc * attn

        # 批归一化，适合卷积特征
        x_norm = self.norm(x_attn)

        # 残差连接：保证特征与初始输入良好结合
        out = x_norm + shortcut

        return out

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
        # conv1 用于通道混合，同时设置 stride=2 实现初步下采样
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=2, bias=False)
        self.act = nn.GELU()

        # 深度卷积分支：注意这里 out_channels 已经可能不等于 in_channels
        # 因此如果需要保持通道一致，可能需要先把 conv1 结果作为统一输入
        # 假定 conv3 与 conv5 的输入通道为 out_channels
        self.conv3 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               dilation=dilation, padding=dilation, groups=out_channels, bias=False)
        self.conv5 = nn.Conv2d(out_channels, out_channels, kernel_size=5,
                               dilation=dilation, padding=dilation * 2, groups=out_channels, bias=False)

        # 多尺度融合：采用拼接，然后用1x1卷积压缩通道，不需要再下采样，这里用 stride=1
        self.fuse_conv = nn.Conv2d(out_channels * 2, out_channels, kernel_size=1, bias=False)
        self.fuse_act = nn.GELU()

        # 全连接层，同样用于每个空间位置上的特征交互
        self.fc = nn.Linear(out_channels, out_channels)

        # 空间注意力模块保持不变
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(out_channels, out_channels // 4, kernel_size=7, padding=3),
            nn.BatchNorm2d(out_channels // 4),
            nn.ReLU(),
            nn.Conv2d(out_channels // 4, out_channels, kernel_size=7, padding=3),
            nn.Sigmoid()
        )

        # 用 BatchNorm2d 归一化
        self.norm = nn.BatchNorm2d(out_channels)

        # 残差分支的下采样，为保证尺寸匹配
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
        # 初始大核卷积：7×7 卷积，stride=2，padding=3，
        # 用于初步提取特征并下采样到1/2
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act = nn.GELU()

        # 最大池化层：3×3 最大池化，stride=2，padding=1，将尺寸再下采样 2 倍（整体 4 倍）
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # 多尺度分支：
        # 注意这里多尺度分支处理时，不再做下采样，保持输入尺寸
        self.conv3 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               dilation=dilation, padding=dilation, groups=out_channels, bias=False)
        self.conv5 = nn.Conv2d(out_channels, out_channels, kernel_size=5,
                               dilation=dilation, padding=dilation * 2, groups=out_channels, bias=False)
        # 多尺度融合：拼接两分支，再用 1×1 卷积压缩通道
        self.fuse_conv = nn.Conv2d(out_channels * 2, out_channels, kernel_size=1, bias=False)
        self.fuse_act = nn.GELU()

        # 全连接层：对每个空间位置的通道向量进行交互
        self.fc = nn.Linear(out_channels, out_channels)

        # 空间注意力模块：增强局部空间信息
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(out_channels, out_channels // 4, kernel_size=7, padding=3),
            nn.BatchNorm2d(out_channels // 4),
            nn.ReLU(),
            nn.Conv2d(out_channels // 4, out_channels, kernel_size=7, padding=3),
            nn.Sigmoid()
        )

        # 最后归一化：使用 BatchNorm2d
        self.norm = nn.BatchNorm2d(out_channels)

        # 残差分支：对输入进行 4 倍下采样，以匹配主分支
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=4, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        # 残差分支：对原输入进行下采样
        shortcut = self.downsample(x)

        # 主分支：先大核卷积，再池化，实现 4 倍下采样
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.act(x)
        x = self.pool(x)  # 此时尺寸降低为原来的 1/4

        # 多尺度分支：分别进行 3×3 和 5×5 的深度卷积（不再下采样）
        x3 = self.conv3(x)
        x5 = self.conv5(x)

        # 拼接融合多尺度特征，并用 1×1 卷积融合
        x_cat = torch.cat([x3, x5], dim=1)
        x_fused = self.fuse_conv(x_cat)
        x_fused = self.fuse_act(x_fused)

        # 全连接层对每个空间位置进行处理
        B, C, H, W = x_fused.shape
        x_fc = x_fused.permute(0, 2, 3, 1)  # [B, H, W, C]
        x_fc = self.fc(x_fc)
        x_fc = self.act(x_fc)
        x_fc = x_fc.permute(0, 3, 1, 2)  # 恢复为 [B, C, H, W]

        # 空间注意力模块
        attn = self.spatial_attn(x_fc)
        x_attn = x_fc * attn

        # 归一化
        x_norm = self.norm(x_attn)

        # 加上残差
        out = x_norm + shortcut
        return out.permute(0, 2, 3, 1).contiguous()


# 使用示例
if __name__ == "__main__":
    # 输入尺寸 640 x 480, 输入通道例如 96
    x = torch.randn(1, 96, 480, 640)
    model = MultiScaleConvBlock(in_channels=96, out_channels=192, dilation=2)
    out = model(x)
    print("输出尺寸：", out.shape)
