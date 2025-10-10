import torch
import torch.nn as nn
import torch.nn.functional as F


class UpsamplePixelShuffle(nn.Module):
    """PixelShuffle 上采样模块：先 1×1 卷积扩展通道，再 PixelShuffle，最后 BN+ReLU"""

    def __init__(self, in_ch, out_ch, scale=2):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch * (scale ** 2), kernel_size=1, bias=False)
        self.ps = nn.PixelShuffle(scale)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.ps(x)
        x = self.bn(x)
        return self.act(x)


class DeepLabV3Trim(nn.Module):
    def __init__(self,
                 in_channels=[96, 192, 384, 768],
                 num_classes=9,
                 norm_layer=nn.BatchNorm2d):
        super().__init__()

        # ---- ASPP on the deepest feature ----
        self.aspp = ASPP(in_channels=in_channels[3],
                         atrous_rates=[12, 24, 36],
                         norm_layer=norm_layer)

        # ---- Stage1: H/32→H/16 ----
        # 1) 上采样模块（256→256）
        self.up16 = UpsamplePixelShuffle(256, 256, scale=2)
        # 2) 降维 low-level 特征 c3: 384→48
        self.reduce16 = nn.Conv2d(in_channels[2], 48, kernel_size=1, bias=False)
        # 3) 拼接后细化：304→256
        self.decode16 = nn.Sequential(
            nn.Conv2d(256 + 48, 256, kernel_size=3, padding=1, bias=False),
            norm_layer(256), nn.ReLU(inplace=True),
        )

        # ---- Stage2: H/16→H/8 ----
        self.up8 = UpsamplePixelShuffle(256, 128, scale=2)
        self.reduce8 = nn.Conv2d(in_channels[1], 48, kernel_size=1, bias=False)
        self.decode8 = nn.Sequential(
            nn.Conv2d(128 + 48, 128, kernel_size=3, padding=1, bias=False),
            norm_layer(128), nn.ReLU(inplace=True),
        )

        # ---- Stage3: H/8→H/4 ----
        self.up4 = UpsamplePixelShuffle(128, 64, scale=2)
        self.reduce4 = nn.Conv2d(in_channels[0], 48, kernel_size=1, bias=False)
        self.decode4 = nn.Sequential(
            nn.Conv2d(64 + 48, 64, kernel_size=3, padding=1, bias=False),
            norm_layer(64), nn.ReLU(inplace=True),
        )

        # ---- 最终分类头 (H/4→H) ----
        self.classifier = nn.Sequential(
            nn.Conv2d(64, num_classes, kernel_size=1),
            nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False)
        )

    def forward(self, inputs):
        """
        low4:  (B,  96, H/4,  W/4)
        low8:  (B, 192, H/8,  W/8)
        low16: (B, 384, H/16, W/16)
        high32:(B, 768, H/32, W/32)
        """

        low4, low8, low16, high32 = inputs
        # ASPP
        x = self.aspp(high32)  # → (B,256,H/32,W/32)

        # Stage1: H/32 → H/16
        x = self.up16(x)  # → (B,256,H/16,W/16)
        l16 = self.reduce16(low16)  # → (B, 48,H/16,W/16)
        x = torch.cat([x, l16], dim=1)  # → (B,304,H/16,W/16)
        x = self.decode16(x)  # → (B,256,H/16,W/16)

        # Stage2: H/16 → H/8
        x = self.up8(x)  # → (B,128,H/8,W/8)
        l8 = self.reduce8(low8)  # → (B, 48,H/8,W/8)
        x = torch.cat([x, l8], dim=1)  # → (B,176,H/8,W/8)
        x = self.decode8(x)  # → (B,128,H/8,W/8)

        # Stage3: H/8 → H/4
        x = self.up4(x)  # → (B, 64,H/4,W/4)
        l4 = self.reduce4(low4)  # → (B, 48,H/4,W/4)
        x = torch.cat([x, l4], dim=1)  # → (B,112,H/4,W/4)
        x = self.decode4(x)  # → (B, 64,H/4,W/4)

        # 最终上采样回原始尺寸并分类
        out = self.classifier(x)  # → (B,num_classes,H,W)
        return out


class ASPPConv(nn.Module):
    def __init__(self, in_channels, out_channels, atrous_rate, norm_layer):
        super(ASPPConv, self).__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=atrous_rate, dilation=atrous_rate, bias=False),
            norm_layer(out_channels),
            nn.ReLU(True)
        )

    def forward(self, x):
        return self.block(x)


class AsppPooling(nn.Module):
    def __init__(self, in_channels, out_channels, norm_layer):
        super(AsppPooling, self).__init__()
        self.gap = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            norm_layer(out_channels),
            nn.ReLU(True)
        )

    def forward(self, x):
        size = x.size()[2:]
        pool = self.gap(x)
        out = F.interpolate(pool, size, mode='bilinear', align_corners=True)
        return out


class ASPP(nn.Module):
    def __init__(self, in_channels, atrous_rates, norm_layer):
        super(ASPP, self).__init__()
        out_channels = 256
        self.b0 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            norm_layer(out_channels),
            nn.ReLU(True)
        )

        rate1, rate2, rate3 = tuple(atrous_rates)
        self.b1 = ASPPConv(in_channels, out_channels, rate1, norm_layer)
        self.b2 = ASPPConv(in_channels, out_channels, rate2, norm_layer)
        self.b3 = ASPPConv(in_channels, out_channels, rate3, norm_layer)
        self.b4 = AsppPooling(in_channels, out_channels, norm_layer=norm_layer)

        self.project = nn.Sequential(
            nn.Conv2d(5 * out_channels, out_channels, 1, bias=False),
            norm_layer(out_channels),
            nn.ReLU(True),
            nn.Dropout(0.5)
        )

    def forward(self, x):
        feat1 = self.b0(x)
        feat2 = self.b1(x)
        feat3 = self.b2(x)
        feat4 = self.b3(x)
        feat5 = self.b4(x)
        x = torch.cat((feat1, feat2, feat3, feat4, feat5), dim=1)
        x = self.project(x)
        return x