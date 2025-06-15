from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial

from timm.models.layers import DropPath, to_2tuple, trunc_normal_

from .Wmamba.WavMamba import WavMamba
from ..net_utils import FeatureFusionModule as FFM
from ..net_utils import FeatureRectifyModule as FRM
import math
import time
from engine.logger import get_logger
from models.encoders.vmamba import VSSM, Backbone_VSSM, CrossMambaFusionBlock, ConcatMambaFusionBlock
from .conv_module import MultiScaleBlocks
from . import MultiScaleConvBlock4x

logger = get_logger()


class RGBXTransformer(nn.Module):
    def __init__(self,
                 num_classes=1000,
                 norm_layer=nn.LayerNorm,
                 depths=[2, 2, 27, 2],  # [2,2,27,2] for vmamba small
                 dims=96,
                 pretrained=None,
                 mlp_ratio=4.0,
                 downsample_version='v1',
                 ape=False,
                 img_size=[480, 640],
                 patch_size=4,
                 drop_path_rate=0.2,
                 **kwargs):
        super().__init__()

        self.ape = ape

        self.vssm = VSSM(patch_size=4, in_chans=3, num_classes=1000,
                 depths=[2, 2, 5, 2], dims=[96, 192, 384, 768],
                 d_state=16, ssm_ratio=2.0, attn_drop_rate=0.,
                 drop_rate=0., drop_path_rate=0.1, mlp_ratio=4.0,
                 patch_norm=True, norm_layer=nn.LayerNorm,
                 downsample_version = "v2",
                 use_checkpoint=False,
                 **kwargs,
        )

        self.cross_mamba = nn.ModuleList(
            CrossMambaFusionBlock(
                hidden_dim=dims * (2 ** i),
                mlp_ratio=0.0,
                d_state=4,
            ) for i in range(4)
        )
        self.channel_attn_mamba = nn.ModuleList(
            ConcatMambaFusionBlock(
                hidden_dim=dims * (2 ** i),
                mlp_ratio=0.0,
                d_state=4,
            ) for i in range(4)
        )

        self.cross_downsample = nn.ModuleList(
            self.make_downsample(dim_in=dims * (2 ** i), dim_out=dims * (2 ** (i + 1))) for i in range(4)
        )

        self.wavmamba = WavMamba(inp_channels=3, out_channels=3, dim=96, num_blocks=[2, 3, 4],
                     heads=[1, 2, 4, 8], ffn_expansion_factor=2.66, bias=False,
                     LayerNorm_type='WithBias', attention=True, skip=False
        )

        self.vssm_d = VSSM(patch_size=4, in_chans=3, num_classes=1000,
                 depths=[2, 2, 5, 2], dims=[96, 192, 384, 768],
                 d_state=16, ssm_ratio=2.0, attn_drop_rate=0.,
                 drop_rate=0., drop_path_rate=0.1, mlp_ratio=4.0,
                 patch_norm=True, norm_layer=nn.LayerNorm,
                 downsample_version = "v2",
                 use_checkpoint=False,
                 **kwargs,
        )

        self.multiscale_blocks = MultiScaleBlocks(num_blocks=4, in_channels=[3, 96, 192, 384],
                                                  out_channels=[96, 192, 384, 768], dilations=1)

        self.multiscale_block_e = MultiScaleConvBlock4x(in_channels=3, out_channels=96, dilation=1)
        self.multiscale_block_d = MultiScaleConvBlock4x(in_channels=3, out_channels=96, dilation=1)


    def forward_features(self, x_rgb, x_e, x_d):
        """
        x_rgb: B x C x H x W
        """
        B = x_rgb.shape[0]
        outs_fused = []

        # outs_rgb = self.vssm(x_rgb)  # B x C x H x W
        # outs_x = self.vssm(x_e)  # B x C x H x W
        # outs_d = self.vssm(x_d)
        # outs_x = self.wavmamba(x_e)

        ####RGB branch conv_block replace starts here
        # rgb_patch_embed = self.vssm.patch_embed(x_rgb)
        rgb_patch_embed = self.multiscale_blocks.conv_blocks[0](x_rgb)


        # d_patch_embed = self.vssm_d.patch_embed(x_d)
        d_patch_embed = self.multiscale_block_d(x_d)

        illu_x, illu_emap = self.wavmamba.estimator(x_e)
        x_e = x_e * illu_emap + x_e
        # e_patch_embed = self.wavmamba.patch_embed(x_e)
        e_patch_embed = self.multiscale_block_e(x_e)

        # for i in range(4):
        # out_rgb0 = self.vssm.layers[0](rgb_patch_embed)
        rgb_layer0 = self.layer_forward(layer=self.vssm.layers[0], x=rgb_patch_embed)

        # out_d0 = self.vssm_d.layers[0](d_patch_embed)
        # out_d0n = self.vssm_d.layers[0].norm_layer(out_d0)
        d_layer0 = self.layer_forward(layer=self.vssm_d.layers[0], x=d_patch_embed)

        e_layer0 = self.layer_forward(layer=self.wavmamba.wave_mamba[0], x=e_patch_embed.permute(0, 3, 1, 2).contiguous())
        # out_x0n self.wavmamba.wave_mamba[0]

        cross_rgb_0, cross_e_0, cross_d_0 = self.cross_mamba[0](rgb_layer0, e_layer0, d_layer0)
        x_fuse_0 = self.channel_attn_mamba[0](cross_rgb_0,
                                              cross_e_0,
                                              cross_d_0)
        # x_fuse_0d = self.cross_downsample[0](x_fuse_0)

        out_rgb0n, out_d0n, out_e0n = rgb_layer0 + x_fuse_0, d_layer0 + x_fuse_0, e_layer0 + x_fuse_0
        # out_rgb0n = self.layer_downsample(layer=self.vssm.layers[0], x=out_rgb0n)
        out_rgb0n = self.multiscale_blocks.conv_blocks[1](out_rgb0n.permute(0, 3, 1, 2).contiguous())
        out_d0n = self.layer_downsample(layer=self.vssm_d.layers[0], x=out_d0n)
        out_e0n = self.layer_downsample(layer=self.wavmamba.wave_mamba[0], x=out_e0n)

        # out_rgb1 = self.vssm.layers[1](out_rgb0n)
        rgb_layer1 = self.layer_forward(layer=self.vssm.layers[1], x=out_rgb0n)

        # out_d1 = self.vssm_d.layers[1](out_d0n)
        d_layer1 = self.layer_forward(layer=self.vssm_d.layers[1], x=out_d0n)

        # out_e1n = self.wavmamba.wave_mamba[1](out_e0n)
        e_layer1 = self.layer_forward(layer=self.wavmamba.wave_mamba[1],
                                      x=out_e0n.permute(0, 3, 1, 2).contiguous())

        cross_rgb_1, cross_e_1, cross_d_1 = self.cross_mamba[1](rgb_layer1, e_layer1, d_layer1)
        x_fuse_1 = self.channel_attn_mamba[1](cross_rgb_1,
                                              cross_e_1,
                                              cross_d_1)

        out_rgb1n, out_d1n, out_e1n = rgb_layer1 + x_fuse_1, d_layer1 + x_fuse_1, e_layer1 + x_fuse_1
        # out_rgb1n = self.layer_downsample(layer=self.vssm.layers[1], x=out_rgb1n)
        out_rgb1n = self.multiscale_blocks.conv_blocks[2](out_rgb1n.permute(0, 3, 1, 2).contiguous())
        out_d1n = self.layer_downsample(layer=self.vssm_d.layers[1], x=out_d1n)
        out_e1n = self.layer_downsample(layer=self.wavmamba.wave_mamba[1], x=out_e1n)



        # out_rgb2 = self.vssm.layers[2](out_rgb1n)
        rgb_layer2 = self.layer_forward(layer=self.vssm.layers[2], x=out_rgb1n)

        # out_d2 = self.vssm_d.layers[2](out_d1n)
        d_layer2 = self.layer_forward(layer=self.vssm_d.layers[2], x=out_d1n)

        e_layer2 = self.layer_forward(layer=self.wavmamba.wave_mamba[2],
                                      x=out_e1n.permute(0, 3, 1, 2).contiguous())

        cross_rgb_2, cross_e_2, cross_d_2 = self.cross_mamba[2](rgb_layer2, e_layer2, d_layer2)
        x_fuse_2 = self.channel_attn_mamba[2](cross_rgb_2,
                                              cross_e_2,
                                              cross_d_2)

        out_rgb2n, out_d2n, out_e2n = rgb_layer2 + x_fuse_2, d_layer2 + x_fuse_2, e_layer2 + x_fuse_2
        # out_rgb2n = self.layer_downsample(layer=self.vssm.layers[2], x=out_rgb2n)
        out_rgb2n = self.multiscale_blocks.conv_blocks[3](out_rgb2n.permute(0, 3, 1, 2).contiguous())
        out_d2n = self.layer_downsample(layer=self.vssm_d.layers[2], x=out_d2n)
        out_e2n = self.layer_downsample(layer=self.wavmamba.wave_mamba[2], x=out_e2n)



        # out_rgb3 = self.vssm.layers[3](out_rgb2n)
        rgb_layer3 = self.layer_forward(layer=self.vssm.layers[3], x=out_rgb2n)

        # out_d3 = self.vssm_d.layers[3](out_d2n)
        d_layer3 = self.layer_forward(layer=self.vssm_d.layers[3], x=out_d2n)

        e_layer3 = self.layer_forward(layer=self.wavmamba.wave_mamba[3],
                                      x=out_e2n.permute(0, 3, 1, 2).contiguous())

        cross_rgb_3, cross_e_3, cross_d_3 = self.cross_mamba[3](rgb_layer3, e_layer3, d_layer3)
        x_fuse_3 = self.channel_attn_mamba[3](cross_rgb_3,
                                              cross_e_3,
                                              cross_d_3)



        outs_fused.append(x_fuse_0.permute(0, 3, 1, 2).contiguous())
        outs_fused.append(x_fuse_1.permute(0, 3, 1, 2).contiguous())
        outs_fused.append(x_fuse_2.permute(0, 3, 1, 2).contiguous())
        outs_fused.append(x_fuse_3.permute(0, 3, 1, 2).contiguous())

        return outs_fused

    def forward(self, x_rgb, x_e, x_d):
        out = self.forward_features(x_rgb, x_e, x_d)
        return out

    def layer_forward(self, layer, x):
        x = layer.blocks(x)
        # out = layer.downsample(x)
        # out = layer.norm_layer(out)
        return  x

    def layer_downsample(self, layer, x):
        out = layer.downsample(x)
        return out

    def make_downsample(self, dim_in, dim_out, norm_layer=nn.LayerNorm):
        return nn.Sequential(
            Permute(0, 3, 1, 2),
            nn.Conv2d(dim_in, dim_out, kernel_size=2, stride=2),
            Permute(0, 2, 3, 1),
            norm_layer(dim_out),
        )

class Permute(nn.Module):
    def __init__(self, *args):
        super().__init__()
        self.args = args

    def forward(self, x: torch.Tensor):
        return x.permute(*self.args)

class vssm_tiny(RGBXTransformer):
    def __init__(self, fuse_cfg=None, **kwargs):
        super(vssm_tiny, self).__init__(
            depths=[2, 2, 9, 2],
            dims=96,
            pretrained='pretrained/vmamba/upernet_vssm_4xb4-160k_ade20k-512x512_tiny_s_iter_160000.pth',
            mlp_ratio=0.0,
            downsample_version='v1',
            drop_path_rate=0.2,
        )

