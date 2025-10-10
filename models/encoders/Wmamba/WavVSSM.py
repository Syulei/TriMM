import numpy as np
import torch
from . import blocks
import torch.nn as nn
from collections import OrderedDict

import torch.nn.functional as F
import einops
from einops import rearrange
import numbers

from models.encoders.Wmamba.wavelet_utils import OverlapPatchEmbed, Downsample


def data_transform(X):
    return 2 * X - 1.0


def inverse_data_transform(X):
    return torch.clamp((X + 1.0) / 2.0, 0.0, 1.0)


class Conv2d_BN(torch.nn.Sequential):
    def __init__(self, a, b, ks=1, stride=1, pad=0, dilation=1,
                 groups=1, bn_weight_init=1, resolution=-10000):
        super().__init__()
        self.add_module('c', torch.nn.Conv2d(
            a, b, ks, stride, pad, dilation, groups, bias=False))
        self.add_module('bn', torch.nn.BatchNorm2d(b))
        torch.nn.init.constant_(self.bn.weight, bn_weight_init)
        torch.nn.init.constant_(self.bn.bias, 0)

    @torch.no_grad()
    def fuse(self):
        c, bn = self._modules.values()
        w = bn.weight / (bn.running_var + bn.eps) ** 0.5
        w = c.weight * w[:, None, None, None]
        b = bn.bias - bn.running_mean * bn.weight / \
            (bn.running_var + bn.eps) ** 0.5
        m = torch.nn.Conv2d(w.size(1) * self.c.groups, w.size(
            0), w.shape[2:], stride=self.c.stride, padding=self.c.padding, dilation=self.c.dilation,
                            groups=self.c.groups,
                            device=c.weight.device)
        m.weight.data.copy_(w)
        m.bias.data.copy_(b)
        return m


##########################################################################
## Layer Norm

def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')


def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)


class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        self.norm_dim = dim
        self.norm_layer = nn.LayerNorm(dim)

    def forward(self, x):          ##$ Edit the LayerNN here
        h, w = x.shape[-2:]
        x = self.norm_layer(to_3d(x))
        x = to_4d(x, h, w)

        return x


class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForward, self).__init__()

        hidden_features = int(dim * ffn_expansion_factor)

        self.rep_conv1 = Conv2d_BN(hidden_features, hidden_features, 3, 1, 1, groups=hidden_features)
        self.rep_conv2 = Conv2d_BN(hidden_features, hidden_features, 1, 1, 0, groups=hidden_features)

        self.project_in = nn.Conv2d(dim, hidden_features, kernel_size=1, bias=bias)

        self.dwconv = nn.Conv2d(hidden_features, hidden_features, kernel_size=3, stride=1, padding=1,
                                groups=hidden_features, bias=bias)

        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        identity = x
        x = self.project_in(x)
        x1 = x + self.rep_conv1(x) + self.rep_conv2(x)
        x2 = self.dwconv(x)
        x = F.gelu(x2) * x1 + F.gelu(x1) * x2
        x = self.project_out(x)
        return x + identity

    @torch.no_grad()
    def fuse(self):
        conv = self.rep_conv1.fuse()  ##Conv_BN
        conv1 = self.rep_conv2.fuse()  ##Conv_BN

        conv_w = conv.weight
        conv_b = conv.bias
        conv1_w = conv1.weight
        conv1_b = conv1.bias

        conv1_w = torch.nn.functional.pad(conv1_w, [1, 1, 1, 1])

        identity = torch.nn.functional.pad(torch.ones(conv1_w.shape[0], conv1_w.shape[1], 1, 1, device=conv1_w.device),
                                           [1, 1, 1, 1])

        final_conv_w = conv_w + conv1_w + identity
        final_conv_b = conv_b + conv1_b

        conv.weight.data.copy_(final_conv_w)
        conv.bias.data.copy_(final_conv_b)
        return conv


class WMB(nn.Module):
    def __init__(self, dim, num_heads=1, ffn_expansion_factor=2.66, bias=True, LayerNorm_type='WithBias'):
        super(WMB, self).__init__()
        self.DWT = blocks.DWT()
        self.IWT = blocks.IWT()
        self.norm1 = LayerNorm(dim, LayerNorm_type)
        # self.illu = Illumination_Estimator(dim, n_fea_in=dim + 1, n_fea_out=dim)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)
        # self.mb = WM(dim)

        self.LL_conv = LLBranch(in_ch=dim, out_ch=dim)
        self.H_conv = HighFreqBranch(in_ch=dim, out_ch=dim)

    def forward(self, input_):
        global m
        x = input_
        n, c, h, w = x.shape

        if h % 2 != 0 or w % 2 != 0:
            pad_h = 0 if h % 2 == 0 else 1
            pad_w = 0 if w % 2 == 0 else 1
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')

        x = self.norm1(x)
        x = data_transform(x)
        input_dwt = self.DWT(x)
        # input_LL=A [B,C,H/2,W/2]   input_high0={V,H,D} [3B,C,H/2,W/2]
        input_LL, input_high = input_dwt[:n, ...], input_dwt[n:, ...]
        LL_feat = self.LL_conv(input_LL)
        high_feat = self.H_conv(input_high)

        output = self.IWT(torch.cat((LL_feat, high_feat), dim=0))
        output = inverse_data_transform(output)



        x = x + output
        if x.shape[2] != h or x.shape[3] != w:
            x = x[:, :, :h, :w]
        x = x + self.ffn(self.norm2(x))
        return x


##########################################################################
## Overlapped image patch embedding with 3x3 Conv
class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=48, bias=False):
        super(OverlapPatchEmbed, self).__init__()

        # self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias)
        self.proj = nn.Sequential(nn.Conv2d(in_c, embed_dim, kernel_size=4, stride=4, bias=True),
                                  Permute([0, 2, 3, 1]),
                                  nn.LayerNorm(embed_dim), )
    def forward(self, x):
        x = self.proj(x)

        return x

class Permute(nn.Module):
    def __init__(self, *args):
        super().__init__()
        self.args = args

    def forward(self, x: torch.Tensor):
        return x.permute(*self.args)


class Downsample(nn.Module):
    def __init__(self, n_feat):
        super(Downsample, self).__init__()

        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat // 2, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelUnshuffle(2))
        self.norm_layer = nn.LayerNorm(n_feat * 2)

    def forward(self, x):
        B, H, W, C = x.shape
        x, _ = self.pad_to_divisible(x.permute(0, 3, 1, 2).contiguous(), 2)
        x_down = self.body(x)
        x_down = x_down[:, :, :(H // 2), :(W // 2)]
        x_down = x_down.permute(0, 2, 3, 1).contiguous()
        x_down = self.norm_layer(x_down)
        return x_down

    def pad_to_divisible(self, x, r):
        # x: [B, C, H, W]
        _, _, H, W = x.shape
        pad_h = (r - H % r) % r
        pad_w = (r - W % r) % r
        return F.pad(x, (0, pad_w, 0, pad_h)), (pad_h, pad_w)


class Upsample(nn.Module):
    def __init__(self, n_feat):
        super(Upsample, self).__init__()

        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat * 2, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelShuffle(2))

    def forward(self, x):
        return self.body(x)



class LLBranch(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
    def forward(self, x_ll):
        x = self.conv1(x_ll)               # [B, out_ch, H/2, W/2]
        x = self.act(self.norm(self.conv2(x)))
        return x

class HighFreqBranch(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        # depthwise conv per subband
        self.dwconv = nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1,
                                groups=in_ch, bias=False)
        # pointwise conv to fuse
        self.pwconv = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.norm = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
    def forward(self, x_high):
        x = self.dwconv(x_high)
        x = self.act(self.norm(self.pwconv(x)))
        return x




class WavVSSM(nn.Module):
    def __init__(self,
                 inp_channels=3,
                 out_channels=3,
                 dim=32,
                 num_blocks=[1],
                 heads=[1, 2, 4, 8],
                 ffn_expansion_factor=2.66,
                 bias=False,
                 LayerNorm_type='WithBias',
                 attention=True,
                 skip=False,
                 e_vssm=None
                 ):
        super(WavVSSM, self).__init__()

        self.estimator = Illumination_Estimator(dim)

        self.coefficient = nn.Parameter(torch.Tensor(np.ones((4, 2, int(int(dim * 2 * 4))))),
                                        requires_grad=attention)

        self.patch_embed = OverlapPatchEmbed(inp_channels, dim)
        self.patch_embed_mask = OverlapPatchEmbed(1, dim)

        self.sim = nn.Sequential(*[WMB(dim=int(dim),
                                       ffn_expansion_factor=ffn_expansion_factor,
                                       bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[0])])

        self.down_0 = Downsample(dim)
        self.encoder_level0_0 = nn.Sequential(*[WMB(dim=int(dim),
                                                    ffn_expansion_factor=ffn_expansion_factor,
                                                    bias=bias, LayerNorm_type=LayerNorm_type)
                                                for i in range(num_blocks[0])])
        self.norm0 = nn.LayerNorm(dim, eps=1e-6)

        self.down_1 = Downsample(int(dim * 2))

        self.encoder_level1_0 = nn.Sequential(*[WMB(dim=int(dim * 2),
                                                    ffn_expansion_factor=ffn_expansion_factor,
                                                    bias=bias, LayerNorm_type=LayerNorm_type)
                                                for i in range(num_blocks[1])])
        self.norm1 = nn.LayerNorm(dim * 2, eps=1e-6)

        self.down_2 = Downsample(int(dim * 4))
        self.encoder_level2_0 = nn.Sequential(*[WMB(dim=int(dim * 2 * 2),
                                                ffn_expansion_factor=ffn_expansion_factor, bias=bias,
                                                LayerNorm_type=LayerNorm_type) for i in range(num_blocks[2])])
        self.norm2 = nn.LayerNorm(dim * 2 * 2, eps=1e-6)

        self.down_3 = Downsample(int(dim * 2 * 4))
        self.encoder_level3_0 = nn.Sequential(*[WMB(dim=int(dim * 2 *4),
                                                    ffn_expansion_factor=ffn_expansion_factor, bias=bias,
                                                    LayerNorm_type=LayerNorm_type) for i in range(num_blocks[3])])
        self.norm3 = nn.LayerNorm(dim * 2 *4, eps=1e-6)

        self.latent = blocks.FFAB(int(dim * 2 * 4))

        self.FFAB0 = blocks.ProcessBlock(int(dim))
        self.FFAB1 = blocks.ProcessBlock(int(dim * 2))
        self.FFAB2 = blocks.ProcessBlock(int(dim * 4))
        self.FFAB3 = blocks.ProcessBlock(int(dim * 2 * 4))

        self.e_vssm = e_vssm


        self.wave_vssm = nn.ModuleList([
        nn.Sequential(OrderedDict(blocks=nn.Sequential(self.encoder_level0_0, self.FFAB0, self.e_vssm.layers[0].blocks), downsample=self.down_0, norm_layer=self.norm0)),
        nn.Sequential(OrderedDict(blocks=nn.Sequential(self.encoder_level1_0, self.FFAB1, self.e_vssm.layers[1].blocks), downsample=self.down_1, norm_layer=self.norm1)),
        nn.Sequential(OrderedDict(blocks=nn.Sequential(self.encoder_level2_0, self.FFAB2, self.e_vssm.layers[2].blocks), downsample=self.down_2, norm_layer=self.norm2)),
        nn.Sequential(OrderedDict(blocks=nn.Sequential(self.encoder_level3_0, self.FFAB3, self.e_vssm.layers[3].blocks), downsample=self.down_3, norm_layer=self.norm3)),
        ])

    def forward(self, inp_img):
        illu_fea, illu_map = self.estimator(inp_img)
        inp_img = inp_img * illu_map + inp_img
        inp_enc_encoder0 = self.patch_embed(inp_img)

        inp_enc_level0 = self.encoder_level0_0(inp_enc_encoder0)
        inp_enc_FFAB0 = self.FFAB0(inp_enc_level0)

        inp_enc_level1 = self.encoder_level1_0(inp_enc_FFAB0)
        inp_enc_FFAB1 = self.FFAB1(inp_enc_level1)

        inp_enc_level2 = self.encoder_level2_0(inp_enc_FFAB1)
        inp_enc_FFAB2 = self.FFAB2(inp_enc_level2)

        inp_enc_level3 = self.encoder_level3_0(inp_enc_FFAB2)
        inp_enc_FFAB3 = self.FFAB3(inp_enc_level3)

        return inp_enc_FFAB3


class Illumination_Estimator(nn.Module):
    def __init__(
            self, n_fea_middle, n_fea_in=4, n_fea_out=3):  # __init__部分是内部属性，而forward的输入才是外部输入
        super(Illumination_Estimator, self).__init__()

        self.conv1 = nn.Conv2d(n_fea_in, n_fea_middle, kernel_size=1, bias=True)

        self.depth_conv = nn.Conv2d(
            n_fea_middle, n_fea_middle, kernel_size=5, padding=2, bias=True, groups=n_fea_middle)

        self.conv2 = nn.Conv2d(n_fea_middle, n_fea_out, kernel_size=1, bias=True)

    def forward(self, img):
        # img:        b,c=3,h,w
        # mean_c:     b,c=1,h,w

        # illu_fea:   b,c,h,w
        # illu_map:   b,c=3,h,w

        mean_c = img.mean(dim=1).unsqueeze(1)
        # stx()
        input = torch.cat([img, mean_c], dim=1)

        x_1 = self.conv1(input)
        illu_fea = self.depth_conv(x_1)
        illu_map = self.conv2(illu_fea)
        return illu_fea, illu_map





