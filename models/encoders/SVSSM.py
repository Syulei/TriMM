from torch import nn
from vmamba import VSSM
import torch

class SVSSM(VSSM):
    def __init__(self, patch_size=4, in_chans=3, num_classes=-1,
                 depths=[2, 2, 9, 2], dims=,
                 d_state=16, ssm_ratio=2.0, attn_drop_rate=0.,
                 drop_rate=0., drop_path_rate=0., mlp_ratio=4.0,
                 patch_norm=True, norm_layer=nn.LayerNorm,
                 downsample_version: str= "v2",
                 use_checkpoint=False,
                 out_indices=-1, pretrained=None,
                 **kwargs):
        super().__init__(patch_size=patch_size, in_chans=in_chans, num_classes=num_classes,
                         depths=depths, dims=dims,
                         d_state=d_state, ssm_ratio=ssm_ratio, attn_drop_rate=attn_drop_rate,
                         drop_rate=drop_rate, drop_path_rate=drop_path_rate, mlp_ratio=mlp_ratio,
                         patch_norm=patch_norm, norm_layer=norm_layer,
                         downsample_version=downsample_version,
                         use_checkpoint=use_checkpoint,
                         **kwargs)
        # self.out_indices = out_indices
        # for i in out_indices:
        #     layer = norm_layer(self.dims[i])
        #     layer_name = f'outnorm{i}'
        #     self.add_module(layer_name, layer)
        layer = norm_layer(self.dims)
        layer_name = f'outnorm{out_indices}'


        del self.classifier
        self.load_pretrained(pretrained)

    def load_pretrained(self, ckpt=None, key="model"):
        if ckpt is None:
            return

        try:
            _ckpt = torch.load(open(ckpt, "rb"), map_location=torch.device("cpu"))
            print(f"Successfully load ckpt {ckpt}")
            # print(f"ckpt keys: {_ckpt['model'].keys()}")
            incompatibleKeys = self.load_state_dict(_ckpt[key], strict=False)
            print('incompatible:', incompatibleKeys)
        except Exception as e:
            print(f"Failed loading checkpoint form {ckpt}: {e}")

    def forward(self, x):
        # o, x = layer(x)
        return



