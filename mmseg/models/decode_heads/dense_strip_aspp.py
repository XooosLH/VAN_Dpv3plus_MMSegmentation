import torch
import torch.nn as nn
from mmcv.cnn import ConvModule, DepthwiseSeparableConvModule
from .dense_aspp_block import _DenseASPPBlock
from .strip_pooling import StripPooling


class DenseStripASPPModule(nn.ModuleList):
    """DenseASPP + StripPooling Module."""

    def __init__(self, dilations, in_channels, channels, conv_cfg, norm_cfg, act_cfg):
        super(DenseStripASPPModule, self).__init__()
        self.dilations = dilations
        self.in_channels = in_channels
        self.channels = channels
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        self.act_cfg = act_cfg

        # Add DenseASPPBlock
        self.dense_aspp_block = _DenseASPPBlock(
            in_channels, 256, 512, norm_layer=nn.BatchNorm2d
        )

        # Add StripPooling
        self.strip_pooling = StripPooling(self.in_channels)

        # Add ASPP convolution modules
        for dilation in dilations:
            self.append(
                ConvModule(
                    self.in_channels,
                    self.channels,
                    1 if dilation == 1 else 3,
                    dilation=dilation,
                    padding=0 if dilation == 1 else dilation,
                    conv_cfg=self.conv_cfg,
                    norm_cfg=self.norm_cfg,
                    act_cfg=self.act_cfg))

    def forward(self, x):
        """Forward function."""
        aspp_outs = []
        # Apply StripPooling
        strip_out = self.strip_pooling(x)

        # Apply DenseASPPBlock
        dense_out = self.dense_aspp_block(x)

        # Apply each dilated convolution module
        for aspp_module in self:
            aspp_outs.append(aspp_module(x))

        # Combine all outputs
        return torch.cat(aspp_outs + [strip_out] + [dense_out], dim=1)
