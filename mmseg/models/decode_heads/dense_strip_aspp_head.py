import torch
import torch.nn as nn
from mmseg.registry import MODELS
from mmcv.cnn import ConvModule
from ..utils import resize
from .dense_strip_aspp import DenseStripASPPModule
from .decode_head import BaseDecodeHead


@MODELS.register_module()
class DenseStripASPPHead(BaseDecodeHead):
    """DenseASPP + StripPooling based Decoder Head."""

    def __init__(self, dilations=(1, 6, 12, 18), **kwargs):
        super().__init__(**kwargs)
        self.dilations = dilations

        # Use DenseStripASPPModule instead of the regular ASPPModule
        self.aspp_modules = DenseStripASPPModule(
            dilations=dilations,
            in_channels=self.in_channels,
            channels=self.channels,
            conv_cfg=self.conv_cfg,
            norm_cfg=self.norm_cfg,
            act_cfg=self.act_cfg)

        self.bottleneck = ConvModule(
            (len(dilations) + 3) * self.channels,  # +3 for strip and dense outputs
            self.channels,
            3,
            padding=1,
            conv_cfg=self.conv_cfg,
            norm_cfg=self.norm_cfg,
            act_cfg=self.act_cfg)

    def forward(self, inputs):
        """Forward function."""
        x = self._transform_inputs(inputs)

        # Apply DenseStripASPPModule
        aspp_outs = self.aspp_modules(x)

        # Bottleneck layer
        output = self.bottleneck(aspp_outs)

        # Apply final classification layer
        output = self.cls_seg(output)

        return output
