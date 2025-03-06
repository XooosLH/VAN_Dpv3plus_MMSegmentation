from mmcv.cnn import DepthwiseSeparableConvModule
from mmengine import MODELS
import torch
import torch.nn as nn
from mmseg.models.decode_heads.dense_strip_aspp import DenseStripASPPModule
from mmseg.models.decode_heads.dense_strip_aspp_head import DenseStripASPPHead
from mmseg.models.utils import resize


@MODELS.register_module()
class DepthwiseSeparableDenseStripASPPHead(DenseStripASPPHead):
    """DenseASPP + StripPooling + Depthwise Separable Convolutions based Decoder Head."""

    def __init__(self, c1_in_channels, c1_channels, **kwargs):
        super().__init__(**kwargs)

        # Use Depthwise Separable DenseStripASPPModule
        self.aspp_modules = DenseStripASPPModule(
            dilations=self.dilations,
            in_channels=self.in_channels,
            channels=self.channels,
            conv_cfg=self.conv_cfg,
            norm_cfg=self.norm_cfg,
            act_cfg=self.act_cfg)

        # Bottleneck and separator layers
        self.sep_bottleneck = nn.Sequential(
            DepthwiseSeparableConvModule(
                self.channels + c1_channels,
                self.channels,
                3,
                padding=1,
                norm_cfg=self.norm_cfg,
                act_cfg=self.act_cfg),
            DepthwiseSeparableConvModule(
                self.channels,
                self.channels,
                3,
                padding=1,
                norm_cfg=self.norm_cfg,
                act_cfg=self.act_cfg))

    def forward(self, inputs):
        """Forward function."""
        x = self._transform_inputs(inputs)

        # Apply DenseStripASPP
        aspp_outs = self.aspp_modules(x)

        # Apply bottleneck and final classification layer
        output = self.bottleneck(aspp_outs)
        if self.c1_bottleneck is not None:
            c1_output = self.c1_bottleneck(inputs[0])
            output = resize(
                input=output,
                size=c1_output.shape[2:],
                mode='bilinear',
                align_corners=self.align_corners)
            output = torch.cat([output, c1_output], dim=1)
        output = self.sep_bottleneck(output)
        output = self.cls_seg(output)
        return output
