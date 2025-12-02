import torch
import torch.nn as nn
from mmcv.cnn import ConvModule, DepthwiseSeparableConvModule
from mmseg.registry import MODELS
from ..utils import resize
from .decode_head import BaseDecodeHead


class StripPooling(nn.Module):
    """Strip Pooling模块，输出通道与其他分支一致"""

    def __init__(self, in_channels, out_channels, pool_size=(1, 20)):
        super().__init__()
        self.pool_h = nn.AdaptiveAvgPool2d(pool_size[0])  # 垂直条池化
        self.pool_w = nn.AdaptiveAvgPool2d(pool_size[1])  # 水平条池化

        # 通道调整卷积
        self.conv = ConvModule(
            in_channels,
            out_channels,
            kernel_size=1,
            norm_cfg=None,  # 根据实际需求添加norm和act
            act_cfg=None
        )

    def forward(self, x):
        _, _, h, w = x.size()
        # 垂直条池化分支
        x_h = self.pool_h(x)
        x_h = resize(x_h, size=(h, w), mode='bilinear', align_corners=False)

        # 水平条池化分支
        x_w = self.pool_w(x)
        x_w = resize(x_w, size=(h, w), mode='bilinear', align_corners=False)

        # 合并并调整通道
        out = x_h + x_w
        out = self.conv(out)  # 输出通道数与其他分支一致
        return out


class DenseASPPHeadWithStripPooling(BaseDecodeHead):
    """改进后的DenseASPPHead，使用Strip Pooling替换原池化分支"""

    def __init__(self, dilations=(1, 6, 12, 18), **kwargs):
        super().__init__(**kwargs)
        self.dilations = dilations

        # 替换原image_pool为Strip Pooling
        self.strip_pool = StripPooling(
            in_channels=self.in_channels,
            out_channels=self.channels  # 确保输出通道数与其他分支一致
        )

        self.aspp_modules = DenseASPPModule(
            dilations=self.dilations,
            in_channels=self.in_channels,
            channels=self.channels,
            conv_cfg=self.conv_cfg,
            norm_cfg=self.norm_cfg,
            act_cfg=self.act_cfg
        )

        self.bottleneck = ConvModule(
            (len(dilations) + 1) * self.channels,  # 包含Strip Pooling分支
            self.channels,
            kernel_size=3,
            padding=1,
            conv_cfg=self.conv_cfg,
            norm_cfg=self.norm_cfg,
            act_cfg=self.act_cfg
        )

    def _forward_feature(self, inputs):
        x = self._transform_inputs(inputs)

        # Strip Pooling分支
        strip_out = resize(
            self.strip_pool(x),
            size=x.size()[2:],
            mode='bilinear',
            align_corners=self.align_corners
        )

        # DenseASPP分支
        aspp_out = self.aspp_modules(x)

        # 合并所有分支
        fused = torch.cat([strip_out, aspp_out], dim=1)
        feats = self.bottleneck(fused)
        return feats

    def forward(self, inputs):
        output = self._forward_feature(inputs)
        output = self.cls_seg(output)
        return output