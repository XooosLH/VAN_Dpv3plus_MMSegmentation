# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn as nn
from mmcv.cnn import ConvModule, DepthwiseSeparableConvModule

from mmseg.registry import MODELS
from ..utils import resize
from .decode_head import BaseDecodeHead

import torch
import torch.nn as nn
import torch._utils
import torch.nn.functional as F


def constant_init(module, val, bias=0):
    if hasattr(module, 'weight') and module.weight is not None:
        nn.init.constant_(module.weight, val)
    if hasattr(module, 'bias') and module.bias is not None:
        nn.init.constant_(module.bias, bias)


def kaiming_init(module,
                 a=0,
                 mode='fan_out',
                 nonlinearity='relu',
                 bias=0,
                 distribution='normal'):
    assert distribution in ['uniform', 'normal']
    if distribution == 'uniform':
        nn.init.kaiming_uniform_(
            module.weight, a=a, mode=mode, nonlinearity=nonlinearity)
    else:
        nn.init.kaiming_normal_(
            module.weight, a=a, mode=mode, nonlinearity=nonlinearity)
    if hasattr(module, 'bias') and module.bias is not None:
        nn.init.constant_(module.bias, bias)


class PSA_p(nn.Module):
    def __init__(self, inplanes, planes, kernel_size=1, stride=1):
        super(PSA_p, self).__init__()

        self.inplanes = inplanes
        self.inter_planes = planes // 2
        self.planes = planes
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = (kernel_size - 1) // 2

        self.conv_q_right = nn.Conv2d(self.inplanes, 1, kernel_size=1, stride=stride, padding=0, bias=False)
        self.conv_v_right = nn.Conv2d(self.inplanes, self.inter_planes, kernel_size=1, stride=stride, padding=0,
                                      bias=False)
        self.conv_up = nn.Conv2d(self.inter_planes, self.planes, kernel_size=1, stride=1, padding=0, bias=False)
        self.softmax_right = nn.Softmax(dim=2)
        self.sigmoid = nn.Sigmoid()

        self.conv_q_left = nn.Conv2d(self.inplanes, self.inter_planes, kernel_size=1, stride=stride, padding=0,
                                     bias=False)  # g
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv_v_left = nn.Conv2d(self.inplanes, self.inter_planes, kernel_size=1, stride=stride, padding=0,
                                     bias=False)  # theta
        self.softmax_left = nn.Softmax(dim=2)

        self.reset_parameters()

    def reset_parameters(self):
        kaiming_init(self.conv_q_right, mode='fan_in')
        kaiming_init(self.conv_v_right, mode='fan_in')
        kaiming_init(self.conv_q_left, mode='fan_in')
        kaiming_init(self.conv_v_left, mode='fan_in')

        self.conv_q_right.inited = True
        self.conv_v_right.inited = True
        self.conv_q_left.inited = True
        self.conv_v_left.inited = True

    def spatial_pool(self, x):
        input_x = self.conv_v_right(x)

        batch, channel, height, width = input_x.size()

        # [N, IC, H*W]
        input_x = input_x.view(batch, channel, height * width)

        # [N, 1, H, W]
        context_mask = self.conv_q_right(x)

        # [N, 1, H*W]
        context_mask = context_mask.view(batch, 1, height * width)

        # [N, 1, H*W]
        context_mask = self.softmax_right(context_mask)

        # [N, IC, 1]
        # context = torch.einsum('ndw,new->nde', input_x, context_mask)
        context = torch.matmul(input_x, context_mask.transpose(1, 2))
        # [N, IC, 1, 1]
        context = context.unsqueeze(-1)

        # [N, OC, 1, 1]
        context = self.conv_up(context)

        # [N, OC, 1, 1]
        mask_ch = self.sigmoid(context)

        out = x * mask_ch

        return out

    def channel_pool(self, x):
        # [N, IC, H, W]
        g_x = self.conv_q_left(x)

        batch, channel, height, width = g_x.size()

        # [N, IC, 1, 1]
        avg_x = self.avg_pool(g_x)

        batch, channel, avg_x_h, avg_x_w = avg_x.size()

        # [N, 1, IC]
        avg_x = avg_x.view(batch, channel, avg_x_h * avg_x_w).permute(0, 2, 1)

        # [N, IC, H*W]
        theta_x = self.conv_v_left(x).view(batch, self.inter_planes, height * width)

        # [N, 1, H*W]
        # context = torch.einsum('nde,new->ndw', avg_x, theta_x)
        context = torch.matmul(avg_x, theta_x)
        # [N, 1, H*W]
        context = self.softmax_left(context)

        # [N, 1, H, W]
        context = context.view(batch, 1, height, width)

        # [N, 1, H, W]
        mask_sp = self.sigmoid(context)

        out = x * mask_sp

        return out

    def forward(self, x):
        # [N, C, H, W]
        context_channel = self.spatial_pool(x)
        # [N, C, H, W]
        context_spatial = self.channel_pool(x)
        # [N, C, H, W]
        out = context_spatial + context_channel
        return out


class PSA_s(nn.Module):
    def __init__(self, inplanes, planes, kernel_size=1, stride=1):
        super(PSA_s, self).__init__()

        self.inplanes = inplanes
        self.inter_planes = planes // 2
        self.planes = planes
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = (kernel_size - 1) // 2
        ratio = 4

        self.conv_q_right = nn.Conv2d(self.inplanes, 1, kernel_size=1, stride=stride, padding=0, bias=False)
        self.conv_v_right = nn.Conv2d(self.inplanes, self.inter_planes, kernel_size=1, stride=stride, padding=0,
                                      bias=False)
        # self.conv_up = nn.Conv2d(self.inter_planes, self.planes, kernel_size=1, stride=1, padding=0, bias=False)
        self.conv_up = nn.Sequential(
            nn.Conv2d(self.inter_planes, self.inter_planes // ratio, kernel_size=1),
            nn.LayerNorm([self.inter_planes // ratio, 1, 1]),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.inter_planes // ratio, self.planes, kernel_size=1)
        )
        self.softmax_right = nn.Softmax(dim=2)
        self.sigmoid = nn.Sigmoid()

        self.conv_q_left = nn.Conv2d(self.inplanes, self.inter_planes, kernel_size=1, stride=stride, padding=0,
                                     bias=False)  # g
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv_v_left = nn.Conv2d(self.inplanes, self.inter_planes, kernel_size=1, stride=stride, padding=0,
                                     bias=False)  # theta
        self.softmax_left = nn.Softmax(dim=2)

        self.reset_parameters()

    def reset_parameters(self):
        kaiming_init(self.conv_q_right, mode='fan_in')
        kaiming_init(self.conv_v_right, mode='fan_in')
        kaiming_init(self.conv_q_left, mode='fan_in')
        kaiming_init(self.conv_v_left, mode='fan_in')

        self.conv_q_right.inited = True
        self.conv_v_right.inited = True
        self.conv_q_left.inited = True
        self.conv_v_left.inited = True

    def spatial_pool(self, x):
        input_x = self.conv_v_right(x)

        batch, channel, height, width = input_x.size()

        # [N, IC, H*W]
        input_x = input_x.view(batch, channel, height * width)

        # [N, 1, H, W]
        context_mask = self.conv_q_right(x)

        # [N, 1, H*W]
        context_mask = context_mask.view(batch, 1, height * width)

        # [N, 1, H*W]
        context_mask = self.softmax_right(context_mask)

        # [N, IC, 1]
        # context = torch.einsum('ndw,new->nde', input_x, context_mask)
        context = torch.matmul(input_x, context_mask.transpose(1, 2))

        # [N, IC, 1, 1]
        context = context.unsqueeze(-1)

        # [N, OC, 1, 1]
        context = self.conv_up(context)

        # [N, OC, 1, 1]
        mask_ch = self.sigmoid(context)

        out = x * mask_ch

        return out

    def channel_pool(self, x):
        # [N, IC, H, W]
        g_x = self.conv_q_left(x)

        batch, channel, height, width = g_x.size()

        # [N, IC, 1, 1]
        avg_x = self.avg_pool(g_x)

        batch, channel, avg_x_h, avg_x_w = avg_x.size()

        # [N, 1, IC]
        avg_x = avg_x.view(batch, channel, avg_x_h * avg_x_w).permute(0, 2, 1)

        # [N, IC, H*W]
        theta_x = self.conv_v_left(x).view(batch, self.inter_planes, height * width)

        # [N, IC, H*W]
        theta_x = self.softmax_left(theta_x)

        # [N, 1, H*W]
        # context = torch.einsum('nde,new->ndw', avg_x, theta_x)
        context = torch.matmul(avg_x, theta_x)

        # [N, 1, H, W]
        context = context.view(batch, 1, height, width)

        # [N, 1, H, W]
        mask_sp = self.sigmoid(context)

        out = x * mask_sp

        return out

    def forward(self, x):
        # [N, C, H, W]
        out = self.spatial_pool(x)

        # [N, C, H, W]
        out = self.channel_pool(out)

        # [N, C, H, W]
        # out = context_spatial + context_channel

        return out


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
            norm_cfg=dict(type='BN', requires_grad=True),  # 根据实际需求添加norm和act
            act_cfg=dict(type='GELU')
            # norm_cfg=None,  # 根据实际需求添加norm和act
            # act_cfg=None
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


class DenseASPPModule(nn.ModuleList):
    """DenseASPP Module with dense connections.

    Args:
        dilations (tuple[int]): Dilation rate of each layer.
        in_channels (int): Input channels.
        channels (int): Channels after modules, before conv_seg.
        conv_cfg (dict|None): Config of conv layers.
        norm_cfg (dict|None): Config of norm layers.
        act_cfg (dict): Config of activation layers.
    """

    def __init__(self, dilations, in_channels, channels, conv_cfg, norm_cfg, act_cfg):
        super().__init__()
        self.dilations = dilations
        self.in_channels = in_channels
        self.channels = channels
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        self.act_cfg = act_cfg

        for i, dilation in enumerate(dilations):
            in_channels_i = in_channels + i * channels
            kernel_size = 1 if dilation == 1 else 3
            padding = 0 if dilation == 1 else dilation
            self.append(
                ConvModule(
                    in_channels_i,
                    channels,
                    kernel_size,
                    dilation=dilation,
                    padding=padding,
                    conv_cfg=conv_cfg,
                    norm_cfg=norm_cfg,
                    act_cfg=act_cfg))

    def forward(self, x):
        dense_outputs = []
        for i, module in enumerate(self):
            if i == 0:
                input = x
            else:
                input = torch.cat([x] + dense_outputs[:i], dim=1)
            out = module(input)
            dense_outputs.append(out)
        aspp_outs = torch.cat(dense_outputs, dim=1)
        return aspp_outs


class DenseDepthwiseSeparableASPPModule(DenseASPPModule):
    """DenseASPP Module with depthwise separable convolutions."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Replace ConvModule with DepthwiseSeparableConvModule
        for i, dilation in enumerate(self.dilations):
            in_channels_i = self.in_channels + i * self.channels
            kernel_size = 1 if dilation == 1 else 3
            padding = 0 if dilation == 1 else dilation
            self[i] = DepthwiseSeparableConvModule(
                in_channels_i,
                self.channels,
                kernel_size,
                dilation=dilation,
                padding=padding,
                norm_cfg=self.norm_cfg,
                act_cfg=self.act_cfg)


@MODELS.register_module()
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


@MODELS.register_module()
class DenseDepthwiseSeparableASPPHeadWithStripPooling(BaseDecodeHead):
    def __init__(self, c1_in_channels, c1_channels, dilations=(1, 6, 12, 18), **kwargs):
        super().__init__(**kwargs)
        self.dilations = dilations
        self.c1_in_channels = c1_in_channels
        self.c1_channels = c1_channels

        # 新增：浅层特征处理路径添加PSA_s
        self.psa_s = PSA_s(
            inplanes=c1_channels,  # 输入通道匹配压缩后的低层特征
            planes=c1_channels,  # 保持通道数不变
            kernel_size=1
        )

        # 原结构保持不变
        self.strip_pool = StripPooling(
            in_channels=self.in_channels,
            out_channels=self.channels
        )

        self.aspp_modules = DenseDepthwiseSeparableASPPModule(
            dilations=self.dilations,
            in_channels=self.in_channels,
            channels=self.channels,
            conv_cfg=self.conv_cfg,
            norm_cfg=self.norm_cfg,
            act_cfg=self.act_cfg
        )

        self.bottleneck = ConvModule(
            (len(dilations) + 1) * self.channels,
            self.channels,
            kernel_size=3,
            padding=1,
            conv_cfg=self.conv_cfg,
            norm_cfg=self.norm_cfg,
            act_cfg=self.act_cfg
        )

        if c1_in_channels > 0:
            # 低层特征通道压缩
            self.c1_bottleneck = ConvModule(
                c1_in_channels,
                c1_channels,
                1,
                conv_cfg=self.conv_cfg,
                norm_cfg=self.norm_cfg,
                act_cfg=self.act_cfg
            )
        else:
            self.c1_bottleneck = None

        self.sep_bottleneck = nn.Sequential(
            DepthwiseSeparableConvModule(
                self.channels + c1_channels,
                self.channels,
                3,
                padding=1,
                norm_cfg=self.norm_cfg,
                act_cfg=self.act_cfg
            ),
            DepthwiseSeparableConvModule(
                self.channels,
                self.channels,
                3,
                padding=1,
                norm_cfg=self.norm_cfg,
                act_cfg=self.act_cfg
            )
        )

    def forward(self, inputs):
        # 高层特征处理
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

        # 合并分支
        fused = torch.cat([strip_out, aspp_out], dim=1)
        output = self.bottleneck(fused)

        # 低层特征处理（新增PSA_s）
        if self.c1_bottleneck is not None:
            c1_output = self.c1_bottleneck(inputs[0])  # 原始低层特征
            c1_output = self.psa_s(c1_output)  # 新增：应用PSA_s
            output = resize(
                input=output,
                size=c1_output.shape[2:],
                mode='bilinear',
                align_corners=self.align_corners
            )
            output = torch.cat([output, c1_output], dim=1)
            output = self.sep_bottleneck(output)

        output = self.cls_seg(output)
        return output
# Copyright (c) OpenMMLab. All rights reserved.

# denseaspp
# import torch
# import torch.nn as nn
# from mmcv.cnn import ConvModule, DepthwiseSeparableConvModule
#
# from mmseg.registry import MODELS
# from ..utils import resize
# from .decode_head import BaseDecodeHead
#
# class DenseASPPModule(nn.ModuleList):
#     """DenseASPP Module with dense connections.
#
#     Args:
#         dilations (tuple[int]): Dilation rate of each layer.
#         in_channels (int): Input channels.
#         channels (int): Channels after modules, before conv_seg.
#         conv_cfg (dict|None): Config of conv layers.
#         norm_cfg (dict|None): Config of norm layers.
#         act_cfg (dict): Config of activation layers.
#     """
#
#     def __init__(self, dilations, in_channels, channels, conv_cfg, norm_cfg, act_cfg):
#         super().__init__()
#         self.dilations = dilations
#         self.in_channels = in_channels
#         self.channels = channels
#         self.conv_cfg = conv_cfg
#         self.norm_cfg = norm_cfg
#         self.act_cfg = act_cfg
#
#         for i, dilation in enumerate(dilations):
#             in_channels_i = in_channels + i * channels
#             kernel_size = 1 if dilation == 1 else 3
#             padding = 0 if dilation == 1 else dilation
#             self.append(
#                 ConvModule(
#                     in_channels_i,
#                     channels,
#                     kernel_size,
#                     dilation=dilation,
#                     padding=padding,
#                     conv_cfg=conv_cfg,
#                     norm_cfg=norm_cfg,
#                     act_cfg=act_cfg))
#
#     def forward(self, x):
#         dense_outputs = []
#         for i, module in enumerate(self):
#             if i == 0:
#                 input = x
#             else:
#                 input = torch.cat([x] + dense_outputs[:i], dim=1)
#             out = module(input)
#             dense_outputs.append(out)
#         aspp_outs = torch.cat(dense_outputs, dim=1)
#         return aspp_outs
#
# class DenseDepthwiseSeparableASPPModule(DenseASPPModule):
#     """DenseASPP Module with depthwise separable convolutions."""
#
#     def __init__(self, **kwargs):
#         super().__init__(**kwargs)
#         # Replace ConvModule with DepthwiseSeparableConvModule
#         for i, dilation in enumerate(self.dilations):
#             in_channels_i = self.in_channels + i * self.channels
#             kernel_size = 1 if dilation == 1 else 3
#             padding = 0 if dilation == 1 else dilation
#             self[i] = DepthwiseSeparableConvModule(
#                 in_channels_i,
#                 self.channels,
#                 kernel_size,
#                 dilation=dilation,
#                 padding=padding,
#                 norm_cfg=self.norm_cfg,
#                 act_cfg=self.act_cfg)
#
# @MODELS.register_module()
# class DenseASPPHead(BaseDecodeHead):
#     """DenseASPPHead with dense connections in ASPP module.
#
#     Args:
#         dilations (tuple[int]): Dilation rates for DenseASPP module.
#             Default: (1, 6, 12, 18).
#     """
#
#     def __init__(self, dilations=(1, 6, 12, 18), **kwargs):
#         super().__init__(**kwargs)
#         assert isinstance(dilations, (list, tuple))
#         self.dilations = dilations
#         self.image_pool = nn.Sequential(
#             nn.AdaptiveAvgPool2d(1),
#             ConvModule(
#                 self.in_channels,
#                 self.channels,
#                 1,
#                 conv_cfg=self.conv_cfg,
#                 norm_cfg=self.norm_cfg,
#                 act_cfg=self.act_cfg))
#         self.aspp_modules = DenseASPPModule(
#             dilations=self.dilations,
#             in_channels=self.in_channels,
#             channels=self.channels,
#             conv_cfg=self.conv_cfg,
#             norm_cfg=self.norm_cfg,
#             act_cfg=self.act_cfg)
#         self.bottleneck = ConvModule(
#             (len(dilations) + 1) * self.channels,
#             self.channels,
#             3,
#             padding=1,
#             conv_cfg=self.conv_cfg,
#             norm_cfg=self.norm_cfg,
#             act_cfg=self.act_cfg)
#
#     def _forward_feature(self, inputs):
#         x = self._transform_inputs(inputs)
#         aspp_outs = [
#             resize(
#                 self.image_pool(x),
#                 size=x.size()[2:],
#                 mode='bilinear',
#                 align_corners=self.align_corners)
#         ]
#         aspp_outs.append(self.aspp_modules(x))
#         aspp_outs = torch.cat(aspp_outs, dim=1)
#         feats = self.bottleneck(aspp_outs)
#         return feats
#
#     def forward(self, inputs):
#         output = self._forward_feature(inputs)
#         output = self.cls_seg(output)
#         return output
#
# @MODELS.register_module()
# class DenseDepthwiseSeparableASPPHead(BaseDecodeHead):
#     """Encoder-Decoder with DenseASPP and depthwise separable convolutions.
#
#     Args:
#         c1_in_channels (int): The input channels of c1 decoder. If is 0,
#             no decoder will be used.
#         c1_channels (int): The intermediate channels of c1 decoder.
#         dilations (tuple[int]): Dilation rates for DenseASPP module.
#     """
#
#     def __init__(self, c1_in_channels, c1_channels, dilations=(1, 6, 12, 18), **kwargs):
#         super().__init__(**kwargs)
#         assert isinstance(dilations, (list, tuple))
#         self.dilations = dilations
#         self.c1_in_channels = c1_in_channels
#         self.c1_channels = c1_channels
#
#         self.image_pool = nn.Sequential(
#             nn.AdaptiveAvgPool2d(1),
#             ConvModule(
#                 self.in_channels,
#                 self.channels,
#                 1,
#                 conv_cfg=self.conv_cfg,
#                 norm_cfg=self.norm_cfg,
#                 act_cfg=self.act_cfg))
#         self.aspp_modules = DenseDepthwiseSeparableASPPModule(
#             dilations=self.dilations,
#             in_channels=self.in_channels,
#             channels=self.channels,
#             conv_cfg=self.conv_cfg,
#             norm_cfg=self.norm_cfg,
#             act_cfg=self.act_cfg)
#         self.bottleneck = ConvModule(
#             (len(dilations) + 1) * self.channels,
#             self.channels,
#             3,
#             padding=1,
#             conv_cfg=self.conv_cfg,
#             norm_cfg=self.norm_cfg,
#             act_cfg=self.act_cfg)
#
#         if c1_in_channels > 0:
#             self.c1_bottleneck = ConvModule(
#                 c1_in_channels,
#                 c1_channels,
#                 1,
#                 conv_cfg=self.conv_cfg,
#                 norm_cfg=self.norm_cfg,
#                 act_cfg=self.act_cfg)
#         else:
#             self.c1_bottleneck = None
#
#         self.sep_bottleneck = nn.Sequential(
#             DepthwiseSeparableConvModule(
#                 self.channels + c1_channels,
#                 self.channels,
#                 3,
#                 padding=1,
#                 norm_cfg=self.norm_cfg,
#                 act_cfg=self.act_cfg),
#             DepthwiseSeparableConvModule(
#                 self.channels,
#                 self.channels,
#                 3,
#                 padding=1,
#                 norm_cfg=self.norm_cfg,
#                 act_cfg=self.act_cfg))
#
#     def forward(self, inputs):
#         x = self._transform_inputs(inputs)
#         aspp_outs = [
#             resize(
#                 self.image_pool(x),
#                 size=x.size()[2:],
#                 mode='bilinear',
#                 align_corners=self.align_corners)
#         ]
#         aspp_outs.append(self.aspp_modules(x))
#         aspp_outs = torch.cat(aspp_outs, dim=1)
#         output = self.bottleneck(aspp_outs)
#
#         if self.c1_bottleneck is not None:
#             c1_output = self.c1_bottleneck(inputs[0])
#             output = resize(
#                 input=output,
#                 size=c1_output.shape[2:],
#                 mode='bilinear',
#                 align_corners=self.align_corners)
#             output = torch.cat([output, c1_output], dim=1)
#         output = self.sep_bottleneck(output)
#         output = self.cls_seg(output)
#         return output

# Strip
# Copyright (c) OpenMMLab. All rights reserved.
# import torch
# import torch.nn as nn
# from mmcv.cnn import ConvModule, DepthwiseSeparableConvModule
#
# from mmseg.registry import MODELS
# from ..utils import resize
# from .decode_head import BaseDecodeHead
#
#
# class StripPooling(nn.Module):
#     """Strip Pooling模块，输出通道与其他分支一致"""
#
#     def __init__(self, in_channels, out_channels, pool_size=(1, 20)):
#         super().__init__()
#         self.pool_h = nn.AdaptiveAvgPool2d(pool_size[0])  # 垂直条池化
#         self.pool_w = nn.AdaptiveAvgPool2d(pool_size[1])  # 水平条池化
#
#         # 通道调整卷积
#         self.conv = ConvModule(
#             in_channels,
#             out_channels,
#             kernel_size=1,
#             norm_cfg=dict(type='BN', requires_grad=True),  # 根据实际需求添加norm和act
#             act_cfg=dict(type='GELU')
#             # norm_cfg=None,  # 根据实际需求添加norm和act
#             # act_cfg=None
#         )
#
#     def forward(self, x):
#         _, _, h, w = x.size()
#         # 垂直条池化分支
#         x_h = self.pool_h(x)
#         x_h = resize(x_h, size=(h, w), mode='bilinear', align_corners=False)
#
#         # 水平条池化分支
#         x_w = self.pool_w(x)
#         x_w = resize(x_w, size=(h, w), mode='bilinear', align_corners=False)
#
#         # 合并并调整通道
#         out = x_h + x_w
#         out = self.conv(out)  # 输出通道数与其他分支一致
#         return out
#
#
# class DenseASPPModule(nn.ModuleList):
#     """DenseASPP Module with dense connections.
#
#     Args:
#         dilations (tuple[int]): Dilation rate of each layer.
#         in_channels (int): Input channels.
#         channels (int): Channels after modules, before conv_seg.
#         conv_cfg (dict|None): Config of conv layers.
#         norm_cfg (dict|None): Config of norm layers.
#         act_cfg (dict): Config of activation layers.
#     """
#
#     def __init__(self, dilations, in_channels, channels, conv_cfg, norm_cfg, act_cfg):
#         super().__init__()
#         self.dilations = dilations
#         self.in_channels = in_channels
#         self.channels = channels
#         self.conv_cfg = conv_cfg
#         self.norm_cfg = norm_cfg
#         self.act_cfg = act_cfg
#
#         for i, dilation in enumerate(dilations):
#             in_channels_i = in_channels + i * channels
#             kernel_size = 1 if dilation == 1 else 3
#             padding = 0 if dilation == 1 else dilation
#             self.append(
#                 ConvModule(
#                     in_channels_i,
#                     channels,
#                     kernel_size,
#                     dilation=dilation,
#                     padding=padding,
#                     conv_cfg=conv_cfg,
#                     norm_cfg=norm_cfg,
#                     act_cfg=act_cfg))
#
#     def forward(self, x):
#         dense_outputs = []
#         for i, module in enumerate(self):
#             if i == 0:
#                 input = x
#             else:
#                 input = torch.cat([x] + dense_outputs[:i], dim=1)
#             out = module(input)
#             dense_outputs.append(out)
#         aspp_outs = torch.cat(dense_outputs, dim=1)
#         return aspp_outs
#
#
# class DenseDepthwiseSeparableASPPModule(DenseASPPModule):
#     """DenseASPP Module with depthwise separable convolutions."""
#
#     def __init__(self, **kwargs):
#         super().__init__(**kwargs)
#         # Replace ConvModule with DepthwiseSeparableConvModule
#         for i, dilation in enumerate(self.dilations):
#             in_channels_i = self.in_channels + i * self.channels
#             kernel_size = 1 if dilation == 1 else 3
#             padding = 0 if dilation == 1 else dilation
#             self[i] = DepthwiseSeparableConvModule(
#                 in_channels_i,
#                 self.channels,
#                 kernel_size,
#                 dilation=dilation,
#                 padding=padding,
#                 norm_cfg=self.norm_cfg,
#                 act_cfg=self.act_cfg)
#
#
# @MODELS.register_module()
# class DenseASPPHeadWithStripPooling(BaseDecodeHead):
#     """改进后的DenseASPPHead，使用Strip Pooling替换原池化分支"""
#
#     def __init__(self, dilations=(1, 6, 12, 18), **kwargs):
#         super().__init__(**kwargs)
#         self.dilations = dilations
#
#         # 替换原image_pool为Strip Pooling
#         self.strip_pool = StripPooling(
#             in_channels=self.in_channels,
#             out_channels=self.channels  # 确保输出通道数与其他分支一致
#         )
#
#         self.aspp_modules = DenseASPPModule(
#             dilations=self.dilations,
#             in_channels=self.in_channels,
#             channels=self.channels,
#             conv_cfg=self.conv_cfg,
#             norm_cfg=self.norm_cfg,
#             act_cfg=self.act_cfg
#         )
#
#         self.bottleneck = ConvModule(
#             (len(dilations) + 1) * self.channels,  # 包含Strip Pooling分支
#             self.channels,
#             kernel_size=3,
#             padding=1,
#             conv_cfg=self.conv_cfg,
#             norm_cfg=self.norm_cfg,
#             act_cfg=self.act_cfg
#         )
#
#     def _forward_feature(self, inputs):
#         x = self._transform_inputs(inputs)
#
#         # Strip Pooling分支
#         strip_out = resize(
#             self.strip_pool(x),
#             size=x.size()[2:],
#             mode='bilinear',
#             align_corners=self.align_corners
#         )
#
#         # DenseASPP分支
#         aspp_out = self.aspp_modules(x)
#
#         # 合并所有分支
#         fused = torch.cat([strip_out, aspp_out], dim=1)
#         feats = self.bottleneck(fused)
#         return feats
#
#     def forward(self, inputs):
#         output = self._forward_feature(inputs)
#         output = self.cls_seg(output)
#         return output
#
#
# @MODELS.register_module()
# class DenseDepthwiseSeparableASPPHeadWithStripPooling(BaseDecodeHead):
#     def __init__(self, c1_in_channels, c1_channels, dilations=(1, 6, 12, 18), **kwargs):
#         super().__init__(**kwargs)
#         self.dilations = dilations
#         self.c1_in_channels = c1_in_channels
#         self.c1_channels = c1_channels
#
#         # 替换原image_pool为Strip Pooling
#         self.strip_pool = StripPooling(
#             in_channels=self.in_channels,
#             out_channels=self.channels  # 输出通道与其他分支对齐
#         )
#
#         # 使用深度可分离卷积的DenseASPP模块
#         self.aspp_modules = DenseDepthwiseSeparableASPPModule(
#             dilations=self.dilations,
#             in_channels=self.in_channels,
#             channels=self.channels,
#             conv_cfg=self.conv_cfg,
#             norm_cfg=self.norm_cfg,
#             act_cfg=self.act_cfg
#         )
#
#         # Bottleneck和后续逻辑保持不变
#         self.bottleneck = ConvModule(
#             (len(dilations) + 1) * self.channels,  # Strip Pooling分支占1个通道
#             self.channels,
#             kernel_size=3,
#             padding=1,
#             conv_cfg=self.conv_cfg,
#             norm_cfg=self.norm_cfg,
#             act_cfg=self.act_cfg
#         )
#
#         if c1_in_channels > 0:
#             self.c1_bottleneck = ConvModule(
#                 c1_in_channels,
#                 c1_channels,
#                 1,
#                 conv_cfg=self.conv_cfg,
#                 norm_cfg=self.norm_cfg,
#                 act_cfg=self.act_cfg
#             )
#         else:
#             self.c1_bottleneck = None
#
#         self.sep_bottleneck = nn.Sequential(
#             DepthwiseSeparableConvModule(
#                 self.channels + c1_channels,
#                 self.channels,
#                 3,
#                 padding=1,
#                 norm_cfg=self.norm_cfg,
#                 act_cfg=self.act_cfg
#             ),
#             DepthwiseSeparableConvModule(
#                 self.channels,
#                 self.channels,
#                 3,
#                 padding=1,
#                 norm_cfg=self.norm_cfg,
#                 act_cfg=self.act_cfg
#             )
#         )
#
#     def forward(self, inputs):
#         x = self._transform_inputs(inputs)
#
#         # Strip Pooling分支
#         strip_out = resize(
#             self.strip_pool(x),
#             size=x.size()[2:],
#             mode='bilinear',
#             align_corners=self.align_corners
#         )
#
#         # DenseASPP分支
#         aspp_out = self.aspp_modules(x)
#
#         # 合并所有分支
#         fused = torch.cat([strip_out, aspp_out], dim=1)
#         output = self.bottleneck(fused)
#
#         # 后续逻辑与原代码一致
#         if self.c1_bottleneck is not None:
#             c1_output = self.c1_bottleneck(inputs[0])
#             output = resize(
#                 input=output,
#                 size=c1_output.shape[2:],
#                 mode='bilinear',
#                 align_corners=self.align_corners
#             )
#             output = torch.cat([output, c1_output], dim=1)
#             output = self.sep_bottleneck(output)
#
#         output = self.cls_seg(output)
#         return output