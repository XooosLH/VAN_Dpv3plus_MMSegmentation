# mmseg/models/decode_heads/depthwise_separable_dense_aspp_headd.py

import torch
import torch.nn as nn
from mmcv.cnn import ConvModule, DepthwiseSeparableConvModule
from mmseg.registry import MODELS
from mmseg.models.decode_heads.aspp_head import ASPPHead
from mmseg.models.decode_heads.strip_pooling import StripPooling
from mmseg.models.decode_heads.aspp_head import resize  # 确保 resize 函数已被导入
from mmseg.models.decode_heads.psa import PSA_s  # 引入 PSA_s 模块



# mmseg/models/decode_heads/depthwise_separable_dense_aspp_headd.py

@MODELS.register_module()
class DepthwiseSeparableDenseASPPHead(ASPPHead):
    """带有密集空洞分离卷积和条带池化的编码器-解码器头，用于语义图像分割。

    该头部受 `DeepLabV3+ <https://arxiv.org/abs/1802.02611>`_ 启发。

    Args:
        c1_in_channels (int): c1 解码器的输入通道数。如果为 0，则不使用 c1 解码器。
        c1_channels (int): c1 解码器的中间通道数。
        pool_size (int): 条带池化窗口的大小。
        **kwargs: 其他传递给父类 `ASPPHead` 的关键字参数。
    """

    def __init__(self, c1_in_channels, c1_channels, pool_size=32, **kwargs):
        super().__init__(**kwargs)
        assert c1_in_channels >= 0, "c1_in_channels 必须大于等于 0"
        self.aspp_modules = DenseASPPModule(
            dilations=self.dilations,
            in_channels=self.in_channels,
            channels=self.channels,
            conv_cfg=self.conv_cfg,
            norm_cfg=self.norm_cfg,
            act_cfg=self.act_cfg
        )
        if c1_in_channels > 0:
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

        self.strip_pool = StripPooling(
            pool_size=pool_size,
            in_channels=self.in_channels,
            out_channels=self.channels,
            norm_cfg=self.norm_cfg,
            act_cfg=self.act_cfg
        )

        # 瓶颈层，使用深度可分离卷积
        in_channels_bottleneck = self.channels + (c1_channels if c1_in_channels > 0 else 0)
        self.sep_bottleneck = nn.Sequential(
            DepthwiseSeparableConvModule(
                in_channels_bottleneck,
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
        """前向传播。

        Args:
            inputs (list[Tensor]): 多层图像特征的列表。

        Returns:
            Tensor: 分割图，形状为 (batch_size, num_classes, H, W)。
        """
        x = self._transform_inputs(inputs)

        # 使用 Strip Pooling 替换原有的 image_pool
        strip_out = self.strip_pool(x)

        # 使用 DenseASPP 模块
        aspp_outs = self.aspp_modules(x)

        # 将 Strip Pooling 的输出和 DenseASPP 的输出拼接
        aspp_outs = [strip_out] + aspp_outs
        aspp_outs = torch.cat(aspp_outs, dim=1)

        # 通过瓶颈层
        output = self.bottleneck(aspp_outs)

        if self.c1_bottleneck is not None:
            c1_output = self.c1_bottleneck(inputs[0])
            output = resize(
                input=output,
                size=c1_output.shape[2:],
                mode='bilinear',
                align_corners=self.align_corners
            )
            output = torch.cat([output, c1_output], dim=1)

        # 通过深度可分离瓶颈层
        output = self.sep_bottleneck(output)

        # 分类层
        output = self.cls_seg(output)
        return output


# mmseg/models/decode_heads/depthwise_separable_dense_aspp_headd.py
@MODELS.register_module()
class DenseASPPModule(nn.ModuleList):
    """密集空洞空间金字塔池化（DenseASPP）模块，使用深度可分离卷积。

    Args:
        dilations (tuple[int]): 每层的膨胀率。
        in_channels (int): 输入通道数。
        channels (int): 每个模块的输出通道数。
        conv_cfg (dict | None): 卷积层的配置。
        norm_cfg (dict | None): 归一化层的配置。
        act_cfg (dict): 激活层的配置。
    """

    def __init__(self, dilations, in_channels, channels, conv_cfg, norm_cfg, act_cfg):
        super(DenseASPPModule, self).__init__()
        self.dilations = dilations
        self.in_channels = in_channels
        self.channels = channels
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        self.act_cfg = act_cfg

        # 初始化 DenseASPP 分支，使用深度可分离卷积
        for i, dilation in enumerate(dilations):
            module_in_channels = in_channels + i * channels
            self.append(
                DepthwiseSeparableConvModule(
                    module_in_channels,
                    channels,
                    kernel_size=3,
                    dilation=dilation,
                    padding=dilation,
                    norm_cfg=self.norm_cfg,
                    act_cfg=self.act_cfg
                )
            )

    def forward(self, x):
        """前向传播，具有密集连接。

        Args:
            x (Tensor): 输入特征图，形状为 (batch_size, in_channels, H, W)。

        Returns:
            list[Tensor]: 多尺度特征列表。
        """
        features = [x]
        aspp_outs = []
        for module in self:
            # 将之前所有特征拼接作为输入
            concatenated_features = torch.cat(features, dim=1)
            out = module(concatenated_features)
            features.append(out)
            aspp_outs.append(out)
        return aspp_outs


@MODELS.register_module()
class DepthwiseSeparableDenseASPPHeadWithPSA(DepthwiseSeparableDenseASPPHead):
    """Depthwise Separable DenseASPPHead with PSA_s module."""

    def __init__(self, c1_in_channels, c1_channels, pool_size=32, **kwargs):
        super().__init__(c1_in_channels=c1_in_channels, c1_channels=c1_channels, pool_size=pool_size, **kwargs)

        # Add PSA_s module after DenseASPP processing
        self.psa_s = PSA_s(inplanes=self.channels, planes=self.channels)

    def forward(self, inputs):
        x = self._transform_inputs(inputs)

        # 使用 Strip Pooling 替换原有的 image_pool
        strip_out = self.strip_pool(x)

        # 使用 DenseASPP 模块
        aspp_outs = self.aspp_modules(x)

        # 将 Strip Pooling 的输出和 DenseASPP 的输出拼接
        aspp_outs = [strip_out] + aspp_outs
        aspp_outs = torch.cat(aspp_outs, dim=1)

        # 通过瓶颈层
        output = self.bottleneck(aspp_outs)

        if self.c1_bottleneck is not None:
            c1_output = self.c1_bottleneck(inputs[0])
            output = resize(
                input=output,
                size=c1_output.shape[2:],
                mode='bilinear',
                align_corners=self.align_corners
            )
            output = torch.cat([output, c1_output], dim=1)

        # Apply Depthwise Separable bottleneck layer
        output = self.sep_bottleneck(output)

        # Apply PSA_s module for additional spatial and channel attention
        output = self.psa_s(output)

        # Classification layer
        output = self.cls_seg(output)
        return output
