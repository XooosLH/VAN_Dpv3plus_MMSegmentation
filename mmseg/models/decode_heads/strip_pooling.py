# import torch
# import torch.nn as nn
# import torch.nn.functional as F
#
# class StripPooling(nn.Module):
#     """StripPooling module to extract fine-grained spatial features."""
#
#     def __init__(self, in_channels):
#         super(StripPooling, self).__init__()
#         self.in_channels = in_channels
#         self.pool = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
#
#     def forward(self, x):
#         # Apply strip pooling in different directions
#         strip_x = []
#         for i in range(4):
#             strip_x.append(self.pool(x))
#         return torch.cat(strip_x, dim=1)
# mmseg/models/decode_heads/strip_pooling.py

# mmseg/models/decode_heads/strip_pooling.py

import torch
import torch.nn as nn
from mmcv.cnn import ConvModule

class StripPooling(nn.Module):
    """Strip Pooling 模块。

    Args:
        pool_size (int): 池化窗口的大小。
        in_channels (int): 输入通道数。
        out_channels (int): 输出通道数。
        norm_cfg (dict): 归一化层的配置。
        act_cfg (dict): 激活层的配置。
    """

    def __init__(self, pool_size, in_channels, out_channels, norm_cfg=dict(type='BN'), act_cfg=dict(type='ReLU')):
        super(StripPooling, self).__init__()
        self.horizontal_pool = nn.AdaptiveAvgPool2d((1, pool_size))
        self.vertical_pool = nn.AdaptiveAvgPool2d((pool_size, 1))
        self.conv = ConvModule(
            in_channels * 2,
            out_channels,
            kernel_size=1,
            conv_cfg=None,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg
        )

    def forward(self, x):
        """前向传播。

        Args:
            x (Tensor): 输入特征图，形状为 (batch_size, in_channels, H, W)。

        Returns:
            Tensor: 输出特征图，形状为 (batch_size, out_channels, H, W)。
        """
        hp = self.horizontal_pool(x)  # 水平池化
        vp = self.vertical_pool(x)    # 垂直池化

        # 将池化结果调整回原始尺寸
        hp = nn.functional.interpolate(hp, size=x.size()[2:], mode='bilinear', align_corners=False)
        vp = nn.functional.interpolate(vp, size=x.size()[2:], mode='bilinear', align_corners=False)

        # 拼接池化结果
        out = torch.cat([hp, vp], dim=1)
        out = self.conv(out)
        return out

