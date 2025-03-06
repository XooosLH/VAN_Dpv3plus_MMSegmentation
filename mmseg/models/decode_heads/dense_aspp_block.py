import torch
import torch.nn as nn

class _DenseASPPBlock(nn.Module):
    """DenseASPP Block."""

    def __init__(self, in_channels, growth_rate, out_channels, norm_layer=None):
        super(_DenseASPPBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, growth_rate, kernel_size=3, padding=1)
        self.norm1 = norm_layer(growth_rate) if norm_layer else nn.Identity()
        self.relu1 = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(growth_rate, growth_rate, kernel_size=3, padding=1)
        self.norm2 = norm_layer(growth_rate) if norm_layer else nn.Identity()
        self.relu2 = nn.ReLU(inplace=True)

        self.conv3 = nn.Conv2d(growth_rate, out_channels, kernel_size=3, padding=1)
        self.norm3 = norm_layer(out_channels) if norm_layer else nn.Identity()

    def forward(self, x):
        x1 = self.relu1(self.norm1(self.conv1(x)))
        x2 = self.relu2(self.norm2(self.conv2(x1)))
        return self.norm3(self.conv3(x2))
