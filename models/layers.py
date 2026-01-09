import math
import torch
import torch.nn as nn


class PixelNorm(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x / torch.sqrt(torch.mean(x ** 2, dim=1, keepdim=True) + 1e-8)


class EqualizedConv2d(nn.Module):
    def __init__(self, in_ch, out_ch, kernel, padding):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel, padding=padding)
        nn.init.normal_(self.conv.weight)
        self.scale = math.sqrt(2 / (in_ch * kernel * kernel))

    def forward(self, x):
        return self.conv(x * self.scale)


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = EqualizedConv2d(in_ch, out_ch, 3, 1)
        self.conv2 = EqualizedConv2d(out_ch, out_ch, 3, 1)
        self.lrelu = nn.LeakyReLU(0.2)
        self.pn = PixelNorm()

    def forward(self, x):
        x = self.lrelu(self.conv1(x))
        x = self.pn(x)
        x = self.lrelu(self.conv2(x))
        x = self.pn(x)
        return x


class MinibatchStdDev(nn.Module):
    def forward(self, x):
        std = torch.std(x, dim=0, keepdim=True)
        mean_std = std.mean().view(1, 1, 1, 1)
        mean_std = mean_std.expand(x.size(0), 1, x.size(2), x.size(3))
        return torch.cat([x, mean_std], dim=1)
