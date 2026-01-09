import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
        )
    def forward(self, x): return self.net(x)

class FromRGB(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(3, ch, 1)
    def forward(self, x): return self.conv(x)

class Discriminator(nn.Module):
    def __init__(self, base_ch=32):
        super().__init__()

        # каналы по стадиям: 4, 8, 16, 32, 64
        channels = [base_ch, base_ch*2, base_ch*4, base_ch*8, base_ch*8]

        self.from_rgb = nn.ModuleList([
            FromRGB(channels[i]) for i in range(len(channels))
        ])

        self.blocks = nn.ModuleList([
            ConvBlock(channels[i], channels[i+1])
            for i in range(len(channels)-1)
        ])

        self.final_conv = ConvBlock(channels[-1], channels[-1])
        self.fc = nn.Linear(channels[-1], 1)

    def forward(self, x, stage, alpha):
        # fromRGB + fade-in
        if stage > 0 and alpha < 1.0:
            down = F.avg_pool2d(x, 2)
            prev = self.from_rgb[stage - 1](down)
            curr = self.from_rgb[stage](x)
            x = alpha * curr + (1 - alpha) * prev
        else:
            x = self.from_rgb[stage](x)

        # main blocks
        for i in reversed(range(stage)):
            x = self.blocks[i](x)
            x = F.avg_pool2d(x, 2)

        # финальный блок (4x4)
        x = self.final_conv(x)

        # global average pooling
        x = torch.mean(x, dim=[2, 3])
        return self.fc(x)
