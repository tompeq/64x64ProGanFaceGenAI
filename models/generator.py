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

class ToRGB(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, 3, 1)
    def forward(self, x): return self.conv(x)

class Generator(nn.Module):
    def __init__(self, z_dim=64, base_ch=32):
        super().__init__()
        self.z_dim = z_dim
        self.base_ch = base_ch

        self.fc = nn.Sequential(
            nn.Linear(z_dim, base_ch * 4 * 4),
            nn.LeakyReLU(0.2, inplace=True)
        )

        self.blocks = nn.ModuleList([
            ConvBlock(base_ch, base_ch),
            ConvBlock(base_ch, base_ch),
            ConvBlock(base_ch, base_ch),
            ConvBlock(base_ch, base_ch)
        ])

        self.to_rgb = nn.ModuleList([ToRGB(base_ch) for _ in range(5)])

    def forward(self, z, stage, alpha):
        b = z.size(0)
        x = self.fc(z).view(b, self.base_ch, 4, 4)

        if stage == 0:
            return self.to_rgb[0](x)

        for i in range(stage):
            x = F.interpolate(x, scale_factor=2, mode='nearest')
            x = self.blocks[i](x)

        curr = self.to_rgb[stage](x)

        if alpha < 1.0:
            prev = F.interpolate(x, scale_factor=0.5, mode='nearest')
            prev = self.to_rgb[stage - 1](prev)
            prev = F.interpolate(prev, scale_factor=2, mode='nearest')
            return alpha * curr + (1 - alpha) * prev

        return curr