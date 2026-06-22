from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, padding_mode: str = "circular") -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, padding_mode=padding_mode, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, padding_mode=padding_mode, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Down(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, padding_mode: str = "circular") -> None:
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_ch, out_ch, padding_mode=padding_mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))


class Up(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, padding_mode: str = "circular") -> None:
        super().__init__()
        self.conv = DoubleConv(in_ch, out_ch, padding_mode=padding_mode)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([skip, x], dim=1))


class UNetQAModel(nn.Module):
    def __init__(self, in_ch: int = 1, base_ch: int = 32, out_ch: int = 1, padding_mode: str = "circular") -> None:
        super().__init__()
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8
        self.stem = DoubleConv(in_ch, c1, padding_mode=padding_mode)
        self.down1 = Down(c1, c2, padding_mode=padding_mode)
        self.down2 = Down(c2, c3, padding_mode=padding_mode)
        self.down3 = Down(c3, c4, padding_mode=padding_mode)
        self.bottleneck = Down(c4, c4, padding_mode=padding_mode)
        self.up3 = Up(c4 + c4, c3, padding_mode=padding_mode)
        self.up2 = Up(c3 + c3, c2, padding_mode=padding_mode)
        self.up1 = Up(c2 + c2, c1, padding_mode=padding_mode)
        self.up0 = Up(c1 + c1, c1, padding_mode=padding_mode)
        self.head = nn.Conv2d(c1, out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.stem(x)
        s1 = self.down1(s0)
        s2 = self.down2(s1)
        s3 = self.down3(s2)
        z = self.bottleneck(s3)
        z = self.up3(z, s3)
        z = self.up2(z, s2)
        z = self.up1(z, s1)
        z = self.up0(z, s0)
        return torch.sigmoid(self.head(z))
