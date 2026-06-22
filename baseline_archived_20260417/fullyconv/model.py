from __future__ import annotations

import torch
import torch.nn as nn


class ResidualConvBlock(nn.Module):
    def __init__(self, ch: int, dilation: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(ch),
            nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class FullyConvQAModel(nn.Module):
    def __init__(self, in_ch: int = 3, hidden_ch: int = 48, depth: int = 6, out_ch: int = 3) -> None:
        super().__init__()
        dilations = [1, 2, 4, 8, 4, 2][:depth]
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, hidden_ch, 5, padding=2, bias=False),
            nn.BatchNorm2d(hidden_ch),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(*[ResidualConvBlock(hidden_ch, d) for d in dilations])
        self.head = nn.Conv2d(hidden_ch, out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.stem(x)
        z = self.blocks(z)
        out = self.head(z)
        return torch.cat([torch.sigmoid(out[:, :1]), torch.sigmoid(out[:, 1:])], dim=1)
