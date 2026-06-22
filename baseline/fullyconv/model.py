from __future__ import annotations

import torch
import torch.nn as nn


class ResidualConvBlock(nn.Module):
    def __init__(self, ch: int, dilation: int, padding_mode: str = "circular") -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, padding_mode=padding_mode, bias=False),
            nn.BatchNorm2d(ch),
            nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=1, padding_mode=padding_mode, bias=False),
            nn.BatchNorm2d(ch),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class FullyConvQAModel(nn.Module):
    def __init__(
        self,
        in_ch: int = 1,
        hidden_ch: int = 48,
        depth: int = 6,
        out_ch: int = 1,
        padding_mode: str = "circular",
    ) -> None:
        super().__init__()
        dilations = [1, 2, 4, 8, 4, 2][:depth]
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, hidden_ch, 5, padding=2, padding_mode=padding_mode, bias=False),
            nn.BatchNorm2d(hidden_ch),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(*[ResidualConvBlock(hidden_ch, d, padding_mode=padding_mode) for d in dilations])
        self.head = nn.Conv2d(hidden_ch, out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.head(self.blocks(self.stem(x))))
