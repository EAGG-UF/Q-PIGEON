#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
baseline/fno/fno2d.py

Fourier Neural Operator baseline for 2-D grain-growth forecasting.

Design goals:
    - stay close to Peivaste et al. (2025) architecture choices
    - keep training/evaluation protocol compatible with ConvLSTM baseline
    - support variable spatial resolutions without retraining the topology
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv2d(nn.Module):
    """2-D spectral convolution with truncated Fourier modes."""

    def __init__(self, in_channels: int, out_channels: int, modes1: int, modes2: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2

        scale = 1.0 / (in_channels * out_channels)
        self.weight_pos = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )
        self.weight_neg = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )

    @staticmethod
    def compl_mul2d(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        # x: (B, C_in, H, Wf), w: (C_in, C_out, Hm, Wm) -> (B, C_out, Hm, Wm)
        return torch.einsum("bixy,ioxy->boxy", x, w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x = x.float()
        bsz, _, h, w = x.shape
        x_ft = torch.fft.rfft2(x, norm="ortho")
        out_ft = torch.zeros(
            bsz,
            self.out_channels,
            h,
            w // 2 + 1,
            dtype=torch.cfloat,
            device=x.device,
        )

        m1 = min(self.modes1, h)
        m2 = min(self.modes2, w // 2 + 1)
        if m1 > 0 and m2 > 0:
            out_ft[:, :, :m1, :m2] = self.compl_mul2d(
                x_ft[:, :, :m1, :m2],
                self.weight_pos[:, :, :m1, :m2],
            )
            out_ft[:, :, -m1:, :m2] = self.compl_mul2d(
                x_ft[:, :, -m1:, :m2],
                self.weight_neg[:, :, :m1, :m2],
            )

        out = torch.fft.irfft2(out_ft, s=(h, w), norm="ortho")
        return out.to(in_dtype)


class FNOBlock2d(nn.Module):
    """Single FNO block: spectral branch + pointwise branch + GELU."""

    def __init__(self, width: int, modes1: int, modes2: int):
        super().__init__()
        self.spectral = SpectralConv2d(width, width, modes1, modes2)
        self.local = nn.Conv2d(width, width, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.spectral(x) + self.local(x))


class FNO2dOneStep(nn.Module):
    """
    One-step FNO predictor wrapped with ConvLSTM-compatible IO signatures.

    Input:
        x: (B, T_in, C=1, H, W)
    Output:
        y: (B, n_out, C=1, H, W)

    Temporal compatibility:
        - uses the last input frame as one-step condition
        - if n_out > 1, performs internal autoregressive rollout
    """

    def __init__(
        self,
        in_ch: int = 1,
        out_ch: int = 1,
        modes1: int = 20,
        modes2: int = 20,
        width: int = 128,
        n_layers: int = 4,
        fc_dim: int = 128,
        add_grid: bool = True,
        out_sigmoid: bool = True,
    ):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.modes1 = modes1
        self.modes2 = modes2
        self.width = width
        self.n_layers = n_layers
        self.fc_dim = fc_dim
        self.add_grid = add_grid
        self.out_sigmoid = out_sigmoid

        lift_in = in_ch + (2 if add_grid else 0)
        self.fc0 = nn.Linear(lift_in, width)
        self.blocks = nn.ModuleList(
            [FNOBlock2d(width=width, modes1=modes1, modes2=modes2) for _ in range(n_layers)]
        )
        self.fc1 = nn.Linear(width, fc_dim)
        self.fc2 = nn.Linear(fc_dim, out_ch)

        self.cfg = {
            "in_ch": in_ch,
            "out_ch": out_ch,
            "modes1": modes1,
            "modes2": modes2,
            "width": width,
            "n_layers": n_layers,
            "fc_dim": fc_dim,
            "add_grid": add_grid,
            "out_sigmoid": out_sigmoid,
        }

    def _make_grid(self, bsz: int, h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        y = torch.linspace(0.0, 1.0, h, device=device, dtype=dtype)
        x = torch.linspace(0.0, 1.0, w, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        grid = torch.stack([yy, xx], dim=-1)  # (H, W, 2)
        return grid.unsqueeze(0).expand(bsz, h, w, 2)

    def _forward_frame(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        bsz, _, h, w = x.shape
        z = x.permute(0, 2, 3, 1)  # (B, H, W, C)
        if self.add_grid:
            grid = self._make_grid(bsz, h, w, x.device, x.dtype)
            z = torch.cat([z, grid], dim=-1)

        z = self.fc0(z)                   # (B, H, W, width)
        z = z.permute(0, 3, 1, 2)         # (B, width, H, W)
        for blk in self.blocks:
            z = blk(z)

        z = z.permute(0, 2, 3, 1)         # (B, H, W, width)
        z = F.gelu(self.fc1(z))
        z = self.fc2(z)                   # (B, H, W, out_ch)
        z = z.permute(0, 3, 1, 2)         # (B, out_ch, H, W)
        if self.out_sigmoid:
            z = torch.sigmoid(z)
        return z

    def forward(self, x: torch.Tensor, n_out: int = 1) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError(f"Expected x shape (B, T, C, H, W), got {tuple(x.shape)}")
        if n_out < 1:
            raise ValueError(f"n_out must be >= 1, got {n_out}")

        cur = x[:, -1]  # use last frame as one-step condition
        preds = []
        for _ in range(n_out):
            cur = self._forward_frame(cur)
            preds.append(cur.unsqueeze(1))
        return torch.cat(preds, dim=1)


def save_checkpoint(model: FNO2dOneStep, path: str | Path, extra_dict: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model_state_dict": model.state_dict(), "model_cfg": model.cfg}
    if extra_dict:
        payload.update(extra_dict)
    torch.save(payload, str(path))
    print(f"[save_checkpoint] Saved: {path}")


def load_checkpoint(path: str | Path, device: torch.device | None = None) -> tuple[FNO2dOneStep, dict]:
    if device is None:
        device = torch.device("cpu")
    ckpt = torch.load(str(path), map_location=device)
    model = FNO2dOneStep(**ckpt["model_cfg"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    print(f"[load_checkpoint] Loaded: {path}")
    return model, ckpt
