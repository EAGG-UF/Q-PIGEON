from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, padding_mode: str = "circular") -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, padding_mode=padding_mode, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, padding_mode=padding_mode, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.LeakyReLU(0.2, inplace=True)
        self.proj = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.proj(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + residual)


class ConvLSTMCell(nn.Module):
    def __init__(self, in_ch: int, hid_ch: int, kernel: int = 3, padding_mode: str = "circular") -> None:
        super().__init__()
        pad = kernel // 2
        self.gates = nn.Conv2d(
            in_ch + hid_ch,
            4 * hid_ch,
            kernel_size=kernel,
            padding=pad,
            padding_mode=padding_mode,
            bias=True,
        )
        self.hid_ch = hid_ch

    def forward(self, x: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor] | None) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        b, _, h, w = x.shape
        if state is None:
            h_state = x.new_zeros(b, self.hid_ch, h, w)
            c_state = x.new_zeros(b, self.hid_ch, h, w)
        else:
            h_state, c_state = state
        combined = torch.cat([x, h_state], dim=1)
        i, f, g, o = self.gates(combined).chunk(4, dim=1)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        g = torch.tanh(g)
        o = torch.sigmoid(o)
        c_new = f * c_state + i * g
        h_new = o * torch.tanh(c_new)
        return h_new, (h_new, c_new)


class ConvLSTM(nn.Module):
    def __init__(
        self,
        in_ch: int,
        hid_ch: int,
        n_layers: int = 2,
        kernel: int = 3,
        padding_mode: str = "circular",
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                ConvLSTMCell(
                    in_ch if i == 0 else hid_ch,
                    hid_ch,
                    kernel,
                    padding_mode=padding_mode,
                )
                for i in range(n_layers)
            ]
        )

    def forward(self, x: torch.Tensor, n_out: int | None = None) -> torch.Tensor:
        b, t_in, _, _, _ = x.shape
        if n_out is None:
            n_out = t_in
        states = [None] * len(self.layers)
        inp = None
        for t in range(t_in):
            inp = x[:, t]
            for li, cell in enumerate(self.layers):
                inp, states[li] = cell(inp, states[li])
        outputs = []
        for _ in range(n_out):
            for li, cell in enumerate(self.layers):
                inp, states[li] = cell(inp, states[li])
            outputs.append(inp.unsqueeze(1))
        return torch.cat(outputs, dim=1)


class Encoder(nn.Module):
    def __init__(self, in_ch: int = 1, base_ch: int = 32, padding_mode: str = "circular") -> None:
        super().__init__()
        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, c1, kernel_size=3, padding=1, padding_mode=padding_mode, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.res1 = ResidualBlock(c1, c1, padding_mode=padding_mode)
        self.down1 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, padding_mode=padding_mode, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.res2 = ResidualBlock(c2, c2, padding_mode=padding_mode)
        self.down2 = nn.Sequential(
            nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1, padding_mode=padding_mode, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.res3 = ResidualBlock(c3, c3, padding_mode=padding_mode)
        self.out_ch = c3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.stem(x)
        z = self.res1(z)
        z = self.down1(z)
        z = self.res2(z)
        z = self.down2(z)
        z = self.res3(z)
        return z


class Decoder(nn.Module):
    def __init__(self, in_ch: int, base_ch: int = 32, out_ch: int = 1, padding_mode: str = "circular") -> None:
        super().__init__()
        c1, c2 = base_ch * 2, base_ch
        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(in_ch, c1, kernel_size=3, padding=1, padding_mode=padding_mode, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.res1 = ResidualBlock(c1, c1, padding_mode=padding_mode)
        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(c1, c2, kernel_size=3, padding=1, padding_mode=padding_mode, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.res2 = ResidualBlock(c2, c2, padding_mode=padding_mode)
        self.head = nn.Sequential(
            nn.Conv2d(c2, out_ch, kernel_size=3, padding=1, padding_mode=padding_mode, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z = self.up1(z)
        z = self.res1(z)
        z = self.up2(z)
        z = self.res2(z)
        return self.head(z)


class ConvLSTMAE(nn.Module):
    def __init__(
        self,
        in_ch: int = 1,
        base_ch: int = 32,
        lstm_hid: int | None = None,
        lstm_layers: int = 2,
        padding_mode: str = "circular",
    ) -> None:
        super().__init__()
        self.encoder = Encoder(in_ch=in_ch, base_ch=base_ch, padding_mode=padding_mode)
        enc_ch = self.encoder.out_ch
        if lstm_hid is None:
            lstm_hid = enc_ch
        self.convlstm = ConvLSTM(in_ch=enc_ch, hid_ch=lstm_hid, n_layers=lstm_layers, padding_mode=padding_mode)
        self.decoder = Decoder(in_ch=lstm_hid, base_ch=base_ch, out_ch=in_ch, padding_mode=padding_mode)

    def forward(self, x: torch.Tensor, n_out: int | None = None) -> torch.Tensor:
        b, t_in, c, h, w = x.shape
        if n_out is None:
            n_out = t_in
        x_flat = x.view(b * t_in, c, h, w)
        z_flat = self.encoder(x_flat)
        _, ec, hc, wc = z_flat.shape
        z = z_flat.view(b, t_in, ec, hc, wc)
        h_lat = self.convlstm(z, n_out=n_out)
        h_flat = h_lat.view(b * n_out, -1, hc, wc)
        p_flat = self.decoder(h_flat)
        return p_flat.view(b, n_out, c, h, w)


def _ssim_loss(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    sigma = 1.5
    coords = torch.arange(window_size, dtype=pred.dtype, device=pred.device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    kernel = g.outer(g).unsqueeze(0).unsqueeze(0)
    pad = window_size // 2
    mu1 = F.conv2d(pred, kernel, padding=pad)
    mu2 = F.conv2d(target, kernel, padding=pad)
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu12 = mu1 * mu2
    s1_sq = F.conv2d(pred ** 2, kernel, padding=pad) - mu1_sq
    s2_sq = F.conv2d(target ** 2, kernel, padding=pad) - mu2_sq
    s12 = F.conv2d(pred * target, kernel, padding=pad) - mu12
    ssim_map = ((2 * mu12 + c1) * (2 * s12 + c2)) / ((mu1_sq + mu2_sq + c1) * (s1_sq + s2_sq + c2))
    return 1.0 - ssim_map.mean()


def _boundary_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=pred.dtype, device=pred.device).view(1, 1, 3, 3)
    ky = kx.transpose(-1, -2)
    gx = F.conv2d(target, kx, padding=1)
    gy = F.conv2d(target, ky, padding=1)
    mag = torch.sqrt(gx ** 2 + gy ** 2 + 1e-8)
    w = mag / (mag.amax(dim=(-1, -2), keepdim=True) + 1e-8)
    return (w * (pred - target) ** 2).mean()


class AdaptiveLoss(nn.Module):
    def __init__(self, t_start: int = 20, t_end: int = 60) -> None:
        super().__init__()
        self.t_start = t_start
        self.t_end = t_end

    def get_weights(self, epoch: int) -> tuple[float, float, float]:
        progress = max(epoch - self.t_start, 0) / max(self.t_end - self.t_start, 1)
        alpha = max(1.0 - progress, 0.5)
        beta = min(progress, 0.25)
        gamma = min(progress, 0.25)
        return alpha, beta, gamma

    def forward(self, pred: torch.Tensor, target: torch.Tensor, epoch: int = 0) -> tuple[torch.Tensor, dict]:
        b, t, c, h, w = pred.shape
        p = pred.view(b * t, c, h, w)
        tgt = target.view(b * t, c, h, w)
        alpha, beta, gamma = self.get_weights(epoch)
        l_mse = F.mse_loss(p, tgt)
        l_ssim = _ssim_loss(p, tgt)
        l_bp = _boundary_loss(p, tgt)
        loss = alpha * l_mse + beta * l_ssim + gamma * l_bp
        return loss, {
            "loss": float(loss.item()),
            "l_mse": float(l_mse.item()),
            "l_ssim": float(l_ssim.item()),
            "l_bp": float(l_bp.item()),
            "alpha": alpha,
            "beta": beta,
            "gamma": gamma,
        }
