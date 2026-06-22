#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
baseline/convlstm/convlstm_ae.py

Model definition for the ConvLSTM-AE baseline.

Architecture:
    Encoder (Conv2D + ResidualBlocks)
        -> ConvLSTM layers (spatio-temporal learning)
            -> Decoder (Upsample + ConvTranspose2D + ResidualBlocks + Sigmoid)

Input:
    Grain ID integer maps converted to single-channel ECR (Equivalent Circle
    Radius) float images.  Each pixel value = ECR of its grain, normalised to
    [0, 1] within the frame.

    Shape:  (B, T_in, 1, H, W)   float32, values in [0, 1]

Output:
    Shape:  (B, T_out, 1, H, W)  float32, values in [0, 1]

ECR preprocessing (done outside this file, in the Dataset):
    area_i   = number of pixels with grain_id == i
    ECR_i    = sqrt(area_i / pi)         (equivalent circle radius in pixels)
    image[x,y] = ECR of the grain at pixel (x,y)
    image     /= image.max()             (normalise to [0, 1] per frame)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Residual Block (2-D convolutions)
# ---------------------------------------------------------------------------

class ResidualBlock(nn.Module):
    """
    Standard pre-activation residual block with two 3x3 Conv2D layers.
    Uses LeakyReLU activations to match the paper's architecture diagram.
    A 1x1 projection is added when in_ch != out_ch to align dimensions.
    """

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch,  out_ch, kernel_size=3, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_ch)
        self.act   = nn.LeakyReLU(0.2, inplace=True)

        # Projection shortcut when channel dimensions differ
        self.proj = (
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
            if in_ch != out_ch else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.proj(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + residual)


# ---------------------------------------------------------------------------
# ConvLSTM Cell
# ---------------------------------------------------------------------------

class ConvLSTMCell(nn.Module):
    """
    Single ConvLSTM cell.

    Operates on 4-D tensors (B, C, H, W).  The temporal dimension is handled
    by the ConvLSTM wrapper which unrolls over time steps.

    Parameters
    ----------
    in_ch  : number of input channels
    hid_ch : number of hidden (state) channels
    kernel : convolution kernel size (default 3)
    """

    def __init__(self, in_ch: int, hid_ch: int, kernel: int = 3):
        super().__init__()
        pad = kernel // 2
        # All four gates concatenated into one convolution for efficiency
        self.gates  = nn.Conv2d(
            in_ch + hid_ch, 4 * hid_ch, kernel_size=kernel, padding=pad, bias=True
        )
        self.hid_ch = hid_ch

    def forward(
        self,
        x:     torch.Tensor,
        state: tuple | None,
    ) -> tuple:
        """
        Parameters
        ----------
        x     : (B, in_ch, H, W)
        state : (h, c) each (B, hid_ch, H, W), or None to zero-initialise

        Returns
        -------
        h_new : (B, hid_ch, H, W)
        (h_new, c_new)
        """
        B, _, H, W = x.shape
        if state is None:
            h = x.new_zeros(B, self.hid_ch, H, W)
            c = x.new_zeros(B, self.hid_ch, H, W)
        else:
            h, c = state

        combined = torch.cat([x, h], dim=1)       # (B, in_ch+hid_ch, H, W)
        i, f, g, o = self.gates(combined).chunk(4, dim=1)

        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        g = torch.tanh(g)
        o = torch.sigmoid(o)

        c_new = f * c + i * g
        h_new = o * torch.tanh(c_new)
        return h_new, (h_new, c_new)


# ---------------------------------------------------------------------------
# ConvLSTM (multi-layer, encodes full sequence then decodes n_out frames)
# ---------------------------------------------------------------------------

class ConvLSTM(nn.Module):
    """
    Multi-layer ConvLSTM that encodes an input sequence with teacher-forcing
    then decodes n_out frames autoregressively.

    Parameters
    ----------
    in_ch    : input channels per frame
    hid_ch   : hidden channels for all layers
    n_layers : number of stacked ConvLSTM layers (default 2)
    kernel   : convolution kernel size (default 3)
    """

    def __init__(self, in_ch: int, hid_ch: int, n_layers: int = 2, kernel: int = 3):
        super().__init__()
        layers = []
        for i in range(n_layers):
            ch_in = in_ch if i == 0 else hid_ch
            layers.append(ConvLSTMCell(ch_in, hid_ch, kernel))
        self.layers = nn.ModuleList(layers)
        self.hid_ch = hid_ch

    def forward(
        self,
        x:     torch.Tensor,
        n_out: int | None = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        x     : (B, T_in, C, H, W)
        n_out : number of output frames to generate (defaults to T_in)

        Returns
        -------
        outputs : (B, n_out, hid_ch, H, W)
        """
        B, T_in, C, H, W = x.shape
        if n_out is None:
            n_out = T_in

        states = [None] * len(self.layers)

        # Encoding: teacher-forced over input sequence
        inp = None
        for t in range(T_in):
            inp = x[:, t]                        # (B, C, H, W)
            for li, cell in enumerate(self.layers):
                inp, states[li] = cell(inp, states[li])

        # Decoding: autoregressive generation starting from last hidden state
        outputs = []
        for _ in range(n_out):
            for li, cell in enumerate(self.layers):
                inp, states[li] = cell(inp, states[li])
            outputs.append(inp.unsqueeze(1))     # (B, 1, hid_ch, H, W)

        return torch.cat(outputs, dim=1)         # (B, n_out, hid_ch, H, W)


# ---------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------

class Encoder(nn.Module):
    """
    Spatial encoder applied independently to each frame.

    Architecture (matches Fig. 3 of the paper):
        Conv2d(1  -> base_ch)  + LeakyReLU
        ResidualBlock(base_ch)
        Conv2d(base_ch -> 2*base_ch, stride=2) + LeakyReLU   <- downsample x2
        ResidualBlock(2*base_ch)
        Conv2d(2*base_ch -> 4*base_ch, stride=2) + LeakyReLU <- downsample x2
        ResidualBlock(4*base_ch)

    For a 512x512 input the encoded spatial size is 128x128.

    Parameters
    ----------
    in_ch   : input channels (1 for grayscale ECR images)
    base_ch : base feature map channels (default 32)
    """

    def __init__(self, in_ch: int = 1, base_ch: int = 32):
        super().__init__()
        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4

        self.stem  = nn.Sequential(
            nn.Conv2d(in_ch, c1, kernel_size=3, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.res1  = ResidualBlock(c1, c1)

        self.down1 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.res2  = ResidualBlock(c2, c2)

        self.down2 = nn.Sequential(
            nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.res3  = ResidualBlock(c3, c3)

        self.out_ch = c3    # number of channels output by the encoder

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (B, in_ch, H, W)

        Returns
        -------
        z : (B, out_ch, H/4, W/4)
        """
        z = self.stem(x)
        z = self.res1(z)
        z = self.down1(z)
        z = self.res2(z)
        z = self.down2(z)
        z = self.res3(z)
        return z


# ---------------------------------------------------------------------------
# Decoder
# ---------------------------------------------------------------------------

class Decoder(nn.Module):
    """
    Spatial decoder that reconstructs the full-resolution ECR image.

    Architecture (matches Fig. 3 of the paper):
        Upsample(x2) + ConvTranspose2d(in_ch -> 2*base_ch) + LeakyReLU
        ResidualBlock(2*base_ch)
        Upsample(x2) + ConvTranspose2d(2*base_ch -> base_ch) + LeakyReLU
        ResidualBlock(base_ch)
        Conv2d(base_ch -> out_ch) + Sigmoid

    Parameters
    ----------
    in_ch   : channels coming from ConvLSTM hidden state
    base_ch : base feature channels (must match Encoder)
    out_ch  : output channels (1 for single-channel ECR output)
    """

    def __init__(self, in_ch: int, base_ch: int = 32, out_ch: int = 1):
        super().__init__()
        c1, c2 = base_ch * 2, base_ch

        self.up1  = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.ConvTranspose2d(in_ch, c1, kernel_size=3, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.res1 = ResidualBlock(c1, c1)

        self.up2  = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.ConvTranspose2d(c1, c2, kernel_size=3, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.res2 = ResidualBlock(c2, c2)

        self.head = nn.Sequential(
            nn.Conv2d(c2, out_ch, kernel_size=3, padding=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        z : (B, in_ch, H', W')

        Returns
        -------
        pred : (B, out_ch, H, W) in [0, 1]
        """
        z = self.up1(z)
        z = self.res1(z)
        z = self.up2(z)
        z = self.res2(z)
        return self.head(z)


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------

class ConvLSTMAE(nn.Module):
    """
    Autoencoder + ConvLSTM model for grain growth sequence prediction.

    Reproduces the ConvLSTM-AE architecture.

    Parameters
    ----------
    in_ch       : input channels per frame (1 for ECR grayscale)
    base_ch     : base feature channels for Encoder/Decoder (default 32)
    lstm_hid    : ConvLSTM hidden channels (defaults to encoder.out_ch)
    lstm_layers : number of stacked ConvLSTM layers (default 2)
    """

    def __init__(
        self,
        in_ch:       int = 1,
        base_ch:     int = 32,
        lstm_hid:    int | None = None,
        lstm_layers: int = 2,
    ):
        super().__init__()
        self.encoder  = Encoder(in_ch=in_ch, base_ch=base_ch)
        enc_ch        = self.encoder.out_ch          # base_ch * 4

        if lstm_hid is None:
            lstm_hid = enc_ch

        self.convlstm = ConvLSTM(
            in_ch=enc_ch, hid_ch=lstm_hid, n_layers=lstm_layers
        )
        self.decoder  = Decoder(in_ch=lstm_hid, base_ch=base_ch, out_ch=in_ch)

        # Stored for checkpointing / reloading
        self.cfg = dict(
            in_ch=in_ch, base_ch=base_ch,
            lstm_hid=lstm_hid, lstm_layers=lstm_layers,
        )

    def forward(
        self,
        x:     torch.Tensor,
        n_out: int | None = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        x     : (B, T_in, 1, H, W)  normalised ECR sequence in [0, 1]
        n_out : number of future frames to predict (defaults to T_in)

        Returns
        -------
        pred  : (B, n_out, 1, H, W) predicted ECR sequence in [0, 1]
        """
        B, T_in, C, H, W = x.shape
        if n_out is None:
            n_out = T_in

        # Flatten time into batch, encode all frames at once
        x_flat = x.view(B * T_in, C, H, W)
        z_flat = self.encoder(x_flat)
        _, ec, Hc, Wc = z_flat.shape
        z = z_flat.view(B, T_in, ec, Hc, Wc)

        # Temporal modelling
        h = self.convlstm(z, n_out=n_out)            # (B, n_out, lstm_hid, Hc, Wc)

        # Flatten time into batch, decode all predicted frames at once
        h_flat = h.view(B * n_out, -1, Hc, Wc)
        p_flat = self.decoder(h_flat)
        pred   = p_flat.view(B, n_out, C, H, W)
        return pred


# ---------------------------------------------------------------------------
# Adaptive composite loss  (Eq. 2 of the paper)
# ---------------------------------------------------------------------------

def _ssim_loss(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    """
    1 - SSIM, averaged over the batch.  Single-channel images only.
    Full SSIM per Wang et al. (2004).
    """
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    sigma  = 1.5
    coords = torch.arange(window_size, dtype=pred.dtype, device=pred.device)
    coords = coords - window_size // 2
    g      = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g      = g / g.sum()
    kernel = g.outer(g).unsqueeze(0).unsqueeze(0)   # (1, 1, ws, ws)
    pad    = window_size // 2

    mu1    = F.conv2d(pred,   kernel, padding=pad)
    mu2    = F.conv2d(target, kernel, padding=pad)
    mu1_sq = mu1 ** 2;  mu2_sq = mu2 ** 2;  mu12 = mu1 * mu2

    s1_sq = F.conv2d(pred   ** 2, kernel, padding=pad) - mu1_sq
    s2_sq = F.conv2d(target ** 2, kernel, padding=pad) - mu2_sq
    s12   = F.conv2d(pred * target, kernel, padding=pad) - mu12

    ssim_map = ((2 * mu12 + C1) * (2 * s12  + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (s1_sq + s2_sq + C2))
    return 1.0 - ssim_map.mean()


def _boundary_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Boundary Preservation loss: weighted MSE where weights are the
    normalised Sobel gradient magnitudes of the ground-truth image.
    Penalises errors at grain boundary pixels more heavily.
    """
    kx = torch.tensor(
        [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
        dtype=pred.dtype, device=pred.device,
    ).view(1, 1, 3, 3)
    ky = kx.transpose(-1, -2)
    gx  = F.conv2d(target, kx, padding=1)
    gy  = F.conv2d(target, ky, padding=1)
    mag = torch.sqrt(gx ** 2 + gy ** 2 + 1e-8)
    w   = mag / (mag.amax(dim=(-1, -2), keepdim=True) + 1e-8)
    return (w * (pred - target) ** 2).mean()


class AdaptiveLoss(nn.Module):
    """
    Adaptive composite loss used by the ConvLSTM-AE baseline.

        L_total = alpha(e)*L_MSE + beta(e)*L_SSIM + gamma(e)*L_BP

    Weight schedule (paper Section 2.3.1):
        alpha(e) = max(1 - max(e-T, 0) / (E-T), 0.5)
        beta(e)  = min(max(e-T, 0) / (E-T), 0.25)
        gamma(e) = min(max(e-T, 0) / (E-T), 0.25)

    At epoch 0  : alpha=1.0, beta=0.0, gamma=0.0  (pure MSE)
    At epoch E+ : alpha=0.5, beta=0.25, gamma=0.25

    Parameters
    ----------
    T : epoch at which weight transition begins (default 20)
    E : epoch at which transition is complete    (default 60)
    """

    def __init__(self, T: int = 20, E: int = 60):
        super().__init__()
        self.T = T
        self.E = E

    def get_weights(self, epoch: int) -> tuple:
        T, E     = self.T, self.E
        progress = max(epoch - T, 0) / max(E - T, 1)
        alpha    = max(1.0 - progress, 0.5)
        beta     = min(progress, 0.25)
        gamma    = min(progress, 0.25)
        return alpha, beta, gamma

    def forward(
        self,
        pred:   torch.Tensor,
        target: torch.Tensor,
        epoch:  int = 0,
    ) -> tuple:
        """
        Parameters
        ----------
        pred, target : (B, T_out, 1, H, W) in [0, 1]
        epoch        : current epoch index (0-based)

        Returns
        -------
        loss : scalar tensor
        info : dict with per-component values and current weights
        """
        B, T, C, H, W = pred.shape
        p = pred.view(B * T, C, H, W)
        t = target.view(B * T, C, H, W)

        alpha, beta, gamma = self.get_weights(epoch)
        l_mse  = F.mse_loss(p, t)
        l_ssim = _ssim_loss(p, t)
        l_bp   = _boundary_loss(p, t)
        loss   = alpha * l_mse + beta * l_ssim + gamma * l_bp

        info = dict(
            loss=loss.item(),
            l_mse=l_mse.item(), l_ssim=l_ssim.item(), l_bp=l_bp.item(),
            alpha=alpha, beta=beta, gamma=gamma,
        )
        return loss, info


# ---------------------------------------------------------------------------
# ECR preprocessing utilities
# ---------------------------------------------------------------------------

def grain_id_to_ecr(frame) -> "np.ndarray":
    """
    Convert a single grain-ID integer frame to a normalised ECR float image.

    ECR_i  = sqrt(pixel_count_i / pi)
    Output is normalised to [0, 1] by dividing by max(ECR).

    Parameters
    ----------
    frame : (H, W) array-like of integer grain IDs

    Returns
    -------
    ecr : (H, W) float32 numpy array in [0, 1]
    """
    import numpy as np

    if hasattr(frame, "numpy"):
        frame = frame.numpy()
    frame   = np.asarray(frame, dtype=np.int32)
    ids, counts = np.unique(frame, return_counts=True)
    ecr_map = np.zeros_like(frame, dtype=np.float32)
    for gid, cnt in zip(ids, counts):
        ecr_map[frame == gid] = math.sqrt(cnt / math.pi)
    max_ecr = ecr_map.max()
    if max_ecr > 0:
        ecr_map /= max_ecr
    return ecr_map


def sequence_to_ecr(seq: torch.Tensor) -> torch.Tensor:
    """
    Convert a full grain-ID sequence to per-frame normalised ECR images.

    Parameters
    ----------
    seq : (T, 1, H, W) long tensor of grain IDs

    Returns
    -------
    ecr_seq : (T, 1, H, W) float32 tensor in [0, 1]
    """
    import numpy as np

    T, _, H, W = seq.shape
    out = np.empty((T, 1, H, W), dtype=np.float32)
    for t in range(T):
        out[t, 0] = grain_id_to_ecr(seq[t, 0])
    return torch.from_numpy(out)


# ---------------------------------------------------------------------------
# Checkpoint helpers (consistent with the style used in network.py)
# ---------------------------------------------------------------------------

def save_checkpoint(model: ConvLSTMAE, path, extra_dict: dict | None = None):
    """Save model weights + architecture config + optional extra entries."""
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = {"model_state_dict": model.state_dict(), "model_cfg": model.cfg}
    if extra_dict:
        payload.update(extra_dict)
    torch.save(payload, path)
    print(f"[save_checkpoint] Saved: {path}")


def load_checkpoint(path, device: torch.device | None = None) -> tuple:
    """
    Load a ConvLSTMAE from a checkpoint file.

    Returns
    -------
    model : ConvLSTMAE (in eval mode, on device)
    ckpt  : full checkpoint dict
    """
    if device is None:
        device = torch.device("cpu")
    ckpt  = torch.load(path, map_location=device)
    model = ConvLSTMAE(**ckpt["model_cfg"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    print(f"[load_checkpoint] Loaded: {path}")
    return model, ckpt
