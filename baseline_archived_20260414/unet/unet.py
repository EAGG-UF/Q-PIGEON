#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
baseline/unet/unet.py

Model definition and training script reproducing (in spirit) the U-Net surrogate
model of:

    Peivaste et al. (2022), "Accelerating phase-field-based simulation via
    machine learning", arXiv:2205.02121.

Key differences from the original paper:
    - The paper uses 2-grain binary phase-field data (η₁ ∈ [0,1], 2 channels,
      128×128).  Our dataset contains discrete integer grain IDs (0–511) on a
      512×512 grid with up to 512 simultaneous grains.
    - Because one-hot encoding 512 grains is memory-infeasible, and because the
      paper's per-grain order-parameter representation cannot be extracted from
      discrete grain IDs, we instead use the ECR (Equivalent Circle Radius)
      single-channel grayscale encoding:
          ECR_i  = sqrt(area_i / π)    [pixels]
          image[x,y] = ECR of the grain that pixel (x,y) belongs to
          image /= image.max()          (normalised to [0,1] per frame)
    - The network itself is a single-step predictor: one frame in, one frame
      out.  For larger temporal gaps, training rolls the model forward
      autoregressively n_step times and applies supervision only at the final
      step.
    - Loss: MSE (paper uses MAE; both are sensible choices for regression).
    - Autoregressive rollout at test time: feed each predicted ECR frame back
      as input to generate the sequence one frame at a time.

Architecture (matches Fig. 3 of the paper):
    4-stage Encoder:  Conv2D(3×3, ReLU) × 2  →  MaxPool2D(2×2)
    Bottleneck:       Conv2D(3×3, ReLU) × 2
    4-stage Decoder:  Conv2DTranspose(2×2 upsample) → Conv2D(3×3, ReLU) × 2
    Skip connections: concatenate encoder stage output to corresponding decoder stage
    Output:           SeparableConv2D(1×1) with Sigmoid  →  (B, 1, H, W) in [0,1]

Input shape:  (B, 1, H, W)  float32, normalised ECR in [0,1]
Output shape: (B, 1, H, W)  float32, normalised ECR in [0,1]

Usage (Spyder):
    %runfile baseline/unet/unet.py --wdir

Or import the train function from a sweep script:
    from baseline.unet.unet import train_unet
"""

import json
import math
import random
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from datetime import datetime
from pathlib import Path
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Project root on sys.path so we can import env.py
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent          # baseline/unet/
_ROOT = _HERE.parent.parent                      # project root
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from env import GrainDataset                     # reuse existing data loader


# ===========================================================================
# ECR Preprocessing Utilities  (mirrors convlstm_ae.py, kept self-contained)
# ===========================================================================

def grain_id_to_ecr(frame) -> np.ndarray:
    """
    Convert a single grain-ID integer frame to a normalised ECR float image.

    ECR_i  = sqrt(pixel_count_i / π)
    The output is normalised to [0, 1] by dividing by max(ECR) in the frame.

    Parameters
    ----------
    frame : (H, W) array-like of integer grain IDs

    Returns
    -------
    ecr : (H, W) float32 numpy array in [0, 1]
    """
    if hasattr(frame, "numpy"):
        frame = frame.numpy()
    frame = np.asarray(frame, dtype=np.int32)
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
    T, _, H, W = seq.shape
    out = np.empty((T, 1, H, W), dtype=np.float32)
    for t in range(T):
        out[t, 0] = grain_id_to_ecr(seq[t, 0])
    return torch.from_numpy(out)


# ===========================================================================
# U-Net Architecture
# ===========================================================================

class _DoubleConv(nn.Module):
    """
    Two consecutive Conv2d(3×3) + BatchNorm + ReLU layers.
    Used in each encoder and decoder stage (matches the paper's 2-conv-per-stage
    design).  'same' padding is achieved by padding=1 for kernel_size=3.
    """

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch,  out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _DownStage(nn.Module):
    """
    Encoder stage: MaxPool2D(2×2) → DoubleConv.
    Spatial resolution is halved.
    """

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.pool  = nn.MaxPool2d(2)
        self.conv  = _DoubleConv(in_ch, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))


class _UpStage(nn.Module):
    """
    Decoder stage: bilinear upsample × 2  →  concatenate skip  →  DoubleConv.

    Using bilinear upsample + Conv instead of ConvTranspose2d avoids the
    checkerboard artifact that sometimes appears with transposed convolutions,
    while matching the spirit of the paper's upsampling design.
    """

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        # After concatenation with the skip connection the channel count doubles
        self.up   = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = _DoubleConv(in_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # Handle potential size mismatch caused by odd input dimensions
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([skip, x], dim=1)   # concatenate along channel dim
        return self.conv(x)


class UNet(nn.Module):
    """
    4-stage U-Net surrogate for ECR grain-growth prediction.

    Maps a single normalised ECR frame at time t to a predicted ECR frame at
    time t+1.  Longer-horizon supervision is handled outside the model by
    rolling it forward repeatedly during training.

    Architecture (filters follow the paper's doubling pattern: 8→16→32→64):
        Stem         : DoubleConv(1  → base_ch)
        Encoder s1   : Down(base_ch   → base_ch*2)
        Encoder s2   : Down(base_ch*2 → base_ch*4)
        Encoder s3   : Down(base_ch*4 → base_ch*8)
        Bottleneck   : Down(base_ch*8 → base_ch*8)   [deepest, no skip]
        Decoder s3   : Up(base_ch*8+base_ch*8  → base_ch*4)
        Decoder s2   : Up(base_ch*4+base_ch*4  → base_ch*2)
        Decoder s1   : Up(base_ch*2+base_ch*2  → base_ch)
        Decoder s0   : Up(base_ch  +base_ch    → base_ch)
        Head         : Conv1×1(base_ch → 1) + Sigmoid

    Default base_ch=8 gives a compact model suitable for 512×512 inputs without
    running out of GPU memory.  Increase to 16 or 32 for better capacity if
    memory allows.

    Parameters
    ----------
    in_ch   : input channels (1 for single-channel ECR images)
    base_ch : base feature map channels; stages use base_ch × [1,2,4,8]
    """

    def __init__(self, in_ch: int = 1, base_ch: int = 8):
        super().__init__()
        c1 = base_ch
        c2 = base_ch * 2
        c3 = base_ch * 4
        c4 = base_ch * 8

        # Encoder
        self.stem = _DoubleConv(in_ch, c1)          # (B, c1, H,   W)
        self.enc1 = _DownStage(c1, c2)              # (B, c2, H/2, W/2)
        self.enc2 = _DownStage(c2, c3)              # (B, c3, H/4, W/4)
        self.enc3 = _DownStage(c3, c4)              # (B, c4, H/8, W/8)

        # Bottleneck (deepest layer, no skip connection)
        self.bottleneck = _DownStage(c4, c4)        # (B, c4, H/16, W/16)

        # Decoder (skip channel + upsampled channel → out channel)
        self.dec3 = _UpStage(c4 + c4, c3)          # skip from enc3
        self.dec2 = _UpStage(c3 + c3, c2)          # skip from enc2
        self.dec1 = _UpStage(c2 + c2, c1)          # skip from enc1
        self.dec0 = _UpStage(c1 + c1, c1)          # skip from stem

        # Output head: 1×1 conv + Sigmoid to produce [0,1] ECR prediction
        self.head = nn.Sequential(
            nn.Conv2d(c1, 1, kernel_size=1),
            nn.Sigmoid(),
        )

        # Store config for checkpoint serialisation
        self.cfg = {"in_ch": in_ch, "base_ch": base_ch}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (B, 1, H, W)  normalised ECR image in [0, 1]

        Returns
        -------
        pred : (B, 1, H, W)  predicted ECR image in [0, 1]
        """
        s0 = self.stem(x)         # encoder skip 0
        s1 = self.enc1(s0)        # encoder skip 1
        s2 = self.enc2(s1)        # encoder skip 2
        s3 = self.enc3(s2)        # encoder skip 3

        b  = self.bottleneck(s3)  # bottleneck (no skip)

        d3 = self.dec3(b,  s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)
        d0 = self.dec0(d1, s0)

        return self.head(d0)


# ===========================================================================
# Checkpoint Helpers
# ===========================================================================

def save_checkpoint(model: UNet, path, extra_dict: dict | None = None):
    """Save model weights, architecture config, and optional extra entries."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model_state_dict": model.state_dict(), "model_cfg": model.cfg}
    if extra_dict:
        payload.update(extra_dict)
    torch.save(payload, path)
    print(f"[save_checkpoint] Saved: {path}")


def load_checkpoint(path, device: torch.device | None = None) -> tuple:
    """
    Load a UNet from a checkpoint file.

    Returns
    -------
    model : UNet (in eval mode, on device)
    ckpt  : full checkpoint dict
    """
    if device is None:
        device = torch.device("cpu")
    ckpt  = torch.load(path, map_location=device)
    model = UNet(**ckpt["model_cfg"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    print(f"[load_checkpoint] Loaded: {path}")
    return model, ckpt


# ===========================================================================
# ECR Dataset Wrapper
# ===========================================================================

class ECRDataset:
    """
    Wraps GrainDataset and converts grain-ID sequences to ECR on first access.

    Sequences are cached after the first conversion so the numpy loop in
    grain_id_to_ecr() only runs once per sequence.

    Training samples are (input_frame, target_frame) pairs where
    target = input shifted forward by n_step frames. During optimisation the
    model is rolled forward n_step times from input_frame, and only the final
    rollout state is compared against target_frame. A random t_start is drawn
    within [0, T_limit - 1 - n_step] on each call to sample_pair().

    Parameters
    ----------
    h5_paths  : list of HDF5 file paths
    n_samples : list of ints — sequences to load per file
    n_step    : temporal gap between input and target frames
    T_limit   : maximum frame index used per sequence (None = full length)
    device    : torch device for returned tensors
    """

    def __init__(
        self,
        h5_paths:  list,
        n_samples: list,
        n_step:    int   = 1,
        T_limit:   int | None = None,
        device:    torch.device = torch.device("cpu"),
    ):
        self.n_step  = n_step
        self.T_limit = T_limit
        self.device  = device

        raw_ds = GrainDataset(
            h5_paths=h5_paths,
            n_samples=n_samples,
            device=torch.device("cpu"),
        )
        self._raw_seqs  = raw_ds.sequences           # list of (T, 1, H, W) long
        self._ecr_cache = [None] * len(self._raw_seqs)

        print(
            f"[ECRDataset] {len(self._raw_seqs)} sequences | "
            f"n_step={n_step}  T_limit={T_limit}"
        )

    def __len__(self) -> int:
        return len(self._raw_seqs)

    def _get_ecr(self, seq_idx: int) -> torch.Tensor:
        """Return cached (T, 1, H, W) float32 ECR tensor."""
        if self._ecr_cache[seq_idx] is None:
            raw = self._raw_seqs[seq_idx]                 # (T, 1, H, W) long
            self._ecr_cache[seq_idx] = sequence_to_ecr(raw)
        return self._ecr_cache[seq_idx]

    def sample_pair(self, seq_idx: int) -> tuple:
        """
        Sample a random (input_ecr, target_ecr) frame pair from one sequence.

        Returns
        -------
        x_in  : (1, 1, H, W) float32 tensor on self.device  — current ECR
        x_out : (1, 1, H, W) float32 tensor on self.device  — future  ECR
        """
        ecr = self._get_ecr(seq_idx)                      # (T, 1, H, W)
        T   = ecr.shape[0]
        T_use = T if self.T_limit is None else min(T, self.T_limit)

        max_start = T_use - 1 - self.n_step
        if max_start < 0:
            raise ValueError(
                f"Sequence {seq_idx}: T_use={T_use} too short for "
                f"n_step={self.n_step}."
            )
        t = int(torch.randint(0, max_start + 1, (1,)).item())
        x_in  = ecr[t          ].unsqueeze(0).to(self.device)  # (1, 1, H, W)
        x_out = ecr[t+self.n_step].unsqueeze(0).to(self.device)
        return x_in, x_out


# ===========================================================================
# Reproducibility
# ===========================================================================

def set_seed(seed: int) -> None:
    """Fix all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark     = False
    print(f"[set_seed] Seed fixed to {seed}")


# ===========================================================================
# Plotting Helpers
# ===========================================================================

def _plot_loss(loss_history: list, out_dir: Path) -> None:
    """Save a simple loss curve to out_dir/loss_curve.png."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, len(loss_history) + 1), loss_history, linewidth=1.2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_title("Peivaste U-Net — Training Loss")
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_dir / "loss_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[_plot_loss] Saved: {out_dir / 'loss_curve.png'}")


def rollout_steps(
    model: nn.Module,
    x0: torch.Tensor,
    n_step: int,
) -> torch.Tensor:
    """
    Roll a single-step model forward autoregressively for n_step steps.

    Parameters
    ----------
    model  : single-frame predictor mapping (B,1,H,W) -> (B,1,H,W)
    x0     : initial frame at time t
    n_step : number of one-frame prediction steps to apply

    Returns
    -------
    x      : final rollout state, interpreted as prediction at time t+n_step
    """
    if n_step < 1:
        raise ValueError(f"n_step must be >= 1, got {n_step}.")

    x = x0
    for _ in range(n_step):
        x = model(x)
    return x


# ===========================================================================
# Training Function
# ===========================================================================

def train_unet(
    h5_paths:   list,
    n_samples:  list,
    n_step:     int   = 1,
    T_limit:    int | None = 30,
    n_epochs:   int   = 64,
    lr:         float = 5e-4,
    base_ch:    int   = 8,
    grad_clip:  float = 1.0,
    save_every: int   = 10,
    result_dir: str   = "./data/result/baseline/unet",
    seed:       int   = 42,
    device:     torch.device | None = None,
) -> Path:
    """
    Train the Peivaste U-Net surrogate model.

    At each training step one (input, target) ECR frame pair is sampled from a
    randomly chosen sequence, where target is n_step frames ahead. The U-Net
    itself remains a one-step predictor; during training it is rolled forward
    autoregressively n_step times and only the final prediction is supervised.
    One gradient update is performed per sample (stochastic, not mini-batch),
    matching the spirit of the paper which also processes sequences
    individually.

    Parameters
    ----------
    h5_paths   : list of HDF5 training file paths
    n_samples  : sequences to load per file
    n_step     : temporal gap between input and target frames; also the number
                 of autoregressive training rollouts before loss is applied
    T_limit    : max frame index per sequence (None = full; 30 for Q-PIGEON
                 aligned experiments)
    n_epochs   : training epochs (paper: 64)
    lr         : learning rate (paper: 5e-4, Adam)
    base_ch    : U-Net base channels (8 → 512×512 memory-safe; 16 or 32 for
                 better capacity when VRAM allows)
    grad_clip  : gradient clipping max norm
    save_every : checkpoint save interval in epochs
    result_dir : root directory for output files
    seed       : random seed
    device     : torch device (defaults to cuda:0 if available)

    Returns
    -------
    train_dir : Path to the training output directory
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    set_seed(seed)

    # ---- Build run name and directories ----
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = (
        f"unet_ns{n_samples[0]}_step{n_step}"
        f"_lr{lr}_seed{seed}_{ts}"
    )
    result_dir = Path(result_dir)
    train_dir  = result_dir / "train" / run_name
    ckpt_dir   = train_dir / "checkpoints"
    train_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    print(f"[train_unet] Output dir: {train_dir}")

    # ---- Dataset ----
    dataset = ECRDataset(
        h5_paths=h5_paths,
        n_samples=n_samples,
        n_step=n_step,
        T_limit=T_limit,
        device=device,
    )

    # ---- Model ----
    model = UNet(in_ch=1, base_ch=base_ch).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[train_unet] UNet | base_ch={base_ch} | params={n_params:,}")

    # ---- Optimiser (paper uses Adam, lr=5e-4) ----
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # ---- Config dict ----
    config = {
        "model"       : "peivaste_unet",
        "base_ch"     : base_ch,
        "n_params"    : n_params,
        "h5_paths"    : h5_paths,
        "n_samples"   : n_samples,
        "n_step"      : n_step,
        "T_limit"     : T_limit,
        "n_epochs"    : n_epochs,
        "lr"          : lr,
        "grad_clip"   : grad_clip,
        "save_every"  : save_every,
        "seed"        : seed,
        "device"      : str(device),
        "run_name"    : run_name,
        "timestamp"   : ts,
    }
    with open(train_dir / "config.json", "w") as f:
        json.dump(config, f, indent=4)

    # ---- Training loop ----
    loss_history = []
    n_seq        = len(dataset)

    for epoch in tqdm(range(1, n_epochs + 1), desc="Epochs"):
        model.train()
        epoch_losses = []

        # One pass over all sequences in random order (stochastic)
        seq_order = list(range(n_seq))
        random.shuffle(seq_order)

        for seq_idx in seq_order:
            x_in, x_out = dataset.sample_pair(seq_idx)  # (1,1,H,W) each

            pred = rollout_steps(model, x_in, n_step)
            loss = F.mse_loss(pred, x_out)

            optimizer.zero_grad()
            loss.backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            epoch_losses.append(loss.item())

        epoch_mean = float(np.mean(epoch_losses))
        loss_history.append(epoch_mean)

        tqdm.write(
            f"  Epoch {epoch:4d}/{n_epochs}  loss={epoch_mean:.6f}"
        )

        # Periodic checkpoint
        if epoch % save_every == 0:
            save_checkpoint(
                model, ckpt_dir / f"epoch_{epoch:04d}.pt",
                extra_dict={
                    "epoch"        : epoch,
                    "loss_history" : loss_history,
                    "train_config" : config,
                },
            )

    # ---- Final checkpoint ----
    save_checkpoint(
        model, ckpt_dir / "final.pt",
        extra_dict={
            "epoch"        : n_epochs,
            "loss_history" : loss_history,
            "train_config" : config,
        },
    )

    # ---- Loss history ----
    with open(train_dir / "loss_history.json", "w") as f:
        json.dump({"loss_history": loss_history}, f, indent=4)

    # ---- Loss curve ----
    _plot_loss(loss_history, train_dir)

    print(f"[train_unet] Done.  Final loss: {loss_history[-1]:.6f}")
    return train_dir


# ===========================================================================
# Inference Utility
# ===========================================================================

def predict_sequence(
    ckpt_path: str,
    seq:       torch.Tensor,
    n_step:    int,
    T_out:     int,
    device:    torch.device | None = None,
) -> torch.Tensor:
    """
    Run the trained U-Net autoregressively to generate T_out predicted frames.

    The model is always applied as a one-step predictor:
        frame 0 → predict frame 1 → predict frame 2 → …

    The n_step argument is kept only to record the training horizon used for
    the checkpoint/configuration; inference itself still advances one frame per
    model call.

    Parameters
    ----------
    ckpt_path : path to final.pt checkpoint
    seq       : (T, 1, H, W) long tensor of grain IDs (raw, NOT ECR)
    n_step    : training rollout horizon used when fitting the checkpoint
    T_out     : number of output frames to generate
    device    : inference device

    Returns
    -------
    pred_ecr : (T_out, 1, H, W) float32 tensor of predicted ECR frames in [0,1]
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if n_step < 1:
        raise ValueError(f"n_step must be >= 1, got {n_step}.")

    model, _ = load_checkpoint(ckpt_path, device=device)
    model.eval()

    # Convert the first frame of the seed sequence to ECR
    ecr_seed = sequence_to_ecr(seq[:1])              # (1, 1, H, W) float32
    current  = ecr_seed.to(device)                   # (1, 1, H, W)

    all_preds = []
    with torch.no_grad():
        for _ in range(T_out):
            pred    = model(current)                  # (1, 1, H, W)
            all_preds.append(pred.cpu())
            current = pred                            # autoregressive: next input

    return torch.cat(all_preds, dim=0)               # (T_out, 1, H, W)


# ===========================================================================
# Grain Area Estimation from ECR  (for comparison with Q-PIGEON metrics)
# ===========================================================================

def compute_grain_areas_ecr(ecr_seq: torch.Tensor) -> np.ndarray:
    """
    Estimate a proxy for mean grain area from an ECR image sequence.

    Since ECR_i = sqrt(area_i / π), the mean of ECR² × π approximates mean
    grain area.  This is a rough proxy — proper grain area requires watershed
    segmentation — but provides a quick curve for visual comparison.

    Parameters
    ----------
    ecr_seq : (T, 1, H, W) float32 tensor (normalised ECR in [0,1])

    Returns
    -------
    areas : (T,) float64 numpy array (mean ECR² per frame, proportional to area)
    """
    ecr_np = ecr_seq.squeeze(1).cpu().numpy()        # (T, H, W)
    return np.array([np.mean(ecr_np[t] ** 2) for t in range(ecr_np.shape[0])])


# ===========================================================================
# Entry Point  (standalone training run)
# ===========================================================================

if __name__ == "__main__":

    # -----------------------------------------------------------------------
    # Configuration — edit here before running
    # -----------------------------------------------------------------------
    H5_PATHS    = ["./data/training_data/trainset_PF_512_dt6_All.h5"]
    N_SAMPLES   = [5]           # sequences to load (small for a quick test)

    N_STEP      = 1             # temporal gap: input→target (paper: any k)
    T_LIMIT     = 30            # max usable frames per sequence
    N_EPOCHS    = 64            # paper: 64
    LR          = 5e-4          # paper: 5e-4 (Adam)
    BASE_CH     = 8             # 8 = memory-safe for 512×512; try 16 or 32
    GRAD_CLIP   = 1.0
    SAVE_EVERY  = 10

    RESULT_DIR  = "./data/result/baseline/unet"
    SEED        = 42
    CUDA_DEVICE = 0
    # -----------------------------------------------------------------------

    DEVICE = (
        torch.device(f"cuda:{CUDA_DEVICE}")
        if torch.cuda.is_available() else torch.device("cpu")
    )

    out_dir = train_unet(
        h5_paths   = H5_PATHS,
        n_samples  = N_SAMPLES,
        n_step     = N_STEP,
        T_limit    = T_LIMIT,
        n_epochs   = N_EPOCHS,
        lr         = LR,
        base_ch    = BASE_CH,
        grad_clip  = GRAD_CLIP,
        save_every = SAVE_EVERY,
        result_dir = RESULT_DIR,
        seed       = SEED,
        device     = DEVICE,
    )

    print(f"\nTraining complete.  Results in: {out_dir}")
