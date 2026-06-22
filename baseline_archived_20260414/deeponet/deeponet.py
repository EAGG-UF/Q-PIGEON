#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
baseline/deeponet/deeponet.py

Standalone reproduction-oriented implementation of the Oommen et al. (2022)
autoencoder + DeepONet baseline, adapted to the Q-PIGEON grain-growth data.

Reference
---------
V. Oommen et al. (2022),
"Learning two-phase microstructure evolution using neural operators and
autoencoder architectures",
npj Computational Materials 8:190.

What is preserved from the paper
--------------------------------
- Two-stage pipeline:
  1. Convolutional autoencoder in image space
  2. DeepONet in latent space
- Autoencoder latent dimension default l_d = 196
- DeepONet Architecture 1 default p = 1960
- Sine activation in branch/trunk networks
- Relative L2 autoencoder loss
- MSE loss in latent space for DeepONet
- DeepONet model architecture itself is left unchanged

What is adapted to this project
-------------------------------
- Input data are discrete grain-ID maps, converted on the fly to single-channel
  ECR images in [0, 1]
- Spatial resolution is 512x512 instead of 128x128
- To compare fairly with the forecasting baselines in this repository, the
  training/test protocol uses only past history as input and predicts a future
  frame at a fixed horizon n_step
- The DeepONet architecture is kept unchanged; only the forecasting protocol is
  adapted
"""

import json
import math
import random
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Project root on sys.path
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent          # baseline/deeponet/
_ROOT = _HERE.parent.parent                      # project root
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from env import GrainDataset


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
        torch.backends.cudnn.benchmark = False
    print(f"[set_seed] Seed fixed to {seed}")


# ===========================================================================
# ECR preprocessing utilities
# ===========================================================================

def grain_id_to_ecr(frame) -> np.ndarray:
    """
    Convert a single grain-ID integer frame to a normalised ECR float image.

    ECR_i = sqrt(area_i / pi)
    image[x, y] = ECR of the grain that pixel (x, y) belongs to
    image /= max(ECR) within the frame
    """
    if hasattr(frame, "numpy"):
        frame = frame.numpy()
    frame = np.asarray(frame, dtype=np.int32)
    ids, counts = np.unique(frame, return_counts=True)
    ecr_map = np.zeros_like(frame, dtype=np.float32)
    for gid, cnt in zip(ids, counts):
        ecr_map[frame == gid] = math.sqrt(cnt / math.pi)
    max_ecr = float(ecr_map.max())
    if max_ecr > 0.0:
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
# Time-index helpers
# ===========================================================================

def build_emphasized_indices(train_indices: list[int], max_repeat: int = 4) -> list[int]:
    """
    Repeat earlier train-time indices more often, matching the paper's intent.
    """
    if max_repeat <= 1 or len(train_indices) <= 1:
        return list(train_indices)

    emphasized = []
    n = len(train_indices)
    for pos, idx in enumerate(train_indices):
        frac = pos / max(n - 1, 1)
        repeat = int(round(max_repeat - (max_repeat - 1) * frac))
        repeat = max(repeat, 1)
        emphasized.extend([idx] * repeat)
    return emphasized


def normalise_query_times(indices: list[int], t_min: int, t_max: int) -> torch.Tensor:
    """
    Map integer frame indices to [0, 1] for the DeepONet trunk input.
    """
    denom = max(t_max - t_min, 1)
    vals = [(idx - t_min) / denom for idx in indices]
    return torch.tensor(vals, dtype=torch.float32)


def build_forecasting_pairs(
    seq_len: int,
    n_hist: int,
    n_step: int,
    T_limit: int | None = None,
) -> tuple[list[tuple[int, int]], int]:
    """
    Build valid history-window / future-target pairs for one sequence.

    Each pair is represented by:
        (hist_start, current_idx, target_idx)

    where:
        history window = [hist_start, hist_start + n_hist)
        current frame  = hist_start + n_hist - 1
        target frame   = current frame + n_step

    This matches the definition used by the other baselines in this repository:
    n_step is the temporal gap between the last available input frame t and the
    supervised target frame t+n_step.
    """
    if n_hist < 1:
        raise ValueError(f"n_hist must be >= 1, got {n_hist}.")
    if n_step < 1:
        raise ValueError(f"n_step must be >= 1, got {n_step}.")

    T_use = seq_len if T_limit is None else min(seq_len, T_limit)
    max_hist_start = T_use - n_hist - n_step
    if max_hist_start < 0:
        raise ValueError(
            f"Sequence too short for n_hist={n_hist}, n_step={n_step}, T_use={T_use}."
        )

    pairs = []
    for hist_start in range(max_hist_start + 1):
        current_idx = hist_start + n_hist - 1
        target_idx = current_idx + n_step
        pairs.append((hist_start, current_idx, target_idx))
    return pairs, T_use


# ===========================================================================
# Stage 1 — Convolutional Autoencoder
# ===========================================================================

class ConvAutoencoder(nn.Module):
    """
    Convolutional autoencoder inspired by Oommen et al. Table 1.

    The latent dimension defaults to 196, matching the best model reported
    in the paper. The architecture is kept shallow and fully convolutional
    except for the latent bottleneck.
    """

    def __init__(self, in_ch: int = 1, latent_dim: int = 196, input_size: int = 512):
        super().__init__()
        self.in_ch = in_ch
        self.latent_dim = latent_dim
        self.input_size = input_size

        self._spatial = input_size // 8
        self._flat_dim = 4 * self._spatial * self._spatial

        self.enc_conv = nn.Sequential(
            nn.Conv2d(in_ch, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 8, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 4, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.enc_fc = nn.Linear(self._flat_dim, latent_dim)

        self.dec_fc = nn.Linear(latent_dim, self._flat_dim)
        self.dec_conv = nn.Sequential(
            nn.ConvTranspose2d(4, 4, kernel_size=2, stride=2),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(4, 8, kernel_size=2, stride=2),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(8, 16, kernel_size=2, stride=2),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(16, in_ch, kernel_size=3, stride=1, padding=1),
        )

        self.cfg = {
            "in_ch": in_ch,
            "latent_dim": latent_dim,
            "input_size": input_size,
        }

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.enc_conv(x)
        feat = feat.flatten(start_dim=1)
        return self.enc_fc(feat)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.dec_fc(z))
        h = h.view(-1, 4, self._spatial, self._spatial)
        return self.dec_conv(h)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        x_hat = self.decode(z)
        return x_hat, z


def relative_l2_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Mean relative L2 loss over the batch.
    """
    diff = ((pred - target) ** 2).sum(dim=(1, 2, 3))
    norm = (target ** 2).sum(dim=(1, 2, 3)).clamp(min=1e-8)
    return (diff / norm).mean()


# ===========================================================================
# Stage 2 — DeepONet, Architecture 1
# ===========================================================================

class _Sin(nn.Module):
    """Element-wise sine activation."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x)


class BranchNet(nn.Module):
    """
    DeepONet branch network, Architecture 1.

    Input shape:
        (B, n_hist, latent_dim)
    """

    def __init__(self, n_hist: int, latent_dim: int, p: int = 1960):
        super().__init__()
        sqrt_ld = int(math.isqrt(latent_dim))
        if sqrt_ld * sqrt_ld != latent_dim:
            raise ValueError(
                f"latent_dim={latent_dim} must be a perfect square; got sqrt={sqrt_ld}."
            )

        self.n_hist = n_hist
        self.sqrt_ld = sqrt_ld
        self._flat = 32 * sqrt_ld * sqrt_ld

        self.convs = nn.Sequential(
            nn.Conv2d(n_hist, 32, kernel_size=3, padding=1),
            _Sin(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            _Sin(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
        )
        self.fc = nn.Linear(self._flat, p)

    def forward(self, phi_hist: torch.Tensor) -> torch.Tensor:
        B = phi_hist.shape[0]
        x = phi_hist.view(B, self.n_hist, self.sqrt_ld, self.sqrt_ld)
        x = self.convs(x)
        x = x.flatten(start_dim=1)
        return self.fc(x)


class TrunkNet(nn.Module):
    """DeepONet trunk network, Architecture 1."""

    def __init__(self, p: int = 1960):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 100), _Sin(),
            nn.Linear(100, 100), _Sin(),
            nn.Linear(100, p),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.net(t)


class DeepONet(nn.Module):
    """Unstacked DeepONet in latent space."""

    def __init__(self, n_hist: int, latent_dim: int, p: int = 1960):
        super().__init__()
        self.branch = BranchNet(n_hist=n_hist, latent_dim=latent_dim, p=p)
        self.trunk = TrunkNet(p=p)
        self.out_proj = nn.Linear(p, latent_dim)
        self.cfg = {
            "n_hist": n_hist,
            "latent_dim": latent_dim,
            "p": p,
        }

    def forward(self, phi_hist: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        b = self.branch(phi_hist)
        tr = self.trunk(t)
        return self.out_proj(b * tr)


# ===========================================================================
# Checkpoint helpers
# ===========================================================================

def save_ae_checkpoint(model: ConvAutoencoder, path, extra: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model_state_dict": model.state_dict(), "model_cfg": model.cfg}
    if extra:
        payload.update(extra)
    torch.save(payload, path)
    print(f"[save_ae_checkpoint] Saved: {path}")


def load_ae_checkpoint(path, device: torch.device | None = None) -> tuple[ConvAutoencoder, dict]:
    if device is None:
        device = torch.device("cpu")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = ConvAutoencoder(**ckpt["model_cfg"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    print(f"[load_ae_checkpoint] Loaded: {path}")
    return model, ckpt


def save_don_checkpoint(model: DeepONet, path, extra: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model_state_dict": model.state_dict(), "model_cfg": model.cfg}
    if extra:
        payload.update(extra)
    torch.save(payload, path)
    print(f"[save_don_checkpoint] Saved: {path}")


def load_don_checkpoint(path, device: torch.device | None = None) -> tuple[DeepONet, dict]:
    if device is None:
        device = torch.device("cpu")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = DeepONet(**ckpt["model_cfg"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    print(f"[load_don_checkpoint] Loaded: {path}")
    return model, ckpt


# ===========================================================================
# Stage 1 Training — Autoencoder
# ===========================================================================

def train_autoencoder(
    h5_paths: list,
    n_samples: list,
    latent_dim: int = 196,
    T_limit: int | None = 100,
    n_epochs: int = 200,
    lr: float = 1e-3,
    batch_size: int = 32,
    save_every: int = 20,
    result_dir: str = "./data/result/baseline/deeponet",
    seed: int = 10,
    device: torch.device | None = None,
) -> tuple[ConvAutoencoder, Path]:
    """
    Train the convolutional autoencoder on individual ECR frames.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    set_seed(seed)
    dataset = GrainDataset(h5_paths=h5_paths, n_samples=n_samples, device=torch.device("cpu"))
    n_seqs = len(dataset)
    T_full = dataset.sequences[0].shape[0]
    T_use = T_full if T_limit is None else min(T_full, T_limit)
    H = dataset.sequences[0].shape[-2]

    frame_refs = [(si, ti) for si in range(n_seqs) for ti in range(T_use)]
    ae = ConvAutoencoder(in_ch=1, latent_dim=latent_dim, input_size=H).to(device)
    opt = torch.optim.Adam(ae.parameters(), lr=lr)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"deeponet_ae_ld{latent_dim}_ep{n_epochs}_lr{lr}_seed{seed}_{ts}"
    ae_dir = Path(result_dir) / "train" / run_name
    ckpt_dir = ae_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cfg = {
        "h5_paths": h5_paths,
        "n_samples": n_samples,
        "latent_dim": latent_dim,
        "T_limit": T_limit,
        "n_epochs": n_epochs,
        "lr": lr,
        "batch_size": batch_size,
        "seed": seed,
        "input_size": H,
        "run_name": run_name,
    }
    (ae_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    loss_history = []
    for epoch in tqdm(range(1, n_epochs + 1), desc="AE epoch"):
        ae.train()
        random.shuffle(frame_refs)
        epoch_losses = []

        for batch_start in range(0, len(frame_refs), batch_size):
            refs = frame_refs[batch_start: batch_start + batch_size]
            frames = []
            for seq_idx, t_idx in refs:
                raw = dataset.sequences[seq_idx][t_idx, 0]
                ecr = grain_id_to_ecr(raw)
                frames.append(torch.from_numpy(ecr).unsqueeze(0))
            x = torch.stack(frames, dim=0).to(device)

            opt.zero_grad()
            x_hat, _ = ae(x)
            loss = relative_l2_loss(x_hat, x)
            loss.backward()
            opt.step()
            epoch_losses.append(loss.item())

        avg_loss = float(np.mean(epoch_losses))
        loss_history.append(avg_loss)
        if epoch % save_every == 0 or epoch == n_epochs:
            save_ae_checkpoint(
                ae,
                ckpt_dir / f"epoch_{epoch:04d}.pt",
                extra={"epoch": epoch, "loss": avg_loss, "train_config": cfg},
            )

    save_ae_checkpoint(
        ae,
        ckpt_dir / "final.pt",
        extra={"epoch": n_epochs, "loss": loss_history[-1], "train_config": cfg},
    )
    (ae_dir / "loss_history.json").write_text(json.dumps(loss_history, indent=2))
    _plot_loss(loss_history, ae_dir, "Autoencoder — Relative L2 Loss")

    ae.eval()
    print(f"[train_autoencoder] Done. Final loss: {loss_history[-1]:.6f}")
    return ae, ae_dir


# ===========================================================================
# Stage 2 Training — DeepONet in latent space
# ===========================================================================

def _encode_all_sequences(
    ae: ConvAutoencoder,
    raw_sequences: list[torch.Tensor],
    eval_indices: list[int],
    device: torch.device,
) -> torch.Tensor:
    """
    Encode selected frames from all sequences once, offline.
    """
    encoded = []
    with torch.no_grad():
        for seq in raw_sequences:
            ecr_seq = sequence_to_ecr(seq[eval_indices]).to(device)
            z = ae.encode(ecr_seq)
            encoded.append(z.cpu())
    return torch.stack(encoded, dim=0)


def train_deeponet(
    ae: ConvAutoencoder,
    h5_paths: list,
    n_samples: list,
    n_hist: int = 10,
    n_step: int = 1,
    T_limit: int | None = 30,
    p: int = 1960,
    ae_ckpt_path: str | None = None,
    n_epochs: int = 120000,
    lr: float = 1e-3,
    batch_size: int = 64,
    save_every: int = 5000,
    early_time_repeat: int = 4,
    result_dir: str = "./data/result/baseline/deeponet",
    seed: int = 10,
    device: torch.device | None = None,
) -> tuple[DeepONet, Path]:
    """
    Train DeepONet in latent space for fixed-horizon forecasting.

    The DeepONet architecture remains unchanged, but the protocol is adapted to
    match the forecasting task used by the other baselines in this repository:
    a history window ending at frame t predicts the frame t+n_step.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    set_seed(seed)
    ae.eval()

    dataset = GrainDataset(h5_paths=h5_paths, n_samples=n_samples, device=torch.device("cpu"))
    seq_len = dataset.sequences[0].shape[0]
    example_pairs, T_use = build_forecasting_pairs(
        seq_len=seq_len, n_hist=n_hist, n_step=n_step, T_limit=T_limit
    )

    print(
        "[train_deeponet] protocol: "
        f"T_use={T_use} n_hist={n_hist} n_step={n_step} "
        f"pairs/seq={len(example_pairs)}"
    )

    eval_indices = list(range(T_use))
    phi_all = _encode_all_sequences(ae, dataset.sequences, eval_indices, device=device)
    latent_dim = phi_all.shape[-1]
    print(f"[train_deeponet] phi_all shape: {tuple(phi_all.shape)}")

    train_pos = list(range(len(example_pairs)))
    emphasized_train_pos = build_emphasized_indices(train_pos, max_repeat=early_time_repeat)
    query_value = n_step / max(T_use - 1, 1)
    query_time = torch.tensor([[query_value]], dtype=torch.float32)

    don = DeepONet(n_hist=n_hist, latent_dim=latent_dim, p=p).to(device)
    opt = torch.optim.Adam(don.parameters(), lr=lr)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"deeponet_don_ld{latent_dim}_p{p}_ep{n_epochs}_lr{lr}_seed{seed}_{ts}"
    don_dir = Path(result_dir) / "train" / run_name
    ckpt_dir = don_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cfg = {
        "h5_paths": h5_paths,
        "n_samples": n_samples,
        "latent_dim": latent_dim,
        "p": p,
        "n_hist": n_hist,
        "n_step": n_step,
        "T_limit": T_limit,
        "ae_ckpt_path": ae_ckpt_path,
        "n_epochs": n_epochs,
        "lr": lr,
        "batch_size": batch_size,
        "save_every": save_every,
        "early_time_repeat": early_time_repeat,
        "seed": seed,
        "run_name": run_name,
    }
    (don_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    loss_history = []
    n_seqs = phi_all.shape[0]
    for epoch in tqdm(range(1, n_epochs + 1), desc="DeepONet epoch"):
        don.train()

        seq_ids = torch.randint(0, n_seqs, (batch_size,))
        pos_choice = torch.tensor(
            random.choices(emphasized_train_pos, k=batch_size),
            dtype=torch.long,
        )

        phi_hist_list = []
        phi_target_list = []
        for bi in range(batch_size):
            hist_start, current_idx, target_idx = example_pairs[int(pos_choice[bi])]
            phi_hist_list.append(phi_all[int(seq_ids[bi]), hist_start:hist_start + n_hist])
            phi_target_list.append(phi_all[int(seq_ids[bi]), target_idx])

        phi_hist = torch.stack(phi_hist_list, dim=0).to(device)
        phi_target = torch.stack(phi_target_list, dim=0).to(device)
        t_vals = query_time.expand(batch_size, 1).to(device)

        opt.zero_grad()
        phi_pred = don(phi_hist, t_vals)
        loss = F.mse_loss(phi_pred, phi_target)
        loss.backward()
        opt.step()
        loss_history.append(loss.item())

        if epoch % save_every == 0 or epoch == n_epochs:
            save_don_checkpoint(
                don,
                ckpt_dir / f"epoch_{epoch:06d}.pt",
                extra={"epoch": epoch, "loss": loss.item(), "train_config": cfg},
            )

    save_don_checkpoint(
        don,
        ckpt_dir / "final.pt",
        extra={"epoch": n_epochs, "loss": loss_history[-1], "train_config": cfg},
    )
    (don_dir / "loss_history.json").write_text(json.dumps(loss_history, indent=2))
    _plot_loss(loss_history, don_dir, "DeepONet — MSE Loss (latent space)")

    don.eval()
    print(f"[train_deeponet] Done. Final loss: {loss_history[-1]:.6f}")
    return don, don_dir


# ===========================================================================
# Test / Inference
# ===========================================================================

def test_oommen2022(
    ae: ConvAutoencoder,
    don: DeepONet,
    h5_paths: list,
    n_samples: list,
    seq_idx: int = -1,
    n_hist: int = 10,
    n_step: int = 1,
    T_limit: int | None = 30,
    result_dir: str = "./data/result/baseline/deeponet",
    run_name: str = "test",
    device: torch.device | None = None,
    return_artifacts: bool = False,
) -> dict | tuple[dict, dict]:
    """
    Evaluate fixed-horizon forecasting on a single sequence.

    Here n_step means exactly the same thing as in the other baselines:
    if the last frame in the input history is t, the target is frame t+n_step.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ae.eval()
    don.eval()

    dataset = GrainDataset(h5_paths=h5_paths, n_samples=n_samples, device=torch.device("cpu"))
    seq = dataset.sequences[seq_idx]
    pair_refs, T_use = build_forecasting_pairs(
        seq_len=seq.shape[0],
        n_hist=n_hist,
        n_step=n_step,
        T_limit=T_limit,
    )
    eval_indices = list(range(T_use))

    ecr_eval = sequence_to_ecr(seq[eval_indices]).to(device)
    with torch.no_grad():
        z_eval = ae.encode(ecr_eval)

    rel_l2_by_frame = []
    pred_frames = []
    query_value = n_step / max(T_use - 1, 1)
    query_time = torch.tensor([[query_value]], dtype=torch.float32, device=device)
    with torch.no_grad():
        for hist_start, current_idx, target_idx in pair_refs:
            phi_hist = z_eval[hist_start:hist_start + n_hist].unsqueeze(0)
            z_pred = don(phi_hist, query_time)
            frame_pred = ae.decode(z_pred)
            frame_gt = ecr_eval[target_idx:target_idx + 1]

            diff = ((frame_pred - frame_gt) ** 2).sum()
            norm = (frame_gt ** 2).sum().clamp(min=1e-8)
            rel_l2 = (diff / norm).item()
            rel_l2_by_frame.append({
                "hist_start": int(hist_start),
                "current_idx": int(current_idx),
                "target_idx": int(target_idx),
                "relative_l2": float(rel_l2),
            })
            pred_frames.append(frame_pred.squeeze().cpu().numpy())

    metrics = {
        "n_hist": n_hist,
        "n_step": n_step,
        "T_use": T_use,
        "mean_relative_l2": float(np.mean([x["relative_l2"] for x in rel_l2_by_frame])),
        "relative_l2_by_frame": rel_l2_by_frame,
    }

    out_dir = Path(result_dir) / "test" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    _plot_relative_l2_curve(rel_l2_by_frame, out_dir)
    _plot_frame_grid(pred_frames, ecr_eval.cpu().numpy(), pair_refs, out_dir)

    print(f"[test_oommen2022] mean rel-L2={metrics['mean_relative_l2']:.4f}")
    print(f"[test_oommen2022] Results -> {out_dir}")
    if return_artifacts:
        pred_ecr = np.stack(pred_frames, axis=0).astype(np.float32)
        target_indices = [item["target_idx"] for item in rel_l2_by_frame]
        gt_future_ecr = ecr_eval[target_indices, 0].detach().cpu().numpy().astype(np.float32)
        artifacts = {
            "run_name": run_name,
            "n_step": int(n_step),
            "pred_ecr": pred_ecr,
            "gt_future_ecr": gt_future_ecr,
        }
        return metrics, artifacts
    return metrics


# ===========================================================================
# Plotting helpers
# ===========================================================================

def _plot_loss(loss_history: list, out_dir: Path, title: str = "Loss") -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, len(loss_history) + 1), loss_history, linewidth=1.0)
    if len(loss_history) > 1 and max(loss_history) / (min(loss_history) + 1e-12) > 100:
        ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig.savefig(out_dir / "loss_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_relative_l2_curve(rel_l2_by_frame: list[dict], out_dir: Path) -> None:
    frames = [item["target_idx"] for item in rel_l2_by_frame]
    errs = [item["relative_l2"] for item in rel_l2_by_frame]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(frames, errs, "-o", markersize=3, linewidth=1.3, color="steelblue")
    ax.set_xlabel("Target frame index")
    ax.set_ylabel("Relative L2 error")
    ax.set_title("DeepONet — Relative L2 Error")
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig.savefig(out_dir / "relative_l2_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_frame_grid(
    pred_ecr_list: list[np.ndarray],
    gt_ecr_seq: np.ndarray,
    pair_refs: list[tuple[int, int, int]],
    out_dir: Path,
) -> None:
    if not pair_refs:
        return

    chosen_positions = np.linspace(0, len(pair_refs) - 1, min(4, len(pair_refs)), dtype=int).tolist()

    n_cols = len(chosen_positions)
    fig, axes = plt.subplots(2, n_cols, figsize=(4 * n_cols, 8))
    if n_cols == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    for col, pos in enumerate(chosen_positions):
        hist_start, current_idx, target_idx = pair_refs[pos]
        axes[0, col].imshow(gt_ecr_seq[target_idx, 0], cmap="viridis", vmin=0, vmax=1)
        axes[0, col].set_title(f"GT  t={target_idx}")
        axes[0, col].axis("off")
        axes[1, col].imshow(pred_ecr_list[pos], cmap="viridis", vmin=0, vmax=1)
        axes[1, col].set_title(f"Pred t={target_idx}\n(from t={current_idx})")
        axes[1, col].axis("off")

    axes[0, 0].set_ylabel("Ground Truth", fontsize=12)
    axes[1, 0].set_ylabel("Predicted", fontsize=12)
    plt.tight_layout()
    fig.savefig(out_dir / "frame_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ===========================================================================
# Top-level entry point
# ===========================================================================

def train_oommen2022(
    h5_paths: list,
    n_samples: list,
    latent_dim: int = 196,
    p: int = 1960,
    ae_T_limit: int | None = 100,
    n_hist: int = 10,
    n_step: int = 1,
    T_limit: int | None = 30,
    ae_epochs: int = 200,
    don_epochs: int = 120000,
    ae_lr: float = 1e-3,
    don_lr: float = 1e-3,
    ae_batch_size: int = 32,
    don_batch_size: int = 64,
    ae_save_every: int = 20,
    don_save_every: int = 5000,
    early_time_repeat: int = 4,
    result_dir: str = "./data/result/baseline/deeponet",
    seed: int = 10,
    device: torch.device | None = None,
    skip_ae: bool = False,
    ae_ckpt_path: str | None = None,
) -> tuple[ConvAutoencoder, DeepONet, Path, Path]:
    """
    Full two-stage training pipeline.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if skip_ae:
        if not ae_ckpt_path:
            raise ValueError("ae_ckpt_path is required when skip_ae=True.")
        ae, _ = load_ae_checkpoint(ae_ckpt_path, device=device)
        ae_dir = Path(ae_ckpt_path).parent.parent
    else:
        ae, ae_dir = train_autoencoder(
            h5_paths=h5_paths,
            n_samples=n_samples,
            latent_dim=latent_dim,
            T_limit=ae_T_limit,
            n_epochs=ae_epochs,
            lr=ae_lr,
            batch_size=ae_batch_size,
            save_every=ae_save_every,
            result_dir=result_dir,
            seed=seed,
            device=device,
        )

    don, don_dir = train_deeponet(
        ae=ae,
        h5_paths=h5_paths,
        n_samples=n_samples,
        n_hist=n_hist,
        n_step=n_step,
        T_limit=T_limit,
        p=p,
        ae_ckpt_path=str(Path(ae_ckpt_path)) if ae_ckpt_path else str(ae_dir / "checkpoints" / "final.pt"),
        n_epochs=don_epochs,
        lr=don_lr,
        batch_size=don_batch_size,
        save_every=don_save_every,
        early_time_repeat=early_time_repeat,
        result_dir=result_dir,
        seed=seed,
        device=device,
    )
    return ae, don, ae_dir, don_dir


# ===========================================================================
# Quick self-test
# ===========================================================================

if __name__ == "__main__":
    H5_PATHS = ["./data/training_data/trainset_PF_512_dt6_All.h5"]
    N_SAMPLES = [5]
    DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    ae, don, ae_dir, don_dir = train_oommen2022(
        h5_paths=H5_PATHS,
        n_samples=N_SAMPLES,
        latent_dim=196,
        p=1960,
        ae_T_limit=100,
        n_hist=10,
        n_step=1,
        T_limit=30,
        ae_epochs=10,
        don_epochs=100,
        ae_lr=1e-3,
        don_lr=1e-3,
        ae_batch_size=16,
        don_batch_size=32,
        ae_save_every=5,
        don_save_every=25,
        early_time_repeat=4,
        result_dir="./data/result/baseline/deeponet",
        seed=10,
        device=DEVICE,
    )

    test_oommen2022(
        ae=ae,
        don=don,
        h5_paths=H5_PATHS,
        n_samples=N_SAMPLES,
        seq_idx=-1,
        n_hist=10,
        n_step=1,
        T_limit=30,
        result_dir="./data/result/baseline/deeponet",
        run_name=don_dir.name,
        device=DEVICE,
    )
