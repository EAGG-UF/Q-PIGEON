#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
baseline/deeponet/deeponet.py

QA-aligned DeepONet baseline with preserved AE pretraining.

Protocol
--------
1. Convert grain-ID frames to shared QA channels:
   boundary + distance + ECR.
2. Pretrain a convolutional autoencoder on individual QA-channel frames.
3. Train a one-step latent DeepONet predictor.
4. During training, autoregressively roll the one-step latent operator
   ``n_step`` times and supervise only the final latent at time ``t+n_step``.

This keeps the model family and AE dependency while matching the benchmark
facing semantics of the other QA baselines.
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from baseline.qa_common import (
    ids_to_qa_channels,
    load_ground_truth_ids,
    make_run_dir,
    save_rollout_visuals,
    set_seed,
)
from env import GrainDataset


def sequence_to_channels(seq: torch.Tensor) -> torch.Tensor:
    t, _, h, w = seq.shape
    out = np.empty((t, 3, h, w), dtype=np.float32)
    for i in range(t):
        out[i] = ids_to_qa_channels(seq[i, 0].detach().cpu().numpy())
    return torch.from_numpy(out)


def relative_l2_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    diff = ((pred - target) ** 2).sum(dim=(1, 2, 3))
    norm = (target ** 2).sum(dim=(1, 2, 3)).clamp(min=1e-8)
    return (diff / norm).mean()


class ConvAutoencoder(nn.Module):
    def __init__(self, in_ch: int = 3, latent_dim: int = 196, input_size: int = 512):
        super().__init__()
        self.in_ch = int(in_ch)
        self.latent_dim = int(latent_dim)
        self.input_size = int(input_size)
        self._spatial = input_size // 8
        self._flat_dim = 8 * self._spatial * self._spatial

        self.enc_conv = nn.Sequential(
            nn.Conv2d(in_ch, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 8, kernel_size=3, padding=1),
            nn.GELU(),
            nn.MaxPool2d(2),
        )
        self.enc_fc = nn.Linear(self._flat_dim, latent_dim)
        self.dec_fc = nn.Linear(latent_dim, self._flat_dim)
        self.dec_conv = nn.Sequential(
            nn.ConvTranspose2d(8, 8, kernel_size=2, stride=2),
            nn.GELU(),
            nn.ConvTranspose2d(8, 16, kernel_size=2, stride=2),
            nn.GELU(),
            nn.ConvTranspose2d(16, 16, kernel_size=2, stride=2),
            nn.GELU(),
            nn.Conv2d(16, in_ch, kernel_size=3, padding=1),
        )
        self.cfg = {
            "in_ch": self.in_ch,
            "latent_dim": self.latent_dim,
            "input_size": self.input_size,
        }

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.enc_conv(x)
        feat = feat.flatten(start_dim=1)
        return self.enc_fc(feat)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.dec_fc(z))
        h = h.view(-1, 8, self._spatial, self._spatial)
        out = self.dec_conv(h)
        boundary = torch.sigmoid(out[:, :1])
        continuous = torch.sigmoid(out[:, 1:])
        return torch.cat([boundary, continuous], dim=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        return self.decode(z), z


class _Sin(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x)


class BranchNet(nn.Module):
    def __init__(self, n_hist: int, latent_dim: int, p: int = 1960):
        super().__init__()
        self.n_hist = int(n_hist)
        self.latent_dim = int(latent_dim)
        self.net = nn.Sequential(
            nn.Linear(self.n_hist * self.latent_dim, p),
            _Sin(),
            nn.Linear(p, p),
        )

    def forward(self, phi_hist: torch.Tensor) -> torch.Tensor:
        return self.net(phi_hist.flatten(start_dim=1))


class TrunkNet(nn.Module):
    def __init__(self, p: int = 1960):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 128), _Sin(),
            nn.Linear(128, 128), _Sin(),
            nn.Linear(128, p),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.net(t)


class DeepONet(nn.Module):
    def __init__(self, n_hist: int, latent_dim: int, p: int = 1960):
        super().__init__()
        self.branch = BranchNet(n_hist=n_hist, latent_dim=latent_dim, p=p)
        self.trunk = TrunkNet(p=p)
        self.out_proj = nn.Linear(p, latent_dim)
        self.cfg = {"n_hist": int(n_hist), "latent_dim": int(latent_dim), "p": int(p)}

    def forward(self, phi_hist: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.out_proj(self.branch(phi_hist) * self.trunk(t))


def rollout_latent_operator_steps(
    model: DeepONet,
    hist0: torch.Tensor,
    query_t: torch.Tensor,
    n_step: int,
) -> torch.Tensor:
    hist = hist0
    pred = None
    for _ in range(n_step):
        pred = model(hist, query_t)
        hist = torch.cat([hist[:, 1:], pred.unsqueeze(1)], dim=1)
    return pred


def rollout_future_latents(
    model: DeepONet,
    seed_hist: torch.Tensor,
    query_t: torch.Tensor,
    n_steps: int,
) -> np.ndarray:
    hist = seed_hist
    preds = []
    with torch.no_grad():
        for _ in range(n_steps):
            pred = model(hist, query_t)
            preds.append(pred.squeeze(0).cpu().numpy())
            hist = torch.cat([hist[:, 1:], pred.unsqueeze(1)], dim=1)
    return np.stack(preds, axis=0).astype(np.float32)


def save_ae_checkpoint(model: ConvAutoencoder, path: str | Path, extra: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model_state_dict": model.state_dict(), "model_cfg": model.cfg}
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_ae_checkpoint(path: str | Path, device: torch.device | None = None) -> tuple[ConvAutoencoder, dict]:
    if device is None:
        device = torch.device("cpu")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = ConvAutoencoder(**ckpt["model_cfg"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model, ckpt


def save_don_checkpoint(model: DeepONet, path: str | Path, extra: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model_state_dict": model.state_dict(), "model_cfg": model.cfg}
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_don_checkpoint(path: str | Path, device: torch.device | None = None) -> tuple[DeepONet, dict]:
    if device is None:
        device = torch.device("cpu")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = DeepONet(**ckpt["model_cfg"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model, ckpt


def _plot_loss(loss_history: list[float], out_dir: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, len(loss_history) + 1), loss_history, linewidth=1.0)
    if len(loss_history) > 1 and max(loss_history) / (min(loss_history) + 1e-12) > 100:
        ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig.savefig(out_dir / "loss_curve.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def train_autoencoder(
    h5_paths: list[str],
    n_samples: list[int],
    latent_dim: int = 196,
    T_limit: int | None = 100,
    n_epochs: int = 200,
    lr: float = 1e-3,
    batch_size: int = 32,
    save_every: int = 20,
    result_dir: str = "./data/result/baseline/deeponet_qa",
    seed: int = 42,
    device: torch.device | None = None,
) -> tuple[ConvAutoencoder, Path]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)

    dataset = GrainDataset(h5_paths=h5_paths, n_samples=n_samples, device=torch.device("cpu"))
    n_seqs = len(dataset)
    t_full = dataset.sequences[0].shape[0]
    t_use = t_full if T_limit is None else min(t_full, T_limit)
    h = dataset.sequences[0].shape[-2]

    frame_refs = [(si, ti) for si in range(n_seqs) for ti in range(t_use)]
    ae = ConvAutoencoder(in_ch=3, latent_dim=latent_dim, input_size=h).to(device)
    opt = torch.optim.Adam(ae.parameters(), lr=lr)

    run_dir = Path(result_dir) / "train" / f"deeponet_qa_ae_ld{latent_dim}_ep{n_epochs}_lr{lr}_seed{seed}_{Path.cwd().name}"
    if run_dir.exists():
        run_dir = Path(result_dir) / "train" / f"{run_dir.name}_{random.randint(1000,9999)}"
    ckpt_dir = run_dir / "checkpoints"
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
        "input_size": h,
        "run_name": run_dir.name,
        "representation": "qa_channels",
    }
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    loss_history = []
    for epoch in tqdm(range(1, n_epochs + 1), desc="deeponet_qa_ae"):
        ae.train()
        random.shuffle(frame_refs)
        epoch_losses = []

        for batch_start in range(0, len(frame_refs), batch_size):
            refs = frame_refs[batch_start: batch_start + batch_size]
            frames = []
            for seq_idx, t_idx in refs:
                raw = dataset.sequences[seq_idx][t_idx, 0]
                frames.append(torch.from_numpy(ids_to_qa_channels(raw)))
            x = torch.stack(frames, dim=0).to(device)

            opt.zero_grad(set_to_none=True)
            x_hat, _ = ae(x)
            loss = relative_l2_loss(x_hat, x)
            loss.backward()
            opt.step()
            epoch_losses.append(float(loss.item()))

        avg_loss = float(np.mean(epoch_losses))
        loss_history.append(avg_loss)
        print(f"[train_deeponet_qa_ae] epoch {epoch}/{n_epochs} mean_loss={avg_loss:.6f}")
        if epoch % save_every == 0 or epoch == n_epochs:
            save_ae_checkpoint(ae, ckpt_dir / f"epoch_{epoch:04d}.pt", extra={"epoch": epoch, "loss": avg_loss, "train_config": cfg})

    save_ae_checkpoint(ae, ckpt_dir / "final.pt", extra={"epoch": n_epochs, "loss": loss_history[-1], "train_config": cfg})
    (run_dir / "loss_history.json").write_text(json.dumps({"loss_history": loss_history}, indent=4))
    _plot_loss(loss_history, run_dir, "DeepONet-QA AE Loss")
    return ae, run_dir


def _load_channel_sequences(h5_paths: list[str], n_samples: list[int], T_limit: int | None) -> list[torch.Tensor]:
    dataset = GrainDataset(h5_paths=h5_paths, n_samples=n_samples, device=torch.device("cpu"))
    out = []
    for seq in dataset.sequences:
        channels = sequence_to_channels(seq)
        if T_limit is not None:
            channels = channels[:T_limit]
        out.append(channels)
    return out


def train_deeponet(
    ae: ConvAutoencoder,
    h5_paths: list[str],
    n_samples: list[int],
    total_budget: int | None = None,
    n_hist: int = 1,
    n_step: int = 1,
    T_limit: int | None = 100,
    p: int = 1960,
    ae_ckpt_path: str | None = None,
    n_epochs: int | None = None,
    lr: float = 1e-3,
    batch_size: int = 64,
    save_every: int = 500,
    result_dir: str = "./data/result/baseline/deeponet_qa",
    seed: int = 42,
    device: torch.device | None = None,
) -> tuple[DeepONet, Path]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)
    ae.eval()

    total_sequences = sum(n_samples)
    if total_budget is not None:
        n_epochs = max(1, int(total_budget) // max(total_sequences, 1))
    elif n_epochs is None:
        raise ValueError("Either total_budget or n_epochs must be provided.")
    else:
        n_epochs = int(n_epochs)

    channel_sequences = _load_channel_sequences(h5_paths, n_samples, T_limit=T_limit)
    latent_sequences = []
    with torch.no_grad():
        for seq in channel_sequences:
            latent_sequences.append(ae.encode(seq.to(device)).cpu().numpy())

    min_len = min(seq.shape[0] for seq in latent_sequences)
    if min_len < n_hist + n_step:
        raise ValueError("Sequences are too short for the requested n_hist and n_step.")

    model = DeepONet(n_hist=n_hist, latent_dim=ae.latent_dim, p=p).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    run_dir = make_run_dir(result_dir, "deeponet", seed, n_step, total_sequences)
    query_t = torch.tensor([[1.0]], dtype=torch.float32, device=device)

    config = {
        "run_name": run_dir.name,
        "model": {
            "family": "deeponet_qa",
            "input_representation": "qa_channels_ae_latent",
            "ae_pretraining": True,
            "latent_dim": ae.latent_dim,
            "p": int(p),
            "n_hist": int(n_hist),
            "out_ch": 3,
        },
        "training": {
            "protocol": "qpigeon_aligned_shared_one_step_rollout_final_supervision",
            "n_step": int(n_step),
            "n_epochs": int(n_epochs),
            "n_updates_total": 0,
            "loss_history_type": "per_epoch",
            "total_budget": total_budget,
            "t_limit": T_limit,
            "lr": lr,
            "grad_clip": None,
            "save_every": save_every,
            "ae_ckpt_path": ae_ckpt_path,
        },
        "data": {
            "h5_paths": h5_paths,
            "n_samples": n_samples,
            "total_sequences": total_sequences,
        },
        "compute": {"device": str(device), "seed": seed},
    }

    loss_history: list[float] = []
    seq_indices = list(range(len(latent_sequences)))
    for epoch in tqdm(range(1, n_epochs + 1), desc="deeponet_qa"):
        model.train()
        epoch_losses = []
        random.shuffle(seq_indices)
        for seq_idx in seq_indices:
            seq = latent_sequences[seq_idx]
            max_start = len(seq) - n_hist - n_step
            t0 = int(torch.randint(0, max_start + 1, (1,)).item())
            hist = torch.from_numpy(seq[t0:t0 + n_hist]).unsqueeze(0).to(device)
            target_idx = t0 + n_hist - 1 + n_step
            target = torch.from_numpy(seq[target_idx]).unsqueeze(0).to(device)

            opt.zero_grad(set_to_none=True)
            pred = rollout_latent_operator_steps(model, hist, query_t, n_step=n_step)
            loss = F.mse_loss(pred, target)
            loss.backward()
            opt.step()
            epoch_losses.append(float(loss.item()))

        epoch_mean = float(np.mean(epoch_losses))
        loss_history.append(epoch_mean)
        print(f"[train_deeponet_qa] epoch {epoch}/{n_epochs} mean_loss={epoch_mean:.6f} updates={len(epoch_losses)}")
        if epoch % save_every == 0:
            save_don_checkpoint(model, run_dir / "checkpoints" / f"epoch_{epoch:04d}.pt", extra={"epoch": epoch, "loss_history": loss_history, "train_config": config})

    config["training"]["n_updates_total"] = len(loss_history)
    (run_dir / "config.json").write_text(json.dumps(config, indent=4))
    (run_dir / "loss_history.json").write_text(json.dumps({"loss_history": loss_history}, indent=4))
    save_don_checkpoint(model, run_dir / "checkpoints" / "final.pt", extra={"epoch": n_epochs, "loss_history": loss_history, "train_config": config})
    _plot_loss(loss_history, run_dir, "DeepONet-QA Loss")
    return model, run_dir


def test_oommen2022(
    ae: ConvAutoencoder,
    don: DeepONet,
    h5_paths: list[str],
    n_samples: list[int],
    seq_idx: int = -1,
    n_hist: int = 1,
    n_step: int = 1,
    n_steps: int = 100,
    T_limit: int | None = 100,
    result_dir: str = "./data/result/baseline/deeponet_qa",
    run_name: str = "test",
    device: torch.device | None = None,
    return_artifacts: bool = False,
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ae.eval()
    don.eval()

    gt_ids = load_ground_truth_ids(h5_paths[0], seq_idx=seq_idx)
    gt_tensor = torch.from_numpy(gt_ids[:, np.newaxis, :, :].astype(np.int64))
    channel_seq = sequence_to_channels(gt_tensor)
    if T_limit is not None:
        channel_seq = channel_seq[:T_limit]
        gt_ids = gt_ids[:T_limit]
    n_steps = min(int(n_steps), len(channel_seq) - n_hist)

    with torch.no_grad():
        latent_seq = ae.encode(channel_seq.to(device)).cpu().numpy()
    seed_hist = torch.from_numpy(latent_seq[:n_hist]).unsqueeze(0).to(device)
    query_t = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    pred_latents = rollout_future_latents(don, seed_hist, query_t, n_steps=n_steps)
    with torch.no_grad():
        pred_channels = ae.decode(torch.from_numpy(pred_latents).to(device)).cpu().numpy()

    out_dir = Path(result_dir) / "test" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_ids_for_viz = gt_ids[n_hist - 1:n_hist + n_steps]
    assets = save_rollout_visuals(pred_channels, gt_ids_for_viz, out_dir, "DeepONet-QA")

    gt_future_channels = channel_seq[n_hist:n_hist + n_steps].numpy()
    rel_l2 = []
    for pred, target in zip(pred_channels, gt_future_channels):
        diff = float(np.square(pred - target).sum())
        norm = max(float(np.square(target).sum()), 1e-8)
        rel_l2.append(diff / norm)

    metrics = {
        "model": "deeponet_qa",
        "n_hist": int(n_hist),
        "n_step": int(n_step),
        "n_steps": int(n_steps),
        "mean_relative_l2": float(np.mean(rel_l2)) if rel_l2 else None,
        "assets": assets,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=4))
    if return_artifacts:
        artifacts = {
            "run_name": run_name,
            "n_step": int(n_step),
            "pred_channels": pred_channels.astype(np.float32),
            "gt_future_channels": gt_future_channels.astype(np.float32),
        }
        return metrics, artifacts
    return metrics


def train_oommen2022(
    h5_paths: list[str],
    n_samples: list[int],
    latent_dim: int = 196,
    p: int = 1960,
    ae_T_limit: int | None = 100,
    n_hist: int = 1,
    n_step: int = 1,
    T_limit: int | None = 100,
    total_budget: int | None = None,
    ae_epochs: int | None = None,
    don_epochs: int | None = None,
    ae_lr: float = 1e-3,
    don_lr: float = 1e-3,
    ae_batch_size: int = 32,
    don_batch_size: int = 64,
    ae_save_every: int = 20,
    don_save_every: int = 500,
    result_dir: str = "./data/result/baseline/deeponet_qa",
    seed: int = 42,
    device: torch.device | None = None,
    skip_ae: bool = False,
    ae_ckpt_path: str | None = None,
) -> tuple[ConvAutoencoder, DeepONet, Path, Path]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    total_sequences = sum(n_samples)
    if total_budget is not None:
        ae_epochs = max(1, int(total_budget) // max(total_sequences, 1))
        don_epochs = max(1, int(total_budget) // max(total_sequences, 1))
    else:
        ae_epochs = 200 if ae_epochs is None else int(ae_epochs)
        don_epochs = 200 if don_epochs is None else int(don_epochs)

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
        total_budget=total_budget,
        n_hist=n_hist,
        n_step=n_step,
        T_limit=T_limit,
        p=p,
        ae_ckpt_path=str(Path(ae_ckpt_path)) if ae_ckpt_path else str(ae_dir / "checkpoints" / "final.pt"),
        n_epochs=don_epochs,
        lr=don_lr,
        batch_size=don_batch_size,
        save_every=don_save_every,
        result_dir=result_dir,
        seed=seed,
        device=device,
    )
    return ae, don, ae_dir, don_dir


if __name__ == "__main__":
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ae, don, ae_dir, don_dir = train_oommen2022(
        h5_paths=["./data/training_data/trainset_PF_512_dt6_All.h5"],
        n_samples=[5],
        latent_dim=196,
        p=1960,
        ae_T_limit=100,
        n_hist=1,
        n_step=1,
        T_limit=100,
        total_budget=100,
        ae_lr=1e-3,
        don_lr=1e-3,
        ae_batch_size=16,
        don_batch_size=32,
        ae_save_every=5,
        don_save_every=5,
        result_dir="./data/result/baseline/deeponet_qa",
        seed=42,
        device=device,
    )
    print(json.dumps({"ae_dir": str(ae_dir), "don_dir": str(don_dir)}, indent=2))
