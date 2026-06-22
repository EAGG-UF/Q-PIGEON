#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
baseline/rnn/rnn.py

Latent-space recurrent QA baseline.

Protocol
--------
1. Convert grain-ID frames to the shared QA channels:
   boundary + distance + ECR.
2. Fit PCA on flattened QA-channel frames from the training set.
3. Train a recurrent latent one-step predictor.
4. During training, autoregressively roll the one-step predictor ``n_step``
   times and supervise only the final latent at time ``t+n_step``.

This preserves the latent-RNN model family while matching the shared QA
benchmark semantics used by the image-space baselines.
"""

from __future__ import annotations

import json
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
    load_ground_truth_ids,
    make_run_dir,
    save_rollout_visuals,
    set_seed,
    ids_to_qa_channels,
)
from env import GrainDataset


def sequence_to_channels(seq: torch.Tensor) -> torch.Tensor:
    """Convert a full grain-ID sequence to QA channels."""
    t, _, h, w = seq.shape
    out = np.empty((t, 3, h, w), dtype=np.float32)
    for i in range(t):
        out[i] = ids_to_qa_channels(seq[i, 0].detach().cpu().numpy())
    return torch.from_numpy(out)


class QASequenceDataset:
    """Wrap GrainDataset and lazily convert each sequence to QA channels."""

    def __init__(
        self,
        h5_paths: list[str],
        n_samples: list[int],
        t_limit: int | None = None,
    ) -> None:
        self.t_limit = t_limit
        raw_ds = GrainDataset(
            h5_paths=h5_paths,
            n_samples=n_samples,
            device=torch.device("cpu"),
        )
        self._raw_seqs = raw_ds.sequences
        self._channel_cache = [None] * len(self._raw_seqs)
        print(f"[QASequenceDataset] {len(self._raw_seqs)} sequences | t_limit={t_limit}")

    def __len__(self) -> int:
        return len(self._raw_seqs)

    def get_channel_sequence(self, seq_idx: int) -> torch.Tensor:
        if self._channel_cache[seq_idx] is None:
            seq = self._raw_seqs[seq_idx]
            channels = sequence_to_channels(seq)
            if self.t_limit is not None:
                channels = channels[:self.t_limit]
            self._channel_cache[seq_idx] = channels
        return self._channel_cache[seq_idx]


class FramePCAReducer:
    """PCA over flattened QA-channel frames using a disk-backed frame cache."""

    def __init__(self, n_components: int = 32):
        self.n_components = int(n_components)
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.frame_shape_: tuple[int, int, int] | None = None
        self.explained_variance_: np.ndarray | None = None
        self.n_frames_: int | None = None

    def fit(self, channel_sequences: list[torch.Tensor], work_dir: str | Path) -> "FramePCAReducer":
        work_dir = Path(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)

        total_frames = int(sum(seq.shape[0] for seq in channel_sequences))
        if total_frames < 2:
            raise ValueError("PCA requires at least 2 frames.")

        c, h, w = map(int, channel_sequences[0].shape[1:])
        d = c * h * w
        k = min(self.n_components, total_frames - 1)
        if k < 1:
            raise ValueError(f"n_components={self.n_components} is invalid for {total_frames} frames.")

        frame_path = work_dir / "frame_matrix.float32.dat"
        x = np.memmap(frame_path, dtype=np.float32, mode="w+", shape=(total_frames, d))

        sum_vec = np.zeros(d, dtype=np.float64)
        row = 0
        for seq in channel_sequences:
            arr = seq.numpy().reshape(seq.shape[0], d).astype(np.float32, copy=False)
            n = arr.shape[0]
            x[row:row + n] = arr
            sum_vec += arr.sum(axis=0, dtype=np.float64)
            row += n

        mean_vec = (sum_vec / total_frames).astype(np.float32)

        gram = np.zeros((total_frames, total_frames), dtype=np.float32)
        block = 64
        for i0 in range(0, total_frames, block):
            i1 = min(i0 + block, total_frames)
            xi = np.asarray(x[i0:i1], dtype=np.float32) - mean_vec[None, :]
            for j0 in range(0, i1, block):
                j1 = min(j0 + block, total_frames)
                xj = np.asarray(x[j0:j1], dtype=np.float32) - mean_vec[None, :]
                gij = xi @ xj.T
                gram[i0:i1, j0:j1] = gij
                if i0 != j0:
                    gram[j0:j1, i0:i1] = gij.T

        evals, evecs = np.linalg.eigh(gram.astype(np.float64, copy=False))
        order = np.argsort(evals)[::-1]
        evals = evals[order]
        evecs = evecs[:, order]

        pos = evals > 1e-10
        evals = evals[pos][:k]
        evecs = evecs[:, pos][:, :k]
        if len(evals) == 0:
            raise RuntimeError("PCA failed: no positive eigenvalues found.")

        svals = np.sqrt(evals).astype(np.float32)
        components = np.zeros((len(svals), d), dtype=np.float32)
        for i0 in range(0, total_frames, block):
            i1 = min(i0 + block, total_frames)
            xi = np.asarray(x[i0:i1], dtype=np.float32) - mean_vec[None, :]
            components += evecs[i0:i1].T.astype(np.float32) @ xi
        components /= svals[:, None]

        norms = np.linalg.norm(components, axis=1, keepdims=True)
        norms = np.clip(norms, 1e-12, None)
        components /= norms

        self.mean_ = mean_vec
        self.components_ = components
        self.frame_shape_ = (c, h, w)
        self.explained_variance_ = (evals / max(total_frames - 1, 1)).astype(np.float32)
        self.n_frames_ = total_frames

        del x
        frame_path.unlink(missing_ok=True)
        return self

    def transform_frames(self, frames: np.ndarray | torch.Tensor) -> np.ndarray:
        self._check_fitted()
        if hasattr(frames, "detach"):
            frames = frames.detach().cpu().numpy()
        arr = np.asarray(frames, dtype=np.float32)
        t = arr.shape[0]
        flat = arr.reshape(t, -1)
        z = (flat - self.mean_[None, :]) @ self.components_.T
        return z.astype(np.float32)

    def inverse_transform(self, latents: np.ndarray | torch.Tensor) -> np.ndarray:
        self._check_fitted()
        if hasattr(latents, "detach"):
            latents = latents.detach().cpu().numpy()
        z = np.asarray(latents, dtype=np.float32)
        flat = z @ self.components_ + self.mean_[None, :]
        c, h, w = self.frame_shape_
        frames = flat.reshape(len(z), c, h, w)
        return np.clip(frames, 0.0, 1.0).astype(np.float32)

    def state_dict(self) -> dict:
        self._check_fitted()
        return {
            "n_components": int(self.n_components),
            "mean": self.mean_,
            "components": self.components_,
            "frame_shape": list(self.frame_shape_),
            "explained_variance": self.explained_variance_,
            "n_frames": int(self.n_frames_),
        }

    @classmethod
    def from_state_dict(cls, state: dict) -> "FramePCAReducer":
        obj = cls(n_components=int(state["n_components"]))
        obj.mean_ = np.asarray(state["mean"], dtype=np.float32)
        obj.components_ = np.asarray(state["components"], dtype=np.float32)
        obj.frame_shape_ = tuple(int(x) for x in state["frame_shape"])
        obj.explained_variance_ = np.asarray(state["explained_variance"], dtype=np.float32)
        obj.n_frames_ = int(state["n_frames"])
        return obj

    def save_npz(self, path: str | Path) -> None:
        state = self.state_dict()
        np.savez_compressed(
            path,
            n_components=np.array(state["n_components"], dtype=np.int32),
            mean=state["mean"],
            components=state["components"],
            frame_shape=np.array(state["frame_shape"], dtype=np.int32),
            explained_variance=state["explained_variance"],
            n_frames=np.array(state["n_frames"], dtype=np.int32),
        )

    def _check_fitted(self) -> None:
        if self.mean_ is None or self.components_ is None or self.frame_shape_ is None:
            raise RuntimeError("FramePCAReducer is not fitted.")


class LatentSequenceDataset:
    """Random sequence sampler in latent space."""

    def __init__(
        self,
        latent_sequences: list[np.ndarray],
        n_hist: int = 1,
        n_step: int = 1,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        self.latent_sequences = [np.asarray(seq, dtype=np.float32) for seq in latent_sequences]
        self.n_hist = int(n_hist)
        self.n_step = int(n_step)
        self.device = device

        if self.n_hist < 1:
            raise ValueError(f"n_hist must be >= 1, got {self.n_hist}.")
        if self.n_step < 1:
            raise ValueError(f"n_step must be >= 1, got {self.n_step}.")

        for idx, seq in enumerate(self.latent_sequences):
            min_len = self.n_hist + self.n_step
            if len(seq) < min_len:
                raise ValueError(
                    f"Sequence {idx} too short: len={len(seq)} < n_hist+n_step={min_len}."
                )

    def __len__(self) -> int:
        return len(self.latent_sequences)

    def sample_pair(self, seq_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        seq = self.latent_sequences[seq_idx]
        max_start = len(seq) - self.n_hist - self.n_step
        t0 = int(torch.randint(0, max_start + 1, (1,)).item())
        hist = seq[t0:t0 + self.n_hist]
        target_idx = t0 + self.n_hist - 1 + self.n_step
        target = seq[target_idx]
        hist_t = torch.from_numpy(hist).unsqueeze(0).to(self.device)
        target_t = torch.from_numpy(target).unsqueeze(0).to(self.device)
        return hist_t, target_t


class LatentRNNPredictor(nn.Module):
    """One-step latent predictor using RNN/GRU/LSTM."""

    def __init__(
        self,
        latent_dim: int,
        hidden_dim: int = 80,
        num_layers: int = 1,
        rnn_type: str = "gru",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        rnn_type = str(rnn_type).lower()
        if rnn_type == "rnn":
            rnn_cls = nn.RNN
            extra = {"nonlinearity": "tanh"}
        elif rnn_type == "lstm":
            rnn_cls = nn.LSTM
            extra = {}
        elif rnn_type == "gru":
            rnn_cls = nn.GRU
            extra = {}
        else:
            raise ValueError(f"Unsupported rnn_type: {rnn_type}")

        self.rnn = rnn_cls(
            input_size=int(latent_dim),
            hidden_size=int(hidden_dim),
            num_layers=int(num_layers),
            batch_first=True,
            dropout=float(dropout) if int(num_layers) > 1 else 0.0,
            **extra,
        )
        self.head = nn.Linear(int(hidden_dim), int(latent_dim))
        self.cfg = {
            "latent_dim": int(latent_dim),
            "hidden_dim": int(hidden_dim),
            "num_layers": int(num_layers),
            "rnn_type": rnn_type,
            "dropout": float(dropout),
        }

    def forward(self, hist: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(hist)
        return self.head(out[:, -1, :])


def rollout_latent_steps(model: nn.Module, hist0: torch.Tensor, n_step: int) -> torch.Tensor:
    if n_step < 1:
        raise ValueError(f"n_step must be >= 1, got {n_step}.")
    hist = hist0
    pred = None
    for _ in range(n_step):
        pred = model(hist)
        hist = torch.cat([hist[:, 1:], pred.unsqueeze(1)], dim=1)
    return pred


def rollout_future_latents(model: nn.Module, seed_hist: torch.Tensor, n_steps: int) -> np.ndarray:
    hist = seed_hist
    preds = []
    with torch.no_grad():
        for _ in range(n_steps):
            pred = model(hist)
            preds.append(pred.squeeze(0).cpu().numpy())
            hist = torch.cat([hist[:, 1:], pred.unsqueeze(1)], dim=1)
    return np.stack(preds, axis=0).astype(np.float32)


def save_checkpoint(model: LatentRNNPredictor, path: str | Path, extra_dict: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "model_cfg": model.cfg,
    }
    if extra_dict:
        payload.update(extra_dict)
    torch.save(payload, path)
    print(f"[save_checkpoint] Saved: {path}")


def load_checkpoint(path: str | Path, device: torch.device | None = None) -> tuple[LatentRNNPredictor, dict]:
    if device is None:
        device = torch.device("cpu")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = LatentRNNPredictor(**ckpt["model_cfg"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    print(f"[load_checkpoint] Loaded: {path}")
    return model, ckpt


def _plot_loss(loss_history: list[float], out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, len(loss_history) + 1), loss_history, linewidth=1.2)
    if len(loss_history) > 1 and max(loss_history) / (min(loss_history) + 1e-12) > 100:
        ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("RNN-QA Training Loss")
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_dir / "loss_curve.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def train_rnn(
    h5_paths: list[str],
    n_samples: list[int],
    total_budget: int | None = None,
    n_hist: int = 1,
    n_step: int = 1,
    T_limit: int | None = 30,
    latent_dim: int = 32,
    hidden_dim: int = 80,
    num_layers: int = 1,
    rnn_type: str = "gru",
    dropout: float = 0.0,
    n_epochs: int | None = None,
    lr: float = 1e-3,
    grad_clip: float = 1.0,
    save_every: int = 20,
    result_dir: str = "./data/result/baseline/rnn_qa",
    seed: int = 42,
    device: torch.device | None = None,
) -> Path:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)

    channel_ds = QASequenceDataset(
        h5_paths=h5_paths,
        n_samples=n_samples,
        t_limit=T_limit,
    )
    total_sequences = len(channel_ds)
    if total_budget is not None:
        n_epochs = max(1, int(total_budget) // max(total_sequences, 1))
    elif n_epochs is None:
        raise ValueError("Either total_budget or n_epochs must be provided.")
    else:
        n_epochs = int(n_epochs)

    run_dir = make_run_dir(result_dir, "rnn", seed, n_step, total_sequences)
    pca_dir = run_dir / "pca"
    pca_dir.mkdir(parents=True, exist_ok=True)
    print(f"[train_rnn_qa] output_dir={run_dir}")

    channel_sequences = [channel_ds.get_channel_sequence(i) for i in range(len(channel_ds))]
    reducer = FramePCAReducer(n_components=latent_dim).fit(
        channel_sequences=channel_sequences,
        work_dir=pca_dir,
    )
    reducer.save_npz(pca_dir / "pca_state.npz")
    latent_sequences = [reducer.transform_frames(seq) for seq in channel_sequences]

    dataset = LatentSequenceDataset(
        latent_sequences=latent_sequences,
        n_hist=n_hist,
        n_step=n_step,
        device=device,
    )

    model = LatentRNNPredictor(
        latent_dim=reducer.components_.shape[0],
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        rnn_type=rnn_type,
        dropout=dropout,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    config = {
        "run_name": run_dir.name,
        "model": {
            "family": "latent_rnn_qa",
            "input_representation": "qa_channels_pca",
            "latent_dim": int(reducer.components_.shape[0]),
            "hidden_dim": int(hidden_dim),
            "num_layers": int(num_layers),
            "rnn_type": str(rnn_type),
            "dropout": float(dropout),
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
            "grad_clip": grad_clip,
            "save_every": save_every,
        },
        "data": {
            "h5_paths": h5_paths,
            "n_samples": n_samples,
            "total_sequences": total_sequences,
        },
        "compute": {
            "device": str(device),
            "seed": seed,
            "pca_n_frames": int(reducer.n_frames_),
            "pca_explained_variance": reducer.explained_variance_.tolist(),
        },
    }

    loss_history: list[float] = []
    seq_indices = list(range(len(dataset)))

    for epoch in tqdm(range(1, n_epochs + 1), desc="rnn_qa"):
        model.train()
        random.shuffle(seq_indices)
        epoch_losses = []

        for seq_idx in seq_indices:
            hist, target = dataset.sample_pair(seq_idx)
            pred = rollout_latent_steps(model, hist, n_step=n_step)
            loss = F.mse_loss(pred, target)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            epoch_losses.append(float(loss.item()))

        epoch_mean = float(np.mean(epoch_losses))
        loss_history.append(epoch_mean)
        print(f"[train_rnn_qa] epoch {epoch}/{n_epochs} mean_loss={epoch_mean:.6f} updates={len(epoch_losses)}")

        if epoch % save_every == 0:
            save_checkpoint(
                model,
                run_dir / "checkpoints" / f"epoch_{epoch:04d}.pt",
                extra_dict={
                    "epoch": epoch,
                    "loss_history": loss_history,
                    "train_config": config,
                    "pca_state": reducer.state_dict(),
                },
            )

    config["training"]["n_updates_total"] = len(loss_history)
    with open(run_dir / "config.json", "w") as f:
        json.dump(config, f, indent=4)
    with open(run_dir / "loss_history.json", "w") as f:
        json.dump({"loss_history": loss_history}, f, indent=4)
    save_checkpoint(
        model,
        run_dir / "checkpoints" / "final.pt",
        extra_dict={
            "epoch": n_epochs,
            "loss_history": loss_history,
            "train_config": config,
            "pca_state": reducer.state_dict(),
        },
    )
    _plot_loss(loss_history, run_dir)
    return run_dir


def run_test_rnn(
    ckpt_path: str,
    h5_path: str,
    seq_idx: int = -1,
    n_steps: int = 100,
    result_dir: str = "./data/result/baseline/rnn_qa",
    device: torch.device | None = None,
    return_artifacts: bool = False,
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = Path(ckpt_path)
    model, ckpt = load_checkpoint(str(ckpt_path), device=device)
    cfg = ckpt.get("train_config", {})
    pca_state = ckpt.get("pca_state")
    if pca_state is None:
        raise ValueError("Checkpoint does not contain PCA state.")
    reducer = FramePCAReducer.from_state_dict(pca_state)

    n_hist = int(cfg["model"].get("n_hist", 1))
    run_name = cfg.get("run_name", ckpt_path.parent.parent.name)
    gt_ids = load_ground_truth_ids(h5_path, seq_idx=seq_idx)
    gt_tensor = torch.from_numpy(gt_ids[:, np.newaxis, :, :].astype(np.int64))
    channel_seq = sequence_to_channels(gt_tensor)

    max_steps = gt_ids.shape[0] - n_hist
    n_steps = min(int(n_steps), max_steps)
    latent_seq = reducer.transform_frames(channel_seq.numpy())
    seed_hist = torch.from_numpy(latent_seq[:n_hist]).unsqueeze(0).to(device)

    pred_latents = rollout_future_latents(model=model, seed_hist=seed_hist, n_steps=n_steps)
    pred_channels = reducer.inverse_transform(pred_latents)

    out_dir = Path(result_dir) / "test" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_ids_for_viz = gt_ids[n_hist - 1:n_hist + n_steps]
    assets = save_rollout_visuals(pred_channels, gt_ids_for_viz, out_dir, "RNN-QA")

    metrics = {
        "model": "rnn_qa",
        "ckpt_path": str(ckpt_path),
        "seq_idx": int(seq_idx),
        "n_steps": int(n_steps),
        "train_n_step": int(cfg["training"]["n_step"]),
        "assets": assets,
    }
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    if return_artifacts:
        artifacts = {
            "run_name": run_name,
            "n_step": int(cfg["training"]["n_step"]),
            "pred_channels": pred_channels,
            "gt_future_channels": channel_seq[n_hist:n_hist + n_steps].numpy(),
        }
        return metrics, artifacts
    return metrics


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = train_rnn(
        h5_paths=["./data/training_data/trainset_PF_512_dt6_All.h5"],
        n_samples=[5],
        total_budget=100,
        n_hist=1,
        n_step=1,
        T_limit=30,
        latent_dim=32,
        hidden_dim=80,
        num_layers=1,
        rnn_type="gru",
        dropout=0.0,
        lr=1e-3,
        grad_clip=1.0,
        save_every=5,
        result_dir="./data/result/baseline/rnn_qa",
        seed=42,
        device=device,
    )
    print(json.dumps({"out_dir": str(out_dir)}, indent=2))
