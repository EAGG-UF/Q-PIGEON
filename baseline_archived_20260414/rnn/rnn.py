#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
baseline/rnn/rnn.py

Latent-space recurrent baseline inspired by Hu et al. (2022), adapted to the
Q-PIGEON grain-growth data.

Pipeline
--------
1. Convert grain-ID frames to single-channel ECR images.
2. Fit PCA on flattened ECR frames from the training set.
3. Train a recurrent latent predictor (default: GRU) to forecast the next
   latent state from a short latent history.
4. During training, roll the one-step latent predictor autoregressively
   ``n_step`` times and supervise only the final latent at time ``t+n_step``.

This keeps the meaning of ``n_step`` aligned with the other baselines:
if the last frame in the input history is ``t``, the training target is the
frame at ``t+n_step``.
"""

from __future__ import annotations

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


_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from env import GrainDataset


def grain_id_to_ecr(frame) -> np.ndarray:
    """Convert one integer grain-ID frame to a normalised ECR image."""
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
    """Convert a full grain-ID sequence to float32 ECR images in [0, 1]."""
    T, _, H, W = seq.shape
    out = np.empty((T, 1, H, W), dtype=np.float32)
    for t in range(T):
        out[t, 0] = grain_id_to_ecr(seq[t, 0])
    return torch.from_numpy(out)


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


class ECRSequenceDataset:
    """
    Wrap GrainDataset and lazily convert each sequence to ECR.
    """

    def __init__(
        self,
        h5_paths: list[str],
        n_samples: list[int],
        T_limit: int | None = None,
    ):
        self.T_limit = T_limit
        raw_ds = GrainDataset(
            h5_paths=h5_paths,
            n_samples=n_samples,
            device=torch.device("cpu"),
        )
        self._raw_seqs = raw_ds.sequences
        self._ecr_cache = [None] * len(self._raw_seqs)
        print(
            f"[ECRSequenceDataset] {len(self._raw_seqs)} sequences | "
            f"T_limit={T_limit}"
        )

    def __len__(self) -> int:
        return len(self._raw_seqs)

    def get_ecr_sequence(self, seq_idx: int) -> torch.Tensor:
        """Return cached (T_use, 1, H, W) float32 ECR tensor."""
        if self._ecr_cache[seq_idx] is None:
            seq = self._raw_seqs[seq_idx]
            ecr = sequence_to_ecr(seq)
            if self.T_limit is not None:
                ecr = ecr[:self.T_limit]
            self._ecr_cache[seq_idx] = ecr
        return self._ecr_cache[seq_idx]


class FramePCAReducer:
    """
    PCA over flattened ECR frames using a disk-backed frame cache.

    The implementation avoids keeping the full frame matrix in RAM by storing
    flattened frames in a memmap and computing the dual Gram matrix blockwise.
    This is practical here because the number of training frames is much
    smaller than the pixel dimension of a 512x512 image.
    """

    def __init__(self, n_components: int = 32):
        self.n_components = int(n_components)
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.image_shape_: tuple[int, int] | None = None
        self.explained_variance_: np.ndarray | None = None
        self.n_frames_: int | None = None

    def fit(self, ecr_sequences: list[torch.Tensor], work_dir: str | Path) -> "FramePCAReducer":
        """
        Fit PCA on all frames from the provided ECR sequences.
        """
        work_dir = Path(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)

        total_frames = int(sum(seq.shape[0] for seq in ecr_sequences))
        if total_frames < 2:
            raise ValueError("PCA requires at least 2 frames.")

        H = int(ecr_sequences[0].shape[-2])
        W = int(ecr_sequences[0].shape[-1])
        D = H * W
        k = min(self.n_components, total_frames - 1)
        if k < 1:
            raise ValueError(f"n_components={self.n_components} is invalid for {total_frames} frames.")

        frame_path = work_dir / "frame_matrix.float32.dat"
        X = np.memmap(frame_path, dtype=np.float32, mode="w+", shape=(total_frames, D))

        sum_vec = np.zeros(D, dtype=np.float64)
        row = 0
        for seq in ecr_sequences:
            arr = seq.squeeze(1).numpy().reshape(seq.shape[0], D).astype(np.float32, copy=False)
            n = arr.shape[0]
            X[row:row + n] = arr
            sum_vec += arr.sum(axis=0, dtype=np.float64)
            row += n

        mean_vec = (sum_vec / total_frames).astype(np.float32)

        gram = np.zeros((total_frames, total_frames), dtype=np.float32)
        block = 64
        for i0 in range(0, total_frames, block):
            i1 = min(i0 + block, total_frames)
            Xi = np.asarray(X[i0:i1], dtype=np.float32) - mean_vec[None, :]
            for j0 in range(0, i1, block):
                j1 = min(j0 + block, total_frames)
                Xj = np.asarray(X[j0:j1], dtype=np.float32) - mean_vec[None, :]
                Gij = Xi @ Xj.T
                gram[i0:i1, j0:j1] = Gij
                if i0 != j0:
                    gram[j0:j1, i0:i1] = Gij.T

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
        components = np.zeros((len(svals), D), dtype=np.float32)
        for i0 in range(0, total_frames, block):
            i1 = min(i0 + block, total_frames)
            Xi = np.asarray(X[i0:i1], dtype=np.float32) - mean_vec[None, :]
            components += evecs[i0:i1].T.astype(np.float32) @ Xi
        components /= svals[:, None]

        norms = np.linalg.norm(components, axis=1, keepdims=True)
        norms = np.clip(norms, 1e-12, None)
        components /= norms

        self.mean_ = mean_vec
        self.components_ = components
        self.image_shape_ = (H, W)
        self.explained_variance_ = (evals / max(total_frames - 1, 1)).astype(np.float32)
        self.n_frames_ = total_frames

        del X
        frame_path.unlink(missing_ok=True)
        return self

    def transform_frames(self, frames: np.ndarray | torch.Tensor) -> np.ndarray:
        """Project frames to latent space. Input shape: (T,1,H,W) or (T,H,W)."""
        self._check_fitted()
        if hasattr(frames, "detach"):
            frames = frames.detach().cpu().numpy()
        arr = np.asarray(frames, dtype=np.float32)
        if arr.ndim == 4:
            arr = arr[:, 0]
        T = arr.shape[0]
        flat = arr.reshape(T, -1)
        z = (flat - self.mean_[None, :]) @ self.components_.T
        return z.astype(np.float32)

    def inverse_transform(self, latents: np.ndarray | torch.Tensor) -> np.ndarray:
        """Reconstruct ECR frames from latent vectors. Returns (T,H,W)."""
        self._check_fitted()
        if hasattr(latents, "detach"):
            latents = latents.detach().cpu().numpy()
        z = np.asarray(latents, dtype=np.float32)
        flat = z @ self.components_ + self.mean_[None, :]
        H, W = self.image_shape_
        frames = flat.reshape(len(z), H, W)
        return np.clip(frames, 0.0, 1.0).astype(np.float32)

    def state_dict(self) -> dict:
        """Serialise reducer state."""
        self._check_fitted()
        return {
            "n_components": int(self.n_components),
            "mean": self.mean_,
            "components": self.components_,
            "image_shape": list(self.image_shape_),
            "explained_variance": self.explained_variance_,
            "n_frames": int(self.n_frames_),
        }

    @classmethod
    def from_state_dict(cls, state: dict) -> "FramePCAReducer":
        """Restore a reducer from serialised state."""
        obj = cls(n_components=int(state["n_components"]))
        obj.mean_ = np.asarray(state["mean"], dtype=np.float32)
        obj.components_ = np.asarray(state["components"], dtype=np.float32)
        obj.image_shape_ = tuple(int(x) for x in state["image_shape"])
        obj.explained_variance_ = np.asarray(state["explained_variance"], dtype=np.float32)
        obj.n_frames_ = int(state["n_frames"])
        return obj

    def save_npz(self, path: str | Path) -> None:
        """Save reducer state to .npz."""
        state = self.state_dict()
        np.savez_compressed(
            path,
            n_components=np.array(state["n_components"], dtype=np.int32),
            mean=state["mean"],
            components=state["components"],
            image_shape=np.array(state["image_shape"], dtype=np.int32),
            explained_variance=state["explained_variance"],
            n_frames=np.array(state["n_frames"], dtype=np.int32),
        )

    @classmethod
    def load_npz(cls, path: str | Path) -> "FramePCAReducer":
        """Load reducer state from .npz."""
        data = np.load(path)
        return cls.from_state_dict({
            "n_components": int(data["n_components"]),
            "mean": data["mean"],
            "components": data["components"],
            "image_shape": data["image_shape"].tolist(),
            "explained_variance": data["explained_variance"],
            "n_frames": int(data["n_frames"]),
        })

    def _check_fitted(self) -> None:
        if self.mean_ is None or self.components_ is None or self.image_shape_ is None:
            raise RuntimeError("FramePCAReducer is not fitted.")


class LatentSequenceDataset:
    """
    Random sequence sampler in latent space.

    Each sample contains a latent history of length ``n_hist``. If the last
    history frame is ``t``, the target is the frame at ``t+n_step``.
    """

    def __init__(
        self,
        latent_sequences: list[np.ndarray],
        n_hist: int = 4,
        n_step: int = 1,
        device: torch.device = torch.device("cpu"),
    ):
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
        """
        Return one history/target pair.

        hist   : (1, n_hist, latent_dim)
        target : (1, latent_dim) = frame at t+n_step
        """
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
    """
    One-step latent predictor using RNN/GRU/LSTM.
    """

    def __init__(
        self,
        latent_dim: int,
        hidden_dim: int = 80,
        num_layers: int = 1,
        rnn_type: str = "gru",
        dropout: float = 0.0,
    ):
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

        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.rnn_type = rnn_type
        self.dropout = float(dropout)

        self.rnn = rnn_cls(
            input_size=self.latent_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=self.dropout if self.num_layers > 1 else 0.0,
            **extra,
        )
        self.head = nn.Linear(self.hidden_dim, self.latent_dim)
        self.cfg = {
            "latent_dim": self.latent_dim,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "rnn_type": self.rnn_type,
            "dropout": self.dropout,
        }

    def forward(self, hist: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        hist : (B, n_hist, latent_dim)

        Returns
        -------
        pred : (B, latent_dim) next latent state
        """
        out, _ = self.rnn(hist)
        return self.head(out[:, -1, :])


def rollout_latent_steps(
    model: nn.Module,
    hist0: torch.Tensor,
    n_step: int,
) -> torch.Tensor:
    """
    Roll a one-step latent predictor forward autoregressively for ``n_step``.
    """
    if n_step < 1:
        raise ValueError(f"n_step must be >= 1, got {n_step}.")

    hist = hist0
    pred = None
    for _ in range(n_step):
        pred = model(hist)
        hist = torch.cat([hist[:, 1:], pred.unsqueeze(1)], dim=1)
    return pred


def rollout_future_latents(
    model: nn.Module,
    seed_hist: torch.Tensor,
    n_steps: int,
) -> np.ndarray:
    """
    Predict a contiguous future latent trajectory one step at a time.
    """
    hist = seed_hist
    preds = []
    with torch.no_grad():
        for _ in range(n_steps):
            pred = model(hist)
            preds.append(pred.squeeze(0).cpu().numpy())
            hist = torch.cat([hist[:, 1:], pred.unsqueeze(1)], dim=1)
    return np.stack(preds, axis=0).astype(np.float32)


def save_checkpoint(
    model: LatentRNNPredictor,
    path: str | Path,
    extra_dict: dict | None = None,
) -> None:
    """Save model weights, config, and optional extras."""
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


def load_checkpoint(
    path: str | Path,
    device: torch.device | None = None,
) -> tuple[LatentRNNPredictor, dict]:
    """Load an RNN predictor checkpoint."""
    if device is None:
        device = torch.device("cpu")
    # The checkpoint stores PCA numpy arrays in addition to model weights, so
    # PyTorch 2.6's safer default (weights_only=True) is too restrictive here.
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = LatentRNNPredictor(**ckpt["model_cfg"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    print(f"[load_checkpoint] Loaded: {path}")
    return model, ckpt


def _plot_loss(loss_history: list[float], out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, len(loss_history) + 1), loss_history, linewidth=1.2)
    if len(loss_history) > 1 and max(loss_history) / (min(loss_history) + 1e-12) > 100:
        ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_title("Latent RNN — Training Loss")
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_dir / "loss_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[_plot_loss] Saved: {out_dir / 'loss_curve.png'}")


def train_rnn(
    h5_paths: list[str],
    n_samples: list[int],
    n_hist: int = 4,
    n_step: int = 1,
    T_limit: int | None = 30,
    latent_dim: int = 32,
    hidden_dim: int = 80,
    num_layers: int = 1,
    rnn_type: str = "gru",
    dropout: float = 0.0,
    n_epochs: int = 200,
    lr: float = 1e-3,
    grad_clip: float = 1.0,
    save_every: int = 20,
    result_dir: str = "./data/result/baseline/rnn",
    seed: int = 42,
    device: torch.device | None = None,
) -> Path:
    """
    Train the latent-space recurrent baseline.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    set_seed(seed)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    total_seqs = sum(n_samples)
    run_name = (
        f"rnn_{rnn_type}_ns{total_seqs}_hist{n_hist}_step{n_step}"
        f"_ld{latent_dim}_hd{hidden_dim}_lr{lr:.0e}_seed{seed}_{ts}"
    )
    result_dir = Path(result_dir)
    train_dir = result_dir / "train" / run_name
    ckpt_dir = train_dir / "checkpoints"
    pca_dir = train_dir / "pca"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pca_dir.mkdir(parents=True, exist_ok=True)
    print(f"[train_rnn] Output dir: {train_dir}")

    ecr_ds = ECRSequenceDataset(
        h5_paths=h5_paths,
        n_samples=n_samples,
        T_limit=T_limit,
    )
    ecr_sequences = [ecr_ds.get_ecr_sequence(i) for i in range(len(ecr_ds))]

    reducer = FramePCAReducer(n_components=latent_dim).fit(
        ecr_sequences=ecr_sequences,
        work_dir=pca_dir,
    )
    reducer.save_npz(pca_dir / "pca_state.npz")
    latent_sequences = [reducer.transform_frames(seq) for seq in ecr_sequences]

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
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    config = {
        "model": "latent_rnn",
        "h5_paths": h5_paths,
        "n_samples": n_samples,
        "n_hist": n_hist,
        "n_step": n_step,
        "T_limit": T_limit,
        "latent_dim": int(reducer.components_.shape[0]),
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "rnn_type": rnn_type,
        "dropout": dropout,
        "n_epochs": n_epochs,
        "lr": lr,
        "grad_clip": grad_clip,
        "save_every": save_every,
        "seed": seed,
        "device": str(device),
        "run_name": run_name,
        "timestamp": ts,
        "n_params": n_params,
        "pca_n_frames": int(reducer.n_frames_),
        "pca_explained_variance": reducer.explained_variance_.tolist(),
    }
    (train_dir / "config.json").write_text(json.dumps(config, indent=4))

    loss_history = []
    n_seq = len(dataset)

    for epoch in tqdm(range(1, n_epochs + 1), desc="Epochs"):
        model.train()
        epoch_losses = []

        seq_order = list(range(n_seq))
        random.shuffle(seq_order)

        for seq_idx in seq_order:
            hist, target = dataset.sample_pair(seq_idx)
            pred = rollout_latent_steps(model, hist, n_step=n_step)
            loss = F.mse_loss(pred, target)

            optimizer.zero_grad()
            loss.backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            epoch_losses.append(loss.item())

        epoch_mean = float(np.mean(epoch_losses))
        loss_history.append(epoch_mean)
        tqdm.write(f"  Epoch {epoch:4d}/{n_epochs}  loss={epoch_mean:.6f}")

        if epoch % save_every == 0:
            save_checkpoint(
                model,
                ckpt_dir / f"epoch_{epoch:04d}.pt",
                extra_dict={
                    "epoch": epoch,
                    "loss_history": loss_history,
                    "train_config": config,
                    "pca_state": reducer.state_dict(),
                },
            )

    save_checkpoint(
        model,
        ckpt_dir / "final.pt",
        extra_dict={
            "epoch": n_epochs,
            "loss_history": loss_history,
            "train_config": config,
            "pca_state": reducer.state_dict(),
        },
    )
    (train_dir / "loss_history.json").write_text(json.dumps(loss_history, indent=2))
    _plot_loss(loss_history, train_dir)

    print(f"[train_rnn] Done. Final loss: {loss_history[-1]:.6f}")
    return train_dir


if __name__ == "__main__":
    H5_PATHS = ["./data/training_data/trainset_PF_512_dt6_All.h5"]
    N_SAMPLES = [5]
    DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    train_rnn(
        h5_paths=H5_PATHS,
        n_samples=N_SAMPLES,
        n_hist=4,
        n_step=1,
        T_limit=30,
        latent_dim=32,
        hidden_dim=80,
        num_layers=1,
        rnn_type="gru",
        dropout=0.0,
        n_epochs=10,
        lr=1e-3,
        grad_clip=1.0,
        save_every=5,
        result_dir="./data/result/baseline/rnn",
        seed=42,
        device=DEVICE,
    )
