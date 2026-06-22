from __future__ import annotations

import json
import random
import sys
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

from baseline.qa_common import (
    FEATURE_SPECS,
    ids_to_feature_channel,
    load_ground_truth_ids,
    make_run_dir,
    save_single_feature_rollout_visuals,
    set_seed,
)
from env import GrainDataset
from plot_style import DPI, FIGSIZE, LABEL_EPOCH, LABEL_LOSS, apply_matplotlib_style

apply_matplotlib_style(plt)


def sequence_to_feature(seq: torch.Tensor, feature_name: str) -> torch.Tensor:
    t, _, h, w = seq.shape
    out = np.empty((t, 1, h, w), dtype=np.float32)
    for i in range(t):
        out[i] = ids_to_feature_channel(seq[i, 0].detach().cpu().numpy(), feature_name)
    return torch.from_numpy(out)


class FeatureSequenceDataset:
    def __init__(self, h5_paths: list[str], n_samples: list[int], feature_name: str, t_limit: int | None = None) -> None:
        self.feature_name = feature_name
        self.t_limit = t_limit
        raw_ds = GrainDataset(h5_paths=h5_paths, n_samples=n_samples, device=torch.device("cpu"))
        self._raw_seqs = raw_ds.sequences
        self._feature_cache = [None] * len(self._raw_seqs)

    def __len__(self) -> int:
        return len(self._raw_seqs)

    def get_feature_sequence(self, seq_idx: int) -> torch.Tensor:
        if self._feature_cache[seq_idx] is None:
            seq = self._raw_seqs[seq_idx]
            feature = sequence_to_feature(seq, self.feature_name)
            if self.t_limit is not None:
                feature = feature[:self.t_limit]
            self._feature_cache[seq_idx] = feature
        return self._feature_cache[seq_idx]


class FramePCAReducer:
    def __init__(self, n_components: int = 32):
        self.n_components = int(n_components)
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.frame_shape_: tuple[int, int, int] | None = None
        self.explained_variance_: np.ndarray | None = None
        self.n_frames_: int | None = None

    def fit(self, feature_sequences: list[torch.Tensor], work_dir: str | Path) -> "FramePCAReducer":
        work_dir = Path(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        total_frames = int(sum(seq.shape[0] for seq in feature_sequences))
        if total_frames < 2:
            raise ValueError("PCA requires at least 2 frames.")
        c, h, w = map(int, feature_sequences[0].shape[1:])
        d = c * h * w
        k = min(self.n_components, total_frames - 1)
        x = np.empty((total_frames, d), dtype=np.float32)
        row = 0
        for seq in feature_sequences:
            arr = seq.numpy().reshape(seq.shape[0], d).astype(np.float32, copy=False)
            n = arr.shape[0]
            x[row:row + n] = arr
            row += n
        self.mean_ = x.mean(axis=0, dtype=np.float64).astype(np.float32)
        centered = x - self.mean_[None, :]
        _, svals, vt = np.linalg.svd(centered, full_matrices=False)
        self.components_ = vt[:k].astype(np.float32)
        self.frame_shape_ = (c, h, w)
        self.explained_variance_ = ((svals[:k] ** 2) / max(total_frames - 1, 1)).astype(np.float32)
        self.n_frames_ = total_frames
        return self

    def transform_frames(self, frames: np.ndarray | torch.Tensor) -> np.ndarray:
        if hasattr(frames, "detach"):
            frames = frames.detach().cpu().numpy()
        arr = np.asarray(frames, dtype=np.float32)
        flat = arr.reshape(arr.shape[0], -1)
        return ((flat - self.mean_[None, :]) @ self.components_.T).astype(np.float32)

    def inverse_transform(self, latents: np.ndarray | torch.Tensor) -> np.ndarray:
        if hasattr(latents, "detach"):
            latents = latents.detach().cpu().numpy()
        z = np.asarray(latents, dtype=np.float32)
        flat = z @ self.components_ + self.mean_[None, :]
        c, h, w = self.frame_shape_
        return np.clip(flat.reshape(len(z), c, h, w), 0.0, 1.0).astype(np.float32)

    def state_dict(self) -> dict:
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


class LatentSequenceDataset:
    def __init__(self, latent_sequences: list[np.ndarray], n_hist: int = 1, n_step: int = 1, device: torch.device = torch.device("cpu")) -> None:
        self.latent_sequences = [np.asarray(seq, dtype=np.float32) for seq in latent_sequences]
        self.n_hist = int(n_hist)
        self.n_step = int(n_step)
        self.device = device

    def __len__(self) -> int:
        return len(self.latent_sequences)

    def sample_pair(self, seq_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        seq = self.latent_sequences[seq_idx]
        max_start = len(seq) - self.n_hist - self.n_step
        t0 = int(torch.randint(0, max_start + 1, (1,)).item())
        hist = seq[t0:t0 + self.n_hist]
        target = seq[t0 + self.n_hist - 1 + self.n_step]
        return (
            torch.from_numpy(hist).unsqueeze(0).to(self.device),
            torch.from_numpy(target).unsqueeze(0).to(self.device),
        )


class LatentRNNPredictor(nn.Module):
    def __init__(self, latent_dim: int, hidden_dim: int = 80, num_layers: int = 1, rnn_type: str = "gru", dropout: float = 0.0) -> None:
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
    payload = {"model_state_dict": model.state_dict(), "model_cfg": model.cfg}
    if extra_dict:
        payload.update(extra_dict)
    torch.save(payload, path)


def load_checkpoint(path: str | Path, device: torch.device | None = None) -> tuple[LatentRNNPredictor, dict]:
    if device is None:
        device = torch.device("cpu")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = LatentRNNPredictor(**ckpt["model_cfg"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model, ckpt


def _plot_loss(loss_history: list[float], out_dir: Path, feature_name: str) -> None:
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(range(1, len(loss_history) + 1), loss_history, linewidth=1.2)
    ax.set_xlabel(LABEL_EPOCH)
    ax.set_ylabel(LABEL_LOSS)
    ax.set_title(f"RNN {feature_name} Training Loss")
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_dir / "loss_curve.png", dpi=DPI)
    plt.close(fig)


def train_rnn_single(
    h5_paths: list[str],
    n_samples: list[int],
    feature_name: str,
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
    result_dir: str = "./data/result/baseline_single_feature/rnn",
    seed: int = 42,
    device: torch.device | None = None,
) -> Path:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)

    feature_ds = FeatureSequenceDataset(h5_paths=h5_paths, n_samples=n_samples, feature_name=feature_name, t_limit=T_limit)
    total_sequences = len(feature_ds)
    if total_budget is not None:
        n_epochs = max(1, int(total_budget) // max(total_sequences, 1))
    elif n_epochs is None:
        raise ValueError("Either total_budget or n_epochs must be provided.")
    else:
        n_epochs = int(n_epochs)

    run_dir = make_run_dir(result_dir, "rnn", seed, n_step, total_sequences, feature_name)
    pca_dir = run_dir / "pca"
    pca_dir.mkdir(parents=True, exist_ok=True)

    feature_sequences = [feature_ds.get_feature_sequence(i) for i in range(len(feature_ds))]
    reducer = FramePCAReducer(n_components=latent_dim).fit(feature_sequences=feature_sequences, work_dir=pca_dir)
    latent_sequences = [reducer.transform_frames(seq) for seq in feature_sequences]
    dataset = LatentSequenceDataset(latent_sequences=latent_sequences, n_hist=n_hist, n_step=n_step, device=device)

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
        "feature_name": feature_name,
        "model": {
            "family": "latent_rnn_single_feature",
            "input_representation": f"{feature_name}_pca",
            "latent_dim": int(reducer.components_.shape[0]),
            "hidden_dim": int(hidden_dim),
            "num_layers": int(num_layers),
            "rnn_type": str(rnn_type),
            "dropout": float(dropout),
            "n_hist": int(n_hist),
            "out_ch": 1,
        },
        "training": {
            "protocol": "qpigeon_featurewise_one_step_rollout_final_supervision",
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
    for epoch in tqdm(range(1, n_epochs + 1), desc=f"rnn_{feature_name}"):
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
        print(f"[train_rnn_single] feature={feature_name} epoch {epoch}/{n_epochs} mean_loss={epoch_mean:.6f}")
        if epoch % save_every == 0:
            save_checkpoint(
                model,
                run_dir / "checkpoints" / f"epoch_{epoch:04d}.pt",
                extra_dict={"epoch": epoch, "loss_history": loss_history, "train_config": config, "pca_state": reducer.state_dict()},
            )

    config["training"]["n_updates_total"] = len(loss_history)
    with open(run_dir / "config.json", "w") as f:
        json.dump(config, f, indent=4)
    with open(run_dir / "loss_history.json", "w") as f:
        json.dump({"loss_history": loss_history}, f, indent=4)
    save_checkpoint(
        model,
        run_dir / "checkpoints" / "final.pt",
        extra_dict={"epoch": n_epochs, "loss_history": loss_history, "train_config": config, "pca_state": reducer.state_dict()},
    )
    _plot_loss(loss_history, run_dir, feature_name)
    return run_dir


def run_test_rnn_single(
    ckpt_path: str,
    h5_path: str,
    feature_name: str,
    seq_idx: int = -1,
    n_steps: int = 100,
    result_dir: str = "./data/result/baseline_single_feature/rnn",
    device: torch.device | None = None,
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(ckpt_path, device=device)
    cfg = ckpt["train_config"]
    reducer = FramePCAReducer.from_state_dict(ckpt["pca_state"])
    n_hist = int(cfg["model"].get("n_hist", 1))

    gt_ids = load_ground_truth_ids(h5_path, seq_idx=seq_idx)
    gt_tensor = torch.from_numpy(gt_ids[:, np.newaxis, :, :].astype(np.int64))
    feature_seq = sequence_to_feature(gt_tensor, feature_name)
    max_steps = gt_ids.shape[0] - n_hist
    n_steps = min(int(n_steps), max_steps)
    latent_seq = reducer.transform_frames(feature_seq.numpy())
    seed_hist = torch.from_numpy(latent_seq[:n_hist]).unsqueeze(0).to(device)
    pred_latents = rollout_future_latents(model=model, seed_hist=seed_hist, n_steps=n_steps)
    pred_feature = reducer.inverse_transform(pred_latents)

    run_name = cfg.get("run_name", Path(ckpt_path).parent.parent.name)
    out_dir = Path(result_dir) / "test" / run_name
    assets = save_single_feature_rollout_visuals(pred_feature, gt_ids[n_hist - 1:n_hist + n_steps], feature_name, out_dir, f"RNN {FEATURE_SPECS[feature_name]['label']}")
    metrics = {
        "model": "rnn_single",
        "feature_name": feature_name,
        "ckpt_path": str(ckpt_path),
        "seq_idx": int(seq_idx),
        "n_steps": int(n_steps),
        "train_n_step": int(cfg["training"]["n_step"]),
        "assets": assets,
    }
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)
    return metrics
