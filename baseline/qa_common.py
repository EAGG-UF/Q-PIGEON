from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import h5py
import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi

from env import GrainDataset
from plot_style import (
    DPI,
    FIGSIZE,
    FONT_SIZE,
    LABEL_EPOCH,
    LABEL_LOSS,
    LABEL_MEAN_GRAIN_AREA,
    LABEL_TIME,
    apply_matplotlib_style,
)

apply_matplotlib_style(plt)

FEATURE_SPECS = {
    "boundary": {"index": 0, "label": "Boundary", "cmap": "magma", "loss": "bce"},
    "distance": {"index": 1, "label": "Distance", "cmap": "viridis", "loss": "l1"},
    "ecr": {"index": 2, "label": "ECR", "cmap": "plasma", "loss": "l1"},
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_ground_truth_ids(h5_path: str, seq_idx: int = -1) -> np.ndarray:
    with h5py.File(h5_path, "r") as f:
        raw = f["ims_id"]
        if raw.ndim == 5:
            ids = raw[seq_idx, :, 0]
        elif raw.ndim == 4:
            ids = raw[seq_idx]
        else:
            raise ValueError(f"Unsupported ims_id shape: {raw.shape}")
    return np.asarray(ids, dtype=np.int64)


def boundary_mask_from_ids(ids: np.ndarray) -> np.ndarray:
    b = np.zeros(ids.shape, dtype=bool)
    b[:-1, :] |= ids[:-1, :] != ids[1:, :]
    b[1:, :] |= ids[1:, :] != ids[:-1, :]
    b[:, :-1] |= ids[:, :-1] != ids[:, 1:]
    b[:, 1:] |= ids[:, 1:] != ids[:, :-1]
    return b


def ecr_map_from_ids(ids: np.ndarray) -> np.ndarray:
    uniq, counts = np.unique(ids, return_counts=True)
    ecr = np.zeros(ids.shape, dtype=np.float32)
    vals = np.sqrt(counts.astype(np.float32) / np.float32(math.pi))
    for gid, val in zip(uniq, vals):
        ecr[ids == gid] = val
    vmax = float(ecr.max())
    if vmax > 0:
        ecr /= vmax
    return ecr


def boundary_distance_map(ids: np.ndarray) -> np.ndarray:
    boundary = boundary_mask_from_ids(ids)
    interior = ~boundary
    dist = ndi.distance_transform_edt(interior).astype(np.float32)
    vmax = float(dist.max())
    if vmax > 0:
        dist /= vmax
    return dist


def ids_to_qa_channels(ids: np.ndarray) -> np.ndarray:
    ids = np.asarray(ids, dtype=np.int64)
    boundary = boundary_mask_from_ids(ids).astype(np.float32)
    distance = boundary_distance_map(ids)
    ecr = ecr_map_from_ids(ids)
    return np.stack([boundary, distance, ecr], axis=0).astype(np.float32)


def get_feature_index(feature_name: str) -> int:
    try:
        return int(FEATURE_SPECS[feature_name]["index"])
    except KeyError as exc:
        raise ValueError(f"Unsupported feature_name={feature_name!r}") from exc


def ids_to_feature_channel(ids: np.ndarray, feature_name: str) -> np.ndarray:
    idx = get_feature_index(feature_name)
    return ids_to_qa_channels(ids)[idx:idx + 1].astype(np.float32)


def tensor_ids_to_feature_channel(ids: torch.Tensor, feature_name: str) -> torch.Tensor:
    if ids.ndim == 4:
        ids_np = ids[0, 0].detach().cpu().numpy()
    elif ids.ndim == 3:
        ids_np = ids[0].detach().cpu().numpy()
    else:
        raise ValueError(f"Unsupported id tensor shape {tuple(ids.shape)}")
    arr = ids_to_feature_channel(ids_np, feature_name)
    return torch.from_numpy(arr).unsqueeze(0)


@dataclass
class FeatureFramePair:
    current_ids: torch.Tensor
    future_ids: torch.Tensor
    current_feature: torch.Tensor
    future_feature: torch.Tensor


class SingleFeatureFrameDataset:
    def __init__(
        self,
        h5_paths: list[str],
        n_samples: list[int],
        n_step: int,
        feature_name: str,
        t_limit: int | None = 30,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        # Keep the raw sequences on CPU and only move sampled frames to the
        # target device. This avoids persistent GPU-memory growth during sweeps.
        self.raw = GrainDataset(h5_paths=h5_paths, n_samples=n_samples, device=torch.device("cpu"))
        self.n_step = int(n_step)
        self.feature_name = feature_name
        self.t_limit = t_limit
        self.device = device

    def __len__(self) -> int:
        return len(self.raw)

    def sample_pair(self, seq_idx: int) -> FeatureFramePair:
        cur_ids, nxt_ids = self.raw.sample_frame_pair(seq_idx=seq_idx, n_step=self.n_step, T_limit=self.t_limit)
        cur = tensor_ids_to_feature_channel(cur_ids, self.feature_name).to(self.device)
        nxt = tensor_ids_to_feature_channel(nxt_ids, self.feature_name).to(self.device)
        return FeatureFramePair(cur_ids, nxt_ids, cur, nxt)


def rollout_image_model(model: torch.nn.Module, x_init: torch.Tensor, n_step: int) -> torch.Tensor:
    cur = x_init
    pred = x_init
    for _ in range(n_step):
        pred = model(cur)
        cur = pred
    return pred


def make_run_dir(
    result_dir: str,
    prefix: str,
    seed: int,
    n_step: int,
    total_sequences: int,
    feature_name: str,
) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{prefix}_{feature_name}_step{n_step}_nseq{total_sequences}_seed{seed}_{ts}"
    run_dir = Path(result_dir) / "train" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    return run_dir


def save_training_artifacts(
    out_dir: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    config: dict,
    loss_history: list[float],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.json", "w") as f:
        json.dump(config, f, indent=4)
    with open(out_dir / "loss_history.json", "w") as f:
        json.dump({"loss_history": loss_history}, f, indent=4)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_config": config,
            "loss_history": loss_history,
        },
        out_dir / "checkpoints" / "final.pt",
    )


def plot_loss_curve(loss_history: list[float], out_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(np.arange(1, len(loss_history) + 1), loss_history, linewidth=1.4)
    ax.set_xlabel(LABEL_EPOCH)
    ax.set_ylabel(LABEL_LOSS)
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(out_path, dpi=DPI)
    plt.close(fig)


def single_feature_loss(pred: torch.Tensor, target: torch.Tensor, feature_name: str) -> torch.Tensor:
    loss_kind = FEATURE_SPECS[feature_name]["loss"]
    if loss_kind == "bce":
        return F.binary_cross_entropy(pred, target)
    if loss_kind == "l1":
        return F.l1_loss(pred, target)
    raise ValueError(f"Unsupported loss kind {loss_kind!r}")


def _frame_rgb(frame: np.ndarray, cmap: str) -> np.ndarray:
    fig = plt.figure(figsize=FIGSIZE, dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(frame, interpolation="nearest", cmap=cmap, vmin=0.0, vmax=1.0)
    ax.axis("off")
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    rgba = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)
    plt.close(fig)
    return rgba[..., :3].copy()


def save_single_feature_rollout_visuals(
    pred_feature: np.ndarray,
    gt_ids: np.ndarray,
    feature_name: str,
    out_dir: Path,
    title: str,
) -> dict[str, str]:
    spec = FEATURE_SPECS[feature_name]
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_feature = np.stack(
        [ids_to_feature_channel(gt_ids[t], feature_name)[0] for t in range(1, len(pred_feature) + 1)],
        axis=0,
    ).astype(np.float32)

    fig, ax = plt.subplots(figsize=FIGSIZE)
    t_axis = np.arange(1, len(pred_feature) + 1) * 0.6
    ax.plot(t_axis, pred_feature.mean(axis=(1, 2, 3)), "-o", color="steelblue", markersize=3, label="pred")
    ax.plot(t_axis, gt_feature.mean(axis=(1, 2)), "--", color="tomato", linewidth=1.8, label="gt")
    ax.set_xlabel(LABEL_TIME)
    ax.set_ylabel(f"Mean {spec['label']} (pixels)")
    ax.set_title(title)
    ax.legend(fontsize=FONT_SIZE)
    ax.grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(out_dir / "feature_curve.png", dpi=DPI)
    plt.close(fig)

    cols = min(5, len(pred_feature))
    idxs = np.linspace(0, len(pred_feature) - 1, cols, dtype=int)
    fig, axes = plt.subplots(2, cols, figsize=FIGSIZE)
    if cols == 1:
        axes = np.asarray(axes).reshape(2, 1)
    for ci, pi in enumerate(idxs):
        axes[0, ci].imshow(pred_feature[pi, 0], vmin=0.0, vmax=1.0, interpolation="nearest", cmap=spec["cmap"])
        axes[0, ci].axis("off")
        axes[0, ci].set_title(f"t = {(pi + 1) * 0.6:.1f} s", fontsize=FONT_SIZE)
        axes[1, ci].imshow(gt_feature[pi], vmin=0.0, vmax=1.0, interpolation="nearest", cmap=spec["cmap"])
        axes[1, ci].axis("off")
    axes[0, 0].annotate("Prediction", xy=(0, 0.5), xycoords="axes fraction", xytext=(-8, 0), textcoords="offset points", ha="right", va="center", rotation=90, fontsize=FONT_SIZE)
    axes[1, 0].annotate("Ground Truth", xy=(0, 0.5), xycoords="axes fraction", xytext=(-8, 0), textcoords="offset points", ha="right", va="center", rotation=90, fontsize=FONT_SIZE)
    plt.tight_layout()
    plt.savefig(out_dir / f"{feature_name}_comparison.png", dpi=DPI)
    plt.close(fig)

    gif_frames = []
    for ti in range(len(pred_feature)):
        pred_rgb = _frame_rgb(pred_feature[ti, 0], spec["cmap"])
        gt_rgb = _frame_rgb(gt_feature[ti], spec["cmap"])
        gif_frames.append(np.concatenate([pred_rgb, gt_rgb], axis=1))
    imageio.mimsave(out_dir / f"{feature_name}_rollout.gif", gif_frames, fps=4, loop=0)

    np.save(out_dir / "pred_feature.npy", pred_feature)
    np.save(out_dir / "gt_feature.npy", gt_feature)
    np.save(out_dir / "gt_ids.npy", gt_ids[: len(pred_feature) + 1])
    return {
        "pred_feature_path": str(out_dir / "pred_feature.npy"),
        "gt_feature_path": str(out_dir / "gt_feature.npy"),
        "gt_ids_path": str(out_dir / "gt_ids.npy"),
        "feature_curve_path": str(out_dir / "feature_curve.png"),
        "comparison_path": str(out_dir / f"{feature_name}_comparison.png"),
        "feature_gif_path": str(out_dir / f"{feature_name}_rollout.gif"),
    }
