from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

from env import GrainDataset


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


def sequential_relabel(ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    uniq, inv = np.unique(ids, return_inverse=True)
    return inv.reshape(ids.shape).astype(np.int32), uniq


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


def radius_map_from_ids(ids: np.ndarray) -> np.ndarray:
    return ecr_map_from_ids(ids)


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


def tensor_ids_to_qa_channels(ids: torch.Tensor) -> torch.Tensor:
    if ids.ndim == 4:
        ids_np = ids[0, 0].detach().cpu().numpy()
    elif ids.ndim == 3:
        ids_np = ids[0].detach().cpu().numpy()
    else:
        raise ValueError(f"Unsupported id tensor shape {tuple(ids.shape)}")
    arr = ids_to_qa_channels(ids_np)
    return torch.from_numpy(arr).unsqueeze(0)


def channels_to_segmented_ids(channels: np.ndarray) -> np.ndarray:
    boundary = np.clip(channels[0], 0.0, 1.0)
    distance = np.clip(channels[1], 0.0, 1.0)

    mask = boundary < 0.5
    if mask.sum() == 0:
        return np.ones(boundary.shape, dtype=np.int32)

    seed_map = ndi.gaussian_filter(distance, sigma=1.0)
    coords = peak_local_max(
        seed_map,
        labels=mask.astype(np.uint8),
        min_distance=4,
        threshold_abs=max(0.08, float(seed_map.mean())),
        exclude_border=False,
    )

    markers = np.zeros(boundary.shape, dtype=np.int32)
    if len(coords) == 0:
        # Fallback: use connected components of the non-boundary region.
        labels, n = ndi.label(mask)
        if n == 0:
            return np.ones(boundary.shape, dtype=np.int32)
        return labels.astype(np.int32)

    for idx, (r, c) in enumerate(coords, start=1):
        markers[r, c] = idx

    labels = watershed(1.0 - distance, markers=markers, mask=mask)
    if labels.max() == 0:
        labels, _ = ndi.label(mask)
    return labels.astype(np.int32)


def grain_area_from_id_sequence(frames: np.ndarray) -> np.ndarray:
    t, h, w = frames.shape
    return np.array([(h * w) / max(len(np.unique(frames[i])), 1) for i in range(t)], dtype=np.float64)


def grain_area_from_channels_sequence(channels_seq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    labels = []
    areas = []
    for frame in channels_seq:
        seg = channels_to_segmented_ids(frame)
        labels.append(seg)
        areas.append((seg.shape[0] * seg.shape[1]) / max(len(np.unique(seg)), 1))
    return np.asarray(areas, dtype=np.float64), np.asarray(labels, dtype=np.int32)


@dataclass
class QAFramePair:
    current_ids: torch.Tensor
    future_ids: torch.Tensor
    current_channels: torch.Tensor
    future_channels: torch.Tensor


class QAFrameDataset:
    def __init__(
        self,
        h5_paths: list[str],
        n_samples: list[int],
        n_step: int,
        t_limit: int | None = 30,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        self.raw = GrainDataset(h5_paths=h5_paths, n_samples=n_samples, device=device)
        self.n_step = int(n_step)
        self.t_limit = t_limit
        self.device = device

    def __len__(self) -> int:
        return len(self.raw)

    def sample_pair(self, seq_idx: int) -> QAFramePair:
        cur_ids, nxt_ids = self.raw.sample_frame_pair(seq_idx=seq_idx, n_step=self.n_step, T_limit=self.t_limit)
        cur_ch = tensor_ids_to_qa_channels(cur_ids).to(self.device)
        nxt_ch = tensor_ids_to_qa_channels(nxt_ids).to(self.device)
        return QAFramePair(cur_ids, nxt_ids, cur_ch, nxt_ch)


def rollout_image_model(model: torch.nn.Module, x_init: torch.Tensor, n_step: int) -> torch.Tensor:
    cur = x_init
    pred = x_init
    for _ in range(n_step):
        pred = model(cur)
        cur = pred
    return pred


def tensor_from_channels(channels: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(channels.astype(np.float32)).unsqueeze(0).to(device)


def canonicalize_pred_channels_for_next_step(pred: torch.Tensor) -> torch.Tensor:
    seg = channels_to_segmented_ids(pred[0].detach().cpu().numpy())
    canonical = ids_to_qa_channels(seg)
    return torch.from_numpy(canonical).unsqueeze(0).to(pred.device)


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


def load_checkpoint(
    ckpt_path: str | Path,
    model_ctor,
    device: torch.device,
) -> tuple[torch.nn.Module, dict]:
    ckpt = torch.load(str(ckpt_path), map_location=device)
    model = model_ctor(ckpt["train_config"]["model"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def make_run_dir(result_dir: str, prefix: str, seed: int, n_step: int, total_sequences: int) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{prefix}_qa_step{n_step}_nseq{total_sequences}_seed{seed}_{ts}"
    run_dir = Path(result_dir) / "train" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    return run_dir


def plot_loss_curve(loss_history: list[float], out_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(np.arange(1, len(loss_history) + 1), loss_history, linewidth=1.4)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_rollout_visuals(
    pred_channels: np.ndarray,
    gt_ids: np.ndarray,
    out_dir: Path,
    title: str,
) -> dict[str, str]:
    pred_areas, pred_labels = grain_area_from_channels_sequence(pred_channels)
    gt_areas = grain_area_from_id_sequence(gt_ids)[1:len(pred_areas) + 1]
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 4))
    t_axis = np.arange(1, len(pred_areas) + 1)
    ax.plot(t_axis, pred_areas, "-o", color="steelblue", markersize=3, label="pred")
    ax.plot(t_axis, gt_areas, "--", color="tomato", linewidth=1.8, label="gt")
    ax.set_xlabel("Time step")
    ax.set_ylabel("Mean grain area")
    ax.set_title(title)
    ax.legend(fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(out_dir / "grain_area_curve.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    cols = min(5, len(pred_channels))
    idxs = np.linspace(0, len(pred_channels) - 1, cols, dtype=int)
    channel_specs = [
        ("boundary", 0, "magma"),
        ("distance", 1, "viridis"),
        ("ecr", 2, "plasma"),
    ]
    for channel_name, channel_idx, cmap in channel_specs:
        fig, axes = plt.subplots(2, cols, figsize=(3.2 * cols, 6.4))
        if cols == 1:
            axes = np.asarray(axes).reshape(2, 1)
        for ci, pi in enumerate(idxs):
            axes[0, ci].imshow(pred_channels[pi, channel_idx], vmin=0.0, vmax=1.0, interpolation="nearest", cmap=cmap)
            axes[0, ci].axis("off")
            axes[0, ci].set_title(f"t={pi + 1}", fontsize=9)
            axes[1, ci].imshow(ids_to_qa_channels(gt_ids[pi + 1])[channel_idx], vmin=0.0, vmax=1.0, interpolation="nearest", cmap=cmap)
            axes[1, ci].axis("off")
        axes[0, 0].annotate(f"Pred {channel_name}", xy=(0, 0.5), xycoords="axes fraction", xytext=(-8, 0), textcoords="offset points", ha="right", va="center", rotation=90, fontsize=9)
        axes[1, 0].annotate(f"GT {channel_name}", xy=(0, 0.5), xycoords="axes fraction", xytext=(-8, 0), textcoords="offset points", ha="right", va="center", rotation=90, fontsize=9)
        plt.tight_layout()
        plt.savefig(out_dir / f"{channel_name}_comparison.png", dpi=220, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(2, cols, figsize=(3.2 * cols, 6.4))
    if cols == 1:
        axes = np.asarray(axes).reshape(2, 1)
    for ci, pi in enumerate(idxs):
        axes[0, ci].imshow(pred_labels[pi], interpolation="nearest", cmap="nipy_spectral")
        axes[0, ci].axis("off")
        axes[0, ci].set_title(f"t={pi + 1}", fontsize=9)
        axes[1, ci].imshow(gt_ids[pi + 1], interpolation="nearest", cmap="nipy_spectral")
        axes[1, ci].axis("off")
    axes[0, 0].annotate("Pred seg", xy=(0, 0.5), xycoords="axes fraction", xytext=(-8, 0), textcoords="offset points", ha="right", va="center", rotation=90, fontsize=9)
    axes[1, 0].annotate("GT IDs", xy=(0, 0.5), xycoords="axes fraction", xytext=(-8, 0), textcoords="offset points", ha="right", va="center", rotation=90, fontsize=9)
    plt.tight_layout()
    plt.savefig(out_dir / "reconstructed_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    np.save(out_dir / "pred_channels.npy", pred_channels)
    np.save(out_dir / "pred_labels.npy", pred_labels)
    np.save(out_dir / "gt_ids.npy", gt_ids[: len(pred_channels) + 1])
    from baseline.sweep_utils import create_rollout_animations

    anim_paths = create_rollout_animations(
        pred_channels=pred_channels,
        pred_labels=pred_labels,
        gt_ids=gt_ids[: len(pred_channels) + 1],
        out_dir=out_dir,
        title=title,
    )
    return {
        "pred_channels_path": str(out_dir / "pred_channels.npy"),
        "pred_labels_path": str(out_dir / "pred_labels.npy"),
        "gt_ids_path": str(out_dir / "gt_ids.npy"),
        "grain_area_curve_path": str(out_dir / "grain_area_curve.png"),
        "boundary_comparison_path": str(out_dir / "boundary_comparison.png"),
        "distance_comparison_path": str(out_dir / "distance_comparison.png"),
        "ecr_comparison_path": str(out_dir / "ecr_comparison.png"),
        "reconstructed_comparison_path": str(out_dir / "reconstructed_comparison.png"),
        **anim_paths,
    }


def l1_plus_bce_loss(pred: torch.Tensor, target: torch.Tensor, boundary_weight: float = 2.0) -> torch.Tensor:
    boundary_loss = F.binary_cross_entropy(pred[:, :1], target[:, :1])
    reg_loss = F.l1_loss(pred[:, 1:], target[:, 1:])
    return boundary_weight * boundary_loss + reg_loss
