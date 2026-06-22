#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
baseline/convlstm/test_convlstm.py

Inference script for the Q-PIGEON-aligned ConvLSTM baseline.

Protocol:
    - seed from frame 0 of the selected test sequence
    - apply the one-step ConvLSTM predictor autoregressively
    - compare prediction against the same ground-truth horizon as Q-PIGEON
"""

import json
import sys
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from baseline.convlstm.convlstm_ae import grain_id_to_ecr, load_checkpoint, sequence_to_ecr


def load_ground_truth(h5_path: str, seq_idx: int = -1) -> np.ndarray:
    """Load a full grain-ID sequence from the HDF5 file."""
    with h5py.File(h5_path, "r") as f:
        raw = f["ims_id"]
        shp = raw.shape
        if len(shp) == 5:
            ids = raw[seq_idx, :, 0, :, :]
        elif len(shp) == 4:
            ids = raw[seq_idx, :, :, :]
        else:
            raise ValueError(f"Unsupported ims_id shape: {shp}")
        ids = np.array(ids)

    if not np.issubdtype(ids.dtype, np.integer):
        ids = ids.astype(np.int64)
    return ids


def grain_area_from_id_sequence(frames: np.ndarray) -> np.ndarray:
    """Compute mean grain area = (H*W) / n_unique_grains per frame."""
    T, H, W = frames.shape
    return np.array([(H * W) / max(len(np.unique(frames[t])), 1) for t in range(T)])


def segment_ecr_frame(ecr_frame: np.ndarray) -> tuple[np.ndarray, int]:
    """Segment one ECR frame via watershed."""
    inverted = 1.0 - ecr_frame
    coords = peak_local_max(
        ecr_frame,
        min_distance=5,
        threshold_abs=0.05,
    )
    if len(coords) == 0:
        return np.ones(ecr_frame.shape, dtype=np.int32), 1

    markers = np.zeros(ecr_frame.shape, dtype=np.int32)
    for idx, (r, c) in enumerate(coords, start=1):
        markers[r, c] = idx

    labels = watershed(inverted, markers).astype(np.int32)
    return labels, max(len(np.unique(labels)), 1)


def grain_area_from_ecr_sequence(ecr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute mean grain area from predicted ECR frames using watershed labels."""
    T, H, W = ecr.shape
    areas = np.empty(T, dtype=np.float64)
    label_seq = np.empty((T, H, W), dtype=np.int32)

    for t in range(T):
        labels, n = segment_ecr_frame(ecr[t])
        label_seq[t] = labels
        areas[t] = (H * W) / n

    return areas, label_seq


def run_inference(
    model: "ConvLSTMAE",
    seed_frame: torch.Tensor,
    n_steps: int,
    device: torch.device,
) -> np.ndarray:
    """
    Run the one-step predictor autoregressively from a single seed frame.

    Parameters
    ----------
    seed_frame : (1, H, W) or (1, 1, H, W) ECR tensor for time t=0

    Returns
    -------
    pred_ecr : (n_steps, H, W) float32 numpy array
    """
    if seed_frame.ndim == 3:
        current = seed_frame.unsqueeze(0).unsqueeze(0)
    elif seed_frame.ndim == 4:
        current = seed_frame.unsqueeze(0)
    else:
        raise ValueError(f"Unsupported seed_frame shape: {tuple(seed_frame.shape)}")

    current = current.to(device)
    preds = []

    model.eval()
    with torch.no_grad():
        for _ in range(n_steps):
            pred = model(current, n_out=1)
            preds.append(pred[0, 0, 0].cpu().numpy())
            current = pred

    return np.stack(preds, axis=0).astype(np.float32)


def _save_grain_area_curve(
    pred_areas: np.ndarray,
    gt_areas: np.ndarray,
    out_path: Path,
    title: str = "ConvLSTM-AE",
) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    t_axis = np.arange(len(pred_areas))

    ax.plot(t_axis, pred_areas, "-o", markersize=3, linewidth=1.5, color="steelblue", label="ConvLSTM")
    ax.plot(t_axis, gt_areas, "--", linewidth=2.0, color="tomato", label="Ground truth")
    ax.set_xlabel("Time step")
    ax.set_ylabel("Mean grain area (pixels²)")
    ax.set_title(title)
    ax.legend(fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(out_path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[test_convlstm] Saved grain area curve: {out_path}")


def _save_ecr_comparison(
    pred_ecr: np.ndarray,
    gt_ids: np.ndarray,
    out_path: Path,
    n_cols: int = 5,
) -> None:
    n_pred = pred_ecr.shape[0]
    col_indices = np.linspace(0, n_pred - 1, n_cols, dtype=int)
    fig, axes = plt.subplots(2, n_cols, figsize=(3.2 * n_cols, 7))

    for ci, pi in enumerate(col_indices):
        t = pi + 1
        axes[0, ci].imshow(pred_ecr[pi], interpolation="nearest")
        axes[0, ci].axis("off")
        axes[0, ci].set_title(f"t={t}", fontsize=9)

        axes[1, ci].imshow(grain_id_to_ecr(gt_ids[t]), interpolation="nearest")
        axes[1, ci].axis("off")

    for row, label in enumerate(["Predicted (ECR)", "Ground Truth (ECR)"]):
        axes[row, 0].annotate(
            label,
            xy=(0, 0.5),
            xycoords="axes fraction",
            xytext=(-8, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=9,
            rotation=90,
        )

    fig.suptitle("ConvLSTM — ECR Comparison", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[test_convlstm] Saved ECR comparison: {out_path}")


def _save_id_comparison(
    pred_labels: np.ndarray,
    gt_ids: np.ndarray,
    out_path: Path,
    n_cols: int = 5,
) -> None:
    n_pred = pred_labels.shape[0]
    col_indices = np.linspace(0, n_pred - 1, n_cols, dtype=int)
    fig, axes = plt.subplots(2, n_cols, figsize=(3.2 * n_cols, 7))

    for ci, pi in enumerate(col_indices):
        t = pi + 1
        axes[0, ci].imshow(pred_labels[pi], interpolation="nearest")
        axes[0, ci].axis("off")
        axes[0, ci].set_title(f"t={t}", fontsize=9)

        axes[1, ci].imshow(gt_ids[t], interpolation="nearest")
        axes[1, ci].axis("off")

    for row, label in enumerate(["Predicted (segmented IDs)", "Ground Truth (IDs)"]):
        axes[row, 0].annotate(
            label,
            xy=(0, 0.5),
            xycoords="axes fraction",
            xytext=(-8, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=9,
            rotation=90,
        )

    fig.suptitle("ConvLSTM — Grain ID Comparison", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[test_convlstm] Saved grain ID comparison: {out_path}")


def run_test_convlstm(
    ckpt_path: str,
    h5_path: str,
    seq_idx: int = -1,
    n_steps: int = 100,
    result_dir: str = "./data/result/baseline/convlstm",
    device: torch.device | None = None,
    return_artifacts: bool = False,
):
    """Run inference on the standard test sequence and save diagnostic plots."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[test_convlstm] Device: {device}")

    ckpt_path = Path(ckpt_path)
    model, ckpt = load_checkpoint(str(ckpt_path), device=device)
    train_cfg = ckpt.get("train_config", {})
    train_n_step = int(train_cfg.get("training", {}).get("n_step", 1))
    run_name = train_cfg.get("run_name", ckpt_path.parent.parent.name)

    test_dir = Path(result_dir) / "test" / run_name
    test_dir.mkdir(parents=True, exist_ok=True)

    print(f"[test_convlstm] Loading GT from: {h5_path}  (seq_idx={seq_idx})")
    gt_ids = load_ground_truth(h5_path, seq_idx=seq_idx)
    T_gt, _, _ = gt_ids.shape
    print(f"[test_convlstm] GT shape: {gt_ids.shape}")

    gt_tensor = torch.from_numpy(gt_ids[:, np.newaxis, :, :].astype(np.int64))
    ecr_seq = sequence_to_ecr(gt_tensor)

    max_steps = T_gt - 1
    if n_steps > max_steps:
        print(
            f"[test_convlstm] Warning: n_steps={n_steps} exceeds available GT "
            f"frames after frame 0 (T_gt={T_gt}). Clamping to {max_steps}."
        )
        n_steps = max_steps

    print(f"[test_convlstm] Running autoregressive inference ({n_steps} steps)...")
    pred_ecr = run_inference(
        model=model,
        seed_frame=ecr_seq[0],
        n_steps=n_steps,
        device=device,
    )

    print("[test_convlstm] Computing GT grain areas...")
    gt_areas = grain_area_from_id_sequence(gt_ids)
    gt_compare_areas = gt_areas[:n_steps + 1]

    print(
        f"[test_convlstm] Computing predicted grain areas via watershed ({n_steps} frames, may take a moment)..."
    )
    pred_future_areas, pred_labels = grain_area_from_ecr_sequence(pred_ecr)
    pred_areas = np.concatenate([gt_compare_areas[:1], pred_future_areas], axis=0)

    test_cfg = {
        "ckpt_path": str(ckpt_path),
        "h5_path": h5_path,
        "seq_idx": seq_idx,
        "n_steps": n_steps,
        "seed_length": 1,
        "train_n_step": train_n_step,
        "device": str(device),
        "gt_shape": list(gt_ids.shape),
        "pred_shape": list(pred_ecr.shape),
    }
    with open(test_dir / "config.json", "w") as f:
        json.dump(test_cfg, f, indent=4)

    _save_grain_area_curve(
        pred_areas,
        gt_compare_areas,
        out_path=test_dir / "grain_area_curve.png",
        title=f"ConvLSTM — {run_name}",
    )
    _save_ecr_comparison(
        pred_ecr,
        gt_ids,
        out_path=test_dir / "ecr_comparison.png",
    )
    _save_id_comparison(
        pred_labels,
        gt_ids,
        out_path=test_dir / "id_comparison.png",
    )

    artifacts = {
        "run_name": run_name,
        "t_in": 1,
        "train_n_step": train_n_step,
        "n_steps": n_steps,
        "gt_ids": gt_ids,
        "gt_future_ids": gt_ids[1:n_steps + 1],
        "gt_future_ecr": ecr_seq[1:n_steps + 1].squeeze(1).cpu().numpy(),
        "gt_areas_full": gt_areas,
        "gt_future_areas": gt_compare_areas[1:],
        "pred_ecr": pred_ecr,
        "pred_labels": pred_labels,
        "pred_areas": pred_areas[1:],
    }

    print(f"[test_convlstm] Done. Results in: {test_dir}")
    if return_artifacts:
        return test_dir, artifacts
    return test_dir


if __name__ == "__main__":
    CKPT_PATH = "./data/result/baseline/convlstm/train/convlstm_qpigeon_ns5_budget100_step10_lr1e-04_seed42_20260408_000000/checkpoints/final.pt"
    H5_PATH = "./data/training_data/trainset_PF_512_dt6_All.h5"
    SEQ_IDX = -1
    N_STEPS = 100
    RESULT_DIR = "./data/result/baseline/convlstm"
    CUDA_DEVICE = 0

    device = (
        torch.device(f"cuda:{CUDA_DEVICE}")
        if torch.cuda.is_available() else torch.device("cpu")
    )

    run_test_convlstm(
        ckpt_path=CKPT_PATH,
        h5_path=H5_PATH,
        seq_idx=SEQ_IDX,
        n_steps=N_STEPS,
        result_dir=RESULT_DIR,
        device=device,
    )
