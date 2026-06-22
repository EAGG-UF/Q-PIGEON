#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
baseline/unet/test_unet.py

Test / inference script for the U-Net baseline.

Mirrors baseline/convlstm/test_convlstm.py so results are directly comparable:
  - Ground-truth sequence: seq_idx=-1 by default
  - Seed: the very first ECR frame
  - Inference: one-frame-at-a-time autoregressive rollout
  - Outputs:
      grain_area_curve.png
      ecr_comparison.png
      id_comparison.png
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Ensure project root is importable
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent          # baseline/unet/
_ROOT = _HERE.parent.parent                      # project root
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from baseline.unet.unet import load_checkpoint, sequence_to_ecr, grain_id_to_ecr
from baseline.convlstm.test_convlstm import (
    load_ground_truth,
    grain_area_from_id_sequence,
    grain_area_from_ecr_sequence,
)


def run_inference(
    model: nn.Module,
    seed_ecr: torch.Tensor,
    n_steps: int,
    device: torch.device,
) -> np.ndarray:
    """
    Roll the one-step U-Net forward autoregressively for n_steps steps.

    Parameters
    ----------
    model    : loaded UNet in eval mode
    seed_ecr : (T, 1, H, W) float32 ECR tensor; only the first frame is used
    n_steps  : number of future frames to predict
    device   : inference device

    Returns
    -------
    pred_ecr : (n_steps, H, W) float32 numpy array
    """
    if n_steps < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}.")

    current = seed_ecr[:1].to(device)  # (1, 1, H, W)
    all_preds = []

    model.eval()
    with torch.no_grad():
        for _ in range(n_steps):
            current = model(current)
            all_preds.append(current.squeeze(0).squeeze(0).cpu().numpy())

    return np.stack(all_preds, axis=0)


def _save_grain_area_curve(
    pred_areas: np.ndarray,
    gt_areas: np.ndarray,
    t_in: int,
    out_path: Path,
    title: str = "U-Net",
) -> None:
    """Save grain area growth curve."""
    fig, ax = plt.subplots(figsize=(7, 4))

    t_pred = np.arange(t_in, t_in + len(pred_areas))
    t_gt   = np.arange(t_in, t_in + len(gt_areas))

    ax.plot(
        t_pred, pred_areas,
        "-o", markersize=3, linewidth=1.5,
        color="steelblue", label="U-Net (predicted)",
    )
    ax.plot(
        t_gt, gt_areas,
        "--", linewidth=2.0,
        color="tomato", label="Ground truth",
    )

    ax.set_xlabel("Time step")
    ax.set_ylabel("Mean grain area (pixels^2)")
    ax.set_title(title)
    ax.legend(fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(out_path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[test_unet] Saved grain area curve: {out_path}")


def _save_ecr_comparison(
    pred_ecr: np.ndarray,
    gt_ids: np.ndarray,
    t_in: int,
    out_path: Path,
    n_cols: int = 5,
) -> None:
    """Save ECR comparison grid."""
    n_pred      = pred_ecr.shape[0]
    T_gt        = gt_ids.shape[0]
    col_indices = np.linspace(0, n_pred - 1, n_cols, dtype=int)

    fig, axes = plt.subplots(2, n_cols, figsize=(3.2 * n_cols, 7))

    for ci, pi in enumerate(col_indices):
        gt_t = t_in + pi

        axes[0, ci].imshow(pred_ecr[pi], interpolation="nearest", vmin=0.0, vmax=1.0)
        axes[0, ci].axis("off")
        axes[0, ci].set_title(f"t={gt_t}", fontsize=9)

        ax_gt = axes[1, ci]
        if gt_t < T_gt:
            ax_gt.imshow(grain_id_to_ecr(gt_ids[gt_t]), interpolation="nearest", vmin=0.0, vmax=1.0)
        else:
            ax_gt.set_facecolor("#dddddd")
            ax_gt.text(0.5, 0.5, "N/A", ha="center", va="center",
                       transform=ax_gt.transAxes, fontsize=9)
        ax_gt.axis("off")

    for row, label in enumerate(["Predicted (ECR)", "Ground Truth (ECR)"]):
        axes[row, 0].annotate(
            label, xy=(0, 0.5), xycoords="axes fraction",
            xytext=(-8, 0), textcoords="offset points",
            ha="right", va="center", fontsize=9, rotation=90,
        )

    fig.suptitle("U-Net — ECR Comparison", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[test_unet] Saved ECR comparison: {out_path}")


def _save_id_comparison(
    pred_labels: np.ndarray,
    gt_ids: np.ndarray,
    t_in: int,
    out_path: Path,
    n_cols: int = 5,
) -> None:
    """Save grain ID comparison grid."""
    n_pred      = pred_labels.shape[0]
    T_gt        = gt_ids.shape[0]
    col_indices = np.linspace(0, n_pred - 1, n_cols, dtype=int)

    fig, axes = plt.subplots(2, n_cols, figsize=(3.2 * n_cols, 7))

    for ci, pi in enumerate(col_indices):
        gt_t = t_in + pi

        axes[0, ci].imshow(pred_labels[pi], interpolation="nearest")
        axes[0, ci].axis("off")
        axes[0, ci].set_title(f"t={gt_t}", fontsize=9)

        ax_gt = axes[1, ci]
        if gt_t < T_gt:
            ax_gt.imshow(gt_ids[gt_t], interpolation="nearest")
        else:
            ax_gt.set_facecolor("#dddddd")
            ax_gt.text(0.5, 0.5, "N/A", ha="center", va="center",
                       transform=ax_gt.transAxes, fontsize=9)
        ax_gt.axis("off")

    for row, label in enumerate(["Predicted (segmented IDs)", "Ground Truth (IDs)"]):
        axes[row, 0].annotate(
            label, xy=(0, 0.5), xycoords="axes fraction",
            xytext=(-8, 0), textcoords="offset points",
            ha="right", va="center", fontsize=9, rotation=90,
        )

    fig.suptitle("U-Net — Grain ID Comparison", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[test_unet] Saved grain ID comparison: {out_path}")


def run_test_unet(
    ckpt_path: str,
    h5_path: str,
    seq_idx: int = -1,
    n_steps: int = 100,
    result_dir: str = "./data/result/baseline/unet",
    device: torch.device | None = None,
    return_artifacts: bool = False,
):
    """
    Run inference on the standard test sequence and save diagnostic plots.

    Returns
    -------
    test_dir : Path to the output directory for this test run
               If return_artifacts=True, returns (test_dir, artifacts_dict).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[test_unet] Device: {device}")

    ckpt_path = Path(ckpt_path)

    model, ckpt = load_checkpoint(str(ckpt_path), device=device)
    train_cfg = ckpt.get("train_config", {})
    train_n_step = train_cfg.get("n_step", 1)
    run_name = train_cfg.get("run_name", ckpt_path.parent.parent.name)
    t_in = 1

    print(f"[test_unet] train_n_step={train_n_step}  n_steps={n_steps}")

    test_dir = Path(result_dir) / "test" / run_name
    test_dir.mkdir(parents=True, exist_ok=True)

    print(f"[test_unet] Loading GT from: {h5_path}  (seq_idx={seq_idx})")
    gt_ids = load_ground_truth(h5_path, seq_idx=seq_idx)
    T_gt, _, _ = gt_ids.shape
    print(f"[test_unet] GT shape: {gt_ids.shape}")

    gt_tensor = torch.from_numpy(gt_ids[:, np.newaxis, :, :].astype(np.int64))
    ecr_seq = sequence_to_ecr(gt_tensor)

    max_steps = T_gt - t_in
    if n_steps > max_steps:
        print(
            f"[test_unet] Warning: n_steps={n_steps} exceeds available GT "
            f"frames after seed (T_gt={T_gt}, t_in={t_in}). "
            f"Clamping to {max_steps}."
        )
        n_steps = max_steps

    print(f"[test_unet] Running autoregressive inference ({n_steps} steps)...")
    pred_ecr = run_inference(
        model=model,
        seed_ecr=ecr_seq,
        n_steps=n_steps,
        device=device,
    )

    print("[test_unet] Computing GT grain areas...")
    gt_areas = grain_area_from_id_sequence(gt_ids)
    gt_future_areas = gt_areas[t_in:t_in + n_steps]

    print(f"[test_unet] Computing predicted grain areas via watershed ({n_steps} frames, may take a moment)...")
    pred_areas, pred_labels = grain_area_from_ecr_sequence(pred_ecr)

    test_cfg = {
        "ckpt_path": str(ckpt_path),
        "h5_path": h5_path,
        "seq_idx": seq_idx,
        "n_steps": n_steps,
        "seed_length": t_in,
        "train_n_step": train_n_step,
        "device": str(device),
        "gt_shape": list(gt_ids.shape),
        "pred_shape": list(pred_ecr.shape),
    }
    with open(test_dir / "config.json", "w") as f:
        json.dump(test_cfg, f, indent=4)

    _save_grain_area_curve(
        pred_areas, gt_future_areas, t_in=t_in,
        out_path=test_dir / "grain_area_curve.png",
        title=f"U-Net — {run_name}",
    )
    _save_ecr_comparison(
        pred_ecr, gt_ids, t_in=t_in,
        out_path=test_dir / "ecr_comparison.png",
    )
    _save_id_comparison(
        pred_labels, gt_ids, t_in=t_in,
        out_path=test_dir / "id_comparison.png",
    )

    artifacts = {
        "run_name": run_name,
        "t_in": t_in,
        "train_n_step": train_n_step,
        "n_steps": n_steps,
        "gt_ids": gt_ids,
        "gt_future_ids": gt_ids[t_in:t_in + n_steps],
        "gt_future_ecr": ecr_seq[t_in:t_in + n_steps].squeeze(1).cpu().numpy(),
        "gt_areas_full": gt_areas,
        "gt_future_areas": gt_future_areas,
        "pred_ecr": pred_ecr,
        "pred_labels": pred_labels,
        "pred_areas": pred_areas,
    }

    print(f"[test_unet] Done. Results in: {test_dir}")
    if return_artifacts:
        return test_dir, artifacts
    return test_dir


if __name__ == "__main__":

    # -----------------------------------------------------------------------
    # Configuration — edit here
    # -----------------------------------------------------------------------
    CKPT_PATH   = "./data/result/baseline/unet/train/unet_ns5_step1_lr0.0005_seed42_20260406_000000/checkpoints/final.pt"
    H5_PATH     = "./data/training_data/trainset_PF_512_dt6_All.h5"
    SEQ_IDX     = -1
    N_STEPS     = 100
    RESULT_DIR  = "./data/result/baseline/unet"
    CUDA_DEVICE = 0
    # -----------------------------------------------------------------------

    device = (
        torch.device(f"cuda:{CUDA_DEVICE}")
        if torch.cuda.is_available() else torch.device("cpu")
    )

    run_test_unet(
        ckpt_path   = CKPT_PATH,
        h5_path     = H5_PATH,
        seq_idx     = SEQ_IDX,
        n_steps     = N_STEPS,
        result_dir  = RESULT_DIR,
        device      = device,
    )
