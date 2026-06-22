#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
baseline/fno/test_fno.py

Inference script for FNO baseline under ConvLSTM-aligned evaluation protocol.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from baseline.convlstm.convlstm_ae import sequence_to_ecr
from baseline.convlstm.test_convlstm import (
    grain_area_from_ecr_sequence,
    grain_area_from_id_sequence,
    load_ground_truth,
)
from baseline.fno.fno2d import FNO2dOneStep, load_checkpoint


def run_inference(
    model: FNO2dOneStep,
    seed_frame: torch.Tensor,
    n_steps: int,
    device: torch.device,
) -> np.ndarray:
    """
    Run one-step model autoregressively.

    Parameters
    ----------
    seed_frame : (1, H, W) or (1, 1, H, W) ECR tensor at time t=0
    """
    if seed_frame.ndim == 3:
        current = seed_frame.unsqueeze(0).unsqueeze(0)  # (1,1,1,H,W)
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
            preds.append(pred[0, 0, 0].detach().cpu().numpy())
            current = pred

    return np.stack(preds, axis=0).astype(np.float32)


def _save_grain_area_curve(pred_areas: np.ndarray, gt_areas: np.ndarray, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    t_axis = np.arange(len(pred_areas))
    ax.plot(t_axis, pred_areas, "-o", markersize=3, linewidth=1.5, color="steelblue", label="FNO")
    ax.plot(t_axis, gt_areas, "--", linewidth=2.0, color="tomato", label="Ground truth")
    ax.set_xlabel("Time step")
    ax.set_ylabel("Mean grain area (pixels²)")
    ax.set_title("FNO — Grain Area Curve")
    ax.legend(fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[test_fno] Saved grain area curve: {out_path}")


def _save_ecr_comparison(pred_ecr: np.ndarray, gt_ecr: np.ndarray, out_path: Path, n_cols: int = 5) -> None:
    n_pred = pred_ecr.shape[0]
    col_indices = np.linspace(0, n_pred - 1, n_cols, dtype=int)
    fig, axes = plt.subplots(2, n_cols, figsize=(3.2 * n_cols, 7))

    for ci, pi in enumerate(col_indices):
        t = pi + 1
        axes[0, ci].imshow(pred_ecr[pi], interpolation="nearest")
        axes[0, ci].axis("off")
        axes[0, ci].set_title(f"t={t}", fontsize=9)

        axes[1, ci].imshow(gt_ecr[t], interpolation="nearest")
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

    fig.suptitle("FNO — ECR Comparison", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[test_fno] Saved ECR comparison: {out_path}")


def run_test_fno(
    ckpt_path: str,
    h5_path: str,
    seq_idx: int = -1,
    n_steps: int = 100,
    result_dir: str = "./data/result/baseline/fno",
    device: torch.device | None = None,
    return_artifacts: bool = False,
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[test_fno] Device: {device}")

    ckpt_path = Path(ckpt_path)
    model, ckpt = load_checkpoint(str(ckpt_path), device=device)
    train_cfg = ckpt.get("train_config", {})
    run_name = train_cfg.get("run_name", ckpt_path.parent.parent.name)

    test_dir = Path(result_dir) / "test" / run_name
    test_dir.mkdir(parents=True, exist_ok=True)

    print(f"[test_fno] Loading GT from: {h5_path}  (seq_idx={seq_idx})")
    gt_ids = load_ground_truth(h5_path, seq_idx=seq_idx)
    t_gt, _, _ = gt_ids.shape
    print(f"[test_fno] GT shape: {gt_ids.shape}")

    gt_tensor = torch.from_numpy(gt_ids[:, np.newaxis, :, :].astype(np.int64))
    gt_ecr = sequence_to_ecr(gt_tensor).numpy()[:, 0]  # (T,H,W)

    max_steps = t_gt - 1
    if n_steps > max_steps:
        print(f"[test_fno] Warning: n_steps={n_steps} exceeds GT horizon. Clamping to {max_steps}.")
        n_steps = max_steps

    print(f"[test_fno] Running autoregressive inference ({n_steps} steps)...")
    pred_ecr = run_inference(
        model=model,
        seed_frame=torch.from_numpy(gt_ecr[0:1]),
        n_steps=n_steps,
        device=device,
    )

    gt_cmp = gt_ecr[1:n_steps + 1]
    mse = float(np.mean((pred_ecr - gt_cmp) ** 2))
    mae = float(np.mean(np.abs(pred_ecr - gt_cmp)))

    gt_areas = grain_area_from_id_sequence(gt_ids)
    pred_areas, pred_labels = grain_area_from_ecr_sequence(pred_ecr)
    gt_compare_areas = gt_areas[:n_steps + 1]
    gt_roll = gt_compare_areas[1:]

    area_mse = float(np.mean((pred_areas - gt_roll) ** 2))
    area_mae = float(np.mean(np.abs(pred_areas - gt_roll)))

    metrics = {
        "model": "fno_2d_one_step",
        "ckpt_path": str(ckpt_path),
        "h5_path": h5_path,
        "seq_idx": seq_idx,
        "n_steps": int(n_steps),
        "train_n_step": int(train_cfg.get("training", {}).get("n_step", 1)),
        "pixel_metrics": {"mse_ecr": mse, "mae_ecr": mae},
        "area_metrics": {"mse_area": area_mse, "mae_area": area_mae},
    }

    with open(test_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)
    print(f"[test_fno] Saved metrics: {test_dir / 'metrics.json'}")

    np.save(test_dir / "pred_ecr.npy", pred_ecr)
    np.save(test_dir / "pred_labels.npy", pred_labels)
    np.save(test_dir / "gt_ids.npy", gt_ids[:n_steps + 1])
    print(f"[test_fno] Saved arrays in: {test_dir}")

    _save_grain_area_curve(
        pred_areas=pred_areas,
        gt_areas=gt_roll,
        out_path=test_dir / "grain_area_curve.png",
    )
    _save_ecr_comparison(
        pred_ecr=pred_ecr,
        gt_ecr=gt_ecr[:n_steps + 1],
        out_path=test_dir / "ecr_comparison.png",
        n_cols=5,
    )

    print(
        f"[test_fno] Done. "
        f"MSE(ECR)={mse:.6e} MAE(ECR)={mae:.6e} "
        f"MSE(area)={area_mse:.6e} MAE(area)={area_mae:.6e}"
    )
    if return_artifacts:
        artifacts = {
            "run_name": run_name,
            "t_in": 1,
            "train_n_step": int(train_cfg.get("training", {}).get("n_step", 1)),
            "n_steps": int(n_steps),
            "pred_ecr": pred_ecr,
            "pred_labels": pred_labels,
            "gt_future_ecr": gt_cmp,
            "gt_future_ids": gt_ids[1:n_steps + 1],
            "pred_areas": pred_areas,
            "gt_future_areas": gt_roll,
        }
        return metrics, artifacts
    return metrics


if __name__ == "__main__":
    CKPT_PATH = "./data/result/baseline/fno/train/YOUR_RUN/checkpoints/final.pt"
    H5_PATH = "./data/training_data/trainset_PF_512_dt6_All.h5"
    SEQ_IDX = -1
    N_STEPS = 100
    RESULT_DIR = "./data/result/baseline/fno"
    CUDA_DEVICE = 0

    DEVICE = (
        torch.device(f"cuda:{CUDA_DEVICE}")
        if torch.cuda.is_available() else torch.device("cpu")
    )

    run_test_fno(
        ckpt_path=CKPT_PATH,
        h5_path=H5_PATH,
        seq_idx=SEQ_IDX,
        n_steps=N_STEPS,
        result_dir=RESULT_DIR,
        device=DEVICE,
    )
