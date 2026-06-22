#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
baseline/rnn/test_rnn.py

Test / inference script for the latent RNN baseline.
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

from baseline.rnn.rnn import (
    FramePCAReducer,
    load_checkpoint,
    rollout_future_latents,
)
from baseline.convlstm.test_convlstm import (
    load_ground_truth,
    grain_area_from_id_sequence,
    grain_area_from_ecr_sequence,
    grain_id_to_ecr,
    sequence_to_ecr,
)


def _save_grain_area_curve(
    pred_areas: np.ndarray,
    gt_areas: np.ndarray,
    t_in: int,
    out_path: Path,
    title: str = "Latent RNN",
) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    t_pred = np.arange(t_in, t_in + len(pred_areas))
    t_gt = np.arange(t_in, t_in + len(gt_areas))

    ax.plot(
        t_pred, pred_areas,
        "-o", markersize=3, linewidth=1.5,
        color="steelblue", label="RNN (predicted)",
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
    print(f"[test_rnn] Saved grain area curve: {out_path}")


def _save_ecr_comparison(
    pred_ecr: np.ndarray,
    gt_ids: np.ndarray,
    t_in: int,
    out_path: Path,
    n_cols: int = 5,
) -> None:
    n_pred = pred_ecr.shape[0]
    T_gt = gt_ids.shape[0]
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

    fig.suptitle("Latent RNN — ECR Comparison", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[test_rnn] Saved ECR comparison: {out_path}")


def _save_id_comparison(
    pred_labels: np.ndarray,
    gt_ids: np.ndarray,
    t_in: int,
    out_path: Path,
    n_cols: int = 5,
) -> None:
    n_pred = pred_labels.shape[0]
    T_gt = gt_ids.shape[0]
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

    fig.suptitle("Latent RNN — Grain ID Comparison", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[test_rnn] Saved grain ID comparison: {out_path}")


def run_test_rnn(
    ckpt_path: str,
    h5_path: str,
    seq_idx: int = -1,
    n_steps: int = 100,
    result_dir: str = "./data/result/baseline/rnn",
    device: torch.device | None = None,
    return_artifacts: bool = False,
):
    """
    Run autoregressive test rollout on the standard held-out sequence.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[test_rnn] Device: {device}")

    ckpt_path = Path(ckpt_path)
    model, ckpt = load_checkpoint(str(ckpt_path), device=device)
    train_cfg = ckpt.get("train_config", {})
    pca_state = ckpt.get("pca_state")
    if pca_state is None:
        raise ValueError("Checkpoint does not contain PCA state.")
    reducer = FramePCAReducer.from_state_dict(pca_state)

    n_hist = int(train_cfg.get("n_hist", 4))
    train_n_step = int(train_cfg.get("n_step", 1))
    run_name = train_cfg.get("run_name", ckpt_path.parent.parent.name)
    t_in = n_hist

    test_dir = Path(result_dir) / "test" / run_name
    test_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[test_rnn] n_hist={n_hist}  train_n_step={train_n_step}  "
        f"n_steps={n_steps}"
    )

    gt_ids = load_ground_truth(h5_path, seq_idx=seq_idx)
    T_gt, _, _ = gt_ids.shape
    gt_tensor = torch.from_numpy(gt_ids[:, np.newaxis, :, :].astype(np.int64))
    ecr_seq = sequence_to_ecr(gt_tensor)

    max_steps = T_gt - t_in
    if n_steps > max_steps:
        print(
            f"[test_rnn] Warning: n_steps={n_steps} exceeds available GT "
            f"frames after seed (T_gt={T_gt}, t_in={t_in}). "
            f"Clamping to {max_steps}."
        )
        n_steps = max_steps

    latent_seq = reducer.transform_frames(ecr_seq.numpy())
    seed_hist = torch.from_numpy(latent_seq[:n_hist]).unsqueeze(0).to(device)

    model.eval()
    print(f"[test_rnn] Running autoregressive inference ({n_steps} steps)...")
    pred_latents = rollout_future_latents(
        model=model,
        seed_hist=seed_hist,
        n_steps=n_steps,
    )
    pred_ecr = reducer.inverse_transform(pred_latents)

    print(f"[test_rnn] Segmenting predicted ECR sequence ({n_steps} frames)...")
    pred_areas, pred_labels = grain_area_from_ecr_sequence(pred_ecr)
    gt_areas = grain_area_from_id_sequence(gt_ids)
    gt_future_areas = gt_areas[t_in:t_in + n_steps]

    _save_grain_area_curve(
        pred_areas=pred_areas,
        gt_areas=gt_future_areas,
        t_in=t_in,
        out_path=test_dir / "grain_area_curve.png",
        title="Latent RNN",
    )
    _save_ecr_comparison(
        pred_ecr=pred_ecr,
        gt_ids=gt_ids,
        t_in=t_in,
        out_path=test_dir / "ecr_comparison.png",
    )
    _save_id_comparison(
        pred_labels=pred_labels,
        gt_ids=gt_ids,
        t_in=t_in,
        out_path=test_dir / "id_comparison.png",
    )

    config = {
        "ckpt_path": str(ckpt_path),
        "h5_path": h5_path,
        "seq_idx": seq_idx,
        "n_hist": n_hist,
        "train_n_step": train_n_step,
        "t_in": t_in,
        "n_steps": n_steps,
        "run_name": run_name,
        "device": str(device),
    }
    (test_dir / "config.json").write_text(json.dumps(config, indent=4))

    if return_artifacts:
        artifacts = {
            "run_name": run_name,
            "t_in": t_in,
            "train_n_step": train_n_step,
            "n_steps": n_steps,
            "pred_ecr": pred_ecr,
            "pred_labels": pred_labels,
            "pred_areas": pred_areas,
            "gt_future_areas": gt_future_areas,
            "gt_future_ids": gt_ids[t_in:t_in + n_steps],
            "gt_future_ecr": ecr_seq[t_in:t_in + n_steps].squeeze(1).cpu().numpy(),
        }
        return test_dir, artifacts

    return test_dir


if __name__ == "__main__":

    # -----------------------------------------------------------------------
    # Configuration — edit here
    # -----------------------------------------------------------------------
    CKPT_PATH   = "./data/result/baseline/rnn/train/rnn_gru_ns5_hist4_step1_ld32_hd80_lr1e-03_seed42_20260406_000000/checkpoints/final.pt"
    H5_PATH     = "./data/training_data/trainset_PF_512_dt6_All.h5"
    SEQ_IDX     = -1
    N_STEPS     = 100
    RESULT_DIR  = "./data/result/baseline/rnn"
    CUDA_DEVICE = 0
    # -----------------------------------------------------------------------

    device = (
        torch.device(f"cuda:{CUDA_DEVICE}")
        if torch.cuda.is_available() else torch.device("cpu")
    )

    run_test_rnn(
        ckpt_path=CKPT_PATH,
        h5_path=H5_PATH,
        seq_idx=SEQ_IDX,
        n_steps=N_STEPS,
        result_dir=RESULT_DIR,
        device=device,
    )
