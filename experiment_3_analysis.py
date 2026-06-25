#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
experiment_3_analysis.py — test the 256-trained experiment_3 model on
128x128, 256x256, and 512x512 phase-field sequences.

The model checkpoint comes from experiment_3:

    data/result/experiment_3/train/.../checkpoints/final.pt

For each resolution, this script runs a 100-step rollout from seq_idx=-1,
caches predicted/ground-truth frames and grain-area curves, then creates one
summary figure:

    rows    : 128, 256, 512 cases
    columns : selected rollout times plus one grain-area curve column
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))

from agent import QAgent
from env import GrainEnv
from network import load_checkpoint
from plot_style import (
    DPI,
    FIGSIZE,
    FONT_SIZE,
    LABEL_MEAN_GRAIN_AREA,
    LABEL_TIME,
    apply_matplotlib_style,
)


apply_matplotlib_style(plt)


FINAL_FIG_DPI = DPI
FINAL_FIGSIZE = FIGSIZE
FIG_FONT_SIZE = FONT_SIZE
FIG_TICK_FONT_SIZE = FONT_SIZE
FIG_LEGEND_FONT_SIZE = FONT_SIZE
FIG_XLABEL = LABEL_TIME
FIG_TICK_PAD = 1
FIG_LEGEND_KWARGS = {
    "fontsize": FIG_LEGEND_FONT_SIZE,
    "frameon": False,
}
QPIGEON_COLOR = "#d55e00"
GT_COLOR = "#111111"


EXPERIMENT_DIR = Path("./data/result/experiment_3")
TRAIN_DIR = EXPERIMENT_DIR / "train"
DEFAULT_OUT_DIR = Path("./data/result/experiment_3_analysis/resolution_sweep")
DISPLAY_STEPS = [0, 20, 40, 60, 80, 100]
DT_PER_STEP = 0.6

TARGET_SIGNATURE = {
    "n_samples": (5,),
    "n_step": 5,
    "batch_size": 5000,
    "mlp_nlinear": 2,
    "lr": round(5e-5, 12),
    "seed": 10,
    "total_budget": 100,
}


@dataclass(frozen=True)
class ResolutionCase:
    label: str
    size: int
    h5_path: str

    @property
    def cache_name(self) -> str:
        return f"{self.size}x{self.size}"


CASES = [
    ResolutionCase("128 x 128", 128, "./data/training_data/trainset_PF_128_dt6_All.h5"),
    ResolutionCase("256 x 256", 256, "./data/training_data/trainset_PF_256_dt6_All.h5"),
    ResolutionCase("512 x 512", 512, "./data/training_data/trainset_PF_512_dt6_All.h5"),
]


def time_label(step: int) -> str:
    return f"{step * DT_PER_STEP:.1f} s"


def style_final_axis(ax: plt.Axes, *, show_grid: bool = False) -> None:
    ax.tick_params(axis="both", labelsize=FIG_TICK_FONT_SIZE, pad=FIG_TICK_PAD)
    if show_grid:
        ax.grid(True, linestyle="--", alpha=0.3)
    else:
        ax.grid(False)


def save_final_figure(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=FINAL_FIG_DPI, facecolor="white", pad_inches=0.02)


def _run_signature(config: dict) -> dict:
    return {
        "n_samples": tuple(config["data"]["n_samples"]),
        "n_step": int(config["training"]["n_step"]),
        "batch_size": int(config["training"]["batch_size"]),
        "mlp_nlinear": int(config["network"]["mlp_nlinear"]),
        "lr": round(float(config["training"]["learning_rate"]), 12),
        "seed": int(config["compute"]["seed"]),
        "total_budget": int(config["training"]["total_budget"]),
    }


def find_experiment_3_checkpoint(train_dir: Path = TRAIN_DIR) -> Path:
    if not train_dir.exists():
        raise FileNotFoundError(f"experiment_3 train directory not found: {train_dir}")

    matches: list[Path] = []
    for run_dir in sorted(train_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        config_path = run_dir / "config.json"
        loss_path = run_dir / "loss_history.json"
        ckpt_path = run_dir / "checkpoints" / "final.pt"
        if not (config_path.exists() and loss_path.exists() and ckpt_path.exists()):
            continue
        try:
            with open(config_path) as f:
                config = json.load(f)
            if _run_signature(config) == TARGET_SIGNATURE:
                matches.append(run_dir)
        except (KeyError, json.JSONDecodeError, TypeError, ValueError):
            continue

    if not matches:
        raise FileNotFoundError(
            "No completed experiment_3 pilot checkpoint found under "
            f"{train_dir}. Expected ns=5, n_step=5, seed=10."
        )

    run_dir = max(matches, key=lambda path: path.stat().st_mtime)
    return run_dir / "checkpoints" / "final.pt"


def load_ground_truth(h5_path: str, seq_idx: int) -> np.ndarray:
    with h5py.File(h5_path, "r") as f:
        raw = f["ims_id"]
        if len(raw.shape) == 5:
            ids = raw[seq_idx, :, 0, :, :]
        elif len(raw.shape) == 4:
            ids = raw[seq_idx, :, :, :]
        else:
            raise ValueError(f"Unsupported ims_id shape: {raw.shape}")
        ids = np.asarray(ids)
    if not np.issubdtype(ids.dtype, np.integer):
        ids = ids.astype(np.int64)
    return ids


def average_grain_area(frames: np.ndarray) -> np.ndarray:
    if frames.ndim != 3:
        raise ValueError(f"Expected frames with shape (T,H,W), got {frames.shape}")
    _, height, width = frames.shape
    total_pixels = float(height * width)
    return np.asarray(
        [total_pixels / max(len(np.unique(frame)), 1) for frame in frames],
        dtype=np.float64,
    )


def boundary_mask_from_ids(ids2d: np.ndarray) -> np.ndarray:
    ids2d = np.asarray(ids2d)
    boundary = np.zeros(ids2d.shape, dtype=bool)
    boundary[:-1, :] |= ids2d[:-1, :] != ids2d[1:, :]
    boundary[1:, :] |= ids2d[1:, :] != ids2d[:-1, :]
    boundary[:, :-1] |= ids2d[:, :-1] != ids2d[:, 1:]
    boundary[:, 1:] |= ids2d[:, 1:] != ids2d[:, :-1]
    return boundary.astype(np.float32)


def cache_complete(cache_dir: Path) -> bool:
    return all(
        (cache_dir / name).exists()
        for name in ["pred_frames.npy", "gt_frames.npy", "pred_areas.npy", "gt_areas.npy", "config.json"]
    )


def load_case_cache(cache_dir: Path) -> dict:
    return {
        "pred_frames": np.load(cache_dir / "pred_frames.npy"),
        "gt_frames": np.load(cache_dir / "gt_frames.npy"),
        "pred_areas": np.load(cache_dir / "pred_areas.npy"),
        "gt_areas": np.load(cache_dir / "gt_areas.npy"),
    }


def save_case_cache(cache_dir: Path, payload: dict, config: dict) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(cache_dir / "pred_frames.npy", payload["pred_frames"])
    np.save(cache_dir / "gt_frames.npy", payload["gt_frames"])
    np.save(cache_dir / "pred_areas.npy", payload["pred_areas"])
    np.save(cache_dir / "gt_areas.npy", payload["gt_areas"])
    with open(cache_dir / "config.json", "w") as f:
        json.dump(config, f, indent=4)


def build_agent(ckpt_path: Path, device: torch.device) -> QAgent:
    net, meta = load_checkpoint(ckpt_path, device=device)
    cfg = meta["config"]
    env = GrainEnv(
        obs_dim=cfg["obs_dim"],
        act_dim=cfg["act_dim"],
        pad_mode="circular",
        pad_value=-1,
        device=device,
    )
    optimizer = torch.optim.Adam(net.parameters())
    return QAgent(network=net, env=env, optimizer=optimizer, device=device)


def run_case(
    case: ResolutionCase,
    agent: QAgent,
    ckpt_path: Path,
    out_dir: Path,
    seq_idx: int,
    n_steps: int,
    device: torch.device,
    force: bool,
) -> dict:
    cache_dir = out_dir / case.cache_name
    if cache_complete(cache_dir) and not force:
        print(f"[cache] HIT {case.cache_name}: {cache_dir}")
        return load_case_cache(cache_dir)

    print(f"[run] {case.label}: loading GT from {case.h5_path} seq_idx={seq_idx}")
    gt_frames_full = load_ground_truth(case.h5_path, seq_idx=seq_idx)
    n_compare = min(n_steps + 1, gt_frames_full.shape[0])
    gt_frames = gt_frames_full[:n_compare]
    actual_steps = n_compare - 1

    im_start = torch.from_numpy(gt_frames[0].astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
    print(f"[run] {case.label}: simulate({actual_steps}) from initial shape {tuple(im_start.shape)}")
    frames_tensor = agent.simulate(im_start, n_steps=actual_steps)
    pred_frames = np.stack(
        [frame.squeeze().detach().cpu().numpy().astype(np.int32) for frame in frames_tensor],
        axis=0,
    )

    payload = {
        "pred_frames": pred_frames,
        "gt_frames": gt_frames.astype(np.int32, copy=False),
        "pred_areas": average_grain_area(pred_frames),
        "gt_areas": average_grain_area(gt_frames),
    }
    config = {
        "case": case.label,
        "resolution": case.size,
        "checkpoint": str(ckpt_path),
        "h5_path": case.h5_path,
        "seq_idx": seq_idx,
        "n_steps": actual_steps,
        "image_shape": list(gt_frames.shape[1:]),
        "device": str(device),
        "results": {
            "pred_initial_area": float(payload["pred_areas"][0]),
            "pred_final_area": float(payload["pred_areas"][-1]),
            "gt_initial_area": float(payload["gt_areas"][0]),
            "gt_final_area": float(payload["gt_areas"][-1]),
        },
    }
    save_case_cache(cache_dir, payload, config)
    print(
        f"[run] {case.label}: area pred {payload['pred_areas'][0]:.1f} -> {payload['pred_areas'][-1]:.1f}; "
        f"GT {payload['gt_areas'][0]:.1f} -> {payload['gt_areas'][-1]:.1f}"
    )
    return payload


def _frame_at(frames: np.ndarray, step: int) -> np.ndarray:
    return frames[min(step, frames.shape[0] - 1)]


def save_resolution_summary(results: dict[str, dict], out_path: Path) -> None:
    n_rows = len(CASES)
    n_image_cols = len(DISPLAY_STEPS)
    n_cols = n_image_cols + 1
    figsize = (FINAL_FIGSIZE[0] * n_cols / 5.0, FINAL_FIGSIZE[1] * n_rows / 4.2)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=figsize,
        gridspec_kw={"width_ratios": [1.0] * n_cols},
    )
    axes = np.asarray(axes).reshape(n_rows, n_cols)

    for ri, case in enumerate(CASES):
        payload = results[case.cache_name]
        pred_frames = payload["pred_frames"]
        pred_areas = payload["pred_areas"]
        gt_areas = payload["gt_areas"]

        for ci, step in enumerate(DISPLAY_STEPS):
            ax = axes[ri, ci]
            ax.set_box_aspect(1)
            ax.imshow(
                boundary_mask_from_ids(_frame_at(pred_frames, step)),
                cmap="gray_r",
                vmin=0.0,
                vmax=1.0,
                interpolation="nearest",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            if ri == 0:
                ax.set_title(f"Time = {time_label(step)}", fontsize=FIG_FONT_SIZE)
            if ci == 0:
                ax.set_ylabel(case.label, fontsize=FIG_FONT_SIZE, rotation=90)

        ax_curve = axes[ri, n_image_cols]
        ax_curve.set_box_aspect(1)
        t_pred = np.arange(len(pred_areas)) * DT_PER_STEP
        t_gt = np.arange(len(gt_areas)) * DT_PER_STEP
        ax_curve.plot(
            t_pred,
            pred_areas,
            "-o",
            markersize=2.5,
            linewidth=1.0,
            color=QPIGEON_COLOR,
            label="Q-PIGEON",
        )
        ax_curve.plot(
            t_gt,
            gt_areas,
            "--",
            linewidth=1.8,
            color=GT_COLOR,
            label="Phase Field",
        )
        style_final_axis(ax_curve, show_grid=True)
        ax_curve.yaxis.tick_right()
        ax_curve.yaxis.set_label_position("right")
        ax_curve.set_xlim(float(t_pred[0]), float(t_pred[-1]))
        if ri == 0:
            ax_curve.set_title("Mean grain area", fontsize=FIG_FONT_SIZE)
        if ri == n_rows - 1:
            ax_curve.set_xlabel(FIG_XLABEL, fontsize=FIG_FONT_SIZE)
        else:
            ax_curve.tick_params(axis="x", bottom=False, labelbottom=False)

    handles, labels = axes[0, n_image_cols].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper right",
        bbox_to_anchor=(0.895, 0.985),
        ncol=2,
        **FIG_LEGEND_KWARGS,
        handlelength=2.4,
        columnspacing=1.2,
    )
    fig.subplots_adjust(left=0.085, right=0.915, bottom=0.11, top=0.89, wspace=0.08, hspace=0.045)
    save_final_figure(fig, out_path)
    plt.close(fig)
    print(f"[plot] Saved summary figure: {out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test the 256-trained experiment_3 model on 128, 256, and 512 data."
    )
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=None,
        help="Optional explicit experiment_3 final.pt. Defaults to auto-detecting the completed pilot run.",
    )
    parser.add_argument("--seq-idx", type=int, default=-1, help="Sequence index in each H5 file.")
    parser.add_argument("--n-steps", type=int, default=100, help="Number of rollout steps.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output/cache directory.")
    parser.add_argument("--force", action="store_true", help="Recompute cached case rollouts.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = args.ckpt if args.ckpt is not None else find_experiment_3_checkpoint()
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print("[experiment_3_analysis] 256-trained checkpoint:")
    print(f"  {ckpt_path}")
    print(f"[experiment_3_analysis] Device: {device}")
    print(f"[experiment_3_analysis] Output/cache: {args.out_dir}")

    agent = build_agent(ckpt_path, device=device)
    results: dict[str, dict] = {}
    for case in CASES:
        results[case.cache_name] = run_case(
            case=case,
            agent=agent,
            ckpt_path=ckpt_path,
            out_dir=args.out_dir,
            seq_idx=args.seq_idx,
            n_steps=args.n_steps,
            device=device,
            force=args.force,
        )
        torch.cuda.empty_cache()

    summary_path = args.out_dir / "resolution_grid_with_area.png"
    save_resolution_summary(results, summary_path)

    print("\n[experiment_3_analysis] Finished resolution sweep.")
    print(f"  Summary: {summary_path}")
    for case in CASES:
        payload = results[case.cache_name]
        print(
            f"  {case.label}: pred {payload['pred_areas'][0]:.1f} -> {payload['pred_areas'][-1]:.1f}; "
            f"GT {payload['gt_areas'][0]:.1f} -> {payload['gt_areas'][-1]:.1f}"
        )


if __name__ == "__main__":
    main()
