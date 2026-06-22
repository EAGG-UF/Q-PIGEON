#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test.py — Q-PIGEON inference and comparison against ground truth data.

Loads a trained checkpoint, runs simulate() starting from the first frame of
the last sequence in the training dataset, and compares the predicted grain
evolution against the real sequence side-by-side.

Output layout:
    ./data/result/test/<run_name>/
        config.json               — all settings used for this test run
        grain_area_curve.png      — avg grain area: Q-PIGEON vs ground truth
        frames/
            frame_000.png         — side-by-side: predicted | ground truth
            frame_001.png
            ...

Usage:
    # Default: auto-detect the latest training run under ./data/result/train/
    python test.py

    # Explicit checkpoint path:
    python test.py --ckpt ./data/result/train/<run_name>/checkpoints/final.pt

    # Override number of simulation steps:
    python test.py --n_steps 50
"""

import argparse
import json
import sys
import numpy as np
import torch
import h5py
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.animation as animation
from pathlib import Path
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Make sure the project root is importable (env.py / network.py / agent.py
# live alongside this file).
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).parent))

from network import load_checkpoint
from agent import QAgent
from env import GrainEnv, GrainDataset
from plot_style import (
    DPI,
    FIGSIZE,
    FONT_SIZE,
    LABEL_MEAN_GRAIN_AREA,
    LABEL_TIME,
    apply_matplotlib_style,
    savefig,
)

apply_matplotlib_style(plt)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def find_latest_checkpoint(train_dir: str = "./data/result/train") -> Path:
    """
    Auto-detect the most recently created training run and return its
    final.pt checkpoint path.
    """
    train_root = Path(train_dir)
    if not train_root.exists():
        raise FileNotFoundError(
            f"Training result directory not found: {train_root}\n"
            "Run train.py first, or pass --ckpt explicitly."
        )

    run_dirs = sorted(
        [d for d in train_root.iterdir() if d.is_dir()],
        key=lambda d: d.stat().st_mtime,
    )
    if not run_dirs:
        raise FileNotFoundError(f"No training runs found under {train_root}")

    latest = run_dirs[-1]
    ckpt = latest / "checkpoints" / "final.pt"
    if not ckpt.exists():
        raise FileNotFoundError(
            f"final.pt not found in {latest / 'checkpoints'}.\n"
            "Training may not have finished yet. Use --ckpt to specify a checkpoint."
        )

    print(f"[test] Auto-detected checkpoint: {ckpt}")
    return ckpt


def avg_grain_area_from_sequence(frames: list) -> np.ndarray:
    """
    Compute average grain area at each time step.

    Average area = total pixels / number of unique grain IDs.

    Parameters
    ----------
    frames : list of torch.Tensor, each shape (1, 1, H, W)
             OR np.ndarray of shape (T, H, W)

    Returns
    -------
    np.ndarray, shape (T,)
    """
    result = []
    for frame in frames:
        if isinstance(frame, torch.Tensor):
            arr = frame.squeeze().cpu().numpy()
        else:
            arr = frame
        H, W = arr.shape
        n_grains = len(np.unique(arr))
        result.append((H * W) / max(n_grains, 1))
    return np.array(result)


def load_ground_truth(h5_path: str, seq_idx: int = -1) -> np.ndarray:
    """
    Load a full grain ID sequence from the h5 file.

    Parameters
    ----------
    h5_path  : path to the .h5 training file
    seq_idx  : which sequence to load (-1 = last)

    Returns
    -------
    ids : np.ndarray, shape (T, H, W)
        Integer grain ID array for every time step.
    """
    with h5py.File(h5_path, "r") as f:
        raw = f["ims_id"]  # (N, T, ...) or (N, T, 1, H, W)
        shp = raw.shape
        if len(shp) == 5:
            # (N, T, 1, H, W)
            ids = raw[seq_idx, :, 0, :, :]
        elif len(shp) == 4:
            # (N, T, H, W)
            ids = raw[seq_idx, :, :, :]
        else:
            raise ValueError(f"Unsupported ims_id shape: {shp}")
        ids = np.array(ids)

    if not np.issubdtype(ids.dtype, np.integer):
        ids = ids.astype(np.int64)

    return ids  # (T, H, W)


def save_frame_grid(
    frames_pred: list,
    frames_gt:   list,
    steps:       list,
    out_path:    Path,
):
    """
    Save a single grid figure comparing Q-PIGEON predictions and ground truth
    at selected time steps.

    Layout:
        Row 0 : Q-PIGEON    — one column per selected step
        Row 1 : Ground Truth — one column per selected step

    The default matplotlib colormap is used (no explicit cmap, vmin, vmax),
    with each panel normalized independently so grain boundaries are always
    visible regardless of how many grains remain at that step.

    Parameters
    ----------
    frames_pred : list of (H, W) np.ndarray — predicted frames at selected steps
    frames_gt   : list of (H, W) np.ndarray — GT frames at selected steps
    steps       : list of int — time step indices (used as column labels)
    out_path    : destination .png path
    """
    n_cols = len(steps)
    fig, axes = plt.subplots(2, n_cols, figsize=FIGSIZE)

    row_labels = ["Q-PIGEON", "Ground Truth"]
    all_frames = [frames_pred, frames_gt]

    for row, (row_data, row_label) in enumerate(zip(all_frames, row_labels)):
        for col, (frame, step) in enumerate(zip(row_data, steps)):
            ax = axes[row, col]
            ax.imshow(frame, interpolation="nearest")   # default colormap, auto-scaled
            ax.axis("off")
            if row == 0:
                ax.set_title(f"t = {step}", fontsize=FONT_SIZE)
        # Row label: annotate to the left of the first column
        axes[row, 0].annotate(
            row_label,
            xy=(0, 0.5), xycoords="axes fraction",
            xytext=(-8, 0), textcoords="offset points",
            ha="right", va="center", fontsize=FONT_SIZE, rotation=90,
        )

    fig.suptitle("Grain microstructure: Q-PIGEON vs Ground Truth", fontsize=FONT_SIZE)
    plt.tight_layout()
    savefig(plt, out_path)
    plt.close(fig)
    print(f"[test] Saved frame grid: {out_path}")


def save_grain_area_curve(
    pred_areas: np.ndarray,
    gt_areas: np.ndarray,
    out_path: Path,
    ymax: float = None,
):
    """
    Save the average grain area growth curve for both Q-PIGEON and ground truth.
    """
    fig, ax = plt.subplots(figsize=FIGSIZE)

    t_pred = np.arange(len(pred_areas)) * 0.6
    t_gt   = np.arange(len(gt_areas)) * 0.6

    ax.plot(t_pred, pred_areas, "-o", markersize=3, linewidth=1.5,
            color="steelblue", label="Q-PIGEON (predicted)")
    ax.plot(t_gt, gt_areas, "--", linewidth=2.0,
            color="tomato", label="Ground truth")

    ax.set_xlabel(LABEL_TIME)
    ax.set_ylabel(LABEL_MEAN_GRAIN_AREA)
    ax.set_title("Average grain area over time: Q-PIGEON vs Ground Truth")
    ax.legend(fontsize=FONT_SIZE, frameon=False)
    ax.grid(True, linestyle="--", alpha=0.4)

    if ymax is not None:
        ax.set_ylim(0, ymax)

    plt.tight_layout()
    savefig(plt, out_path)
    plt.close(fig)
    print(f"[test] Saved grain area curve: {out_path}")


def save_evolution_video(
    frames_pred: list,
    frames_gt:   list,
    pred_areas:  np.ndarray,
    gt_areas:    np.ndarray,
    out_path:    Path,
    fps:         int   = 10,
    dpi:         int   = 120,
):
    """
    Save a side-by-side MP4 animation of Q-PIGEON vs ground truth grain evolution.

    Layout per frame:
        Left  : Q-PIGEON predicted microstructure
        Right : Ground truth microstructure
        Bottom: Live grain area curve with a moving time marker

    Parameters
    ----------
    frames_pred : list of (H, W) np.ndarray — all predicted frames (length T)
    frames_gt   : list of (H, W) np.ndarray — all ground truth frames (length T)
    pred_areas  : np.ndarray, shape (T,) — average grain area for predicted frames
    gt_areas    : np.ndarray, shape (T,) — average grain area for ground truth frames
    out_path    : destination .mp4 path
    fps         : frames per second for the output video (default: 10)
    dpi         : resolution of each video frame (default: 120)
    """
    T = len(frames_pred)
    t_axis = np.arange(T) * 0.6

    # Pre-compute consistent color normalization across all frames
    # so grain colors don't flicker as grains are consumed.
    all_pred_vals = np.concatenate([f.ravel() for f in frames_pred])
    all_gt_vals   = np.concatenate([f.ravel() for f in frames_gt])
    pred_norm = mcolors.Normalize(vmin=all_pred_vals.min(), vmax=all_pred_vals.max())
    gt_norm   = mcolors.Normalize(vmin=all_gt_vals.min(),   vmax=all_gt_vals.max())

    # ---- Build figure layout ----
    fig = plt.figure(figsize=FIGSIZE)
    gs  = fig.add_gridspec(2, 2, height_ratios=[3, 1], hspace=0.35, wspace=0.25)

    ax_pred  = fig.add_subplot(gs[0, 0])   # predicted microstructure
    ax_gt    = fig.add_subplot(gs[0, 1])   # ground truth microstructure
    ax_curve = fig.add_subplot(gs[1, :])   # grain area curve (spans both columns)

    # -- Microstructure panels --
    im_pred = ax_pred.imshow(
        frames_pred[0], interpolation="nearest",
        norm=pred_norm, cmap="tab20b",
    )
    im_gt = ax_gt.imshow(
        frames_gt[0], interpolation="nearest",
        norm=gt_norm, cmap="tab20b",
    )
    ax_pred.set_title("Q-PIGEON (predicted)", fontsize=FONT_SIZE)
    ax_gt.set_title("Ground Truth",           fontsize=FONT_SIZE)
    ax_pred.axis("off")
    ax_gt.axis("off")

    # Time step label centred above both panels
    title_text = fig.suptitle("t = 0", fontsize=FONT_SIZE, y=0.97)

    # -- Grain area curve (static lines) --
    ax_curve.plot(t_axis, pred_areas, "-",  color="steelblue", linewidth=1.5,
                  label="Q-PIGEON (predicted)")
    ax_curve.plot(t_axis[:len(gt_areas)], gt_areas, "--", color="tomato",
                  linewidth=1.5, label="Ground truth")
    ax_curve.set_xlabel(LABEL_TIME, fontsize=FONT_SIZE)
    ax_curve.set_ylabel(LABEL_MEAN_GRAIN_AREA, fontsize=FONT_SIZE)
    ax_curve.legend(fontsize=FONT_SIZE, frameon=False, loc="upper left")
    ax_curve.grid(True, linestyle="--", alpha=0.4)
    ax_curve.set_xlim(0, t_axis[-1])

    # Moving time marker: vertical line + dots on both curves
    vline      = ax_curve.axvline(x=0, color="black", linewidth=1.0, linestyle=":")
    dot_pred,  = ax_curve.plot([0], [pred_areas[0]], "o", color="steelblue",
                               markersize=6, zorder=5)
    gt_area_0  = gt_areas[0] if len(gt_areas) > 0 else pred_areas[0]
    dot_gt,    = ax_curve.plot([0], [gt_area_0],    "o", color="tomato",
                               markersize=6, zorder=5)

    def _update(t: int):
        """Update all animated artists for frame t."""
        # Microstructure images
        im_pred.set_data(frames_pred[t])
        im_gt.set_data(frames_gt[min(t, len(frames_gt) - 1)])

        # Time marker on curve
        time_s = t * 0.6
        vline.set_xdata([time_s, time_s])
        dot_pred.set_data([time_s], [pred_areas[t]])
        if t < len(gt_areas):
            dot_gt.set_data([time_s], [gt_areas[t]])

        # Update title
        title_text.set_text(f"t = {time_s:.1f} s")

        return im_pred, im_gt, vline, dot_pred, dot_gt, title_text

    # Render each frame to a numpy RGB array and collect them,
    # then write to mp4 with imageio (no ffmpeg binary required;
    # imageio uses its own bundled encoder via imageio-ffmpeg).
    import io
    import imageio

    fig.canvas.draw()   # initial draw so the canvas is sized correctly

    rendered_frames = []
    for t in tqdm(range(T), desc="[test] Rendering video frames"):
        _update(t)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=DPI)
        buf.seek(0)
        img = plt.imread(buf)                              # float32 RGBA, shape (H, W, 4)
        img_rgb = (img[..., :3] * 255).astype(np.uint8)   # convert to uint8 RGB
        rendered_frames.append(img_rgb)
        buf.close()

    plt.close(fig)

    # imageio.mimwrite writes mp4 via imageio-ffmpeg (bundled, no system ffmpeg needed)
    imageio.mimwrite(str(out_path), rendered_frames, fps=fps, quality=8)
    print(f"[test] Saved evolution video: {out_path}")


# ---------------------------------------------------------------------------
# Main test routine
# ---------------------------------------------------------------------------

def run_test(
    ckpt_path:   str  = None,
    h5_path:     str  = "./data/training_data/trainset_PF_256_dt6_All.h5",
    seq_idx:     int  = -1,        # -1 = last sequence in the dataset
    n_steps:     int  = 100,       # how many simulation steps to run
    pad_mode:    str  = "circular",
    pad_value:   int  = -1,
    result_dir:  str  = "./data/result/test",
    ymax:        float = None,     # y-axis cap for grain area plot (None = auto)
    video_fps:   int   = 10,          # frames per second for the evolution video
    device:      torch.device = None,
):
    """
    Full inference + comparison pipeline.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[test] Device: {device}")

    # ---- 1. Resolve checkpoint ----
    if ckpt_path is None:
        ckpt_path = find_latest_checkpoint()
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    # ---- 2. Load network from checkpoint ----
    net, meta = load_checkpoint(ckpt_path, device=device)
    net_config = meta["config"]
    obs_dim  = net_config["obs_dim"]
    act_dim  = net_config["act_dim"]
    print(f"[test] Network loaded: obs_dim={obs_dim}, act_dim={act_dim}")

    # ---- 3. Load ground truth sequence ----
    print(f"[test] Loading ground truth from: {h5_path}  (seq_idx={seq_idx})")
    gt_ids = load_ground_truth(h5_path, seq_idx=seq_idx)  # (T_gt, H, W)
    T_gt, H, W = gt_ids.shape
    print(f"[test] Ground truth shape: {gt_ids.shape}  (T={T_gt}, H={H}, W={W})")

    # Cap ground truth to n_steps+1 frames for a fair comparison
    T_compare = min(n_steps + 1, T_gt)
    gt_ids_cmp = gt_ids[:T_compare]  # (T_compare, H, W)

    # ---- 4. Build environment and agent ----
    env = GrainEnv(
        obs_dim=obs_dim, act_dim=act_dim,
        pad_mode=pad_mode, pad_value=pad_value, device=device,
    )
    optimizer = torch.optim.Adam(net.parameters())  # dummy optimizer — not used
    agent = QAgent(network=net, env=env, optimizer=optimizer, device=device)

    # ---- 5. Build initial frame from ground truth (frame 0 of selected seq) ----
    im_start = torch.from_numpy(gt_ids[0].astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
    # shape: (1, 1, H, W)
    print(f"[test] Initial frame shape: {tuple(im_start.shape)}")

    # ---- 6. Run simulation ----
    actual_steps = T_compare - 1   # match GT length exactly
    print(f"[test] Running simulate({actual_steps} steps)...")
    frames = agent.simulate(im_start, n_steps=actual_steps)
    # frames: list of (1, 1, H, W) tensors, length = actual_steps + 1

    # ---- 7. Output directory ----
    run_name = ckpt_path.parent.parent.name   # e.g. "obs(17)_act(17)_..."
    out_dir  = Path(result_dir) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[test] Saving results to: {out_dir}")

    # ---- 8. Save frame grid (selected steps only) ----
    # Only plot frames at these intervals; cap to available steps
    PLOT_STEPS = [0, 20, 40, 60, 80, 100]
    plot_steps = [t for t in PLOT_STEPS if t < len(frames)]

    pred_grid = [frames[t].squeeze().cpu().numpy() for t in plot_steps]
    gt_grid   = [gt_ids_cmp[t].astype(np.float32)  for t in plot_steps]

    save_frame_grid(
        frames_pred=pred_grid,
        frames_gt=gt_grid,
        steps=plot_steps,
        out_path=out_dir / "frame_comparison_grid.png",
    )

    # ---- 9. Compute and save grain area curves ----
    print("[test] Computing grain area curves...")
    pred_areas = avg_grain_area_from_sequence(frames)
    gt_areas   = avg_grain_area_from_sequence(
        [gt_ids_cmp[t] for t in range(T_compare)]
    )

    save_grain_area_curve(
        pred_areas=pred_areas,
        gt_areas=gt_areas,
        out_path=out_dir / "grain_area_curve.png",
        ymax=ymax,
    )

    # ---- 10. Save evolution video ----
    print("[test] Rendering evolution video...")
    pred_frames_np = [frames[t].squeeze().cpu().numpy() for t in range(len(frames))]
    gt_frames_np   = [gt_ids_cmp[t].astype(np.float32)  for t in range(T_compare)]

    save_evolution_video(
        frames_pred=pred_frames_np,
        frames_gt=gt_frames_np,
        pred_areas=pred_areas,
        gt_areas=gt_areas,
        out_path=out_dir / "evolution.mp4",
        fps=video_fps,
        dpi=120,
    )

    # ---- 11. Save config.json ----
    config = {
        "experiment"     : "test",
        "checkpoint"     : str(ckpt_path),
        "run_name"       : run_name,
        "result_dir"     : str(out_dir),
        "data": {
            "h5_path"        : str(h5_path),
            "seq_idx"        : seq_idx,
            "gt_total_frames": T_gt,
            "image_shape_HW" : [H, W],
        },
        "simulation": {
            "n_steps"        : actual_steps,
            "T_compare"      : T_compare,
            "pad_mode"       : pad_mode,
            "pad_value"      : pad_value,
        },
        "network"        : net_config,
        "compute": {
            "device": str(device),
        },
        "results": {
            "pred_initial_area" : float(pred_areas[0]),
            "pred_final_area"   : float(pred_areas[-1]),
            "gt_initial_area"   : float(gt_areas[0]),
            "gt_final_area"     : float(gt_areas[-1]),
        },
    }
    config_path = out_dir / "config.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=4)
    print(f"[test] Config saved: {config_path}")

    print(f"\n[test] Done.")
    print(f"  Frame grid     : {out_dir / 'frame_comparison_grid.png'}")
    print(f"  Area curve     : {out_dir / 'grain_area_curve.png'}")
    print(f"  Evolution video: {out_dir / 'evolution.mp4'}")
    print(f"  Pred area  t=0→{actual_steps}: {pred_areas[0]:.1f} → {pred_areas[-1]:.1f}")
    print(f"  GT   area  t=0→{actual_steps}: {gt_areas[0]:.1f}   → {gt_areas[-1]:.1f}")

    return out_dir


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Q-PIGEON inference and GT comparison")
    parser.add_argument(
        "--ckpt", type=str, default=None,
        help="Path to checkpoint .pt file. "
             "Default: auto-detect latest final.pt under ./data/result/train/",
    )
    parser.add_argument(
        "--h5", type=str,
        default="./data/training_data/trainset_PF_512_dt6_All.h5",
        help="Path to training .h5 file for ground truth (default: %(default)s)",
    )
    parser.add_argument(
        "--seq_idx", type=int, default=-1,
        help="Sequence index to use as IC (-1 = last sequence, default: %(default)s)",
    )
    parser.add_argument(
        "--n_steps", type=int, default=100,
        help="Max number of simulation steps (capped to GT length, default: %(default)s)",
    )
    parser.add_argument(
        "--ymax", type=float, default=None,
        help="Y-axis upper limit for grain area plot (default: auto)",
    )
    parser.add_argument(
        "--result_dir", type=str, default="./data/result/test",
        help="Root directory for test outputs (default: %(default)s)",
    )
    parser.add_argument(
        "--fps", type=int, default=10,
        help="Frames per second for the evolution video (default: %(default)s)",
    )
    args = parser.parse_args()

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_test(
        ckpt_path   = args.ckpt,
        h5_path     = args.h5,
        seq_idx     = args.seq_idx,
        n_steps     = args.n_steps,
        result_dir  = args.result_dir,
        ymax        = args.ymax,
        video_fps   = args.fps,
        device      = DEVICE,
    )
