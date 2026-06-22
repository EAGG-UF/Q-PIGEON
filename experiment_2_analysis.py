#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
experiment_2_analysis.py — Visualization for experiment_2 sweep results.

Produces two figures saved under ./data/result/experiment_2_analysis/:

  gif_grid.gif
    4x4 animated GIF. Rows = n_samples [1,5,10,20], cols = n_step [1,5,10,20].
    Each cell shows Q-PIGEON predicted grain evolution (seed=10).
    Colormap: matplotlib default (viridis), fixed vmin/vmax for consistency.

  area_curve_grid.png
    4x4 static PNG. Same layout. Each cell plots:
      - 1 solid colored line: predicted grain area curve for seed=10
      - 1 dashed black line: ground truth reference
      - All sub-plots share the same y-axis range

Note: experiment_2 only runs seed=10 (unlike experiment_1 which uses seeds
[10,20,30,40,50,60]).  The signature matching therefore includes
filter_zero_labels=True to distinguish these runs from experiment_1 runs.

Inference results are cached under ./data/result/experiment_2_analysis/:
    <cache_key>/pred_frames.npy   — (T+1, H, W) predicted grain ID frames
    <cache_key>/pred_areas.npy    — (T+1,) predicted average grain area
    gt/gt_frames.npy              — (T, H, W) ground truth frames
    gt/gt_areas.npy               — (T,) ground truth average grain area

On re-run, existing cache files are loaded directly without re-running inference.
"""

import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
import io
import torch
import h5py

# ---------------------------------------------------------------------------
# Add project root to Python path so Q-PIGEON modules are importable
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from network import load_checkpoint
from agent import QAgent
from env import GrainEnv
from plot_style import (
    DPI,
    FIGSIZE,
    FONT_SIZE,
    LABEL_MEAN_GRAIN_AREA,
    LABEL_TIME,
    apply_matplotlib_style,
)

apply_matplotlib_style(plt)

# ===========================================================================
# CONFIG
# ===========================================================================
EXPERIMENT_DIR = Path("./data/result/experiment_2")
TRAIN_DIR      = EXPERIMENT_DIR / "train"
CACHE_DIR      = Path("./data/result/experiment_2_analysis")  # cache + figures
OUT_DIR        = CACHE_DIR

H5_PATH      = "./data/training_data/trainset_PF_512_dt6_All.h5"
TEST_SEQ_IDX = -1   # last sequence -> initial condition

# Sweep axes (must match experiment_2.py exactly)
N_SAMPLES_LIST = [1, 5, 10, 20]
N_STEP_LIST    = [1, 5, 10, 15, 20]
SEED_LIST      = [10]   # experiment_2 only sweeps seed=10
GIF_SEED       = 10     # seed used for the GIF cells

# Fixed hyperparameters (must match experiment_2.py exactly)
FIXED = dict(
    total_budget       = 100,
    batch_size         = 5000,
    mlp_nlinear        = 2,
    lr                 = 5e-5,
    filter_zero_labels = True,   # the key difference vs experiment_1
)

N_STEPS_SIM  = 100   # simulation steps per run
GIF_N_FRAMES = 20    # number of frames in each GIF cell
GIF_FPS      = 5     # animation speed (frames per second)

DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PAD_MODE  = "circular"
PAD_VALUE = -1


# ===========================================================================
# Signature / lookup helpers
# ===========================================================================

def _make_signature(n_samples, n_step, batch_size, mlp_nlinear, lr, seed,
                    total_budget, filter_zero_labels):
    """
    Hashable frozenset that uniquely identifies one sweep combination.
    Includes filter_zero_labels so experiment_1 and experiment_2 runs
    never collide even when all other hyperparameters are identical.
    """
    return frozenset({
        ("n_samples"         , tuple(n_samples)),
        ("n_step"            , n_step),
        ("batch_size"        , batch_size),
        ("mlp_nlinear"       , mlp_nlinear),
        ("lr"                , round(lr, 12)),
        ("seed"              , seed),
        ("total_budget"      , total_budget),
        ("filter_zero_labels", filter_zero_labels),
    })


def _cache_key(n_samples: int, n_step: int, seed: int) -> str:
    """Filesystem-safe directory name for a single inference result."""
    return f"ns{n_samples}_nstep{n_step}_seed{seed}"


def find_run_dir(n_samples: int, n_step: int, seed: int):
    """
    Scan TRAIN_DIR for a completed run matching (n_samples, n_step, seed)
    with filter_zero_labels=True.
    Returns the Path if found, else None.
    """
    if not TRAIN_DIR.exists():
        return None
    target = _make_signature(
        n_samples=[n_samples], n_step=n_step,
        batch_size=FIXED["batch_size"], mlp_nlinear=FIXED["mlp_nlinear"],
        lr=FIXED["lr"], seed=seed, total_budget=FIXED["total_budget"],
        filter_zero_labels=FIXED["filter_zero_labels"],
    )
    for run_dir in sorted(TRAIN_DIR.iterdir()):
        if not run_dir.is_dir():
            continue
        cfg_file   = run_dir / "config.json"
        final_ckpt = run_dir / "checkpoints" / "final.pt"
        if not (cfg_file.exists() and final_ckpt.exists()):
            continue
        try:
            with open(cfg_file) as f:
                cfg = json.load(f)
            sig = _make_signature(
                n_samples          = cfg["data"]["n_samples"],
                n_step             = cfg["training"]["n_step"],
                batch_size         = cfg["training"]["batch_size"],
                mlp_nlinear        = cfg["network"]["mlp_nlinear"],
                lr                 = cfg["training"]["learning_rate"],
                seed               = cfg["compute"]["seed"],
                total_budget       = cfg["training"]["total_budget"],
                filter_zero_labels = cfg["training"]["filter_zero_labels"],
            )
            if sig == target:
                return run_dir
        except (KeyError, json.JSONDecodeError):
            continue
    return None


# ===========================================================================
# Ground truth: load and cache
# ===========================================================================

def load_ground_truth_cached():
    """
    Load GT frames and area curve, using on-disk cache when available.

    Returns
    -------
    gt_frames : (T, H, W) int64 ndarray  — capped to N_STEPS_SIM+1 frames
    gt_areas  : (T,) float64 ndarray
    """
    gt_cache    = CACHE_DIR / "gt"
    frames_path = gt_cache / "gt_frames.npy"
    areas_path  = gt_cache / "gt_areas.npy"

    if frames_path.exists() and areas_path.exists():
        print("[cache] Loading GT from cache ...")
        return np.load(frames_path), np.load(areas_path)

    print("[cache] GT not cached — loading from h5 ...")
    gt_cache.mkdir(parents=True, exist_ok=True)

    with h5py.File(H5_PATH, "r") as f:
        raw = f["ims_id"]
        shp = raw.shape
        if len(shp) == 5:
            ids = raw[TEST_SEQ_IDX, :, 0, :, :]
        elif len(shp) == 4:
            ids = raw[TEST_SEQ_IDX, :, :, :]
        else:
            raise ValueError(f"Unsupported ims_id shape: {shp}")
        gt_frames = np.array(ids)

    if not np.issubdtype(gt_frames.dtype, np.integer):
        gt_frames = gt_frames.astype(np.int64)

    # Cap to match simulation length for a fair comparison
    T_use     = min(N_STEPS_SIM + 1, gt_frames.shape[0])
    gt_frames = gt_frames[:T_use]
    gt_areas  = _compute_avg_grain_area(gt_frames)

    np.save(frames_path, gt_frames)
    np.save(areas_path,  gt_areas)
    print(f"[cache] GT saved -> {gt_cache}")
    return gt_frames, gt_areas


# ===========================================================================
# Inference and per-run caching
# ===========================================================================

def _compute_avg_grain_area(frames: np.ndarray) -> np.ndarray:
    """
    Compute average grain area (pixels) at each time step.

    Parameters
    ----------
    frames : (T, H, W) ndarray of integer grain IDs

    Returns
    -------
    (T,) float64 ndarray
    """
    T, H, W = frames.shape
    return np.array([
        (H * W) / max(len(np.unique(frames[t])), 1)
        for t in range(T)
    ])


def _run_inference(ckpt_path: Path, gt_frame0: np.ndarray) -> np.ndarray:
    """
    Load checkpoint and run agent.simulate() from gt_frame0.

    Returns
    -------
    (T+1, H, W) int32 ndarray of predicted grain ID frames
    """
    net, meta = load_checkpoint(ckpt_path, device=DEVICE)
    cfg = meta["config"]
    env = GrainEnv(
        obs_dim=cfg["obs_dim"], act_dim=cfg["act_dim"],
        pad_mode=PAD_MODE, pad_value=PAD_VALUE, device=DEVICE,
    )
    optimizer = torch.optim.Adam(net.parameters())  # dummy — not used in inference
    agent = QAgent(network=net, env=env, optimizer=optimizer, device=DEVICE)

    im_start = (
        torch.from_numpy(gt_frame0.astype(np.float32))
        .unsqueeze(0).unsqueeze(0).to(DEVICE)
    )  # (1, 1, H, W)

    frames_tensor = agent.simulate(im_start, n_steps=N_STEPS_SIM)
    return np.stack(
        [f.squeeze().cpu().numpy().astype(np.int32) for f in frames_tensor],
        axis=0,
    )  # (T+1, H, W)


def get_run_data(n_samples: int, n_step: int, seed: int, gt_frame0: np.ndarray):
    """
    Return (pred_frames, pred_areas) for a given sweep combination.

    Checks the on-disk cache first; runs inference and saves to cache if not
    found. Returns (None, None) if the checkpoint is missing.

    Parameters
    ----------
    n_samples, n_step, seed : sweep hyperparameters
    gt_frame0               : (H, W) initial grain ID frame

    Returns
    -------
    pred_frames : (T+1, H, W) int32 ndarray, or None
    pred_areas  : (T+1,) float64 ndarray, or None
    """
    key        = _cache_key(n_samples, n_step, seed)
    cache_path = CACHE_DIR / key
    frames_f   = cache_path / "pred_frames.npy"
    areas_f    = cache_path / "pred_areas.npy"

    # Cache hit
    if frames_f.exists() and areas_f.exists():
        print(f"  [cache] HIT   {key}")
        return np.load(frames_f), np.load(areas_f)

    # Cache miss: locate checkpoint
    run_dir = find_run_dir(n_samples, n_step, seed)
    if run_dir is None:
        print(f"  [cache] MISS  {key}  (no checkpoint found)")
        return None, None

    ckpt = run_dir / "checkpoints" / "final.pt"
    print(f"  [cache] MISS  {key}  -> running inference ...")
    try:
        pred_frames = _run_inference(ckpt, gt_frame0)
    except Exception as e:
        print(f"    ERROR: {e}")
        return None, None

    pred_areas = _compute_avg_grain_area(pred_frames)
    torch.cuda.empty_cache()

    # Save to cache
    cache_path.mkdir(parents=True, exist_ok=True)
    np.save(frames_f, pred_frames)
    np.save(areas_f,  pred_areas)
    print(f"  [cache] Saved -> {cache_path}")

    return pred_frames, pred_areas


# ===========================================================================
# Figure 1 — 4x4 animated GIF grid
# ===========================================================================

def build_gif_grid(gt_frame0: np.ndarray, gt_frames: np.ndarray):
    """
    Build a 4x4 animated GIF showing predicted grain evolution for GIF_SEED.

    Colormap: matplotlib default (viridis).
    vmin/vmax fixed from GT grain ID range so all cells share the same palette.
    """
    print("\n[gif_grid] Collecting frames ...")

    vmin = float(gt_frames.min())
    vmax = float(gt_frames.max())

    n_rows, n_cols = len(N_SAMPLES_LIST), len(N_STEP_LIST)

    # cell_frames[ri][ci] = list of GIF_N_FRAMES (H,W) arrays, or None
    cell_frames = [[None] * n_cols for _ in range(n_rows)]

    for ri, n_samples in enumerate(N_SAMPLES_LIST):
        for ci, n_step in enumerate(N_STEP_LIST):
            pred_frames, _ = get_run_data(n_samples, n_step, GIF_SEED, gt_frame0)
            if pred_frames is None:
                continue
            idx = np.linspace(0, len(pred_frames) - 1, GIF_N_FRAMES, dtype=int)
            cell_frames[ri][ci] = [pred_frames[i] for i in idx]

    step_labels = np.linspace(0, N_STEPS_SIM, GIF_N_FRAMES, dtype=int)
    gif_pil = []

    for t in range(GIF_N_FRAMES):
        fig, axes = plt.subplots(
            n_rows, n_cols,
            figsize=FIGSIZE,
        )
        axes = np.atleast_2d(axes)

        for ri, n_samples in enumerate(N_SAMPLES_LIST):
            for ci, n_step in enumerate(N_STEP_LIST):
                ax = axes[ri, ci]
                if cell_frames[ri][ci] is not None:
                    # Use matplotlib default colormap (viridis) with fixed range
                    ax.imshow(
                        cell_frames[ri][ci][t],
                        interpolation="nearest",
                        vmin=vmin, vmax=vmax,
                    )
                else:
                    ax.set_facecolor("#dddddd")
                    ax.text(0.5, 0.5, "N/A", ha="center", va="center",
                            transform=ax.transAxes, fontsize=FONT_SIZE, color="#888")
                ax.set_xticks([])
                ax.set_yticks([])
                if ri == 0:
                    ax.set_title(rf"$\Delta t$ = {n_step * 0.6:.1f} s", fontsize=FONT_SIZE, pad=4)
                if ci == 0:
                    ax.set_ylabel(rf"$N_{{\mathrm{{sets}}}}$ = {n_samples}", fontsize=FONT_SIZE, labelpad=4)

        fig.suptitle(
            f"Q-PIGEON Grain Evolution  (seed={GIF_SEED}, filter_zero_labels=True)"
            f"  —  t = {step_labels[t]}",
            fontsize=FONT_SIZE, y=1.01,
        )
        plt.tight_layout(pad=0.3)

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=DPI)
        buf.seek(0)
        gif_pil.append(Image.open(buf).copy())
        buf.close()
        plt.close(fig)

    out_path = OUT_DIR / "gif_grid.gif"
    gif_pil[0].save(
        out_path, save_all=True, append_images=gif_pil[1:],
        duration=int(1000 / GIF_FPS), loop=0,
    )
    print(f"[gif_grid] Saved -> {out_path}")


# ===========================================================================
# Figure 2 — 4x4 grain area curve grid (shared y-axis)
# ===========================================================================

def build_area_curve_grid(gt_frame0: np.ndarray, gt_areas: np.ndarray):
    """
    Build a 4x4 grain area curve grid.

    All sub-plots share the same y-axis upper limit (global max across all
    runs and GT, with a 5% top margin) so curves are directly comparable.

    Each cell: 1 solid colored line (seed=10) + 1 dashed GT reference.
    Note: experiment_2 only has seed=10, so one curve per cell (vs 6 in exp_1).
    """
    print("\n[area_grid] Collecting area curves ...")

    n_rows, n_cols = len(N_SAMPLES_LIST), len(N_STEP_LIST)
    # Use a distinct color for the single seed
    pred_color = plt.cm.tab10(0)

    # First pass: collect all data to find the global y maximum
    # area_data[ri][ci] = pred_areas ndarray, or None
    area_data   = [[None] * n_cols for _ in range(n_rows)]
    global_ymax = float(gt_areas.max())

    for ri, n_samples in enumerate(N_SAMPLES_LIST):
        for ci, n_step in enumerate(N_STEP_LIST):
            _, pred_areas = get_run_data(n_samples, n_step, SEED_LIST[0], gt_frame0)
            if pred_areas is None:
                continue
            area_data[ri][ci] = pred_areas
            global_ymax = max(global_ymax, float(pred_areas.max()))

    # 5% top margin so curves don't touch the frame edge
    y_top = global_ymax * 1.05

    # Second pass: plot with unified y range
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=FIGSIZE,
    )
    axes = np.atleast_2d(axes)
    t_gt = np.arange(len(gt_areas)) * 0.6

    for ri, n_samples in enumerate(N_SAMPLES_LIST):
        for ci, n_step in enumerate(N_STEP_LIST):
            ax = axes[ri, ci]

            if area_data[ri][ci] is not None:
                pred_areas = area_data[ri][ci]
                t_pred     = np.arange(len(pred_areas)) * 0.6
                ax.plot(t_pred, pred_areas,
                        color=pred_color, linewidth=1.5, alpha=0.9,
                        label=f"seed={SEED_LIST[0]}")
            else:
                ax.text(0.5, 0.5, "N/A", ha="center", va="center",
                        transform=ax.transAxes, fontsize=FONT_SIZE, color="#888888")

            # GT dashed reference line
            ax.plot(t_gt, gt_areas,
                    color="black", linewidth=2.0, linestyle="--", label="GT")

            # Unified axes range across all sub-plots
            ax.set_ylim(0, y_top)
            ax.set_xlim(0, N_STEPS_SIM * 0.6)

            if ri == n_rows - 1:
                ax.set_xlabel(LABEL_TIME, fontsize=FONT_SIZE)
            if ci == 0:
                ax.set_ylabel(LABEL_MEAN_GRAIN_AREA, fontsize=FONT_SIZE)

            ax.set_title(rf"$N_{{\mathrm{{sets}}}}$ = {n_samples}, $\Delta t$ = {n_step * 0.6:.1f} s",
                         fontsize=FONT_SIZE, pad=3)
            ax.tick_params(labelsize=FONT_SIZE)
            ax.grid(True, linestyle=":", alpha=0.4)

    # Shared legend placed below the entire grid
    legend_handles = [
        plt.Line2D([0], [0], color=pred_color, linewidth=1.8,
                   label=f"seed={SEED_LIST[0]} (filter_zero_labels=True)"),
        plt.Line2D([0], [0], color="black", linewidth=2.0,
                   linestyle="--", label="Ground Truth"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=2,
        fontsize=FONT_SIZE,
        frameon=True,
        bbox_to_anchor=(0.5, -0.03),
    )

    fig.suptitle(
        "Average Grain Area Growth — Q-PIGEON (filter_zero_labels=True) vs Ground Truth\n"
        "Rows: n_samples   ·   Columns: n_step   ·   Shared y-axis",
        fontsize=FONT_SIZE, y=1.01,
    )
    plt.tight_layout(pad=0.6)

    out_path = OUT_DIR / "area_curve_grid.png"
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    print(f"[area_grid] Saved -> {out_path}")


# ===========================================================================
# Entry point
# ===========================================================================

if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("experiment_2_analysis.py")
    print(f"  Output / cache      : {CACHE_DIR}")
    print(f"  Device              : {DEVICE}")
    print(f"  GIF seed            : {GIF_SEED}")
    print(f"  Seeds (curves)      : {SEED_LIST}")
    print(f"  n_samples           : {N_SAMPLES_LIST}")
    print(f"  n_step              : {N_STEP_LIST}")
    print(f"  Sim steps           : {N_STEPS_SIM}")
    print(f"  filter_zero_labels  : {FIXED['filter_zero_labels']}")
    print("=" * 60)

    gt_frames, gt_areas = load_ground_truth_cached()
    gt_frame0 = gt_frames[0]   # (H, W) initial condition

    build_gif_grid(gt_frame0, gt_frames)
    build_area_curve_grid(gt_frame0, gt_areas)

    print("\n[done] Outputs:")
    print(f"  {OUT_DIR / 'gif_grid.gif'}")
    print(f"  {OUT_DIR / 'area_curve_grid.png'}")
    print(f"  Cache: {CACHE_DIR}")
