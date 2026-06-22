#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
q_stat.py — Q-value argmax distance distribution analysis
==========================================================

For every boundary pixel (BOUNDARY_WINDOW = 7), run a forward pass through
the trained QNetwork and obtain a Q-value vector of length ACT_DIM^2 = 289.

For each pixel:
  1. Find the argmax action index k.
  2. Convert k → (row, col) in the 17×17 action window.
  3. Compute Euclidean distance from the window centre (8, 8).

Checkpoint reuse
----------------
On startup the script scans ./data/result/q_stat/ for the most recent run
that contains checkpoints/final.pt.  If found, it loads those weights and
writes all outputs into THAT SAME directory (no training, no new folder).
If nothing is found, it trains from scratch and creates a new timestamped
directory.

Outputs (all in the run directory)
-----------------------------------
    dist_histogram.png        — bar chart of exact distance values + KDE
    dist_spatial_map.png      — boundary pixels coloured by argmax distance
    action_window_heatmap.png — 17×17 action window selection heatmap
    argmax_distances.npz      — raw arrays
    config.json               — full run config / stats
"""

import sys
import json
import math
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy.stats import gaussian_kde

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from env     import GrainEnv, GrainDataset, set_seed
from network import QNetwork, save_checkpoint, load_checkpoint
from agent   import QAgent
from plot_style import (
    DPI as STYLE_DPI,
    FIGSIZE,
    FONT_SIZE,
    LABEL_ACTION_COLUMN,
    LABEL_ACTION_ROW,
    LABEL_COUNT,
    LABEL_EPOCH,
    LABEL_KDE_DENSITY,
    LABEL_MEAN_MSE_LOSS,
    LABEL_SELECTION_FRACTION,
    apply_matplotlib_style,
)

apply_matplotlib_style(plt)


# ===========================================================================
# CONFIG — edit here
# ===========================================================================

# ---- Data ----
H5_PATHS  = ["./data/training_data/trainset_PF_512_dt6_All.h5"]
N_SAMPLES = [5]
SEQ_IDX   = 0
N_STEP    = 1
T_LIMIT   = 30

# ---- Boundary definition ----
# Pixels whose differing-neighbour count within BOUNDARY_WINDOW x BOUNDARY_WINDOW
# is > 0 are treated as active boundary pixels.
BOUNDARY_WINDOW = 7

# ---- Network ----
OBS_DIM     = 17
ACT_DIM     = 17
MLP_NLINEAR = 2
PAD_MODE    = "circular"
PAD_VALUE   = -1

# ---- Training (only used when no existing checkpoint is found) ----
LEARNING_RATE        = 5e-5
TOTAL_BUDGET         = 100
TOTAL_PIXELS_PER_SEQ = 60000
BATCH_SIZE           = 5000
SAVE_EVERY           = 10

# ---- Misc ----
SEED       = 42
DPI        = STYLE_DPI
RESULT_DIR = Path("./data/result/q_stat")

# ===========================================================================


# ---------------------------------------------------------------------------
# Checkpoint discovery
# ---------------------------------------------------------------------------

def find_latest_checkpoint(result_dir: Path):
    """
    Scan result_dir for subdirectories that contain checkpoints/final.pt.
    Return the (run_dir, ckpt_path) of the most recently modified one,
    or (None, None) if none exist.
    """
    if not result_dir.exists():
        return None, None

    candidates = []
    for run_dir in result_dir.iterdir():
        if not run_dir.is_dir():
            continue
        ckpt = run_dir / "checkpoints" / "final.pt"
        if ckpt.exists():
            candidates.append((ckpt.stat().st_mtime, run_dir, ckpt))

    if not candidates:
        return None, None

    candidates.sort(key=lambda x: x[0], reverse=True)
    _, run_dir, ckpt_path = candidates[0]
    return run_dir, ckpt_path


# ---------------------------------------------------------------------------
# Training (only called when no checkpoint is found)
# ---------------------------------------------------------------------------

def run_training(device: torch.device, out_dir: Path):
    """
    Train a QNetwork from scratch and save checkpoints to out_dir/checkpoints/.
    Returns (net_in_eval_mode, loss_history).
    """
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    total_seqs        = sum(N_SAMPLES)
    n_epochs          = max(1, TOTAL_BUDGET // total_seqs)
    n_updates_per_seq = math.ceil(TOTAL_PIXELS_PER_SEQ / BATCH_SIZE)

    print(f"  epochs          : {n_epochs}")
    print(f"  updates/seq/ep  : {n_updates_per_seq}")
    print(f"  total grad steps: {n_epochs * total_seqs * n_updates_per_seq:,}")

    dataset   = GrainDataset(h5_paths=H5_PATHS, n_samples=N_SAMPLES, device=device)
    env       = GrainEnv(
        obs_dim=OBS_DIM, act_dim=ACT_DIM,
        pad_mode=PAD_MODE, pad_value=PAD_VALUE,
        device=device, boundary_window=BOUNDARY_WINDOW,
    )
    net       = QNetwork(
        obs_dim=OBS_DIM, act_dim=ACT_DIM,
        num_dims=2, mlp_nlinear=MLP_NLINEAR,
    ).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE)
    agent     = QAgent(network=net, env=env, optimizer=optimizer, device=device)

    loss_history: list[float] = []

    for epoch in tqdm(range(1, n_epochs + 1), desc="Training"):
        seq_indices = list(range(len(dataset)))
        random.shuffle(seq_indices)
        epoch_losses: list[float] = []

        for seq_idx in seq_indices:
            for _ in range(n_updates_per_seq):
                im_cur, im_next = dataset.sample_frame_pair(
                    seq_idx=seq_idx, n_step=N_STEP, T_limit=T_LIMIT
                )
                loss_val = agent.update(
                    im_cur, im_next, n_step=N_STEP, batch_size=BATCH_SIZE,
                )
                epoch_losses.append(loss_val)

        loss_history.append(float(np.mean(epoch_losses)))

        if epoch % SAVE_EVERY == 0:
            save_checkpoint(
                net, ckpt_dir / f"epoch_{epoch:04d}.pt",
                extra_dict={"epoch": epoch, "loss_history": loss_history},
            )

    save_checkpoint(
        net, ckpt_dir / "final.pt",
        extra_dict={"epoch": n_epochs, "loss_history": loss_history},
    )
    with open(out_dir / "loss_history.json", "w") as f:
        json.dump(loss_history, f, indent=2)

    # Loss curve
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(range(1, len(loss_history) + 1), loss_history,
            color="steelblue", linewidth=1.2)
    ax.set_xlabel(LABEL_EPOCH)
    ax.set_ylabel(LABEL_MEAN_MSE_LOSS)
    ax.set_title(
        f"Training loss  (bw={BOUNDARY_WINDOW}, lr={LEARNING_RATE:.0e},"
        f" budget={TOTAL_BUDGET})"
    )
    ax.set_yscale("log")
    plt.tight_layout()
    fig.savefig(out_dir / "loss_curve.png", dpi=DPI)
    plt.close(fig)
    print(f"  Final loss : {loss_history[-1]:.6f}")

    net.eval()
    return net, loss_history


# ---------------------------------------------------------------------------
# Q-map forward pass  ->  argmax distances
# ---------------------------------------------------------------------------

def compute_argmax_distances(net: QNetwork, device: torch.device):
    """
    Run one forward pass on a single grain frame.

    For each active boundary pixel:
      1. Get Q-value vector of length ACT_DIM^2.
      2. Find argmax action index k.
      3. Convert k to (row, col) in the ACT_DIM x ACT_DIM window.
      4. Compute Euclidean distance from the window centre (ACT_DIM//2, ACT_DIM//2).

    Returns
    -------
    distances  : (N,) float  -- argmax Euclidean distance from window centre
    pix_rows   : (N,) int    -- pixel row in grain image
    pix_cols   : (N,) int    -- pixel col in grain image
    grain_ids  : (H, W)      -- grain ID image
    argmax_flat: (N,) int    -- flat argmax action index (0 ... ACT_DIM^2-1)
    meta       : dict
    """
    dataset = GrainDataset(h5_paths=H5_PATHS, n_samples=N_SAMPLES, device=device)
    im_cur, _ = dataset.sample_frame_pair(
        seq_idx=SEQ_IDX, n_step=N_STEP, T_limit=T_LIMIT
    )
    H = int(im_cur.shape[2])
    W = int(im_cur.shape[3])

    env = GrainEnv(
        obs_dim=OBS_DIM, act_dim=ACT_DIM,
        pad_mode=PAD_MODE, pad_value=PAD_VALUE,
        device=device, boundary_window=BOUNDARY_WINDOW,
    )
    features, indx_use = env.get_state(im_cur)
    N_active = int(features.shape[0])
    print(f"  Image shape     : {H} x {W}")
    print(f"  Boundary pixels : {N_active:,} / {H*W:,}  ({100*N_active/(H*W):.1f}%)")

    # BatchNorm needs train() to compute stable stats on a large batch
    net.train()
    with torch.no_grad():
        t0 = time.perf_counter()
        q_values = net(features)           # (N_active, ACT_DIM^2)
        elapsed_ms = (time.perf_counter() - t0) * 1000

    print(f"  Forward pass    : {elapsed_ms:.1f} ms")

    q_np        = q_values.detach().cpu().numpy()
    idx_np      = indx_use.cpu().numpy()
    grain_ids   = im_cur.squeeze().cpu().numpy()

    argmax_flat = q_np.argmax(axis=1)           # (N_active,)
    act_row     = argmax_flat // ACT_DIM
    act_col     = argmax_flat %  ACT_DIM
    centre      = ACT_DIM // 2                  # = 8 for ACT_DIM=17

    dr        = act_row.astype(np.float32) - centre
    dc        = act_col.astype(np.float32) - centre
    distances = np.sqrt(dr**2 + dc**2)

    pix_rows = idx_np // W
    pix_cols = idx_np %  W

    meta = {
        "N_active"         : N_active,
        "image_shape"      : [H, W],
        "act_dim"          : ACT_DIM,
        "centre"           : centre,
        "max_possible_dist": round(float(np.sqrt(2) * centre), 4),
        "q_global_min"     : round(float(q_np.min()),  6),
        "q_global_max"     : round(float(q_np.max()),  6),
        "q_global_mean"    : round(float(q_np.mean()), 6),
        "forward_ms"       : round(elapsed_ms, 2),
    }
    return distances, pix_rows, pix_cols, grain_ids, argmax_flat, meta


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _all_possible_distances(act_dim: int) -> np.ndarray:
    """
    Return a sorted array of all distinct Euclidean distances that can arise
    from integer (dr, dc) offsets in an act_dim x act_dim window centred at
    (act_dim//2, act_dim//2).

    Example for 17x17: distances include 0, 1, sqrt(2), 2, sqrt(5), ...
    Returns only UNIQUE sorted values.
    """
    c = act_dim // 2
    dists = set()
    for r in range(act_dim):
        for col in range(act_dim):
            d = math.sqrt((r - c) ** 2 + (col - c) ** 2)
            dists.add(round(d, 10))
    return np.array(sorted(dists))


def plot_distance_histogram(
    distances:  np.ndarray,
    weight_tag: str,
    out_path:   Path,
    dpi:        int = 600,
):
    """
    Bar chart where each bar corresponds to exactly one distinct Euclidean
    distance value that can occur in the ACT_DIM x ACT_DIM action window.

    Because distances arise from integer coordinates, they form a discrete set
    (0, 1, sqrt(2), 2, sqrt(5), ...).  Using exact x-positions eliminates the
    empty gaps that appear when uniform bin edges are used.

    Left y-axis  : count (bars)
    Right y-axis : KDE density curve evaluated on a fine grid
    """
    possible = _all_possible_distances(ACT_DIM)   # sorted unique distance values
    max_dist = float(possible.max())

    # Count occurrences at each exact distance (float tolerance for sqrt values)
    counts = np.zeros(len(possible), dtype=np.int64)
    for i, d in enumerate(possible):
        counts[i] = int(np.sum(np.abs(distances - d) < 1e-6))

    # Bar width: 75% of the smallest gap between consecutive distinct values
    gaps      = np.diff(possible)
    bar_width = float(gaps.min()) * 0.75

    fig, ax1 = plt.subplots(figsize=FIGSIZE)

    ax1.bar(possible, counts, width=bar_width,
            color="steelblue", alpha=0.80, edgecolor="white", linewidth=0.3,
            label="Count")
    ax1.set_xlabel("Euclidean Distance From Action Window Center (pixels)", fontsize=FONT_SIZE)
    ax1.set_ylabel(LABEL_COUNT, fontsize=FONT_SIZE)

    # KDE on a fine continuous grid
    ax2   = ax1.twinx()
    kde_x = np.linspace(0, max_dist, 1000)
    kde   = gaussian_kde(distances, bw_method=0.12)
    ax2.plot(kde_x, kde(kde_x), color="crimson", linewidth=1.8, label="KDE")
    ax2.set_ylabel(LABEL_KDE_DENSITY, fontsize=FONT_SIZE, color="crimson")
    ax2.tick_params(axis="y", labelcolor="crimson")
    ax2.set_ylim(bottom=0)

    # Vertical lines: centre (d=0) and mean
    mean_d = float(distances.mean())
    ax1.axvline(0,      color="black",      linewidth=1.0, linestyle="--",
                label="Centre  (d = 0)")
    ax1.axvline(mean_d, color="darkorange", linewidth=1.2, linestyle=":",
                label=f"Mean  d = {mean_d:.2f} px")

    # Combine legends from both axes
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=FONT_SIZE, loc="upper right")

    ax1.set_title(
        f"Argmax action distance from window centre\n"
        f"weights={weight_tag}  |  boundary_window={BOUNDARY_WINDOW}  |"
        f"  act_dim={ACT_DIM}x{ACT_DIM}  |  N={len(distances):,} boundary pixels",
        fontsize=FONT_SIZE,
    )
    ax1.set_xlim(-0.5, max_dist + 0.5)

    # x-ticks at integer distances only (cleaner axis)
    int_dists = possible[np.abs(possible - np.round(possible)) < 1e-6]
    ax1.set_xticks(int_dists)

    plt.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    print(f"  Saved: {out_path.name}")


def plot_spatial_distance_map(
    distances:  np.ndarray,
    pix_rows:   np.ndarray,
    pix_cols:   np.ndarray,
    grain_ids:  np.ndarray,
    weight_tag: str,
    out_path:   Path,
    dpi:        int = 600,
):
    """
    Spatial map: each boundary pixel coloured by its argmax distance from
    the action window centre.  Interior pixels shown as faint grey background.
    """
    max_dist = float(np.sqrt(2) * (ACT_DIM // 2))

    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.imshow(grain_ids, cmap="gray", alpha=0.25, interpolation="nearest",
              origin="upper")
    sc = ax.scatter(
        pix_cols, pix_rows,
        c=distances, cmap="plasma",
        vmin=0, vmax=max_dist,
        s=0.5, linewidths=0,
    )
    cbar = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Argmax Distance From Action Window Center (pixels)", fontsize=FONT_SIZE)
    ax.set_title(
        f"Spatial map of argmax distances\n"
        f"weights={weight_tag}  |  boundary_window={BOUNDARY_WINDOW}  |"
        f"  N={len(distances):,}",
        fontsize=FONT_SIZE,
    )
    ax.set_axis_off()
    plt.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    print(f"  Saved: {out_path.name}")


def plot_action_window_heatmap(
    argmax_flat: np.ndarray,
    weight_tag:  str,
    out_path:    Path,
    dpi:         int = 600,
):
    """
    2D heatmap of how often each cell in the ACT_DIM x ACT_DIM action window
    is selected as the argmax.  Shows which spatial directions are preferred.
    """
    counts  = np.bincount(argmax_flat, minlength=ACT_DIM * ACT_DIM)
    heatmap = counts.reshape(ACT_DIM, ACT_DIM).astype(np.float64)
    heatmap /= heatmap.sum()

    fig, ax = plt.subplots(figsize=FIGSIZE)
    im = ax.imshow(heatmap, cmap="hot", origin="upper", interpolation="nearest")
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(LABEL_SELECTION_FRACTION, fontsize=FONT_SIZE)

    centre = ACT_DIM // 2
    ax.scatter([centre], [centre], marker="+", color="cyan", s=200, linewidths=1.5,
               label=f"Centre ({centre},{centre})")
    ax.legend(fontsize=FONT_SIZE, loc="upper right")
    ax.set_xticks(range(0, ACT_DIM, 2))
    ax.set_yticks(range(0, ACT_DIM, 2))
    ax.set_xlabel(LABEL_ACTION_COLUMN, fontsize=FONT_SIZE)
    ax.set_ylabel(LABEL_ACTION_ROW,    fontsize=FONT_SIZE)
    ax.set_title(
        f"Action window selection heatmap\n"
        f"weights={weight_tag}  |  boundary_window={BOUNDARY_WINDOW}  |"
        f"  N={len(argmax_flat):,}",
        fontsize=FONT_SIZE,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    print(f"  Saved: {out_path.name}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("  q_stat.py  --  argmax distance distribution")
    print("=" * 60)
    print(f"  BOUNDARY_WINDOW : {BOUNDARY_WINDOW}")
    print(f"  ACT_DIM         : {ACT_DIM}x{ACT_DIM}  (centre = {ACT_DIM//2},{ACT_DIM//2})")
    print()

    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")
    set_seed(SEED)

    # ------------------------------------------------------------------
    # Checkpoint discovery: reuse the most recent existing checkpoint
    # ------------------------------------------------------------------
    existing_run_dir, existing_ckpt = find_latest_checkpoint(RESULT_DIR)

    if existing_ckpt is not None:
        print(f"\n[Checkpoint found] {existing_ckpt}")
        print("  -> Skipping training, loading existing weights.")
        net, ckpt_meta = load_checkpoint(existing_ckpt, device=device)
        out_dir              = existing_run_dir
        weight_tag           = "trained"
        loss_history         = ckpt_meta.get("loss_history", [])
        trained_from_scratch = False
    else:
        print("\n[No checkpoint found]  -> Training from scratch.")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name  = (
            f"bw({BOUNDARY_WINDOW})_obs({OBS_DIM})_act({ACT_DIM})"
            f"_argmax_dist_trained_{timestamp}"
        )
        out_dir   = RESULT_DIR / run_name
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"Results -> {out_dir}\n")
        print("[1/3] Training QNetwork...")
        net, loss_history    = run_training(device, out_dir)
        weight_tag           = "trained"
        trained_from_scratch = True

    print(f"\nResults -> {out_dir}")

    # ------------------------------------------------------------------
    # Compute argmax distances
    # ------------------------------------------------------------------
    print("\n[2/3] Computing argmax distances...")
    distances, pix_rows, pix_cols, grain_ids, argmax_flat, qmeta = \
        compute_argmax_distances(net, device)

    print(f"\n  N boundary pixels : {len(distances):,}")
    print(f"  Mean distance     : {distances.mean():.4f} px")
    print(f"  Median distance   : {float(np.median(distances)):.4f} px")
    print(f"  Std distance      : {distances.std():.4f} px")
    print(f"  % at centre (d=0) : {100*(distances == 0).mean():.2f}%")
    print(f"  % within 1 px     : {100*(distances <= 1.0).mean():.2f}%")
    print(f"  % within 2 px     : {100*(distances <= 2.0).mean():.2f}%")

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------
    print("\n[3/3] Plotting...")
    plot_distance_histogram(
        distances, weight_tag,
        out_path=out_dir / "dist_histogram.png", dpi=DPI,
    )
    plot_spatial_distance_map(
        distances, pix_rows, pix_cols, grain_ids, weight_tag,
        out_path=out_dir / "dist_spatial_map.png", dpi=DPI,
    )
    plot_action_window_heatmap(
        argmax_flat, weight_tag,
        out_path=out_dir / "action_window_heatmap.png", dpi=DPI,
    )

    # Save arrays
    np.savez_compressed(
        out_dir / "argmax_distances.npz",
        distances=distances,
        pix_rows=pix_rows,
        pix_cols=pix_cols,
        argmax_flat=argmax_flat,
        grain_ids=grain_ids,
    )
    print("  Saved: argmax_distances.npz")

    # Config / stats
    config = {
        "script"    : "q_stat.py",
        "run_dir"   : str(out_dir),
        "checkpoint": str(existing_ckpt) if existing_ckpt else "trained_fresh",
        "data": {
            "h5_paths"  : H5_PATHS,
            "n_samples" : N_SAMPLES,
            "seq_idx"   : SEQ_IDX,
            "n_step"    : N_STEP,
            "T_limit"   : T_LIMIT,
        },
        "boundary"  : {"boundary_window": BOUNDARY_WINDOW},
        "network"   : {
            "obs_dim"     : OBS_DIM,
            "act_dim"     : ACT_DIM,
            "mlp_nlinear" : MLP_NLINEAR,
        },
        "training"  : {
            "trained_from_scratch": trained_from_scratch,
            "learning_rate"       : LEARNING_RATE if trained_from_scratch else None,
            "total_budget"        : TOTAL_BUDGET  if trained_from_scratch else None,
            "final_loss"          : round(loss_history[-1], 8) if loss_history else None,
        },
        "qmap"      : qmeta,
        "stats"     : {
            "N"              : int(len(distances)),
            "mean_dist"      : round(float(distances.mean()),              4),
            "median_dist"    : round(float(np.median(distances)),          4),
            "std_dist"       : round(float(distances.std()),               4),
            "pct_at_centre"  : round(float(100*(distances == 0).mean()),   4),
            "pct_within_1px" : round(float(100*(distances <= 1.0).mean()), 4),
            "pct_within_2px" : round(float(100*(distances <= 2.0).mean()), 4),
            "max_possible"   : round(float(np.sqrt(2) * (ACT_DIM // 2)),  4),
        },
        "dpi"       : DPI,
        "seed"      : SEED,
    }
    with open(out_dir / "config.json", "w") as f:
        json.dump(config, f, indent=4)
    print("  Saved: config.json")

    print(f"\n[q_stat.py] Done.  Results in: {out_dir}")


if __name__ == "__main__":
    main()
