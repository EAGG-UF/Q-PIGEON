#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train.py — Training entry point for Q-PIGEON.

Replaces the original train_primme() in PRIMME.py.

Responsibilities:
    - Hyperparameter configuration
    - Module initialisation (GrainDataset, GrainEnv, QNetwork, QAgent)
    - Training loop with per-epoch loss tracking
    - Checkpoint saving (every SAVE_EVERY epochs + final)
    - config.json and loss_history.json persistence

Output layout:
    ./data/result/train/<run_name>/
        config.json          — full hyperparameter record + timestamp
        loss_history.json    — list of per-epoch mean losses
        checkpoints/
            epoch_010.pt     — periodic checkpoint
            final.pt         — end-of-training checkpoint
"""

import os
import sys
import json
import random
import numpy as np
import torch
from datetime import datetime
from pathlib import Path
from tqdm import tqdm

from network import QNetwork, save_checkpoint
from agent import QAgent
from env import GrainEnv, GrainDataset
from plot_style import (
    DPI,
    FIGSIZE,
    LABEL_EPOCH,
    LABEL_MEAN_MSE_LOSS,
    apply_matplotlib_style,
    savefig,
)


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    """Fix all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print(f"[set_seed] Seed fixed to {seed}")


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(
    h5_paths:             list[str],
    n_samples:            list[int],
    total_budget:         int   = 100,
    n_step:               int   = 1,
    total_pixels_per_seq: int   = 60000,
    batch_size:           int   = 5000,
    T_limit:              int   = 30,
    obs_dim:              int   = 17,
    act_dim:              int   = 17,
    mlp_nlinear:          int   = 2,
    learning_rate:        float = 5e-5,
    pad_mode:             str   = "circular",
    pad_value:            int   = -1,
    save_every:           int   = 10,
    result_dir:           str   = "./data/result/train",
    seed:                 int   = 42,
    device:               torch.device | None = None,
    filter_zero_labels:   bool  = False,
) -> Path:
    """
    Full training run for Q-PIGEON.

    Matches the original PRIMME train_primme() / train() logic on all axes:

    Outer loop — epoch budget (matches PRIMME total_budget):
        n_epochs = max(1, total_budget // total_seqs)
        Enforces episode * n_sequences = total_budget (constant).

    Inner loop — pixel budget per sequence (matches PRIMME total_pixels_per_seq):
        n_updates_per_seq = ceil(total_pixels_per_seq / batch_size)
        Each update draws a fresh random frame pair and trains on batch_size
        randomly sub-sampled active pixels, keeping the total pixel exposure
        per sequence constant regardless of how many active pixels exist.

    Rollout supervision (n_step):
        agent.update() rolls out n_step steps under the model's own policy
        before computing labels against im_next. This keeps the training
        rollout speed consistent with the data generation interval.
        Matches PRIMME's n_step[1] = n_step[0].

    Parameters
    ----------
    h5_paths             : list of paths to training .h5 files
    n_samples            : number of sequences to load from each h5 file
    total_budget         : target for epoch * total_seqs (PRIMME total_budget=100)
    n_step               : frame pair temporal gap = rollout steps (PRIMME n_step[0]=n_step[1])
    total_pixels_per_seq : pixel budget per sequence per epoch; controls
                           n_updates_per_seq = ceil(total_pixels_per_seq / batch_size)
    batch_size           : active pixels sub-sampled per update (PRIMME batch_size=5000)
    T_limit              : cap on usable frames per sequence
    obs_dim              : observation window side length
    act_dim              : action window side length
    mlp_nlinear          : number of linear layers in the MLP head
    learning_rate        : Adam learning rate
    pad_mode             : padding mode ('circular' for periodic boundary conditions)
    pad_value            : padding fill value when pad_mode='constant'
    save_every           : save a checkpoint every this many epochs
    result_dir           : root output directory
    seed                 : global random seed
    device               : torch device (auto-detected if None)
    filter_zero_labels   : if True, pixels with all-zero labels are excluded from
                           the loss computation in each update step. Prevents
                           corrupted gradients caused by rollout drift in n_step>1
                           training. Default: False (matches original PRIMME behaviour).

    Returns
    -------
    out_dir : Path
        Directory where all results were saved.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[train] Device: {device}")
    set_seed(seed)

    # ---- Derive loop counts from budget hyperparameters ----
    import math
    total_seqs        = sum(n_samples)
    n_epochs          = max(1, total_budget // total_seqs)
    n_updates_per_seq = math.ceil(total_pixels_per_seq / batch_size)

    print(
        f"[train] Outer budget : n_epochs = max(1, {total_budget} // {total_seqs}) = {n_epochs}"
    )
    print(
        f"[train] Pixel budget : n_updates_per_seq = ceil({total_pixels_per_seq} / {batch_size}) = {n_updates_per_seq}"
    )
    print(
        f"[train] Total gradient steps = {n_epochs} epochs × {total_seqs} seqs × {n_updates_per_seq} updates = "
        f"{n_epochs * total_seqs * n_updates_per_seq}"
    )

    # ---- Run name and output directory ----
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = (
        f"obs({obs_dim})_act({act_dim})_mlpL({mlp_nlinear})"
        f"_lr({learning_rate:.0e})_budget({total_budget})"
        f"_step({n_step})_pix({total_pixels_per_seq})_bs({batch_size})"
        f"_nseq({total_seqs})_{timestamp}"
    )
    out_dir  = Path(result_dir) / run_name
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    print(f"[train] Results → {out_dir}")

    # ---- Module initialisation ----
    dataset = GrainDataset(h5_paths=h5_paths, n_samples=n_samples, device=device)
    env     = GrainEnv(
        obs_dim=obs_dim, act_dim=act_dim,
        pad_mode=pad_mode, pad_value=pad_value, device=device,
    )
    net = QNetwork(
        obs_dim=obs_dim, act_dim=act_dim,
        num_dims=2, mlp_nlinear=mlp_nlinear,
    ).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate)
    agent = QAgent(network=net, env=env, optimizer=optimizer, device=device)

    total_params = sum(p.numel() for p in net.parameters())
    print(f"[train] QNetwork parameters: {total_params:,}")

    # ---- Config ----
    config = {
        "experiment"  : "train",
        "run_name"    : run_name,
        "timestamp"   : timestamp,
        "result_dir"  : str(out_dir),
        "data": {
            "h5_paths"        : h5_paths,
            "n_samples"       : n_samples,
            "total_sequences" : total_seqs,
        },
        "env": {
            "obs_dim"   : obs_dim,
            "act_dim"   : act_dim,
            "pad_mode"  : pad_mode,
            "pad_value" : pad_value,
        },
        "network": {
            "obs_dim"      : obs_dim,
            "act_dim"      : act_dim,
            "num_dims"     : 2,
            "mlp_nlinear"  : mlp_nlinear,
            "total_params" : total_params,
        },
        "training": {
            "learning_rate"        : learning_rate,
            "total_budget"         : total_budget,
            "n_epochs"             : n_epochs,
            "n_step"               : n_step,
            "total_pixels_per_seq" : total_pixels_per_seq,
            "batch_size"           : batch_size,
            "n_updates_per_seq"    : n_updates_per_seq,
            "T_limit"              : T_limit,
            "save_every"           : save_every,
            "filter_zero_labels"   : filter_zero_labels,
        },
        "compute": {
            "device": str(device),
            "seed"  : seed,
        },
    }
    config_path = out_dir / "config.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=4)
    print(f"[train] Config saved: {config_path}")

    # ---- Training loop ----
    loss_history: list[float] = []
    seq_indices = list(range(len(dataset)))

    for epoch in tqdm(range(1, n_epochs + 1), desc="Epochs"):
        # Shuffle sequence order each epoch (matches original PRIMME behaviour)
        random.shuffle(seq_indices)
        epoch_losses: list[float] = []

        for seq_idx in seq_indices:
            # Inner loop: n_updates_per_seq = ceil(total_pixels_per_seq / batch_size)
            # Each iteration draws a fresh random frame pair from the same sequence.
            # Keeps total pixel exposure per sequence constant across training.
            # Matches PRIMME's n_updates = ceil(total_pixels_per_seq / batch_size).
            for _ in range(n_updates_per_seq):
                im_cur, im_next = dataset.sample_frame_pair(
                    seq_idx=seq_idx, n_step=n_step, T_limit=T_limit
                )
                loss_val = agent.update(
                    im_cur, im_next,
                    n_step=n_step,
                    batch_size=batch_size,
                    filter_zero_labels=filter_zero_labels,
                )
                epoch_losses.append(loss_val)

        epoch_mean_loss = float(np.mean(epoch_losses))
        loss_history.append(epoch_mean_loss)

        tqdm.write(
            f"  Epoch {epoch:4d}/{n_epochs}  "
            f"mean_loss={epoch_mean_loss:.6f}  "
            f"(over {len(epoch_losses)} sequences)"
        )

        # Periodic checkpoint
        if epoch % save_every == 0:
            ckpt_path = ckpt_dir / f"epoch_{epoch:04d}.pt"
            save_checkpoint(
                net, ckpt_path,
                extra_dict={
                    "epoch"               : epoch,
                    "loss_history"        : loss_history,
                    "optimizer_state_dict": optimizer.state_dict(),
                    "train_config"        : config,  # distinct from net "config"
                },
            )

    # ---- Final checkpoint ----
    final_path = ckpt_dir / "final.pt"
    save_checkpoint(
        net, final_path,
        extra_dict={
            "epoch"               : n_epochs,
            "loss_history"        : loss_history,
            "optimizer_state_dict": optimizer.state_dict(),
            "train_config"        : config,  # distinct from net "config"
        },
    )
    print(f"[train] Final checkpoint saved: {final_path}")

    # ---- Loss history JSON ----
    loss_path = out_dir / "loss_history.json"
    with open(loss_path, "w") as f:
        json.dump({"loss_history": loss_history}, f, indent=4)
    print(f"[train] Loss history saved: {loss_path}")

    print(f"[train] Done. Final mean loss: {loss_history[-1]:.6f}")
    return out_dir


# ---------------------------------------------------------------------------
# Loss curve visualisation (saved alongside results)
# ---------------------------------------------------------------------------

def plot_loss(loss_history: list[float], out_dir: Path) -> None:
    """
    Save a loss curve plot to out_dir/loss_curve.png.

    Parameters
    ----------
    loss_history : list of per-epoch mean losses
    out_dir      : directory to save the figure
    """
    import matplotlib.pyplot as plt
    apply_matplotlib_style(plt)

    epochs = list(range(1, len(loss_history) + 1))

    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(epochs, loss_history, "-o", markersize=3, linewidth=1.2, label="train loss")
    ax.set_xlabel(LABEL_EPOCH)
    ax.set_ylabel(LABEL_MEAN_MSE_LOSS)
    ax.set_title("Q-PIGEON Training Loss")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    save_path = out_dir / "loss_curve.png"
    savefig(plt, save_path)
    plt.close(fig)
    print(f"[plot_loss] Saved: {save_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # ---- Hyperparameters (edit here to run experiments) ----
    H5_PATHS      = ["./data/training_data/trainset_PF_512_dt6_All.h5"]
    N_SAMPLES     = [5]        # sequences per h5 file

    # Budget hyperparameters (both enforce constant total exposure)
    TOTAL_BUDGET         = 100    # epoch * total_seqs = constant  (PRIMME total_budget)
    TOTAL_PIXELS_PER_SEQ = 60000  # pixel budget per seq per epoch (PRIMME total_pixels_per_seq)
    BATCH_SIZE           = 5000   # active pixels per update       (PRIMME batch_size)

    N_STEP        = 1      # frame gap = rollout steps
    T_LIMIT       = 30
    OBS_DIM       = 17
    ACT_DIM       = 17
    MLP_NLINEAR   = 2
    LEARNING_RATE = 5e-5
    PAD_MODE      = "circular"
    PAD_VALUE     = -1
    SAVE_EVERY    = 10
    RESULT_DIR    = "./data/result/train"
    SEED          = 40
    # ---------------------------------------------------------------

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = train(
        h5_paths             = H5_PATHS,
        n_samples            = N_SAMPLES,
        total_budget         = TOTAL_BUDGET,
        n_step               = N_STEP,
        total_pixels_per_seq = TOTAL_PIXELS_PER_SEQ,
        batch_size           = BATCH_SIZE,
        T_limit              = T_LIMIT,
        obs_dim              = OBS_DIM,
        act_dim              = ACT_DIM,
        mlp_nlinear          = MLP_NLINEAR,
        learning_rate        = LEARNING_RATE,
        pad_mode             = PAD_MODE,
        pad_value            = PAD_VALUE,
        save_every           = SAVE_EVERY,
        result_dir           = RESULT_DIR,
        seed                 = SEED,
        device               = DEVICE,
    )

    # Load loss history and plot
    loss_path = out_dir / "loss_history.json"
    with open(loss_path) as f:
        loss_data = json.load(f)
    plot_loss(loss_data["loss_history"], out_dir)
