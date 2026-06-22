#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
env.py — GrainEnv: Q-PIGEON Grain Growth Environment

Wraps the state extraction and action target computation from the functions package
into a clean RL-style interface. Corresponds to the MDP formulation in the paper:
  - State  s_t : local interfacial energy features around each pixel
  - Action a_t : which neighbor grain ID the center pixel adopts
  - Target Q_t : action label computed from data (pure action accuracy)
"""

import os
import json
import h5py
import numpy as np
import torch
from pathlib import Path

from functions import compute_features, compute_labels, unfold_nd


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int):
    """
    Fix all random seeds for full reproducibility.

    Covers: Python's random module, NumPy, PyTorch (CPU and CUDA).
    Also disables cuDNN non-deterministic algorithms when CUDA is available.

    Parameters
    ----------
    seed : int
    """
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print(f"[set_seed] Global random seed fixed to {seed}")


# ---------------------------------------------------------------------------
# GrainEnv
# ---------------------------------------------------------------------------

class GrainEnv:
    """
    Grain growth environment for Q-PIGEON.

    Parameters
    ----------
    obs_dim : int
        Side length of the local observation window used for state features.
        Default 17 (17x17 patch).
    act_dim : int
        Side length of the local action window (neighbor candidates).
        Default 17 (17x17 patch = 289 discrete actions).
    pad_mode : str
        Padding mode for convolution-style operations ('circular' for PBC).
    pad_value : int
        Padding fill value when pad_mode='constant'.
    device : torch.device
        Compute device.
    """

    def __init__(
        self,
        obs_dim: int = 17,
        act_dim: int = 17,
        pad_mode: str = "circular",
        pad_value: int = -1,
        device: torch.device = torch.device("cpu"),
        boundary_window: int = 7,
    ):
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.pad_mode = pad_mode
        self.pad_value = pad_value
        self.device = device
        # Side length of the square window used to count differing neighbors.
        # Pixels with nonzero count become active (boundary) pixels.
        # Default 7 matches original PRIMME. Larger value → wider boundary zone.
        self.boundary_window = boundary_window

    # ------------------------------------------------------------------
    # State extraction
    # ------------------------------------------------------------------

    def get_state(self, im: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Extract the state representation from a grain ID image.

        Each pixel's state is a flattened obs_dim x obs_dim patch of local
        interfacial energy values (number of different neighbors within a 7x7
        window, unfolded over the obs_dim neighborhood).

        Parameters
        ----------
        im : torch.Tensor, shape (1, 1, H, W)
            Grain ID image for a single time step.

        Returns
        -------
        features : torch.Tensor, shape (N_active, obs_dim^2)
            State features for each active pixel (pixels on grain boundaries
            where the local energy is nonzero).
        indx_use : torch.Tensor, shape (N_active,)
            Flat indices of the active pixels in the flattened image.
        """
        features = compute_features(
            im,
            obs_dim=self.obs_dim,
            pad_mode=self.pad_mode,
            pad_value=self.pad_value,
            boundary_window=self.boundary_window,
        )

        # Keep only boundary pixels (nonzero energy at the center of the patch)
        mid_ix = (np.array(features.shape[1:]) / 2).astype(int)
        ind = tuple([slice(None)]) + tuple(mid_ix)
        indx_use = torch.nonzero(features[ind])[:, 0]
        features = features[indx_use]

        return features, indx_use

    # ------------------------------------------------------------------
    # Action target (Q target, hard label, gamma=0)
    # ------------------------------------------------------------------

    def get_action_target(
        self,
        im_cur: torch.Tensor,
        im_next: torch.Tensor,
        indx_use: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute the hard action target (Q target with gamma=0).

        Produces a normalized label over the act_dim^2 action space indicating
        which neighboring grain ID each pixel actually adopted in im_next.

        Parameters
        ----------
        im_cur  : torch.Tensor, shape (1, 1, H, W) — current frame
        im_next : torch.Tensor, shape (1, 1, H, W) — future frame
        indx_use : torch.Tensor, shape (N_active,)
            Active pixel indices returned by get_state().

        Returns
        -------
        labels : torch.Tensor, shape (N_active, act_dim^2)
            Normalized action target for each active pixel.
        """
        labels = compute_labels(
            im_cur,
            im_next,
            act_dim=self.act_dim,
            pad_mode=self.pad_mode,
            pad_value=self.pad_value,
        )
        labels = labels[indx_use].reshape(-1, self.act_dim ** 2)
        return labels

    # ------------------------------------------------------------------
    # Convenience: grain IDs unfolded (action candidates per pixel)
    # ------------------------------------------------------------------

    def get_action_candidates(
        self, im: torch.Tensor, indx_use: torch.Tensor
    ) -> torch.Tensor:
        """
        Return the act_dim x act_dim neighborhood of grain IDs for each active
        pixel. Used at inference time to map argmax(Q) back to a grain ID.

        Parameters
        ----------
        im : torch.Tensor, shape (1, 1, H, W)
        indx_use : torch.Tensor, shape (N_active,)

        Returns
        -------
        action_features : torch.Tensor, shape (act_dim^2, N_active)
            Grain IDs in the action window for each active pixel.
        """
        action_features = unfold_nd(
            im,
            kernel_size=self.act_dim,
            pad_mode=self.pad_mode,
            pad_value=self.pad_value,
        )[0]
        action_features = action_features[..., indx_use]
        return action_features


# ---------------------------------------------------------------------------
# Dataset helper: load training sequences from .h5 files
# ---------------------------------------------------------------------------

class GrainDataset:
    """
    Loads grain ID image sequences from one or more .h5 training files and
    exposes them as a list of frame sequences ready for environment interaction.

    Parameters
    ----------
    h5_paths : list of str
        Paths to training .h5 files. Each file must contain 'ims_id' dataset
        with shape (N_samples, T, H, W) or (N_samples, T, 1, H, W).
    n_samples : list of int
        Number of samples to load from each file.
    device : torch.device
    """

    def __init__(
        self,
        h5_paths: list,
        n_samples: list,
        device: torch.device = torch.device("cpu"),
    ):
        self.device = device
        self.sequences = []  # list of tensors, each shape (T, 1, H, W)
        self._load(h5_paths, n_samples)

    def _load(self, h5_paths, n_samples):
        for path, n in zip(h5_paths, n_samples):
            with h5py.File(path, "r") as f:
                raw = f["ims_id"][:n]  # (N, T, ...) or (N, T, 1, H, W)

            raw = torch.from_numpy(raw).long()  # HDF5 may store as uint16; cast to long for PyTorch compatibility

            # Normalize shape to (N, T, 1, H, W)
            if raw.ndim == 4:
                # (N, T, H, W) -> (N, T, 1, H, W)
                raw = raw.unsqueeze(2)
            elif raw.ndim == 5:
                pass  # already (N, T, 1, H, W)
            else:
                raise ValueError(f"Unexpected ims_id shape {raw.shape} in {path}")

            for i in range(raw.shape[0]):
                self.sequences.append(raw[i])  # (T, 1, H, W)

        print(f"[GrainDataset] Loaded {len(self.sequences)} sequences.")

    def sample_frame_pair(
        self, seq_idx: int, n_step: int, T_limit: int = 30
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Sample a random frame pair (im_cur, im_next) from sequence seq_idx.

        Parameters
        ----------
        seq_idx : int
        n_step : int
            Temporal gap between the two frames (measurement interval).
        T_limit : int
            Cap on the number of frames used (avoids very late-stage frames).

        Returns
        -------
        im_cur  : torch.Tensor, shape (1, 1, H, W) — current frame
        im_next : torch.Tensor, shape (1, 1, H, W) — future frame (n_step ahead)
        """
        seq = self.sequences[seq_idx]
        T_full = seq.shape[0]
        T_use = min(T_full, T_limit)

        max_start = T_use - 1 - n_step
        if max_start < 0:
            raise ValueError(
                f"Sequence {seq_idx} too short: T_use={T_use}, n_step={n_step}"
            )

        # torch.randint respects the global seed set by torch.manual_seed()
        t = int(torch.randint(0, max_start + 1, (1,)).item())
        im_cur = seq[t : t + 1].to(self.device)
        im_next = seq[t + n_step : t + n_step + 1].to(self.device)
        return im_cur, im_next

    def __len__(self):
        return len(self.sequences)


# ---------------------------------------------------------------------------
# Main: extract and save states for all frame pairs in the training set
# ---------------------------------------------------------------------------

def visualize_env_output(
    grain_ids: np.ndarray,
    features: np.ndarray,
    labels: np.ndarray,
    indx_use: np.ndarray,
    viz_dir: Path,
    obs_dim: int = 17,
    act_dim: int = 17,
    example_flat_idx: np.ndarray = None,
):
    """
    Save separate diagnostic figures for one sequence into viz_dir.

    Files produced
    --------------
    grain_ids.png             : raw microstructure, default matplotlib colormap
    boundary_mask.png         : active (boundary) pixels highlighted in red,
                                overlaid on grayscale grain ID image;
                                example pixel locations marked with blue dots
    pixel_{flat}_feature.png  : state feature patch (obs_dim x obs_dim) for
                                each example pixel, center marked with red cross
    pixel_{flat}_label.png    : Q-target patch (act_dim x act_dim) for
                                each example pixel, center marked with blue cross

    Parameters
    ----------
    grain_ids        : (H, W)               raw grain ID image
    features         : (N_active, obs_dim^2) state features
    labels           : (N_active, act_dim^2) Q targets
    indx_use         : (N_active,)           flat indices of active pixels
    viz_dir          : directory to save all figures for this sequence
    obs_dim          : observation window side length
    act_dim          : action window side length
    example_flat_idx : pre-sampled indices into indx_use (shape: (n_example,))
                       sampled externally so the same indices appear in config.json
    """
    import matplotlib.pyplot as plt
    from plot_style import DPI, FIGSIZE, FONT_SIZE, apply_matplotlib_style

    apply_matplotlib_style(plt)

    viz_dir.mkdir(parents=True, exist_ok=True)

    H, W = grain_ids.shape
    N_active = len(indx_use)
    ctr_obs = obs_dim // 2
    ctr_act = act_dim // 2

    # Build 2D boundary mask
    boundary_mask = np.zeros(H * W, dtype=np.float32)
    boundary_mask[indx_use] = 1.0
    boundary_mask = boundary_mask.reshape(H, W)

    # example_flat_idx is pre-sampled by the caller (main) for config consistency
    assert example_flat_idx is not None, "example_flat_idx must be provided"

    # ---- Figure 1: Grain ID map ----
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.imshow(grain_ids, interpolation="nearest")   # default matplotlib colormap
    ax.set_title(f"Grain IDs ({H} x {W})", fontsize=FONT_SIZE)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(viz_dir / "grain_ids.png", dpi=DPI)
    plt.close(fig)

    # ---- Figure 2: Boundary mask (black background, white boundary, red dots) ----
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.imshow(boundary_mask, cmap="gray", interpolation="nearest", vmin=0, vmax=1)
    # Mark example pixels with red dots
    for k in example_flat_idx:
        flat = int(indx_use[k])
        row_px, col_px = divmod(flat, W)
        ax.plot(col_px, row_px, "r.", markersize=6)
    ax.set_title(
        f"Active (boundary) pixels\n"
        f"{N_active}/{H*W} active  ({100*N_active/(H*W):.1f}%)  --  "
        f"red dots = example pixels",
        fontsize=FONT_SIZE,
    )
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(viz_dir / "boundary_mask.png", dpi=DPI)
    plt.close(fig)

    # ---- Figures 3+: Per-pixel feature + label side-by-side ----
    for k in example_flat_idx:
        flat = int(indx_use[k])
        row_px, col_px = divmod(flat, W)

        feat_patch  = features[k].reshape(obs_dim, obs_dim)
        label_patch = labels[k].reshape(act_dim, act_dim)

        fig, axes = plt.subplots(1, 2, figsize=FIGSIZE)

        # Left: state feature
        im0 = axes[0].imshow(feat_patch, cmap="viridis", interpolation="nearest")
        axes[0].plot(ctr_obs, ctr_obs, "r+", markersize=10, markeredgewidth=1.5)
        plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
        axes[0].set_title(
            f"State feature\nobs: {obs_dim}x{obs_dim}  |  red+ = center",
            fontsize=FONT_SIZE,
        )
        axes[0].axis("off")

        # Right: Q-target label
        im1 = axes[1].imshow(label_patch, cmap="hot", interpolation="nearest")
        axes[1].plot(ctr_act, ctr_act, "b+", markersize=10, markeredgewidth=1.5)
        plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
        axes[1].set_title(
            f"Q-target (action label)\nact: {act_dim}x{act_dim}  |  blue+ = center",
            fontsize=FONT_SIZE,
        )
        axes[1].axis("off")

        fig.suptitle(f"Pixel ({row_px}, {col_px}) [flat={flat}]", fontsize=FONT_SIZE)
        plt.tight_layout()
        plt.savefig(
            viz_dir / f"pixel_{flat}.png", dpi=DPI
        )
        plt.close(fig)

    print(f"  [viz] Saved {2 + len(example_flat_idx)} figures to: {viz_dir}")


def main():
    # ---- Config ----
    DATA_DIR   = Path("./data/training_data")
    RESULT_DIR = Path("./data/result/env")

    H5_PATHS        = [str(DATA_DIR / "trainset_PF_256_dt6_All.h5")]
    N_SAMPLES       = [5]      # number of sequences to process per h5 file

    OBS_DIM         = 17
    ACT_DIM         = 17
    N_STEP          = 1        # temporal gap: im_next = im_cur + N_STEP frames
    T_LIMIT         = 30       # cap on usable frames per sequence
    PAD_MODE        = "circular"
    PAD_VALUE       = -1
    N_EXAMPLE_PIX   = 3        # how many random pixels to visualize per sequence
    SEED            = 42       # global random seed for reproducibility

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[env.py] Using device: {DEVICE}")

    set_seed(SEED)

    # ---- Output folder (named by hyperparams) ----
    run_name = (
        f"obs({OBS_DIM})_act({ACT_DIM})_step({N_STEP})"
        f"_pad({PAD_MODE})_nseq({sum(N_SAMPLES)})"
    )
    out_dir = RESULT_DIR / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[env.py] Saving results to: {out_dir}")

    # ---- Init environment and dataset ----
    env = GrainEnv(
        obs_dim=OBS_DIM,
        act_dim=ACT_DIM,
        pad_mode=PAD_MODE,
        pad_value=PAD_VALUE,
        device=DEVICE,
    )

    dataset = GrainDataset(
        h5_paths=H5_PATHS,
        n_samples=N_SAMPLES,
        device=DEVICE,
    )

    # ---- Run-level config (saved once at out_dir) ----
    run_config = {
        "experiment"  : "env",
        "description" : "GrainEnv state extraction and Q-target label computation",
        "run_name"    : run_name,
        "result_dir"  : str(out_dir),
        "data": {
            "h5_paths"        : H5_PATHS,
            "n_samples"       : N_SAMPLES,
            "total_sequences" : sum(N_SAMPLES),
        },
        "env": {
            "obs_dim"          : OBS_DIM,
            "obs_window_area"  : OBS_DIM ** 2,
            "act_dim"          : ACT_DIM,
            "act_window_area"  : ACT_DIM ** 2,
            "pad_mode"         : PAD_MODE,
            "pad_value"        : PAD_VALUE,
            "label_type"       : "pure_action",
        },
        "frame_sampling": {
            "strategy"            : "fixed_t0",
            "im_cur_frame_index"  : 0,
            "im_next_frame_index" : N_STEP,
            "n_step"              : N_STEP,
            "T_limit"             : T_LIMIT,
            "note"                : "main() always uses frame 0 as im_cur; sample_frame_pair() is random and used during training only",
        },
        "visualization": {
            "n_example_pixels"    : N_EXAMPLE_PIX,
            "example_pixel_source": "np.random.choice(N_active, size=N_EXAMPLE_PIX, replace=False)",
            "random_seed"         : SEED,
            "figures_per_seq"     : ["grain_ids.png", "boundary_mask.png",
                                     f"pixel_{{flat}}.png  x{N_EXAMPLE_PIX}"],
        },
        "compute": {
            "device": str(DEVICE),
            "seed"  : SEED,
        },
    }
    run_config_path = out_dir / "config.json"
    with open(run_config_path, "w") as f:
        json.dump(run_config, f, indent=4)
    print(f"[env.py] Run config saved: {run_config_path}")

    # ---- Extract and save states for each sequence ----
    for seq_idx in range(len(dataset)):
        print(f"\n[Sequence {seq_idx}] Extracting frame pair (n_step={N_STEP})...")

        seq     = dataset.sequences[seq_idx]           # (T, 1, H, W)
        T_full  = int(seq.shape[0])
        H, W    = int(seq.shape[2]), int(seq.shape[3])

        im_cur  = seq[0:1].to(DEVICE)                 # (1, 1, H, W) — frame 0
        im_next = seq[N_STEP:N_STEP + 1].to(DEVICE)   # (1, 1, H, W) — frame N_STEP

        # State features and active pixel indices
        features, indx_use = env.get_state(im_cur)

        # Hard Q-target label (gamma=0)
        labels = env.get_action_target(im_cur, im_next, indx_use)

        # Grain ID image for visualization
        grain_ids = im_cur.squeeze().cpu().numpy()     # (H, W)

        N_active = int(len(indx_use))
        print(f"  grain_ids shape : {grain_ids.shape}")
        print(f"  features shape  : {features.shape}  (N_active x obs_dim^2)")
        print(f"  labels shape    : {labels.shape}    (N_active x act_dim^2)")
        print(f"  active pixels   : {N_active} / {H * W}  ({100 * N_active / (H * W):.1f}%)")

        # Sample example pixels HERE so the same indices go into both the
        # figure and the config json
        example_idx = np.random.choice(N_active, size=N_EXAMPLE_PIX, replace=False)
        example_flat = [int(indx_use[k]) for k in example_idx]

        # Per-sequence subfolder
        seq_dir = out_dir / f"seq{seq_idx:03d}_step{N_STEP}"
        seq_dir.mkdir(parents=True, exist_ok=True)

        # Save data
        npz_path = seq_dir / "data.npz"
        np.savez_compressed(
            npz_path,
            grain_ids=grain_ids,
            features=features.cpu().numpy(),
            labels=labels.cpu().numpy(),
            indx_use=indx_use.cpu().numpy(),
        )
        print(f"  Saved: {npz_path}")

        # Visualize (pass pre-sampled example indices)
        visualize_env_output(
            grain_ids=grain_ids,
            features=features.cpu().numpy(),
            labels=labels.cpu().numpy(),
            indx_use=indx_use.cpu().numpy(),
            viz_dir=seq_dir,
            obs_dim=OBS_DIM,
            act_dim=ACT_DIM,
            example_flat_idx=example_idx,   # pre-sampled, consistent with config
        )

        # Seq-level config (saved inside seq_dir)
        seq_config = {
            "seq_idx"               : seq_idx,
            "seq_dir"               : str(seq_dir),
            "data": {
                "seq_total_frames"  : T_full,
                "image_shape_HW"    : [H, W],
                "total_pixels"      : H * W,
            },
            "frame_sampling": {
                "im_cur_frame_index"  : 0,
                "im_next_frame_index" : N_STEP,
            },
            "active_pixels": {
                "n_active"           : N_active,
                "total_pixels"       : H * W,
                "active_ratio"       : round(N_active / (H * W), 6),
            },
            "features": {
                "shape"              : list(features.shape),
                "dtype"              : str(features.dtype),
            },
            "labels": {
                "shape"              : list(labels.shape),
                "dtype"              : str(labels.dtype),
            },
            "visualization": {
                "n_example_pixels"         : N_EXAMPLE_PIX,
                "example_pixel_flat_indices": example_flat,
                "example_pixel_row_col"    : [divmod(f, W) for f in example_flat],
            },
        }
        seq_config_path = seq_dir / "config.json"
        with open(seq_config_path, "w") as f:
            json.dump(seq_config, f, indent=4)
        print(f"  Seq config saved: {seq_config_path}")

    print("\n[env.py] Done.")


if __name__ == "__main__":
    main()
