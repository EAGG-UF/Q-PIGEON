#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
network.py — QNetwork: Neural network for Q-PIGEON

Encapsulates the forward pass of the Q-value network.
Architecture is faithfully ported from the PRIMME class in PRIMME.py.

Responsibilities:
    - Given input features -> output Q-values
    - No training logic, no data loading, no simulation

MDP role:
    Input  : features,  shape (N, obs_dim^2)   — one row per active pixel
    Output : q_values,  shape (N, act_dim^2)   — Q-value for each candidate action
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path


# ---------------------------------------------------------------------------
# QNetwork
# ---------------------------------------------------------------------------

class QNetwork(nn.Module):
    """
    Q-value network for grain growth action prediction.

    Architecture (ported from PRIMME.py, backbone unchanged):
        Linear(obs_dim^2 -> 1764)  + ReLU + Dropout(0.25) + BatchNorm1d
        Linear(1764 -> 882)        + ReLU + Dropout(0.25) + BatchNorm1d
        Linear(882  -> 441)        + ReLU + Dropout(0.25) + BatchNorm1d
        Linear(441  -> act_dim^2)
        MLP head: mlp_nlinear × Linear(act_dim^2 -> act_dim^2) with ReLU between layers
        ReLU on final output

    Parameters
    ----------
    obs_dim : int
        Side length of the observation window. Default: 17.
        Network input size = obs_dim^2.
    act_dim : int
        Side length of the action window. Default: 17.
        Network output size = act_dim^2.
    num_dims : int
        Spatial dimensionality of the grain image (2 or 3). Default: 2.
        Used only to compute obs_dim^num_dims and act_dim^num_dims.
    mlp_nlinear : int
        Number of Linear layers in the MLP head appended after the backbone.
        0 means no MLP head (Identity). Default: 2.
    """

    def __init__(
        self,
        obs_dim: int = 17,
        act_dim: int = 17,
        num_dims: int = 2,
        mlp_nlinear: int = 2,
    ):
        super().__init__()

        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.num_dims = num_dims
        self.mlp_nlinear = int(mlp_nlinear)

        # Input / output feature sizes
        in_features = obs_dim ** num_dims   # e.g. 17^2 = 289
        out_features = act_dim ** num_dims  # e.g. 17^2 = 289

        # ---- Backbone: 4 fully-connected layers (matches PRIMME.py exactly) ----
        self.f1 = nn.Linear(in_features,  21 * 21 * 4)   # -> 1764
        self.f2 = nn.Linear(21 * 21 * 4,  21 * 21 * 2)   # -> 882
        self.f3 = nn.Linear(21 * 21 * 2,  21 * 21)       # -> 441
        self.f4 = nn.Linear(21 * 21,       out_features)  # -> act_dim^2

        # Regularisation layers (applied after each of f1, f2, f3)
        self.dropout = nn.Dropout(p=0.25)
        self.bn1 = nn.BatchNorm1d(21 * 21 * 4)
        self.bn2 = nn.BatchNorm1d(21 * 21 * 2)
        self.bn3 = nn.BatchNorm1d(21 * 21)

        # ---- MLP head ----
        self.mlp = self._build_mlp(self.mlp_nlinear, hidden=out_features)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_mlp(n_linear: int, hidden: int) -> nn.Module:
        """
        Build a small MLP with n_linear Linear(hidden->hidden) layers.
        ReLU is inserted between layers but NOT after the last one.
        n_linear <= 0 returns nn.Identity (no-op).
        """
        if n_linear <= 0:
            return nn.Identity()

        layers = []
        for i in range(n_linear):
            layers.append(nn.Linear(hidden, hidden))
            if i < n_linear - 1:
                layers.append(nn.ReLU())
        return nn.Sequential(*layers)

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Compute Q-values for a batch of active pixels.

        Parameters
        ----------
        features : torch.Tensor, shape (N, obs_dim^2) or (N, obs_dim, obs_dim)
            Observation features for N active pixels.
            Both flat and 2-D patch formats are accepted; the method flattens
            automatically. GrainEnv.get_state() returns (N, obs_dim, obs_dim).

        Returns
        -------
        q_values : torch.Tensor, shape (N, act_dim^2)
            Q-value for each of the act_dim^2 candidate actions per pixel.
        """
        # Flatten spatial dims if features come in as (N, obs_dim, obs_dim)
        # get_state() returns (N, obs_dim, obs_dim); we need (N, obs_dim^2)
        if features.dim() == 3:
            features = features.flatten(start_dim=1)  # (N, obs_dim^2)

        # Backbone
        x = F.relu(self.f1(features))   # (N, 1764)
        x = self.dropout(x)
        x = self.bn1(x)

        x = F.relu(self.f2(x))          # (N, 882)
        x = self.dropout(x)
        x = self.bn2(x)

        x = F.relu(self.f3(x))          # (N, 441)
        x = self.dropout(x)
        x = self.bn3(x)

        x = self.f4(x)                  # (N, act_dim^2)

        # MLP head (acts on act_dim^2 space)
        x = self.mlp(x)                 # (N, act_dim^2)

        # Final activation: Q-values are non-negative (matches original ReLU)
        q_values = torch.relu(x)        # (N, act_dim^2)

        return q_values

    # ------------------------------------------------------------------
    # Config dict (used for checkpoint serialisation)
    # ------------------------------------------------------------------

    def get_config(self) -> dict:
        """Return constructor kwargs so the network can be rebuilt from a checkpoint."""
        return {
            "obs_dim":     self.obs_dim,
            "act_dim":     self.act_dim,
            "num_dims":    self.num_dims,
            "mlp_nlinear": self.mlp_nlinear,
        }


# ---------------------------------------------------------------------------
# Checkpoint utilities
# ---------------------------------------------------------------------------

def save_checkpoint(
    net: QNetwork,
    path: str | Path,
    extra_dict: dict | None = None,
) -> None:
    """
    Save a QNetwork checkpoint to disk.

    The file contains:
        - "config"           : constructor kwargs (used to rebuild the network)
        - "model_state_dict" : network weights
        - any keys from extra_dict (e.g. epoch, loss_history)

    Parameters
    ----------
    net : QNetwork
    path : str or Path
        Destination file path (e.g. 'checkpoints/epoch_010.pt').
    extra_dict : dict, optional
        Additional metadata to store alongside the weights.
    """
    payload = {
        "config":           net.get_config(),
        "model_state_dict": net.state_dict(),
    }
    if extra_dict:
        payload.update(extra_dict)

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    print(f"[save_checkpoint] Saved to {path}")


def load_checkpoint(
    path: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[QNetwork, dict]:
    """
    Load a QNetwork from a checkpoint file.

    Rebuilds the network from the stored config, loads the weights,
    and moves the network to the requested device.

    Parameters
    ----------
    path : str or Path
    device : torch.device or str

    Returns
    -------
    net : QNetwork
        Network with weights loaded and set to eval mode.
    meta : dict
        Everything in the checkpoint except 'model_state_dict'
        (includes 'config' plus any extra metadata saved alongside).
    """
    payload = torch.load(path, map_location=device)

    config = payload["config"]
    net = QNetwork(**config).to(device)
    net.load_state_dict(payload["model_state_dict"])
    net.eval()

    meta = {k: v for k, v in payload.items() if k != "model_state_dict"}
    print(f"[load_checkpoint] Loaded from {path}  |  config={config}")
    return net, meta


# ---------------------------------------------------------------------------
# Unit test  (python network.py)
# ---------------------------------------------------------------------------

def main():
    """
    Integration smoke test for QNetwork.

    Steps
    -----
    1. Load one sequence from the training h5 file via GrainDataset.
    2. Sample a real frame pair (im_cur, im_next) via GrainDataset.sample_frame_pair().
    3. Extract state features and active pixel indices via GrainEnv.get_state().
    4. Run QNetwork.forward() on the real features (random weights OR loaded checkpoint).
    5. Verify output shapes and value range.
    6. Save a checkpoint and reload it; confirm outputs are identical.
    7. Write all results + config to  ./data/result/network/<run_name>/
       - config.json        : all hyperparameters and results summary
       - checkpoints/       : network checkpoint

    CLI options
    -----------
    --ckpt  PATH   Load weights from this .pt checkpoint instead of random init.
                   Default: None (random initialisation).
    """
    import sys
    import time
    import json
    import numpy as np
    from pathlib import Path

    # Lazy imports so the file can be syntax-checked without these packages
    sys.path.insert(0, str(Path(__file__).parent))  # make sure env/functions are importable
    from env import GrainEnv, GrainDataset, set_seed

    # Auto-detect the latest final.pt under ./data/result/train/.
    # Returns None if no training run exists yet (falls back to random init).
    def _find_latest_ckpt(train_dir="./data/result/train"):
        train_root = Path(train_dir)
        if not train_root.exists():
            return None
        run_dirs = sorted(
            [d for d in train_root.iterdir() if d.is_dir()],
            key=lambda d: d.stat().st_mtime,
        )
        for d in reversed(run_dirs):
            ckpt = d / "checkpoints" / "final.pt"
            if ckpt.exists():
                return ckpt
        return None

    # -----------------------------------------------------------------------
    # Toggle: set to True  → load the latest trained checkpoint (if found)
    #         set to False → always use randomly initialised weights
    # -----------------------------------------------------------------------
    USE_TRAINED_WEIGHTS = False
    # -----------------------------------------------------------------------

    CKPT_PATH = _find_latest_ckpt() if USE_TRAINED_WEIGHTS else None
    if not USE_TRAINED_WEIGHTS:
        print("[network.py main] USE_TRAINED_WEIGHTS=False — using random initialisation.")
    elif CKPT_PATH is not None:
        print(f"[network.py main] Found checkpoint: {CKPT_PATH}")
    else:
        print("[network.py main] No checkpoint found — using random initialisation.")

    # ---- Config ----
    OBS_DIM     = 17
    ACT_DIM     = 17
    MLP_NLINEAR = 2
    N_STEP      = 1
    T_LIMIT     = 30
    PAD_MODE    = "circular"
    PAD_VALUE   = -1
    SEED        = 42
    N_SAMPLES   = [1]   # load a single sequence for the test
    H5_PATHS    = ["./data/training_data/trainset_PF_512_dt6_All.h5"]
    RESULT_DIR  = Path("./data/result/network")

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[network.py main] Device: {DEVICE}")

    set_seed(SEED)

    # Label used in figure titles and output folder name
    weight_tag = "trained" if CKPT_PATH is not None else "untrained"

    # ---- Output folder ----
    run_name = (
        f"obs({OBS_DIM})_act({ACT_DIM})_mlpL({MLP_NLINEAR})"
        f"_step({N_STEP})_pad({PAD_MODE})_{weight_tag}"
    )
    out_dir = RESULT_DIR / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    print(f"[network.py main] Results will be saved to: {out_dir}")

    # ---- 1. Load data ----
    print("\n[1/6] Loading training data via GrainDataset...")
    dataset = GrainDataset(h5_paths=H5_PATHS, n_samples=N_SAMPLES, device=DEVICE)

    # ---- 2. Sample a real frame pair ----
    print("[2/6] Sampling frame pair from sequence 0...")
    im_cur, im_next = dataset.sample_frame_pair(seq_idx=0, n_step=N_STEP, T_limit=T_LIMIT)
    H = int(im_cur.shape[2])
    W = int(im_cur.shape[3])
    print(f"  im_cur  shape: {tuple(im_cur.shape)}  dtype: {im_cur.dtype}")
    print(f"  im_next shape: {tuple(im_next.shape)}  dtype: {im_next.dtype}")

    # ---- 3. Extract state features via GrainEnv ----
    print("[3/6] Extracting state features via GrainEnv...")
    env = GrainEnv(
        obs_dim=OBS_DIM, act_dim=ACT_DIM,
        pad_mode=PAD_MODE, pad_value=PAD_VALUE, device=DEVICE,
    )
    features, indx_use = env.get_state(im_cur)
    N_active = int(features.shape[0])
    print(f"  features shape : {tuple(features.shape)}  (N_active x obs_dim^2)")
    print(f"  active pixels  : {N_active} / {H * W}  ({100 * N_active / (H * W):.1f}%)")

    # ---- 4. QNetwork forward pass ----
    print("[4/6] Running QNetwork.forward() on real features...")
    if CKPT_PATH is not None:
        print(f"  Loading weights from: {CKPT_PATH}")
        net, ckpt_meta = load_checkpoint(CKPT_PATH, device=DEVICE)
        # Override dims from checkpoint config for consistency
        net_cfg = ckpt_meta["config"]
        OBS_DIM     = net_cfg["obs_dim"]
        ACT_DIM     = net_cfg["act_dim"]
        MLP_NLINEAR = net_cfg["mlp_nlinear"]
        print(f"  Checkpoint config: {net_cfg}")
    else:
        print("  Using randomly initialised weights.")
        net = QNetwork(
            obs_dim=OBS_DIM, act_dim=ACT_DIM,
            num_dims=2, mlp_nlinear=MLP_NLINEAR,
        ).to(DEVICE)

    total_params = sum(p.numel() for p in net.parameters())
    print(f"  Total parameters: {total_params:,}")

    net.train()   # BatchNorm requires > 1 sample; N_active is typically thousands
    t0 = time.perf_counter()
    q_values = net(features)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    print(f"  q_values shape : {tuple(q_values.shape)}  (expected ({N_active}, {ACT_DIM**2}))")
    # Stats are computed only over boundary pixels (interior pixels are excluded)
    print(f"  q_values min   : {q_values.min().item():.6f}  [boundary pixels only]")
    print(f"  q_values max   : {q_values.max().item():.6f}  [boundary pixels only]")
    print(f"  q_values mean  : {q_values.mean().item():.6f}  [boundary pixels only]")
    print(f"  Elapsed        : {elapsed_ms:.2f} ms")

    # ---- 5. Assertions ----
    print("[5/6] Running assertions...")
    assert q_values.shape == (N_active, ACT_DIM ** 2), \
        f"Shape mismatch: got {q_values.shape}"
    assert q_values.min().item() >= 0.0, \
        "Q-values must be non-negative (final ReLU violated)"
    print("  All assertions passed.")

    # ---- 6. Visualization ----
    print("[6/7] Generating visualizations...")
    import matplotlib.pyplot as plt
    from plot_style import DPI, FIGSIZE, FONT_SIZE, LABEL_COUNT, LABEL_Q_VALUE, apply_matplotlib_style

    apply_matplotlib_style(plt)

    N_EXAMPLE_PIX = 3
    q_np      = q_values.detach().cpu().numpy()           # (N_active, act_dim^2)
    feat_np   = features.detach().cpu().numpy()           # (N_active, obs_dim^2) after flatten
    idx_np    = indx_use.cpu().numpy()                    # (N_active,)
    grain_ids = im_cur.squeeze().cpu().numpy()            # (H, W)

    # Sample example pixels (same pattern as env.py)
    example_idx = np.random.choice(N_active, size=N_EXAMPLE_PIX, replace=False)
    example_flat = [int(idx_np[k]) for k in example_idx]

    # ---- Fig 1: Q-value distribution histogram ----
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.hist(q_np.flatten(), bins=100, color="steelblue", edgecolor="none")
    ax.set_xlabel(LABEL_Q_VALUE)
    ax.set_ylabel(LABEL_COUNT)
    ax.set_title(
        f"Q-value distribution ({weight_tag} network)\n"
        f"N_active={N_active}, act_dim={ACT_DIM}  —  "
        f"min={q_np.min():.4f}  max={q_np.max():.4f}  mean={q_np.mean():.4f}",
        fontsize=FONT_SIZE,
    )
    plt.tight_layout()
    plt.savefig(out_dir / "qvalue_distribution.png", dpi=DPI)
    plt.close(fig)
    print("  Saved: qvalue_distribution.png")

    # ---- Fig 2: Max Q-value per pixel projected back onto the grain image ----
    # max Q over actions = how "confident" the network is at each boundary pixel
    q_max_per_pixel = q_np.max(axis=1)                   # (N_active,)
    q_map = np.zeros(H * W, dtype=np.float32)
    q_map[idx_np] = q_max_per_pixel
    q_map = q_map.reshape(H, W)

    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE)
    # Left: raw grain ID map (grayscale)
    axes[0].imshow(grain_ids, cmap="gray", interpolation="nearest")
    axes[0].set_title(f"Grain IDs ({H} x {W})", fontsize=FONT_SIZE)
    axes[0].axis("off")
    # Right: max-Q heatmap (only boundary pixels are nonzero)
    im1 = axes[1].imshow(q_map, cmap="plasma", interpolation="nearest")
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    # Draw an ultra-fine, ultra-light grid that outlines every pixel
    # tick positions sit at pixel edges: -0.5, 0.5, 1.5, ..., W-0.5
    axes[1].set_xticks(np.arange(-0.5, W, 1), minor=True)
    axes[1].set_yticks(np.arange(-0.5, H, 1), minor=True)
    axes[1].tick_params(which="minor", length=0)          # hide tick marks
    axes[1].grid(which="minor", color="white", linewidth=0.15, alpha=0.25)

    axes[1].set_title(
        "Max Q-value per boundary pixel\n(interior pixels = 0)",
        fontsize=FONT_SIZE,
    )
    axes[1].axis("off")
    fig.suptitle(f"QNetwork output — {weight_tag}", fontsize=FONT_SIZE)
    plt.tight_layout()
    plt.savefig(out_dir / "qvalue_map.png", dpi=DPI)
    plt.close(fig)
    print("  Saved: qvalue_map.png")

    # ---- Figs 3+: Per-pixel triple panel (feature | Q-target | Q-value) ----
    # Also need labels for this — compute them now
    labels = env.get_action_target(im_cur, im_next, indx_use)
    label_np = labels.cpu().numpy()                       # (N_active, act_dim^2)

    for k in example_idx:
        flat     = int(idx_np[k])
        row_px, col_px = divmod(flat, W)

        feat_patch  = feat_np[k].reshape(OBS_DIM, OBS_DIM)
        label_patch = label_np[k].reshape(ACT_DIM, ACT_DIM)
        q_patch     = q_np[k].reshape(ACT_DIM, ACT_DIM)
        ctr_obs, ctr_act = OBS_DIM // 2, ACT_DIM // 2

        fig, axes = plt.subplots(1, 3, figsize=FIGSIZE)

        # Panel 1: state feature
        im0 = axes[0].imshow(feat_patch, cmap="viridis", interpolation="nearest")
        axes[0].plot(ctr_obs, ctr_obs, "r+", markersize=10, markeredgewidth=1.5)
        plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
        axes[0].set_title(f"State feature\n{OBS_DIM} x {OBS_DIM} | red+ = center", fontsize=FONT_SIZE)
        axes[0].axis("off")

        # Panel 2: Q-target label (from env)
        im1 = axes[1].imshow(label_patch, cmap="hot", interpolation="nearest")
        axes[1].plot(ctr_act, ctr_act, "b+", markersize=10, markeredgewidth=1.5)
        plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
        axes[1].set_title(f"Q-target (label)\n{ACT_DIM} x {ACT_DIM} | blue+ = center", fontsize=FONT_SIZE)
        axes[1].axis("off")

        # Panel 3: network Q-value output
        im2 = axes[2].imshow(q_patch, cmap="hot", interpolation="nearest")
        axes[2].plot(ctr_act, ctr_act, "b+", markersize=10, markeredgewidth=1.5)
        plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
        axes[2].set_title(f"Q-value (network out)\n{ACT_DIM} x {ACT_DIM} | {weight_tag}", fontsize=FONT_SIZE)
        axes[2].axis("off")

        fig.suptitle(f"Pixel ({row_px}, {col_px}) [flat={flat}]", fontsize=FONT_SIZE)
        plt.tight_layout()
        plt.savefig(out_dir / f"pixel_{flat}.png", dpi=DPI)
        plt.close(fig)
        print(f"  Saved: pixel_{flat}.png")

    print(f"  [viz] Total figures saved: {2 + N_EXAMPLE_PIX}")

    # ---- 7. Checkpoint round-trip ----
    print("[7/7] Checkpoint save → load → forward consistency check...")
    ckpt_path = ckpt_dir / "test_epoch0.pt"
    save_checkpoint(net, ckpt_path, extra_dict={"epoch": 0, "run_name": run_name})

    net2, meta = load_checkpoint(ckpt_path, device=DEVICE)
    net2.train()   # match the original mode for BatchNorm
    with torch.no_grad():
        q_values2 = net2(features)

    outputs_match = bool(torch.allclose(q_values, q_values2, atol=1e-6))
    print(f"  Checkpoint outputs match: {outputs_match}")
    print(f"  Checkpoint meta keys    : {list(meta.keys())}")

    # ---- Save config.json ----
    config = {
        "experiment"  : f"network_smoke_test_{weight_tag}",
        "description" : f"QNetwork forward pass on real grain microstructure data ({weight_tag})",
        "run_name"    : run_name,
        "result_dir"  : str(out_dir),
        "data": {
            "h5_paths"     : H5_PATHS,
            "n_samples"    : N_SAMPLES,
            "seq_idx"      : 0,
            "n_step"       : N_STEP,
            "T_limit"      : T_LIMIT,
            "image_shape"  : [H, W],
        },
        "env": {
            "obs_dim"   : OBS_DIM,
            "act_dim"   : ACT_DIM,
            "pad_mode"  : PAD_MODE,
            "pad_value" : PAD_VALUE,
        },
        "network": {
            "obs_dim"       : OBS_DIM,
            "act_dim"       : ACT_DIM,
            "num_dims"      : 2,
            "mlp_nlinear"   : MLP_NLINEAR,
            "total_params"  : total_params,
        },
        "results": {
            "N_active"               : N_active,
            "active_ratio"           : round(N_active / (H * W), 6),
            "q_values_shape"         : list(q_values.shape),
            # q_np contains only boundary-pixel Q-values (interior pixels excluded)
            "q_values_min"           : round(float(q_np.min()), 6),
            "q_values_max"           : round(float(q_np.max()), 6),
            "q_values_mean"          : round(float(q_np.mean()), 6),
            "forward_ms"             : round(elapsed_ms, 3),
            "checkpoint_outputs_match": outputs_match,
        },
        "visualization": {
            "n_example_pixels"          : N_EXAMPLE_PIX,
            "example_pixel_flat_indices": example_flat,
            "example_pixel_row_col"     : [divmod(f, W) for f in example_flat],
            "figures": [
                "qvalue_distribution.png",
                "qvalue_map.png",
                *[f"pixel_{f}.png" for f in example_flat],
            ],
        },
        "compute": {
            "device" : str(DEVICE),
            "seed"   : SEED,
        },
    }

    config_path = out_dir / "config.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=4)
    print(f"\n[network.py main] Config saved: {config_path}")
    print("[network.py main] Done.")


if __name__ == "__main__":
    main()
