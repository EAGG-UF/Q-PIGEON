#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
agent.py — QAgent: RL agent for Q-PIGEON grain growth simulation.

Bridges network.py (Q-value prediction) and env.py (state/action interface).

Responsibilities:
    - select_action : inference — pick the best action per boundary pixel
    - update        : one gradient step given a real frame pair
    - simulate      : rollout for n steps without gradient updates

Design notes (gamma = 0):
    Labels come directly from data (env.get_action_target).
    No bootstrap, no target network, no replay buffer.
"""

import torch
import torch.nn as nn
from typing import List

from network import QNetwork
from env import GrainEnv


# ---------------------------------------------------------------------------
# QAgent
# ---------------------------------------------------------------------------

class QAgent:
    """
    Q-learning agent for grain growth microstructure evolution.

    Parameters
    ----------
    network   : QNetwork
        The Q-value network (forward pass only; no optimizer inside).
    env       : GrainEnv
        Stateless environment providing state features, action targets,
        and action candidates.
    optimizer : torch.optim.Optimizer
        Built by the caller (train.py) and passed in.
    device    : torch.device
    """

    def __init__(
        self,
        network:   QNetwork,
        env:       GrainEnv,
        optimizer: torch.optim.Optimizer,
        device:    torch.device,
    ):
        self.network   = network
        self.env       = env
        self.optimizer = optimizer
        self.device    = device
        self.loss_fn   = nn.MSELoss()

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def select_action(
        self,
        im_cur:   torch.Tensor,
        features: torch.Tensor | None = None,
        indx_use: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Predict the next grain ID image by choosing the argmax action per pixel.

        When called from update(), features and indx_use are already computed
        for the current rollout frame and are passed in directly — no redundant
        get_state() call is made.  When called from simulate() or externally
        without pre-computed state, get_state() is called once internally.

        Parameters
        ----------
        im_cur   : torch.Tensor, shape (1, 1, H, W)
            Current grain ID image.
        features : torch.Tensor, shape (N_active, obs_dim^2), optional
            Pre-computed state features from get_state(im_cur).
            Must be provided together with indx_use.
        indx_use : torch.Tensor, shape (N_active,), optional
            Pre-computed active pixel indices from get_state(im_cur).
            Must be provided together with features.

        Returns
        -------
        im_next_pred : torch.Tensor, shape (1, 1, H, W)
            Predicted next grain ID image (same dtype as im_cur).
        """
        # If either is missing, compute both from scratch — they must be
        # consistent with each other and with im_cur.
        if features is None or indx_use is None:
            features, indx_use = self.env.get_state(im_cur)

        N = features.shape[0]
        if N == 0:
            # No active pixels — image is fully converged, return as-is
            return im_cur.clone()

        # Q-values: (N, act_dim^2)
        q_values = self.network(features)

        # Best action index per pixel: (N,)
        action_idx = torch.argmax(q_values, dim=1)

        # Candidate grain IDs in the action window: (act_dim^2, N)
        candidates = self.env.get_action_candidates(im_cur, indx_use)

        # Map each pixel's best action back to its grain ID value
        chosen_ids = candidates[action_idx, torch.arange(N, device=self.device)]

        # Apply actions to a copy of the current image
        im_next_pred = im_cur.clone().float()
        im_next_pred.view(-1)[indx_use] = chosen_ids.float()
        im_next_pred = im_next_pred.to(im_cur.dtype)

        return im_next_pred

    # ------------------------------------------------------------------
    # Training step
    # ------------------------------------------------------------------

    def update(
        self,
        im_cur:             torch.Tensor,
        im_next:            torch.Tensor,
        n_step:             int = 1,
        batch_size:         int | None = None,
        filter_zero_labels: bool = False,
    ) -> float:
        """
        Perform one gradient update step given a real (im_cur, im_next) pair.

        Matches the original PRIMME train() logic exactly:

        1. Multi-step rollout supervision (n_step > 1):
           The agent rolls out n_step steps starting from im_cur, each step
           replacing im_cur with the model's own prediction. Labels are
           computed between the *rolled-out* im_cur at the final step and the
           real im_next. This keeps the training rollout speed consistent with
           the data generation interval (n_step frame gap). Matches PRIMME's
           n_step[1] inner loop where im_seq[0] is overwritten with im_cur
           before calling build_labels().

        2. Pixel sub-sampling (batch_size is not None):
           Only a random subset of batch_size active pixels is used to compute
           the MSE loss, matching PRIMME's torch.randperm sub-sampling.

        3. Zero-label filtering (filter_zero_labels=True):
           When n_step > 1, the rolled-out frame may drift from the true
           trajectory. If a boundary pixel's grain_id no longer appears in its
           17x17 neighbour window, its label will be all-zero. Without
           filtering, MSELoss pushes all Q-values toward 0, corrupting the
           training signal and causing the grain area curve to flatten.
           When enabled, pixels whose label sums to zero are removed before
           computing the loss. Batch sub-sampling is then applied to the
           remaining valid pixels only.

        Parameters
        ----------
        im_cur             : torch.Tensor, shape (1, 1, H, W) — current frame
        im_next            : torch.Tensor, shape (1, 1, H, W) — target future frame
        n_step             : int
            Number of model rollout steps before computing the loss. Should
            equal the temporal gap used when sampling frame pairs so that the
            training rollout speed matches the data. Matches PRIMME's n_step[1].
            Default: 1.
        batch_size         : int or None
            If set, only this many randomly selected active pixels are used to
            compute the loss. Matches PRIMME's batch_size=5000 sub-sampling.
            If None, all active pixels are used. Default: None.
        filter_zero_labels : bool
            If True, pixels whose label vector sums to zero are excluded from
            the loss computation. This prevents corrupted training signal caused
            by all-zero labels in multi-step rollouts where the predicted frame
            drifts from the true trajectory. Default: False.

        Returns
        -------
        loss_value : float
            Scalar training loss for this update step.
        """
        self.network.train()

        # Track the rolling current frame — starts at the real im_cur
        im_rolling = im_cur

        # Extract state for the initial frame
        features, indx_use = self.env.get_state(im_rolling)
        N = features.shape[0]
        if N == 0:
            return 0.0

        loss = torch.zeros(1, device=self.device)[0]

        for step in range(n_step):
            # Forward pass: Q-values for the current (possibly rolled-out) frame.
            # features and indx_use are always consistent with im_rolling at this
            # point — they were either extracted from the initial im_cur (step 0)
            # or re-extracted from im_rolling at the end of the previous step.
            q_values = self.network(features)          # (N, act_dim^2)

            if step == n_step - 1:
                # Compute labels BEFORE rolling im_rolling forward.
                # At this point im_rolling, features, and indx_use are all
                # consistent with each other (same frame).
                # This matches PRIMME's order exactly:
                #   im_seq[0] = self.im_cur          ← current rolled frame (pre-action)
                #   labels = build_labels(im_seq, self.indx_use)
                #   self.im_cur = im_next_predicted  ← rollout happens AFTER labels
                labels = self.env.get_action_target(im_rolling, im_next, indx_use)
                # labels shape: (N, act_dim^2)

                # --- Zero-label filtering ---
                # In n_step > 1 rollouts the predicted frame may drift from the
                # true trajectory.  A boundary pixel whose grain_id no longer
                # appears in its 17x17 neighbour window gets an all-zero label.
                # Keeping these pixels would push all Q-values toward 0 and
                # corrupt the training signal.  When filter_zero_labels=True,
                # those pixels are removed before loss computation.
                if filter_zero_labels:
                    valid = labels.sum(dim=1) > 0   # (N,) boolean mask
                    q_values_use = q_values[valid]
                    labels_use   = labels[valid]
                else:
                    q_values_use = q_values
                    labels_use   = labels

                N_use = q_values_use.shape[0]
                if N_use == 0:
                    # All labels were zero — nothing valid to train on this step
                    break

                # --- Pixel sub-sampling (matches PRIMME's torch.randperm[:bs]) ---
                # Sub-sampling is applied to the valid pool only, so batch_size
                # refers to valid pixels when filter_zero_labels=True.
                if batch_size is not None and batch_size < N_use:
                    idx  = torch.randperm(N_use, device=self.device)[:batch_size]
                    loss = self.loss_fn(q_values_use[idx], labels_use[idx])
                else:
                    loss = self.loss_fn(q_values_use, labels_use)

            # Roll the frame forward using argmax actions (no grad).
            # Pass features and indx_use directly so select_action does NOT call
            # get_state() again — the state is already current and consistent.
            with torch.no_grad():
                im_rolling = self.select_action(
                    im_rolling,
                    features=features,
                    indx_use=indx_use,
                )

            # Prepare next rollout step: re-extract state from the newly rolled
            # frame so that features and indx_use are consistent with im_rolling.
            if step < n_step - 1:
                features, indx_use = self.env.get_state(im_rolling)
                N = features.shape[0]
                if N == 0:
                    break

        self.optimizer.zero_grad()
        # Guard: if active pixels were exhausted mid-rollout (N==0 break above),
        # loss is still the zero-init tensor with no computation graph.
        # Calling backward() on it would raise RuntimeError. Skip the update.
        if not loss.requires_grad:
            return 0.0
        loss.backward()
        self.optimizer.step()

        return loss.item()

    # ------------------------------------------------------------------
    # Rollout / simulation
    # ------------------------------------------------------------------

    def simulate(
        self,
        im_start: torch.Tensor,
        n_steps:  int,
    ) -> List[torch.Tensor]:
        """
        Roll out the policy for n_steps without updating network parameters.

        Parameters
        ----------
        im_start : torch.Tensor, shape (1, 1, H, W)
            Initial grain ID image.
        n_steps  : int
            Number of prediction steps.

        Returns
        -------
        frames : list of torch.Tensor, length = n_steps + 1
            frames[0] = im_start; frames[k] = predicted image at step k.
            Each frame has shape (1, 1, H, W).
        """
        self.network.eval()
        frames = [im_start]

        with torch.no_grad():
            im_cur = im_start
            for _ in range(n_steps):
                im_next_pred = self.select_action(im_cur)
                frames.append(im_next_pred)
                im_cur = im_next_pred

        return frames


# ---------------------------------------------------------------------------
# Unit test  (python agent.py)
# ---------------------------------------------------------------------------

def main():
    """
    Smoke test for QAgent.

    1. Load one h5 sequence via GrainDataset.
    2. Sample a real frame pair via sample_frame_pair().
    3. Run one update() step — print loss.
    4. Run simulate(n_steps=3) — print frame count and shapes.
    """
    import sys
    import json
    import numpy as np
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent))
    from env import GrainEnv, GrainDataset, set_seed

    # ---- Config ----
    OBS_DIM     = 17
    ACT_DIM     = 17
    MLP_NLINEAR = 2
    N_STEP      = 1
    BATCH_SIZE  = 5000    # pixel sub-sampling per update
    T_LIMIT     = 30
    PAD_MODE    = "circular"
    PAD_VALUE   = -1
    LEARNING_RATE = 5e-5
    SEED        = 42
    N_SAMPLES   = [1]
    H5_PATHS    = ["./data/training_data/trainset_PF_512_dt6_All.h5"]
    RESULT_DIR  = Path("./data/result/agent")
    SIM_STEPS   = 3

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[agent.py main] Device: {DEVICE}")

    set_seed(SEED)

    # ---- Output folder ----
    run_name = (
        f"obs({OBS_DIM})_act({ACT_DIM})_mlpL({MLP_NLINEAR})"
        f"_lr({LEARNING_RATE:.0e})_step({N_STEP})_bs({BATCH_SIZE})"
    )
    out_dir = RESULT_DIR / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[agent.py main] Results will be saved to: {out_dir}")

    # ---- Load data ----
    print("\n[1/4] Loading training data...")
    dataset = GrainDataset(h5_paths=H5_PATHS, n_samples=N_SAMPLES, device=DEVICE)

    print("[2/4] Sampling frame pair from sequence 0...")
    im_cur, im_next = dataset.sample_frame_pair(seq_idx=0, n_step=N_STEP, T_limit=T_LIMIT)
    print(f"  im_cur  shape: {tuple(im_cur.shape)}")
    print(f"  im_next shape: {tuple(im_next.shape)}")

    # ---- Build modules ----
    env = GrainEnv(
        obs_dim=OBS_DIM, act_dim=ACT_DIM,
        pad_mode=PAD_MODE, pad_value=PAD_VALUE, device=DEVICE,
    )
    net = QNetwork(
        obs_dim=OBS_DIM, act_dim=ACT_DIM,
        num_dims=2, mlp_nlinear=MLP_NLINEAR,
    ).to(DEVICE)
    optimizer = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE)
    agent = QAgent(network=net, env=env, optimizer=optimizer, device=DEVICE)

    # ---- [3] update() ----
    print("\n[3/4] Running update() with multi-step rollout and pixel sub-sampling...")
    loss_val = agent.update(im_cur, im_next, n_step=N_STEP, batch_size=BATCH_SIZE)
    print(f"  Training loss: {loss_val:.6f}")
    print(f"  (n_step={N_STEP}, batch_size={BATCH_SIZE})")

    # ---- [4] simulate() ----
    print(f"\n[4/4] Running simulate(n_steps={SIM_STEPS})...")
    frames = agent.simulate(im_cur, n_steps=SIM_STEPS)
    print(f"  Number of frames returned : {len(frames)}  (expected {SIM_STEPS + 1})")
    for i, f in enumerate(frames):
        print(f"  frames[{i}] shape: {tuple(f.shape)}  dtype: {f.dtype}")

    assert len(frames) == SIM_STEPS + 1, "Frame count mismatch!"
    assert all(f.shape == im_cur.shape for f in frames), "Frame shape mismatch!"
    print("  All assertions passed.")

    # ---- Save config.json ----
    config = {
        "experiment"  : "agent_smoke_test",
        "description" : "QAgent update and simulate smoke test on real data",
        "run_name"    : run_name,
        "result_dir"  : str(out_dir),
        "data": {
            "h5_paths"  : H5_PATHS,
            "n_samples" : N_SAMPLES,
            "n_step"    : N_STEP,
            "T_limit"   : T_LIMIT,
        },
        "env": {
            "obs_dim"   : OBS_DIM,
            "act_dim"   : ACT_DIM,
            "pad_mode"  : PAD_MODE,
            "pad_value" : PAD_VALUE,
        },
        "network": {
            "obs_dim"      : OBS_DIM,
            "act_dim"      : ACT_DIM,
            "num_dims"     : 2,
            "mlp_nlinear"  : MLP_NLINEAR,
        },
        "training": {
            "learning_rate": LEARNING_RATE,
            "n_step"       : N_STEP,
            "batch_size"   : BATCH_SIZE,
        },
        "results": {
            "update_loss"         : round(loss_val, 8),
            "simulate_n_steps"    : SIM_STEPS,
            "simulate_n_frames"   : len(frames),
            "frame_shape"         : list(im_cur.shape),
        },
        "compute": {
            "device": str(DEVICE),
            "seed"  : SEED,
        },
    }
    config_path = out_dir / "config.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=4)
    print(f"\n[agent.py main] Config saved: {config_path}")
    print("[agent.py main] Done.")


if __name__ == "__main__":
    main()