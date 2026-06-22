#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
functions/labels.py

Q-target (action label) computation for Q-PIGEON.

In the Q-PIGEON MDP, the agent observes state s_t and must choose which
neighboring grain ID to assign to the center pixel (the action a_t).
The label is computed from exactly two frames (im_cur, im_next), where
im_next may be many rollout steps ahead of im_cur.

No decay sum. No multi-frame aggregation. Always two frames.

Contents
--------
compute_action_labels : data-driven label: which action was taken
compute_labels        : normalized action labels (pure data-driven Q-target)
"""

import numpy as np
import torch

from .physics import unfold_nd, normalization


# ---------------------------------------------------------------------------
# Action labels (data-driven)
# ---------------------------------------------------------------------------

def compute_action_labels(
    im_cur: torch.Tensor,
    im_next: torch.Tensor,
    act_dim: int = 9,
    pad_mode: str = "circular",
    pad_value: int = -1,
) -> torch.Tensor:
    """
    Label which neighbor grain ID was actually adopted by each pixel.

    For each pixel in im_cur, the action window contains act_dim^2 candidate
    grain IDs (the local neighbors). We mark which candidate matches the grain
    ID that the pixel takes in im_next. The two frames may be separated by
    many rollout steps.

    Parameters
    ----------
    im_cur  : torch.Tensor, shape (1, 1, H, W) — current frame
    im_next : torch.Tensor, shape (1, 1, H, W) — future frame (any distance)
    act_dim : int
    pad_mode : str
    pad_value : int

    Returns
    -------
    action_labels : torch.Tensor, shape (H*W, act_dim, act_dim)
        Binary label: 1 at the adopted action position, 0 elsewhere.
    """
    size = im_cur.shape[1:]

    # Candidate neighbor IDs for each pixel: shape (act_dim^2, H*W)
    window_act = unfold_nd(im_cur, kernel_size=act_dim, pad_mode=pad_mode)[0]

    # Flatten im_next: (H*W,)
    im_next_flat = im_next.view(-1)

    # Mark which candidate matches im_next: (act_dim^2, H*W)
    actions_marked = (window_act == im_next_flat.unsqueeze(0))

    # Reshape to (H*W, act_dim, act_dim)
    action_labels = (
        actions_marked
        .transpose(0, 1)
        .reshape((int(np.prod(size)),) + (act_dim,) * (len(size) - 1))
        .float()
    )

    return action_labels


# ---------------------------------------------------------------------------
# Final Q-target label
# ---------------------------------------------------------------------------

def compute_labels(
    im_cur: torch.Tensor,
    im_next: torch.Tensor,
    act_dim: int = 9,
    pad_mode: str = "circular",
    pad_value: int = -1,
) -> torch.Tensor:
    """
    Compute the final Q-target label for each pixel.

    Pure data-driven: labels are the normalized action labels indicating
    which neighboring grain ID each pixel actually adopted in im_next.

    Parameters
    ----------
    im_cur  : torch.Tensor, shape (1, 1, H, W)
    im_next : torch.Tensor, shape (1, 1, H, W)
    act_dim : int
    pad_mode : str
    pad_value : int

    Returns
    -------
    labels : torch.Tensor, shape (H*W, act_dim, act_dim)
        Normalized Q-target in [0, 1].
    """
    return normalization(
        compute_action_labels(
            im_cur, im_next, act_dim=act_dim, pad_mode=pad_mode, pad_value=pad_value
        )
    )