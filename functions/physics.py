#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
functions/physics.py

Low-level tensor operations for grain microstructure analysis.
All functions are stateless and operate on torch.Tensor inputs.

Contents
--------
pad_mixed               : multi-mode padding for N-D image tensors
unfold_nd               : padded unfolding (sliding window extraction)
num_diff_neighbors      : count differing neighbors per pixel (full image)
num_diff_neighbors_inline : count differing neighbors from pre-unfolded tensor
normalization           : min-max normalization
compute_features        : extract local interfacial energy state features
"""

import numpy as np
import torch
import torch.nn.functional as F
from unfoldNd import unfoldNd


# ---------------------------------------------------------------------------
# Padding
# ---------------------------------------------------------------------------

def pad_mixed(
    ims: torch.Tensor,
    pad: tuple,
    pad_mode="circular",
    pad_value: int = -1,
) -> torch.Tensor:
    """
    Pad an N-D image tensor with support for per-dimension padding modes.

    Parameters
    ----------
    ims : torch.Tensor, shape (N, C, d1, d2, ...)
    pad : tuple of ints, e.g. (p_left, p_right, p_top, p_bottom)
        Same convention as torch.nn.functional.pad (last dim first).
    pad_mode : str or list of str
        If str: apply the same mode to all dimensions ('circular' or 'constant').
        If list: one mode per spatial dimension, applied independently.
    pad_value : int
        Fill value used when pad_mode == 'constant'.

    Returns
    -------
    ims_padded : torch.Tensor
    """
    if isinstance(pad_mode, list):
        dims = len(ims.shape) - 2
        # Extend mode list to cover all spatial dims
        pad_mode = pad_mode + [pad_mode[-1]] * (dims - len(pad_mode))
        ims_padded = ims
        for i in range(dims):
            pad_1d = (0,) * i * 2 + pad[i * 2:(i + 1) * 2] + (0,) * (dims - i - 1) * 2
            ims_padded = F.pad(ims_padded.float(), pad_1d, pad_mode[i])
    else:
        if pad_mode == "circular":
            ims_padded = F.pad(ims.float(), pad, pad_mode)
        elif pad_mode == "constant":
            ims_padded = F.pad(ims.float(), pad, pad_mode, value=pad_value)
        else:
            raise ValueError(f"Unsupported pad_mode: {pad_mode}")

    return ims_padded


# ---------------------------------------------------------------------------
# Sliding window extraction
# ---------------------------------------------------------------------------

def unfold_nd(
    ims: torch.Tensor,
    kernel_size=3,
    pad_mode="circular",
    pad_value: int = -1,
) -> torch.Tensor:
    """
    Extract sliding windows from an N-D image tensor with automatic padding
    to preserve spatial dimensions.

    Parameters
    ----------
    ims : torch.Tensor, shape (N, C, d1, d2, ...)
    kernel_size : int or list of int
        Window size per dimension. A single int is broadcast to all dims.
    pad_mode : str
        Padding mode passed to pad_mixed.
    pad_value : int
        Fill value for constant padding.

    Returns
    -------
    ims_unfold : torch.Tensor, shape (N, kernel_size^D, d1*d2*...)
        Each column is the flattened neighborhood of one pixel.
    """
    dims = len(ims.shape) - 2
    if not isinstance(kernel_size, list):
        kernel_size = [kernel_size]
    # Broadcast last element to fill remaining dims
    kernel_size = kernel_size + [kernel_size[-1]] * (dims - len(kernel_size))

    pad = tuple(
        (torch.Tensor(kernel_size).repeat_interleave(2) / 2).int().numpy()
    )
    if pad_mode is not None:
        ims = pad_mixed(ims, pad, pad_mode, pad_value)

    return unfoldNd(ims, kernel_size=kernel_size)


# ---------------------------------------------------------------------------
# Neighbor difference counts
# ---------------------------------------------------------------------------

def num_diff_neighbors(
    ims: torch.Tensor,
    window_size: int = 7,
    pad_mode: str = "circular",
    pad_value: int = -1,
) -> torch.Tensor:
    """
    For each pixel, count how many pixels in its local window belong to a
    different grain (i.e. have a different grain ID).

    This is the primary measure of local interfacial energy: a pixel deep
    inside a grain scores 0; a pixel on a boundary scores > 0.

    Parameters
    ----------
    ims : torch.Tensor, shape (N, 1, H, W)
    window_size : int
        Side length of the square neighborhood window.
    pad_mode : str
    pad_value : int

    Returns
    -------
    torch.Tensor, same shape as ims
        Per-pixel count of differing neighbors.
    """
    if isinstance(window_size, int):
        window_size = [window_size]

    ims_unfold = unfold_nd(ims, kernel_size=window_size, pad_mode=pad_mode, pad_value=pad_value)
    center_idx = int(ims_unfold.shape[1] / 2)

    # Count positions that differ from the center pixel
    diff = torch.sum(
        ims_unfold[:, center_idx, ] != ims_unfold.transpose(0, 1), dim=0
    )

    if pad_mode == "constant":
        # Subtract padding positions (they were artificially counted as different)
        diff = diff - torch.sum(ims_unfold == pad_value, dim=1)

    if pad_mode is None:
        s = ims.shape[:2] + tuple(np.array(ims.shape[2:]) - window_size + 1)
    else:
        s = ims.shape

    return diff.reshape(s)


def num_diff_neighbors_inline(
    ims_unfold: torch.Tensor,
    pad_mode: str = "circular",
) -> torch.Tensor:
    """
    Count differing neighbors from a pre-computed unfolded tensor.

    Use this when the unfolded tensor is already available to avoid
    re-computing the sliding window extraction.

    Parameters
    ----------
    ims_unfold : torch.Tensor, shape (N, kernel_size^D, H*W)
        Output of unfold_nd.
    pad_mode : str

    Returns
    -------
    torch.Tensor, shape (N, H*W)
    """
    center_idx = int(ims_unfold.shape[1] / 2)
    diff = torch.sum(
        ims_unfold[:, center_idx, ] != ims_unfold.transpose(0, 1), dim=0
    )
    if pad_mode == "constant":
        diff = diff - torch.sum(ims_unfold == -1, dim=1)

    return diff


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

def normalization(value_group: torch.Tensor) -> torch.Tensor:
    """
    Min-max normalize a tensor to [0, 1].

    If all values are identical (vmax == vmin), returns a zero tensor of the
    same shape instead of dividing by zero. This occurs when im_cur and im_next
    are identical (no grain boundary changes between frames), which would
    otherwise produce NaN labels and silently corrupt training.

    Parameters
    ----------
    value_group : torch.Tensor

    Returns
    -------
    torch.Tensor, same shape, values in [0, 1]
    """
    vmin = value_group.min()
    vmax = value_group.max()
    denom = vmax - vmin
    if denom == 0:
        return torch.zeros_like(value_group)
    return (value_group - vmin) / denom


# ---------------------------------------------------------------------------
# State feature extraction
# ---------------------------------------------------------------------------

def compute_features(
    im: torch.Tensor,
    obs_dim: int = 9,
    pad_mode: str = "circular",
    pad_value: int = -1,
    boundary_window: int = 7,
) -> torch.Tensor:
    """
    Extract the local interfacial energy state feature for every pixel.

    For each pixel, a (obs_dim x obs_dim) patch of local energy values is
    extracted. The local energy at each position is the number of differing
    neighbors within a boundary_window x boundary_window square — a
    physics-informed measure of grain boundary density.

    A pixel is considered active (boundary) when its own local energy is
    nonzero, i.e. at least one neighbor within boundary_window belongs to a
    different grain. Larger boundary_window → thicker boundary region → more
    active pixels selected for training/inference.

    This is the state s_t in the Q-PIGEON MDP:
        s_t(pixel) = flattened obs_dim x obs_dim energy patch centered on pixel

    Parameters
    ----------
    im : torch.Tensor, shape (1, 1, H, W)
        Grain ID image at a single time step.
    obs_dim : int
        Side length of the observation window (default 17 in Q-PIGEON).
    pad_mode : str
    pad_value : int
    boundary_window : int
        Side length of the square window used to count differing neighbors.
        Default 7 (original PRIMME value). Increase (e.g. 15) to select a
        wider boundary region and expose more pixels to training/inference.

    Returns
    -------
    features : torch.Tensor, shape (H*W, obs_dim, obs_dim)
        One feature patch per pixel.
    """
    size = im.shape[1:]

    # Local energy map: each pixel gets its differing-neighbor count
    local_energy = num_diff_neighbors(
        im, window_size=boundary_window, pad_mode=pad_mode, pad_value=pad_value
    )

    # Unfold the energy map into overlapping obs_dim x obs_dim patches
    features = unfold_nd(
        local_energy.float(),
        kernel_size=obs_dim,
        pad_mode=pad_mode,
        pad_value=obs_dim ** 2,
    ).T.reshape((int(np.prod(size)),) + (obs_dim,) * (len(size) - 1))

    return features