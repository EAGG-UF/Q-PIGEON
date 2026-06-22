#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
functions — Q-PIGEON utility package

Submodules
----------
physics   : low-level tensor ops (padding, unfolding, energy features)
labels    : Q-target computation (action labels)
data      : I/O and post-simulation analysis (pickle, h5, plots)

Public API (re-exported for convenience)
-----------------------------------------
From physics:
    pad_mixed
    unfold_nd
    num_diff_neighbors
    num_diff_neighbors_inline
    normalization
    compute_features

From labels:
    compute_action_labels
    compute_labels

From data:
    save_pickle
    load_pickle
    miso_conversion
    compute_grain_stats
    make_videos
    make_time_plots
"""

from .physics import (
    pad_mixed,
    unfold_nd,
    num_diff_neighbors,
    num_diff_neighbors_inline,
    normalization,
    compute_features,
)

from .labels import (
    compute_action_labels,
    compute_labels,
)

from .data import (
    save_pickle,
    load_pickle,
    miso_conversion,
    compute_grain_stats,
    make_videos,
    make_time_plots,
)

__all__ = [
    # physics
    "pad_mixed",
    "unfold_nd",
    "num_diff_neighbors",
    "num_diff_neighbors_inline",
    "normalization",
    "compute_features",
    # labels
    "compute_action_labels",
    "compute_labels",
    # data
    "save_pickle",
    "load_pickle",
    "miso_conversion",
    "compute_grain_stats",
    "make_videos",
    "make_time_plots",
]