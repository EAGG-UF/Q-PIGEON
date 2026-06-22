#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
baseline/unet/train_unet.py

Training entry point for the U-Net baseline.

This script is a thin wrapper around baseline/unet/unet.py so the workflow
matches baseline/convlstm/train_convlstm.py:
  - train into <result_dir>/train/<run_name>/
  - save config, loss history, loss curve, and checkpoints
  - keep the model as a one-step predictor while training with n_step-step
    autoregressive rollout supervision
"""

import sys
from pathlib import Path

import torch

# ---------------------------------------------------------------------------
# Project root on sys.path
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent          # baseline/unet/
_ROOT = _HERE.parent.parent                      # project root
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from baseline.unet.unet import train_unet


if __name__ == "__main__":

    # -----------------------------------------------------------------------
    # Configuration — edit here before running
    # -----------------------------------------------------------------------
    H5_PATHS    = ["./data/training_data/trainset_PF_512_dt6_All.h5"]
    N_SAMPLES   = [5]

    N_STEP      = 1
    T_LIMIT     = 30
    N_EPOCHS    = 64
    LR          = 5e-4
    BASE_CH     = 8
    GRAD_CLIP   = 1.0
    SAVE_EVERY  = 10

    RESULT_DIR  = "./data/result/baseline/unet"
    SEED        = 42
    CUDA_DEVICE = 0
    # -----------------------------------------------------------------------

    device = (
        torch.device(f"cuda:{CUDA_DEVICE}")
        if torch.cuda.is_available() else torch.device("cpu")
    )

    out_dir = train_unet(
        h5_paths   = H5_PATHS,
        n_samples  = N_SAMPLES,
        n_step     = N_STEP,
        T_limit    = T_LIMIT,
        n_epochs   = N_EPOCHS,
        lr         = LR,
        base_ch    = BASE_CH,
        grad_clip  = GRAD_CLIP,
        save_every = SAVE_EVERY,
        result_dir = RESULT_DIR,
        seed       = SEED,
        device     = device,
    )

    print(f"\nTraining complete. Results in: {out_dir}")
