#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Training entry point for the DeepONet-QA baseline."""

import sys
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from baseline.deeponet.deeponet import train_oommen2022


if __name__ == "__main__":

    # -----------------------------------------------------------------------
    # Configuration — edit here before running
    # -----------------------------------------------------------------------
    H5_PATHS      = ["./data/training_data/trainset_PF_512_dt6_All.h5"]
    N_SAMPLES     = [5]

    LATENT_DIM    = 196
    P             = 1960
    AE_T_LIMIT    = 100
    TOTAL_BUDGET  = 100
    N_HIST        = 1
    N_STEP        = 1
    T_LIMIT       = 100

    AE_LR         = 1e-3
    DON_LR        = 1e-3
    AE_BATCH_SIZE = 32
    DON_BATCH_SIZE = 64
    AE_SAVE_EVERY = 20
    DON_SAVE_EVERY = 5000
    RESULT_DIR    = "./data/result/baseline/deeponet_qa"
    SEED          = 42
    CUDA_DEVICE   = 0
    # -----------------------------------------------------------------------

    device = (
        torch.device(f"cuda:{CUDA_DEVICE}")
        if torch.cuda.is_available() else torch.device("cpu")
    )

    ae, don, ae_dir, don_dir = train_oommen2022(
        h5_paths=H5_PATHS,
        n_samples=N_SAMPLES,
        latent_dim=LATENT_DIM,
        p=P,
        ae_T_limit=AE_T_LIMIT,
        n_hist=N_HIST,
        n_step=N_STEP,
        T_limit=T_LIMIT,
        total_budget=TOTAL_BUDGET,
        ae_lr=AE_LR,
        don_lr=DON_LR,
        ae_batch_size=AE_BATCH_SIZE,
        don_batch_size=DON_BATCH_SIZE,
        ae_save_every=AE_SAVE_EVERY,
        don_save_every=DON_SAVE_EVERY,
        result_dir=RESULT_DIR,
        seed=SEED,
        device=device,
    )

    print(f"\nAE results in:  {ae_dir}")
    print(f"DeepONet results in: {don_dir}")
