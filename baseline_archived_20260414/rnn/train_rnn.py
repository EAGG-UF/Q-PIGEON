#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
baseline/rnn/train_rnn.py

Training entry point for the latent RNN baseline.
"""

import sys
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from baseline.rnn.rnn import train_rnn


if __name__ == "__main__":

    # -----------------------------------------------------------------------
    # Configuration — edit here before running
    # -----------------------------------------------------------------------
    H5_PATHS    = ["./data/training_data/trainset_PF_512_dt6_All.h5"]
    N_SAMPLES   = [5]

    N_HIST      = 4
    N_STEP      = 1
    T_LIMIT     = 30
    LATENT_DIM  = 32
    HIDDEN_DIM  = 80
    NUM_LAYERS  = 1
    RNN_TYPE    = "gru"
    DROPOUT     = 0.0

    N_EPOCHS    = 200
    LR          = 1e-3
    GRAD_CLIP   = 1.0
    SAVE_EVERY  = 20

    RESULT_DIR  = "./data/result/baseline/rnn"
    SEED        = 42
    CUDA_DEVICE = 0
    # -----------------------------------------------------------------------

    device = (
        torch.device(f"cuda:{CUDA_DEVICE}")
        if torch.cuda.is_available() else torch.device("cpu")
    )

    out_dir = train_rnn(
        h5_paths=H5_PATHS,
        n_samples=N_SAMPLES,
        n_hist=N_HIST,
        n_step=N_STEP,
        T_limit=T_LIMIT,
        latent_dim=LATENT_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        rnn_type=RNN_TYPE,
        dropout=DROPOUT,
        n_epochs=N_EPOCHS,
        lr=LR,
        grad_clip=GRAD_CLIP,
        save_every=SAVE_EVERY,
        result_dir=RESULT_DIR,
        seed=SEED,
        device=device,
    )

    print(f"\nTraining complete. Results in: {out_dir}")
