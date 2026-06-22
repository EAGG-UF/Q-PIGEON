#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Test / inference entry point for the RNN-QA baseline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from baseline.rnn.rnn import run_test_rnn


if __name__ == "__main__":
    CKPT_PATH = "./data/result/baseline/rnn_qa/train/YOUR_RUN/checkpoints/final.pt"
    H5_PATH = "./data/training_data/trainset_PF_512_dt6_All.h5"
    SEQ_IDX = -1
    N_STEPS = 100
    RESULT_DIR = "./data/result/baseline/rnn_qa"
    CUDA_DEVICE = 0

    device = torch.device(f"cuda:{CUDA_DEVICE}") if torch.cuda.is_available() else torch.device("cpu")
    metrics = run_test_rnn(
        ckpt_path=CKPT_PATH,
        h5_path=H5_PATH,
        seq_idx=SEQ_IDX,
        n_steps=N_STEPS,
        result_dir=RESULT_DIR,
        device=device,
    )
    print(json.dumps(metrics, indent=2))
