#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
baseline/deeponet/test_deeponet.py

Test / inference entry point for the DeepONet baseline.
"""

import sys
from pathlib import Path

import h5py
import torch

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from baseline.deeponet.deeponet import (
    load_ae_checkpoint,
    load_don_checkpoint,
    test_oommen2022,
)


def _count_sequences(h5_path: str) -> int:
    with h5py.File(h5_path, "r") as f:
        return int(f["ims_id"].shape[0])


def run_test_deeponet(
    don_ckpt_path: str,
    ae_ckpt_path: str | None = None,
    h5_path: str | None = None,
    seq_idx: int = -1,
    n_steps: int = 100,
    result_dir: str = "./data/result/baseline/deeponet_qa",
    device: torch.device | None = None,
    return_artifacts: bool = False,
):
    """
    Load AE + DeepONet checkpoints and run forecasting evaluation.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    don_ckpt_path = Path(don_ckpt_path)
    don, don_ckpt = load_don_checkpoint(str(don_ckpt_path), device=device)
    don_cfg = don_ckpt.get("train_config", {})

    if ae_ckpt_path is None:
        ae_ckpt_path = don_cfg.get("training", {}).get("ae_ckpt_path")
    if not ae_ckpt_path:
        raise ValueError("AE checkpoint path is required and was not found in DON checkpoint config.")

    ae, _ = load_ae_checkpoint(str(ae_ckpt_path), device=device)

    if h5_path is None:
        h5_paths = don_cfg.get("data", {}).get("h5_paths", [])
        if not h5_paths:
            raise ValueError("h5_path not provided and not found in DON checkpoint config.")
        h5_path = h5_paths[0]
    n_total = _count_sequences(h5_path)

    run_name = don_cfg.get("run_name", don_ckpt_path.parent.parent.name)

    out = test_oommen2022(
        ae=ae,
        don=don,
        h5_paths=[h5_path],
        n_samples=[n_total],
        seq_idx=seq_idx,
        n_hist=int(don_cfg.get("model", {}).get("n_hist", 1)),
        n_step=int(don_cfg.get("training", {}).get("n_step", 1)),
        n_steps=n_steps,
        T_limit=don_cfg.get("training", {}).get("t_limit", 100),
        result_dir=result_dir,
        run_name=run_name,
        device=device,
        return_artifacts=return_artifacts,
    )
    return out


if __name__ == "__main__":

    # -----------------------------------------------------------------------
    # Configuration — edit here
    # -----------------------------------------------------------------------
    DON_CKPT_PATH = "./data/result/baseline/deeponet_qa/train/YOUR_RUN/checkpoints/final.pt"
    AE_CKPT_PATH  = None
    H5_PATH       = "./data/training_data/trainset_PF_512_dt6_All.h5"
    SEQ_IDX       = -1
    N_STEPS       = 100
    RESULT_DIR    = "./data/result/baseline/deeponet_qa"
    CUDA_DEVICE   = 0
    # -----------------------------------------------------------------------

    device = (
        torch.device(f"cuda:{CUDA_DEVICE}")
        if torch.cuda.is_available() else torch.device("cpu")
    )

    run_test_deeponet(
        don_ckpt_path=DON_CKPT_PATH,
        ae_ckpt_path=AE_CKPT_PATH,
        h5_path=H5_PATH,
        seq_idx=SEQ_IDX,
        n_steps=N_STEPS,
        result_dir=RESULT_DIR,
        device=device,
    )
