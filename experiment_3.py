#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
experiment_3.py — Q-PIGEON 256x256 pilot run.

This pilot mirrors experiment_1 but switches the training/test H5 file to the
256x256 phase-field dataset and runs only one configuration first:

    n_samples = [5]
    n_step    = 5
    seed      = 10

Outputs are written under:

    ./data/result/experiment_3/
        sweep_config.json
        train/<run_name>/
        test/<run_name>/
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

from train import plot_loss, train
from test import run_test


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[experiment_3] Device: {DEVICE}")

EXPERIMENT_NAME = "experiment_3"
EXPERIMENT_DIR = Path("./data/result") / EXPERIMENT_NAME
TRAIN_DIR = EXPERIMENT_DIR / "train"
TEST_DIR = EXPERIMENT_DIR / "test"
TRAIN_DIR.mkdir(parents=True, exist_ok=True)
TEST_DIR.mkdir(parents=True, exist_ok=True)

H5_PATHS = ["./data/training_data/trainset_PF_256_dt6_All.h5"]
TEST_H5_PATH = H5_PATHS[0]
TEST_SEQ_IDX = -1

FIXED = {
    "total_budget": 100,
    "total_pixels_per_seq": 60000,
    "T_limit": 30,
    "obs_dim": 17,
    "act_dim": 17,
    "pad_mode": "circular",
    "pad_value": -1,
    "save_every": 10,
    "test_n_steps": 100,
}

SWEEP = {
    "n_samples_list": [[5]],
    "n_step_list": [5],
    "batch_size_list": [5000],
    "mlp_nlinear_list": [2],
    "lr_list": [5e-5],
    "seed_list": [10],
}


def _total_runs() -> int:
    return (
        len(SWEEP["n_samples_list"])
        * len(SWEEP["n_step_list"])
        * len(SWEEP["batch_size_list"])
        * len(SWEEP["mlp_nlinear_list"])
        * len(SWEEP["lr_list"])
        * len(SWEEP["seed_list"])
    )


def _make_signature(
    n_samples: list[int],
    n_step: int,
    batch_size: int,
    mlp_nlinear: int,
    lr: float,
    seed: int,
    total_budget: int,
) -> frozenset:
    return frozenset(
        {
            ("n_samples", tuple(n_samples)),
            ("n_step", n_step),
            ("batch_size", batch_size),
            ("mlp_nlinear", mlp_nlinear),
            ("lr", round(lr, 12)),
            ("seed", seed),
            ("total_budget", total_budget),
        }
    )


def _signature_from_config(cfg: dict) -> frozenset:
    return _make_signature(
        n_samples=cfg["data"]["n_samples"],
        n_step=cfg["training"]["n_step"],
        batch_size=cfg["training"]["batch_size"],
        mlp_nlinear=cfg["network"]["mlp_nlinear"],
        lr=cfg["training"]["learning_rate"],
        seed=cfg["compute"]["seed"],
        total_budget=cfg["training"]["total_budget"],
    )


def _scan_completed_runs(train_dir: Path) -> set[frozenset]:
    completed: set[frozenset] = set()
    if not train_dir.exists():
        return completed
    for run_dir in sorted(train_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        final_ckpt = run_dir / "checkpoints" / "final.pt"
        loss_history = run_dir / "loss_history.json"
        config_file = run_dir / "config.json"
        if not (final_ckpt.exists() and loss_history.exists() and config_file.exists()):
            continue
        try:
            with open(config_file) as f:
                completed.add(_signature_from_config(json.load(f)))
            print(f"  [resume] Found completed run: {run_dir.name}")
        except (KeyError, json.JSONDecodeError) as exc:
            print(f"  [resume] Warning: could not parse {config_file}: {exc}")
    return completed


def _find_train_dir_for_signature(train_dir: Path, sig: frozenset) -> Path | None:
    if not train_dir.exists():
        return None
    for run_dir in sorted(train_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        config_file = run_dir / "config.json"
        final_ckpt = run_dir / "checkpoints" / "final.pt"
        if not (config_file.exists() and final_ckpt.exists()):
            continue
        try:
            with open(config_file) as f:
                if _signature_from_config(json.load(f)) == sig:
                    return run_dir
        except (KeyError, json.JSONDecodeError):
            continue
    return None


def _write_sweep_config() -> Path:
    sweep_config = {
        "experiment": EXPERIMENT_NAME,
        "created_at": datetime.now().isoformat(),
        "h5_paths": H5_PATHS,
        "test_h5_path": TEST_H5_PATH,
        "test_seq_idx": TEST_SEQ_IDX,
        "fixed_params": FIXED,
        "sweep_grid": SWEEP,
        "total_runs": _total_runs(),
    }
    config_path = EXPERIMENT_DIR / "sweep_config.json"
    with open(config_path, "w") as f:
        json.dump(sweep_config, f, indent=4)
    print(f"[experiment_3] Sweep config saved: {config_path}")
    print(f"[experiment_3] Total runs planned: {sweep_config['total_runs']}")
    return config_path


def main() -> None:
    config_path = _write_sweep_config()
    completed_signatures = _scan_completed_runs(TRAIN_DIR)

    run_idx = 0
    skipped = 0
    completed_now = 0

    for n_samples in SWEEP["n_samples_list"]:
        for n_step in SWEEP["n_step_list"]:
            for batch_size in SWEEP["batch_size_list"]:
                for mlp_nlinear in SWEEP["mlp_nlinear_list"]:
                    for lr in SWEEP["lr_list"]:
                        for seed in SWEEP["seed_list"]:
                            run_idx += 1
                            sig = _make_signature(
                                n_samples=n_samples,
                                n_step=n_step,
                                batch_size=batch_size,
                                mlp_nlinear=mlp_nlinear,
                                lr=lr,
                                seed=seed,
                                total_budget=FIXED["total_budget"],
                            )

                            if sig in completed_signatures:
                                skipped += 1
                                out_dir = _find_train_dir_for_signature(TRAIN_DIR, sig)
                                print(
                                    f"[experiment_3] Run {run_idx}/{_total_runs()} SKIPPED "
                                    f"n_samples={n_samples} n_step={n_step} seed={seed}"
                                )
                            else:
                                print(
                                    f"\n{'=' * 70}\n"
                                    f"[experiment_3] Run {run_idx}/{_total_runs()} "
                                    f"n_samples={n_samples} n_step={n_step} "
                                    f"batch={batch_size} mlpL={mlp_nlinear} "
                                    f"lr={lr:.0e} seed={seed}\n"
                                    f"{'=' * 70}"
                                )
                                out_dir = train(
                                    h5_paths=H5_PATHS,
                                    n_samples=n_samples,
                                    total_budget=FIXED["total_budget"],
                                    n_step=n_step,
                                    total_pixels_per_seq=FIXED["total_pixels_per_seq"],
                                    batch_size=batch_size,
                                    T_limit=FIXED["T_limit"],
                                    obs_dim=FIXED["obs_dim"],
                                    act_dim=FIXED["act_dim"],
                                    mlp_nlinear=mlp_nlinear,
                                    learning_rate=lr,
                                    pad_mode=FIXED["pad_mode"],
                                    pad_value=FIXED["pad_value"],
                                    save_every=FIXED["save_every"],
                                    result_dir=str(TRAIN_DIR),
                                    seed=seed,
                                    device=DEVICE,
                                )

                                loss_path = out_dir / "loss_history.json"
                                with open(loss_path) as f:
                                    loss_data = json.load(f)
                                plot_loss(loss_data["loss_history"], out_dir)
                                completed_now += 1

                            if out_dir is None:
                                continue
                            ckpt_path = out_dir / "checkpoints" / "final.pt"
                            run_test(
                                ckpt_path=str(ckpt_path),
                                h5_path=TEST_H5_PATH,
                                seq_idx=TEST_SEQ_IDX,
                                n_steps=FIXED["test_n_steps"],
                                pad_mode=FIXED["pad_mode"],
                                pad_value=FIXED["pad_value"],
                                result_dir=str(TEST_DIR),
                                ymax=None,
                                device=DEVICE,
                            )
                            torch.cuda.empty_cache()

    print("\n[experiment_3] Finished.")
    print(f"  Total planned : {_total_runs()}")
    print(f"  Skipped       : {skipped}")
    print(f"  Completed now : {completed_now}")
    print(f"  Experiment root : {EXPERIMENT_DIR}")
    print(f"  Train outputs   : {TRAIN_DIR}")
    print(f"  Test outputs    : {TEST_DIR}")
    print(f"  Sweep config    : {config_path}")


if __name__ == "__main__":
    main()
