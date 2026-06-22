#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
experiment_1.py — Parameter sweep script for Q-PIGEON (resume-aware).

All outputs for this experiment are organised under a single named folder:

    ./data/result/experiment_1/
        sweep_config.json                  ← the full sweep grid + fixed params
        train/
            <run_name>/                    ← one sub-folder per training run
                config.json
                loss_history.json
                loss_curve.png
                checkpoints/
                    epoch_XXXX.pt
                    final.pt
        test/
            <run_name>/                    ← matched by run_name to its train run
                config.json
                grain_area_curve.png       ← Q-PIGEON vs GT reference line
                frame_comparison_grid.png

Resume behaviour
----------------
At startup the script scans TRAIN_DIR for completed runs (those that contain
both checkpoints/final.pt AND loss_history.json) and reads their config.json
to recover the hyperparameter signature.  Any sweep combination whose
signature is already present is skipped so the sweep can be safely re-launched
after an interruption without duplicating work.

Sweep axes
----------
  n_samples    : number of sequences loaded from the training h5
  n_step       : frame-pair temporal gap = rollout steps during training
  batch_size   : active pixels sub-sampled per gradient update
  mlp_nlinear  : number of Linear layers in the MLP head
  lr           : Adam learning rate
  seed         : random seed (variance estimation across runs)
"""

import json
import sys
import torch
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# Import Q-PIGEON training and testing modules
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).parent))

from train import train, plot_loss
from test import run_test

# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[run_tasks] Device: {DEVICE}")

# ===========================================================================
# ① EXPERIMENT ROOT
#    All train/ and test/ outputs live under this single folder.
# ===========================================================================
EXPERIMENT_NAME = "experiment_1"
EXPERIMENT_DIR  = Path("./data/result") / EXPERIMENT_NAME
TRAIN_DIR       = EXPERIMENT_DIR / "train"
TEST_DIR        = EXPERIMENT_DIR / "test"
TRAIN_DIR.mkdir(parents=True, exist_ok=True)
TEST_DIR.mkdir(parents=True, exist_ok=True)

# ===========================================================================
# ② DATASET CONFIGURATION
# ===========================================================================

# Training data — 512-grain dataset
H5_PATHS     = ["./data/training_data/trainset_PF_512_dt6_All.h5"]

# Test IC: last sequence (-1) in the same dataset
TEST_H5_PATH = H5_PATHS[0]
TEST_SEQ_IDX = -1    # last sequence → first frame used as initial condition

# ===========================================================================
# ③ FIXED HYPERPARAMETERS  (shared across all sweep points)
# ===========================================================================
FIXED = {
    "total_budget"         : 100,    # epoch * total_seqs = constant
    "total_pixels_per_seq" : 60000,  # pixel budget per seq per epoch
    "T_limit"              : 30,     # max usable frames per sequence
    "obs_dim"              : 17,
    "act_dim"              : 17,
    "pad_mode"             : "circular",
    "pad_value"            : -1,
    "save_every"           : 10,
    "test_n_steps"         : 100,    # simulation steps at test time
}

# ===========================================================================
# ④ SWEEP GRID
# ===========================================================================
SWEEP = {
    # n_samples: list because train() takes list[int] (one entry per h5 file)
    "n_samples_list"   : [[1], [5], [10], [20]],
    "n_step_list"      : [1, 5, 10, 15, 20],
    "batch_size_list"  : [5000],
    "mlp_nlinear_list" : [2],
    "lr_list"          : [5e-5],
    "seed_list"        : [10, 20, 30, 40, 50, 60],
}

# ---------------------------------------------------------------------------
# Save sweep_config.json at the experiment root so every run is reproducible
# ---------------------------------------------------------------------------
sweep_config = {
    "experiment"     : EXPERIMENT_NAME,
    "created_at"     : datetime.now().isoformat(),
    "h5_paths"       : H5_PATHS,
    "test_h5_path"   : TEST_H5_PATH,
    "test_seq_idx"   : TEST_SEQ_IDX,
    "fixed_params"   : FIXED,
    "sweep_grid"     : SWEEP,
    "total_runs"     : (
        len(SWEEP["n_samples_list"])
        * len(SWEEP["n_step_list"])
        * len(SWEEP["batch_size_list"])
        * len(SWEEP["mlp_nlinear_list"])
        * len(SWEEP["lr_list"])
        * len(SWEEP["seed_list"])
    ),
}
config_path = EXPERIMENT_DIR / "sweep_config.json"
with open(config_path, "w") as f:
    json.dump(sweep_config, f, indent=4)
print(f"[run_tasks] Sweep config saved: {config_path}")
print(f"[run_tasks] Total runs planned: {sweep_config['total_runs']}")


# ===========================================================================
# ⑤ RESUME LOGIC
#    Scan TRAIN_DIR for already-completed runs and record their hyperparameter
#    signatures so we can skip them in the sweep loop below.
#
#    A run is considered "complete" when BOTH of the following exist:
#      • <run_dir>/checkpoints/final.pt
#      • <run_dir>/loss_history.json
#
#    The hyperparameter signature is a frozenset of (key, value) pairs derived
#    from the run's config.json, covering only the axes that vary in the sweep.
#    We intentionally exclude timestamp and result_dir so that runs from
#    previous sessions are still recognised correctly.
# ===========================================================================

def _make_signature(
    n_samples:   list,
    n_step:      int,
    batch_size:  int,
    mlp_nlinear: int,
    lr:          float,
    seed:        int,
    total_budget: int,
) -> frozenset:
    """
    Build a hashable signature from the hyperparameters that uniquely
    identify a sweep combination.  The signature is stored as a frozenset
    of (key, value) tuples so it can be used as a dict key or set member.
    """
    return frozenset({
        ("n_samples"   , tuple(n_samples)),   # list → tuple for hashing
        ("n_step"      , n_step),
        ("batch_size"  , batch_size),
        ("mlp_nlinear" , mlp_nlinear),
        ("lr"          , round(lr, 12)),      # avoid float precision issues
        ("seed"        , seed),
        ("total_budget", total_budget),
    })


def _scan_completed_runs(train_dir: Path) -> set:
    """
    Walk train_dir and return a set of hyperparameter signatures for all
    runs that are fully completed (have both final.pt and loss_history.json).
    Runs whose config.json is missing or malformed are silently ignored.
    """
    completed = set()

    if not train_dir.exists():
        return completed

    for run_dir in sorted(train_dir.iterdir()):
        if not run_dir.is_dir():
            continue

        final_ckpt   = run_dir / "checkpoints" / "final.pt"
        loss_history = run_dir / "loss_history.json"
        config_file  = run_dir / "config.json"

        # Both output files must exist for the run to count as complete
        if not (final_ckpt.exists() and loss_history.exists()):
            continue

        # Read config.json to recover hyperparameters
        if not config_file.exists():
            continue
        try:
            with open(config_file) as f:
                cfg = json.load(f)

            sig = _make_signature(
                n_samples    = cfg["data"]["n_samples"],
                n_step       = cfg["training"]["n_step"],
                batch_size   = cfg["training"]["batch_size"],
                mlp_nlinear  = cfg["network"]["mlp_nlinear"],
                lr           = cfg["training"]["learning_rate"],
                seed         = cfg["compute"]["seed"],
                total_budget = cfg["training"]["total_budget"],
            )
            completed.add(sig)
            print(f"  [resume] Found completed run: {run_dir.name}")
        except (KeyError, json.JSONDecodeError) as e:
            print(f"  [resume] Warning: could not parse config in {run_dir.name}: {e}")

    return completed


def _find_train_dir_for_signature(train_dir: Path, sig: frozenset) -> Path | None:
    """
    Return the training output directory that matches the given signature,
    or None if not found.  Used to locate the existing final.pt checkpoint
    so the test step can re-use it without retraining.
    """
    if not train_dir.exists():
        return None

    for run_dir in sorted(train_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        config_file = run_dir / "config.json"
        if not config_file.exists():
            continue
        try:
            with open(config_file) as f:
                cfg = json.load(f)
            candidate_sig = _make_signature(
                n_samples    = cfg["data"]["n_samples"],
                n_step       = cfg["training"]["n_step"],
                batch_size   = cfg["training"]["batch_size"],
                mlp_nlinear  = cfg["network"]["mlp_nlinear"],
                lr           = cfg["training"]["learning_rate"],
                seed         = cfg["compute"]["seed"],
                total_budget = cfg["training"]["total_budget"],
            )
            if candidate_sig == sig:
                return run_dir
        except (KeyError, json.JSONDecodeError):
            continue
    return None


# Scan existing outputs once before entering the sweep loop
print(f"\n[resume] Scanning {TRAIN_DIR} for completed runs ...")
completed_signatures = _scan_completed_runs(TRAIN_DIR)
print(f"[resume] Found {len(completed_signatures)} completed run(s) — these will be skipped.\n")


# ===========================================================================
# ⑥ MAIN SWEEP LOOP
# ===========================================================================
run_idx   = 0
skipped   = 0
completed = 0

for n_samples in SWEEP["n_samples_list"]:
    for n_step in SWEEP["n_step_list"]:
        for batch_size in SWEEP["batch_size_list"]:
            for mlp_nlinear in SWEEP["mlp_nlinear_list"]:
                for lr in SWEEP["lr_list"]:
                    for seed in SWEEP["seed_list"]:

                        run_idx += 1

                        # --------------------------------------------------
                        # Check if this combination was already completed in a
                        # previous session and skip it if so.
                        # --------------------------------------------------
                        sig = _make_signature(
                            n_samples    = n_samples,
                            n_step       = n_step,
                            batch_size   = batch_size,
                            mlp_nlinear  = mlp_nlinear,
                            lr           = lr,
                            seed         = seed,
                            total_budget = FIXED["total_budget"],
                        )

                        if sig in completed_signatures:
                            skipped += 1
                            print(
                                f"[run_tasks] Run {run_idx}/{sweep_config['total_runs']}  "
                                f"SKIPPED (already completed)  "
                                f"n_samples={n_samples}  n_step={n_step}  "
                                f"batch={batch_size}  mlpL={mlp_nlinear}  "
                                f"lr={lr:.0e}  seed={seed}"
                            )
                            continue

                        print(
                            f"\n{'='*70}\n"
                            f"[run_tasks] Run {run_idx}/{sweep_config['total_runs']}  "
                            f"n_samples={n_samples}  n_step={n_step}  "
                            f"batch={batch_size}  mlpL={mlp_nlinear}  "
                            f"lr={lr:.0e}  seed={seed}\n"
                            f"{'='*70}"
                        )

                        # --------------------------------------------------
                        # TRAIN
                        # out_dir is a sub-folder of TRAIN_DIR, named by
                        # train() using a descriptive + timestamped string.
                        # --------------------------------------------------
                        out_dir = train(
                            h5_paths             = H5_PATHS,
                            n_samples            = n_samples,
                            total_budget         = FIXED["total_budget"],
                            n_step               = n_step,
                            total_pixels_per_seq = FIXED["total_pixels_per_seq"],
                            batch_size           = batch_size,
                            T_limit              = FIXED["T_limit"],
                            obs_dim              = FIXED["obs_dim"],
                            act_dim              = FIXED["act_dim"],
                            mlp_nlinear          = mlp_nlinear,
                            learning_rate        = lr,
                            pad_mode             = FIXED["pad_mode"],
                            pad_value            = FIXED["pad_value"],
                            save_every           = FIXED["save_every"],
                            result_dir           = str(TRAIN_DIR),
                            seed                 = seed,
                            device               = DEVICE,
                        )

                        # Save loss curve PNG next to the other train outputs
                        loss_path = out_dir / "loss_history.json"
                        with open(loss_path) as f:
                            loss_data = json.load(f)
                        plot_loss(loss_data["loss_history"], out_dir)

                        # --------------------------------------------------
                        # TEST
                        # IC = frame 0 of the LAST sequence in the dataset.
                        # run_test() plots Q-PIGEON curve + GT reference line
                        # and saves everything under TEST_DIR/<run_name>/.
                        # --------------------------------------------------
                        ckpt_path = out_dir / "checkpoints" / "final.pt"

                        run_test(
                            ckpt_path  = str(ckpt_path),
                            h5_path    = TEST_H5_PATH,
                            seq_idx    = TEST_SEQ_IDX,
                            n_steps    = FIXED["test_n_steps"],
                            pad_mode   = FIXED["pad_mode"],
                            pad_value  = FIXED["pad_value"],
                            result_dir = str(TEST_DIR),
                            ymax       = None,
                            device     = DEVICE,
                        )

                        torch.cuda.empty_cache()
                        completed += 1

print(f"\n[run_tasks] Sweep finished.")
print(f"  Total planned : {sweep_config['total_runs']}")
print(f"  Skipped       : {skipped}  (already completed before this run)")
print(f"  Completed now : {completed}")
print(f"  Experiment root : {EXPERIMENT_DIR}")
print(f"  Train outputs   : {TRAIN_DIR}")
print(f"  Test  outputs   : {TEST_DIR}")
print(f"  Sweep config    : {config_path}")