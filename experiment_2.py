#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
experiment_2.py — Parameter sweep for Q-PIGEON with zero-label filtering.

Identical sweep grid and fixed hyperparameters as experiment_1, with one
key difference: filter_zero_labels=True is passed to every training run.

Why this matters
----------------
In n_step > 1 rollouts the agent's predicted frame drifts from the true
trajectory.  When a boundary pixel's grain_id no longer appears in its
17x17 neighbour window, compute_action_labels produces an all-zero label
vector for that pixel.  Without filtering, MSELoss pushes all Q-values
toward 0 and corrupts the training signal, causing the predicted grain
area curve to flatten prematurely.

With filter_zero_labels=True those pixels are excluded from loss
computation and batch sub-sampling is applied to the remaining valid pool.

Comparison with experiment_1
-----------------------------
experiment_1 : filter_zero_labels = False  (original PRIMME behaviour)
experiment_2 : filter_zero_labels = True   (this script)

All other hyperparameters are identical so results are directly comparable.
The flag is recorded in every run's config.json under
training.filter_zero_labels for unambiguous post-hoc identification.

Output layout
-------------
    ./data/result/experiment_2/
        sweep_config.json
        train/
            <run_name>/
                config.json           ← training.filter_zero_labels = true
                loss_history.json
                loss_curve.png
                checkpoints/
                    epoch_XXXX.pt
                    final.pt
        test/
            <run_name>/
                config.json
                grain_area_curve.png
                frame_comparison_grid.png

Resume behaviour
----------------
Same as experiment_1: scans TRAIN_DIR for completed runs (have both
checkpoints/final.pt AND loss_history.json), reads their config.json to
recover the hyperparameter signature (including filter_zero_labels), and
skips any combination that already completed.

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
# ===========================================================================
EXPERIMENT_NAME = "experiment_2"
EXPERIMENT_DIR  = Path("./data/result") / EXPERIMENT_NAME
TRAIN_DIR       = EXPERIMENT_DIR / "train"
TEST_DIR        = EXPERIMENT_DIR / "test"
TRAIN_DIR.mkdir(parents=True, exist_ok=True)
TEST_DIR.mkdir(parents=True, exist_ok=True)

# ===========================================================================
# ② DATASET CONFIGURATION  (identical to experiment_1)
# ===========================================================================
H5_PATHS     = ["./data/training_data/trainset_PF_512_dt6_All.h5"]
TEST_H5_PATH = H5_PATHS[0]
TEST_SEQ_IDX = -1    # last sequence → first frame used as initial condition

# ===========================================================================
# ③ FIXED HYPERPARAMETERS  (identical to experiment_1)
# ===========================================================================
FIXED = {
    "total_budget"         : 100,
    "total_pixels_per_seq" : 60000,
    "T_limit"              : 30,
    "obs_dim"              : 17,
    "act_dim"              : 17,
    "pad_mode"             : "circular",
    "pad_value"            : -1,
    "save_every"           : 10,
    "test_n_steps"         : 100,
    # --- The one change vs experiment_1 ---
    "filter_zero_labels"   : True,
}

# ===========================================================================
# ④ SWEEP GRID  (identical to experiment_1)
# ===========================================================================
SWEEP = {
    "n_samples_list"   : [[1], [5], [10], [20]],
    "n_step_list"      : [15],
    "batch_size_list"  : [5000],
    "mlp_nlinear_list" : [2],
    "lr_list"          : [5e-5],
    "seed_list"        : [10,20,30,40,50],
}

# ---------------------------------------------------------------------------
# Save sweep_config.json at the experiment root
# ---------------------------------------------------------------------------
sweep_config = {
    "experiment"       : EXPERIMENT_NAME,
    "description"      : (
        "Same sweep as experiment_1 with filter_zero_labels=True. "
        "Pixels whose label vector sums to zero are excluded from loss "
        "computation to prevent corrupted gradients in n_step>1 rollouts."
    ),
    "comparison_note"  : (
        "experiment_1: filter_zero_labels=False (original PRIMME behaviour). "
        "experiment_2: filter_zero_labels=True  (this experiment). "
        "All other hyperparameters are identical."
    ),
    "created_at"       : datetime.now().isoformat(),
    "h5_paths"         : H5_PATHS,
    "test_h5_path"     : TEST_H5_PATH,
    "test_seq_idx"     : TEST_SEQ_IDX,
    "fixed_params"     : FIXED,
    "sweep_grid"       : SWEEP,
    "total_runs"       : (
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
#    Identical structure to experiment_1, but the signature includes
#    filter_zero_labels so that experiment_1 and experiment_2 runs never
#    collide even if their other hyperparameters are the same.
# ===========================================================================

def _make_signature(
    n_samples:          list,
    n_step:             int,
    batch_size:         int,
    mlp_nlinear:        int,
    lr:                 float,
    seed:               int,
    total_budget:       int,
    filter_zero_labels: bool,
) -> frozenset:
    """
    Build a hashable signature from the hyperparameters that uniquely
    identify a sweep combination, including the filter_zero_labels flag.
    """
    return frozenset({
        ("n_samples"          , tuple(n_samples)),
        ("n_step"             , n_step),
        ("batch_size"         , batch_size),
        ("mlp_nlinear"        , mlp_nlinear),
        ("lr"                 , round(lr, 12)),
        ("seed"               , seed),
        ("total_budget"       , total_budget),
        ("filter_zero_labels" , filter_zero_labels),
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

        if not (final_ckpt.exists() and loss_history.exists()):
            continue
        if not config_file.exists():
            continue

        try:
            with open(config_file) as f:
                cfg = json.load(f)

            sig = _make_signature(
                n_samples          = cfg["data"]["n_samples"],
                n_step             = cfg["training"]["n_step"],
                batch_size         = cfg["training"]["batch_size"],
                mlp_nlinear        = cfg["network"]["mlp_nlinear"],
                lr                 = cfg["training"]["learning_rate"],
                seed               = cfg["compute"]["seed"],
                total_budget       = cfg["training"]["total_budget"],
                filter_zero_labels = cfg["training"]["filter_zero_labels"],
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
                n_samples          = cfg["data"]["n_samples"],
                n_step             = cfg["training"]["n_step"],
                batch_size         = cfg["training"]["batch_size"],
                mlp_nlinear        = cfg["network"]["mlp_nlinear"],
                lr                 = cfg["training"]["learning_rate"],
                seed               = cfg["compute"]["seed"],
                total_budget       = cfg["training"]["total_budget"],
                filter_zero_labels = cfg["training"]["filter_zero_labels"],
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
                        # Check if this combination already completed
                        # --------------------------------------------------
                        sig = _make_signature(
                            n_samples          = n_samples,
                            n_step             = n_step,
                            batch_size         = batch_size,
                            mlp_nlinear        = mlp_nlinear,
                            lr                 = lr,
                            seed               = seed,
                            total_budget       = FIXED["total_budget"],
                            filter_zero_labels = FIXED["filter_zero_labels"],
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
                            f"lr={lr:.0e}  seed={seed}  "
                            f"filter_zero_labels={FIXED['filter_zero_labels']}\n"
                            f"{'='*70}"
                        )

                        # --------------------------------------------------
                        # TRAIN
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
                            filter_zero_labels   = FIXED["filter_zero_labels"],
                        )

                        # Save loss curve PNG next to the other train outputs
                        loss_path = out_dir / "loss_history.json"
                        with open(loss_path) as f:
                            loss_data = json.load(f)
                        plot_loss(loss_data["loss_history"], out_dir)

                        # --------------------------------------------------
                        # TEST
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
print(f"  Total planned    : {sweep_config['total_runs']}")
print(f"  Skipped          : {skipped}  (already completed before this run)")
print(f"  Completed now    : {completed}")
print(f"  filter_zero_labels: {FIXED['filter_zero_labels']}")
print(f"  Experiment root  : {EXPERIMENT_DIR}")
print(f"  Train outputs    : {TRAIN_DIR}")
print(f"  Test  outputs    : {TEST_DIR}")
print(f"  Sweep config     : {config_path}")
