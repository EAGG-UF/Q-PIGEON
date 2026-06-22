#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
baseline/convlstm/sweep_convlstm.py

ConvLSTM sweep utility (Q-PIGEON-aligned):
    - fixed ConvLSTM model hyperparameters
    - sweep task/training knobs to match baseline comparison protocol
    - run per-budget sweep folders with independent summaries
"""

from __future__ import annotations

import itertools
import json
import sys
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from baseline.sweep_gif_utils import save_grid_gif
from baseline.convlstm.train_convlstm import train_convlstm
from baseline.convlstm.test_convlstm import run_test_convlstm


SWEEP_TOTAL_BUDGET = [1000]
SWEEP_N_SAMPLES = [1, 5, 10, 20]
SWEEP_N_STEP = [1, 5, 10, 20]

H5_PATHS = ["./data/training_data/trainset_PF_512_dt6_All.h5"]
RESULT_ROOT = "./data/result/baseline/convlstm/sweep"
SEED = 42
CUDA_DEVICE = 0
SEQ_IDX = -1
N_STEPS_TEST = 100
GIF_N_FRAMES = 12
GIF_FPS = 4

FIXED_MODEL = {
    "T_limit": 30,
    "base_ch": 32,
    "lstm_hid": None,
    "lstm_layers": 2,
    "loss_T": 20,
    "loss_E": 60,
    "grad_clip": 1.0,
    "save_every": 10,
    "lr": 1e-4,
}


def _find_existing_train_dir(
    budget_root: Path,
    h5_paths: list[str],
    n_samples: int,
    n_step: int,
    total_budget: int,
    seed: int,
) -> Path | None:
    train_root = budget_root / "train"
    if not train_root.exists():
        return None

    for cfg_path in sorted(train_root.glob("*/config.json")):
        try:
            cfg = json.loads(cfg_path.read_text())
        except Exception:
            continue
        run_dir = cfg_path.parent
        ckpt = run_dir / "checkpoints" / "final.pt"
        if not ckpt.exists():
            continue

        if (
            cfg.get("data", {}).get("h5_paths") == h5_paths
            and cfg.get("data", {}).get("n_samples") == [n_samples]
            and int(cfg.get("training", {}).get("total_budget", -1)) == total_budget
            and int(cfg.get("training", {}).get("n_step", -1)) == n_step
            and float(cfg.get("training", {}).get("lr", -1)) == FIXED_MODEL["lr"]
            and int(cfg.get("architecture", {}).get("base_ch", -1)) == FIXED_MODEL["base_ch"]
            and int(cfg.get("architecture", {}).get("lstm_layers", -1)) == FIXED_MODEL["lstm_layers"]
            and int(cfg.get("training", {}).get("seed", -1)) == seed
        ):
            return run_dir
    return None


def _cache_artifacts(
    cache_root: Path,
    n_samples: int,
    n_step: int,
    artifacts: dict,
) -> dict:
    run_cache = cache_root / f"ns{n_samples}_step{n_step}"
    run_cache.mkdir(parents=True, exist_ok=True)

    out = {
        "run_name": artifacts["run_name"],
        "t_in": int(artifacts["t_in"]),
        "train_n_step": int(artifacts["train_n_step"]),
        "n_steps": int(artifacts["n_steps"]),
        "pred_areas": artifacts["pred_areas"].tolist(),
        "gt_future_areas": artifacts["gt_future_areas"].tolist(),
    }

    for k in ("pred_ecr", "pred_labels", "gt_future_ecr", "gt_future_ids"):
        p = run_cache / f"{k}.npy"
        np.save(p, artifacts[k])
        out[f"{k}_path"] = str(p)

    return out


def _save_area_curve_grid(
    run_results: dict,
    out_path: Path,
    budget: int,
) -> None:
    n_rows = len(SWEEP_N_SAMPLES) + 1
    n_cols = len(SWEEP_N_STEP)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(n_cols * 4.0, n_rows * 2.8),
        squeeze=False,
        sharex=True,
        sharey=True,
    )

    ymax = 0.0
    for result in run_results.values():
        if result.get("status") != "ok":
            continue
        ymax = max(ymax, max(result["pred_areas"]), max(result["gt_future_areas"]))
    ymax *= 1.05 if ymax > 0 else 1.0

    for ci, n_step in enumerate(SWEEP_N_STEP):
        ax = axes[0, ci]
        gt_result = None
        for n_samples in SWEEP_N_SAMPLES:
            candidate = run_results.get((n_samples, n_step))
            if candidate and candidate.get("status") == "ok":
                gt_result = candidate
                break

        if gt_result is None:
            ax.set_facecolor("#efefef")
            ax.text(0.5, 0.5, "GT N/A", ha="center", va="center", transform=ax.transAxes)
        else:
            t_in = int(gt_result["t_in"])
            gt_areas = np.array(gt_result["gt_future_areas"], dtype=np.float64)
            t_axis = np.arange(t_in, t_in + len(gt_areas))
            ax.plot(t_axis, gt_areas, "--", linewidth=1.8, color="tomato", label="GT")
            ax.set_ylim(0, ymax)
        ax.set_title(f"n_step={n_step}", fontsize=10)
        if ci == 0:
            ax.set_ylabel("GT\nMean grain area", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.35)

    for ri, n_samples in enumerate(SWEEP_N_SAMPLES, start=1):
        for ci, n_step in enumerate(SWEEP_N_STEP):
            ax = axes[ri, ci]
            result = run_results.get((n_samples, n_step))
            if result is None or result.get("status") != "ok":
                ax.set_facecolor("#efefef")
                ax.text(0.5, 0.5, "FAILED", ha="center", va="center", transform=ax.transAxes)
            else:
                t_in = int(result["t_in"])
                pred_areas = np.array(result["pred_areas"], dtype=np.float64)
                gt_areas = np.array(result["gt_future_areas"], dtype=np.float64)
                t_axis = np.arange(t_in, t_in + len(pred_areas))
                ax.plot(t_axis, pred_areas, "-o", markersize=2.2, linewidth=1.2, color="steelblue", label="Pred")
                ax.plot(t_axis, gt_areas, "--", linewidth=1.6, color="tomato", label="GT")
                ax.set_ylim(0, ymax)
            if ci == 0:
                ax.set_ylabel(f"n_samples={n_samples}\nMean grain area", fontsize=9)
            if ri == n_rows - 1:
                ax.set_xlabel("Time step", fontsize=9)
            ax.grid(True, linestyle="--", alpha=0.35)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.suptitle(f"ConvLSTM Sweep — budget={budget}", fontsize=12, y=0.995)
    plt.tight_layout(rect=(0, 0, 1, 0.97))
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[sweep_convlstm] Saved area-curve grid -> {out_path}")


def run_sweep_for_budget(
    budget_root: Path,
    h5_paths: list[str],
    total_budget: int,
    seed: int,
    device: torch.device,
) -> dict:
    grid = {
        "total_budget": [total_budget],
        "n_samples": SWEEP_N_SAMPLES,
        "n_step": SWEEP_N_STEP,
        "lr": [FIXED_MODEL["lr"]],
    }

    keys = list(grid.keys())
    values = [grid[k] for k in keys]
    trials = [dict(zip(keys, v)) for v in itertools.product(*values)]

    budget_root.mkdir(parents=True, exist_ok=True)
    with open(budget_root / "sweep_config.json", "w") as f:
        json.dump(
            {"grid": grid, "fixed_model": FIXED_MODEL, "num_trials": len(trials)},
            f,
            indent=4,
        )

    summary_dir = budget_root / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    summary_path = summary_dir / "sweep_summary.json"
    existing_summary_runs = {}
    if summary_path.exists():
        try:
            existing_summary_runs = json.loads(summary_path.read_text()).get("runs", {})
        except Exception:
            existing_summary_runs = {}
    cache_root = summary_dir / "cache"
    cache_root.mkdir(parents=True, exist_ok=True)

    run_results: dict = {}
    print(f"[sweep_convlstm] budget={total_budget}: {len(trials)} trials")
    for idx, t in enumerate(trials, start=1):
        n_samples = int(t["n_samples"])
        n_step = int(t["n_step"])
        run_key = f"ns{n_samples}_step{n_step}"
        prev = existing_summary_runs.get(run_key)
        if isinstance(prev, dict) and prev.get("status") == "ok":
            print(f"[sweep_convlstm] skip completed: {run_key}")
            run_results[(n_samples, n_step)] = prev
            continue
        print(f"\n[sweep_convlstm] budget={total_budget} trial {idx}/{len(trials)}: ns={n_samples}, step={n_step}")

        try:
            train_dir = _find_existing_train_dir(
                budget_root=budget_root,
                h5_paths=h5_paths,
                n_samples=n_samples,
                n_step=n_step,
                total_budget=total_budget,
                seed=seed,
            )
            if train_dir is None:
                train_dir = train_convlstm(
                    h5_paths=h5_paths,
                    n_samples=[n_samples for _ in h5_paths],
                    total_budget=total_budget,
                    n_step=n_step,
                    T_limit=FIXED_MODEL["T_limit"],
                    lr=FIXED_MODEL["lr"],
                    base_ch=FIXED_MODEL["base_ch"],
                    lstm_hid=FIXED_MODEL["lstm_hid"],
                    lstm_layers=FIXED_MODEL["lstm_layers"],
                    loss_T=FIXED_MODEL["loss_T"],
                    loss_E=FIXED_MODEL["loss_E"],
                    grad_clip=FIXED_MODEL["grad_clip"],
                    save_every=FIXED_MODEL["save_every"],
                    result_dir=str(budget_root),
                    seed=seed,
                    device=device,
                )
            else:
                print(f"[sweep_convlstm] Reusing existing training run: {train_dir}")

            ckpt = train_dir / "checkpoints" / "final.pt"
            _, artifacts = run_test_convlstm(
                ckpt_path=str(ckpt),
                h5_path=h5_paths[0],
                seq_idx=SEQ_IDX,
                n_steps=N_STEPS_TEST,
                result_dir=str(budget_root),
                device=device,
                return_artifacts=True,
            )
            cached = _cache_artifacts(cache_root, n_samples, n_step, artifacts)
            run_results[(n_samples, n_step)] = {"status": "ok", **cached}
        except Exception as e:
            traceback.print_exc()
            run_results[(n_samples, n_step)] = {"status": "failed", "error": repr(e)}

    _save_area_curve_grid(
        run_results=run_results,
        out_path=summary_dir / "grain_area_curve_grid.png",
        budget=total_budget,
    )

    summary = {
        "model": "convlstm_ae",
        "total_budget": total_budget,
        "grid": {"n_samples": SWEEP_N_SAMPLES, "n_step": SWEEP_N_STEP},
        "result_root": str(budget_root),
        "runs": {
            f"ns{ns}_step{st}": run_results[(ns, st)]
            for ns in SWEEP_N_SAMPLES
            for st in SWEEP_N_STEP
            if (ns, st) in run_results
        },
    }
    with open(summary_dir / "sweep_summary.json", "w") as f:
        json.dump(summary, f, indent=4)
    wrote_ecr = save_grid_gif(
        run_results=run_results,
        n_samples_list=SWEEP_N_SAMPLES,
        n_step_list=SWEEP_N_STEP,
        out_path=summary_dir / "ecr_grid.gif",
        kind="ecr",
        n_frames=GIF_N_FRAMES,
        fps=GIF_FPS,
        title_prefix="ConvLSTM",
    )
    wrote_id = save_grid_gif(
        run_results=run_results,
        n_samples_list=SWEEP_N_SAMPLES,
        n_step_list=SWEEP_N_STEP,
        out_path=summary_dir / "id_grid.gif",
        kind="id",
        n_frames=GIF_N_FRAMES,
        fps=GIF_FPS,
        title_prefix="ConvLSTM",
    )
    if wrote_ecr:
        print(f"[sweep_convlstm] Saved GIF -> {summary_dir / 'ecr_grid.gif'}")
    if wrote_id:
        print(f"[sweep_convlstm] Saved GIF -> {summary_dir / 'id_grid.gif'}")
    print(f"[sweep_convlstm] Saved summary -> {summary_dir / 'sweep_summary.json'}")
    return summary


def run_sweep_all_budgets(
    h5_paths: list[str],
    result_root: str = RESULT_ROOT,
    seed: int = 42,
    cuda_device: int = CUDA_DEVICE,
) -> None:
    if h5_paths != H5_PATHS:
        print(f"[sweep_convlstm] Warning: using custom h5_paths={h5_paths}")

    device = (
        torch.device(f"cuda:{cuda_device}")
        if torch.cuda.is_available() else torch.device("cpu")
    )
    root = Path(result_root)
    root.mkdir(parents=True, exist_ok=True)
    for b in SWEEP_TOTAL_BUDGET:
        budget_root = root / f"budget{b}"
        run_sweep_for_budget(
            budget_root=budget_root,
            h5_paths=h5_paths,
            total_budget=b,
            seed=seed,
            device=device,
        )


if __name__ == "__main__":
    run_sweep_all_budgets(
        h5_paths=H5_PATHS,
        result_root=RESULT_ROOT,
        seed=SEED,
        cuda_device=CUDA_DEVICE,
    )
