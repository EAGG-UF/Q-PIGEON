#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
baseline/rnn/sweep_rnn.py

Unified QPIGEON-style sweep for latent RNN baseline.

- budgets: [1000]
- per-budget folder with independent train/test/summary
- grid: n_samples x n_step
- n_hist fixed to 1 for protocol alignment with single-frame-input baselines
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
from baseline.rnn.rnn import train_rnn
from baseline.rnn.test_rnn import run_test_rnn


SWEEP_TOTAL_BUDGET = [1000]
SWEEP_N_SAMPLES = [1, 5, 10, 20]
SWEEP_N_STEP = [1, 5, 10, 20]

H5_PATHS = ["./data/training_data/trainset_PF_512_dt6_All.h5"]
RESULT_ROOT = "./data/result/baseline/rnn/sweep"
SEED = 42
CUDA_DEVICE = 2
SEQ_IDX = -1
N_STEPS_TEST = 100
GIF_N_FRAMES = 12
GIF_FPS = 4

FIXED_MODEL = {
    "n_hist": 1,
    "T_limit": 30,
    "latent_dim": 32,
    "hidden_dim": 80,
    "num_layers": 1,
    "rnn_type": "gru",
    "dropout": 0.0,
    "lr": 1e-3,
    "grad_clip": 1.0,
    "save_every": 20,
}


def _epochs_from_budget(total_budget: int, n_samples: int) -> int:
    return max(1, int(total_budget) // max(int(n_samples), 1))


def _find_existing_train_dir(
    budget_root: Path,
    h5_paths: list[str],
    n_samples: int,
    n_step: int,
    total_budget: int,
    seed: int,
) -> Path | None:
    n_epochs = _epochs_from_budget(total_budget, n_samples)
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
            cfg.get("h5_paths") == h5_paths
            and cfg.get("n_samples") == [n_samples]
            and int(cfg.get("n_hist", -1)) == FIXED_MODEL["n_hist"]
            and int(cfg.get("n_step", -1)) == n_step
            and cfg.get("T_limit") == FIXED_MODEL["T_limit"]
            and int(cfg.get("n_epochs", -1)) == n_epochs
            and float(cfg.get("lr", -1)) == FIXED_MODEL["lr"]
            and int(cfg.get("hidden_dim", -1)) == FIXED_MODEL["hidden_dim"]
            and int(cfg.get("num_layers", -1)) == FIXED_MODEL["num_layers"]
            and str(cfg.get("rnn_type", "")).lower() == FIXED_MODEL["rnn_type"]
            and int(cfg.get("seed", -1)) == seed
        ):
            return run_dir
    return None


def _cache_artifacts(cache_root: Path, n_samples: int, n_step: int, artifacts: dict) -> dict:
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


def _save_area_curve_grid(run_results: dict, out_path: Path, budget: int) -> None:
    n_rows = len(SWEEP_N_SAMPLES) + 1
    n_cols = len(SWEEP_N_STEP)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 4.0, n_rows * 2.8), squeeze=False, sharex=True, sharey=True)

    ymax = 0.0
    for r in run_results.values():
        if r.get("status") != "ok":
            continue
        ymax = max(ymax, max(r["pred_areas"]), max(r["gt_future_areas"]))
    ymax *= 1.05 if ymax > 0 else 1.0

    for ci, n_step in enumerate(SWEEP_N_STEP):
        ax = axes[0, ci]
        gt_result = None
        for n_samples in SWEEP_N_SAMPLES:
            cand = run_results.get((n_samples, n_step))
            if cand and cand.get("status") == "ok":
                gt_result = cand
                break

        if gt_result is None:
            ax.set_facecolor("#efefef")
            ax.text(0.5, 0.5, "GT N/A", ha="center", va="center", transform=ax.transAxes)
        else:
            t_in = int(gt_result["t_in"])
            gt = np.array(gt_result["gt_future_areas"], dtype=np.float64)
            tx = np.arange(t_in, t_in + len(gt))
            ax.plot(tx, gt, "--", color="tomato", linewidth=1.8)
            ax.set_ylim(0, ymax)

        ax.set_title(f"n_step={n_step}")
        if ci == 0:
            ax.set_ylabel("GT\nMean area")
        ax.grid(True, linestyle="--", alpha=0.35)

    for ri, n_samples in enumerate(SWEEP_N_SAMPLES, start=1):
        for ci, n_step in enumerate(SWEEP_N_STEP):
            ax = axes[ri, ci]
            r = run_results.get((n_samples, n_step))
            if r is None or r.get("status") != "ok":
                ax.set_facecolor("#efefef")
                ax.text(0.5, 0.5, "FAILED", ha="center", va="center", transform=ax.transAxes)
            else:
                t_in = int(r["t_in"])
                pred = np.array(r["pred_areas"], dtype=np.float64)
                gt = np.array(r["gt_future_areas"], dtype=np.float64)
                tx = np.arange(t_in, t_in + len(pred))
                ax.plot(tx, pred, "-o", markersize=2.2, linewidth=1.2, color="steelblue")
                ax.plot(tx, gt, "--", linewidth=1.6, color="tomato")
                ax.set_ylim(0, ymax)
            if ci == 0:
                ax.set_ylabel(f"ns={n_samples}\nMean area")
            if ri == n_rows - 1:
                ax.set_xlabel("Time step")
            ax.grid(True, linestyle="--", alpha=0.35)

    fig.suptitle(f"Latent RNN Sweep - budget={budget}", y=0.995)
    plt.tight_layout(rect=(0, 0, 1, 0.97))
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_sweep_for_budget(budget_root: Path, h5_paths: list[str], total_budget: int, seed: int, device: torch.device) -> dict:
    grid = {
        "total_budget": [total_budget],
        "n_samples": SWEEP_N_SAMPLES,
        "n_step": SWEEP_N_STEP,
    }
    trials = [
        dict(zip(grid.keys(), vals))
        for vals in itertools.product(*[grid[k] for k in grid.keys()])
    ]

    budget_root.mkdir(parents=True, exist_ok=True)
    (budget_root / "sweep_config.json").write_text(
        json.dumps({"grid": grid, "fixed_model": FIXED_MODEL, "num_trials": len(trials)}, indent=4)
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

    run_results = {}
    print(f"[sweep_rnn] budget={total_budget}: {len(trials)} trials")
    for idx, t in enumerate(trials, start=1):
        n_samples = int(t["n_samples"])
        n_step = int(t["n_step"])
        run_key = f"ns{n_samples}_step{n_step}"
        prev = existing_summary_runs.get(run_key)
        if isinstance(prev, dict) and prev.get("status") == "ok":
            print(f"[sweep_rnn] skip completed: {run_key}")
            run_results[(n_samples, n_step)] = prev
            continue
        n_epochs = _epochs_from_budget(total_budget, n_samples)
        print(f"\n[sweep_rnn] budget={total_budget} trial {idx}/{len(trials)}: ns={n_samples}, step={n_step}, epochs={n_epochs}")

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
                train_dir = train_rnn(
                    h5_paths=h5_paths,
                    n_samples=[n_samples for _ in h5_paths],
                    n_hist=FIXED_MODEL["n_hist"],
                    n_step=n_step,
                    T_limit=FIXED_MODEL["T_limit"],
                    latent_dim=FIXED_MODEL["latent_dim"],
                    hidden_dim=FIXED_MODEL["hidden_dim"],
                    num_layers=FIXED_MODEL["num_layers"],
                    rnn_type=FIXED_MODEL["rnn_type"],
                    dropout=FIXED_MODEL["dropout"],
                    n_epochs=n_epochs,
                    lr=FIXED_MODEL["lr"],
                    grad_clip=FIXED_MODEL["grad_clip"],
                    save_every=FIXED_MODEL["save_every"],
                    result_dir=str(budget_root),
                    seed=seed,
                    device=device,
                )
            else:
                print(f"[sweep_rnn] Reusing existing training run: {train_dir}")

            ckpt = train_dir / "checkpoints" / "final.pt"
            _, artifacts = run_test_rnn(
                ckpt_path=str(ckpt),
                h5_path=h5_paths[0],
                seq_idx=SEQ_IDX,
                n_steps=N_STEPS_TEST,
                result_dir=str(budget_root),
                device=device,
                return_artifacts=True,
            )
            run_results[(n_samples, n_step)] = {"status": "ok", **_cache_artifacts(cache_root, n_samples, n_step, artifacts)}

        except Exception as e:
            traceback.print_exc()
            run_results[(n_samples, n_step)] = {"status": "failed", "error": repr(e)}

    _save_area_curve_grid(run_results, summary_dir / "grain_area_curve_grid.png", budget=total_budget)

    summary = {
        "model": "latent_rnn",
        "total_budget": total_budget,
        "grid": {"n_samples": SWEEP_N_SAMPLES, "n_step": SWEEP_N_STEP},
        "fixed_model": FIXED_MODEL,
        "result_root": str(budget_root),
        "runs": {
            f"ns{ns}_step{st}": run_results[(ns, st)]
            for ns in SWEEP_N_SAMPLES
            for st in SWEEP_N_STEP
            if (ns, st) in run_results
        },
    }
    (summary_dir / "sweep_summary.json").write_text(json.dumps(summary, indent=4))
    wrote_ecr = save_grid_gif(
        run_results=run_results,
        n_samples_list=SWEEP_N_SAMPLES,
        n_step_list=SWEEP_N_STEP,
        out_path=summary_dir / "ecr_grid.gif",
        kind="ecr",
        n_frames=GIF_N_FRAMES,
        fps=GIF_FPS,
        title_prefix="Latent RNN",
    )
    wrote_id = save_grid_gif(
        run_results=run_results,
        n_samples_list=SWEEP_N_SAMPLES,
        n_step_list=SWEEP_N_STEP,
        out_path=summary_dir / "id_grid.gif",
        kind="id",
        n_frames=GIF_N_FRAMES,
        fps=GIF_FPS,
        title_prefix="Latent RNN",
    )
    if wrote_ecr:
        print(f"[sweep_rnn] Saved GIF -> {summary_dir / 'ecr_grid.gif'}")
    if wrote_id:
        print(f"[sweep_rnn] Saved GIF -> {summary_dir / 'id_grid.gif'}")
    print(f"[sweep_rnn] Saved summary -> {summary_dir / 'sweep_summary.json'}")
    return summary


def run_sweep_all_budgets(
    h5_paths: list[str] = H5_PATHS,
    result_root: str = RESULT_ROOT,
    seed: int = SEED,
    cuda_device: int = CUDA_DEVICE,
) -> None:
    device = torch.device(f"cuda:{cuda_device}") if torch.cuda.is_available() else torch.device("cpu")
    root = Path(result_root)
    root.mkdir(parents=True, exist_ok=True)

    for b in SWEEP_TOTAL_BUDGET:
        run_sweep_for_budget(
            budget_root=root / f"budget{b}",
            h5_paths=h5_paths,
            total_budget=b,
            seed=seed,
            device=device,
        )


if __name__ == "__main__":
    run_sweep_all_budgets()
