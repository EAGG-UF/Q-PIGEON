#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
baseline/deeponet/sweep_deeponet.py

Unified QPIGEON-style sweep for DeepONet baseline.

- budgets: [1000]
- per-budget folder with independent train/test/summary
- grid: n_samples x n_step
- n_hist fixed to 1 for protocol alignment with single-frame-input baselines

Note:
DeepONet summary uses mean_relative_l2 heatmap since this baseline's native
inference output is relative-L2 based.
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
from baseline.deeponet.deeponet import train_oommen2022
from baseline.deeponet.test_deeponet import run_test_deeponet


SWEEP_TOTAL_BUDGET = [1000]
SWEEP_N_SAMPLES = [1, 5, 10, 20]
SWEEP_N_STEP = [1, 5, 10, 20]

H5_PATHS = ["./data/training_data/trainset_PF_512_dt6_All.h5"]
RESULT_ROOT = "./data/result/baseline/deeponet/sweep"
SEED = 10
CUDA_DEVICE = 4
SEQ_IDX = -1
GIF_N_FRAMES = 12
GIF_FPS = 4

FIXED_MODEL = {
    "latent_dim": 196,
    "p": 1960,
    "ae_T_limit": 100,
    "n_hist": 1,
    "T_limit": 30,
    "ae_lr": 1e-3,
    "don_lr": 1e-3,
    "ae_batch_size": 32,
    "don_batch_size": 64,
    "ae_save_every": 20,
    "don_save_every": 500,
    "early_time_repeat": 4,
}


def _epochs_from_budget(total_budget: int, n_samples: int) -> int:
    return max(1, int(total_budget) // max(int(n_samples), 1))


def _find_existing_don_run(
    budget_root: Path,
    h5_paths: list[str],
    n_samples: int,
    n_step: int,
    total_budget: int,
    seed: int,
) -> tuple[Path, Path] | None:
    don_epochs = _epochs_from_budget(total_budget, n_samples)
    ae_epochs = _epochs_from_budget(total_budget, n_samples)

    train_root = budget_root / "train"
    if not train_root.exists():
        return None

    for cfg_path in sorted(train_root.glob("*/config.json")):
        try:
            cfg = json.loads(cfg_path.read_text())
        except Exception:
            continue

        don_run_dir = cfg_path.parent
        don_ckpt = don_run_dir / "checkpoints" / "final.pt"
        if not don_ckpt.exists():
            continue

        ae_ckpt_path = cfg.get("ae_ckpt_path")
        if not ae_ckpt_path:
            continue
        ae_ckpt = Path(ae_ckpt_path)
        if not ae_ckpt.exists():
            continue

        if (
            cfg.get("h5_paths") == h5_paths
            and cfg.get("n_samples") == [n_samples]
            and int(cfg.get("n_hist", -1)) == FIXED_MODEL["n_hist"]
            and int(cfg.get("n_step", -1)) == n_step
            and cfg.get("T_limit") == FIXED_MODEL["T_limit"]
            and int(cfg.get("p", -1)) == FIXED_MODEL["p"]
            and int(cfg.get("n_epochs", -1)) == don_epochs
            and float(cfg.get("lr", -1)) == FIXED_MODEL["don_lr"]
            and int(cfg.get("batch_size", -1)) == FIXED_MODEL["don_batch_size"]
            and int(cfg.get("seed", -1)) == seed
        ):
            # Also check AE config consistency
            try:
                ae_cfg = json.loads((ae_ckpt.parent.parent / "config.json").read_text())
            except Exception:
                continue
            if (
                ae_cfg.get("h5_paths") == h5_paths
                and ae_cfg.get("n_samples") == [n_samples]
                and int(ae_cfg.get("latent_dim", -1)) == FIXED_MODEL["latent_dim"]
                and int(ae_cfg.get("n_epochs", -1)) == ae_epochs
                and float(ae_cfg.get("lr", -1)) == FIXED_MODEL["ae_lr"]
                and int(ae_cfg.get("batch_size", -1)) == FIXED_MODEL["ae_batch_size"]
                and int(ae_cfg.get("seed", -1)) == seed
            ):
                return ae_ckpt, don_ckpt

    return None


def _save_rel_l2_grid(run_results: dict, out_path: Path, budget: int) -> None:
    mat = np.full((len(SWEEP_N_SAMPLES), len(SWEEP_N_STEP)), np.nan, dtype=np.float64)
    for ri, ns in enumerate(SWEEP_N_SAMPLES):
        for ci, st in enumerate(SWEEP_N_STEP):
            r = run_results.get((ns, st))
            if r and r.get("status") == "ok":
                mat[ri, ci] = float(r.get("mean_relative_l2", np.nan))

    fig, ax = plt.subplots(figsize=(1.2 * len(SWEEP_N_STEP) + 4, 1.0 * len(SWEEP_N_SAMPLES) + 3))
    im = ax.imshow(mat, interpolation="nearest", aspect="auto")
    ax.set_xticks(range(len(SWEEP_N_STEP)))
    ax.set_xticklabels(SWEEP_N_STEP)
    ax.set_yticks(range(len(SWEEP_N_SAMPLES)))
    ax.set_yticklabels(SWEEP_N_SAMPLES)
    ax.set_xlabel("n_step")
    ax.set_ylabel("n_samples")
    ax.set_title(f"DeepONet mean relative L2 - budget={budget}")

    for ri in range(len(SWEEP_N_SAMPLES)):
        for ci in range(len(SWEEP_N_STEP)):
            val = mat[ri, ci]
            txt = "NA" if np.isnan(val) else f"{val:.4f}"
            ax.text(ci, ri, txt, ha="center", va="center", fontsize=8, color="white")

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("mean relative L2")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _cache_artifacts(cache_root: Path, n_samples: int, n_step: int, artifacts: dict) -> dict:
    run_cache = cache_root / f"ns{n_samples}_step{n_step}"
    run_cache.mkdir(parents=True, exist_ok=True)
    out = {
        "run_name": artifacts["run_name"],
        "n_step": int(artifacts["n_step"]),
    }
    for k in ("pred_ecr", "gt_future_ecr"):
        p = run_cache / f"{k}.npy"
        np.save(p, artifacts[k])
        out[f"{k}_path"] = str(p)
    return out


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
    print(f"[sweep_deeponet] budget={total_budget}: {len(trials)} trials")
    for idx, t in enumerate(trials, start=1):
        n_samples = int(t["n_samples"])
        n_step = int(t["n_step"])
        run_key = f"ns{n_samples}_step{n_step}"
        prev = existing_summary_runs.get(run_key)
        if isinstance(prev, dict) and prev.get("status") == "ok":
            print(f"[sweep_deeponet] skip completed: {run_key}")
            run_results[(n_samples, n_step)] = prev
            continue
        ae_epochs = _epochs_from_budget(total_budget, n_samples)
        don_epochs = _epochs_from_budget(total_budget, n_samples)
        print(
            f"\n[sweep_deeponet] budget={total_budget} trial {idx}/{len(trials)}: "
            f"ns={n_samples}, step={n_step}, ae_ep={ae_epochs}, don_ep={don_epochs}"
        )

        try:
            ckpts = _find_existing_don_run(
                budget_root=budget_root,
                h5_paths=h5_paths,
                n_samples=n_samples,
                n_step=n_step,
                total_budget=total_budget,
                seed=seed,
            )

            if ckpts is None:
                _, _, ae_dir, don_dir = train_oommen2022(
                    h5_paths=h5_paths,
                    n_samples=[n_samples for _ in h5_paths],
                    latent_dim=FIXED_MODEL["latent_dim"],
                    p=FIXED_MODEL["p"],
                    ae_T_limit=FIXED_MODEL["ae_T_limit"],
                    n_hist=FIXED_MODEL["n_hist"],
                    n_step=n_step,
                    T_limit=FIXED_MODEL["T_limit"],
                    ae_epochs=ae_epochs,
                    don_epochs=don_epochs,
                    ae_lr=FIXED_MODEL["ae_lr"],
                    don_lr=FIXED_MODEL["don_lr"],
                    ae_batch_size=FIXED_MODEL["ae_batch_size"],
                    don_batch_size=FIXED_MODEL["don_batch_size"],
                    ae_save_every=FIXED_MODEL["ae_save_every"],
                    don_save_every=FIXED_MODEL["don_save_every"],
                    early_time_repeat=FIXED_MODEL["early_time_repeat"],
                    result_dir=str(budget_root),
                    seed=seed,
                    device=device,
                )
                ae_ckpt = ae_dir / "checkpoints" / "final.pt"
                don_ckpt = don_dir / "checkpoints" / "final.pt"
            else:
                ae_ckpt, don_ckpt = ckpts
                print(f"[sweep_deeponet] Reusing existing run: {don_ckpt.parent.parent}")

            metrics, artifacts = run_test_deeponet(
                don_ckpt_path=str(don_ckpt),
                ae_ckpt_path=str(ae_ckpt),
                h5_path=h5_paths[0],
                seq_idx=SEQ_IDX,
                result_dir=str(budget_root),
                device=device,
                return_artifacts=True,
            )

            run_results[(n_samples, n_step)] = {
                "status": "ok",
                "ae_ckpt": str(ae_ckpt),
                "don_ckpt": str(don_ckpt),
                "mean_relative_l2": float(metrics.get("mean_relative_l2", np.nan)),
                "n_hist": int(metrics.get("n_hist", FIXED_MODEL["n_hist"])),
                "n_step": int(metrics.get("n_step", n_step)),
                "T_use": int(metrics.get("T_use", 0)),
                **_cache_artifacts(cache_root, n_samples, n_step, artifacts),
            }

        except Exception as e:
            traceback.print_exc()
            run_results[(n_samples, n_step)] = {"status": "failed", "error": repr(e)}

    _save_rel_l2_grid(run_results, summary_dir / "mean_rel_l2_grid.png", budget=total_budget)

    summary = {
        "model": "deeponet",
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
        title_prefix="DeepONet",
    )
    if wrote_ecr:
        print(f"[sweep_deeponet] Saved GIF -> {summary_dir / 'ecr_grid.gif'}")
    print(f"[sweep_deeponet] Saved summary -> {summary_dir / 'sweep_summary.json'}")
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
