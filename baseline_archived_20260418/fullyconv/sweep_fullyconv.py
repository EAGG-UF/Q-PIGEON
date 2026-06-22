from __future__ import annotations

import itertools
import json
import os
import sys
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True, write_through=True)
print("[sweep_fullyconv] bootstrapping imports...")


SWEEP_N_SAMPLES = [1, 5, 10, 20]
SWEEP_N_STEP = [1, 5, 10, 20]
TOTAL_BUDGET = 1000
H5_PATHS = ["./data/training_data/trainset_PF_512_dt6_All.h5"]
RESULT_ROOT = "./data/result/baseline/fullyconv_qa"
CUDA_DEVICE: int | None = 1
SEQ_IDX = -1
N_STEPS_TEST = 100
SEED = 42
T_LIMIT = 100
LR = 3e-4
HIDDEN_CH = 48
DEPTH = 6
GRAD_CLIP = 1.0
SAVE_EVERY = 10
FPS = 4
GIF_N_FRAMES = 12
SAVE_SWEEP_SUMMARY_ANIMATION = True


def resolve_device(cuda_device: int | None) -> torch.device:
    if torch.cuda.is_available():
        if cuda_device is None:
            return torch.device("cuda")
        return torch.device(f"cuda:{cuda_device}")
    return torch.device("cpu")


def main() -> None:
    from baseline.fullyconv.test_fullyconv_qa import run_test_fullyconv_qa
    from baseline.fullyconv.train_fullyconv_qa import train_fullyconv_qa
    from baseline.sweep_utils import (
        build_run_or_skip,
        save_final_loss_heatmap,
        save_loss_curve_grid,
        save_sweep_grid_animation,
    )

    device = resolve_device(CUDA_DEVICE)
    print(f"[sweep_fullyconv] device={device} result_root={RESULT_ROOT}")
    summary: dict[str, dict] = {}
    run_results: dict[tuple[int, int], dict] = {}

    for n_samples, n_step in itertools.product(SWEEP_N_SAMPLES, SWEEP_N_STEP):
        print(f"[sweep_fullyconv] start ns={n_samples} n_step={n_step}")
        result = build_run_or_skip(
            model_name="fullyconv_qa",
            result_root=RESULT_ROOT,
            expected_train_cfg={
                "model": {"in_ch": 3, "hidden_ch": HIDDEN_CH, "depth": DEPTH, "out_ch": 3},
                "training": {
                    "protocol": "qpigeon_aligned_shared_one_step_rollout_final_supervision",
                    "n_step": n_step,
                    "total_budget": TOTAL_BUDGET,
                    "t_limit": T_LIMIT,
                    "lr": LR,
                    "grad_clip": GRAD_CLIP,
                    "save_every": SAVE_EVERY,
                },
                "data": {
                    "h5_paths": H5_PATHS,
                    "n_samples": [n_samples],
                    "total_sequences": n_samples,
                },
                "compute": {"seed": SEED},
            },
            train_fn=train_fullyconv_qa,
            train_kwargs={
                "h5_paths": H5_PATHS,
                "n_samples": [n_samples],
                "total_budget": TOTAL_BUDGET,
                "n_step": n_step,
                "t_limit": T_LIMIT,
                "lr": LR,
                "hidden_ch": HIDDEN_CH,
                "depth": DEPTH,
                "grad_clip": GRAD_CLIP,
                "save_every": SAVE_EVERY,
                "result_dir": RESULT_ROOT,
                "seed": SEED,
                "device": device,
            },
            test_fn=run_test_fullyconv_qa,
            test_kwargs={
                "h5_path": H5_PATHS[0],
                "seq_idx": SEQ_IDX,
                "n_steps": N_STEPS_TEST,
                "result_dir": RESULT_ROOT,
                "device": device,
            },
            render_title="Fully-conv-QA",
        )
        run_results[(n_samples, n_step)] = result
        summary[f"ns{n_samples}_step{n_step}"] = result
        print(f"[sweep_fullyconv] done ns={n_samples} n_step={n_step} status={result.get('status')}")

    summary_dir = Path(RESULT_ROOT) / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    print("[sweep_fullyconv] building summary figures")
    save_loss_curve_grid(run_results, SWEEP_N_SAMPLES, SWEEP_N_STEP, summary_dir / "loss_curve_grid.png", "Fully-conv-QA Loss Curves")
    save_final_loss_heatmap(run_results, SWEEP_N_SAMPLES, SWEEP_N_STEP, summary_dir / "final_loss_heatmap.png", "Fully-conv-QA Final Loss")
    if SAVE_SWEEP_SUMMARY_ANIMATION:
        save_sweep_grid_animation(
            run_results,
            SWEEP_N_SAMPLES,
            SWEEP_N_STEP,
            summary_dir / "boundary_sweep.gif",
            title="Fully-conv-QA Sweep",
            kind="boundary",
            fps=FPS,
            n_frames=GIF_N_FRAMES,
        )
        save_sweep_grid_animation(
            run_results,
            SWEEP_N_SAMPLES,
            SWEEP_N_STEP,
            summary_dir / "distance_sweep.gif",
            title="Fully-conv-QA Sweep",
            kind="distance",
            fps=FPS,
            n_frames=GIF_N_FRAMES,
        )
        save_sweep_grid_animation(
            run_results,
            SWEEP_N_SAMPLES,
            SWEEP_N_STEP,
            summary_dir / "ecr_sweep.gif",
            title="Fully-conv-QA Sweep",
            kind="ecr",
            fps=FPS,
            n_frames=GIF_N_FRAMES,
        )
        save_sweep_grid_animation(
            run_results,
            SWEEP_N_SAMPLES,
            SWEEP_N_STEP,
            summary_dir / "reconstructed_sweep.gif",
            title="Fully-conv-QA Sweep",
            kind="reconstructed",
            fps=FPS,
            n_frames=GIF_N_FRAMES,
        )

    out_path = summary_dir / "summary_fullyconv_qa.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=4)
    print(f"[sweep_fullyconv] wrote {out_path}")


if __name__ == "__main__":
    main()
