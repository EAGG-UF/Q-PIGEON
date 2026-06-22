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
print("[sweep_deeponet] bootstrapping imports...")


SWEEP_N_SAMPLES = [1, 5, 10, 20]
SWEEP_N_STEP = [1, 5, 10, 20]
TOTAL_BUDGET = 1000
H5_PATHS = ["./data/training_data/trainset_PF_512_dt6_All.h5"]
RESULT_ROOT = "./data/result/baseline/deeponet_qa"
CUDA_DEVICE: int | None = 0
SEQ_IDX = -1
N_STEPS_TEST = 100
SEED = 42
AE_T_LIMIT = 100
T_LIMIT = 100
LATENT_DIM = 196
P = 1960
AE_LR = 1e-3
DON_LR = 1e-3
AE_BATCH_SIZE = 32
DON_BATCH_SIZE = 64
AE_SAVE_EVERY = 20
DON_SAVE_EVERY = 500
FPS = 4
GIF_N_FRAMES = 12
SAVE_SWEEP_SUMMARY_ANIMATION = True


def resolve_device(cuda_device: int | None) -> torch.device:
    if torch.cuda.is_available():
        if cuda_device is None:
            return torch.device("cuda")
        return torch.device(f"cuda:{cuda_device}")
    return torch.device("cpu")


def _find_matching_train_run(result_root: str | Path, expected_cfg: dict) -> tuple[Path, Path] | None:
    train_root = Path(result_root) / "train"
    if not train_root.exists():
        return None
    for cfg_path in sorted(train_root.glob("*/config.json"), reverse=True):
        try:
            cfg = json.loads(cfg_path.read_text())
        except Exception:
            continue
        run_dir = cfg_path.parent
        ckpt = run_dir / "checkpoints" / "final.pt"
        if not ckpt.exists():
            continue
        ae_ckpt_path = cfg.get("training", {}).get("ae_ckpt_path")
        if not ae_ckpt_path:
            continue
        ae_ckpt = Path(ae_ckpt_path)
        if not ae_ckpt.exists():
            continue
        ok = True
        for k, v in expected_cfg.items():
            if isinstance(v, dict):
                for kk, vv in v.items():
                    if cfg.get(k, {}).get(kk) != vv:
                        ok = False
                        break
            else:
                if cfg.get(k) != v:
                    ok = False
            if not ok:
                break
        if ok:
            return ae_ckpt, ckpt
    return None


def main() -> None:
    from baseline.deeponet.deeponet import train_oommen2022
    from baseline.deeponet.test_deeponet import run_test_deeponet
    from baseline.sweep_utils import (
        load_loss_history,
        save_final_loss_heatmap,
        save_loss_curve_grid,
        save_sweep_grid_animation,
    )

    device = resolve_device(CUDA_DEVICE)
    print(f"[sweep_deeponet] device={device} result_root={RESULT_ROOT}")
    summary: dict[str, dict] = {}
    run_results: dict[tuple[int, int], dict] = {}

    for n_samples, n_step in itertools.product(SWEEP_N_SAMPLES, SWEEP_N_STEP):
        print(f"[sweep_deeponet] start ns={n_samples} n_step={n_step}")
        expected_cfg = {
            "model": {
                "family": "deeponet_qa",
                "input_representation": "qa_channels_ae_latent",
                "ae_pretraining": True,
                "latent_dim": LATENT_DIM,
                "p": P,
                "n_hist": 1,
                "out_ch": 3,
            },
            "training": {
                "protocol": "qpigeon_aligned_shared_one_step_rollout_final_supervision",
                "n_step": n_step,
                "total_budget": TOTAL_BUDGET,
                "t_limit": T_LIMIT,
                "lr": DON_LR,
                "save_every": DON_SAVE_EVERY,
            },
            "data": {
                "h5_paths": H5_PATHS,
                "n_samples": [n_samples],
                "total_sequences": n_samples,
            },
            "compute": {"seed": SEED},
        }
        found = _find_matching_train_run(RESULT_ROOT, expected_cfg)
        if found is None:
            _, _, ae_dir, don_dir = train_oommen2022(
                h5_paths=H5_PATHS,
                n_samples=[n_samples],
                latent_dim=LATENT_DIM,
                p=P,
                ae_T_limit=AE_T_LIMIT,
                n_hist=1,
                n_step=n_step,
                T_limit=T_LIMIT,
                total_budget=TOTAL_BUDGET,
                ae_lr=AE_LR,
                don_lr=DON_LR,
                ae_batch_size=AE_BATCH_SIZE,
                don_batch_size=DON_BATCH_SIZE,
                ae_save_every=AE_SAVE_EVERY,
                don_save_every=DON_SAVE_EVERY,
                result_dir=RESULT_ROOT,
                seed=SEED,
                device=device,
            )
            ae_ckpt = ae_dir / "checkpoints" / "final.pt"
            don_ckpt = don_dir / "checkpoints" / "final.pt"
        else:
            ae_ckpt, don_ckpt = found

        metrics, artifacts = run_test_deeponet(
            don_ckpt_path=str(don_ckpt),
            ae_ckpt_path=str(ae_ckpt),
            h5_path=H5_PATHS[0],
            seq_idx=SEQ_IDX,
            n_steps=N_STEPS_TEST,
            result_dir=RESULT_ROOT,
            device=device,
            return_artifacts=True,
        )
        run_dir = don_ckpt.parent.parent
        test_dir = Path(RESULT_ROOT) / "test" / run_dir.name
        run_results[(n_samples, n_step)] = {
            "status": "ok",
            "run_dir": str(run_dir),
            "test_dir": str(test_dir),
            "metrics": metrics,
            "loss_history_path": str(run_dir / "loss_history.json"),
            "loss_curve_path": str(run_dir / "loss_curve.png"),
            "final_loss": float(load_loss_history(run_dir)[-1]) if load_loss_history(run_dir) else None,
            "pred_channels_path": str(test_dir / "pred_channels.npy"),
            "pred_labels_path": str(test_dir / "pred_labels.npy"),
            "gt_ids_path": str(test_dir / "gt_ids.npy"),
            "boundary_gif_path": str(test_dir / "boundary_rollout.gif"),
            "distance_gif_path": str(test_dir / "distance_rollout.gif"),
            "ecr_gif_path": str(test_dir / "ecr_rollout.gif"),
            "reconstructed_gif_path": str(test_dir / "reconstructed_rollout.gif"),
        }
        summary[f"ns{n_samples}_step{n_step}"] = run_results[(n_samples, n_step)]
        print(f"[sweep_deeponet] done ns={n_samples} n_step={n_step} status=ok")

    summary_dir = Path(RESULT_ROOT) / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    save_loss_curve_grid(run_results, SWEEP_N_SAMPLES, SWEEP_N_STEP, summary_dir / "loss_curve_grid.png", "DeepONet-QA Loss Curves")
    save_final_loss_heatmap(run_results, SWEEP_N_SAMPLES, SWEEP_N_STEP, summary_dir / "final_loss_heatmap.png", "DeepONet-QA Final Loss")
    if SAVE_SWEEP_SUMMARY_ANIMATION:
        for kind in ("boundary", "distance", "ecr", "reconstructed"):
            save_sweep_grid_animation(
                run_results,
                SWEEP_N_SAMPLES,
                SWEEP_N_STEP,
                summary_dir / f"{kind}_sweep.gif",
                title="DeepONet-QA Sweep",
                kind=kind,
                fps=FPS,
                n_frames=GIF_N_FRAMES,
            )

    out_path = summary_dir / "summary_deeponet_qa.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=4)
    print(f"[sweep_deeponet] wrote {out_path}")


if __name__ == "__main__":
    main()
