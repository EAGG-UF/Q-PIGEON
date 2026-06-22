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

FEATURES = ["boundary", "distance", "ecr"]
SWEEP_N_SAMPLES = [1, 5, 10, 20]
SWEEP_N_STEP = [1, 5, 10, 15, 20]
TOTAL_BUDGET = 1000
H5_PATHS = ["./data/training_data/trainset_PF_512_dt6_All.h5"]
RESULT_ROOT = "./data/result/baseline_single_feature/rnn"
CUDA_DEVICE: int | None = 2
SEQ_IDX = -1
N_STEPS_TEST = 100
SEED_LIST = [10, 20, 30, 40, 50]
T_LIMIT = 100
LATENT_DIM = 32
HIDDEN_DIM = 80
NUM_LAYERS = 1
RNN_TYPE = "gru"
DROPOUT = 0.0
LR = 1e-3
GRAD_CLIP = 1.0
SAVE_EVERY = 20


def resolve_device(cuda_device: int | None) -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda" if cuda_device is None else f"cuda:{cuda_device}")
    return torch.device("cpu")


def main() -> None:
    from baseline.rnn.rnn_single import run_test_rnn_single, train_rnn_single
    from baseline.sweep_utils import build_run_or_skip

    device = resolve_device(CUDA_DEVICE)
    summary: dict[str, dict] = {}
    for feature_name, n_samples, n_step, seed in itertools.product(FEATURES, SWEEP_N_SAMPLES, SWEEP_N_STEP, SEED_LIST):
        feature_root = str(Path(RESULT_ROOT) / feature_name)
        result = build_run_or_skip(
            model_name="rnn_single",
            result_root=feature_root,
            expected_train_cfg={
                "feature_name": feature_name,
                "model": {
                    "family": "latent_rnn_single_feature",
                    "input_representation": f"{feature_name}_pca",
                    "latent_dim": LATENT_DIM,
                    "hidden_dim": HIDDEN_DIM,
                    "num_layers": NUM_LAYERS,
                    "rnn_type": RNN_TYPE,
                    "dropout": DROPOUT,
                    "n_hist": 1,
                    "out_ch": 1,
                },
                "training": {
                    "protocol": "qpigeon_featurewise_one_step_rollout_final_supervision",
                    "n_step": n_step,
                    "total_budget": TOTAL_BUDGET,
                    "t_limit": T_LIMIT,
                    "lr": LR,
                    "grad_clip": GRAD_CLIP,
                    "save_every": SAVE_EVERY,
                },
                "data": {"h5_paths": H5_PATHS, "n_samples": [n_samples], "total_sequences": n_samples},
                "compute": {"seed": seed},
            },
            train_fn=train_rnn_single,
            train_kwargs={
                "h5_paths": H5_PATHS,
                "n_samples": [n_samples],
                "feature_name": feature_name,
                "total_budget": TOTAL_BUDGET,
                "n_hist": 1,
                "n_step": n_step,
                "T_limit": T_LIMIT,
                "latent_dim": LATENT_DIM,
                "hidden_dim": HIDDEN_DIM,
                "num_layers": NUM_LAYERS,
                "rnn_type": RNN_TYPE,
                "dropout": DROPOUT,
                "lr": LR,
                "grad_clip": GRAD_CLIP,
                "save_every": SAVE_EVERY,
                "result_dir": feature_root,
                "seed": seed,
                "device": device,
            },
            test_fn=run_test_rnn_single,
            test_kwargs={
                "h5_path": H5_PATHS[0],
                "feature_name": feature_name,
                "seq_idx": SEQ_IDX,
                "n_steps": N_STEPS_TEST,
                "result_dir": feature_root,
                "device": device,
            },
        )
        summary[f"{feature_name}_ns{n_samples}_step{n_step}_seed{seed}"] = result

    out_path = Path(RESULT_ROOT) / "summary_rnn_single.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=4)


if __name__ == "__main__":
    main()
