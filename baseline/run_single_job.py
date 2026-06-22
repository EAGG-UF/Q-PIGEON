from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

from baseline.job_specs import H5_PATHS, N_STEPS_TEST, SEQ_IDX, T_LIMIT, TOTAL_BUDGET
from baseline.sweep_utils import build_run_or_skip


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one baseline parameter point.")
    parser.add_argument("--model", required=True, choices=["fullyconv", "unet", "convlstm", "primme"])
    parser.add_argument("--feature", choices=["boundary", "distance", "ecr"], default=None)
    parser.add_argument("--n-samples", type=int, required=True)
    parser.add_argument("--n-step", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--cuda-device", type=int, required=True)
    parser.add_argument("--result-root", type=Path, default=Path("./data/result/baseline_single_feature"))
    return parser.parse_args()


def _device(cuda_device: int) -> torch.device:
    if torch.cuda.is_available():
        return torch.device(f"cuda:{cuda_device}")
    return torch.device("cpu")


def run_fullyconv(args: argparse.Namespace) -> dict:
    from baseline.fullyconv.test_fullyconv_single import run_test_fullyconv_single
    from baseline.fullyconv.train_fullyconv_single import train_fullyconv_single

    if args.feature is None:
        raise ValueError("--feature is required for fullyconv")
    hidden_ch = 48
    depth = 6
    padding_mode = "circular"
    lr = 3e-4
    grad_clip = 1.0
    save_every = 10
    feature_root = str(args.result_root / "fullyconv" / args.feature)
    device = _device(args.cuda_device)

    return build_run_or_skip(
        model_name="fullyconv_single",
        result_root=feature_root,
        expected_train_cfg={
            "feature_name": args.feature,
            "model": {
                "in_ch": 1,
                "hidden_ch": hidden_ch,
                "depth": depth,
                "out_ch": 1,
                "padding_mode": padding_mode,
            },
            "training": {
                "protocol": "qpigeon_featurewise_one_step_rollout_final_supervision",
                "n_step": args.n_step,
                "total_budget": TOTAL_BUDGET,
                "t_limit": T_LIMIT,
                "lr": lr,
                "grad_clip": grad_clip,
                "save_every": save_every,
            },
            "data": {"h5_paths": H5_PATHS, "n_samples": [args.n_samples], "total_sequences": args.n_samples},
            "compute": {"seed": args.seed},
        },
        train_fn=train_fullyconv_single,
        train_kwargs={
            "h5_paths": H5_PATHS,
            "n_samples": [args.n_samples],
            "feature_name": args.feature,
            "total_budget": TOTAL_BUDGET,
            "n_step": args.n_step,
            "t_limit": T_LIMIT,
            "lr": lr,
            "hidden_ch": hidden_ch,
            "depth": depth,
            "padding_mode": padding_mode,
            "grad_clip": grad_clip,
            "save_every": save_every,
            "result_dir": feature_root,
            "seed": args.seed,
            "device": device,
        },
        test_fn=run_test_fullyconv_single,
        test_kwargs={
            "h5_path": H5_PATHS[0],
            "feature_name": args.feature,
            "seq_idx": SEQ_IDX,
            "n_steps": N_STEPS_TEST,
            "result_dir": feature_root,
            "device": device,
        },
    )


def run_unet(args: argparse.Namespace) -> dict:
    from baseline.unet.test_unet_single import run_test_unet_single
    from baseline.unet.train_unet_single import train_unet_single

    if args.feature is None:
        raise ValueError("--feature is required for unet")
    base_ch = 32
    padding_mode = "circular"
    lr = 3e-4
    grad_clip = 1.0
    save_every = 10
    feature_root = str(args.result_root / "unet" / args.feature)
    device = _device(args.cuda_device)

    return build_run_or_skip(
        model_name="unet_single",
        result_root=feature_root,
        expected_train_cfg={
            "feature_name": args.feature,
            "model": {"in_ch": 1, "base_ch": base_ch, "out_ch": 1, "padding_mode": padding_mode},
            "training": {
                "protocol": "qpigeon_featurewise_one_step_rollout_final_supervision",
                "n_step": args.n_step,
                "total_budget": TOTAL_BUDGET,
                "t_limit": T_LIMIT,
                "lr": lr,
                "grad_clip": grad_clip,
                "save_every": save_every,
            },
            "data": {"h5_paths": H5_PATHS, "n_samples": [args.n_samples], "total_sequences": args.n_samples},
            "compute": {"seed": args.seed},
        },
        train_fn=train_unet_single,
        train_kwargs={
            "h5_paths": H5_PATHS,
            "n_samples": [args.n_samples],
            "feature_name": args.feature,
            "total_budget": TOTAL_BUDGET,
            "n_step": args.n_step,
            "t_limit": T_LIMIT,
            "lr": lr,
            "base_ch": base_ch,
            "padding_mode": padding_mode,
            "grad_clip": grad_clip,
            "save_every": save_every,
            "result_dir": feature_root,
            "seed": args.seed,
            "device": device,
        },
        test_fn=run_test_unet_single,
        test_kwargs={
            "h5_path": H5_PATHS[0],
            "feature_name": args.feature,
            "seq_idx": SEQ_IDX,
            "n_steps": N_STEPS_TEST,
            "result_dir": feature_root,
            "device": device,
        },
    )


def run_convlstm(args: argparse.Namespace) -> dict:
    from baseline.convlstm.test_convlstm_single import run_test_convlstm_single
    from baseline.convlstm.train_convlstm_single import train_convlstm_single

    if args.feature is None:
        raise ValueError("--feature is required for convlstm")
    base_ch = 32
    lstm_hid = None
    lstm_layers = 2
    padding_mode = "circular"
    lr = 1e-4
    loss_t = 20
    loss_e = 60
    grad_clip = 1.0
    save_every = 10
    feature_root = str(args.result_root / "convlstm" / args.feature)
    device = _device(args.cuda_device)

    return build_run_or_skip(
        model_name="convlstm_single",
        result_root=feature_root,
        expected_train_cfg={
            "feature_name": args.feature,
            "model": {
                "in_ch": 1,
                "base_ch": base_ch,
                "lstm_hid": lstm_hid,
                "lstm_layers": lstm_layers,
                "padding_mode": padding_mode,
            },
            "training": {
                "protocol": "qpigeon_featurewise_one_step_rollout_final_supervision",
                "n_step": args.n_step,
                "total_budget": TOTAL_BUDGET,
                "t_limit": T_LIMIT,
                "lr": lr,
                "grad_clip": grad_clip,
                "save_every": save_every,
                "loss_t": loss_t,
                "loss_e": loss_e,
            },
            "data": {"h5_paths": H5_PATHS, "n_samples": [args.n_samples], "total_sequences": args.n_samples},
            "compute": {"seed": args.seed},
        },
        train_fn=train_convlstm_single,
        train_kwargs={
            "h5_paths": H5_PATHS,
            "n_samples": [args.n_samples],
            "feature_name": args.feature,
            "total_budget": TOTAL_BUDGET,
            "n_step": args.n_step,
            "t_limit": T_LIMIT,
            "lr": lr,
            "base_ch": base_ch,
            "lstm_hid": lstm_hid,
            "lstm_layers": lstm_layers,
            "padding_mode": padding_mode,
            "loss_t": loss_t,
            "loss_e": loss_e,
            "grad_clip": grad_clip,
            "save_every": save_every,
            "result_dir": feature_root,
            "seed": args.seed,
            "device": device,
        },
        test_fn=run_test_convlstm_single,
        test_kwargs={
            "h5_path": H5_PATHS[0],
            "feature_name": args.feature,
            "seq_idx": SEQ_IDX,
            "n_steps": N_STEPS_TEST,
            "result_dir": feature_root,
            "device": device,
        },
    )


def run_primme(args: argparse.Namespace) -> dict:
    from baseline.primme.test_primme import run_test_primme
    from baseline.primme.train_primme import train_primme

    obs_dim = 17
    act_dim = 17
    lr = 5e-5
    reg = 1.0
    pad_mode = "circular"
    grad_clip = 1.0
    save_every = 20
    result_root = str(args.result_root / "primme")
    device = _device(args.cuda_device)

    return build_run_or_skip(
        model_name="primme_raw",
        result_root=result_root,
        expected_train_cfg={
            "model": {
                "family": "primme_raw",
                "obs_dim": obs_dim,
                "act_dim": act_dim,
                "pad_mode": pad_mode,
                "learning_rate": lr,
                "reg": reg,
                "num_dims": 2,
            },
            "training": {
                "protocol": "primme_multistep_rollout_final_supervision_detached",
                "n_step": args.n_step,
                "total_budget": TOTAL_BUDGET,
                "t_limit": T_LIMIT,
                "lr": lr,
                "grad_clip": grad_clip,
                "save_every": save_every,
            },
            "data": {
                "h5_paths": H5_PATHS,
                "n_samples": [args.n_samples],
                "total_sequences": args.n_samples,
                "feature_set": "raw_primme_features",
            },
            "compute": {"seed": args.seed},
        },
        train_fn=train_primme,
        train_kwargs={
            "h5_paths": H5_PATHS,
            "n_samples": [args.n_samples],
            "total_budget": TOTAL_BUDGET,
            "n_step": args.n_step,
            "t_limit": T_LIMIT,
            "obs_dim": obs_dim,
            "act_dim": act_dim,
            "lr": lr,
            "reg": reg,
            "pad_mode": pad_mode,
            "grad_clip": grad_clip,
            "save_every": save_every,
            "result_dir": result_root,
            "seed": args.seed,
            "device": device,
        },
        test_fn=run_test_primme,
        test_kwargs={
            "h5_path": H5_PATHS[0],
            "seq_idx": SEQ_IDX,
            "n_steps": N_STEPS_TEST,
            "result_dir": result_root,
            "device": device,
        },
    )


def main() -> None:
    args = parse_args()
    dispatch = {
        "fullyconv": run_fullyconv,
        "unet": run_unet,
        "convlstm": run_convlstm,
        "primme": run_primme,
    }
    result = dispatch[args.model](args)
    print(json.dumps(result, indent=2))
    if result.get("status") != "ok":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
