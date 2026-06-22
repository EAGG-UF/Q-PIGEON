from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import torch
from tqdm import tqdm

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from baseline.fullyconv.model import FullyConvQAModel
from baseline.qa_common import (
    SingleFeatureFrameDataset,
    make_run_dir,
    plot_loss_curve,
    rollout_image_model,
    save_training_artifacts,
    set_seed,
    single_feature_loss,
)


def train_fullyconv_single(
    h5_paths: list[str],
    n_samples: list[int],
    feature_name: str,
    total_budget: int = 100,
    n_step: int = 1,
    t_limit: int | None = 30,
    lr: float = 3e-4,
    hidden_ch: int = 48,
    depth: int = 6,
    padding_mode: str = "circular",
    grad_clip: float = 1.0,
    save_every: int = 10,
    result_dir: str = "./data/result/baseline_single_feature/fullyconv",
    seed: int = 42,
    device: torch.device | None = None,
) -> Path:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)

    dataset = SingleFeatureFrameDataset(
        h5_paths=h5_paths,
        n_samples=n_samples,
        n_step=n_step,
        feature_name=feature_name,
        t_limit=t_limit,
        device=device,
    )
    total_sequences = len(dataset)
    n_epochs = max(1, int(total_budget) // max(total_sequences, 1))
    run_dir = make_run_dir(result_dir, "fullyconv", seed, n_step, total_sequences, feature_name)

    model = FullyConvQAModel(in_ch=1, hidden_ch=hidden_ch, depth=depth, out_ch=1, padding_mode=padding_mode).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_history: list[float] = []
    epoch_mean_history: list[float] = []
    seq_indices = list(range(total_sequences))

    for epoch in tqdm(range(1, n_epochs + 1), desc=f"fullyconv_{feature_name}"):
        random.shuffle(seq_indices)
        epoch_losses = []
        for seq_idx in seq_indices:
            batch = dataset.sample_pair(seq_idx)
            pred = rollout_image_model(model, batch.current_feature, n_step=n_step)
            loss = single_feature_loss(pred, batch.future_feature, feature_name)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            loss_val = float(loss.item())
            epoch_losses.append(loss_val)
            loss_history.append(loss_val)
        epoch_mean = sum(epoch_losses) / max(len(epoch_losses), 1)
        epoch_mean_history.append(epoch_mean)
        print(f"[train_fullyconv_single] feature={feature_name} epoch {epoch}/{n_epochs} mean_loss={epoch_mean:.6f}")

        if epoch % save_every == 0:
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "train_config": {
                        "model": {
                            "in_ch": 1,
                            "hidden_ch": hidden_ch,
                            "depth": depth,
                            "out_ch": 1,
                            "padding_mode": padding_mode,
                        },
                        "training": {"n_step": n_step, "n_epochs": n_epochs},
                        "feature_name": feature_name,
                        "run_name": run_dir.name,
                    },
                },
                run_dir / "checkpoints" / f"epoch_{epoch:04d}.pt",
            )

    config = {
        "run_name": run_dir.name,
        "feature_name": feature_name,
        "model": {
            "in_ch": 1,
            "hidden_ch": hidden_ch,
            "depth": depth,
            "out_ch": 1,
            "padding_mode": padding_mode,
        },
        "training": {
            "protocol": "qpigeon_featurewise_one_step_rollout_final_supervision",
            "n_step": n_step,
            "n_epochs": n_epochs,
            "n_updates_total": len(loss_history),
            "loss_history_type": "per_update",
            "total_budget": total_budget,
            "t_limit": t_limit,
            "lr": lr,
            "grad_clip": grad_clip,
            "save_every": save_every,
        },
        "data": {
            "h5_paths": h5_paths,
            "n_samples": n_samples,
            "total_sequences": total_sequences,
        },
        "compute": {"device": str(device), "seed": seed},
    }
    save_training_artifacts(run_dir, model, optimizer, config, loss_history)
    with open(run_dir / "epoch_mean_history.json", "w") as f:
        json.dump({"epoch_mean_history": epoch_mean_history}, f, indent=4)
    plot_loss_curve(loss_history, run_dir / "loss_curve.png", f"Fully-conv {feature_name} Training Loss")
    return run_dir
