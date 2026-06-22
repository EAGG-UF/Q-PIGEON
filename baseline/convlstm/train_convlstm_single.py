from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from baseline.convlstm.model import AdaptiveLoss, ConvLSTMAE
from baseline.qa_common import (
    FEATURE_SPECS,
    SingleFeatureFrameDataset,
    make_run_dir,
    save_training_artifacts,
    set_seed,
)
from plot_style import DPI, FIGSIZE, FONT_SIZE, LABEL_EPOCH, apply_matplotlib_style

apply_matplotlib_style(plt)


def rollout_steps(model: ConvLSTMAE, x_init: torch.Tensor, n_step: int) -> torch.Tensor:
    current = x_init
    pred = None
    for _ in range(n_step):
        pred = model(current, n_out=1)
        current = pred
    return pred


def _plot_loss(loss_history: list[float], detail_history: list[dict], out_dir: Path, feature_name: str) -> None:
    epochs = list(range(1, len(loss_history) + 1))
    mse = [d["l_mse"] for d in detail_history]
    ssim = [d["l_ssim"] for d in detail_history]
    bp = [d["l_bp"] for d in detail_history]
    fig, axes = plt.subplots(1, 4, figsize=FIGSIZE)
    for ax, vals, title in zip(
        axes,
        [loss_history, mse, ssim, bp],
        ["Total Loss", "MSE", "1-SSIM", "Boundary Pres."],
    ):
        ax.plot(epochs, vals, linewidth=1.2)
        ax.set_title(title, fontsize=FONT_SIZE)
        ax.set_xlabel(LABEL_EPOCH)
        ax.grid(True, linestyle="--", alpha=0.4)
    plt.suptitle(f"ConvLSTM-AE {FEATURE_SPECS[feature_name]['label']}", fontsize=FONT_SIZE)
    plt.tight_layout()
    plt.savefig(out_dir / "loss_curve.png", dpi=DPI)
    plt.close(fig)


def train_convlstm_single(
    h5_paths: list[str],
    n_samples: list[int],
    feature_name: str,
    total_budget: int = 100,
    n_step: int = 1,
    t_limit: int | None = 30,
    lr: float = 1e-4,
    base_ch: int = 32,
    lstm_hid: int | None = None,
    lstm_layers: int = 2,
    padding_mode: str = "circular",
    loss_t: int = 20,
    loss_e: int = 60,
    grad_clip: float = 1.0,
    save_every: int = 10,
    result_dir: str = "./data/result/baseline_single_feature/convlstm",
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
    run_dir = make_run_dir(result_dir, "convlstm", seed, n_step, total_sequences, feature_name)

    model = ConvLSTMAE(
        in_ch=1,
        base_ch=base_ch,
        lstm_hid=lstm_hid,
        lstm_layers=lstm_layers,
        padding_mode=padding_mode,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = AdaptiveLoss(t_start=loss_t, t_end=loss_e)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    loss_history: list[float] = []
    detail_history: list[dict] = []
    seq_indices = list(range(total_sequences))

    for epoch in tqdm(range(1, n_epochs + 1), desc=f"convlstm_{feature_name}"):
        model.train()
        random.shuffle(seq_indices)
        epoch_losses = []
        epoch_details = {k: [] for k in ("l_mse", "l_ssim", "l_bp")}
        for seq_idx in seq_indices:
            batch = dataset.sample_pair(seq_idx)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred = rollout_steps(model, batch.current_feature.unsqueeze(1), n_step=n_step)
                loss, info = criterion(pred, batch.future_feature.unsqueeze(1), epoch=epoch - 1)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            epoch_losses.append(info["loss"])
            for key in epoch_details:
                epoch_details[key].append(info[key])

        epoch_mean = float(np.mean(epoch_losses)) if epoch_losses else float("nan")
        loss_history.append(epoch_mean)
        detail_history.append({k: float(np.mean(v)) for k, v in epoch_details.items()})
        alpha, beta, gamma = criterion.get_weights(epoch - 1)
        print(
            f"[train_convlstm_single] feature={feature_name} epoch {epoch}/{n_epochs} "
            f"loss={epoch_mean:.6f} mse={detail_history[-1]['l_mse']:.4f} "
            f"ssim={detail_history[-1]['l_ssim']:.4f} bp={detail_history[-1]['l_bp']:.4f} "
            f"[a={alpha:.2f} b={beta:.2f} g={gamma:.2f}]"
        )

        if epoch % save_every == 0:
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "train_config": {
                        "model": {
                            "in_ch": 1,
                            "base_ch": base_ch,
                            "lstm_hid": lstm_hid,
                            "lstm_layers": lstm_layers,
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
            "base_ch": base_ch,
            "lstm_hid": lstm_hid,
            "lstm_layers": lstm_layers,
            "padding_mode": padding_mode,
        },
        "training": {
            "protocol": "qpigeon_featurewise_one_step_rollout_final_supervision",
            "n_step": n_step,
            "n_epochs": n_epochs,
            "n_updates_total": len(loss_history),
            "loss_history_type": "per_epoch",
            "total_budget": total_budget,
            "t_limit": t_limit,
            "lr": lr,
            "grad_clip": grad_clip,
            "save_every": save_every,
            "loss_t": loss_t,
            "loss_e": loss_e,
        },
        "data": {
            "h5_paths": h5_paths,
            "n_samples": n_samples,
            "total_sequences": total_sequences,
        },
        "compute": {"device": str(device), "seed": seed},
    }
    save_training_artifacts(run_dir, model, optimizer, config, loss_history)
    with open(run_dir / "detail_history.json", "w") as f:
        json.dump({"detail_history": detail_history}, f, indent=4)
    _plot_loss(loss_history, detail_history, run_dir, feature_name)
    return run_dir
