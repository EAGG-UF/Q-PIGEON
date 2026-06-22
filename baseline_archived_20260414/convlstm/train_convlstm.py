#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
baseline/convlstm/train_convlstm.py

Training script for the ConvLSTM-AE baseline with a Q-PIGEON-aligned task
protocol:

    - model backbone remains ConvLSTM-AE from Tep & Bernacki (2025)
    - the learned transition is one-step image forecasting
    - the training pair is (frame_t, frame_{t+n_step})
    - the model is rolled forward autoregressively n_step times
    - supervision is applied only to the final rollout frame

This keeps the model structure close to the paper while aligning the task
definition with Q-PIGEON's fixed-horizon training setup.
"""

import json
import math
import random
import sys
from datetime import datetime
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

from env import GrainDataset
from baseline.convlstm.convlstm_ae import (
    AdaptiveLoss,
    ConvLSTMAE,
    load_checkpoint,
    save_checkpoint,
    sequence_to_ecr,
)


def set_seed(seed: int) -> None:
    """Fix all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print(f"[set_seed] Seed fixed to {seed}")


class ECRDataset:
    """
    Wrap GrainDataset and lazily convert grain-ID sequences to ECR images.

    Training samples match Q-PIGEON's forecasting task:
        input  : one frame at time t
        target : one frame at time t + n_step
    """

    def __init__(
        self,
        h5_paths: list,
        n_samples: list,
        n_step: int,
        T_limit: int | None = 30,
        device: torch.device = torch.device("cpu"),
    ):
        self.n_step = int(n_step)
        self.T_limit = T_limit
        self.device = device

        raw_ds = GrainDataset(
            h5_paths=h5_paths,
            n_samples=n_samples,
            device=torch.device("cpu"),
        )
        self._raw_seqs = raw_ds.sequences
        self._ecr_cache = [None] * len(self._raw_seqs)

        print(
            f"[ECRDataset] {len(self._raw_seqs)} sequences | "
            f"n_step={self.n_step} T_limit={self.T_limit}"
        )

    def __len__(self) -> int:
        return len(self._raw_seqs)

    def _get_ecr(self, seq_idx: int) -> torch.Tensor:
        """Return cached (T, 1, H, W) float32 ECR tensor."""
        if self._ecr_cache[seq_idx] is None:
            raw = self._raw_seqs[seq_idx]
            ecr = sequence_to_ecr(raw)
            if self.T_limit is not None:
                ecr = ecr[:self.T_limit]
            self._ecr_cache[seq_idx] = ecr
        return self._ecr_cache[seq_idx]

    def sample_pair(self, seq_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Sample one single-frame forecasting pair from one sequence.

        Returns
        -------
        x_in  : (1, 1, 1, H, W) float32 tensor
        x_out : (1, 1, 1, H, W) float32 tensor at time t + n_step
        """
        ecr = self._get_ecr(seq_idx)
        T_use = ecr.shape[0]
        max_start = T_use - 1 - self.n_step
        if max_start < 0:
            raise ValueError(
                f"Sequence {seq_idx}: T_use={T_use} too short for n_step={self.n_step}."
            )

        t = int(torch.randint(0, max_start + 1, (1,)).item())
        x_in = ecr[t:t + 1].unsqueeze(0).to(self.device)
        x_out = ecr[t + self.n_step:t + self.n_step + 1].unsqueeze(0).to(self.device)
        return x_in, x_out


def rollout_steps(
    model: ConvLSTMAE,
    x_init: torch.Tensor,
    n_step: int,
) -> torch.Tensor:
    """
    Roll a one-step ConvLSTM predictor forward autoregressively for n_step steps.

    Parameters
    ----------
    x_init : (B, 1, 1, H, W)
    n_step : number of single-frame rollout steps

    Returns
    -------
    pred : (B, 1, 1, H, W), interpreted as prediction at time t + n_step
    """
    if n_step < 1:
        raise ValueError(f"n_step must be >= 1, got {n_step}.")

    current = x_init
    pred = None
    for _ in range(n_step):
        pred = model(current, n_out=1)
        current = pred
    return pred


def train_convlstm(
    h5_paths: list,
    n_samples: list,
    total_budget: int = 100,
    n_step: int = 1,
    T_limit: int | None = 30,
    lr: float = 1e-4,
    base_ch: int = 32,
    lstm_hid: int | None = None,
    lstm_layers: int = 2,
    loss_T: int = 20,
    loss_E: int = 60,
    grad_clip: float = 1.0,
    save_every: int = 10,
    result_dir: str = "./data/result/baseline/convlstm",
    seed: int = 42,
    device: torch.device | None = None,
) -> Path:
    """
    Train the ConvLSTM baseline under a Q-PIGEON-aligned forecasting protocol.

    Epoch budget follows Q-PIGEON:
        n_epochs = max(1, total_budget // total_sequences)

    One gradient update is performed per sequence per epoch, preserving the
    paper's batch_size=1 spirit while making the outer budget comparable to
    Q-PIGEON.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train_convlstm] Device: {device}")
    set_seed(seed)

    total_seqs = sum(n_samples)
    n_epochs = max(1, total_budget // total_seqs)
    print(
        f"[train_convlstm] Outer budget: n_epochs = max(1, {total_budget} // {total_seqs}) = {n_epochs}"
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = (
        f"convlstm_qpigeon_ns{total_seqs}_budget{total_budget}"
        f"_step{n_step}_lr{lr:.0e}_seed{seed}_{timestamp}"
    )
    train_dir = Path(result_dir) / "train" / run_name
    ckpt_dir = train_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    print(f"[train_convlstm] Output -> {train_dir}")

    dataset = ECRDataset(
        h5_paths=h5_paths,
        n_samples=n_samples,
        n_step=n_step,
        T_limit=T_limit,
        device=device,
    )

    model = ConvLSTMAE(
        in_ch=1,
        base_ch=base_ch,
        lstm_hid=lstm_hid,
        lstm_layers=lstm_layers,
    ).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[train_convlstm] Model parameters: {total_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = AdaptiveLoss(T=loss_T, E=loss_E)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    config = {
        "model": "convlstm_ae",
        "run_name": run_name,
        "timestamp": timestamp,
        "task": {
            "protocol": "qpigeon_aligned_final_step_supervision",
            "input_frames": 1,
            "model_step": 1,
            "train_n_step": n_step,
            "supervision": "final_rollout_frame_only",
        },
        "data": {
            "h5_paths": h5_paths,
            "n_samples": n_samples,
            "total_sequences": total_seqs,
            "T_limit": T_limit,
        },
        "architecture": {
            "base_ch": base_ch,
            "lstm_hid": lstm_hid if lstm_hid is not None else base_ch * 4,
            "lstm_layers": lstm_layers,
            "total_params": total_params,
        },
        "training": {
            "optimizer": "AdamW",
            "lr": lr,
            "total_budget": total_budget,
            "n_epochs": n_epochs,
            "n_step": n_step,
            "loss_T": loss_T,
            "loss_E": loss_E,
            "grad_clip": grad_clip,
            "save_every": save_every,
            "updates_per_seq": 1,
            "seed": seed,
        },
        "compute": {"device": str(device)},
    }
    with open(train_dir / "config.json", "w") as f:
        json.dump(config, f, indent=4)
    print("[train_convlstm] Config saved.")

    seq_indices = list(range(len(dataset)))
    loss_history = []
    detail_history = []

    for epoch in tqdm(range(1, n_epochs + 1), desc="Epochs"):
        model.train()
        random.shuffle(seq_indices)
        epoch_losses = []
        epoch_details = {k: [] for k in ("l_mse", "l_ssim", "l_bp")}

        for seq_idx in seq_indices:
            try:
                x_in, x_out = dataset.sample_pair(seq_idx)
            except ValueError as e:
                tqdm.write(f"  [skip seq {seq_idx}] {e}")
                continue

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred = rollout_steps(model, x_in, n_step=n_step)
                loss, info = criterion(pred, x_out, epoch=epoch - 1)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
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
        tqdm.write(
            f"  Epoch {epoch:4d}/{n_epochs}  "
            f"loss={epoch_mean:.6f}  "
            f"mse={detail_history[-1]['l_mse']:.4f}  "
            f"ssim={detail_history[-1]['l_ssim']:.4f}  "
            f"bp={detail_history[-1]['l_bp']:.4f}  "
            f"[α={alpha:.2f} β={beta:.2f} γ={gamma:.2f}]"
        )

        if epoch % save_every == 0:
            save_checkpoint(
                model,
                ckpt_dir / f"epoch_{epoch:04d}.pt",
                extra_dict={
                    "epoch": epoch,
                    "loss_history": loss_history,
                    "train_config": config,
                },
            )

    save_checkpoint(
        model,
        ckpt_dir / "final.pt",
        extra_dict={
            "epoch": n_epochs,
            "loss_history": loss_history,
            "train_config": config,
        },
    )

    with open(train_dir / "loss_history.json", "w") as f:
        json.dump(
            {
                "loss_history": loss_history,
                "detail_history": detail_history,
            },
            f,
            indent=4,
        )

    _plot_loss(loss_history, detail_history, train_dir)

    print(f"[train_convlstm] Done. Final loss: {loss_history[-1]:.6f}")
    return train_dir


def _plot_loss(loss_history: list, detail_history: list, out_dir: Path) -> None:
    """Save a four-panel loss curve to out_dir/loss_curve.png."""
    epochs = list(range(1, len(loss_history) + 1))
    mse = [d["l_mse"] for d in detail_history]
    ssim = [d["l_ssim"] for d in detail_history]
    bp = [d["l_bp"] for d in detail_history]

    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    for ax, vals, title in zip(
        axes,
        [loss_history, mse, ssim, bp],
        ["Total Loss", "MSE", "1-SSIM", "Boundary Pres."],
    ):
        ax.plot(epochs, vals, linewidth=1.2)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Epoch")
        ax.grid(True, linestyle="--", alpha=0.4)
    plt.suptitle("ConvLSTM-AE Training", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_dir / "loss_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[_plot_loss] Saved: {out_dir / 'loss_curve.png'}")


def predict_sequence(
    ckpt_path: str,
    seq: torch.Tensor,
    n_steps: int,
    device: torch.device | None = None,
) -> torch.Tensor:
    """
    Run a trained checkpoint autoregressively from the first frame of seq.

    Returns
    -------
    pred_ecr : (n_steps, 1, H, W) float32 tensor
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, _ = load_checkpoint(ckpt_path, device=device)
    model.eval()

    ecr = sequence_to_ecr(seq).to(device)
    current = ecr[:1].unsqueeze(0)
    preds = []

    with torch.no_grad():
        for _ in range(n_steps):
            pred = model(current, n_out=1)
            preds.append(pred.squeeze(0))
            current = pred

    return torch.cat(preds, dim=0)


if __name__ == "__main__":
    H5_PATHS = ["./data/training_data/trainset_PF_512_dt6_All.h5"]
    N_SAMPLES = [50]

    TOTAL_BUDGET = 100
    N_STEP = 10
    T_LIMIT = 30

    LR = 1e-4
    BASE_CH = 32
    LSTM_HID = None
    LSTM_LAYERS = 2
    LOSS_T = 20
    LOSS_E = 60
    GRAD_CLIP = 1.0
    SAVE_EVERY = 10

    RESULT_DIR = "./data/result/baseline/convlstm"
    SEED = 42
    CUDA_DEVICE = 0

    DEVICE = (
        torch.device(f"cuda:{CUDA_DEVICE}")
        if torch.cuda.is_available() else torch.device("cpu")
    )

    out_dir = train_convlstm(
        h5_paths=H5_PATHS,
        n_samples=N_SAMPLES,
        total_budget=TOTAL_BUDGET,
        n_step=N_STEP,
        T_limit=T_LIMIT,
        lr=LR,
        base_ch=BASE_CH,
        lstm_hid=LSTM_HID,
        lstm_layers=LSTM_LAYERS,
        loss_T=LOSS_T,
        loss_E=LOSS_E,
        grad_clip=GRAD_CLIP,
        save_every=SAVE_EVERY,
        result_dir=RESULT_DIR,
        seed=SEED,
        device=DEVICE,
    )

    print(f"\nTraining complete. Results in: {out_dir}")
