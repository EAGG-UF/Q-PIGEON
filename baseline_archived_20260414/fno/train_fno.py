#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
baseline/fno/train_fno.py

Train FNO baseline with ConvLSTM-aligned task protocol:
    - one-frame input at time t
    - one-step model rolled forward autoregressively n_step times
    - supervision only at final frame (t + n_step)

Model defaults follow Peivaste et al. (2025) as closely as practical:
    - Fourier modes: 20
    - width: 128
    - optimizer: AdamW(lr=1e-3, weight_decay=1e-4)
    - relative L2 loss
"""

from __future__ import annotations

import json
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
from baseline.convlstm.convlstm_ae import sequence_to_ecr
from baseline.fno.fno2d import FNO2dOneStep, save_checkpoint


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print(f"[set_seed] Seed fixed to {seed}")


class ECRDataset:
    """Wrap GrainDataset and lazily convert grain-ID sequence to ECR sequence."""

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
        if self._ecr_cache[seq_idx] is None:
            raw = self._raw_seqs[seq_idx]
            ecr = sequence_to_ecr(raw)
            if self.T_limit is not None:
                ecr = ecr[:self.T_limit]
            self._ecr_cache[seq_idx] = ecr
        return self._ecr_cache[seq_idx]

    def sample_pair(self, seq_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        ecr = self._get_ecr(seq_idx)
        t_use = ecr.shape[0]
        max_start = t_use - 1 - self.n_step
        if max_start < 0:
            raise ValueError(f"Sequence {seq_idx}: T_use={t_use} too short for n_step={self.n_step}")

        t = int(torch.randint(0, max_start + 1, (1,)).item())
        x_in = ecr[t:t + 1].unsqueeze(0).to(self.device)                     # (1,1,1,H,W)
        x_out = ecr[t + self.n_step:t + self.n_step + 1].unsqueeze(0).to(self.device)
        return x_in, x_out


def relative_l2_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    bsz = pred.shape[0]
    p = pred.reshape(bsz, -1)
    t = target.reshape(bsz, -1)
    num = torch.linalg.norm(p - t, dim=1)
    den = torch.linalg.norm(t, dim=1) + eps
    return (num / den).mean()


def rollout_steps(model: FNO2dOneStep, x_init: torch.Tensor, n_step: int) -> torch.Tensor:
    if n_step < 1:
        raise ValueError(f"n_step must be >= 1, got {n_step}")
    cur = x_init
    pred = None
    for _ in range(n_step):
        pred = model(cur, n_out=1)
        cur = pred
    return pred


def _plot_train(loss_history: list[float], lr_history: list[float], out_dir: Path) -> None:
    epochs = list(range(1, len(loss_history) + 1))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(epochs, loss_history, linewidth=1.3)
    axes[0].set_title("Train Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].plot(epochs, lr_history, linewidth=1.3)
    axes[1].set_title("Learning Rate")
    axes[1].set_xlabel("Epoch")
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.suptitle("FNO Training (ConvLSTM-aligned task)", fontsize=11)
    plt.tight_layout()
    out = out_dir / "loss_curve.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[_plot_train] Saved: {out}")


def train_fno(
    h5_paths: list,
    n_samples: list,
    total_budget: int = 100,
    n_step: int = 1,
    T_limit: int | None = 30,
    batch_size: int = 16,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    modes: int = 20,
    width: int = 128,
    n_layers: int = 4,
    fc_dim: int = 128,
    out_sigmoid: bool = True,
    loss_type: str = "relative_l2",
    grad_clip: float = 1.0,
    save_every: int = 10,
    result_dir: str = "./data/result/baseline/fno",
    seed: int = 42,
    device: torch.device | None = None,
) -> Path:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train_fno] Device: {device}")
    set_seed(seed)

    total_seqs = sum(n_samples)
    n_epochs = max(1, total_budget // total_seqs)
    print(f"[train_fno] Outer budget: n_epochs = max(1, {total_budget} // {total_seqs}) = {n_epochs}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = (
        f"fno_qpigeon_ns{total_seqs}_budget{total_budget}"
        f"_step{n_step}_m{modes}_w{width}_lr{lr:.0e}_seed{seed}_{timestamp}"
    )
    train_dir = Path(result_dir) / "train" / run_name
    ckpt_dir = train_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    print(f"[train_fno] Output -> {train_dir}")

    dataset = ECRDataset(
        h5_paths=h5_paths,
        n_samples=n_samples,
        n_step=n_step,
        T_limit=T_limit,
        device=device,
    )

    model = FNO2dOneStep(
        in_ch=1,
        out_ch=1,
        modes1=modes,
        modes2=modes,
        width=width,
        n_layers=n_layers,
        fc_dim=fc_dim,
        out_sigmoid=out_sigmoid,
    ).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[train_fno] Model parameters: {total_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if n_epochs > 1:
        scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=1.0,
            end_factor=0.1,
            total_iters=n_epochs,
        )
    else:
        scheduler = None

    has_complex_params = any(p.is_complex() for p in model.parameters())
    use_amp = (device.type == "cuda") and (not has_complex_params)
    if has_complex_params and device.type == "cuda":
        print("[train_fno] Complex parameters detected in FNO. Disabling AMP/GradScaler for stability.")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    config = {
        "model": "fno_2d_one_step",
        "run_name": run_name,
        "timestamp": timestamp,
        "task": {
            "protocol": "qpigeon_aligned_final_step_supervision",
            "input_frames": 1,
            "model_step": 1,
            "train_n_step": n_step,
            "supervision": "final_rollout_frame_only",
        },
        "paper_alignment": {
            "paper": "Peivaste et al. (2025, CMA 440:117945)",
            "fidelity_notes": [
                "FNO with truncated Fourier modes",
                "grid coordinate encoding",
                "default modes=20, width=128",
                "default optimizer AdamW lr=1e-3 wd=1e-4",
                "default relative-L2 training loss",
            ],
            "deviation_for_task_match": [
                "task protocol matched to ConvLSTM baseline (single-frame seed + n_step rollout + final supervision)"
            ],
        },
        "data": {
            "h5_paths": h5_paths,
            "n_samples": n_samples,
            "total_sequences": total_seqs,
            "T_limit": T_limit,
        },
        "architecture": {
            "modes1": modes,
            "modes2": modes,
            "width": width,
            "n_layers": n_layers,
            "fc_dim": fc_dim,
            "out_sigmoid": out_sigmoid,
            "total_params": total_params,
        },
        "training": {
            "optimizer": "AdamW",
            "lr": lr,
            "weight_decay": weight_decay,
            "scheduler": "LinearLR(1.0->0.1)",
            "total_budget": total_budget,
            "n_epochs": n_epochs,
            "n_step": n_step,
            "batch_size": batch_size,
            "loss_type": loss_type,
            "grad_clip": grad_clip,
            "save_every": save_every,
            "updates_per_seq": 1,
            "seed": seed,
        },
        "compute": {"device": str(device)},
    }
    with open(train_dir / "config.json", "w") as f:
        json.dump(config, f, indent=4)
    print("[train_fno] Config saved.")

    seq_indices = list(range(len(dataset)))
    loss_history: list[float] = []
    lr_history: list[float] = []

    for epoch in tqdm(range(1, n_epochs + 1), desc="Epochs"):
        model.train()
        random.shuffle(seq_indices)
        epoch_losses = []
        batch_in = []
        batch_out = []

        for seq_i, seq_idx in enumerate(seq_indices):
            try:
                x_in, x_out = dataset.sample_pair(seq_idx)
            except ValueError as e:
                tqdm.write(f"  [skip seq {seq_idx}] {e}")
                continue

            batch_in.append(x_in)
            batch_out.append(x_out)

            flush = (len(batch_in) >= batch_size) or (seq_i == len(seq_indices) - 1)
            if not flush:
                continue

            x_b = torch.cat(batch_in, dim=0)
            y_b = torch.cat(batch_out, dim=0)
            batch_in.clear()
            batch_out.clear()

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred = rollout_steps(model, x_b, n_step=n_step)
                if loss_type == "relative_l2":
                    loss = relative_l2_loss(pred, y_b)
                elif loss_type == "mse":
                    loss = torch.nn.functional.mse_loss(pred, y_b)
                else:
                    raise ValueError(f"Unknown loss_type={loss_type}, expected 'relative_l2' or 'mse'")

            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            epoch_losses.append(float(loss.item()))

        if scheduler is not None:
            scheduler.step()

        lr_now = float(optimizer.param_groups[0]["lr"])
        lr_history.append(lr_now)
        epoch_loss = float(np.mean(epoch_losses)) if epoch_losses else float("nan")
        loss_history.append(epoch_loss)
        tqdm.write(f"  Epoch {epoch:4d}/{n_epochs}  loss={epoch_loss:.6f}  lr={lr_now:.3e}")

        if epoch % save_every == 0:
            save_checkpoint(
                model,
                ckpt_dir / f"epoch_{epoch:04d}.pt",
                extra_dict={
                    "epoch": epoch,
                    "loss_history": loss_history,
                    "lr_history": lr_history,
                    "train_config": config,
                },
            )

    save_checkpoint(
        model,
        ckpt_dir / "final.pt",
        extra_dict={
            "epoch": n_epochs,
            "loss_history": loss_history,
            "lr_history": lr_history,
            "train_config": config,
        },
    )

    with open(train_dir / "loss_history.json", "w") as f:
        json.dump({"loss_history": loss_history, "lr_history": lr_history}, f, indent=4)
    _plot_train(loss_history, lr_history, train_dir)

    print(f"[train_fno] Done. Final loss: {loss_history[-1]:.6f}")
    return train_dir


if __name__ == "__main__":
    H5_PATHS = ["./data/training_data/trainset_PF_512_dt6_All.h5"]
    N_SAMPLES = [50]

    TOTAL_BUDGET = 100
    N_STEP = 10
    T_LIMIT = 30

    BATCH_SIZE = 16
    LR = 1e-3
    WEIGHT_DECAY = 1e-4
    MODES = 20
    WIDTH = 128
    N_LAYERS = 4
    FC_DIM = 128
    OUT_SIGMOID = True
    LOSS_TYPE = "relative_l2"
    GRAD_CLIP = 1.0
    SAVE_EVERY = 10

    RESULT_DIR = "./data/result/baseline/fno"
    SEED = 42
    CUDA_DEVICE = 0

    DEVICE = (
        torch.device(f"cuda:{CUDA_DEVICE}")
        if torch.cuda.is_available() else torch.device("cpu")
    )

    out_dir = train_fno(
        h5_paths=H5_PATHS,
        n_samples=N_SAMPLES,
        total_budget=TOTAL_BUDGET,
        n_step=N_STEP,
        T_limit=T_LIMIT,
        batch_size=BATCH_SIZE,
        lr=LR,
        weight_decay=WEIGHT_DECAY,
        modes=MODES,
        width=WIDTH,
        n_layers=N_LAYERS,
        fc_dim=FC_DIM,
        out_sigmoid=OUT_SIGMOID,
        loss_type=LOSS_TYPE,
        grad_clip=GRAD_CLIP,
        save_every=SAVE_EVERY,
        result_dir=RESULT_DIR,
        seed=SEED,
        device=DEVICE,
    )

    print(f"\nTraining complete. Results in: {out_dir}")
