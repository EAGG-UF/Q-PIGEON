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

from baseline.graph.model import GraphQAModel, build_graph_from_ids
from baseline.qa_common import (
    QAFrameDataset,
    canonicalize_pred_channels_for_next_step,
    channels_to_segmented_ids,
    l1_plus_bce_loss,
    make_run_dir,
    plot_loss_curve,
    save_training_artifacts,
    set_seed,
)


def rollout_graph_model(
    model: GraphQAModel,
    current_ids: torch.Tensor,
    current_channels: torch.Tensor,
    n_step: int,
) -> torch.Tensor:
    pred = current_channels
    ids_for_graph = current_ids
    x = current_channels
    for _ in range(n_step):
        graph = build_graph_from_ids(ids_for_graph[0, 0].detach().cpu().numpy())
        graph = {k: v.to(x.device) for k, v in graph.items()}
        pred = model(graph, x)
        x = canonicalize_pred_channels_for_next_step(pred)
        next_ids = channels_to_segmented_ids(pred[0].detach().cpu().numpy())
        ids_for_graph = torch.from_numpy(next_ids).unsqueeze(0).unsqueeze(0).to(x.device)
    return pred


def train_graph_qa(
    h5_paths: list[str],
    n_samples: list[int],
    total_budget: int = 100,
    n_step: int = 1,
    t_limit: int | None = 30,
    lr: float = 3e-4,
    hidden_dim: int = 64,
    n_layers: int = 3,
    grad_clip: float = 1.0,
    save_every: int = 10,
    result_dir: str = "./data/result/baseline/graph_qa",
    seed: int = 42,
    device: torch.device | None = None,
) -> Path:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)

    dataset = QAFrameDataset(h5_paths=h5_paths, n_samples=n_samples, n_step=n_step, t_limit=t_limit, device=device)
    total_sequences = len(dataset)
    n_epochs = max(1, int(total_budget) // max(total_sequences, 1))
    run_dir = make_run_dir(result_dir, "graph", seed, n_step, total_sequences)

    model = GraphQAModel(hidden_dim=hidden_dim, n_layers=n_layers, out_ch=3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_history: list[float] = []
    epoch_mean_history: list[float] = []
    seq_indices = list(range(total_sequences))

    for epoch in tqdm(range(1, n_epochs + 1), desc="graph_qa"):
        random.shuffle(seq_indices)
        epoch_losses = []
        for seq_idx in seq_indices:
            batch = dataset.sample_pair(seq_idx)
            pred = rollout_graph_model(model, batch.current_ids, batch.current_channels, n_step=n_step)
            loss = l1_plus_bce_loss(pred, batch.future_channels)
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
        print(f"[train_graph_qa] epoch {epoch}/{n_epochs} mean_loss={epoch_mean:.6f} updates={len(epoch_losses)}")

        if epoch % save_every == 0:
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "train_config": {
                        "model": {"node_dim": 6, "edge_dim": 2, "hidden_dim": hidden_dim, "n_layers": n_layers, "out_ch": 3},
                        "training": {"n_step": n_step, "n_epochs": n_epochs},
                        "run_name": run_dir.name,
                    },
                },
                run_dir / "checkpoints" / f"epoch_{epoch:04d}.pt",
            )

    config = {
        "run_name": run_dir.name,
        "model": {"node_dim": 6, "edge_dim": 2, "hidden_dim": hidden_dim, "n_layers": n_layers, "out_ch": 3},
        "training": {
            "protocol": "qpigeon_aligned_graph_rollout_final_supervision",
            "graph_state_refresh": "predicted_channels_segmented_between_steps_for_next_graph",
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
    plot_loss_curve(loss_history, run_dir / "loss_curve.png", "GraphNet-QA Training Loss (Per Update)")
    return run_dir


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = train_graph_qa(
        h5_paths=["./data/training_data/trainset_PF_512_dt6_All.h5"],
        n_samples=[5],
        total_budget=100,
        n_step=1,
        result_dir="./data/result/baseline/graph_qa",
        device=device,
    )
    print(json.dumps({"out_dir": str(out_dir)}, indent=2))
