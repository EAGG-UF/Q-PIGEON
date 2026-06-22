from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from baseline.graph.model import GraphQAModel, build_graph_from_ids
from baseline.qa_common import (
    canonicalize_pred_channels_for_next_step,
    channels_to_segmented_ids,
    ids_to_qa_channels,
    load_ground_truth_ids,
    save_rollout_visuals,
)


def run_test_graph_qa(
    ckpt_path: str,
    h5_path: str,
    seq_idx: int = -1,
    n_steps: int = 100,
    result_dir: str = "./data/result/baseline/graph_qa",
    device: torch.device | None = None,
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt["train_config"]
    model = GraphQAModel(**cfg["model"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    gt_ids = load_ground_truth_ids(h5_path, seq_idx=seq_idx)
    n_steps = min(n_steps, gt_ids.shape[0] - 1)
    current_ids = torch.from_numpy(gt_ids[0]).unsqueeze(0).unsqueeze(0).to(device)
    current_channels = torch.from_numpy(ids_to_qa_channels(gt_ids[0])).unsqueeze(0).to(device)

    preds = []
    with torch.no_grad():
        for _ in range(n_steps):
            graph = build_graph_from_ids(current_ids[0, 0].cpu().numpy())
            graph = {k: v.to(device) for k, v in graph.items()}
            pred = model(graph, current_channels)
            preds.append(pred[0].cpu().numpy())
            current_channels = canonicalize_pred_channels_for_next_step(pred)
            next_ids = channels_to_segmented_ids(pred[0].cpu().numpy())
            current_ids = torch.from_numpy(next_ids).unsqueeze(0).unsqueeze(0).to(device)

    run_name = cfg.get("run_name", Path(ckpt_path).parent.parent.name)
    out_dir = Path(result_dir) / "test" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    assets = save_rollout_visuals(np.asarray(preds, dtype=np.float32), gt_ids, out_dir, "GraphNet-QA")

    metrics = {
        "model": "graph_qa",
        "ckpt_path": str(ckpt_path),
        "seq_idx": int(seq_idx),
        "n_steps": int(n_steps),
        "train_n_step": int(cfg["training"]["n_step"]),
        "assets": assets,
    }
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)
    return metrics


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    metrics = run_test_graph_qa(
        ckpt_path="./data/result/baseline/graph_qa/train/YOUR_RUN/checkpoints/final.pt",
        h5_path="./data/training_data/trainset_PF_512_dt6_All.h5",
        device=device,
    )
    print(json.dumps(metrics, indent=2))
