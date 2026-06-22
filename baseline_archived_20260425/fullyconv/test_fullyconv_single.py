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

from baseline.fullyconv.model import FullyConvQAModel
from baseline.qa_common import (
    ids_to_feature_channel,
    load_ground_truth_ids,
    save_single_feature_rollout_visuals,
)


def run_test_fullyconv_single(
    ckpt_path: str,
    h5_path: str,
    feature_name: str,
    seq_idx: int = -1,
    n_steps: int = 100,
    result_dir: str = "./data/result/baseline_single_feature/fullyconv",
    device: torch.device | None = None,
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt["train_config"]
    model = FullyConvQAModel(**cfg["model"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    gt_ids = load_ground_truth_ids(h5_path, seq_idx=seq_idx)
    n_steps = min(n_steps, gt_ids.shape[0] - 1)
    current = torch.from_numpy(ids_to_feature_channel(gt_ids[0], feature_name)).unsqueeze(0).to(device)

    preds = []
    with torch.no_grad():
        for _ in range(n_steps):
            pred = model(current)
            preds.append(pred[0].cpu().numpy())
            current = pred.clamp(0.0, 1.0)

    run_name = cfg.get("run_name", Path(ckpt_path).parent.parent.name)
    out_dir = Path(result_dir) / "test" / run_name
    assets = save_single_feature_rollout_visuals(np.asarray(preds, dtype=np.float32), gt_ids, feature_name, out_dir, f"Fully-conv {feature_name}")
    metrics = {
        "model": "fullyconv_single",
        "feature_name": feature_name,
        "ckpt_path": str(ckpt_path),
        "seq_idx": int(seq_idx),
        "n_steps": int(n_steps),
        "train_n_step": int(cfg["training"]["n_step"]),
        "assets": assets,
    }
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)
    return metrics
