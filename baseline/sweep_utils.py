from __future__ import annotations

import json
import traceback
from pathlib import Path

import torch


def _read_json(path: Path) -> dict | None:
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def _nested_subset_match(cfg: dict, expected: dict) -> bool:
    for key, val in expected.items():
        if key not in cfg:
            return False
        cur = cfg[key]
        if isinstance(val, dict):
            if not isinstance(cur, dict):
                return False
            if not _nested_subset_match(cur, val):
                return False
        else:
            if cur != val:
                return False
    return True


def find_matching_train_run(result_root: str | Path, expected_cfg: dict) -> Path | None:
    train_root = Path(result_root) / "train"
    if not train_root.exists():
        return None
    for cfg_path in sorted(train_root.glob("*/config.json"), reverse=True):
        cfg = _read_json(cfg_path)
        if cfg is None:
            continue
        if not _nested_subset_match(cfg, expected_cfg):
            continue
        ckpt = cfg_path.parent / "checkpoints" / "final.pt"
        if ckpt.exists():
            return cfg_path.parent
    return None


def find_existing_test_run(result_root: str | Path, run_name: str) -> Path | None:
    test_dir = Path(result_root) / "test" / run_name
    metrics = test_dir / "metrics.json"
    return test_dir if metrics.exists() else None


def build_run_or_skip(
    *,
    model_name: str,
    result_root: str,
    expected_train_cfg: dict,
    train_fn,
    train_kwargs: dict,
    test_fn,
    test_kwargs: dict,
) -> dict:
    try:
        print(f"[sweep] {model_name} checking result_root={result_root}")
        run_dir = find_matching_train_run(result_root, expected_train_cfg)
        train_status = "reused"
        if run_dir is None:
            print(f"[sweep] {model_name} train -> no match found, starting new run")
            run_dir = Path(train_fn(**train_kwargs))
            train_status = "trained"
        else:
            print(f"[sweep] {model_name} train -> reusing {run_dir.name}")

        run_name = run_dir.name
        test_dir = find_existing_test_run(result_root, run_name)
        test_status = "reused"
        if test_dir is None:
            print(f"[sweep] {model_name} test -> no cached metrics for {run_name}, running test")
            metrics = test_fn(
                ckpt_path=str(run_dir / "checkpoints" / "final.pt"),
                **test_kwargs,
            )
            test_dir = Path(result_root) / "test" / run_name
            test_status = "tested"
        else:
            print(f"[sweep] {model_name} test -> reusing {test_dir.name}")
            metrics = _read_json(test_dir / "metrics.json") or {}

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return {
            "status": "ok",
            "model": model_name,
            "train_status": train_status,
            "test_status": test_status,
            "run_dir": str(run_dir),
            "test_dir": str(test_dir),
            "metrics": metrics,
        }
    except Exception as exc:
        tb = traceback.format_exc()
        print(f"[sweep] {model_name} failed: {exc!r}")
        print(tb)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {
            "status": "failed",
            "model": model_name,
            "error": repr(exc),
            "traceback": tb,
        }
