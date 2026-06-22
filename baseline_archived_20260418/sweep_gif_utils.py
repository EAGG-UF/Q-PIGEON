#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Utilities for building sweep-level grid GIFs from cached arrays.
"""

from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CHANNEL_KINDS = {
    "boundary": {"index": 0, "cmap": "magma", "label": "Boundary"},
    "distance": {"index": 1, "cmap": "viridis", "label": "Distance"},
    "ecr": {"index": 2, "cmap": "plasma", "label": "ECR"},
}


def _first_ok_for_step(run_results: dict, n_samples_list: list[int], n_step: int) -> dict | None:
    for ns in n_samples_list:
        r = run_results.get((ns, n_step))
        if isinstance(r, dict) and r.get("status") == "ok":
            return r
    return None


def _collect_arrays(run_results: dict, n_samples_list: list[int], n_step_list: list[int], kind: str) -> tuple[dict, dict]:
    pred_cache: dict = {}
    gt_cache: dict = {}
    for ns in n_samples_list:
        for st in n_step_list:
            r = run_results.get((ns, st))
            if not (isinstance(r, dict) and r.get("status") == "ok"):
                continue
            if kind in CHANNEL_KINDS:
                pred_path = r.get("pred_channels_path")
                if pred_path is None and kind == "ecr":
                    pred_path = r.get("pred_ecr_path")
            elif kind == "id":
                pred_path = r.get("pred_labels_path")
            else:
                raise ValueError(f"Unsupported kind: {kind}")
            if isinstance(pred_path, str) and Path(pred_path).exists():
                pred_cache[(ns, st)] = np.load(pred_path)

    for st in n_step_list:
        r = _first_ok_for_step(run_results, n_samples_list, st)
        if r is None:
            continue
        if kind in CHANNEL_KINDS:
            gt_path = r.get("gt_future_channels_path")
            if gt_path is None and kind == "ecr":
                gt_path = r.get("gt_future_ecr_path")
        elif kind == "id":
            gt_path = r.get("gt_future_ids_path")
        else:
            raise ValueError(f"Unsupported kind: {kind}")
        if isinstance(gt_path, str) and Path(gt_path).exists():
            gt_cache[st] = np.load(gt_path)

    return pred_cache, gt_cache


def _frame_indices(pred_cache: dict, gt_cache: dict, n_frames: int) -> list[int]:
    lengths = []
    for arr in pred_cache.values():
        if arr.ndim >= 3:
            lengths.append(int(arr.shape[0]))
    for arr in gt_cache.values():
        if arr.ndim >= 3:
            lengths.append(int(arr.shape[0]))
    if not lengths:
        return []
    t_min = max(1, min(lengths))
    n = min(int(n_frames), t_min)
    if n <= 0:
        return []
    return np.linspace(0, t_min - 1, n, dtype=int).tolist()


def save_grid_gif(
    run_results: dict,
    n_samples_list: list[int],
    n_step_list: list[int],
    out_path: str | Path,
    kind: str = "ecr",
    n_frames: int = 12,
    fps: int = 4,
    title_prefix: str = "Sweep",
) -> bool:
    """
    Save sweep grid GIF for either ECR or ID arrays.

    Returns True if GIF written, else False when required cache is unavailable.
    """
    if kind not in {*CHANNEL_KINDS.keys(), "id"}:
        raise ValueError(f"kind must be one of {sorted([*CHANNEL_KINDS.keys(), 'id'])}, got {kind}")

    pred_cache, gt_cache = _collect_arrays(run_results, n_samples_list, n_step_list, kind=kind)
    indices = _frame_indices(pred_cache, gt_cache, n_frames=n_frames)
    if not indices:
        return False

    if kind in CHANNEL_KINDS:
        spec = CHANNEL_KINDS[kind]
        cmap = spec["cmap"]
        pred_label = f"Pred {spec['label']}"
        gt_label = f"GT {spec['label']}"
    else:
        cmap = "nipy_spectral"
        pred_label = "Pred ID"
        gt_label = "GT ID"

    frames = []
    n_rows = len(n_samples_list) + 1
    n_cols = len(n_step_list)

    for fi in indices:
        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(3.0 * n_cols, 2.4 * n_rows),
            squeeze=False,
        )

        for ci, st in enumerate(n_step_list):
            ax = axes[0, ci]
            gt = gt_cache.get(st)
            if gt is None or fi >= gt.shape[0]:
                ax.set_facecolor("#efefef")
                ax.text(0.5, 0.5, "GT N/A", ha="center", va="center", transform=ax.transAxes, fontsize=9)
            else:
                if kind in CHANNEL_KINDS and gt.ndim == 4:
                    frame = gt[fi, CHANNEL_KINDS[kind]["index"]]
                else:
                    frame = gt[fi]
                ax.imshow(frame, interpolation="nearest", cmap=cmap, vmin=0.0 if kind in CHANNEL_KINDS else None, vmax=1.0 if kind in CHANNEL_KINDS else None)
                ax.set_title(f"n_step={st} | t={fi}", fontsize=9)
            ax.axis("off")
            if ci == 0:
                ax.text(-0.08, 0.5, gt_label, transform=ax.transAxes, rotation=90, ha="right", va="center", fontsize=9)

        for ri, ns in enumerate(n_samples_list, start=1):
            for ci, st in enumerate(n_step_list):
                ax = axes[ri, ci]
                pred = pred_cache.get((ns, st))
                if pred is None or fi >= pred.shape[0]:
                    ax.set_facecolor("#efefef")
                    ax.text(0.5, 0.5, "N/A", ha="center", va="center", transform=ax.transAxes, fontsize=9)
                else:
                    if kind in CHANNEL_KINDS and pred.ndim == 4:
                        frame = pred[fi, CHANNEL_KINDS[kind]["index"]]
                    else:
                        frame = pred[fi]
                    ax.imshow(frame, interpolation="nearest", cmap=cmap, vmin=0.0 if kind in CHANNEL_KINDS else None, vmax=1.0 if kind in CHANNEL_KINDS else None)
                ax.axis("off")
                if ci == 0:
                    ax.text(
                        -0.08,
                        0.5,
                        f"{pred_label}\nns={ns}",
                        transform=ax.transAxes,
                        rotation=90,
                        ha="right",
                        va="center",
                        fontsize=8,
                    )

        fig.suptitle(f"{title_prefix} — {kind.upper()} grid", fontsize=11)
        plt.tight_layout()
        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        # Matplotlib API differs by version: prefer buffer_rgba for compatibility.
        rgba = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)
        arr = rgba[..., :3].copy()
        frames.append(arr)
        plt.close(fig)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out_path, frames, fps=fps, loop=0)
    return True
