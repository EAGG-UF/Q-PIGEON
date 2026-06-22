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


def _first_ok_for_step(run_results: dict, n_samples_list: list[int], n_step: int) -> dict | None:
    for ns in n_samples_list:
        r = run_results.get((ns, n_step))
        if isinstance(r, dict) and r.get("status") == "ok":
            return r
    return None


def _collect_arrays(run_results: dict, n_samples_list: list[int], n_step_list: list[int], kind: str) -> tuple[dict, dict]:
    pred_key = "pred_ecr_path" if kind == "ecr" else "pred_labels_path"
    gt_key = "gt_future_ecr_path" if kind == "ecr" else "gt_future_ids_path"

    pred_cache: dict = {}
    gt_cache: dict = {}
    for ns in n_samples_list:
        for st in n_step_list:
            r = run_results.get((ns, st))
            if not (isinstance(r, dict) and r.get("status") == "ok"):
                continue
            pred_path = r.get(pred_key)
            if isinstance(pred_path, str) and Path(pred_path).exists():
                pred_cache[(ns, st)] = np.load(pred_path)

    for st in n_step_list:
        r = _first_ok_for_step(run_results, n_samples_list, st)
        if r is None:
            continue
        gt_path = r.get(gt_key)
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
    if kind not in {"ecr", "id"}:
        raise ValueError(f"kind must be 'ecr' or 'id', got {kind}")

    pred_cache, gt_cache = _collect_arrays(run_results, n_samples_list, n_step_list, kind=kind)
    indices = _frame_indices(pred_cache, gt_cache, n_frames=n_frames)
    if not indices:
        return False

    cmap = "viridis" if kind == "ecr" else "nipy_spectral"
    pred_label = "Pred ECR" if kind == "ecr" else "Pred ID"
    gt_label = "GT ECR" if kind == "ecr" else "GT ID"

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
                ax.imshow(gt[fi], interpolation="nearest", cmap=cmap)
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
                    ax.imshow(pred[fi], interpolation="nearest", cmap=cmap)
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
