from __future__ import annotations

import json
import traceback
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from baseline.qa_common import ids_to_qa_channels

CHANNEL_SPECS = {
    "boundary": {"index": 0, "cmap": "magma", "vmin": 0.0, "vmax": 1.0, "label": "Boundary"},
    "distance": {"index": 1, "cmap": "viridis", "vmin": 0.0, "vmax": 1.0, "label": "Distance"},
    "radius": {"index": 2, "cmap": "plasma", "vmin": 0.0, "vmax": 1.0, "label": "Radius"},
}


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
        loss_json = cfg_path.parent / "loss_history.json"
        if ckpt.exists() and loss_json.exists():
            return cfg_path.parent
    return None


def find_existing_test_run(result_root: str | Path, run_name: str) -> Path | None:
    test_dir = Path(result_root) / "test" / run_name
    required = [
        test_dir / "metrics.json",
        test_dir / "pred_channels.npy",
        test_dir / "pred_labels.npy",
        test_dir / "gt_ids.npy",
    ]
    return test_dir if all(p.exists() for p in required) else None


def render_test_outputs_if_needed(test_dir: str | Path, title: str) -> dict:
    test_dir = Path(test_dir)
    pred_channels = np.load(test_dir / "pred_channels.npy")
    gt_ids = np.load(test_dir / "gt_ids.npy")
    from baseline.qa_common import save_rollout_visuals

    # Re-rendering is cheap relative to re-running model inference and keeps logic simple.
    assets = save_rollout_visuals(
        pred_channels=pred_channels,
        gt_ids=gt_ids,
        out_dir=test_dir,
        title=title,
    )
    metrics = _read_json(test_dir / "metrics.json") or {}
    metrics["assets"] = assets
    with open(test_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)
    return metrics


def load_loss_history(run_dir: str | Path) -> list[float]:
    data = _read_json(Path(run_dir) / "loss_history.json")
    if not data:
        return []
    return [float(x) for x in data.get("loss_history", [])]


def _rgb_from_scalar(frame: np.ndarray, cmap: str, vmin: float | None = None, vmax: float | None = None) -> np.ndarray:
    fig = plt.figure(figsize=(5.12, 5.12), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(frame, interpolation="nearest", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.axis("off")
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    rgba = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)
    arr = rgba[..., :3].copy()
    plt.close(fig)
    return arr


def _two_row_frame(pred: np.ndarray, gt: np.ndarray, title: str, cmap: str, vmin: float | None = None, vmax: float | None = None) -> np.ndarray:
    fig, axes = plt.subplots(2, 1, figsize=(5.0, 8.5), dpi=120)
    axes[0].imshow(pred, interpolation="nearest", cmap=cmap, vmin=vmin, vmax=vmax)
    axes[0].set_title(f"{title} | Prediction", fontsize=11)
    axes[0].axis("off")
    axes[1].imshow(gt, interpolation="nearest", cmap=cmap, vmin=vmin, vmax=vmax)
    axes[1].set_title("Ground Truth", fontsize=11)
    axes[1].axis("off")
    plt.tight_layout()
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    rgba = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)
    arr = rgba[..., :3].copy()
    plt.close(fig)
    return arr


def write_gif(frames: list[np.ndarray], gif_path: str | Path, fps: int = 4) -> None:
    gif_path = Path(gif_path)
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(gif_path, frames, fps=fps, loop=0)


def create_rollout_animations(
    pred_channels: np.ndarray,
    pred_labels: np.ndarray,
    gt_ids: np.ndarray,
    out_dir: str | Path,
    title: str,
    fps: int = 4,
) -> dict[str, str]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_steps = pred_channels.shape[0]

    channel_frames = {name: [] for name in CHANNEL_SPECS}
    reconstructed_frames = []
    for ti in tqdm(range(n_steps), desc=f"{title} single-run render", leave=False):
        gt_channels = ids_to_qa_channels(gt_ids[ti + 1])
        for name, spec in CHANNEL_SPECS.items():
            idx = spec["index"]
            channel_frames[name].append(
                _two_row_frame(
                    pred_channels[ti, idx],
                    gt_channels[idx],
                    f"{title} | {spec['label']} | t={ti + 1}",
                    cmap=spec["cmap"],
                    vmin=spec["vmin"],
                    vmax=spec["vmax"],
                )
            )
        reconstructed_frames.append(
            _two_row_frame(pred_labels[ti], gt_ids[ti + 1], f"{title} | t={ti + 1}", cmap="nipy_spectral")
        )

    recon_gif = out_dir / "reconstructed_rollout.gif"
    out = {}
    for name, frames in channel_frames.items():
        gif = out_dir / f"{name}_rollout.gif"
        write_gif(frames, gif, fps=fps)
        out[f"{name}_gif"] = str(gif)
    write_gif(reconstructed_frames, recon_gif, fps=fps)
    out["reconstructed_gif"] = str(recon_gif)
    return out


def summarize_single_run(
    run_dir: str | Path,
    test_dir: str | Path,
    metrics: dict,
) -> dict:
    run_dir = Path(run_dir)
    test_dir = Path(test_dir)
    loss_history = load_loss_history(run_dir)
    pred_channels_path = test_dir / "pred_channels.npy"
    pred_labels_path = test_dir / "pred_labels.npy"
    gt_ids_path = test_dir / "gt_ids.npy"
    out = {
        "status": "ok",
        "run_dir": str(run_dir),
        "test_dir": str(test_dir),
        "metrics": metrics,
        "loss_history_path": str(run_dir / "loss_history.json"),
        "loss_curve_path": str(run_dir / "loss_curve.png"),
        "final_loss": float(loss_history[-1]) if loss_history else None,
        "pred_channels_path": str(pred_channels_path),
        "pred_labels_path": str(pred_labels_path),
        "gt_ids_path": str(gt_ids_path),
        "boundary_gif_path": str(test_dir / "boundary_rollout.gif"),
        "distance_gif_path": str(test_dir / "distance_rollout.gif"),
        "radius_gif_path": str(test_dir / "radius_rollout.gif"),
        "reconstructed_gif_path": str(test_dir / "reconstructed_rollout.gif"),
    }
    return out


def build_run_or_skip(
    *,
    model_name: str,
    result_root: str,
    expected_train_cfg: dict,
    train_fn,
    train_kwargs: dict,
    test_fn,
    test_kwargs: dict,
    render_title: str,
) -> dict:
    try:
        run_dir = find_matching_train_run(result_root, expected_train_cfg)
        if run_dir is None:
            run_dir = Path(train_fn(**train_kwargs))

        run_name = run_dir.name
        test_dir = find_existing_test_run(result_root, run_name)
        if test_dir is None:
            metrics = test_fn(
                ckpt_path=str(run_dir / "checkpoints" / "final.pt"),
                **test_kwargs,
            )
            test_dir = Path(result_root) / "test" / run_name
        else:
            metrics = render_test_outputs_if_needed(test_dir, render_title)

        return summarize_single_run(run_dir, test_dir, metrics)
    except Exception as e:
        return {
            "status": "failed",
            "model": model_name,
            "error": repr(e),
            "traceback": traceback.format_exc(),
        }


def save_loss_curve_grid(
    run_results: dict,
    n_samples_list: list[int],
    n_step_list: list[int],
    out_path: str | Path,
    title: str,
) -> None:
    rows, cols = len(n_samples_list), len(n_step_list)
    fig, axes = plt.subplots(rows, cols, figsize=(3.8 * cols, 2.8 * rows), squeeze=False)
    for ri, ns in enumerate(n_samples_list):
        for ci, st in enumerate(n_step_list):
            ax = axes[ri, ci]
            r = run_results.get((ns, st))
            if not r or r.get("status") != "ok":
                ax.set_facecolor("#efefef")
                ax.text(0.5, 0.5, "FAILED", ha="center", va="center", transform=ax.transAxes)
            else:
                hist = load_loss_history(r["run_dir"])
                if hist:
                    ax.plot(np.arange(1, len(hist) + 1), hist, linewidth=1.2, color="steelblue")
                else:
                    ax.text(0.5, 0.5, "NO LOSS", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(f"ns={ns}, step={st}", fontsize=9)
            ax.grid(True, linestyle="--", alpha=0.3)
            if ri == rows - 1:
                ax.set_xlabel("Epoch")
            if ci == 0:
                ax.set_ylabel("Loss")
    fig.suptitle(title, fontsize=12)
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_final_loss_heatmap(
    run_results: dict,
    n_samples_list: list[int],
    n_step_list: list[int],
    out_path: str | Path,
    title: str,
) -> None:
    mat = np.full((len(n_samples_list), len(n_step_list)), np.nan, dtype=np.float64)
    for ri, ns in enumerate(n_samples_list):
        for ci, st in enumerate(n_step_list):
            r = run_results.get((ns, st))
            if r and r.get("status") == "ok" and r.get("final_loss") is not None:
                mat[ri, ci] = float(r["final_loss"])
    fig, ax = plt.subplots(figsize=(1.8 * len(n_step_list) + 2, 1.6 * len(n_samples_list) + 2))
    im = ax.imshow(mat, cmap="magma_r")
    ax.set_xticks(np.arange(len(n_step_list)), labels=[str(x) for x in n_step_list])
    ax.set_yticks(np.arange(len(n_samples_list)), labels=[str(x) for x in n_samples_list])
    ax.set_xlabel("n_step")
    ax.set_ylabel("n_samples")
    ax.set_title(title)
    for ri in range(len(n_samples_list)):
        for ci in range(len(n_step_list)):
            val = mat[ri, ci]
            ax.text(ci, ri, "NA" if np.isnan(val) else f"{val:.3f}", ha="center", va="center", color="white", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.85)
    plt.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _load_pred_and_gt(r: dict, kind: str) -> tuple[np.ndarray, np.ndarray]:
    pred_path = Path(r["pred_channels_path"] if kind in CHANNEL_SPECS else r["pred_labels_path"])
    gt_ids = np.load(r["gt_ids_path"])
    pred = np.load(pred_path)
    if kind in CHANNEL_SPECS:
        idx = CHANNEL_SPECS[kind]["index"]
        gt = np.stack([ids_to_qa_channels(frame)[idx] for frame in gt_ids[1:]], axis=0)
        pred = pred[:, idx]
    else:
        gt = gt_ids[1:]
    return pred, gt


def save_sweep_grid_animation(
    run_results: dict,
    n_samples_list: list[int],
    n_step_list: list[int],
    out_gif: str | Path,
    title: str,
    kind: str = "continuous",
    fps: int = 4,
    n_frames: int = 12,
) -> bool:
    lengths = []
    for r in run_results.values():
        if r.get("status") != "ok":
            continue
        pred, gt = _load_pred_and_gt(r, kind)
        lengths.append(min(len(pred), len(gt)))
    if not lengths:
        return False
    use_n = min(min(lengths), n_frames)
    frame_ids = np.linspace(0, min(lengths) - 1, use_n, dtype=int)

    frames = []
    rows = len(n_samples_list) + 1
    cols = len(n_step_list)
    if kind in CHANNEL_SPECS:
        cmap = CHANNEL_SPECS[kind]["cmap"]
        vmin = CHANNEL_SPECS[kind]["vmin"]
        vmax = CHANNEL_SPECS[kind]["vmax"]
    else:
        cmap = "nipy_spectral"
        vmin = None
        vmax = None
    print(f"[save_sweep_grid_animation] Rendering {title} | {kind} | {len(frame_ids)} frames")
    for fi in tqdm(frame_ids, desc=f"{title} {kind} summary", leave=False):
        fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 2.8 * rows), squeeze=False)
        for ci, st in enumerate(n_step_list):
            gt_shown = False
            for ns in n_samples_list:
                r = run_results.get((ns, st))
                if r and r.get("status") == "ok":
                    _, gt = _load_pred_and_gt(r, kind)
                    if fi < len(gt):
                        axes[0, ci].imshow(gt[fi], interpolation="nearest", cmap=cmap, vmin=vmin, vmax=vmax)
                        axes[0, ci].set_title(f"step={st} | t={fi + 1}", fontsize=9)
                        gt_shown = True
                        break
            if not gt_shown:
                axes[0, ci].set_facecolor("#efefef")
                axes[0, ci].text(0.5, 0.5, "GT N/A", ha="center", va="center", transform=axes[0, ci].transAxes)
            axes[0, ci].axis("off")
            if ci == 0:
                axes[0, ci].text(-0.08, 0.5, "GT", transform=axes[0, ci].transAxes, rotation=90, ha="right", va="center", fontsize=9)

        for ri, ns in enumerate(n_samples_list, start=1):
            for ci, st in enumerate(n_step_list):
                ax = axes[ri, ci]
                r = run_results.get((ns, st))
                if not r or r.get("status") != "ok":
                    ax.set_facecolor("#efefef")
                    ax.text(0.5, 0.5, "FAILED", ha="center", va="center", transform=ax.transAxes)
                else:
                    pred, _ = _load_pred_and_gt(r, kind)
                    if fi < len(pred):
                        ax.imshow(pred[fi], interpolation="nearest", cmap=cmap, vmin=vmin, vmax=vmax)
                    else:
                        ax.set_facecolor("#efefef")
                        ax.text(0.5, 0.5, "N/A", ha="center", va="center", transform=ax.transAxes)
                ax.axis("off")
                if ci == 0:
                    ax.text(-0.08, 0.5, f"ns={ns}", transform=ax.transAxes, rotation=90, ha="right", va="center", fontsize=8)
        fig.suptitle(f"{title} | {kind} | t={fi + 1}", fontsize=11)
        plt.tight_layout(rect=(0, 0, 1, 0.97))
        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        rgba = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)
        frames.append(rgba[..., :3].copy())
        plt.close(fig)

    write_gif(frames, out_gif, fps=fps)
    return True
