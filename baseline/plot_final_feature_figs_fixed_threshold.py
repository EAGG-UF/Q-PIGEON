from __future__ import annotations

import argparse
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from baseline.qa_common import FEATURE_SPECS, ids_to_feature_channel
from plot_style import (
    DPI,
    FIGSIZE,
    FONT_SIZE,
    LABEL_MEAN_GRAIN_AREA,
    LABEL_TIME,
    apply_matplotlib_style,
)


BASELINE_ROOT = Path("./data/result/baseline_single_feature")
QPIGEON_ANALYSIS_ROOT = Path("./data/result/experiment_1_analysis")
DEFAULT_OUT_DIR = Path("./data/result/final_feature_figs/fixed_threshold")
CACHE_DIRNAME = "_feature_cache"

FINAL_FIG_DPI = DPI
FINAL_FIGSIZE = FIGSIZE
FIG_FONT_SIZE = FONT_SIZE
FIG_TICK_FONT_SIZE = FONT_SIZE
FIG_LEGEND_FONT_SIZE = FONT_SIZE
FIG_XLABEL = LABEL_TIME
FIG_YLABEL_AREA = LABEL_MEAN_GRAIN_AREA
FIG_TICK_PAD = 1
FIG_LEGEND_KWARGS = {
    "fontsize": FIG_LEGEND_FONT_SIZE,
    "frameon": False,
}

apply_matplotlib_style(plt)

# Fig3 constants
DT_PER_STEP = 0.6
INTERVALS_LABEL = {1: "0.6 s", 5: "3.0 s", 10: "6.0 s", 15: "9.0 s", 20: "12.0 s"}
CACHE_VERSION_FIG3 = "v3_exp1_multiseed_qpigeon_connected_components"
MODEL_ORDER_FIG3 = [
    ("Q-PIGEON", "qpigeon",   "#4c94d4"),
    ("PRIMME",   "primme",    "#8c564b"),
    ("FullyConv","fullyconv", "#1f77b4"),
    ("U-Net",    "unet",      "#2ca02c"),
    ("ConvLSTM", "convlstm",  "#e377c2"),
]

MODEL_ORDER = [
    ("Q-PIGEON", "qpigeon"),
    ("PRIMME", "primme"),
    ("FullyConv", "fullyconv"),
    ("U-Net", "unet"),
    ("ConvLSTM", "convlstm"),
]

MODEL_COLORS = {
    "Q-PIGEON": "#d55e00",
    "PRIMME": "#8c564b",
    "FullyConv": "#1f77b4",
    "U-Net": "#2ca02c",
    "ConvLSTM": "#e377c2",
    "GT": "#111111",
}

SWEEP_N_SAMPLES = [1, 5, 10, 20]
SWEEP_N_STEPS = [1, 5, 10, 15, 20]
DISPLAY_STEPS_FIG1 = [0, 25, 50, 75, 100]
DISPLAY_STEP_FIG2 = 20
QPIGEON_SEED = 10
FIG3_SEED_LIST = [10, 20, 30, 40, 50]


def time_label(step: int) -> str:
    return f"{step * DT_PER_STEP:.1f} s"


def delta_t_label(step: int) -> str:
    return rf"$\Delta t$ = {time_label(step)}"


def style_final_axis(ax: plt.Axes, *, show_grid: bool = False) -> None:
    ax.tick_params(axis="both", labelsize=FIG_TICK_FONT_SIZE, pad=FIG_TICK_PAD)
    if show_grid:
        ax.grid(True, linestyle="--", alpha=0.3)
    else:
        ax.grid(False)


def save_final_figure(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=FINAL_FIG_DPI, facecolor="white")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create final comparison figures for feature-wise baselines.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Directory where the generated figures will be saved.",
    )
    parser.add_argument(
        "--boundary-threshold",
        type=float,
        default=0.5,
        help="Threshold used to binarize boundary maps for display and error computation.",
    )
    parser.add_argument(
        "--features",
        nargs="+",
        default=["boundary"],
        choices=["boundary", "distance", "ecr"],
        help="Subset of features to plot.",
    )
    parser.add_argument(
        "--figs",
        nargs="+",
        default=["1", "2", "3"],
        choices=["1", "2", "3"],
        help="Subset of figures to generate.",
    )
    parser.add_argument(
        "--n-steps",
        type=int,
        nargs="+",
        default=None,
        help="Training intervals to include in Fig1/Fig2/Fig3. Defaults to the full sweep.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, os.cpu_count() or 1),
        help="CPU worker processes used for independent plotting and curve-computation tasks.",
    )
    return parser.parse_args()


def threshold_dir_name(boundary_threshold: float) -> str:
    return f"threshold_{boundary_threshold:g}"


def resolve_out_dir(out_dir: Path, boundary_threshold: float) -> Path:
    if out_dir == DEFAULT_OUT_DIR:
        return out_dir / threshold_dir_name(boundary_threshold)
    return out_dir


def feature_cmap(feature_name: str) -> str:
    if feature_name == "boundary":
        return "gray_r"
    return str(FEATURE_SPECS[feature_name]["cmap"])


def parse_run_name(run_name: str) -> tuple[int | None, int | None]:
    step = None
    nseq = None
    for part in run_name.split("_"):
        if part.startswith("step"):
            try:
                step = int(part[4:])
            except ValueError:
                pass
        if part.startswith("nseq"):
            try:
                nseq = int(part[4:])
            except ValueError:
                pass
    return step, nseq


def parse_run_seed(run_name: str) -> int | None:
    for part in run_name.split("_"):
        if part.startswith("seed"):
            try:
                return int(part[4:])
            except ValueError:
                pass
    return None


def feature_from_ids_sequence(ids_seq: np.ndarray, feature_name: str) -> np.ndarray:
    frames = []
    for frame in ids_seq:
        frames.append(ids_to_feature_channel(frame, feature_name)[0])
    return np.stack(frames, axis=0).astype(np.float32)


def load_or_compute_feature_cache(cache_path: Path, ids_seq: np.ndarray, feature_name: str) -> np.ndarray:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        return np.load(cache_path)
    feat = feature_from_ids_sequence(ids_seq, feature_name)
    np.save(cache_path, feat)
    return feat


def normalize_prediction_sequence(
    pred_seq: np.ndarray,
    gt_seq: np.ndarray,
    *,
    pred_is_ids: bool,
    gt_is_ids: bool,
    feature_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    pred_seq = np.asarray(pred_seq)
    if pred_is_ids:
        if pred_seq.ndim != 3:
            raise ValueError(f"Unexpected pred_ids shape {pred_seq.shape}")
        pred_feature = feature_from_ids_sequence(pred_seq, feature_name)
    else:
        if pred_seq.ndim == 4:
            pred_feature = pred_seq[:, 0]
        elif pred_seq.ndim == 3:
            pred_feature = pred_seq
        else:
            raise ValueError(f"Unexpected pred_feature shape {pred_seq.shape}")
        pred_feature = pred_feature.astype(np.float32)

    gt_seq = np.asarray(gt_seq)
    if gt_is_ids:
        gt_feature = feature_from_ids_sequence(gt_seq, feature_name)
    else:
        if gt_seq.ndim == 4:
            gt_feature = gt_seq[:, 0]
        elif gt_seq.ndim == 3:
            gt_feature = gt_seq
        else:
            raise ValueError(f"Unexpected gt_feature shape {gt_seq.shape}")
        gt_feature = gt_feature.astype(np.float32)

    init_feature = gt_feature[0:1]
    if pred_feature.shape[0] == gt_feature.shape[0]:
        pred_full = pred_feature.astype(np.float32)
    elif pred_feature.shape[0] + 1 == gt_feature.shape[0]:
        pred_full = np.concatenate([init_feature, pred_feature.astype(np.float32)], axis=0)
    else:
        usable = min(pred_feature.shape[0], gt_feature.shape[0] - 1)
        pred_full = np.concatenate([init_feature, pred_feature[:usable].astype(np.float32)], axis=0)
        gt_feature = gt_feature[: usable + 1]
    gt_full = gt_feature[: pred_full.shape[0]]
    return pred_full, gt_full


def find_single_feature_run(model_key: str, feature_name: str, n_samples: int, n_step: int) -> Path | None:
    root = BASELINE_ROOT / model_key / feature_name / "test"
    if not root.exists():
        return None
    for run in sorted(root.iterdir(), reverse=True):
        if not run.is_dir():
            continue
        step, nseq = parse_run_name(run.name)
        if step == n_step and nseq == n_samples and (run / "metrics.json").exists():
            return run
    return None


def find_single_feature_run_for_seed(
    model_key: str,
    feature_name: str,
    n_samples: int,
    n_step: int,
    seed: int,
) -> Path | None:
    root = BASELINE_ROOT / model_key / feature_name / "test"
    if not root.exists():
        return None
    for run in sorted(root.iterdir(), reverse=True):
        if not run.is_dir():
            continue
        step, nseq = parse_run_name(run.name)
        run_seed = parse_run_seed(run.name)
        if step == n_step and nseq == n_samples and run_seed == seed and (run / "metrics.json").exists():
            return run
    return None


def find_primme_run(n_samples: int, n_step: int) -> Path | None:
    root = BASELINE_ROOT / "primme" / "test"
    if not root.exists():
        return None
    for run in sorted(root.iterdir(), reverse=True):
        if not run.is_dir():
            continue
        step, nseq = parse_run_name(run.name)
        if step == n_step and nseq == n_samples and (run / "metrics.json").exists():
            return run
    return None


def find_primme_run_for_seed(n_samples: int, n_step: int, seed: int) -> Path | None:
    root = BASELINE_ROOT / "primme" / "test"
    if not root.exists():
        return None
    for run in sorted(root.iterdir(), reverse=True):
        if not run.is_dir():
            continue
        step, nseq = parse_run_name(run.name)
        run_seed = parse_run_seed(run.name)
        if step == n_step and nseq == n_samples and run_seed == seed and (run / "metrics.json").exists():
            return run
    return None


def load_qpigeon_feature(feature_name: str, n_samples: int, n_step: int) -> dict | None:
    run_dir = QPIGEON_ANALYSIS_ROOT / f"ns{n_samples}_nstep{n_step}_seed{QPIGEON_SEED}"
    pred_path = run_dir / "pred_frames.npy"
    gt_path = QPIGEON_ANALYSIS_ROOT / "gt" / "gt_frames.npy"
    if not (pred_path.exists() and gt_path.exists()):
        return None
    pred_ids = np.load(pred_path)
    gt_ids = np.load(gt_path)
    cache_root = DEFAULT_OUT_DIR / CACHE_DIRNAME / "qpigeon" / f"ns{n_samples}_step{n_step}_seed{QPIGEON_SEED}"
    pred_feat = load_or_compute_feature_cache(cache_root / f"pred_{feature_name}.npy", pred_ids, feature_name)
    gt_feat = load_or_compute_feature_cache(cache_root / f"gt_{feature_name}.npy", gt_ids, feature_name)
    pred_full, gt_full = normalize_prediction_sequence(
        pred_feat,
        gt_feat,
        pred_is_ids=False,
        gt_is_ids=False,
        feature_name=feature_name,
    )
    return {
        "label": "Q-PIGEON",
        "pred": pred_full,
        "gt": gt_full,
        "source": run_dir,
    }


def load_primme_feature(feature_name: str, n_samples: int, n_step: int) -> dict | None:
    run_dir = find_primme_run(n_samples, n_step)
    if run_dir is None:
        return None
    pred_ids = np.load(run_dir / "pred_ids.npy")
    gt_ids = np.load(run_dir / "gt_ids.npy")
    cache_root = DEFAULT_OUT_DIR / CACHE_DIRNAME / "primme" / f"ns{n_samples}_step{n_step}"
    pred_feat = load_or_compute_feature_cache(cache_root / f"pred_{feature_name}.npy", pred_ids, feature_name)
    gt_feat = load_or_compute_feature_cache(cache_root / f"gt_{feature_name}.npy", gt_ids, feature_name)
    pred_full, gt_full = normalize_prediction_sequence(
        pred_feat,
        gt_feat,
        pred_is_ids=False,
        gt_is_ids=False,
        feature_name=feature_name,
    )
    return {
        "label": "PRIMME",
        "pred": pred_full,
        "gt": gt_full,
        "source": run_dir,
    }


def load_single_feature_model(model_label: str, model_key: str, feature_name: str, n_samples: int, n_step: int) -> dict | None:
    run_dir = find_single_feature_run(model_key, feature_name, n_samples, n_step)
    if run_dir is None:
        return None
    pred_feature = np.load(run_dir / "pred_feature.npy")
    gt_feature = np.load(run_dir / "gt_feature.npy")
    pred_full, gt_full = normalize_prediction_sequence(
        pred_feature,
        gt_feature,
        pred_is_ids=False,
        gt_is_ids=False,
        feature_name=feature_name,
    )
    return {
        "label": model_label,
        "pred": pred_full,
        "gt": gt_full,
        "source": run_dir,
    }


def load_model_feature(model_label: str, model_key: str, feature_name: str, n_samples: int, n_step: int) -> dict | None:
    if model_key == "qpigeon":
        return load_qpigeon_feature(feature_name, n_samples, n_step)
    if model_key == "primme":
        return load_primme_feature(feature_name, n_samples, n_step)
    return load_single_feature_model(model_label, model_key, feature_name, n_samples, n_step)


def prepare_display(frame: np.ndarray, feature_name: str, boundary_threshold: float) -> np.ndarray:
    frame = np.asarray(frame, dtype=np.float32)
    if feature_name == "boundary":
        return (frame >= boundary_threshold).astype(np.float32)
    return np.clip(frame, 0.0, 1.0)


def curve_from_sequence(seq: np.ndarray, feature_name: str, boundary_threshold: float) -> np.ndarray:
    if feature_name == "boundary":
        seq_disp = (seq >= boundary_threshold).astype(np.float32)
        return seq_disp.mean(axis=(1, 2))
    return seq.mean(axis=(1, 2))


def add_missing_panel(ax: plt.Axes, text: str) -> None:
    ax.set_facecolor("#f4f4f4")
    ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=FIG_FONT_SIZE, color="#666666")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_fig1(feature_name: str, n_samples: int, n_step: int, out_dir: Path, boundary_threshold: float) -> None:
    rows = [("Ground Truth", "gt")] + MODEL_ORDER
    cols = len(DISPLAY_STEPS_FIG1)
    fig, axes = plt.subplots(len(rows), cols, figsize=FINAL_FIGSIZE)
    cmap = feature_cmap(feature_name)
    chosen_gt = None

    qpigeon_data = load_qpigeon_feature(feature_name, n_samples, n_step)
    if qpigeon_data is not None:
        chosen_gt = qpigeon_data["gt"]
    else:
        primme_data = load_primme_feature(feature_name, n_samples, n_step)
        if primme_data is not None:
            chosen_gt = primme_data["gt"]

    for ri, (label, model_key) in enumerate(rows):
        if model_key == "gt":
            if chosen_gt is None:
                for ci in range(cols):
                    add_missing_panel(axes[ri, ci], "GT\nMissing")
                continue
            seq_pred = chosen_gt
            seq_gt = chosen_gt
        else:
            item = load_model_feature(label, model_key, feature_name, n_samples, n_step)
            if item is None:
                for ci in range(cols):
                    add_missing_panel(axes[ri, ci], "Missing")
                axes[ri, 0].set_ylabel(label, rotation=90, fontsize=FIG_FONT_SIZE)
                continue
            seq_pred = item["pred"]
            seq_gt = item["gt"]
            if chosen_gt is None:
                chosen_gt = seq_gt

        max_idx = min(len(seq_pred) - 1, len(seq_gt) - 1)
        frame_ids = [min(idx, max_idx) for idx in DISPLAY_STEPS_FIG1]
        for ci, frame_idx in enumerate(frame_ids):
            frame = seq_gt[0] if frame_idx == 0 else (seq_gt[frame_idx] if model_key == "gt" else seq_pred[frame_idx])
            disp = prepare_display(frame, feature_name, boundary_threshold)
            axes[ri, ci].imshow(disp, cmap=cmap, vmin=0.0, vmax=1.0, interpolation="nearest")
            axes[ri, ci].set_xticks([])
            axes[ri, ci].set_yticks([])
            if ri == 0:
                axes[ri, ci].set_title(time_label(frame_idx), fontsize=FIG_FONT_SIZE)
            if ci == 0:
                axes[ri, ci].set_ylabel(label, fontsize=FIG_FONT_SIZE)

    fig.subplots_adjust(left=0.09, right=0.95, bottom=0.035, top=0.95, wspace=0.002, hspace=0.045)
    save_final_figure(fig, out_dir / f"Fig1_{feature_name}_ns{n_samples}_step{n_step}.png")
    plt.close(fig)


def plot_fig2(feature_name: str, n_samples: int, out_dir: Path, boundary_threshold: float) -> None:
    rows = [("Ground Truth", "gt")] + MODEL_ORDER
    cols = len(SWEEP_N_STEPS)
    fig, axes = plt.subplots(len(rows), cols, figsize=FINAL_FIGSIZE)
    cmap = feature_cmap(feature_name)
    if cols == 1:
        axes = np.asarray(axes).reshape(len(rows), 1)
    for ci, n_step in enumerate(SWEEP_N_STEPS):
        qpigeon_data = load_qpigeon_feature(feature_name, n_samples, n_step)
        chosen_gt = qpigeon_data["gt"] if qpigeon_data is not None else None
        if chosen_gt is None:
            primme_data = load_primme_feature(feature_name, n_samples, n_step)
            if primme_data is not None:
                chosen_gt = primme_data["gt"]
        for ri, (label, model_key) in enumerate(rows):
            ax = axes[ri, ci]
            if model_key == "gt":
                if chosen_gt is None:
                    add_missing_panel(ax, "GT\nMissing")
                    continue
                seq = chosen_gt
            else:
                item = load_model_feature(label, model_key, feature_name, n_samples, n_step)
                if item is None:
                    add_missing_panel(ax, "Missing")
                    if ci == 0:
                        ax.set_ylabel(label, fontsize=FIG_FONT_SIZE)
                    continue
                seq = item["pred"]
                if chosen_gt is None:
                    chosen_gt = item["gt"]
            max_idx = min(DISPLAY_STEP_FIG2, len(seq) - 1)
            disp = prepare_display(seq[max_idx], feature_name, boundary_threshold)
            ax.imshow(disp, cmap=cmap, vmin=0.0, vmax=1.0, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if ci == 0:
                ax.set_ylabel(label, fontsize=FIG_FONT_SIZE)
            if ri == 0:
                ax.set_title(time_label(n_step), fontsize=FIG_FONT_SIZE)
    fig.subplots_adjust(left=0.09, right=0.95, bottom=0.035, top=0.955, wspace=0.002, hspace=0.045)
    save_final_figure(fig, out_dir / f"Fig2_{feature_name}_ns{n_samples}.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig3: grain area vs time
# ---------------------------------------------------------------------------

def _grain_area_from_ids_map(ids2d: np.ndarray) -> float:
    _, counts = np.unique(ids2d, return_counts=True)
    return float(counts.mean())


def _threshold_tag(threshold: float) -> str:
    return f"thr{int(round(threshold * 1000)):03d}"


def _grain_area_from_boundary_map(bmap: np.ndarray, threshold: float) -> float:
    """
    Recover an approximate grain count from a thresholded boundary map.

    We treat non-boundary pixels as grain interiors and count their connected
    components. The average grain area stays on the same definition used by the
    ID-based curves: total lattice pixels divided by number of grains.
    """
    boundary = np.asarray(bmap, dtype=np.float32) >= float(threshold)
    if boundary.ndim != 2:
        raise ValueError(f"Expected a 2D boundary map, got shape {boundary.shape}")

    if not np.any(boundary):
        return float(boundary.size)

    interior = ~boundary
    structure = np.array(
        [
            [0, 1, 0],
            [1, 1, 1],
            [0, 1, 0],
        ],
        dtype=np.uint8,
    )
    _, n_grains = ndi.label(interior, structure=structure)
    if n_grains <= 0:
        return float(boundary.size)
    return float(boundary.size) / float(n_grains)


def _compute_grain_area_series_qpigeon(n_samples: int, n_step: int, seed: int = QPIGEON_SEED) -> np.ndarray | None:
    path = QPIGEON_ANALYSIS_ROOT / f"ns{n_samples}_nstep{n_step}_seed{seed}" / "pred_areas.npy"
    if path.exists():
        return np.load(path).astype(np.float32)
    return None


def _compute_grain_area_series_primme(n_samples: int, n_step: int, seed: int | None = None) -> np.ndarray | None:
    run_dir = find_primme_run(n_samples, n_step) if seed is None else find_primme_run_for_seed(n_samples, n_step, seed)
    if run_dir is None:
        return None
    pred_path = run_dir / "pred_ids.npy"
    gt_path = run_dir / "gt_ids.npy"
    if not (pred_path.exists() and gt_path.exists()):
        return None
    pred_ids = np.load(pred_path)
    gt_ids = np.load(gt_path)
    initial = _grain_area_from_ids_map(gt_ids[0])
    areas = np.array([
        _grain_area_from_ids_map(pred_ids[t].round().astype(np.int64))
        for t in range(len(pred_ids))
    ], dtype=np.float32)
    return np.concatenate([[initial], areas])


def _compute_grain_area_series_baseline(
    model_key: str,
    n_samples: int,
    n_step: int,
    boundary_threshold: float,
    seed: int | None = None,
) -> np.ndarray | None:
    run_dir = (
        find_single_feature_run(model_key, "boundary", n_samples, n_step)
        if seed is None
        else find_single_feature_run_for_seed(model_key, "boundary", n_samples, n_step, seed)
    )
    if run_dir is None:
        return None
    pred_path = run_dir / "pred_feature.npy"
    gt_path = run_dir / "gt_ids.npy"
    if not (pred_path.exists() and gt_path.exists()):
        return None
    pred = np.load(pred_path)
    gt_ids = np.load(gt_path)
    initial = _grain_area_from_ids_map(gt_ids[0])
    areas = np.array(
        [_grain_area_from_boundary_map(pred[t, 0], boundary_threshold) for t in range(len(pred))],
        dtype=np.float32,
    )
    return np.concatenate([[initial], areas])


def _load_cached_grain_area(
    cache_dir: Path,
    model_key: str,
    n_samples: int,
    n_step: int,
    boundary_threshold: float,
    seed: int | None = None,
) -> np.ndarray | None:
    seed_tag = f"seed{seed}" if seed is not None else "latest"
    cache_path = (
        cache_dir
        / CACHE_DIRNAME
        / CACHE_VERSION_FIG3
        / f"grain_area_{model_key}"
        / _threshold_tag(boundary_threshold)
        / seed_tag
        / f"ns{n_samples}_step{n_step}.npy"
    )
    if cache_path.exists():
        return np.load(cache_path)
    if model_key == "qpigeon":
        arr = _compute_grain_area_series_qpigeon(n_samples, n_step, QPIGEON_SEED if seed is None else seed)
    elif model_key == "primme":
        arr = _compute_grain_area_series_primme(n_samples, n_step, seed)
    else:
        arr = _compute_grain_area_series_baseline(model_key, n_samples, n_step, boundary_threshold, seed)
    if arr is None:
        return None
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, arr)
    return arr


def _load_grain_area_ensemble(
    out_dir: Path,
    model_key: str,
    n_samples: int,
    n_step: int,
    boundary_threshold: float,
) -> list[np.ndarray]:
    curves = []
    for seed in FIG3_SEED_LIST:
        arr = _load_cached_grain_area(out_dir, model_key, n_samples, n_step, boundary_threshold, seed)
        if arr is not None:
            curves.append(arr)
    if not curves:
        arr = _load_cached_grain_area(out_dir, model_key, n_samples, n_step, boundary_threshold)
        if arr is not None:
            curves.append(arr)
    return curves


def _fig3_cell_task(args: tuple[str, str, int, int, float]) -> tuple[str, int, list[np.ndarray]]:
    out_dir, model_key, n_samples, n_step, boundary_threshold = args
    curves = _load_grain_area_ensemble(Path(out_dir), model_key, n_samples, n_step, boundary_threshold)
    return model_key, n_step, curves


def _plot_fig2_task(args: tuple[str, int, str, float]) -> None:
    feature_name, n_samples, out_dir, boundary_threshold = args
    plot_fig2(feature_name, n_samples, Path(out_dir), boundary_threshold)


def _plot_fig1_task(args: tuple[str, int, int, str, float]) -> None:
    feature_name, n_samples, n_step, out_dir, boundary_threshold = args
    plot_fig1(feature_name, n_samples, n_step, Path(out_dir), boundary_threshold)


def plot_fig3(out_dir: Path, n_samples: int, boundary_threshold: float, workers: int = 1) -> None:
    out_path = out_dir / f"Fig3_grain_area_vs_time_ns{n_samples}.png"

    gt_areas_path = QPIGEON_ANALYSIS_ROOT / "gt" / "gt_areas.npy"
    if not gt_areas_path.exists():
        print("[plot] Fig3: GT areas not found, skipping")
        return
    gt_areas = np.load(gt_areas_path).astype(np.float32)
    T_full = len(gt_areas)
    t_axis = np.arange(T_full) * DT_PER_STEP

    GT_COLOR = "#e07b00"
    y_lo = float(gt_areas[0]) * 0.8
    y_hi = float(gt_areas[-1]) * 2.0

    n_rows = len(MODEL_ORDER_FIG3)
    n_cols = len(SWEEP_N_STEPS)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=FINAL_FIGSIZE)
    curve_map: dict[tuple[str, int], list[np.ndarray]] = {}
    cell_tasks = [
        (str(out_dir), model_key, n_samples, n_step, boundary_threshold)
        for _, model_key, _ in MODEL_ORDER_FIG3
        for n_step in SWEEP_N_STEPS
    ]
    if workers > 1 and len(cell_tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_fig3_cell_task, task): task for task in cell_tasks}
            for fut in as_completed(futures):
                model_key, n_step, curves = fut.result()
                curve_map[(model_key, n_step)] = curves
    else:
        for task in cell_tasks:
            model_key, n_step, curves = _fig3_cell_task(task)
            curve_map[(model_key, n_step)] = curves

    for ri, (model_label, model_key, color) in enumerate(MODEL_ORDER_FIG3):
        for ci, n_step in enumerate(SWEEP_N_STEPS):
            ax = axes[ri, ci]
            print(f"  [grain_area] {model_key} ns={n_samples} step={n_step}", flush=True)
            curves = curve_map.get((model_key, n_step), [])

            T = T_full
            t = t_axis[:T]
            ax.plot(t, gt_areas[:T], "--", color=GT_COLOR, linewidth=1.8, label="Phase Field", zorder=3)

            if curves:
                min_len = min(T_full, *(len(curve) for curve in curves))
                stacked = np.stack([curve[:min_len] for curve in curves], axis=0)
                lo = stacked.min(axis=0)
                hi = stacked.max(axis=0)
                if len(curves) > 1:
                    ax.fill_between(t[:min_len], lo, hi, color=color, alpha=0.18, linewidth=0)
                for si, curve in enumerate(stacked):
                    ax.plot(
                        t[:min_len],
                        curve,
                        color=color,
                        linewidth=1.0,
                        alpha=0.85,
                        label=model_label if si == 0 else None,
                    )

            ax.set_xlim(t[0], t[-1])
            ax.set_ylim(bottom=y_lo, top=y_hi)
            style_final_axis(ax, show_grid=True)

            if ri == 0:
                ax.set_title(delta_t_label(n_step), fontsize=FIG_FONT_SIZE)
            if ci == 0:
                ax.set_ylabel(model_label, fontsize=FIG_FONT_SIZE)
            if ri == n_rows - 1:
                ax.set_xlabel(FIG_XLABEL, fontsize=FIG_FONT_SIZE)
            if ri == 0 and ci == 0:
                ax.legend(loc="upper left", **FIG_LEGEND_KWARGS)

    fig.subplots_adjust(left=0.10, right=0.985, bottom=0.08, top=0.93, wspace=0.12, hspace=0.18)
    save_final_figure(fig, out_path)
    plt.close(fig)
    print(f"[plot] Fig3 saved: {out_path}")


def main() -> None:
    global SWEEP_N_STEPS
    args = parse_args()
    if args.n_steps is not None:
        SWEEP_N_STEPS = args.n_steps
    workers = max(1, int(args.workers))
    args.out_dir = resolve_out_dir(args.out_dir, args.boundary_threshold)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if "3" in args.figs:
        for ns in SWEEP_N_SAMPLES:
            print(f"[plot] fig=3 grain_area_vs_time n_samples={ns}")
            plot_fig3(args.out_dir, ns, args.boundary_threshold, workers)
    plot_tasks: list[tuple[str, tuple]] = []
    for feature_name in args.features:
        for n_samples in SWEEP_N_SAMPLES:
            if "2" in args.figs:
                print(f"[plot] feature={feature_name} fig=2 n_samples={n_samples}")
                plot_tasks.append(("fig2", (feature_name, n_samples, str(args.out_dir), args.boundary_threshold)))
            for n_step in SWEEP_N_STEPS:
                if "1" in args.figs:
                    print(f"[plot] feature={feature_name} fig=1 n_samples={n_samples} n_step={n_step}")
                    plot_tasks.append(("fig1", (feature_name, n_samples, n_step, str(args.out_dir), args.boundary_threshold)))
    if plot_tasks:
        for kind, task in plot_tasks:
            if kind == "fig2":
                _plot_fig2_task(task)
            else:
                _plot_fig1_task(task)
    print(f"Saved figures to {args.out_dir}")


if __name__ == "__main__":
    main()
