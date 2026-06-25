from __future__ import annotations

import argparse
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
import numpy as np
from scipy import ndimage as ndi
from scipy.stats import wasserstein_distance

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from baseline.qa_common import FEATURE_SPECS, boundary_mask_from_ids, ids_to_feature_channel
from plot_style import (
    DPI,
    FIGSIZE,
    FONT_SIZE,
    LABEL_COUNT,
    LABEL_MEAN_GRAIN_AREA,
    LABEL_TIME,
    apply_matplotlib_style,
)


BASELINE_ROOT = Path("./data/result/baseline_single_feature")
QPIGEON_ANALYSIS_ROOT = Path("./data/result/experiment_1_analysis")
DEFAULT_OUT_DIR = Path("./data/result/final_feature_figs/Otsu")
CACHE_DIRNAME = "_feature_cache"
FINAL_FIG_DPI = DPI
FINAL_FIGSIZE = FIGSIZE
FIG_FONT_SIZE = FONT_SIZE
FIG_TICK_FONT_SIZE = FONT_SIZE
FIG_LEGEND_FONT_SIZE = FONT_SIZE
FIG_XLABEL = LABEL_TIME
FIG_YLABEL_AREA = LABEL_MEAN_GRAIN_AREA
FIG_HIST_XLABEL = "Grain Area (pixels)"
FIG_HIST_YLABEL = LABEL_COUNT
FIG_TICK_PAD = 1
FIG_LEGEND_KWARGS = {
    "fontsize": FIG_LEGEND_FONT_SIZE,
    "frameon": False,
}

apply_matplotlib_style(plt)


def style_final_axis(ax: plt.Axes, *, show_grid: bool = False) -> None:
    ax.tick_params(axis="both", labelsize=FIG_TICK_FONT_SIZE, pad=FIG_TICK_PAD)
    if show_grid:
        ax.grid(True, linestyle="--", alpha=0.3)
    else:
        ax.grid(False)


def save_final_figure(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=FINAL_FIG_DPI, facecolor="white", pad_inches=0.02)

# Fig3 constants
DT_PER_STEP = 0.6
INTERVALS_LABEL = {1: "0.6 s", 5: "3.0 s", 10: "6.0 s", 15: "9.0 s", 20: "12.0 s"}
CACHE_VERSION_FIG3 = "v4_exp1_multiseed_qpigeon_connected_components_otsu"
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
FIG4_N_STEPS = [1, 5, 10, 20]
DISPLAY_STEPS_FIG1 = [0, 25, 50, 75, 100]
QPIGEON_SEED = 10
FIG3_SEED_LIST = [10, 20, 30, 40, 50]
FIG3_XLABEL = "Time(s)"
FIG3_XLIM = (0.0, 60.0)
FIG3_XTICKS = [0, 20, 40, 60]


def time_label(step: int) -> str:
    return f"{step * DT_PER_STEP:.1f} s"


def delta_t_label(step: int) -> str:
    return rf"$\Delta t$ = {time_label(step)}"


def n_sets_label(n_samples: int) -> str:
    return rf"$N_{{\mathrm{{sets}}}}$ = {n_samples}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create final comparison figures using Otsu thresholds for soft boundary baselines.")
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
        help="Fallback threshold for already-binary boundary maps; soft baselines use Otsu.",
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
        choices=["1", "2", "3", "4", "5"],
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
        default=min(8, max(1, os.cpu_count() or 1)),
        help="CPU worker processes used for independent plotting and curve-computation tasks.",
    )
    return parser.parse_args()


def resolve_out_dir(out_dir: Path, boundary_threshold: float) -> Path:
    return out_dir


def otsu_threshold(values: np.ndarray, bins: int = 256) -> float:
    values = np.asarray(values, dtype=np.float32)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.5
    values = np.clip(values, 0.0, 1.0)
    vmin = float(values.min())
    vmax = float(values.max())
    if np.isclose(vmin, vmax):
        return vmin

    hist, edges = np.histogram(values, bins=bins, range=(0.0, 1.0))
    hist = hist.astype(np.float64)
    centers = (edges[:-1] + edges[1:]) * 0.5
    total = hist.sum()
    if total <= 0:
        return 0.5

    weight0 = np.cumsum(hist)
    weight1 = total - weight0
    sum0 = np.cumsum(hist * centers)
    sum1 = sum0[-1] - sum0
    valid = (weight0 > 0) & (weight1 > 0)
    if not np.any(valid):
        return 0.5

    mean0 = np.zeros_like(sum0)
    mean1 = np.zeros_like(sum1)
    mean0[valid] = sum0[valid] / weight0[valid]
    mean1[valid] = sum1[valid] / weight1[valid]
    between = np.zeros_like(sum0)
    between[valid] = weight0[valid] * weight1[valid] * (mean0[valid] - mean1[valid]) ** 2
    return float(centers[int(np.argmax(between))])


def boundary_values_for_threshold(seq: np.ndarray) -> np.ndarray:
    seq = np.asarray(seq, dtype=np.float32)
    if seq.ndim == 4:
        return seq[:, 0]
    if seq.ndim == 3:
        return seq
    raise ValueError(f"Unexpected boundary prediction shape {seq.shape}")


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
        if feature_name == "boundary":
            frames.append(boundary_mask_from_ids(frame).astype(np.float32))
        else:
            frames.append(ids_to_feature_channel(frame, feature_name)[0])
    return np.stack(frames, axis=0).astype(np.float32)


def load_or_compute_feature_cache(cache_path: Path, ids_seq: np.ndarray, feature_name: str) -> np.ndarray:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        return np.load(cache_path)
    feat = feature_from_ids_sequence(ids_seq, feature_name)
    np.save(cache_path, feat)
    return feat


def id_feature_cache_name(kind: str, feature_name: str) -> str:
    if feature_name == "boundary":
        return f"{kind}_{feature_name}_4conn.npy"
    return f"{kind}_{feature_name}.npy"


def load_or_compute_array_cache(cache_path: Path, compute_fn) -> np.ndarray:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        try:
            return np.load(cache_path)
        except (OSError, ValueError):
            pass
    arr = np.asarray(compute_fn(), dtype=np.float32)
    tmp_path = cache_path.with_name(f"{cache_path.stem}.{os.getpid()}.tmp.npy")
    np.save(tmp_path, arr)
    os.replace(tmp_path, cache_path)
    return arr


def load_or_compute_scalar_cache(cache_path: Path, compute_fn) -> float:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        try:
            return float(np.load(cache_path)[()])
        except (OSError, ValueError):
            pass
    value = float(compute_fn())
    tmp_path = cache_path.with_name(f"{cache_path.stem}.{os.getpid()}.tmp.npy")
    np.save(tmp_path, np.asarray(value, dtype=np.float32))
    os.replace(tmp_path, cache_path)
    return value


def _paired_sequence_index(raw_seq: np.ndarray, full_seq: np.ndarray, frame_idx: int) -> int:
    if len(raw_seq) == len(full_seq):
        return min(frame_idx, len(raw_seq) - 1)
    if len(raw_seq) + 1 == len(full_seq):
        return max(0, min(frame_idx - 1, len(raw_seq) - 1))
    return min(frame_idx, len(raw_seq) - 1)


def _paired_index_from_lengths(raw_len: int, full_len: int, frame_idx: int) -> int:
    if raw_len == full_len:
        return min(frame_idx, raw_len - 1)
    if raw_len + 1 == full_len:
        return max(0, min(frame_idx - 1, raw_len - 1))
    return min(frame_idx, raw_len - 1)


def _grain_area_distribution_from_ids_map(ids2d: np.ndarray) -> np.ndarray:
    _, counts = np.unique(ids2d, return_counts=True)
    return counts.astype(np.float32)


def _grain_area_distribution_from_boundary_map(bmap: np.ndarray, threshold: float) -> np.ndarray:
    boundary = np.asarray(bmap, dtype=np.float32) >= float(threshold)
    if boundary.ndim != 2:
        raise ValueError(f"Expected a 2D boundary map, got shape {boundary.shape}")

    interior = ~boundary
    structure = np.array(
        [
            [0, 1, 0],
            [1, 1, 1],
            [0, 1, 0],
        ],
        dtype=np.uint8,
    )
    labels, n_grains = ndi.label(interior, structure=structure)
    if n_grains <= 0:
        return np.array([float(boundary.size)], dtype=np.float32)
    counts = np.bincount(labels.ravel())[1:]
    counts = counts[counts > 0]
    if counts.size == 0:
        return np.array([float(boundary.size)], dtype=np.float32)
    return counts.astype(np.float32)


def load_global_final_gt_area_dist() -> np.ndarray | None:
    gt_path = QPIGEON_ANALYSIS_ROOT / "gt" / "gt_frames.npy"
    if not gt_path.exists():
        return None
    cache_path = DEFAULT_OUT_DIR / CACHE_DIRNAME / "area_dist" / "global_gt_final_area_dist.npy"
    return load_or_compute_array_cache(
        cache_path,
        lambda: _grain_area_distribution_from_ids_map(np.load(gt_path)[-1]),
    )


def find_qpigeon_analysis_run(n_samples: int, n_step: int, seed: int) -> tuple[Path, Path] | None:
    rel = f"ns{n_samples}_nstep{n_step}_seed{seed}"
    run_dir = QPIGEON_ANALYSIS_ROOT / rel
    pred_path = run_dir / "pred_frames.npy"
    gt_path = QPIGEON_ANALYSIS_ROOT / "gt" / "gt_frames.npy"
    if pred_path.exists() and gt_path.exists():
        return run_dir, gt_path
    return None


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


@lru_cache(maxsize=None)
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


@lru_cache(maxsize=None)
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
    found = find_qpigeon_analysis_run(n_samples, n_step, QPIGEON_SEED)
    if found is None:
        return None
    run_dir, gt_path = found
    pred_path = run_dir / "pred_frames.npy"
    pred_ids = np.load(pred_path)
    gt_ids = np.load(gt_path)
    cache_root = DEFAULT_OUT_DIR / CACHE_DIRNAME / "qpigeon" / f"ns{n_samples}_step{n_step}_seed{QPIGEON_SEED}"
    pred_feat = load_or_compute_feature_cache(cache_root / id_feature_cache_name("pred", feature_name), pred_ids, feature_name)
    gt_feat = load_or_compute_feature_cache(cache_root / id_feature_cache_name("gt", feature_name), gt_ids, feature_name)
    pred_full, gt_full = normalize_prediction_sequence(
        pred_feat,
        gt_feat,
        pred_is_ids=False,
        gt_is_ids=False,
        feature_name=feature_name,
    )
    final_idx = min(len(pred_full) - 1, len(gt_full) - 1)
    pred_raw_idx = _paired_sequence_index(pred_ids, pred_full, final_idx)
    area_cache_root = DEFAULT_OUT_DIR / CACHE_DIRNAME / "area_dist" / "qpigeon" / f"ns{n_samples}_step{n_step}_seed{QPIGEON_SEED}"
    return {
        "label": "Q-PIGEON",
        "pred": pred_full,
        "gt": gt_full,
        "source": run_dir,
        "boundary_threshold": 0.5,
        "pred_ids": _full_id_sequence(pred_ids, gt_ids),
        "gt_ids": gt_ids,
        "pred_area_dist": load_or_compute_array_cache(
            area_cache_root / "pred_final_area_dist.npy",
            lambda: _grain_area_distribution_from_ids_map(pred_ids[pred_raw_idx]),
        ),
        "gt_area_dist": load_or_compute_array_cache(
            area_cache_root / "gt_final_area_dist.npy",
            lambda: _grain_area_distribution_from_ids_map(gt_ids[min(final_idx, len(gt_ids) - 1)]),
        ),
    }


def load_primme_feature(feature_name: str, n_samples: int, n_step: int) -> dict | None:
    run_dir = find_primme_run(n_samples, n_step)
    if run_dir is None:
        return None
    pred_ids = np.load(run_dir / "pred_ids.npy")
    gt_ids = np.load(run_dir / "gt_ids.npy")
    cache_root = DEFAULT_OUT_DIR / CACHE_DIRNAME / "primme" / f"ns{n_samples}_step{n_step}"
    pred_feat = load_or_compute_feature_cache(cache_root / id_feature_cache_name("pred", feature_name), pred_ids, feature_name)
    gt_feat = load_or_compute_feature_cache(cache_root / id_feature_cache_name("gt", feature_name), gt_ids, feature_name)
    pred_full, gt_full = normalize_prediction_sequence(
        pred_feat,
        gt_feat,
        pred_is_ids=False,
        gt_is_ids=False,
        feature_name=feature_name,
    )
    final_idx = min(len(pred_full) - 1, len(gt_full) - 1)
    pred_raw_idx = _paired_sequence_index(pred_ids, pred_full, final_idx)
    area_cache_root = DEFAULT_OUT_DIR / CACHE_DIRNAME / "area_dist" / "primme" / f"ns{n_samples}_step{n_step}"
    return {
        "label": "PRIMME",
        "pred": pred_full,
        "gt": gt_full,
        "source": run_dir,
        "boundary_threshold": 0.5,
        "pred_ids": _full_id_sequence(pred_ids, gt_ids),
        "gt_ids": gt_ids,
        "pred_area_dist": load_or_compute_array_cache(
            area_cache_root / "pred_final_area_dist.npy",
            lambda: _grain_area_distribution_from_ids_map(pred_ids[pred_raw_idx]),
        ),
        "gt_area_dist": load_or_compute_array_cache(
            area_cache_root / "gt_final_area_dist.npy",
            lambda: _grain_area_distribution_from_ids_map(gt_ids[min(final_idx, len(gt_ids) - 1)]),
        ),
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
    threshold = otsu_threshold(boundary_values_for_threshold(pred_feature)) if feature_name == "boundary" else 0.5
    pred_area_dist = None
    gt_area_dist = None
    gt_ids_path = run_dir / "gt_ids.npy"
    if feature_name == "boundary" and gt_ids_path.exists():
        gt_ids = np.load(gt_ids_path)
        final_idx = min(len(pred_full) - 1, len(gt_full) - 1)
        pred_raw_idx = _paired_sequence_index(pred_feature, pred_full, final_idx)
        pred_map = pred_feature[pred_raw_idx, 0] if pred_feature.ndim == 4 else pred_feature[pred_raw_idx]
        area_cache_root = (
            DEFAULT_OUT_DIR
            / CACHE_DIRNAME
            / "area_dist"
            / model_key
            / f"ns{n_samples}_step{n_step}"
        )
        pred_area_dist = load_or_compute_array_cache(
            area_cache_root / "pred_final_area_dist.npy",
            lambda: _grain_area_distribution_from_boundary_map(pred_map, threshold),
        )
        gt_area_dist = load_or_compute_array_cache(
            area_cache_root / "gt_final_area_dist.npy",
            lambda: _grain_area_distribution_from_ids_map(gt_ids[min(final_idx, len(gt_ids) - 1)]),
        )
    return {
        "label": model_label,
        "pred": pred_full,
        "gt": gt_full,
        "source": run_dir,
        "boundary_threshold": threshold,
        "pred_area_dist": pred_area_dist,
        "gt_area_dist": gt_area_dist,
    }


def load_model_feature(model_label: str, model_key: str, feature_name: str, n_samples: int, n_step: int) -> dict | None:
    if model_key == "qpigeon":
        return load_qpigeon_feature(feature_name, n_samples, n_step)
    if model_key == "primme":
        return load_primme_feature(feature_name, n_samples, n_step)
    return load_single_feature_model(model_label, model_key, feature_name, n_samples, n_step)


def _threshold_cache_path(model_key: str, n_samples: int, n_step: int) -> Path:
    return DEFAULT_OUT_DIR / CACHE_DIRNAME / "otsu_threshold" / model_key / f"ns{n_samples}_step{n_step}.npy"


def _area_dist_cache_root(model_key: str, n_samples: int, n_step: int) -> Path:
    if model_key == "qpigeon":
        return DEFAULT_OUT_DIR / CACHE_DIRNAME / "area_dist" / "qpigeon" / f"ns{n_samples}_step{n_step}_seed{QPIGEON_SEED}"
    return DEFAULT_OUT_DIR / CACHE_DIRNAME / "area_dist" / model_key / f"ns{n_samples}_step{n_step}"


def _load_cached_area_pair(model_key: str, n_samples: int, n_step: int) -> tuple[np.ndarray | None, np.ndarray | None]:
    root = _area_dist_cache_root(model_key, n_samples, n_step)
    pred_path = root / "pred_final_area_dist.npy"
    gt_path = root / "gt_final_area_dist.npy"
    pred = np.load(pred_path) if pred_path.exists() else None
    gt = np.load(gt_path) if gt_path.exists() else None
    return pred, gt


def _boundary_from_ids_frame(ids2d: np.ndarray) -> np.ndarray:
    return boundary_mask_from_ids(np.asarray(ids2d)).astype(np.float32)


def _load_gt_boundary_frames(frame_ids: list[int]) -> dict[int, np.ndarray] | None:
    gt_path = QPIGEON_ANALYSIS_ROOT / "gt" / "gt_frames.npy"
    if not gt_path.exists():
        return None
    gt_ids = np.load(gt_path, mmap_mode="r")
    max_idx = gt_ids.shape[0] - 1
    return {idx: _boundary_from_ids_frame(gt_ids[min(idx, max_idx)]) for idx in frame_ids}


def _load_qpigeon_boundary_frames(n_samples: int, n_step: int, frame_ids: list[int]) -> dict[int, np.ndarray] | None:
    found = find_qpigeon_analysis_run(n_samples, n_step, QPIGEON_SEED)
    if found is None:
        return None
    run_dir, gt_path = found
    pred_ids = np.load(run_dir / "pred_frames.npy", mmap_mode="r")
    gt_ids = np.load(gt_path, mmap_mode="r") if 0 in frame_ids else None
    full_len = pred_ids.shape[0] + 1 if gt_ids is None else (
        pred_ids.shape[0] + 1 if pred_ids.shape[0] + 1 == gt_ids.shape[0] else pred_ids.shape[0]
    )
    frames: dict[int, np.ndarray] = {}
    for idx in frame_ids:
        if idx == 0:
            if gt_ids is None:
                gt_ids = np.load(gt_path, mmap_mode="r")
            frames[idx] = _boundary_from_ids_frame(gt_ids[0])
        else:
            raw_idx = _paired_index_from_lengths(pred_ids.shape[0], full_len, idx)
            frames[idx] = _boundary_from_ids_frame(pred_ids[raw_idx])
    return frames


def _load_primme_boundary_frames(n_samples: int, n_step: int, frame_ids: list[int]) -> dict[int, np.ndarray] | None:
    run_dir = find_primme_run(n_samples, n_step)
    if run_dir is None:
        return None
    pred_ids = np.load(run_dir / "pred_ids.npy", mmap_mode="r")
    gt_path = run_dir / "gt_ids.npy"
    gt_ids = np.load(gt_path, mmap_mode="r") if 0 in frame_ids else None
    full_len = pred_ids.shape[0] + 1 if gt_ids is None else (
        pred_ids.shape[0] + 1 if pred_ids.shape[0] + 1 == gt_ids.shape[0] else pred_ids.shape[0]
    )
    frames: dict[int, np.ndarray] = {}
    for idx in frame_ids:
        if idx == 0:
            if gt_ids is None:
                gt_ids = np.load(gt_path, mmap_mode="r")
            frames[idx] = _boundary_from_ids_frame(gt_ids[0])
        else:
            raw_idx = _paired_index_from_lengths(pred_ids.shape[0], full_len, idx)
            frames[idx] = _boundary_from_ids_frame(pred_ids[raw_idx].round().astype(np.int64))
    return frames


def _load_qpigeon_id_frames(n_samples: int, n_step: int, frame_ids: list[int]) -> dict[int, np.ndarray] | None:
    found = find_qpigeon_analysis_run(n_samples, n_step, QPIGEON_SEED)
    if found is None:
        return None
    run_dir, gt_path = found
    pred_ids = np.load(run_dir / "pred_frames.npy", mmap_mode="r")
    gt_ids = np.load(gt_path, mmap_mode="r") if 0 in frame_ids else None
    full_len = pred_ids.shape[0] + 1 if gt_ids is None else (
        pred_ids.shape[0] + 1 if pred_ids.shape[0] + 1 == gt_ids.shape[0] else pred_ids.shape[0]
    )
    frames: dict[int, np.ndarray] = {}
    for idx in frame_ids:
        if idx == 0:
            if gt_ids is None:
                gt_ids = np.load(gt_path, mmap_mode="r")
            frames[idx] = np.asarray(gt_ids[0])
        else:
            raw_idx = _paired_index_from_lengths(pred_ids.shape[0], full_len, idx)
            frames[idx] = np.asarray(pred_ids[raw_idx])
    return frames


def _load_primme_id_frames(n_samples: int, n_step: int, frame_ids: list[int]) -> dict[int, np.ndarray] | None:
    run_dir = find_primme_run(n_samples, n_step)
    if run_dir is None:
        return None
    pred_ids = np.load(run_dir / "pred_ids.npy", mmap_mode="r")
    gt_path = run_dir / "gt_ids.npy"
    gt_ids = np.load(gt_path, mmap_mode="r") if 0 in frame_ids else None
    full_len = pred_ids.shape[0] + 1 if gt_ids is None else (
        pred_ids.shape[0] + 1 if pred_ids.shape[0] + 1 == gt_ids.shape[0] else pred_ids.shape[0]
    )
    frames: dict[int, np.ndarray] = {}
    for idx in frame_ids:
        if idx == 0:
            if gt_ids is None:
                gt_ids = np.load(gt_path, mmap_mode="r")
            frames[idx] = np.asarray(gt_ids[0])
        else:
            raw_idx = _paired_index_from_lengths(pred_ids.shape[0], full_len, idx)
            frames[idx] = np.asarray(pred_ids[raw_idx].round().astype(np.int64))
    return frames


def _load_single_boundary_threshold(run_dir: Path, model_key: str, n_samples: int, n_step: int) -> float:
    pred_path = run_dir / "pred_feature.npy"
    return load_or_compute_scalar_cache(
        _threshold_cache_path(model_key, n_samples, n_step),
        lambda: otsu_threshold(boundary_values_for_threshold(np.load(pred_path, mmap_mode="r"))),
    )


def _load_single_boundary_frames(
    model_key: str,
    feature_name: str,
    n_samples: int,
    n_step: int,
    frame_ids: list[int],
) -> tuple[dict[int, np.ndarray], float] | None:
    run_dir = find_single_feature_run(model_key, feature_name, n_samples, n_step)
    if run_dir is None:
        return None
    pred = np.load(run_dir / "pred_feature.npy", mmap_mode="r")
    gt_path = run_dir / "gt_feature.npy"
    gt = np.load(gt_path, mmap_mode="r") if 0 in frame_ids else None
    full_len = pred.shape[0] + 1 if gt is None else (
        pred.shape[0] + 1 if pred.shape[0] + 1 == gt.shape[0] else pred.shape[0]
    )
    threshold = _load_single_boundary_threshold(run_dir, model_key, n_samples, n_step)
    frames: dict[int, np.ndarray] = {}
    for idx in frame_ids:
        if idx == 0:
            if gt is None:
                gt = np.load(gt_path, mmap_mode="r")
            raw_gt = min(0, gt.shape[0] - 1)
            frame = gt[raw_gt, 0] if gt.ndim == 4 else gt[raw_gt]
        else:
            raw_idx = _paired_index_from_lengths(pred.shape[0], full_len, idx)
            frame = pred[raw_idx, 0] if pred.ndim == 4 else pred[raw_idx]
        frames[idx] = prepare_display(frame, "boundary", threshold)
    return frames, threshold


def _ensure_single_boundary_area_pair(
    model_key: str,
    feature_name: str,
    n_samples: int,
    n_step: int,
    threshold: float,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    pred_cached, gt_cached = _load_cached_area_pair(model_key, n_samples, n_step)
    if pred_cached is not None and gt_cached is not None:
        return pred_cached, gt_cached

    run_dir = find_single_feature_run(model_key, feature_name, n_samples, n_step)
    if run_dir is None:
        return pred_cached, gt_cached
    pred = np.load(run_dir / "pred_feature.npy", mmap_mode="r")
    gt_ids_path = run_dir / "gt_ids.npy"
    if not gt_ids_path.exists():
        return pred_cached, gt_cached
    gt_ids = np.load(gt_ids_path, mmap_mode="r")
    final_idx = pred.shape[0] - 1
    pred_map = pred[final_idx, 0] if pred.ndim == 4 else pred[final_idx]
    root = _area_dist_cache_root(model_key, n_samples, n_step)
    pred_area = load_or_compute_array_cache(
        root / "pred_final_area_dist.npy",
        lambda: _grain_area_distribution_from_boundary_map(pred_map, threshold),
    )
    gt_area = load_or_compute_array_cache(
        root / "gt_final_area_dist.npy",
        lambda: _grain_area_distribution_from_ids_map(gt_ids[min(gt_ids.shape[0] - 1, final_idx + 1)]),
    )
    return pred_area, gt_area


def prepare_display(frame: np.ndarray, feature_name: str, boundary_threshold: float) -> np.ndarray:
    frame = np.asarray(frame, dtype=np.float32)
    if feature_name == "boundary":
        return (frame >= boundary_threshold).astype(np.float32)
    return np.clip(frame, 0.0, 1.0)


def prepare_id_boundary_display(frame: np.ndarray) -> np.ndarray:
    return (np.asarray(frame, dtype=np.float32) >= 0.5).astype(np.float32)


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


def add_area_histogram(
    ax: plt.Axes,
    pred_areas: np.ndarray | None,
    gt_areas: np.ndarray | None,
    *,
    bins: np.ndarray,
    xscale: str,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    metrics: tuple[str, str] | None = None,
    title: str | None = None,
    show_legend: bool = False,
    show_xlabel: bool = False,
) -> None:
    if gt_areas is None or len(gt_areas) == 0:
        add_missing_panel(ax, "Area\nMissing")
        return

    gt_areas = np.asarray(gt_areas, dtype=np.float32)
    pred_areas = None if pred_areas is None else np.asarray(pred_areas, dtype=np.float32)
    combined = gt_areas if pred_areas is None else np.concatenate([gt_areas, pred_areas])
    combined = combined[np.isfinite(combined) & (combined > 0)]
    if combined.size == 0:
        add_missing_panel(ax, "Area\nMissing")
        return

    ax.set_xscale(xscale)
    ax.hist(gt_areas, bins=bins, color="#111111", alpha=0.34, label="GT")
    if pred_areas is not None and len(pred_areas) > 0:
        ax.hist(pred_areas, bins=bins, color="#4c94d4", alpha=0.52, label="Pred")
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_box_aspect(1)
    style_final_axis(ax)
    if not show_xlabel:
        ax.tick_params(axis="x", labelbottom=False, bottom=False)
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    ax.set_ylabel(FIG_HIST_YLABEL, fontsize=FIG_FONT_SIZE)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=3, integer=True))
    ax.grid(False)
    if metrics is not None:
        metric_style = {
            "transform": ax.transAxes,
            "va": "top",
            "fontsize": FIG_FONT_SIZE,
            "color": "#222222",
            "clip_on": True,
            "bbox": {
                "boxstyle": "round,pad=0.08",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.62,
            },
        }
        ax.text(0.06, 0.975, f"{metrics[0]}\n{metrics[1]}", ha="left", linespacing=1.05, **metric_style)
    if title is not None:
        ax.set_title(title, fontsize=FIG_FONT_SIZE)
    if show_xlabel:
        ax.set_xlabel(FIG_HIST_XLABEL, fontsize=FIG_FONT_SIZE)
    if show_legend:
        handles = [
            mpatches.Patch(color="#111111", alpha=0.34, label="GT"),
            mpatches.Patch(color="#4c94d4", alpha=0.52, label="Pred"),
        ]
        ax.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(0.05, 0.95),
            ncol=2,
            handlelength=0.9,
            handletextpad=0.25,
            columnspacing=0.45,
            borderaxespad=0.0,
            **FIG_LEGEND_KWARGS,
        )


def make_shared_area_bins(area_pairs: list[tuple[np.ndarray | None, np.ndarray | None]]) -> tuple[np.ndarray, str, tuple[float, float]]:
    arrays = []
    for pred_areas, gt_areas in area_pairs:
        for arr in (pred_areas, gt_areas):
            if arr is None:
                continue
            arr = np.asarray(arr, dtype=np.float32)
            arr = arr[np.isfinite(arr) & (arr > 0)]
            if arr.size:
                arrays.append(arr)
    if not arrays:
        return np.linspace(0.0, 1.0, 8), "linear", (0.0, 1.0)

    combined = np.concatenate(arrays)
    lo = float(combined.min())
    hi = float(combined.max())
    if np.isclose(lo, hi):
        bins = np.linspace(max(0.0, lo - 0.5), hi + 0.5, 8)
        return bins, "linear", (float(bins[0]), float(bins[-1]))
    if lo > 0 and hi / lo > 20:
        bins = np.geomspace(lo, hi, 18)
        return bins, "log", (float(bins[0]), float(bins[-1]))
    bins = np.linspace(lo, hi, 18)
    return bins, "linear", (float(bins[0]), float(bins[-1]))


def shared_histogram_ylim(area_pairs: list[tuple[np.ndarray | None, np.ndarray | None]], bins: np.ndarray) -> tuple[float, float]:
    ymax = 0
    for pred_areas, gt_areas in area_pairs:
        for arr in (pred_areas, gt_areas):
            if arr is None or len(arr) == 0:
                continue
            counts, _ = np.histogram(np.asarray(arr, dtype=np.float32), bins=bins)
            if counts.size:
                ymax = max(ymax, int(counts.max()))
    return (0.0, max(1.0, ymax * 1.12))


def _compact_metric_value(value: float) -> str:
    value = float(value)
    if abs(value) >= 10000:
        mantissa, exponent = f"{value:.1e}".split("e")
        return f"{mantissa}e{int(exponent)}"
    if abs(value) >= 1000:
        return f"{value:.0f}"
    return f"{value:.1f}"


def area_distribution_metrics(pred_areas: np.ndarray | None, gt_areas: np.ndarray | None) -> tuple[str, str] | None:
    if pred_areas is None or gt_areas is None or len(pred_areas) == 0 or len(gt_areas) == 0:
        return None
    pred = np.asarray(pred_areas, dtype=np.float64)
    gt = np.asarray(gt_areas, dtype=np.float64)
    pred = pred[np.isfinite(pred) & (pred > 0)]
    gt = gt[np.isfinite(gt) & (gt > 0)]
    if pred.size == 0 or gt.size == 0:
        return None
    w1 = float(wasserstein_distance(pred, gt))
    delta_n = 100.0 * (float(pred.size) - float(gt.size)) / max(float(gt.size), 1.0)
    return f"W1 {_compact_metric_value(w1)}", f"ΔN {delta_n:+.0f}%"


def add_panel_metrics(ax: plt.Axes, metrics: tuple[str, str] | None, *, opaque: bool = False) -> None:
    if metrics is None:
        return
    bbox_alpha = 0.98 if opaque else 0.62
    ax.text(
        0.98,
        0.98,
        f"{metrics[0]}\n{metrics[1]}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=FIG_FONT_SIZE,
        linespacing=1.05,
        color="#222222",
        clip_on=True,
        bbox={
            "boxstyle": "round,pad=0.10",
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": bbox_alpha,
        },
    )


def _load_boundary_row_payload(
    label: str,
    model_key: str,
    feature_name: str,
    n_samples: int,
    n_step: int,
    frame_ids: list[int],
    global_gt_area_dist: np.ndarray | None,
) -> dict:
    if model_key == "gt":
        frames = _load_gt_boundary_frames(frame_ids)
        if frames is None:
            return {"label": label, "missing": "GT\nMissing", "area_missing": "Area\nMissing"}
        return {
            "label": label,
            "model_key": model_key,
            "frames": frames,
            "pred_area_dist": None,
            "gt_area_dist": global_gt_area_dist,
            "metrics": None,
        }

    if model_key == "qpigeon":
        frames = _load_qpigeon_boundary_frames(n_samples, n_step, frame_ids)
        pred_area_dist, gt_area_dist = _load_cached_area_pair(model_key, n_samples, n_step)
    elif model_key == "primme":
        frames = _load_primme_boundary_frames(n_samples, n_step, frame_ids)
        pred_area_dist, gt_area_dist = _load_cached_area_pair(model_key, n_samples, n_step)
    else:
        loaded = _load_single_boundary_frames(model_key, feature_name, n_samples, n_step, frame_ids)
        if loaded is None:
            return {"label": label, "missing": "Missing", "area_missing": "Area\nMissing"}
        frames, threshold = loaded
        pred_area_dist, gt_area_dist = _ensure_single_boundary_area_pair(
            model_key,
            feature_name,
            n_samples,
            n_step,
            threshold,
        )

    if frames is None:
        return {"label": label, "missing": "Missing", "area_missing": "Area\nMissing"}
    if global_gt_area_dist is not None:
        gt_area_dist = global_gt_area_dist
    return {
        "label": label,
        "model_key": model_key,
        "frames": frames,
        "pred_area_dist": pred_area_dist,
        "gt_area_dist": gt_area_dist,
        "metrics": area_distribution_metrics(pred_area_dist, gt_area_dist),
    }


def plot_fig1_boundary_fast(feature_name: str, n_samples: int, n_step: int, out_dir: Path) -> None:
    rows = [("Ground Truth", "gt")] + MODEL_ORDER
    image_cols = len(DISPLAY_STEPS_FIG1)
    cols = image_cols + 1
    fig, axes = plt.subplots(
        len(rows),
        cols,
        figsize=FINAL_FIGSIZE,
        gridspec_kw={"width_ratios": [1.0] * cols},
    )
    frame_ids = list(DISPLAY_STEPS_FIG1)
    global_gt_area_dist = load_global_final_gt_area_dist()
    row_payloads = [
        _load_boundary_row_payload(label, model_key, feature_name, n_samples, n_step, frame_ids, global_gt_area_dist)
        for label, model_key in rows
    ]
    area_pairs = [(payload.get("pred_area_dist"), payload.get("gt_area_dist")) for payload in row_payloads]
    bins, xscale, xlim = make_shared_area_bins(area_pairs)
    ylim = shared_histogram_ylim(area_pairs, bins)

    for ri, payload in enumerate(row_payloads):
        label = str(payload["label"])
        if "missing" in payload:
            for ci in range(image_cols):
                add_missing_panel(axes[ri, ci], str(payload["missing"]))
            add_missing_panel(axes[ri, image_cols], str(payload["area_missing"]))
            axes[ri, 0].set_ylabel(label, rotation=90, fontsize=FIG_FONT_SIZE)
            continue
        frames = payload["frames"]
        available = sorted(frames)
        for ci, frame_idx in enumerate(frame_ids):
            draw_idx = frame_idx if frame_idx in frames else available[-1]
            axes[ri, ci].imshow(frames[draw_idx], cmap="gray_r", vmin=0.0, vmax=1.0, interpolation="nearest")
            axes[ri, ci].set_xticks([])
            axes[ri, ci].set_yticks([])
            if ri == 0:
                axes[ri, ci].set_title(f"Time = {time_label(frame_idx)}", fontsize=FIG_FONT_SIZE)
            if ci == 0:
                axes[ri, ci].set_ylabel(label, fontsize=FIG_FONT_SIZE)
        pred_area_dist = payload.get("pred_area_dist")
        gt_area_dist = payload.get("gt_area_dist")
        add_area_histogram(
            axes[ri, image_cols],
            pred_area_dist,
            gt_area_dist,
            bins=bins,
            xscale=xscale,
            xlim=xlim,
            ylim=ylim,
            metrics=area_distribution_metrics(pred_area_dist, gt_area_dist),
            title="Grain area\nhistogram" if ri == 0 else None,
            show_legend=(ri == 0),
            show_xlabel=(ri == len(row_payloads) - 1),
        )

    fig.subplots_adjust(left=0.105, right=0.895, bottom=0.055, top=0.905, wspace=0.002, hspace=0.045)
    save_final_figure(fig, out_dir / f"Fig1_{feature_name}_ns{n_samples}_step{n_step}.png")
    plt.close(fig)


def plot_fig2_boundary_fast(feature_name: str, n_samples: int, out_dir: Path) -> None:
    rows = [("Ground Truth", "gt")] + MODEL_ORDER
    cols = len(SWEEP_N_STEPS)
    fig, axes = plt.subplots(len(rows), cols, figsize=FINAL_FIGSIZE)
    if cols == 1:
        axes = np.asarray(axes).reshape(len(rows), 1)
    global_gt_area_dist = load_global_final_gt_area_dist()

    for ci, n_step in enumerate(SWEEP_N_STEPS):
        frame_ids = [100]
        for ri, (label, model_key) in enumerate(rows):
            ax = axes[ri, ci]
            payload = _load_boundary_row_payload(
                label,
                model_key,
                feature_name,
                n_samples,
                n_step,
                frame_ids,
                global_gt_area_dist,
            )
            if "missing" in payload:
                add_missing_panel(ax, str(payload["missing"]))
                if ci == 0:
                    ax.set_ylabel(label, fontsize=FIG_FONT_SIZE)
                continue
            frames = payload["frames"]
            draw_idx = 100 if 100 in frames else sorted(frames)[-1]
            ax.imshow(frames[draw_idx], cmap="gray_r", vmin=0.0, vmax=1.0, interpolation="nearest")
            opaque_metrics = (
                feature_name == "boundary"
                and n_samples == 5
                and (
                    (model_key == "unet" and n_step == 15)
                    or (model_key == "convlstm" and n_step in {5, 15, 20})
                )
            )
            add_panel_metrics(ax, payload.get("metrics"), opaque=opaque_metrics)
            ax.set_xticks([])
            ax.set_yticks([])
            if ci == 0:
                ax.set_ylabel(label, fontsize=FIG_FONT_SIZE)
            if ri == 0:
                ax.set_title(delta_t_label(n_step), fontsize=FIG_FONT_SIZE)
    fig.subplots_adjust(left=0.105, right=0.895, bottom=0.055, top=0.93, wspace=0.002, hspace=0.045)
    save_final_figure(fig, out_dir / f"Fig2_{feature_name}_ns{n_samples}.png")
    plt.close(fig)


def plot_fig1(feature_name: str, n_samples: int, n_step: int, out_dir: Path, boundary_threshold: float) -> None:
    if feature_name == "boundary":
        plot_fig1_boundary_fast(feature_name, n_samples, n_step, out_dir)
        return
    rows = [("Ground Truth", "gt")] + MODEL_ORDER
    image_cols = len(DISPLAY_STEPS_FIG1)
    cols = image_cols + 1
    fig, axes = plt.subplots(
        len(rows),
        cols,
        figsize=FINAL_FIGSIZE,
        gridspec_kw={"width_ratios": [1.0] * cols},
    )
    cmap = feature_cmap(feature_name)
    chosen_gt = None
    global_gt_area_dist = load_global_final_gt_area_dist()

    qpigeon_data = load_qpigeon_feature(feature_name, n_samples, n_step)
    if qpigeon_data is not None:
        chosen_gt = qpigeon_data["gt"]
    else:
        primme_data = load_primme_feature(feature_name, n_samples, n_step)
        if primme_data is not None:
            chosen_gt = primme_data["gt"]

    row_payloads = []
    for ri, (label, model_key) in enumerate(rows):
        if model_key == "gt":
            if chosen_gt is None:
                row_payloads.append({"label": label, "missing": "GT\nMissing", "area_missing": "Area\nMissing"})
                continue
            seq_pred = chosen_gt
            seq_gt = chosen_gt
            row_threshold = 0.5
            pred_area_dist = None
            gt_area_dist = global_gt_area_dist
            pred_ids = None
            gt_ids = qpigeon_data.get("gt_ids") if qpigeon_data is not None else None
        else:
            item = load_model_feature(label, model_key, feature_name, n_samples, n_step)
            if item is None:
                row_payloads.append({"label": label, "missing": "Missing", "area_missing": "Area\nMissing"})
                continue
            seq_pred = item["pred"]
            seq_gt = item["gt"]
            row_threshold = float(item.get("boundary_threshold", 0.5))
            pred_area_dist = item.get("pred_area_dist")
            gt_area_dist = global_gt_area_dist if global_gt_area_dist is not None else item.get("gt_area_dist")
            pred_ids = item.get("pred_ids")
            gt_ids = item.get("gt_ids")
            if chosen_gt is None:
                chosen_gt = seq_gt
        row_payloads.append(
            {
                "label": label,
                "model_key": model_key,
                "seq_pred": seq_pred,
                "seq_gt": seq_gt,
                "threshold": row_threshold,
                "pred_area_dist": pred_area_dist,
                "gt_area_dist": gt_area_dist,
                "pred_ids": pred_ids,
                "gt_ids": gt_ids,
            }
        )

    area_pairs = [(payload.get("pred_area_dist"), payload.get("gt_area_dist")) for payload in row_payloads]
    bins, xscale, xlim = make_shared_area_bins(area_pairs)
    ylim = shared_histogram_ylim(area_pairs, bins)

    for ri, payload in enumerate(row_payloads):
        label = str(payload["label"])
        if "missing" in payload:
            for ci in range(image_cols):
                add_missing_panel(axes[ri, ci], str(payload["missing"]))
            add_missing_panel(axes[ri, image_cols], str(payload["area_missing"]))
            axes[ri, 0].set_ylabel(label, rotation=90, fontsize=FIG_FONT_SIZE)
            continue

        seq_pred = payload["seq_pred"]
        seq_gt = payload["seq_gt"]
        model_key = payload["model_key"]
        row_threshold = float(payload["threshold"])
        max_idx = min(len(seq_pred) - 1, len(seq_gt) - 1)
        frame_ids = [min(idx, max_idx) for idx in DISPLAY_STEPS_FIG1]
        for ci, frame_idx in enumerate(frame_ids):
            frame = seq_gt[0] if frame_idx == 0 else (seq_gt[frame_idx] if model_key == "gt" else seq_pred[frame_idx])
            display_threshold = 0.5 if frame_idx == 0 else row_threshold
            if feature_name == "boundary" and model_key in {"gt", "qpigeon", "primme"}:
                disp = prepare_id_boundary_display(frame)
            else:
                disp = prepare_display(frame, feature_name, display_threshold)
            axes[ri, ci].imshow(disp, cmap=cmap, vmin=0.0, vmax=1.0, interpolation="nearest")
            axes[ri, ci].set_xticks([])
            axes[ri, ci].set_yticks([])
            if ri == 0:
                axes[ri, ci].set_title(f"Time = {time_label(frame_idx)}", fontsize=FIG_FONT_SIZE)
            if ci == 0:
                axes[ri, ci].set_ylabel(label, fontsize=FIG_FONT_SIZE)
        pred_area_dist = payload.get("pred_area_dist")
        gt_area_dist = payload.get("gt_area_dist")
        add_area_histogram(
            axes[ri, image_cols],
            pred_area_dist,
            gt_area_dist,
            bins=bins,
            xscale=xscale,
            xlim=xlim,
            ylim=ylim,
            metrics=area_distribution_metrics(pred_area_dist, gt_area_dist),
            title="Grain area\nhistogram" if ri == 0 else None,
            show_legend=(ri == 0),
            show_xlabel=(ri == len(row_payloads) - 1),
        )

    fig.subplots_adjust(left=0.105, right=0.895, bottom=0.055, top=0.905, wspace=0.002, hspace=0.045)
    save_final_figure(fig, out_dir / f"Fig1_{feature_name}_ns{n_samples}_step{n_step}.png")
    plt.close(fig)


def plot_fig2(feature_name: str, n_samples: int, out_dir: Path, boundary_threshold: float) -> None:
    if feature_name == "boundary":
        plot_fig2_boundary_fast(feature_name, n_samples, out_dir)
        return
    rows = [("Ground Truth", "gt")] + MODEL_ORDER
    cols = len(SWEEP_N_STEPS)
    fig, axes = plt.subplots(len(rows), cols, figsize=FINAL_FIGSIZE)
    cmap = feature_cmap(feature_name)
    global_gt_area_dist = load_global_final_gt_area_dist()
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
                row_threshold = 0.5
                metrics = None
            else:
                item = load_model_feature(label, model_key, feature_name, n_samples, n_step)
                if item is None:
                    add_missing_panel(ax, "Missing")
                    if ci == 0:
                        ax.set_ylabel(label, fontsize=FIG_FONT_SIZE)
                    continue
                seq = item["pred"]
                row_threshold = float(item.get("boundary_threshold", 0.5))
                gt_area_dist = global_gt_area_dist if global_gt_area_dist is not None else item.get("gt_area_dist")
                metrics = area_distribution_metrics(item.get("pred_area_dist"), gt_area_dist)
                if chosen_gt is None:
                    chosen_gt = item["gt"]
            max_idx = len(seq) - 1
            if feature_name == "boundary" and model_key in {"gt", "qpigeon", "primme"}:
                disp = prepare_id_boundary_display(seq[max_idx])
            else:
                disp = prepare_display(seq[max_idx], feature_name, row_threshold)
            ax.imshow(disp, cmap=cmap, vmin=0.0, vmax=1.0, interpolation="nearest")
            add_panel_metrics(ax, metrics)
            ax.set_xticks([])
            ax.set_yticks([])
            if ci == 0:
                ax.set_ylabel(label, fontsize=FIG_FONT_SIZE)
            if ri == 0:
                ax.set_title(delta_t_label(n_step), fontsize=FIG_FONT_SIZE)
    fig.subplots_adjust(left=0.105, right=0.895, bottom=0.055, top=0.93, wspace=0.002, hspace=0.045)
    save_final_figure(fig, out_dir / f"Fig2_{feature_name}_ns{n_samples}.png")
    plt.close(fig)


def _full_id_sequence(pred_ids: np.ndarray, gt_ids: np.ndarray) -> np.ndarray:
    pred_ids = np.asarray(pred_ids)
    gt_ids = np.asarray(gt_ids)
    if pred_ids.shape[0] == gt_ids.shape[0]:
        return pred_ids
    if pred_ids.shape[0] + 1 == gt_ids.shape[0]:
        return np.concatenate([gt_ids[:1], pred_ids], axis=0)
    usable = min(pred_ids.shape[0], gt_ids.shape[0] - 1)
    return np.concatenate([gt_ids[:1], pred_ids[:usable]], axis=0)


def _load_qpigeon_ids(n_samples: int, n_step: int) -> tuple[np.ndarray, np.ndarray, Path] | None:
    found = find_qpigeon_analysis_run(n_samples, n_step, QPIGEON_SEED)
    if found is None:
        return None
    run_dir, gt_path = found
    pred_ids = np.load(run_dir / "pred_frames.npy")
    gt_ids = np.load(gt_path)
    return _full_id_sequence(pred_ids, gt_ids), gt_ids, run_dir


def _load_qpigeon_final_ids(n_samples: int, n_step: int) -> tuple[np.ndarray, Path] | None:
    found = find_qpigeon_analysis_run(n_samples, n_step, QPIGEON_SEED)
    if found is None:
        return None
    run_dir, gt_path = found
    pred_ids = np.load(run_dir / "pred_frames.npy", mmap_mode="r")
    gt_ids = np.load(gt_path, mmap_mode="r")
    final_idx = min(pred_ids.shape[0] - 1, gt_ids.shape[0] - 1)
    if pred_ids.shape[0] + 1 == gt_ids.shape[0]:
        final_idx = min(pred_ids.shape[0] - 1, gt_ids.shape[0] - 2)
    return np.asarray(pred_ids[final_idx]), run_dir


def _load_primme_ids(n_samples: int, n_step: int) -> tuple[np.ndarray, np.ndarray, Path] | None:
    run_dir = find_primme_run(n_samples, n_step)
    if run_dir is None:
        return None
    pred_ids = np.load(run_dir / "pred_ids.npy")
    gt_ids = np.load(run_dir / "gt_ids.npy")
    return _full_id_sequence(pred_ids, gt_ids), gt_ids, run_dir


def _id_display(ids2d: np.ndarray) -> np.ndarray:
    ids2d = np.asarray(ids2d, dtype=np.int64)
    return np.mod(ids2d * 2654435761, 997).astype(np.float32)


def _plot_id_panel(ax: plt.Axes, ids2d: np.ndarray) -> None:
    ax.imshow(_id_display(ids2d), interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])


def _plot_boundary_panel(ax: plt.Axes, ids2d: np.ndarray) -> None:
    boundary = boundary_mask_from_ids(ids2d).astype(np.float32)
    ax.imshow(boundary, cmap="gray_r", vmin=0.0, vmax=1.0, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])


def plot_fig1_id_boundary_aux(n_samples: int, n_step: int, out_dir: Path) -> None:
    rows = [
        ("Q-PIGEON ID", "qpigeon", "id"),
        ("Q-PIGEON boundary", "qpigeon", "boundary"),
        ("PRIMME ID", "primme", "id"),
        ("PRIMME boundary", "primme", "boundary"),
    ]
    cols = len(DISPLAY_STEPS_FIG1)
    fig, axes = plt.subplots(len(rows), cols, figsize=FINAL_FIGSIZE)
    frame_ids = list(DISPLAY_STEPS_FIG1)
    seqs = {
        "qpigeon": _load_qpigeon_id_frames(n_samples, n_step, frame_ids),
        "primme": _load_primme_id_frames(n_samples, n_step, frame_ids),
    }
    for ri, (label, model_key, view_kind) in enumerate(rows):
        frames = seqs[model_key]
        if frames is None:
            for ci in range(cols):
                add_missing_panel(axes[ri, ci], "Missing")
            axes[ri, 0].set_ylabel(label, fontsize=FIG_FONT_SIZE)
            continue
        available = sorted(frames)
        for ci, frame_idx in enumerate(frame_ids):
            ids2d = frames[frame_idx if frame_idx in frames else available[-1]]
            if view_kind == "id":
                _plot_id_panel(axes[ri, ci], ids2d)
            else:
                _plot_boundary_panel(axes[ri, ci], ids2d)
            if ri == 0:
                axes[ri, ci].set_title(f"Time = {time_label(frame_idx)}", fontsize=FIG_FONT_SIZE)
            if ci == 0:
                axes[ri, ci].set_ylabel(label, fontsize=FIG_FONT_SIZE)
    fig.subplots_adjust(left=0.12, right=0.88, bottom=0.055, top=0.93, wspace=0.002, hspace=0.045)
    save_final_figure(fig, out_dir / f"Fig1_ID_boundary_ns{n_samples}_step{n_step}.png")
    plt.close(fig)


def plot_fig2_id_boundary_aux(n_samples: int, out_dir: Path) -> None:
    rows = [
        ("Q-PIGEON ID", "qpigeon", "id"),
        ("Q-PIGEON boundary", "qpigeon", "boundary"),
        ("PRIMME ID", "primme", "id"),
        ("PRIMME boundary", "primme", "boundary"),
    ]
    cols = len(SWEEP_N_STEPS)
    fig, axes = plt.subplots(len(rows), cols, figsize=FINAL_FIGSIZE)
    if cols == 1:
        axes = np.asarray(axes).reshape(len(rows), 1)
    for ci, n_step in enumerate(SWEEP_N_STEPS):
        seqs = {
            "qpigeon": _load_qpigeon_id_frames(n_samples, n_step, [100]),
            "primme": _load_primme_id_frames(n_samples, n_step, [100]),
        }
        for ri, (label, model_key, view_kind) in enumerate(rows):
            ax = axes[ri, ci]
            frames = seqs[model_key]
            if frames is None:
                add_missing_panel(ax, "Missing")
                if ci == 0:
                    ax.set_ylabel(label, fontsize=FIG_FONT_SIZE)
                continue
            ids2d = frames[100 if 100 in frames else sorted(frames)[-1]]
            if view_kind == "id":
                _plot_id_panel(ax, ids2d)
            else:
                _plot_boundary_panel(ax, ids2d)
            if ri == 0:
                ax.set_title(delta_t_label(n_step), fontsize=FIG_FONT_SIZE)
            if ci == 0:
                ax.set_ylabel(label, fontsize=FIG_FONT_SIZE)
    fig.subplots_adjust(left=0.12, right=0.88, bottom=0.055, top=0.93, wspace=0.002, hspace=0.045)
    save_final_figure(fig, out_dir / f"Fig2_ID_boundary_ns{n_samples}.png")
    plt.close(fig)


def _fig4_metric_labels(n_samples: int, n_step: int) -> tuple[str, str] | None:
    gt_area_dist = load_global_final_gt_area_dist()
    pred_cache = (
        DEFAULT_OUT_DIR
        / CACHE_DIRNAME
        / "area_dist"
        / "qpigeon"
        / f"ns{n_samples}_step{n_step}_seed{QPIGEON_SEED}"
        / "pred_final_area_dist.npy"
    )
    gt_cache = (
        DEFAULT_OUT_DIR
        / CACHE_DIRNAME
        / "area_dist"
        / "qpigeon"
        / f"ns{n_samples}_step{n_step}_seed{QPIGEON_SEED}"
        / "gt_final_area_dist.npy"
    )
    pred_area_dist = np.load(pred_cache) if pred_cache.exists() else None
    if gt_area_dist is None and gt_cache.exists():
        gt_area_dist = np.load(gt_cache)
    if pred_area_dist is None or gt_area_dist is None:
        data = load_qpigeon_feature("boundary", n_samples, n_step)
        if data is None:
            return None
        pred_area_dist = data.get("pred_area_dist")
        if gt_area_dist is None:
            gt_area_dist = data.get("gt_area_dist")
    metrics = area_distribution_metrics(pred_area_dist, gt_area_dist)
    if metrics is None:
        return None
    return metrics[0].replace("W1 ", "W "), metrics[1]


def plot_fig4_qpigeon_ablation(out_dir: Path, *, view_kind: str) -> None:
    if view_kind not in {"id", "boundary"}:
        raise ValueError(f"Unsupported Fig4 view_kind: {view_kind}")
    rows = SWEEP_N_SAMPLES
    cols = FIG4_N_STEPS
    fig, axes = plt.subplots(len(rows), len(cols), figsize=FINAL_FIGSIZE)
    if len(rows) == 1 or len(cols) == 1:
        axes = np.asarray(axes).reshape(len(rows), len(cols))

    for ri, n_samples in enumerate(rows):
        for ci, n_step in enumerate(cols):
            ax = axes[ri, ci]
            loaded = _load_qpigeon_final_ids(n_samples, n_step)
            if loaded is None:
                add_missing_panel(ax, "Missing")
            else:
                ids2d, _ = loaded
                if view_kind == "id":
                    _plot_id_panel(ax, ids2d)
                else:
                    _plot_boundary_panel(ax, ids2d)
                add_panel_metrics(ax, _fig4_metric_labels(n_samples, n_step), opaque=True)
            if ri == 0:
                ax.set_title(delta_t_label(n_step), fontsize=FIG_FONT_SIZE)
            if ci == 0:
                ax.set_ylabel(n_sets_label(n_samples), fontsize=FIG_FONT_SIZE)

    fig.subplots_adjust(left=0.075, right=0.925, bottom=0.025, top=0.945, wspace=0.08, hspace=0.09)
    suffix = "ID" if view_kind == "id" else "grain_boundary"
    save_final_figure(fig, out_dir / f"Fig4_QPIGEON_{suffix}_ablation.png")
    plt.close(fig)


def plot_fig4_qpigeon_id_ablation(out_dir: Path) -> None:
    plot_fig4_qpigeon_ablation(out_dir, view_kind="id")


def plot_fig4_qpigeon_grain_boundary_ablation(out_dir: Path) -> None:
    plot_fig4_qpigeon_ablation(out_dir, view_kind="boundary")


def plot_fig5_qpigeon_area_1row(out_dir: Path) -> None:
    gt_areas_path = QPIGEON_ANALYSIS_ROOT / "gt" / "gt_areas.npy"
    if not gt_areas_path.exists():
        print("[plot] Fig5: GT areas not found, skipping")
        return

    gt_areas = np.load(gt_areas_path).astype(np.float32)
    t_axis = np.arange(len(gt_areas)) * DT_PER_STEP
    cols = FIG4_N_STEPS
    nsets_colors = {
        1: "#4c94d4",
        5: "#4daf4a",
        10: "#e15759",
        20: "#9c6acb",
    }
    fig5_font_size = FIG_FONT_SIZE + 1
    fig5_legend_kwargs = {
        **FIG_LEGEND_KWARGS,
        "fontsize": fig5_font_size,
    }

    fig, axes = plt.subplots(1, len(cols), figsize=(8.8, 3.1))
    axes = np.asarray(axes).reshape(1, len(cols))[0]
    y_lo = float(gt_areas[0]) * 0.7
    y_hi = float(gt_areas[-1]) * 1.65

    for ci, n_step in enumerate(cols):
        ax = axes[ci]
        for n_samples in SWEEP_N_SAMPLES:
            path = QPIGEON_ANALYSIS_ROOT / f"ns{n_samples}_nstep{n_step}_seed{QPIGEON_SEED}" / "pred_areas.npy"
            if not path.exists():
                continue
            pred_areas = np.load(path).astype(np.float32)
            usable = min(len(t_axis), len(pred_areas))
            ax.plot(
                t_axis[:usable],
                pred_areas[:usable],
                color=nsets_colors[n_samples],
                linewidth=1.0,
                label=rf"$N_{{\mathrm{{sets}}}}$ = {n_samples}",
            )

        ax.plot(
            t_axis,
            gt_areas,
            "--",
            color="#111111",
            linewidth=1.8,
            label="Phase Field",
        )
        ax.set_title(delta_t_label(n_step), fontsize=fig5_font_size)
        ax.set_xlim(float(t_axis[0]), float(t_axis[-1]))
        ax.set_ylim(y_lo, y_hi)
        ax.set_xlabel(FIG_XLABEL, fontsize=fig5_font_size)
        ax.tick_params(axis="both", labelsize=fig5_font_size, pad=FIG_TICK_PAD)
        if ci == 0:
            ax.set_ylabel(r"Mean grain area (px$^2$)", fontsize=fig5_font_size)
            ax.legend(
                loc="upper left",
                handlelength=1.8,
                borderaxespad=0.4,
                **fig5_legend_kwargs,
            )
        else:
            ax.tick_params(axis="y", left=False, labelleft=False)
        style_final_axis(ax)

    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.21, top=0.86, wspace=0.18)
    save_final_figure(fig, out_dir / "Fig5_QPIGEON_1row_area_with_original.png")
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
    rel = Path(f"ns{n_samples}_nstep{n_step}_seed{seed}") / "pred_areas.npy"
    path = QPIGEON_ANALYSIS_ROOT / rel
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
    threshold = otsu_threshold(boundary_values_for_threshold(pred))
    initial = _grain_area_from_ids_map(gt_ids[0])
    areas = np.array(
        [_grain_area_from_boundary_map(pred[t, 0], threshold) for t in range(len(pred))],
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
        / "otsu"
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


def _plot_fig2_id_task(args: tuple[int, str]) -> None:
    n_samples, out_dir = args
    plot_fig2_id_boundary_aux(n_samples, Path(out_dir))


def _plot_fig1_task(args: tuple[str, int, int, str, float]) -> None:
    feature_name, n_samples, n_step, out_dir, boundary_threshold = args
    plot_fig1(feature_name, n_samples, n_step, Path(out_dir), boundary_threshold)


def _plot_fig1_id_task(args: tuple[int, int, str]) -> None:
    n_samples, n_step, out_dir = args
    plot_fig1_id_boundary_aux(n_samples, n_step, Path(out_dir))


def _plot_task(task: tuple[str, tuple]) -> None:
    kind, payload = task
    if kind == "fig2":
        _plot_fig2_task(payload)
    elif kind == "fig2_id":
        _plot_fig2_id_task(payload)
    elif kind == "fig1_id":
        _plot_fig1_id_task(payload)
    else:
        _plot_fig1_task(payload)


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
    if n_cols == 1:
        axes = np.asarray(axes).reshape(n_rows, 1)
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

            ax.set_xlim(*FIG3_XLIM)
            ax.set_xticks(FIG3_XTICKS)
            ax.set_ylim(bottom=y_lo, top=y_hi)
            style_final_axis(ax, show_grid=True)

            if ri == 0:
                ax.set_title(delta_t_label(n_step), fontsize=FIG_FONT_SIZE)
            if ci == 0:
                ax.set_ylabel(model_label, fontsize=FIG_FONT_SIZE)
            else:
                ax.tick_params(axis="y", left=False, labelleft=False)
            if ri == n_rows - 1:
                ax.set_xlabel(FIG3_XLABEL, fontsize=FIG_FONT_SIZE)
            else:
                ax.tick_params(axis="x", bottom=False, labelbottom=False)
            if ci == 0:
                ax.legend(
                    loc="upper left",
                    bbox_to_anchor=(0.10, 0.84),
                    borderaxespad=0.0,
                    handlelength=1.5,
                    fontsize=FIG_LEGEND_FONT_SIZE - 1,
                    frameon=False,
                )

    fig.subplots_adjust(left=0.10, right=0.90, bottom=0.10, top=0.90, wspace=0.12, hspace=0.18)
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
    if "4" in args.figs:
        print("[plot] fig=4 Q-PIGEON ID ablation")
        plot_fig4_qpigeon_id_ablation(args.out_dir)
        print("[plot] fig=4 Q-PIGEON grain-boundary ablation")
        plot_fig4_qpigeon_grain_boundary_ablation(args.out_dir)
    if "5" in args.figs:
        print("[plot] fig=5 Q-PIGEON one-row area curves")
        plot_fig5_qpigeon_area_1row(args.out_dir)
    plot_tasks: list[tuple[str, tuple]] = []
    for feature_name in args.features:
        for n_samples in SWEEP_N_SAMPLES:
            if "2" in args.figs:
                print(f"[plot] feature={feature_name} fig=2 n_samples={n_samples}")
                plot_tasks.append(("fig2", (feature_name, n_samples, str(args.out_dir), args.boundary_threshold)))
                if feature_name == "boundary":
                    print(f"[plot] feature={feature_name} fig=2_id n_samples={n_samples}")
                    plot_tasks.append(("fig2_id", (n_samples, str(args.out_dir))))
            for n_step in SWEEP_N_STEPS:
                if "1" in args.figs:
                    print(f"[plot] feature={feature_name} fig=1 n_samples={n_samples} n_step={n_step}")
                    plot_tasks.append(("fig1", (feature_name, n_samples, n_step, str(args.out_dir), args.boundary_threshold)))
                    if feature_name == "boundary":
                        print(f"[plot] feature={feature_name} fig=1_id n_samples={n_samples} n_step={n_step}")
                        plot_tasks.append(("fig1_id", (n_samples, n_step, str(args.out_dir))))
    if plot_tasks:
        if workers > 1 and len(plot_tasks) > 1:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(_plot_task, task) for task in plot_tasks]
                for fut in as_completed(futures):
                    fut.result()
        else:
            for task in plot_tasks:
                _plot_task(task)
    print(f"Saved figures to {args.out_dir}")


if __name__ == "__main__":
    main()
