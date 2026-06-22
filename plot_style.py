from __future__ import annotations

from pathlib import Path
from typing import Any

FIGSIZE = (7.2, 7.2)
DPI = 520
FONT_SIZE = 9

LABEL_EPOCH = "Epoch"
LABEL_TIME = "Time (s)"
LABEL_TIME_STEP = "Time Step"
LABEL_MEAN_GRAIN_AREA = "Mean Grain Area (pixels)"
LABEL_MEAN_MSE_LOSS = "Mean MSE Loss"
LABEL_LOSS = "Loss"
LABEL_COUNT = "Count"
LABEL_FREQUENCY = "Frequency"
LABEL_KDE_DENSITY = "KDE Density"
LABEL_Q_VALUE = "Q-value"
LABEL_SELECTION_FRACTION = "Selection Fraction"
LABEL_ACTION_COLUMN = "Action Column Index"
LABEL_ACTION_ROW = "Action Row Index"


def apply_matplotlib_style(plt: Any) -> None:
    plt.rcParams.update(
        {
            "font.size": FONT_SIZE,
            "axes.titlesize": FONT_SIZE,
            "axes.labelsize": FONT_SIZE,
            "xtick.labelsize": FONT_SIZE,
            "ytick.labelsize": FONT_SIZE,
            "legend.fontsize": FONT_SIZE,
            "figure.titlesize": FONT_SIZE,
        }
    )


def savefig(fig_or_plt: Any, path: str | Path, **kwargs: Any) -> None:
    kwargs.setdefault("dpi", DPI)
    fig_or_plt.savefig(path, **kwargs)
