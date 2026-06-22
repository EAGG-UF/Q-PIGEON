#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
functions/data.py

Data I/O and post-simulation analysis utilities for Q-PIGEON.

Contents
--------
save_pickle             : serialize a Python object to disk
load_pickle             : deserialize a Python object from disk
miso_conversion         : convert misorientation array to matrix format
compute_grain_stats     : compute grain area / sides statistics into h5 file
make_videos             : render grain ID sequences as mp4 / gif
make_time_plots         : plot avg grain area, sides, and size distributions
"""

import os
import numpy as np
import torch
import h5py
import pickle
import imageio
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pathlib import Path
from tqdm import tqdm

from .physics import pad_mixed
from plot_style import (
    DPI,
    FIGSIZE,
    LABEL_FREQUENCY,
    LABEL_MEAN_GRAIN_AREA,
    LABEL_TIME,
    apply_matplotlib_style,
)

apply_matplotlib_style(plt)


# ---------------------------------------------------------------------------
# Pickle I/O
# ---------------------------------------------------------------------------

def save_pickle(save_dir: Path, filename: str, dataset: dict):
    """
    Serialize a dataset dictionary to a pickle file.

    Parameters
    ----------
    save_dir : Path
        Directory to save into (created if it does not exist).
    filename : str
        File name, e.g. 'first_image_sample(-1).pickle'.
    dataset : dict
        Data to serialize.
    """
    save_dir.mkdir(parents=True, exist_ok=True)
    path = save_dir / filename
    with open(path, "wb") as f:
        pickle.dump(dataset, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[save_pickle] Saved: {path}")


def load_pickle(load_dir: Path, filename: str) -> dict:
    """
    Deserialize a pickle file.

    Parameters
    ----------
    load_dir : Path
    filename : str

    Returns
    -------
    dict
    """
    path = load_dir / filename
    if not path.is_file():
        raise FileNotFoundError(f"[load_pickle] File not found: {path}")
    with open(path, "rb") as f:
        dataset = pickle.load(f)
    print(f"[load_pickle] Loaded: {path}")
    return dataset


# ---------------------------------------------------------------------------
# Misorientation utilities
# ---------------------------------------------------------------------------

def miso_conversion(miso_arrays: torch.Tensor) -> torch.Tensor:
    """
    Convert a flat misorientation array (SPPARKS format) to a square matrix.

    SPPARKS stores misorientations as an upper-triangular flat array ordered
    by grain ID pairs. This function expands it to a (N, ngrain, ngrain)
    symmetric matrix for easier per-grain lookups.

    Parameters
    ----------
    miso_arrays : torch.Tensor, shape (N, num_miso_elements)

    Returns
    -------
    miso_matrices : torch.Tensor, shape (N, ngrain, ngrain)
    """
    num_lines = miso_arrays.shape[1]
    num_grains = int((1 + np.sqrt(1 + 8 * num_lines)) / 2)

    tmp = torch.arange(num_grains)
    tmp = torch.cartesian_prod(tmp, tmp)
    i = tmp[:, 0]
    j = tmp[:, 1]

    b1 = torch.where(i > j)[0]
    b2 = torch.where(i == j)[0]

    # Ensure i <= j for index calculation
    i_swap = i[b1].clone()
    i[b1] = j[b1]
    j[b1] = i_swap

    k = (i + (j - 1) * j / 2).long()
    k[b2] = num_lines  # diagonal entries map to zero (appended below)

    # Append a zero so diagonal entries read as 0
    zero_col = torch.zeros([miso_arrays.shape[0], 1]).to(miso_arrays.device)
    miso_arrays = torch.hstack([miso_arrays, zero_col])

    miso_matrices = miso_arrays[:, k].reshape(-1, num_grains, num_grains)
    return miso_matrices


# ---------------------------------------------------------------------------
# Grain statistics
# ---------------------------------------------------------------------------

def _find_grain_areas(im: torch.Tensor, max_id: int = 19999) -> torch.Tensor:
    """
    Count the number of pixels belonging to each grain ID.

    Parameters
    ----------
    im : torch.Tensor, shape (1, 1, H, W)
    max_id : int
        Maximum grain ID to track.

    Returns
    -------
    torch.Tensor, shape (max_id + 1,)
        Pixel count for each grain ID.
    """
    search_ids = torch.arange(max_id + 1).to(im.device)
    im2 = torch.hstack([im.flatten(), search_ids])
    areas = torch.unique(im2, return_counts=True)[1] - 1
    return areas


def _mean_nonzero(a: torch.Tensor) -> torch.Tensor:
    """Mean of non-zero elements."""
    return torch.sum(a) / torch.sum(a != 0)


def _iterate(array: np.ndarray, func, args: list = []) -> np.ndarray:
    """Apply func to each frame along the first axis of array."""
    log = []
    for i in tqdm(range(array.shape[0]), desc=f"  {func.__name__}"):
        im = torch.from_numpy(array[i:i + 1].astype("float"))
        log.append(func(im, *args).cpu().numpy())
    return np.stack(log)


def compute_grain_stats(hps, gps="sim0"):
    """
    Compute and cache grain area and neighbor statistics into an h5 file.

    Writes the following datasets into each h5 group if not already present:
      - grain_areas     : (T, ngrain) pixel count per grain per frame
      - grain_areas_avg : (T,) average grain area per frame
      - grain_sides     : (T, ngrain) neighbor count per grain per frame
      - grain_sides_avg : (T,) average neighbor count per frame

    Parameters
    ----------
    hps : str or list of str
        Path(s) to h5 simulation output file(s).
    gps : str or list of str
        Group name(s) within each h5 file (default 'sim0').
    """
    if not isinstance(hps, list):
        hps = [hps]
    if not isinstance(gps, list):
        gps = [gps]

    for hp, gp in zip(hps, gps):
        print(f"[compute_grain_stats] {hp}/{gp}")
        with h5py.File(hp, "a") as f:
            g = f[gp]
            d = g["ims_id"]
            max_id = g["euler_angles"].shape[0] - 1

            if "grain_areas" not in g:
                grain_areas = _iterate(d, _find_grain_areas, [max_id])
                g["grain_areas"] = grain_areas
                print("  Computed: grain_areas")
            else:
                grain_areas = None

            if "grain_areas_avg" not in g:
                ga = g["grain_areas"] if grain_areas is None else grain_areas
                grain_areas_avg = _iterate(
                    ga, _mean_nonzero, []
                )
                g["grain_areas_avg"] = grain_areas_avg
                print("  Computed: grain_areas_avg")


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def make_videos(hps, sub_folder: str, ic_shape: str, gps: str = "sim0"):
    """
    Render grain ID image sequences as mp4 and gif files.

    Output files are written to ./plots/<sub_folder>/<ic_shape>_ims_id<i>.mp4
    and the corresponding .gif.

    Parameters
    ----------
    hps : str or list of str
    sub_folder : str
    ic_shape : str
    gps : str or list of str
    """
    if not isinstance(hps, list):
        hps = [hps]
    if not isinstance(gps, list):
        gps = [gps]

    for i in tqdm(range(len(hps)), desc="Making videos"):
        with h5py.File(hps[i], "a") as f:
            g = f[gps[i]]
            ims = g["ims_id"][:, 0]
            ims = (255 / np.max(ims) * ims).astype(np.uint8)

        out_base = f"./plots/{sub_folder}/{ic_shape}_ims_id{i}"
        imageio.mimsave(out_base + ".mp4", ims)
        imageio.mimsave(out_base + ".gif", ims)


def make_time_plots(
    hps,
    sub_folder: str,
    ic_shape: str,
    legend: list = [],
    gps: str = "last",
    scale_ngrains_ratio: float = 0.05,
    cr=None,
):
    """
    Plot grain growth statistics through time.

    Produces three figures saved to ./plots/<sub_folder>/:
      1. avg_grain_area_time          : average grain area vs. frame
      2. avg_grain_sides_time         : average number of grain sides vs. frame
      3. normalized_radius_distribution : R/<R> histogram at 25% grains remaining
      4. number_sides_distribution    : sides histogram at 25% grains remaining

    Parameters
    ----------
    hps : str or list of str
    sub_folder : str
    ic_shape : str
    legend : list of str
        Optional legend labels.
    gps : str or list of str
        'last' selects the final group in each h5 file automatically.
    scale_ngrains_ratio : float
    cr : list or None
        Color repeat counts (passed to color table construction).
    """
    if not isinstance(hps, list):
        hps = [hps]

    # Resolve 'last' group names
    if gps == "last":
        gps = []
        for hp in hps:
            with h5py.File(hp, "r") as f:
                gps.append(list(f.keys())[-1])
    else:
        if not isinstance(gps, list):
            gps = [gps]

    # Color table
    c = [mcolors.TABLEAU_COLORS[n] for n in mcolors.TABLEAU_COLORS]
    if cr is not None:
        tmp = []
        for idx, e in enumerate(c[:len(cr)]):
            tmp += cr[idx] * [e]
        c = tmp

    os.makedirs(f"./plots/{sub_folder}", exist_ok=True)

    # ---- 1. Average grain area ----
    log = []
    ps, rs = [], []
    for i in tqdm(range(len(hps)), desc="Avg grain area"):
        with h5py.File(hps[i], "r") as f:
            ga = f[f"{gps[i]}/grain_areas_avg"][:]
        log.append(ga)
        x = np.arange(len(ga))
        p = np.polyfit(x, ga, 1)
        ps.append(p)
        fit = np.polyval(p, x)
        rs.append(np.corrcoef(ga, fit)[0, 1] ** 2)

    plt.figure(figsize=FIGSIZE)
    for i in range(len(hps)):
        plt.plot(np.arange(len(log[i])) * 0.6, log[i], c=c[i % len(c)])
        legend.append(f"Slope: {ps[i][0]:.3f} | R2: {rs[i]:.3f}")
    plt.title("Average grain area")
    plt.xlabel(LABEL_TIME)
    plt.ylabel(LABEL_MEAN_GRAIN_AREA)
    if legend:
        plt.legend(legend)
    plt.savefig(f"./plots/{sub_folder}/{ic_shape}_avg_grain_area_time", dpi=DPI)
    plt.close()

    # ---- 2. Average grain sides ----
    log = []
    for i in tqdm(range(len(hps)), desc="Avg grain sides"):
        with h5py.File(hps[i], "r") as f:
            log.append(f[f"{gps[i]}/grain_sides_avg"][:])

    plt.figure(figsize=FIGSIZE)
    for i in range(len(hps)):
        plt.plot(np.arange(len(log[i])) * 0.6, log[i], c=c[i % len(c)])
        legend.append("")
    plt.title("Average number of grain sides")
    plt.xlabel(LABEL_TIME)
    plt.ylabel("Average Number of Grain Sides")
    if legend:
        plt.legend(legend)
    plt.savefig(f"./plots/{sub_folder}/{ic_shape}_avg_grain_sides_time", dpi=DPI)
    plt.close()

    # ---- 3. Normalized radius distribution ----
    plt.figure(figsize=FIGSIZE)
    frac = 0.25
    for i in tqdm(range(len(hps)), desc="Radius distribution"):
        with h5py.File(hps[i], "r") as f:
            grain_areas = f[f"{gps[i]}/grain_areas"][:]
        tg = grain_areas.shape[1] * frac
        ng = (grain_areas != 0).sum(1)
        ii = (ng < tg).argmax()
        gr = np.sqrt(grain_areas[ii] / np.pi)
        bins = np.linspace(0, 3, 10)
        gr_dist, _ = np.histogram(gr[gr != 0] / gr[gr != 0].mean(), bins)
        plt.plot(bins[:-1], gr_dist / gr_dist.sum() / bins[1])
    plt.title(f"Normalized radius distribution ({int(100*frac)}% grains remaining)")
    plt.xlabel("R / <R>")
    plt.ylabel(LABEL_FREQUENCY)
    if legend:
        plt.legend(legend)
    plt.savefig(f"./plots/{sub_folder}/{ic_shape}_normalized_radius_distribution", dpi=DPI)
    plt.close()

    # ---- 4. Number of sides distribution ----
    plt.figure(figsize=FIGSIZE)
    for i in tqdm(range(len(hps)), desc="Sides distribution"):
        with h5py.File(hps[i], "r") as f:
            grain_areas = f[f"{gps[i]}/grain_areas"][:]
            grain_sides = f[f"{gps[i]}/grain_sides"][:]
        tg = grain_areas.shape[1] * frac
        ng = (grain_areas != 0).sum(1)
        ii = (ng < tg).argmax()
        gs = grain_sides[ii]
        bins = np.arange(3, 9) + 0.5
        gs_dist, _ = np.histogram(gs[gs != 0], bins)
        plt.plot(bins[1:] - 0.5, gs_dist / gs_dist.sum())
    plt.title(f"Number of sides distribution ({int(100*frac)}% grains remaining)")
    plt.xlabel("Number of Sides")
    plt.ylabel(LABEL_FREQUENCY)
    if legend:
        plt.legend(legend)
    plt.savefig(f"./plots/{sub_folder}/{ic_shape}_number_sides_distribution", dpi=DPI)
    plt.close()
