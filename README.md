# Q-PIGEON

Q-PIGEON is a local-action learning framework for sparse-pair grain growth prediction. It learns microstructure evolution from pairs of grain-ID snapshots rather than densely sampled time series, then rolls the learned policy forward autoregressively.

<p align="center">
  <img src="template_paper/Figure/Fig4_QPIGEON_4x4_nsets_nstep_lattice.png" alt="Q-PIGEON sparse-pair rollout grid" width="88%">
</p>

## What Is Here

This repository contains the core Q-PIGEON implementation, baseline training scripts, evaluation utilities, and manuscript source files.

- `agent.py`, `env.py`, `network.py`: Q-PIGEON environment, local-action agent, and neural network.
- `train.py`, `test.py`: main training and rollout evaluation entry points.
- `experiment_*.py`: experiment drivers for the reported sweeps.
- `baseline/`: current baseline implementations for FullyConv, U-Net, ConvLSTM, and PRIMME.
- `functions/`: feature extraction, label construction, and physics utilities.
- `template_paper/`: manuscript source and final paper figures.
- `docs/`: implementation notes and baseline protocol documentation.

## Sparse-Pair Setup

Q-PIGEON trains from sampled measurement pairs,

```text
M(t) -> M(t + Delta t)
```

with no intermediate frames used as supervision. The model treats active lattice sites near grain boundaries as local decision points and predicts which neighboring grain ID each site should adopt.

<p align="center">
  <img src="template_paper/Figure/Fig3_grain_area_vs_time_with_seeds.png" alt="Grain area evolution across seeds" width="78%">
</p>

## Repository Hygiene

Large generated artifacts are intentionally excluded from version control. In particular, training data, result folders, checkpoints, cached arrays, archived experiment folders, and local editor state are ignored by `.gitignore`.

Expected local-only paths include:

- `data/training_data/`
- `data/result/`
- `baseline_archived_*/`
- `template_paper/Figure_archived_*/`
- model checkpoints such as `*.pt`, `*.pth`, and `*.ckpt`

## Quick Start

Place training HDF5 files under `data/training_data/`, then run a training script from the repository root. For example:

```bash
python train.py
```

Baseline sweeps are launched through:

```bash
python baseline/run_all_baselines.py
```

Generated outputs are written under `data/result/` and are not tracked by Git.
