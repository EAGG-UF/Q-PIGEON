# Q-PIGEON

Q-PIGEON is a local-action learning framework for sparse-pair grain growth prediction. It learns microstructure evolution from pairs of grain-ID snapshots rather than densely sampled time series, then rolls the learned policy forward autoregressively.

<p align="center">
  <img src="assets/readme/q-pigeon-area-rollout.png" alt="Q-PIGEON grain growth rollout and area evolution" width="86%">
</p>

## What Is Here

This repository contains the core Q-PIGEON implementation, baseline training scripts, and evaluation utilities.

- `agent.py`, `env.py`, `network.py`: Q-PIGEON environment, local-action agent, and neural network.
- `train.py`, `test.py`: main training and rollout evaluation entry points.
- `experiment_*.py`: experiment drivers for the reported sweeps.
- `baseline/`: current baseline implementations for FullyConv, U-Net, ConvLSTM, and PRIMME.
- `functions/`: feature extraction, label construction, and physics utilities.

## Sparse-Pair Setup

Q-PIGEON trains from sampled measurement pairs,

```text
M(t) -> M(t + Delta t)
```

with no intermediate frames used as supervision. The model treats active lattice sites near grain boundaries as local decision points and predicts which neighboring grain ID each site should adopt.

## Repository Hygiene

Large generated artifacts are intentionally excluded from version control. In particular, training data, result folders, checkpoints, cached arrays, archived experiment folders, and local editor state are ignored by `.gitignore`.

Expected local-only paths include:

- `data/training_data/`
- `data/result/`
- `baseline_archived_*/`
- `docs/`
- `template_paper/`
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
