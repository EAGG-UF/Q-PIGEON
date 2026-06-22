#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON_BIN:-/usr/local/python/bin/python}"

"$PYTHON_BIN" baseline/plot_final_feature_figs_dynamic_otsu.py \
  --out-dir data/result/final_feature_figs/dynamic_otsu \
  --features boundary \
  "$@"
