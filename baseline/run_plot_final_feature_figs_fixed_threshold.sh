#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON_BIN="${PYTHON_BIN:-/usr/local/python/bin/python}"
THRESHOLDS="${THRESHOLDS:-0.1 0.2 0.3 0.4 0.5}"

for threshold in $THRESHOLDS; do
  "$PYTHON_BIN" baseline/plot_final_feature_figs_fixed_threshold.py \
    --boundary-threshold "$threshold" \
    --features boundary \
    "$@"
done
