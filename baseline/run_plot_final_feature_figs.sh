#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

exec baseline/run_plot_final_feature_figs_otsu.sh "$@"
