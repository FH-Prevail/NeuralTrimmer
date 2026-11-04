#!/usr/bin/env bash
# After runs/astra_max_p50: sealed score, side-effect panel, then every method's final forecasts for the paper.
set -u
cd /home/mine/projects/NeuralTrimmer
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
step() { echo "=== $(date +%T) $*"; "$@"; echo "=== $(date +%T) exit $?"; }
step uv run python -m neuraltrimmer.evaluate --run runs/astra_max_p50 > runs/astra_max_p50/eval_sealed.log 2>&1
step uv run python -m neuraltrimmer.collateral --run runs/astra_max_p50 --chunk 64 > runs/astra_max_p50/eval_collateral.log 2>&1
step uv run python paper/scripts/forecasts.py --chunk 256 > runs/ft_logs/paper_forecasts.log 2>&1
