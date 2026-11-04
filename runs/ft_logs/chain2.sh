#!/usr/bin/env bash
# Second chain: side-effect panels at chunk 64 (8 GB GPU), full fine-tuning at batch 64, its sealed score and panel.
set -u
cd /home/mine/projects/NeuralTrimmer
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
step() { echo "=== $(date +%T) $*"; "$@"; echo "=== $(date +%T) exit $?"; }
step uv run python -m neuraltrimmer.collateral --run runs/s55_max_p50 --chunk 64 > runs/s55_max_p50/eval_collateral.log 2>&1
step uv run python -m neuraltrimmer.collateral --run runs/ft_lora_r16_lr1e-4 --chunk 64 > runs/ft_logs/lora_collateral.log 2>&1
step uv run python -m neuraltrimmer.finetune --out runs/ft_full_lr1e-5 --mode full --lr 1e-5 --epochs 3 --batch 64 --eval-every 400 --gpu-fraction 0.95 > runs/ft_logs/full.log 2>&1
step uv run python -m neuraltrimmer.evaluate --run runs/ft_full_lr1e-5 > runs/ft_logs/full_eval.log 2>&1
step uv run python -m neuraltrimmer.collateral --run runs/ft_full_lr1e-5 --chunk 64 > runs/ft_logs/full_collateral.log 2>&1
