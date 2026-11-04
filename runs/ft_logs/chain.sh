#!/usr/bin/env bash
# After runs/s55_max_p50: side-effect panel, then the gradient baselines (LoRA, full) and their sealed scores.
set -u
cd /home/mine/projects/NeuralTrimmer
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
step() { echo "=== $(date +%T) $*"; "$@"; echo "=== $(date +%T) exit $?"; }
step uv run python -m neuraltrimmer.collateral --run runs/s55_max_p50 --chunk 256 > runs/s55_max_p50/eval_collateral.log 2>&1
step uv run python -m neuraltrimmer.finetune --out runs/ft_lora_r16_lr1e-4 --mode lora --rank 16 --lr 1e-4 --epochs 3 --gpu-fraction 0.95 > runs/ft_logs/lora.log 2>&1
step uv run python -m neuraltrimmer.evaluate --run runs/ft_lora_r16_lr1e-4 > runs/ft_logs/lora_eval.log 2>&1
step uv run python -m neuraltrimmer.finetune --out runs/ft_full_lr1e-5 --mode full --lr 1e-5 --epochs 3 --gpu-fraction 0.95 > runs/ft_logs/full.log 2>&1
step uv run python -m neuraltrimmer.evaluate --run runs/ft_full_lr1e-5 > runs/ft_logs/full_eval.log 2>&1
