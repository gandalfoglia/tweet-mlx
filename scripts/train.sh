#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

uv run mlx_lm.lora \
  --model mlx-community/Qwen3-8B-4bit \
  --train \
  --data ./data \
  --adapter-path ./adapters \
  --iters 150 \
  --batch-size 4 \
  --learning-rate 1e-4 \
  --steps-per-eval 25 \
  --grad-checkpoint \
  "$@"
