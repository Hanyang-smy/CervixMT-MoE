#!/usr/bin/env bash
set -euo pipefail

# Change --data-root and --pretrained-path to paths on your machine.
python train.py \
  --data-root "/path/to/HMUCervix" \
  --pretrained-path "/path/to/swin_base_patch4_window7_224_22kto1k.pth" \
  --device "cuda:0" \
  --num-experts 3 \
  --batch-size 64 \
  --epochs 300 \
  --lr 5e-5 \
  --opt lion \
  --sched cosine \
  --warmup-epochs 5 \
  --patience 50 \
  --mixup 0.5 \
  --cutmix 0.5 \
  --color-jitter 0.4 \
  --smoothing 0.1 \
  --drop-path 0.1 \
  --output "./cell_classification_output" \
  --experiment "cervical_moe_v1" \
  --log-interval 50 \
  --workers 16 \
  --pin-mem \
  --amp \
  --model-ema \
  --torchcompile
