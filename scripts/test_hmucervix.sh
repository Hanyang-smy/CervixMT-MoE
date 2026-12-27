#!/usr/bin/env bash
set -euo pipefail
python test.py \
  --data-root "/path/to/HMUCervix" \
  --test-split "test" \
  --checkpoint "./cell_classification_output/cervical_moe_v1/best_model.pth" \
  --pretrained-path "/path/to/swin_base_patch4_window7_224_22kto1k.pth" \
  --num-experts 3 \
  --batch-size 64 \
  --device "cuda:0" \
  --output "./test_results"
