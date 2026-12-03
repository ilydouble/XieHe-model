#!/usr/bin/env bash
set -euo pipefail

cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

exec "${LIGHTCORRECT_PYTHON:-python}" -u 10-lightcorrect/train.py \
  --predictions 10-lightcorrect/runs/yolo_p3/predictions \
  --features 10-lightcorrect/runs/yolo_p3/features \
  --output 10-lightcorrect/runs/ap_yolo_correct_scratch100 \
  --device cuda:0 --epochs 100 --batch 8 --workers "${LIGHTCORRECT_WORKERS:-4}" \
  --lr 3e-4 --seed 0 \
  --real-hard-weight 1 --correction-augment 0
