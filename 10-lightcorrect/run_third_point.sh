#!/usr/bin/env bash
set -euo pipefail

epochs="${1:-60}"
threads="${LIGHTCORRECT_THREADS:-4}"
if (( $# > 1 )) || [[ ! "$epochs" =~ ^[1-9][0-9]*$ || ! "$threads" =~ ^[1-9][0-9]*$ ]]; then
  printf 'Usage: %s [positive epoch count]; LIGHTCORRECT_THREADS must be positive\n' "$0" >&2
  exit 2
fi

cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

python_bin="${LIGHTCORRECT_PYTHON:-python}"
data="${LIGHTCORRECT_DATA:-datasets/pose_corner_data}"
predictions="${LIGHTCORRECT_PREDICTIONS:-10-lightcorrect/runs/yolo_p3/predictions}"
features="${LIGHTCORRECT_FEATURES:-10-lightcorrect/runs/yolo_p3/features}"
corrector="${LIGHTCORRECT_WEIGHTS:-10-lightcorrect/runs/ap_yolo_correct_scratch300/best.pt}"
detector="${LIGHTCORRECT_DETECTOR_WEIGHTS:-6-train_ap_model/runs/corner/corner_20class_roi_mixed_v1-2/weights/best.pt}"
output="${LIGHTCORRECT_OUTPUT:-10-lightcorrect/runs/third_point_scratch300/full}"

if ! command -v "$python_bin" >/dev/null 2>&1; then
  printf 'Python executable not found: %s\n' "$python_bin" >&2
  exit 1
fi
for weights in "$corrector" "$detector"; do
  if [[ ! -r "$weights" || ! -f "$weights" ]]; then
    printf 'Missing model checkpoint: %s\n' "$weights" >&2
    exit 1
  fi
done
for split in train val test; do
  for folder in "$data/images/$split" "$data/labels/$split" "$predictions/$split" "$features/$split"; do
    if [[ ! -d "$folder" ]]; then
      printf 'Missing input directory: %s\n' "$folder" >&2
      exit 1
    fi
  done
done

if [[ -e "$output/model/best.pt" || -e "$output/model/report.json" ]]; then
  printf 'Output already contains a trained model. Set LIGHTCORRECT_OUTPUT to a new directory: %s\n' "$output" >&2
  exit 1
fi

printf 'Building third-point data in %s/dataset\n' "$output"
"$python_bin" -u 10-lightcorrect/prepare_third_point.py \
  --data "$data" --predictions "$predictions" --features "$features" \
  --weights "$corrector" --detector-weights "$detector" \
  --output "$output/dataset" --threads "$threads"

printf 'Training third-point selector in %s/model\n' "$output"
exec "$python_bin" -u 10-lightcorrect/train_third_point.py \
  --dataset "$output/dataset" --output "$output/model" --epochs "$epochs" --threads "$threads"
