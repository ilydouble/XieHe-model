#!/usr/bin/env python3
"""Fine-tune a task-matched AP corner checkpoint with coordinate prompts."""

import argparse
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parents[1] / "6-train_ap_model"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path, help="Existing AP corner YOLO11 Pose .pt")
    parser.add_argument("--data", type=Path, default=REFERENCE / "corner_data.yaml")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0", help="One CUDA device or cpu")
    parser.add_argument("--name", default="train")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--project", type=Path, default=HERE / "runs")
    parser.add_argument("--fine-tune-yolo", action="store_true", help="Train original YOLO layers as well as FiLM")
    args = parser.parse_args()

    if "," in args.device:
        parser.error("Choose a single device")
    weights = args.weights.expanduser().resolve()
    data = args.data.expanduser().resolve()
    project = args.project.expanduser().resolve()
    for file in (weights, data):
        if not file.is_file():
            parser.error(f"File does not exist: {file}")

    from condition_model import ConditionPoseTrainer

    # Folder 6 YAMLs resolve ../datasets from the reference directory.
    previous_cwd = Path.cwd()
    os.chdir(data.parent)
    try:
        trainer = ConditionPoseTrainer(fine_tune_yolo=args.fine_tune_yolo, overrides=dict(
            model=str(weights), data=str(data), project=str(project), name=args.name,
            epochs=args.epochs, batch=args.batch, imgsz=args.imgsz, device=args.device, workers=args.workers,
            amp=False, optimizer="SGD", lr0=0.01, lrf=0.01, momentum=0.937,
            weight_decay=0.001, warmup_epochs=3.0, box=7.5, cls=0.5, pose=12.0, kobj=1.0,
            degrees=3.0, translate=0.05, scale=0.15, fliplr=0.5, hsv_h=0.0, hsv_s=0.1, hsv_v=0.15,
            mosaic=0.0, mixup=0.0, copy_paste=0.0, close_mosaic=0, plots=False,
        ))
        trainer.train()
    finally:
        os.chdir(previous_cwd)
    print(f"Best checkpoint: {trainer.best}")
    print(f"Last checkpoint: {trainer.last}")


if __name__ == "__main__":
    main()
