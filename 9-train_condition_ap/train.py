#!/usr/bin/env python3
"""Fine-tune a task-matched AP corner checkpoint with coordinate prompts."""

import argparse
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / "6-train_ap_model"


def training_parser(description, name="train", weights_required=True):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--weights", required=weights_required, type=Path, help="Existing AP corner YOLO11 Pose .pt")
    parser.add_argument("--data", type=Path, default=REFERENCE / "corner_data.yaml")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0", help="One CUDA device or cpu")
    parser.add_argument("--name", default=name)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--project", type=Path, default=HERE / "runs")
    return parser


def resolve_training_paths(parser, args):
    if "," in args.device:
        parser.error("Choose a single device")
    args.weights = args.weights.expanduser().resolve()
    args.data = args.data.expanduser().resolve()
    args.project = args.project.expanduser().resolve()
    for file in (args.weights, args.data):
        if not file.is_file():
            parser.error(f"File does not exist: {file}")


def training_overrides(args, epochs):
    return dict(
        model=str(args.weights), data=str(args.data), project=str(args.project), name=args.name,
        epochs=epochs, batch=args.batch, imgsz=args.imgsz, device=args.device, workers=args.workers,
        amp=False, optimizer="SGD", lr0=0.01, lrf=0.01, momentum=0.937,
        weight_decay=0.001, warmup_epochs=3.0, box=7.5, cls=0.5, pose=12.0, kobj=1.0,
        degrees=3.0, translate=0.05, scale=0.15, fliplr=0.5, hsv_h=0.0, hsv_s=0.1, hsv_v=0.15,
        mosaic=0.0, mixup=0.0, copy_paste=0.0, close_mosaic=0, plots=False,
    )


def run_training(trainer_class, overrides, **trainer_args):
    # Folder 6 YAMLs resolve ../datasets from the reference directory.
    previous_cwd = Path.cwd()
    os.chdir(Path(overrides["data"]).parent)
    try:
        trainer = trainer_class(overrides=overrides, **trainer_args)
        trainer.train()
    finally:
        os.chdir(previous_cwd)
    print(f"Best checkpoint: {trainer.best}")
    print(f"Last checkpoint: {trainer.last}")
    return trainer.last


def main():
    parser = training_parser(__doc__)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--fine-tune-yolo", action="store_true", help="Train original YOLO layers as well as FiLM")
    args = parser.parse_args()
    resolve_training_paths(parser, args)

    from condition_model import ConditionPoseTrainer

    run_training(ConditionPoseTrainer, training_overrides(args, args.epochs), fine_tune_yolo=args.fine_tune_yolo)


if __name__ == "__main__":
    main()
