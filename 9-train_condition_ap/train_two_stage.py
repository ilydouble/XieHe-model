#!/usr/bin/env python3
"""Warm up coordinate FiLM, then jointly fine-tune it and the AP YOLO model."""

import math
from pathlib import Path

from train import resolve_training_paths, run_training, training_overrides, training_parser


def stage_overrides(args, epochs, stage, weights, film_lr):
    return dict(
        training_overrides(args, epochs),
        model=str(weights), name=f"{args.name}-{stage}",
        optimizer="AdamW", lr0=film_lr, lrf=1.0, momentum=0.9, warmup_epochs=0.0,
        # Step on every batch and keep the two parameter-group learning rates fixed.
        nbs=args.batch, patience=0, compile=False,
        fliplr=0.0, flipud=0.0, perspective=0.0, hsv_s=0.0, cutmix=0.0,
    )


def main():
    parser = training_parser(__doc__, name="film_ap", weights_required=False)
    parser.add_argument("--stage1-epochs", type=int, default=8)
    parser.add_argument("--stage2-epochs", type=int, default=92)
    parser.add_argument("--stage1-lr", type=float, default=1e-3)
    parser.add_argument("--stage2-yolo-lr", type=float, default=1e-5)
    parser.add_argument("--stage2-film-lr", type=float, default=1e-4)
    parser.add_argument("--stage2-variable-probability", type=float, default=0.15,
                        help="Probability of prompting a random count of three or more points (default: 0.15)")
    parser.add_argument("--stage2-max-points", type=int,
                        help="Optional cap on the variable prompt count (default: visible points minus one)")
    parser.add_argument("--stage1-weights", type=Path, help="Use an existing FiLM checkpoint and start at stage two")
    args = parser.parse_args()
    if (args.weights is None) == (args.stage1_weights is None):
        parser.error("Provide either --weights or --stage1-weights")
    if args.stage1_weights is not None:
        args.weights = args.stage1_weights
    resolve_training_paths(parser, args)
    if min(args.stage1_epochs, args.stage2_epochs, args.batch) < 1:
        parser.error("Epochs and batch must be positive integers")
    if not 0 <= args.stage2_variable_probability <= 0.6:
        parser.error("--stage2-variable-probability must be between 0 and 0.6")
    if args.stage2_max_points is not None and args.stage2_max_points < 3:
        parser.error("--stage2-max-points must be at least 3")
    for rate in (args.stage1_lr, args.stage2_yolo_lr, args.stage2_film_lr):
        if not math.isfinite(rate) or rate <= 0:
            parser.error("Learning rates must be finite and positive")

    from condition_model import StagedConditionPoseTrainer

    stage1_weights = args.weights
    if args.stage1_weights is None:
        stage1_weights = run_training(
            StagedConditionPoseTrainer,
            stage_overrides(args, args.stage1_epochs, "stage1", args.weights, args.stage1_lr),
            film_lr=args.stage1_lr,
        )
    run_training(
        StagedConditionPoseTrainer,
        stage_overrides(args, args.stage2_epochs, "stage2", stage1_weights, args.stage2_film_lr),
        film_lr=args.stage2_film_lr,
        yolo_lr=args.stage2_yolo_lr,
        variable_probability=args.stage2_variable_probability,
        max_variable_points=args.stage2_max_points,
    )


if __name__ == "__main__":
    main()
