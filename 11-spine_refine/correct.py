#!/usr/bin/env python3
"""Apply a full-vertebra edit using cached features or one shared YOLO forward pass."""

import argparse
import json
from pathlib import Path

from refine_data import detector_digest, load_pyramid
from data import prediction_payload, read_image_shape, read_predictions
from refiner import apply_refiner, load_refiner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--features", type=Path)
    parser.add_argument("--yolo", type=Path, help="Run the first YOLO pass and reuse its neck features")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--anchor-gate-threshold", type=float, help="Override the checkpoint's inference threshold")
    parser.add_argument("--anchor", type=int, required=True)
    parser.add_argument("--corners", required=True, help="Four [x,y] points in TL, TR, BR, BL order")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", type=int, default=800)
    parser.add_argument("--conf", type=float, default=.25)
    args = parser.parse_args()
    cached = args.predictions is not None and args.features is not None
    if (args.yolo is None and not cached) or (args.yolo is not None and (args.predictions or args.features)):
        parser.error("Supply either --yolo or the pair --predictions and --features")
    model, expected_digest = load_refiner(args.weights, args.device, anchor_gate_threshold=args.anchor_gate_threshold)
    if args.yolo is not None:
        from prepare import predict_batch
        from ultralytics import YOLO
        from ultralytics.utils.checks import check_imgsz

        input_digest = detector_digest(args.yolo)
        if expected_digest is not None and input_digest != expected_digest:
            parser.error("YOLO weights differ from those used to prepare the training features")
        detector = YOLO(str(args.yolo))
        imgsz = check_imgsz(args.imgsz, stride=int(detector.model.stride.max()), max_dim=1)
        [(predictions, pyramid, shape)] = predict_batch(
            detector, [args.image], imgsz, args.conf, args.device, p3_only=len(model.projections) == 1
        )
    else:
        shape = read_image_shape(args.image)
        predictions = read_predictions(args.predictions, shape)
        pyramid, input_digest = load_pyramid(args.features, shape)
        if input_digest != expected_digest:
            parser.error("Feature cache uses different YOLO weights or a different cache format")
    result = apply_refiner(model, pyramid, predictions, shape, args.anchor, json.loads(args.corners))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(prediction_payload(result, shape), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
