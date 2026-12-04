#!/usr/bin/env python3
"""Export YOLO predictions and all three neck features from the same first pass."""

import argparse
from itertools import islice
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from ultralytics import YOLO
from ultralytics.utils.checks import check_imgsz

from refine_data import REPO, detector_digest
from data import find_pairs, make_vertebra, prediction_payload


def predict_batch(detector, paths, imgsz, confidence, device, *, p3_only=False):
    recorded = []

    def capture(_layer, inputs):
        pyramid = inputs[0]
        if len(pyramid) != 3:
            raise ValueError("Expected a three-scale AP YOLO Pose head")
        if p3_only:
            recorded.append(pyramid[0].detach().to("cpu", dtype=torch.float16))
            return
        for feature, maximum in zip(pyramid, (50, 40, 25)):
            size = tuple(min(maximum, n) for n in feature.shape[-2:])
            recorded.append(F.adaptive_avg_pool2d(feature.detach(), size).to("cpu", dtype=torch.float16))

    hook = detector.model.model[-1].register_forward_pre_hook(capture)
    try:
        results = detector.predict([str(path) for path in paths], imgsz=imgsz, rect=False,
                                   conf=confidence, device=device, verbose=False)
    finally:
        hook.remove()
    # First use may perform an additional model warmup. The final three maps are the actual batch.
    scales = 1 if p3_only else 3
    features = recorded[-scales:]
    if len(features) != scales or any(len(feature) != len(results) for feature in features):
        raise RuntimeError("Could not pair captured YOLO features with the prediction batch")
    outputs = []
    for i, result in enumerate(results):
        if result.keypoints is None or result.keypoints.data.shape[1:] != (4, 3):
            raise ValueError("Expected a YOLO Pose model with four corner keypoints")
        classes = result.boxes.cls.int().cpu().tolist()
        scores = result.boxes.conf.cpu().tolist()
        points = result.keypoints.data.cpu().numpy()
        predictions = {}
        for j in sorted(range(len(classes)), key=scores.__getitem__, reverse=True):
            if classes[j] not in predictions:
                predictions[classes[j]] = make_vertebra(points[j])
        outputs.append((predictions, tuple(feature[i].clone() for feature in features), result.orig_shape))
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=REPO / "datasets/pose_corner_data")
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--splits", nargs="+", choices=("train", "val", "test"), default=("train", "val", "test"))
    parser.add_argument("--imgsz", type=int, default=800)
    parser.add_argument("--conf", type=float, default=.25)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if min(args.batch, args.imgsz, args.limit if args.limit is not None else 1) < 1 or not 0 < args.conf <= 1:
        parser.error("Batch, image size and limit must be positive; confidence must be in (0, 1]")
    detector = YOLO(str(args.weights))
    imgsz = check_imgsz(args.imgsz, stride=int(detector.model.stride.max()), max_dim=1)
    signature = {"detector_sha256": detector_digest(args.weights), "imgsz": imgsz, "conf": args.conf}
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "export.json"
    if manifest.exists() and json.loads(manifest.read_text()) != signature:
        parser.error("Cache settings differ from this export; use a new output directory")
    manifest.write_text(json.dumps(signature, indent=2) + "\n")
    for split in args.splits:
        predictions = args.output / "predictions" / split
        features = args.output / "features" / split
        predictions.mkdir(parents=True, exist_ok=True)
        features.mkdir(parents=True, exist_ok=True)
        pairs = find_pairs(args.data / "images" / split, args.data / "labels" / split, args.limit)
        pending = iter(image for image, _ in pairs if not (predictions / f"{image.stem}.json").exists()
                       or not (features / f"{image.stem}.pt").exists())
        finished = 0
        while paths := list(islice(pending, args.batch)):
            batch = predict_batch(detector, paths, imgsz, args.conf, args.device)
            for path, (result, pyramid, shape) in zip(paths, batch, strict=True):
                feature_tmp = features / f"{path.stem}.pt.tmp"
                prediction_tmp = predictions / f"{path.stem}.json.tmp"
                torch.save({"version": 2, "pyramid": pyramid, "shape": list(shape), **signature}, feature_tmp)
                prediction_tmp.write_text(json.dumps(prediction_payload(result, shape)), encoding="utf-8")
                feature_tmp.replace(features / f"{path.stem}.pt")
                prediction_tmp.replace(predictions / f"{path.stem}.json")
                finished += 1
            if finished % (args.batch * 10) == 0:
                print(f"[{split}] exported {finished} new images", flush=True)
        print(f"[{split}] {finished} new exports, {len(pairs)} requested images", flush=True)


if __name__ == "__main__":
    main()
