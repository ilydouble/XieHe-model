#!/usr/bin/env python3
"""Export missing AP YOLO initial predictions to one JSON file per image."""

import argparse
from itertools import islice
import json
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.utils.checks import check_imgsz

from data import REPO, find_pairs, make_vertebra, prediction_payload


def predict_batch(detector, paths, args):
    """Collect the finest feature map fed to the pose head for the actual inference batch."""
    captured = None
    handle = None
    if args.features is not None:
        def capture(_layer, inputs):
            nonlocal captured
            captured = inputs[0][0].detach().to(device="cpu", dtype=torch.float16)

        handle = detector.model.model[-1].register_forward_pre_hook(capture)
    try:
        results = detector.predict([str(p) for p in paths], imgsz=args.imgsz, rect=False,
                                   conf=args.conf, device=args.device, verbose=False)
    finally:
        if handle is not None:
            handle.remove()
    if args.features is not None and (captured is None or len(captured) != len(results)):
        raise RuntimeError("Could not match YOLO P3 features to detections")
    return results, captured


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=REPO / "datasets/pose_corner_data")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--features", type=Path, help="Also cache frozen YOLO P3 tensors in this directory")
    parser.add_argument("--splits", nargs="+", choices=("train", "val", "test"), default=("train", "val", "test"))
    parser.add_argument("--imgsz", type=int, default=800)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--conf", type=float, default=.25)
    parser.add_argument("--limit", type=int, help="Use at most this many images per split")
    args = parser.parse_args()
    if args.batch < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Batch and limit must be positive")

    detector = YOLO(str(args.weights))
    imgsz = check_imgsz(args.imgsz, stride=int(detector.model.stride.max()), max_dim=1)
    for split in args.splits:
        folder = args.output / split
        folder.mkdir(parents=True, exist_ok=True)
        feature_folder = args.features / split if args.features is not None else None
        if feature_folder is not None:
            feature_folder.mkdir(parents=True, exist_ok=True)
        pairs = find_pairs(args.data / "images" / split, args.data / "labels" / split, args.limit)

        def has_prediction(stem):
            return (folder / f"{stem}.json").is_file() or (folder / f"{stem}_result.json").is_file()

        todo = iter(image for image, _ in pairs if not has_prediction(image.stem)
                    or (feature_folder is not None and not (feature_folder / f"{image.stem}.pt").is_file()))
        exported = 0
        while paths := list(islice(todo, args.batch)):
            results, captured = predict_batch(detector, paths, args)
            for i, result in enumerate(results):
                if result.keypoints is None or result.keypoints.data.shape[1:] != (4, 3):
                    raise ValueError("Expected a YOLO Pose checkpoint with four corner keypoints")
                stem = Path(result.path).stem
                if captured is not None:
                    cache = feature_folder / f"{stem}.pt"
                    if not cache.is_file():
                        temporary = cache.with_suffix(".pt.tmp")
                        torch.save({"version": 1, "feature": captured[i].clone(),
                                    "shape": list(result.orig_shape), "imgsz": imgsz}, temporary)
                        temporary.replace(cache)
                if has_prediction(stem):
                    exported += 1
                    continue
                predicted = {}
                classes = result.boxes.cls.int().cpu().tolist()
                scores = result.boxes.conf.cpu().tolist()
                points = result.keypoints.data.cpu().numpy()
                # Keep native model classes and the highest scoring detection per class.
                for index in sorted(range(len(classes)), key=scores.__getitem__, reverse=True):
                    cls = classes[index]
                    if cls not in predicted:
                        predicted[cls] = make_vertebra(points[index])
                path = folder / f"{stem}.json"
                temporary = path.with_suffix(".json.tmp")
                temporary.write_text(json.dumps(prediction_payload(predicted, result.orig_shape)), encoding="utf-8")
                temporary.replace(path)
                exported += 1
        print(f"{split}: exported {exported} of {len(pairs)} images", flush=True)


if __name__ == "__main__":
    main()
