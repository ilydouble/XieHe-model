#!/usr/bin/env python3
"""Export missing AP YOLO initial predictions to one JSON file per image."""

import argparse
from itertools import islice
import json
from pathlib import Path

from ultralytics import YOLO

from data import REPO, find_pairs, make_vertebra, prediction_payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=REPO / "datasets/pose_corner_data")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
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
    for split in args.splits:
        folder = args.output / split
        folder.mkdir(parents=True, exist_ok=True)
        pairs = find_pairs(args.data / "images" / split, args.data / "labels" / split, args.limit)
        todo = iter([image for image, _ in pairs if not any(
            (folder / name).is_file() for name in (f"{image.stem}.json", f"{image.stem}_result.json"))])
        exported = 0
        while paths := list(islice(todo, args.batch)):
            for result in detector.predict([str(p) for p in paths], imgsz=args.imgsz, rect=False,
                                           conf=args.conf, device=args.device, verbose=False, stream=True):
                if result.keypoints is None or result.keypoints.data.shape[1:] != (4, 3):
                    raise ValueError("Expected a YOLO Pose checkpoint with four corner keypoints")
                predicted = {}
                classes = result.boxes.cls.int().cpu().tolist()
                scores = result.boxes.conf.cpu().tolist()
                points = result.keypoints.data.cpu().numpy()
                # Keep native model classes and the highest scoring detection per class.
                for index in sorted(range(len(classes)), key=scores.__getitem__, reverse=True):
                    cls = classes[index]
                    if cls not in predicted:
                        predicted[cls] = make_vertebra(points[index])
                path = folder / f"{Path(result.path).stem}.json"
                temporary = path.with_suffix(".json.tmp")
                temporary.write_text(json.dumps(prediction_payload(predicted, result.orig_shape)), encoding="utf-8")
                temporary.replace(path)
                exported += 1
        print(f"{split}: exported {exported} of {len(pairs)} images", flush=True)


if __name__ == "__main__":
    main()
