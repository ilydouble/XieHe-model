#!/usr/bin/env python3
"""Generate a pair of LightCorrect outcomes for each two-anchor state."""

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from data import REPO, read_cases
from third_point import FORMAT_VERSION, checkpoint_digest, third_point_input
from yolo_features import apply_feature_edits, load_feature_model, load_features


@torch.inference_mode()
def build_rows(cases, feature_dir, corrector):
    rows = defaultdict(list)
    for image_index, case in enumerate(cases):
        context = load_features(feature_dir / f"{case.image.stem}.pt", case.shape)
        diagonal = np.hypot(*case.shape)
        for example in case.examples.values():
            if not example.visible.all():
                continue
            initial = example.prediction
            truth = example.truth
            errors = np.linalg.norm(initial.xy - truth, axis=1)
            hardest = set(np.argsort(-errors, kind="stable")[:2])
            # If corner i is the only one left, the other three are all confirmed.
            final_errors = np.empty(4, dtype=np.float32)
            for i in range(4):
                edits = {j: truth[j] for j in range(4) if j != i}
                updated = apply_feature_edits(context, initial, edits, model=corrector)
                final_errors[i] = np.linalg.norm(updated.xy[i] - truth[i])
            for pair in combinations(range(4), 2):
                anchors = {i: truth[i] for i in pair}
                features, candidates, current = third_point_input(context, initial, anchors, corrector)
                rows["inputs"].append(features)
                rows["candidates"].append(candidates)
                # Choosing A leaves B unconfirmed, and choosing B leaves A unconfirmed.
                rows["cost_px"].append(final_errors[candidates[::-1]])
                rows["confidence"].append(initial.confidence[candidates])
                rows["movement_px"].append(np.linalg.norm(current[candidates] - initial.xy[candidates], axis=1))
                rows["diagonal_px"].append(diagonal)
                rows["severe"].append(errors.max() >= .02 * diagonal)
                rows["hardest_two"].append(hardest == set(pair))
                rows["image_index"].append(image_index)
        if (image_index + 1) % 50 == 0:
            print(f"Prepared {image_index + 1}/{len(cases)} images", flush=True)
    return {key: torch.from_numpy(np.asarray(values)) for key, values in rows.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=REPO / "datasets/pose_corner_data")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True, help="Frozen LightCorrect checkpoint")
    parser.add_argument("--detector-weights", type=Path, required=True, help="YOLO checkpoint used to produce the supplied cache")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4, help="PyTorch CPU threads for dataset generation")
    parser.add_argument("--splits", nargs="+", choices=("train", "val", "test"), default=("train", "val", "test"))
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    corrector = load_feature_model(args.weights, "cpu")
    metadata = {"version": FORMAT_VERSION, "corrector_sha256": checkpoint_digest(args.weights),
                "detector_sha256": checkpoint_digest(args.detector_weights)}
    args.output.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        print(f"Preparing {split}", flush=True)
        feature_dir = args.features / split
        cases, coverage = read_cases(args.data, args.predictions, split, feature_dir=feature_dir)
        rows = build_rows(cases, feature_dir, corrector)
        if not rows:
            raise ValueError(f"{split}: no vertebrae with four visible corners")
        path = args.output / f"{split}.pt"
        temp = path.with_suffix(".pt.tmp")
        torch.save({**metadata, "split": split, "coverage": coverage, "rows": rows}, temp)
        temp.replace(path)
        print(f"{split}: {len(rows['inputs'])} A/B decisions on {coverage['images']} images", flush=True)


if __name__ == "__main__":
    main()
