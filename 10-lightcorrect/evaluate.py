#!/usr/bin/env python3
"""Compare sequential correction against edit-only and whole-vertebra translation."""

import argparse
import json
from pathlib import Path

import numpy as np

from data import REPO, read_cases, read_image
from lightcorrect import apply_edit, load_model
from yolo_features import apply_feature_edits, load_feature_model, load_features


METHODS = ("manual", "translate", "learned")


def evaluate(cases, model, clicks, minimum_initial_error, feature_dir=None):
    scores = [{method: [] for method in METHODS} for _ in range(clicks + 1)]
    for case in cases:
        context = load_features(feature_dir / f"{case.image.stem}.pt", case.shape) if feature_dir else None
        image = read_image(case.image) if context is None else None
        diagonal = np.hypot(*case.shape)
        for example in case.examples.values():
            initial = np.linalg.norm(example.prediction.xy - example.truth, axis=1)
            visible = np.flatnonzero(example.visible)
            if initial[visible].max() / diagonal < minimum_initial_error:
                continue
            order = visible[np.argsort(-initial[visible], kind="stable")]
            states = {method: example.prediction for method in METHODS}
            pending = example.visible.copy()
            edits = {}
            steps = min(clicks, len(visible) - 1)
            for step in range(steps + 1):
                for method, state in states.items():
                    distance = np.linalg.norm(state.xy[pending] - example.truth[pending], axis=1)
                    scores[step][method].append((distance, distance / diagonal, distance > initial[pending] + 1e-4))
                if step == steps:
                    break
                corner = int(order[step])
                pending[corner] = False
                if context is None:
                    states = {method: apply_edit(image, state, corner, example.truth[corner], model=model, method=method)
                              for method, state in states.items()}
                else:
                    edits[corner] = example.truth[corner]
                    states = {method: apply_feature_edits(context, example.prediction, edits, model=model, method=method)
                              for method in METHODS}

    report = []
    for step, results in enumerate(scores):
        metrics = {}
        for method, rows in results.items():
            if not rows:
                continue
            px, fractions, worsened = (np.concatenate(values) for values in zip(*rows))
            metrics[method] = {
                "mean_error_px": float(px.mean()), "mean_error_pct_diagonal": float(100 * fractions.mean()),
                "pck_at_1pct": float(100 * (fractions <= .01).mean()),
                "worsened_pct_vs_initial": float(100 * worsened.mean()),
                "points": len(px), "vertebrae": len(rows),
            }
        if metrics:
            report.append({"clicks": step, "metrics": metrics})
    if not report:
        raise ValueError("No matched vertebrae meet the requested initial error threshold")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=REPO / "datasets/pose_corner_data")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--features", type=Path, help="Evaluate a YOLO-feature checkpoint using joint edits")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--clicks", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--min-initial-error", type=float, default=0.0,
                        help="Fraction of image diagonal, e.g. .02 restricts to severe cases")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if not 0 <= args.min_initial_error <= 1 or (args.limit is not None and args.limit < 1):
        parser.error("Initial error must be in [0,1] and limit must be positive")
    feature_dir = args.features / args.split if args.features is not None else None
    model = (load_feature_model if feature_dir is not None else load_model)(args.weights, args.device)
    cases, counts = read_cases(args.data, args.predictions, args.split, args.limit, feature_dir=feature_dir)
    report = {
        "split": args.split, "min_initial_error": args.min_initial_error, "coverage": counts,
        "edit_protocol": "simultaneous" if feature_dir is not None else "sequential",
        "unconfirmed_corner_metrics": evaluate(cases, model, args.clicks, args.min_initial_error, feature_dir),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for step in report["unconfirmed_corner_metrics"]:
        print(step["clicks"], {k: round(v["mean_error_px"], 3) for k, v in step["metrics"].items()})


if __name__ == "__main__":
    main()
