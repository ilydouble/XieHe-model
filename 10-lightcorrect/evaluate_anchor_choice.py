#!/usr/bin/env python3
"""Measure how the choice of manual anchors changes downstream correction."""

import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch

from data import REPO, read_cases
from yolo_features import apply_feature_edits, load_feature_model, load_features


def choice_scores(example, context, model):
    visible = np.flatnonzero(example.visible)
    initial = np.linalg.norm(example.prediction.xy - example.truth, axis=1)
    confidence = example.prediction.confidence
    error_order = visible[np.argsort(-initial[visible], kind="stable")]
    confidence_order = visible[np.argsort(confidence[visible], kind="stable")]
    diagonal = np.hypot(*context.shape)
    # Scores use precisely the same unconfirmed corners for each method's own no-move baseline.
    scores = {}
    states = {}
    counts = range(1, len(visible))
    for count in counts:
        for edited in combinations(visible.tolist(), count):
            pending = np.setdiff1d(visible, edited, assume_unique=True)
            points = {i: example.truth[i] for i in edited}
            state = apply_feature_edits(context, example.prediction, points, model=model)
            errors = np.linalg.norm(state.xy[pending] - example.truth[pending], axis=1)
            states[edited] = state
            scores[edited] = np.array([errors.sum(), initial[pending].sum(),
                                       (errors <= .01 * diagonal).sum(), len(pending)])

    results = {}
    for count in counts:
        options = {key: value for key, value in scores.items() if len(key) == count}
        largest = tuple(sorted(error_order[:count]))
        low_conf = tuple(sorted(confidence_order[:count]))
        best = min(options, key=lambda key: options[key][0])
        worst = max(options, key=lambda key: options[key][0])
        methods = {
            "largest_initial_error": options[largest],
            "lowest_yolo_confidence": options[low_conf],
            "uniform_random": np.mean(list(options.values()), axis=0),
            "best_outcome_oracle": options[best],
            "worst_outcome_oracle": options[worst],
        }
        if count == 2:
            first = int(error_order[0])
            remaining = visible[visible != first]
            state = states[(first,)]
            current_error = np.linalg.norm(state.xy[remaining] - example.truth[remaining], axis=1)
            second = int(remaining[np.argmax(current_error)])
            methods["largest_error_after_first_oracle"] = options[tuple(sorted((first, second)))]
            methods["best_second_after_largest_first_oracle"] = min(
                (value for key, value in options.items() if first in key), key=lambda value: value[0]
            )
        if count == 3:
            first_two = set(error_order[:2])
            methods["best_third_after_largest_two_oracle"] = min(
                (value for key, value in options.items() if first_two.issubset(key)),
                key=lambda value: value[0],
            )
        results[count] = (methods, largest == best, not np.isclose(options[largest][0], options[best][0]))
    return results, initial[visible].max() >= .02 * diagonal


def summarize(rows):
    methods = list(rows[0][0])
    data = np.array([[scores[name] for name in methods] for scores, _, _, _ in rows])
    total = data.sum(axis=0)
    rng = np.random.default_rng(20261203)
    oracle = methods.index("best_outcome_oracle")
    by_image = defaultdict(lambda: np.zeros(2))
    for values, (_, _, _, image) in zip(data, rows):
        by_image[image] += [values[0, 0] - values[oracle, 0], values[0, 3]]
    paired = np.stack(list(by_image.values()))
    bootstrap = paired[rng.integers(len(paired), size=(4000, len(paired)))].sum(axis=1)
    return {
        "images": len(paired),
        "vertebrae": len(rows),
        "initial_error_policy_matches_best_pct": 100 * np.mean([matched or not differs for _, matched, differs, _ in rows]),
        "best_gain_vs_largest_initial_error_ci95_px": np.quantile(bootstrap[:, 0] / bootstrap[:, 1], [.025, .975]).tolist(),
        "methods": {
            name: {
                "mean_unconfirmed_error_px": float(error / points),
                "mean_error_without_moving_unconfirmed_px": float(initial / points),
                "correction_propagation_gain_px": float((initial - error) / points),
                "pck_1pct": float(100 * within_threshold / points),
                "unconfirmed_corners": int(points),
            }
            for name, (error, initial, within_threshold, points) in zip(methods, total)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=REPO / "datasets/pose_corner_data")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    torch.set_num_threads(4)
    model = load_feature_model(args.weights, "cpu")
    features = args.cache / "features" / "test"
    cases, coverage = read_cases(args.data, args.cache / "predictions", "test", feature_dir=features,
                                 check_nearest_level=True)
    rows = defaultdict(list)
    for image, case in enumerate(cases):
        context = load_features(features / f"{case.image.stem}.pt", case.shape)
        for example in case.examples.values():
            results, severe = choice_scores(example, context, model)
            groups = ["all"]
            if severe:
                groups += ["severe", "severe_same_level" if example.nearest_label_matches else "severe_other_level"]
            for count, result in results.items():
                for group in groups:
                    rows[count, group].append((*result, image))
        if (image + 1) % 50 == 0:
            print(f"{image + 1}/{len(cases)} test images", flush=True)

    summary = {"protocol": "Fixed model. Manual edits simulated with label coordinates; all selected anchors are applied jointly.",
               "coverage": coverage, "results": {}}
    for (count, group), entries in sorted(rows.items()):
        report = summarize(entries)
        summary["results"].setdefault(count, {})[group] = report
        print(count, group, {name: round(values["mean_unconfirmed_error_px"], 3)
                             for name, values in report["methods"].items()})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
