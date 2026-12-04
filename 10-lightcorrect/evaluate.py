#!/usr/bin/env python3
"""Compare sequential correction against edit-only and whole-vertebra translation."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from data import REPO, read_cases, read_image
from lightcorrect import apply_edit, load_model
from spine_correct import anchor_choices, apply_vertebra_edit, initial_predictions, load_spine_model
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


def evaluate_spine(cases, model, feature_dir, draws, seed, minimum_initial_error, *, condition_ablation=False):
    rows = defaultdict(list)
    interactions = 0
    methods = ["manual_only", "translate_by_anchor", "learned"]
    if condition_ablation:
        methods.append("zero_edit")
    for i, case in enumerate(cases):
        diagonal = np.hypot(*case.shape)
        errors = {level: np.linalg.norm(e.prediction.xy[e.visible] - e.truth[e.visible], axis=1)
                  for level, e in case.examples.items()}
        available = [level for level in anchor_choices(case)
                     if errors[level].max() / diagonal >= minimum_initial_error]
        if not available:
            continue
        rng = np.random.default_rng((seed, i))
        anchors = rng.choice(available, min(draws, len(available)), replace=False)
        levels = sorted(case.examples, key=lambda level: case.examples[level].truth[case.examples[level].visible, 1].mean())
        context = load_features(feature_dir / f"{case.image.stem}.pt", case.shape)
        predictions = initial_predictions(case)
        bound = np.asarray(case.shape[::-1], dtype=np.float32)
        for anchor in anchors:
            position = levels.index(anchor)
            confirmed = case.examples[anchor].truth
            shift = (confirmed - predictions[anchor].xy).mean(axis=0)
            updated = apply_vertebra_edit(context, predictions, anchor, confirmed, model)
            zero = apply_vertebra_edit(context, predictions, anchor, predictions[anchor].xy, model) if condition_ablation else None
            interactions += 1
            for j, level in enumerate(levels):
                if level == anchor:
                    continue
                example = case.examples[level]
                visible = example.visible
                shifted = np.clip(predictions[level].xy[visible] + shift, 0, bound)
                target = example.truth[visible]
                after = updated[level].xy[visible]
                values = [errors[level], np.linalg.norm(shifted - target, axis=1), np.linalg.norm(after - target, axis=1)]
                change = None
                if zero is not None:
                    without_edit = zero[level].xy[visible]
                    values.append(np.linalg.norm(without_edit - target, axis=1))
                    change = np.linalg.norm(after - without_edit, axis=1)
                entry = (np.stack(values, axis=1), diagonal, change)
                rows["all_unconfirmed"].append(entry)
                rows["adjacent" if abs(j - position) == 1 else "distant"].append(entry)
                if errors[level].max() >= .02 * diagonal:
                    rows["severe_unconfirmed"].append(entry)
    if not interactions:
        raise ValueError("No eligible images with a fully visible anchor and another matched vertebra")
    groups = {}
    for group, entries in rows.items():
        distances = np.concatenate([values for values, _, _ in entries])
        scales = np.concatenate([np.full(len(values), diagonal) for values, diagonal, _ in entries])
        groups[group] = {"vertebrae_scored": len(entries), "corners_scored": len(distances), "methods": {}}
        for method, px in zip(methods, distances.T):
            groups[group]["methods"][method] = {
                "mean_error_px": float(px.mean()),
                "mean_error_pct_diagonal": float((px / scales).mean() * 100),
                "pck_at_1pct": float((px <= .01 * scales).mean() * 100),
                "worsened_pct_vs_manual_only": float((px > distances[:, 0] + 1e-4).mean() * 100),
                "worsened_ge_5px_pct": float((px - distances[:, 0] >= 5).mean() * 100),
            }
        if condition_ablation:
            groups[group]["condition_gain_px"] = float((distances[:, 3] - distances[:, 2]).mean())
            groups[group]["condition_shift_px"] = float(np.concatenate([change for _, _, change in entries]).mean())
    return {"anchor_evaluations": interactions, "unconfirmed_vertebra_metrics": groups}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=REPO / "datasets/pose_corner_data")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--features", type=Path, help="Evaluate a YOLO-feature checkpoint using joint edits")
    parser.add_argument("--whole-vertebra", action="store_true", help="Score other levels after confirming one vertebra")
    parser.add_argument("--anchor-draws", type=int, default=1, help="Random whole-vertebra trials per image")
    parser.add_argument("--condition-ablation", action="store_true",
                        help="Compare against the same whole-vertebra anchor at its original YOLO coordinates")
    parser.add_argument("--seed", type=int, default=0, help="Seed for whole-vertebra anchor sampling")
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
    if args.whole_vertebra and (args.features is None or args.anchor_draws < 1 or args.seed < 0):
        parser.error("--whole-vertebra requires --features, a positive anchor draw count and a nonnegative seed")
    if args.condition_ablation and not args.whole_vertebra:
        parser.error("--condition-ablation requires --whole-vertebra")
    feature_dir = args.features / args.split if args.features is not None else None
    loader = load_spine_model if args.whole_vertebra else (load_feature_model if feature_dir is not None else load_model)
    model = loader(args.weights, args.device)
    cases, counts = read_cases(args.data, args.predictions, args.split, args.limit, feature_dir=feature_dir)
    report = {"split": args.split, "min_initial_error": args.min_initial_error, "coverage": counts}
    if args.whole_vertebra:
        report.update({"edit_protocol": "random_whole_vertebra", "anchor_draws": args.anchor_draws, "seed": args.seed})
        report.update(evaluate_spine(cases, model, feature_dir, args.anchor_draws, args.seed, args.min_initial_error,
                                     condition_ablation=args.condition_ablation))
    else:
        report.update({
            "edit_protocol": "simultaneous" if feature_dir is not None else "sequential",
            "unconfirmed_corner_metrics": evaluate(cases, model, args.clicks, args.min_initial_error, feature_dir),
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.whole_vertebra:
        for group, scores in report["unconfirmed_vertebra_metrics"].items():
            print(group, {k: round(v["mean_error_px"], 3) for k, v in scores["methods"].items()})
    else:
        for step in report["unconfirmed_corner_metrics"]:
            print(step["clicks"], {k: round(v["mean_error_px"], 3) for k, v in step["metrics"].items()})


if __name__ == "__main__":
    main()
