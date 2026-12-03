#!/usr/bin/env python3
"""Compare one-round corner acquisition with a fixed LightCorrect encoder."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from data import REPO, read_cases
from resplit_datasets_by_patient import patient_key
from yolo_features import feature_input, load_feature_model, load_features


BETA = 0.03
SEED = 20261203


@torch.inference_mode()
def encode(model, data, cache, split):
    cases, coverage = read_cases(data, cache / "predictions", split, feature_dir=cache / "features" / split)
    fields = {key: [] for key in ("x", "initial", "truth", "anchor_shift", "corner", "scale",
                                   "diagonal", "bound", "severe", "image", "group")}
    groups = {}
    for image_index, case in enumerate(cases):
        context = load_features(cache / "features" / split / f"{case.image.stem}.pt", case.shape)
        group_name, _ = patient_key(case.image.name, set())
        group = groups.setdefault(group_name, len(groups))
        crops, geometry, entries = [], [], []
        for level, example in case.examples.items():
            visible = np.flatnonzero(example.visible)
            # The preexisting anchor is chosen without looking at prediction errors.
            anchor = visible[(image_index + level) % len(visible)]
            mask = np.arange(4) == anchor
            inputs = feature_input(context, example.prediction, example.truth, mask)
            crops.append(inputs[0])
            geometry.append(inputs[1])
            entries.append((visible[visible != anchor], anchor, example, inputs[2]))
        hidden = model.refine[:-1](torch.cat((model.image(torch.stack(crops)), torch.stack(geometry)), dim=1))
        hidden = F.pad(hidden, (0, 1), value=1).numpy().astype(np.float64)
        diagonal = np.hypot(*case.shape)
        for vector, (pending, anchor, example, scale) in zip(hidden, entries):
            initial = example.prediction.xy
            severe = np.linalg.norm(initial[example.visible] - example.truth[example.visible], axis=1).max() >= .02 * diagonal
            for corner in pending:
                for key, value in zip(fields, (vector, initial[corner], example.truth[corner],
                                               example.truth[anchor] - initial[anchor], corner, scale,
                                               diagonal, case.shape[::-1], severe, image_index, group)):
                    fields[key].append(value)
    return {key: np.asarray(value) for key, value in fields.items()}, coverage | {"groups": len(groups)}


def normalized_offset(rows):
    return (rows["truth"] - rows["initial"]) / rows["scale"][:, None]


def predict(weights, rows, indices):
    return np.einsum("ncf,nf->nc", weights[rows["corner"][indices]], rows["x"][indices])


def residual_slope(weights, rows, indices, targets):
    return .5 * np.clip((predict(weights, rows, indices) - targets) / BETA, -1., 1.)


def mean_gradient(rows, indices, slope):
    features, corners = rows["x"][indices], rows["corner"][indices]
    gradient = np.zeros((4, 2, features.shape[1]))
    for corner in range(4):
        chosen = corners == corner
        gradient[corner] = slope[chosen].T @ features[chosen] / len(indices)
    return gradient


def acquisition_scores(weights, rows, pool, reference):
    reference_targets = (rows["truth"][reference] - rows["initial"][reference]) / rows["scale"][reference, None]
    reference_gradient = mean_gradient(rows, reference, residual_slope(weights, rows, reference, reference_targets))
    expected_direction = predict(reference_gradient, rows, pool)
    feature_norm = np.linalg.norm(rows["x"][pool], axis=1)
    # Two uncalibrated location hypotheses, with equal weights. Neither reveals the queried label.
    detector = np.zeros_like(rows["initial"][pool])
    translate = np.clip(rows["initial"][pool] + rows["anchor_shift"][pool], 0, rows["bound"][pool])
    translate = (translate - rows["initial"][pool]) / rows["scale"][pool, None]
    slopes = [residual_slope(weights, rows, pool, target) for target in (detector, translate)]
    oracle_targets = (rows["truth"][pool] - rows["initial"][pool]) / rows["scale"][pool, None]
    oracle = residual_slope(weights, rows, pool, oracle_targets)
    return {
        "gradient_norm": feature_norm * np.mean([np.linalg.norm(s, axis=1) for s in slopes], axis=0),
        "gradient_alignment": np.sum(np.mean(slopes, axis=0) * expected_direction, axis=1),
        "oracle_gradient_norm": feature_norm * np.linalg.norm(oracle, axis=1),
        "oracle_gradient_alignment": np.sum(oracle * expected_direction, axis=1),
    }


def fit(weights, rows, selected, steps, lr):
    updated = weights.copy()
    targets = normalized_offset(rows)[selected]
    for _ in range(steps):
        slope = residual_slope(updated, rows, selected, targets)
        updated -= lr * mean_gradient(rows, selected, slope)
    return updated


def distances(weights, rows):
    offset = predict(weights, rows, np.arange(len(rows["x"])))
    coords = np.clip(rows["initial"] + rows["scale"][:, None] * offset, 0, rows["bound"])
    return np.linalg.norm(coords - rows["truth"], axis=1)


def summarize(deltas, rows, mask, rng):
    # Paired bootstrap on the fixed test set. Repeated acquisition splits are averaged first.
    groups = rows["group"][mask]
    _, group_index = np.unique(groups, return_inverse=True)
    group_count = np.bincount(group_index)
    data = deltas[:, mask]
    group_sum = np.bincount(group_index, weights=data.mean(axis=0))
    samples = rng.integers(len(group_count), size=(2000, len(group_count)))
    interval = np.quantile(group_sum[samples].sum(axis=1) / group_count[samples].sum(axis=1), [.025, .975])
    return {"delta_px": float(data.mean()), "ci95_px": interval.tolist(),
            "per_split_delta_px": data.mean(axis=1).tolist(), "corners": int(mask.sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-data", type=Path, required=True, help="Original val data or a cached subset thereof")
    parser.add_argument("--val-cache", type=Path, required=True)
    parser.add_argument("--test-data", type=Path, default=REPO / "datasets/pose_corner_data")
    parser.add_argument("--test-cache", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=100)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--lr", type=float, default=.02)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if min(args.budget, args.steps, args.repeats) < 1 or not (0 < args.lr < 1):
        parser.error("Budget, steps, and repeats must be positive and learning rate must be between 0 and 1")

    torch.set_num_threads(4)
    model = load_feature_model(args.weights, "cpu")
    layer = model.refine[-1]
    weights = np.column_stack((layer.weight.detach().numpy(), layer.bias.detach().numpy())).reshape(4, 2, -1)
    val, val_coverage = encode(model, args.val_data, args.val_cache, "val")
    print(f"Encoded {val_coverage['images']} validation images", flush=True)
    test, test_coverage = encode(model, args.test_data, args.test_cache, "test")
    print(f"Encoded {test_coverage['images']} test images", flush=True)
    torch_checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
    rng = np.random.default_rng(SEED)
    baseline = distances(weights, test)
    outcomes, acquisitions = {}, []
    groups = np.unique(val["group"])
    for repeat in range(args.repeats):
        pool_groups, reference_groups = np.array_split(rng.permutation(groups), 2)
        pool = np.flatnonzero(np.isin(val["group"], pool_groups))
        reference = np.flatnonzero(np.isin(val["group"], reference_groups))
        if len(pool) < args.budget or len(reference) == 0:
            parser.error("Validation pool must provide the full budget and a separate reference set")
        selected = {"random": [rng.choice(pool, args.budget, replace=False) for _ in range(8)]}
        for method, scores in acquisition_scores(weights, val, pool, reference).items():
            selected[method] = [pool[np.argsort(-scores, kind="stable")[:args.budget]]]
        acquisitions.append({
            "pool_corners": len(pool), "reference_corners": len(reference),
            "selected_images": {method: [len(np.unique(val["image"][ix])) for ix in choices]
                                for method, choices in selected.items()},
        })
        for method, choices in selected.items():
            errors = [distances(fit(weights, val, ix, args.steps, args.lr), test) for ix in choices]
            outcomes.setdefault(method, []).append(np.mean(errors, axis=0))
        print(f"Acquisition split {repeat + 1}/{args.repeats}", flush=True)

    report = {
        "checkpoint": torch_checkpoint["metrics"],
        "parameter_update": "Last linear layer only, identical full-batch SGD on revealed corners",
        "protocol": "Separate acquisition/reference groups inside existing val; original test used only for evaluation",
        "known_anchor": "One already-confirmed corner per vertebra, chosen cyclically independently of prediction errors",
        "grouping": "Existing patient-key rules where recognizable, image identity for unparseable identifiers",
        "hypotheses": "Equal-weight original YOLO coordinate and coordinate translated by the known anchor shift",
        "options": {"budget": args.budget, "steps": args.steps, "learning_rate": args.lr,
                    "repeats": args.repeats, "random_draws_per_split": 8, "seed": SEED},
        "coverage": {"val": val_coverage, "test": test_coverage},
        "acquisition_splits": acquisitions,
        "results": {},
    }
    for group, mask in (("all", np.ones(len(baseline), dtype=bool)), ("severe", test["severe"])):
        if not mask.any():
            continue
        result = {"starting_error_px": float(baseline[mask].mean()), "methods": {}}
        for method, errors in outcomes.items():
            errors = np.asarray(errors)
            result["methods"][method] = {
                "error_px": float(errors[:, mask].mean()),
                "vs_start": summarize(errors - baseline, test, mask, rng),
                "vs_random": summarize(errors - outcomes["random"], test, mask, rng),
            }
        report["results"][group] = result
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for group, result in report["results"].items():
        print(group, round(result["starting_error_px"], 4),
              {method: round(score["error_px"], 4) for method, score in result["methods"].items()})


if __name__ == "__main__":
    main()
