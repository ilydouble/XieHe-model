#!/usr/bin/env python3
"""Rank initial corners across each whole image and replay the first manual clicks."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from data import REPO, read_cases, read_predictions
from train_third_point import paired_interval
from yolo_features import apply_feature_edits, feature_input, load_feature_model, load_features


@torch.inference_mode()
def gradient_scores(context, predictions, model, step_fraction):
    """Probe each possible anchor without using any annotations."""
    bound = np.asarray(context.shape[::-1], dtype=np.float32)
    step = step_fraction * np.hypot(*context.shape)
    probes = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=np.float32) * step
    keys, crops, geometry, sides, targets = [], [], [], [], []
    for level, state in sorted(predictions.items()):
        if state.locked.any():
            raise ValueError("Global ranking requires a prediction before manual edits")
        for corner in range(4):
            keys.append((level, corner))
            locked = np.arange(4) == corner
            candidates = np.clip(state.xy[corner] + probes, 0, bound)
            targets.append(candidates)
            for target in candidates:
                corrected = state.xy.copy()
                corrected[corner] = target
                crop, shape, side = feature_input(context, state, corrected, locked)
                crops.append(crop)
                geometry.append(shape)
                sides.append(side)

    fused = torch.cat((model.image(torch.stack(crops)), torch.stack(geometry)), dim=1)
    linear, activation, final = model.refine
    preactivation = linear(fused)
    hidden = activation(preactivation)
    offset = final(hidden).reshape(-1, 4, 2)
    mask = torch.ones((len(keys), 4), dtype=torch.bool)
    mask[torch.arange(len(keys)), [corner for _, corner in keys]] = False
    remaining = mask.repeat_interleave(4, dim=0)
    # For the pseudo-loss only, the current YOLO predictions of the unedited corners are targets.
    slope = (offset / .03).clamp(-1, 1) * remaining[:, :, None] / 6
    slope = slope.flatten(1)
    norm_final = slope.square().sum(1) * (1 + hidden.square().sum(1))
    sigmoid = preactivation.sigmoid()
    dz = (slope @ final.weight) * sigmoid * (1 + preactivation * (1 - sigmoid))
    norm_previous = dz.square().sum(1) * (1 + fused.square().sum(1))
    parameter = (norm_final + norm_previous).sqrt().reshape(-1, 4).mean(1).numpy()

    # End-to-end sensitivity includes the crop changing when an anchor moves.
    initial = np.stack([predictions[level].xy for level, _ in keys])
    displacements = offset.numpy().reshape(-1, 4, 4, 2) * np.asarray(sides).reshape(-1, 4, 1, 1)
    positions = np.clip(initial[:, None] + displacements, 0, bound)
    lengths = np.asarray(targets)
    dx = lengths[:, 0, 0] - lengths[:, 1, 0]
    dy = lengths[:, 2, 1] - lengths[:, 3, 1]
    jx = (positions[:, 0] - positions[:, 1]) / np.maximum(dx[:, None, None], 1e-6)
    jy = (positions[:, 2] - positions[:, 3]) / np.maximum(dy[:, None, None], 1e-6)
    sensitivity = ((jx**2 + jy**2) * mask.numpy()[:, :, None]).sum(axis=(1, 2))**.5
    return keys, parameter, sensitivity


def outcomes(context, case, model, ranking, severe, replay_cache):
    """Return error sums on fixed sets before and after the manual/model corrections."""
    edits_by_level = defaultdict(dict)
    for level, corner in ranking:
        if level in case.examples and case.examples[level].visible[corner]:
            edits_by_level[level][corner] = case.examples[level].truth[corner]
    totals = np.zeros((2, 5))
    for level, example in case.examples.items():
        edits = edits_by_level.get(level, {})
        cache_key = (level, tuple(sorted(edits)))
        if cache_key not in replay_cache:
            initial = np.linalg.norm(example.prediction.xy - example.truth, axis=1)
            current = initial.copy()
            manual = initial.copy()
            if edits:
                state = apply_feature_edits(context, example.prediction, edits, model=model)
                current = np.linalg.norm(state.xy - example.truth, axis=1)
                manual[list(edits)] = 0
            visible = example.visible
            pending = visible.copy()
            pending[list(edits)] = False
            replay_cache[cache_key] = [initial[visible].sum(), manual[visible].sum(),
                                       current[visible].sum(), visible.sum(), pending.sum()]
        contribution = replay_cache[cache_key]
        totals[0] += contribution
        if level in severe:
            totals[1] += contribution
    return totals


def summarize(matrix, random_matrix):
    initial, manual, learned, points, pending = matrix.sum(axis=0)
    image_index = np.repeat(np.arange(len(matrix)), matrix[:, 3].astype(int))
    present = matrix[:, 3] > 0
    # Compare each policy with expected random on the same evaluated corners.
    per_image = (matrix[present, 2] - random_matrix[present, 2]) / matrix[present, 3]
    difference = np.repeat(per_image, matrix[present, 3].astype(int))
    return {
        "starting_error_px": initial / points, "manual_only_error_px": manual / points,
        "after_lightcorrect_error_px": learned / points,
        "lightcorrect_extra_gain_per_unedited_corner_px": (manual - learned) / pending if pending else None,
        "gain_vs_random_px": (random_matrix[:, 2].sum() - learned) / points,
        "delta_vs_random_ci95_px": paired_interval(image_index, difference),
        "evaluated_corners": int(points), "images": int(present.sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=REPO / "datasets/pose_corner_data")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--random-draws", type=int, default=16)
    parser.add_argument("--step-fraction", type=float, default=.002)
    parser.add_argument("--yolo-gradient-scores", type=Path, help="Cached YOLO Pose Jacobians for the same predictions")
    args = parser.parse_args()
    if args.random_draws < 1 or not 0 < args.step_fraction < .1:
        parser.error("Use a positive draw count and a step fraction between 0 and 0.1")
    torch.set_num_threads(4)
    pose_scores = json.loads(args.yolo_gradient_scores.read_text()) if args.yolo_gradient_scores is not None else None
    rng = np.random.default_rng(20261204)
    model = load_feature_model(args.weights, "cpu")
    feature_dir = args.cache / "features/test"
    cases, coverage = read_cases(args.data, args.cache / "predictions", "test", feature_dir=feature_dir)
    all_results = defaultdict(list)
    editable = defaultdict(list)
    for n, case in enumerate(cases, 1):
        context = load_features(feature_dir / f"{case.image.stem}.pt", case.shape)
        prediction = args.cache / "predictions/test" / f"{case.image.stem}.json"
        if not prediction.is_file():
            prediction = prediction.with_name(f"{case.image.stem}_result.json")
        predictions = read_predictions(prediction, case.shape)
        keys, p_gradient, xy_gradient = gradient_scores(context, predictions, model, args.step_fraction)
        initial = {level: np.linalg.norm(example.prediction.xy - example.truth, axis=1)
                   for level, example in case.examples.items()}
        severe = {level for level, error in initial.items()
                  if error[case.examples[level].visible].max() >= .02 * np.hypot(*case.shape)}
        can_edit = np.array([level in initial and case.examples[level].visible[i] for level, i in keys])
        confidence = np.array([predictions[level].confidence[i] for level, i in keys])
        oracle = np.array([initial[level][i] if ok else -np.inf for (level, i), ok in zip(keys, can_edit)])
        rankings = {
            "parameter_gradient_last_two": [np.argsort(-p_gradient, kind="stable")],
            "anchor_coordinate_gradient": [np.argsort(-xy_gradient, kind="stable")],
            "lowest_yolo_confidence": [np.argsort(confidence, kind="stable")],
            "largest_error_oracle": [np.argsort(-oracle, kind="stable")],
            "uniform_random": [rng.permutation(len(keys)) for _ in range(args.random_draws)],
        }
        if pose_scores is not None:
            image_scores = pose_scores["scores"][case.image.stem]
            for metric in ("raw", "feature_std_weighted"):
                values = np.array([
                    image_scores[str(level)][metric][corner] if str(level) in image_scores else -np.inf
                    for level, corner in keys
                ])
                rankings[f"yolo_pose_gradient_{metric}"] = [np.argsort(-values, kind="stable")]
        replay_cache = {}
        for budget in (1, 2, 3):
            for name, orders in rankings.items():
                replays = [outcomes(context, case, model, [keys[i] for i in order[:budget]], severe, replay_cache)
                           for order in orders]
                all_results[budget, name].append(np.mean(replays, axis=0))
                editable[budget, name].append(np.mean([can_edit[order[:budget]].sum() for order in orders]))
        if n % 50 == 0:
            print(f"{n}/{len(cases)} test images", flush=True)

    report = {
        "protocol": "Rank all YOLO corners per image before any manual edits. Reveal selected annotations only. "
                    "Apply all edits on each vertebra jointly. Report fixed matched corners.",
        "coverage": coverage, "random_draws_per_image": args.random_draws,
        "anchor_probe_fraction_of_image_diagonal": args.step_fraction, "results": {},
    }
    if pose_scores is not None:
        report["yolo_pose_gradients"] = {
            "weights_sha256": pose_scores["weights_sha256"],
            "scored_vertebrae": sum(map(len, pose_scores["scores"].values())),
            "unmatched_vertebrae": sum(map(len, pose_scores["unmatched"].values())),
        }
    for budget in (1, 2, 3):
        reference = np.asarray(all_results[budget, "uniform_random"])
        results = report["results"].setdefault(budget, {})
        for (count, name), values in all_results.items():
            if count != budget:
                continue
            matrix = np.asarray(values)
            scores = {scope: summarize(matrix[:, i], reference[:, i]) for i, scope in enumerate(("all", "severe"))
                      if matrix[:, i, 3].sum() > 0}
            scores["mean_selected_corners_with_labels"] = float(np.mean(editable[budget, name]))
            results[name] = scores
            print(budget,name,{scope:round(scores[scope]["after_lightcorrect_error_px"],3)
                                for scope in ("all", "severe") if scope in scores}, flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
