#!/usr/bin/env python3
"""Compare after-edit global refinement on the same unconfirmed vertebrae."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from refine_data import REPO, anchor_choices, initial_predictions, load_pyramid, read_cases, worst_center_anchor
from refiner import apply_refiner, load_refiner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=REPO / "datasets/pose_corner_data")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--anchor-policy", choices=("random", "worst_center"), default="random",
                        help="Worst center uses one anchor per image, selected offline using labels")
    parser.add_argument("--anchor-draws", type=int, default=5)
    parser.add_argument("--anchor-gate-threshold", type=float, help="Override the checkpoint's inference threshold")
    parser.add_argument("--condition-ablation", action="store_true",
                        help="Also score the same anchor when its manually supplied displacement is set to zero")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.anchor_draws < 1 or args.seed < 0 or (args.limit is not None and args.limit < 1):
        parser.error("Use positive anchor draws and limit, and a nonnegative seed")
    folder = args.features / args.split
    cases, coverage = read_cases(args.data, args.predictions, args.split, args.limit, feature_dir=folder)
    model, detector = load_refiner(args.weights, args.device, anchor_gate_threshold=args.anchor_gate_threshold)
    draws = 1 if args.anchor_policy == "worst_center" else args.anchor_draws
    totals = defaultdict(lambda: np.zeros(8, dtype=np.float64))
    trials = 0
    for i, case in enumerate(cases):
        candidates = anchor_choices(case)
        if not candidates:
            continue
        pyramid, fingerprint = load_pyramid(folder / f"{case.image.stem}.pt", case.shape)
        if fingerprint != detector:
            raise ValueError(f"Feature cache uses a different YOLO checkpoint or format: {case.image.name}")
        raw = initial_predictions(case)
        order = sorted(case.examples, key=lambda k: case.examples[k].truth[case.examples[k].visible, 1].mean())
        if args.anchor_policy == "worst_center":
            selection = [worst_center_anchor(case, candidates)]
        else:
            rng = np.random.default_rng((args.seed, i))
            selection = rng.choice(candidates, min(draws, len(candidates)), replace=False)
        diagonal = np.hypot(*case.shape)
        bound = np.array(case.shape[::-1])
        for anchor in selection:
            truth = case.examples[anchor].truth
            result = apply_refiner(model, pyramid, raw, case.shape, anchor, truth)
            zero = apply_refiner(model, pyramid, raw, case.shape, anchor,
                                 raw[anchor].xy) if args.condition_ablation else None
            shift = (truth - raw[anchor].xy).mean(axis=0)
            position = order.index(anchor)
            neighbors = set(order[max(0, position - 1):position] + order[position + 1:position + 2])
            for level, example in case.examples.items():
                if level == anchor:
                    continue
                visible = example.visible
                label = example.truth[visible]
                before = np.linalg.norm(raw[level].xy[visible] - label, axis=1)
                after = np.linalg.norm(result[level].xy[visible] - label, axis=1)
                translated = np.clip(raw[level].xy[visible] + shift, 0, bound)
                groups = ["all", "adjacent" if level in neighbors else "distant"]
                if before.max() >= .02 * diagonal:
                    groups.append("severe")
                zero_error = np.zeros_like(before)
                condition_shift = np.zeros_like(before)
                if zero is not None:
                    without_edit = zero[level].xy[visible]
                    zero_error = np.linalg.norm(without_edit - label, axis=1)
                    condition_shift = np.linalg.norm(without_edit - result[level].xy[visible], axis=1)
                per_corner = np.stack((np.ones_like(before), before, after, np.linalg.norm(translated - label, axis=1),
                                       after - before >= 5, after <= .01 * diagonal,
                                       zero_error, condition_shift))
                metrics = per_corner.sum(axis=1, dtype=np.float64)
                for name in groups:
                    totals[name] += metrics
                accurate = before <= .01 * diagonal
                if accurate.any():
                    totals["initially_accurate"] += per_corner[:, accurate].sum(axis=1, dtype=np.float64)
            trials += 1
    if not trials:
        raise ValueError("No eligible whole-vertebra edit trials")
    report = {"coverage": coverage, "split": args.split, "seed": args.seed,
              "anchor_policy": args.anchor_policy, "anchor_draws": draws,
              "anchor_gate_threshold": model.anchor_gate_threshold, "trials": trials, "results": {}}
    for name, (count, before, after, translated, worsened, within, zero_error, condition_shift) in totals.items():
        report["results"][name] = {"corners": int(count), "manual_only_px": before / count,
                                   "model_px": after / count, "gain_px": (before - after) / count,
                                   "translate_by_anchor_px": translated / count,
                                   "worsened_ge_5px_pct": 100 * worsened / count, "pck_1pct": 100 * within / count}
        if args.condition_ablation:
            report["results"][name].update({"zero_edit_px": zero_error / count,
                                            "condition_gain_px": (zero_error - after) / count,
                                            "condition_shift_px": condition_shift / count})
        print(name, json.dumps(report["results"][name]), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
