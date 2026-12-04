#!/usr/bin/env python3
"""Train LightCorrect on saved YOLO predictions and simulated doctor edits."""

import argparse
from functools import partial
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from data import REPO, read_cases, read_image
from lightcorrect import LightCorrect, Vertebra, interaction_input
from spine_correct import SPINE_VERSION, SpineFeatureCorrect, SpineInteractionDataset, collate_spines, run_spine_epoch
from spine_recenter import (RECENTER_VERSION, RecenteredSpineCorrect, RecenteredSpineDataset,
                            collate_recentered, run_recenter_epoch)
from yolo_features import YoloFeatureCorrect, feature_input, load_features


class InteractionDataset(Dataset):
    """Draw one vertebra per image per epoch, using errors from its saved prediction."""

    def __init__(self, cases, training):
        self.cases = cases
        self.training = training

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, index):
        rng = np.random.default_rng(torch.randint(2**31, ()).item() if self.training else index)
        case = self.cases[index]
        examples = list(case.examples.values())

        def difficulty(example):
            errors = np.linalg.norm(example.truth - example.prediction.xy, axis=1)
            return float(errors[example.visible].max())

        # Mix the largest actual detector errors with ordinary examples.
        example = max(examples, key=difficulty) if rng.random() < .5 else examples[rng.integers(len(examples))]
        original, truth, visible = example.prediction, example.truth, example.visible
        xy = original.xy.copy()
        locked = original.locked.copy()
        available = np.flatnonzero(visible)
        previous = rng.integers(min(2, len(available) - 2) + 1) if self.training else 0
        if previous:
            accepted = rng.choice(available, size=previous, replace=False)
            locked[accepted] = True
            xy[accepted] = truth[accepted]
        candidates = np.flatnonzero(visible & ~locked)
        errors = np.linalg.norm(truth[candidates] - xy[candidates], axis=1)
        edited = int(candidates[np.argmax(errors)] if rng.random() < .75 else rng.choice(candidates))
        state = Vertebra(xy, original.confidence, locked)
        crop, geometry, side = interaction_input(read_image(case.image), state, edited, truth[edited])
        target = torch.from_numpy((truth - xy) / side)
        supervise = visible & ~locked
        supervise[edited] = False
        return crop, geometry, target, torch.from_numpy(supervise), side, torch.tensor(1.)


class FeatureInteractionDataset(Dataset):
    """Simulate one-, two- and three-anchor edits for every eligible vertebra."""

    def __init__(self, cases, features, training, correction_augment=0.0, *, hard_weight=1., hard_threshold=.01):
        self.cases = cases
        self.features = features
        self.training = training
        self.correction_augment = correction_augment if training else 0.0
        self.noise = None
        if self.correction_augment:
            try:
                from correction_augment import CorrectionNoise
            except ModuleNotFoundError as error:
                if error.name != "correction_augment":
                    raise
                raise RuntimeError(
                    "Synthetic correction augmentation requires correction_augment.py next to train.py"
                ) from error
            self.noise = CorrectionNoise.fit(cases)
        self.hard_weight = hard_weight if training else 1.
        self.hard_cases = [
            {cls for cls, example in case.examples.items()
             if example.nearest_label_matches
             and np.linalg.norm((example.truth - example.prediction.xy)[example.visible], axis=1).max()
             >= hard_threshold * np.hypot(*case.shape)}
            for case in cases
        ] if self.hard_weight > 1 else [frozenset()] * len(cases)

    def __len__(self):
        return len(self.cases)

    def context(self, case):
        return load_features(self.features / f"{case.image.stem}.pt", case.shape)

    def __getitem__(self, index):
        seed = torch.randint(2**31, ()).item() if self.training else index
        rng = np.random.default_rng(seed)
        noise_rng = np.random.default_rng((seed, 1)) if self.noise is not None else None
        case = self.cases[index]
        context = self.context(case)
        rows = []
        for cls, example in case.examples.items():
            original, truth, visible = example.prediction, example.truth, example.visible
            use_synthetic = noise_rng is not None and noise_rng.random() < self.correction_augment
            if use_synthetic:
                kind = "shared" if noise_rng.random() < .5 else "isolated"
                original = self.noise.apply(example, case.shape, noise_rng, kind=kind)
            weight = self.hard_weight if not use_synthetic and cls in self.hard_cases[index] else 1.
            candidates = np.flatnonzero(visible)
            errors = np.linalg.norm(truth[candidates] - original.xy[candidates], axis=1)
            order = candidates[np.argsort(-errors, kind="stable")]
            if self.training and rng.random() < .25:
                order = rng.permutation(order)
            for count in range(1, len(order)):
                manual = np.zeros(4, dtype=bool)
                manual[order[:count]] = True
                crop, geometry, side = feature_input(context, original, truth, manual)
                target = torch.from_numpy((truth - original.xy) / side)
                rows.append((crop, geometry, target, torch.from_numpy(visible & ~manual),
                             torch.tensor(side, dtype=torch.float32), torch.tensor(weight, dtype=torch.float32)))
        return tuple(torch.stack(values) for values in zip(*rows))


def collate_interactions(items):
    return tuple(torch.cat(values, dim=0) for values in zip(*items))


def run_epoch(model, loader, device, optimizer=None, *, progress_label=None):
    model.train(optimizer is not None)
    distance_total, point_total = 0.0, 0
    if progress_label:
        print(f"[{progress_label}] Starting {len(loader)} batches", flush=True)
    with torch.set_grad_enabled(optimizer is not None):
        for step, (crop, geometry, target, visible, side, weights) in enumerate(loader, 1):
            crop, geometry, target, visible = (t.to(device) for t in (crop, geometry, target, visible))
            residual = model(crop, geometry) - target
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                remaining = residual[visible]
                per_corner = F.smooth_l1_loss(remaining, torch.zeros_like(remaining), beta=.03, reduction="none").mean(1)
                corner_weights = weights.to(device)[:, None].expand_as(visible)[visible]
                loss = (per_corner * corner_weights).sum() / corner_weights.sum()
                loss.backward()
                optimizer.step()
            px = residual.detach().norm(dim=-1) * side.to(device)[:, None]
            distance_total += float(px[visible].sum())
            point_total += int(visible.sum())
            if progress_label and (step == 1 or step % 25 == 0 or step == len(loader)):
                print(f"[{progress_label}] Batch {step}/{len(loader)}, "
                      f"mean error {distance_total / point_total:.3f} px", flush=True)
    return distance_total / point_total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=REPO / "datasets/pose_corner_data")
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--features", type=Path, help="Train the simultaneous-edit head from cached YOLO P3 tensors")
    parser.add_argument("--whole-vertebra", action="store_true",
                        help="Confirm all four corners of one vertebra and correct the other levels")
    parser.add_argument("--recenter-p3", action="store_true",
                        help="Use coarse anchor-conditioned motion and sample P3 again at the new center")
    parser.add_argument("--anchor-selection", choices=("random", "worst", "all", "mixed"),
                        help="Training anchor selection; default is mixed for --recenter-p3, otherwise random")
    parser.add_argument("--init-weights", type=Path, help="Start from an existing LightCorrect checkpoint")
    parser.add_argument("--lr", type=float, default=3e-4, help="AdamW learning rate (default: 0.0003)")
    parser.add_argument("--correction-augment", type=float, default=0.0,
                        help="Fraction of YOLO-feature training vertebrae given synthetic correction errors")
    parser.add_argument("--real-hard-weight", type=float,
                        help="Loss multiplier for real hard examples; default is 3 for --recenter-p3, otherwise 1")
    parser.add_argument("--real-hard-threshold", type=float,
                        help="Minimum initial error over the image diagonal; default .02 for recentering, otherwise .01")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "runs/train")
    parser.add_argument("--device", default="cpu", help="PyTorch device, e.g. cuda:0")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--loader-timeout", type=int, default=120,
                        help="Seconds to wait for a worker batch; 0 disables the timeout (default: 120)")
    parser.add_argument("--limit", type=int, help="Use at most this many images per split for a smoke test")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.anchor_selection is None:
        args.anchor_selection = "mixed" if args.recenter_p3 else "random"
    if args.real_hard_weight is None:
        args.real_hard_weight = 3. if args.recenter_p3 else 1.
    if args.real_hard_threshold is None:
        args.real_hard_threshold = .02 if args.recenter_p3 else .01
    if min(args.epochs, args.batch, args.limit if args.limit is not None else 1) < 1:
        parser.error("Epochs, batch and limit must be positive")
    if args.workers < 0 or args.loader_timeout < 0:
        parser.error("Workers and loader timeout must be nonnegative")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Learning rate must be finite and positive")
    if not 0 <= args.correction_augment <= 1 or (args.correction_augment and args.features is None):
        parser.error("Correction augmentation must be in [0, 1] and requires --features")
    if not math.isfinite(args.real_hard_weight) or args.real_hard_weight < 1:
        parser.error("--real-hard-weight must be finite and at least 1")
    if not 0 < args.real_hard_threshold <= 1:
        parser.error("--real-hard-threshold must be in (0,1]")
    if args.real_hard_weight > 1 and args.features is None:
        parser.error("--real-hard-weight requires --features")
    if args.whole_vertebra and (args.features is None or args.seed < 0):
        parser.error("--whole-vertebra requires --features and a nonnegative seed")
    if args.recenter_p3 and (not args.whole_vertebra or args.lr < 1e-5):
        parser.error("--recenter-p3 requires --whole-vertebra and a learning rate at least 1e-5")
    if (args.anchor_selection == "mixed") and not args.recenter_p3:
        parser.error("Mixed anchor sampling requires --recenter-p3")
    if args.whole_vertebra and args.correction_augment:
        parser.error("Synthetic corner noise applies only to the within-vertebra mode")
    if args.whole_vertebra and not args.recenter_p3 and args.real_hard_weight != 1:
        parser.error("Whole-vertebra hard-target weighting requires --recenter-p3")
    if not args.whole_vertebra and args.anchor_selection != "random":
        parser.error("--anchor-selection requires --whole-vertebra")
    if any((args.output / filename).exists() for filename in ("metrics.jsonl", "best.pt", "last.pt")):
        parser.error("The output already contains a run; choose a new output directory")
    torch.manual_seed(args.seed)
    cv2.setNumThreads(1)
    device = torch.device(args.device)
    print(f"Preparing LightCorrect on {device}, batch={args.batch}, workers={args.workers}", flush=True)
    train_features = args.features / "train" if args.features is not None else None
    val_features = args.features / "val" if args.features is not None else None
    train, train_stats = read_cases(args.data, args.predictions, "train", args.limit,
                                   feature_dir=train_features, progress=True,
                                   check_nearest_level=args.real_hard_weight > 1 and not args.recenter_p3)
    val, val_stats = read_cases(args.data, args.predictions, "val", args.limit,
                               feature_dir=val_features, progress=True)
    print(json.dumps({"train": train_stats, "val": val_stats}), flush=True)
    collate = None
    epoch_runner = run_epoch
    checkpoint_config = {"version": 1}
    if args.whole_vertebra:
        dataset = RecenteredSpineDataset if args.recenter_p3 else SpineInteractionDataset
        train_data = dataset(train, train_features, training=True, seed=args.seed, anchor_selection=args.anchor_selection)
        val_data = dataset(val, val_features, training=False, seed=args.seed)
        channels = train_data.context(train_data.items[0][0]).feature.shape[0]
        if args.recenter_p3:
            checkpoint_config = {"version": RECENTER_VERSION, "feature_channels": channels}
            model = RecenteredSpineCorrect(channels)
            collate = collate_recentered
            epoch_runner = partial(run_recenter_epoch, hard_weight=args.real_hard_weight,
                                   hard_threshold=args.real_hard_threshold)
        else:
            checkpoint_config = {"version": SPINE_VERSION, "feature_channels": channels}
            model = SpineFeatureCorrect(channels)
            collate = collate_spines
            epoch_runner = run_spine_epoch
        print(json.dumps({"anchor_selection": args.anchor_selection, "train_anchor_images": train_data.image_count,
                          "train_interactions_per_epoch": len(train_data), "val_anchor_images": len(val_data),
                          "confirmed_vertebrae_per_interaction": 1}), flush=True)
    elif args.features is None:
        train_data, val_data = InteractionDataset(train, True), InteractionDataset(val, False)
        model = LightCorrect()
    else:
        train_data = FeatureInteractionDataset(train, train_features, True, args.correction_augment,
                                               hard_weight=args.real_hard_weight, hard_threshold=args.real_hard_threshold)
        val_data = FeatureInteractionDataset(val, val_features, False)
        channels = train_data.context(train[0]).feature.shape[0]
        checkpoint_config = {"version": 2, "feature_channels": channels}
        model = YoloFeatureCorrect(channels)
        collate = collate_interactions
        print(json.dumps({"train_interactions_per_epoch": sum(
            int(example.visible.sum()) - 1 for case in train for example in case.examples.values()
        ), "correction_augment": args.correction_augment}), flush=True)
        if train_data.noise is not None:
            print(json.dumps({"shared_noise_donors": len(train_data.noise.shared),
                              "isolated_noise_donors": len(train_data.noise.isolated)}), flush=True)
        if args.real_hard_weight > 1:
            print(json.dumps({"real_hard_vertebrae": sum(map(len, train_data.hard_cases)),
                              "real_hard_weight": args.real_hard_weight,
                              "real_hard_threshold": args.real_hard_threshold}), flush=True)
    if args.init_weights is not None:
        checkpoint = torch.load(args.init_weights, map_location="cpu", weights_only=True)
        if any(checkpoint.get(key) != value for key, value in checkpoint_config.items()):
            parser.error("--init-weights does not match the selected model and feature channels")
        model.load_state_dict(checkpoint["state_dict"])
    loader_options = dict(batch_size=args.batch, num_workers=args.workers, collate_fn=collate,
                          timeout=args.loader_timeout if args.workers else 0)
    if args.recenter_p3 and args.workers:
        loader_options["prefetch_factor"] = 1
    train_loader = DataLoader(train_data, shuffle=True, **loader_options)
    val_loader = DataLoader(val_data, **loader_options)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs - 1), eta_min=1e-5)
                 if args.recenter_p3 else None)
    args.output.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    with (args.output / "metrics.jsonl").open("w", encoding="utf-8") as log:
        for epoch in range(1, args.epochs + 1):
            training = epoch_runner(model, train_loader, device, optimizer, progress_label=f"train {epoch}/{args.epochs}")
            validation = epoch_runner(model, val_loader, device, progress_label=f"val {epoch}/{args.epochs}")
            if args.recenter_p3:
                training, _ = training
                validation, manual = validation
            metrics = {"epoch": epoch, "train_mean_error_px": training, "val_mean_error_px": validation}
            if args.recenter_p3:
                metrics.update({"learning_rate": optimizer.param_groups[0]["lr"], "val_manual_only_px": manual,
                                "val_gain_px": manual - validation})
            print(json.dumps(metrics), flush=True)
            log.write(json.dumps(metrics) + "\n")
            log.flush()
            checkpoint = {**checkpoint_config, "state_dict": model.state_dict(), "metrics": metrics,
                          "correction_augment": args.correction_augment, "lr": args.lr,
                          "real_hard_weight": args.real_hard_weight, "real_hard_threshold": args.real_hard_threshold}
            if args.whole_vertebra:
                checkpoint.update({"anchor_selection": args.anchor_selection,
                                   "train_interactions_per_epoch": len(train_data),
                                   "optimizer_steps_per_epoch": len(train_loader)})
            temporary = args.output / "checkpoint.tmp"
            torch.save(checkpoint, temporary)
            temporary.replace(args.output / "last.pt")
            if validation < best:
                best = validation
                torch.save(checkpoint, temporary)
                temporary.replace(args.output / "best.pt")
            if scheduler is not None and epoch < args.epochs:
                scheduler.step()


if __name__ == "__main__":
    main()
