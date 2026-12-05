#!/usr/bin/env python3
"""Train a full-image residual corrector from frozen YOLO predictions and features."""

import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from refine_data import REPO, RefinementDataset
from refiner import RECEIVER_FEATURES, SpineRefiner, anchor_transfer_loss, neighbor_vector_residual
from refiner import read_refiner_checkpoint


def loss_for_batch(result, batch, grid, hard_weight, neighbor_weight=0., accurate_zero_threshold=0.):
    visible = batch["visible"]
    truth = batch["truth"]
    initial_error = (batch["initial"] - truth).norm(dim=-1).masked_fill(~visible, 0)
    diagonal = batch["diagonal_in_canvas"][:, None]
    severe = initial_error.amax(dim=-1) >= .02 * diagonal
    weight = torch.where(severe, hard_weight, 1.)
    corner_error = F.smooth_l1_loss(100 * result.corners[visible], 100 * truth[visible], reduction="none").mean(1)
    corner_weight = weight[..., None].expand_as(visible)[visible]
    regression = (corner_error * corner_weight).sum() / corner_weight.sum()
    eligible = visible.any(-1)
    move = (initial_error.sum(-1) / visible.sum(-1).clamp_min(1)) >= .003 * diagonal
    movement = F.binary_cross_entropy_with_logits(result.gate[eligible], move[eligible].float(),
                                                  weight=weight[eligible])
    complete = visible.all(-1)
    if complete.any():
        logits = result.center_logits[complete]
        center = truth[complete].mean(1)
        distances = (grid - center[:, None]).square().sum(-1)
        invalid = logits == torch.finfo(logits.dtype).min
        cell = distances.masked_fill(invalid, torch.inf).argmin(1)
        location = F.cross_entropy(logits, cell, reduction="none")
        auxiliary = (location * weight[complete]).sum() / weight[complete].sum()
    else:
        auxiliary = regression.new_zeros(())
    total = regression + .05 * movement + .05 * auxiliary
    if result.anchor_gate is not None:
        total = total + .15 * anchor_transfer_loss(result, batch, complete, weight, accurate_zero_threshold)
        # Penalize new error on initially accurate corners, while allowing small harmless changes.
        accurate = visible & (initial_error <= .003 * diagonal[..., None])
        if accurate.any():
            after = (result.corners[accurate] - truth[accurate]).norm(dim=-1)
            allowance = (.0005 * diagonal[..., None]).expand_as(initial_error)[accurate]
            added_error = (after - initial_error[accurate] - allowance).clamp_min(0)
            total = total + .25 * (100 * added_error).mean()
    if neighbor_weight:
        vector, eligible_pairs = neighbor_vector_residual(result.corners, batch)
        if eligible_pairs.any():
            residual = 100 * vector[eligible_pairs]
            total = total + neighbor_weight * F.smooth_l1_loss(residual, torch.zeros_like(residual))
    return total


def run_epoch(model, loader, device, optimizer, hard_weight, name, neighbor_weight, *,
              accurate_zero_threshold=0., train_anchor_only=False):
    model.train(optimizer is not None)
    if train_anchor_only:
        model.decoder.eval()
    verify_condition = optimizer is None and model.anchor_transfer is not None
    sums = torch.zeros(4)
    points = 0
    pair_sums = torch.zeros(2)
    pair_count = 0
    with torch.set_grad_enabled(optimizer is not None):
        for step, batch in enumerate(loader, 1):
            pyramid = tuple(t.to(device) for t in batch.pop("pyramid"))
            batch = {k: v.to(device) for k, v in batch.items()}
            result = model(pyramid, *(batch[k] for k in ("initial", "geometry", "present", "padding")))
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss_for_batch(result, batch, model.grid, hard_weight, neighbor_weight,
                               accurate_zero_threshold).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
            with torch.no_grad():
                padding = batch["padding"][:, None, None]
                predicted = result.corners.clamp(min=padding, max=1 - padding)
                visible = batch["visible"]
                model_px = (predicted - batch["truth"]).norm(dim=-1) * batch["scale"][:, None, None]
                original_px = (batch["initial"] - batch["truth"]).norm(dim=-1) * batch["scale"][:, None, None]
                sums[:2] += torch.stack((model_px[visible].sum(), original_px[visible].sum())).cpu()
                if optimizer is None:
                    vector, pairs = neighbor_vector_residual(predicted, batch)
                    baseline_vector, _ = neighbor_vector_residual(batch["initial"], batch)
                    predicted_px = vector.norm(dim=-1) * batch["scale"][:, None]
                    baseline_px = baseline_vector.norm(dim=-1) * batch["scale"][:, None]
                    pair_sums += torch.stack((predicted_px[pairs].sum(), baseline_px[pairs].sum())).cpu()
                    pair_count += int(pairs.sum())
                if verify_condition:
                    zero_input = batch["geometry"].clone()
                    zero_input[..., 13:] = 0
                    zero = model(pyramid, batch["initial"], zero_input, batch["present"], batch["padding"])
                    zero_corners = zero.corners.clamp(min=padding, max=1 - padding)
                    zero_px = (zero_corners - batch["truth"]).norm(dim=-1) * batch["scale"][:, None, None]
                    changed_px = (predicted - zero_corners).norm(dim=-1) * batch["scale"][:, None, None]
                    sums[2:] += torch.stack((zero_px[visible].sum(), changed_px[visible].sum())).cpu()
                points += int(visible.sum())
            if step == 1 or step % 25 == 0 or step == len(loader):
                print(f"[{name}] {step}/{len(loader)} batches, model {sums[0] / points:.3f} px, "
                      f"manual only {sums[1] / points:.3f} px", flush=True)
    pair_metrics = (pair_sums / pair_count).tolist() if pair_count else [None, None]
    return [*(sums / points).tolist(), *pair_metrics, pair_count]


def initialize_from_checkpoint(model, config, checkpoint, detector):
    old_config = checkpoint["config"]
    for key in ("channels", "width", "layers", "grid_size", "anchor_constraints"):
        if config[key] != old_config[key]:
            raise ValueError(f"Initial checkpoint does not match the current {key}")
    if checkpoint.get("detector_sha256") != detector:
        raise ValueError("Initial checkpoint uses a different YOLO detector than the feature cache")
    state = checkpoint["state_dict"].copy()
    if model.anchor_receiver_features and not old_config.get("anchor_receiver_features", False):
        key = "anchor_transfer.0.weight"
        state[key] = F.pad(state[key], (0, RECEIVER_FEATURES))
    model.load_state_dict(state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=REPO / "datasets/pose_corner_data")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--init-weights", type=Path, help="Initialize from a prior refiner checkpoint")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--cosine-lr", action="store_true", help="Decay the learning rate to 1e-5")
    parser.add_argument("--anchor-selection", choices=("random", "mixed"), default="random",
                        help="Mixed training draws 70%% uniformly and 30%% by largest initial center error")
    parser.add_argument("--hard-weight", type=float, default=3.)
    parser.add_argument("--anchor-constraints", action="store_true",
                        help="Use supervised, bounded anchor displacement transfer and protect initially accurate corners")
    parser.add_argument("--anchor-gate-threshold", type=float, default=0.,
                        help="Suppress smaller anchor transfer gates during validation and inference")
    parser.add_argument("--anchor-receiver-features", action="store_true",
                        help="Add receiver neighbor geometry and corner confidences to the anchor gate")
    parser.add_argument("--accurate-zero-threshold", type=float, default=0.,
                        help="Supervise zero anchor transfer if all four corners are within this fraction of the diagonal")
    parser.add_argument("--train-anchor-only", action="store_true",
                        help="Fine-tune only the anchor gate from --init-weights")
    parser.add_argument("--neighbor-weight", type=float, default=0.,
                        help="Weight of the supervised anatomical neighbor-center vector loss")
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--grid-size", type=int, default=40)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if (min(args.epochs, args.batch, args.width, args.layers, args.grid_size, args.limit or 1) < 1
            or args.limit == 0 or args.width % 8 or min(args.workers, args.seed) < 0
            or not math.isfinite(args.lr) or args.lr <= 0
            or not math.isfinite(args.hard_weight) or args.hard_weight < 1
            or not math.isfinite(args.neighbor_weight) or args.neighbor_weight < 0):
        parser.error("Use positive settings, a width divisible by 8, hard weight at least 1, and nonnegative neighbor weight")
    if args.cosine_lr and args.lr < 1e-5:
        parser.error("--cosine-lr needs an initial learning rate of at least 1e-5")
    if not 0 <= args.anchor_gate_threshold <= 1 or (args.anchor_gate_threshold and not args.anchor_constraints):
        parser.error("--anchor-gate-threshold must be in [0, 1] and requires --anchor-constraints when nonzero")
    if not 0 <= args.accurate_zero_threshold <= 1:
        parser.error("--accurate-zero-threshold must be in [0, 1]")
    if (args.anchor_receiver_features or args.accurate_zero_threshold or args.train_anchor_only) and not args.anchor_constraints:
        parser.error("Receiver features, zero targets and gate-only training require --anchor-constraints")
    if args.train_anchor_only and args.init_weights is None:
        parser.error("--train-anchor-only requires --init-weights")
    if any((args.output / filename).exists() for filename in ("metrics.jsonl", "best.pt", "last.pt")):
        parser.error("Choose a fresh output directory for this run")
    torch.manual_seed(args.seed)
    train = RefinementDataset(args.data, args.predictions, args.features, "train", args.limit, args.seed,
                              anchor_selection=args.anchor_selection)
    val = RefinementDataset(args.data, args.predictions, args.features, "val", args.limit, args.seed)
    if (train.channels, train.detector) != (val.channels, val.detector):
        parser.error("Train and validation must use the same feature format and YOLO checkpoint")
    device = torch.device(args.device)
    config = {"channels": train.channels, "width": args.width, "layers": args.layers, "grid_size": args.grid_size,
              "anchor_constraints": args.anchor_constraints, "anchor_gate_threshold": args.anchor_gate_threshold,
              "anchor_receiver_features": args.anchor_receiver_features}
    model = SpineRefiner(**config)
    if args.init_weights is not None:
        try:
            initialize_from_checkpoint(model, config, read_refiner_checkpoint(args.init_weights), train.detector)
        except (ValueError, RuntimeError) as error:
            parser.error(str(error))
    if args.train_anchor_only:
        model.requires_grad_(False)
        model.anchor_transfer.requires_grad_(True)
    model.to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)
    scheduler = None
    if args.cosine_lr:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs - 1), eta_min=1e-5)
    options = dict(batch_size=args.batch, num_workers=args.workers, pin_memory=device.type == "cuda",
                   persistent_workers=args.workers > 0)
    train_loader = DataLoader(train, shuffle=True, **options)
    val_loader = DataLoader(val, **options)
    print(json.dumps({"train_images": len(train), "val_images": len(val), "feature_channels": train.channels,
                      "model_parameters": sum(p.numel() for p in model.parameters()),
                      "trainable_parameters": sum(p.numel() for p in trainable),
                      "anchor_selection": args.anchor_selection, "anchor_gate_threshold": args.anchor_gate_threshold,
                      "anchor_receiver_features": args.anchor_receiver_features,
                      "accurate_zero_threshold": args.accurate_zero_threshold, "train_anchor_only": args.train_anchor_only,
                      "init_weights": str(args.init_weights) if args.init_weights else None,
                      "cosine_lr": args.cosine_lr}), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    with (args.output / "metrics.jsonl").open("w", encoding="utf-8") as log:
        for epoch in range(1, args.epochs + 1):
            train_error, *_ = run_epoch(model, train_loader, device, optimizer, args.hard_weight,
                                        f"train {epoch}", args.neighbor_weight,
                                        accurate_zero_threshold=args.accurate_zero_threshold,
                                        train_anchor_only=args.train_anchor_only)
            val_error, baseline, zero, condition_shift, neighbor_error, neighbor_baseline, pairs = run_epoch(
                model, val_loader, device, None, 1., f"val {epoch}", args.neighbor_weight
            )
            stats = {"epoch": epoch, "learning_rate": optimizer.param_groups[0]["lr"],
                     "train_mean_error_px": train_error, "val_mean_error_px": val_error,
                     "val_manual_only_px": baseline, "val_gain_px": baseline - val_error,
                     "val_neighbor_vector_error_px": neighbor_error,
                     "val_neighbor_manual_only_px": neighbor_baseline, "val_neighbor_pairs": pairs}
            if args.anchor_constraints:
                stats.update({"val_zero_edit_px": zero, "val_condition_gain_px": zero - val_error,
                              "val_condition_shift_px": condition_shift})
            print(json.dumps(stats), flush=True)
            log.write(json.dumps(stats) + "\n")
            log.flush()
            checkpoint = {"version": 2 if args.anchor_constraints else 1,
                          "architecture": "spine_refine", "state_dict": model.state_dict(),
                          "config": config, "metrics": stats, "hard_weight": args.hard_weight, "seed": args.seed,
                          "neighbor_weight": args.neighbor_weight,
                          "anchor_selection": args.anchor_selection, "initial_lr": args.lr, "cosine_lr": args.cosine_lr,
                          "accurate_zero_threshold": args.accurate_zero_threshold, "train_anchor_only": args.train_anchor_only,
                          "init_weights": str(args.init_weights) if args.init_weights else None,
                          "detector_sha256": train.detector}
            temporary = args.output / "checkpoint.tmp"
            torch.save(checkpoint, temporary)
            temporary.replace(args.output / "last.pt")
            if val_error < best:
                best = val_error
                torch.save(checkpoint, temporary)
                temporary.replace(args.output / "best.pt")
            if scheduler is not None and epoch < args.epochs:
                scheduler.step()


if __name__ == "__main__":
    main()
