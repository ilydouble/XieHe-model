#!/usr/bin/env python3
"""Train a pairwise third-corner selector and score it on untouched test images."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from third_point import FORMAT_VERSION, ThirdPointRanker


def mean_cost(cost, indices):
    return cost.gather(1, indices[:, None]).mean().item()


def read_split(root, split):
    payload = torch.load(root / f"{split}.pt", map_location="cpu", weights_only=True)
    if (payload["version"], payload["split"]) != (FORMAT_VERSION, split):
        raise ValueError(f"{split}: incompatible third-point data")
    return payload


def train(train_rows, val_rows, epochs, seed):
    torch.manual_seed(seed)
    x, candidates, cost = (train_rows[k] for k in ("inputs", "candidates", "cost_px"))
    # Larger downstream differences matter more, with a cap to limit extreme cases.
    gap = (cost[:, 0] - cost[:, 1]).abs() / train_rows["diagonal_px"].float()
    importance = (gap / .002).clamp(max=5)
    target = (cost[:, 1] < cost[:, 0]).float()
    examples = TensorDataset(x, candidates, target, importance)
    loader = DataLoader(examples, batch_size=256, shuffle=True)
    ranker = ThirdPointRanker(x.mean(0), x.std(0).clamp(min=.005))
    optimizer = torch.optim.AdamW(ranker.parameters(), lr=.001, weight_decay=.01)
    best_state, best_epoch, best_error = None, 0, float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        ranker.train()
        for features, pair, labels, weights in loader:
            scores = ranker(features, pair)
            loss = (F.binary_cross_entropy_with_logits(scores[:, 1] - scores[:, 0], labels,
                                                       reduction="none") * weights).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        ranker.eval()
        with torch.no_grad():
            scores = ranker(val_rows["inputs"], val_rows["candidates"])
            error = mean_cost(val_rows["cost_px"], scores.argmax(1))
        history.append({"epoch": epoch, "validation_mean_error_px": error})
        if error < best_error:
            best_state = {name: tensor.clone() for name, tensor in ranker.state_dict().items()}
            best_epoch, best_error = epoch, error
        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch {epoch}/{epochs} validation {error:.3f} px", flush=True)
    ranker.load_state_dict(best_state)
    return ranker, best_epoch, history


def paired_interval(image_index, difference):
    sums = np.bincount(image_index, weights=difference)
    counts = np.bincount(image_index)
    present = np.flatnonzero(counts)
    rng = np.random.default_rng(20261204)
    bootstrap = rng.choice(present, size=(3000, len(present)))
    means = sums[bootstrap].sum(1) / counts[bootstrap].sum(1)
    return np.quantile(means, [.025, .975]).tolist()


@torch.no_grad()
def evaluate(ranker, rows):
    choices = ranker(rows["inputs"], rows["candidates"]).argmax(1)
    cost = rows["cost_px"]
    chosen = cost.gather(1, choices[:, None]).squeeze(1)
    random = cost.mean(1)
    oracle = cost.min(1).values
    confidence = cost.gather(1, rows["confidence"].argmin(1, keepdim=True)).squeeze(1)
    movement = cost.gather(1, rows["movement_px"].argmax(1, keepdim=True)).squeeze(1)
    methods = {
        "ranker": chosen, "uniform_random": random, "lowest_yolo_confidence": confidence,
        "largest_previous_movement": movement, "oracle": oracle,
    }
    results = {}
    for scope, mask in {
        "all_anchor_pairs": torch.ones(len(cost), dtype=torch.bool),
        "severe": rows["severe"],
        "after_two_largest_initial_errors": rows["hardest_two"],
        "severe_after_two_largest_initial_errors": rows["severe"] & rows["hardest_two"],
    }.items():
        if not mask.any():
            continue
        images = rows["image_index"][mask].numpy()
        results[scope] = {
            "images": len(np.unique(images)),
            "decisions": int(mask.sum()),
            "mean_remaining_error_px": {name: values[mask].mean().item() for name, values in methods.items()},
            "ranker_vs_random_delta_px": (chosen[mask] - random[mask]).mean().item(),
            "ranker_vs_random_ci95_px": paired_interval(images, (chosen[mask] - random[mask]).numpy()),
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4, help="PyTorch CPU threads for training")
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1:
        parser.error("--epochs and --threads must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    training = read_split(args.dataset, "train")
    validation = read_split(args.dataset, "val")
    test = read_split(args.dataset, "test")
    identity = {key: training[key] for key in ("corrector_sha256", "detector_sha256")}
    if any(data[key] != value for data in (validation, test) for key, value in identity.items()):
        raise ValueError("The three datasets must use the same frozen YOLO and LightCorrect checkpoints")
    ranker, epoch, history = train(training["rows"], validation["rows"], args.epochs, args.seed)
    temp_weights = args.output / "checkpoint.tmp"
    torch.save({"version": FORMAT_VERSION, **identity, "model": ranker.state_dict(), "epoch": epoch}, temp_weights)
    temp_weights.replace(args.output / "best.pt")
    report = {
        **identity,
        "seed": args.seed, "best_epoch": epoch, "history": history,
        "model_parameters": sum(parameter.numel() for parameter in ranker.parameters()),
        "coverage": {parts["split"]: parts["coverage"] | {
            "decisions": len(parts["rows"]["inputs"]), "severe_decisions": int(parts["rows"]["severe"].sum()),
        } for parts in (training, validation, test)},
        "validation": evaluate(ranker, validation["rows"]),
        "test": evaluate(ranker, test["rows"]),
    }
    report_path = args.output / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Selected epoch {epoch}", flush=True)
    for scope, result in report["test"].items():
        print(scope, {name: round(error, 3) for name, error in result["mean_remaining_error_px"].items()})


if __name__ == "__main__":
    main()
