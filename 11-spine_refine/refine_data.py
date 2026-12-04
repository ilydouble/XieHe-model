"""Inputs shared by training and inference for full-image spine refinement."""

from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import Dataset

REPO = Path(__file__).resolve().parents[1]
sys.path.append(str(REPO / "10-lightcorrect"))

from data import read_cases
from spine_correct import anchor_choices, center_error, initial_predictions

LEVELS = 20


def worst_center_anchor(case, anchors):
    return max(anchors, key=lambda level: center_error(case.examples[level]))


def detector_digest(path):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_pyramid(path, shape):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    version = payload.get("version")
    if version == 1:
        pyramid = (payload["feature"],)
    elif version == 2:
        pyramid = tuple(payload["pyramid"])
    else:
        raise ValueError(f"Unexpected feature format: {path}")
    if tuple(payload["shape"]) != tuple(shape) or len(pyramid) not in (1, 3) or any(
        feature.ndim != 3 or not feature.is_floating_point() for feature in pyramid
    ):
        raise ValueError(f"Invalid YOLO feature cache: {path}")
    return pyramid, payload.get("detector_sha256")


def image_geometry(shape):
    height, width = shape
    scale = float(max(shape))
    padding = (1 - np.array([width, height], dtype=np.float32) / scale) / 2
    return scale, padding


def encode_predictions(predictions, shape, anchor, confirmed):
    if anchor not in predictions:
        raise ValueError(f"No original YOLO prediction for V{anchor}")
    if any(not 0 <= level < LEVELS or state.locked.any() for level, state in predictions.items()):
        raise ValueError("Expected the original AP YOLO predictions with native IDs V0–V19")
    confirmed = np.asarray(confirmed, dtype=np.float32)
    if (confirmed.shape != (4, 2) or not np.isfinite(confirmed).all()
            or (confirmed < 0).any() or (confirmed > np.asarray(shape[::-1])).any()):
        raise ValueError("A confirmed vertebra needs four finite (x, y) coordinates inside the image")
    scale, padding = image_geometry(shape)
    points = np.zeros((LEVELS, 4, 2), dtype=np.float32)
    geometry = np.zeros((LEVELS, 21), dtype=np.float32)
    present = np.zeros(LEVELS, dtype=bool)
    for level, state in predictions.items():
        present[level] = True
        points[level] = state.xy / scale + padding
        geometry[level, :8] = points[level].flatten()
        geometry[level, 8:12] = state.confidence
    geometry[anchor, 12] = 1
    geometry[anchor, 13:] = ((confirmed - predictions[anchor].xy) / scale).flatten()
    return {
        "initial": torch.from_numpy(points), "geometry": torch.from_numpy(geometry),
        "present": torch.from_numpy(present), "padding": torch.from_numpy(padding),
    }


class RefinementDataset(Dataset):
    """Simulate one confirmed whole level using the original YOLO detection errors."""

    def __init__(self, data, predictions, features, split, limit, seed, anchor_selection="random"):
        self.features = features / split
        cases, self.coverage = read_cases(data, predictions, split, limit, feature_dir=self.features, progress=True)
        self.items = [(case, anchors) for case in cases if (anchors := anchor_choices(case))]
        if not self.items:
            raise ValueError(f"{split}: no image has a complete anchor and another supervised vertebra")
        self.training = split == "train"
        self.anchor_selection = anchor_selection
        self.seed = seed
        case = self.items[0][0]
        pyramid, self.detector = load_pyramid(self.features / f"{case.image.stem}.pt", case.shape)
        self.channels = tuple(x.shape[0] for x in pyramid)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        case, anchors = self.items[index]
        if self.training and self.anchor_selection == "mixed" and torch.rand(()).item() < .30:
            anchor = worst_center_anchor(case, anchors)
        elif self.training:
            anchor = anchors[torch.randint(len(anchors), ()).item()]
        else:
            anchor = int(np.random.default_rng((self.seed, index)).choice(anchors))
        pyramid, detector = load_pyramid(self.features / f"{case.image.stem}.pt", case.shape)
        if detector != self.detector or tuple(x.shape[0] for x in pyramid) != self.channels:
            raise ValueError(f"Inconsistent feature cache for {case.image.name}")
        point = encode_predictions(initial_predictions(case), case.shape, anchor, case.examples[anchor].truth)
        scale, padding = image_geometry(case.shape)
        truth = np.zeros((LEVELS, 4, 2), dtype=np.float32)
        visible = np.zeros((LEVELS, 4), dtype=bool)
        for level, example in case.examples.items():
            if level != anchor:
                truth[level] = example.truth / scale + padding
                visible[level] = example.visible
        return point | {
            "pyramid": pyramid, "truth": torch.from_numpy(truth), "visible": torch.from_numpy(visible),
            "scale": np.float32(scale), "diagonal_in_canvas": np.float32(np.hypot(*case.shape) / scale),
        }
