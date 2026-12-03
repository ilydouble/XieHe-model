"""Rank the two remaining corners after a vertebra has two confirmed anchors."""

import hashlib

import numpy as np
import torch
from torch import nn

from yolo_features import feature_input


FORMAT_VERSION = 1


def checkpoint_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@torch.inference_mode()
def third_point_input(context, initial, anchors, corrector):
    """Build selector features using only the original prediction and two confirmed coordinates."""
    if len(anchors) != 2 or any(type(index) is not int or not 0 <= index < 4 for index in anchors):
        raise ValueError("Third-point recommendation needs exactly two confirmed corner indices")
    if initial.locked.any():
        raise ValueError("Expected the original YOLO prediction before manual edits")
    device = next(corrector.parameters()).device
    bound = np.asarray(context.shape[::-1], dtype=np.float32)
    manual = np.zeros(4, dtype=bool)
    confirmed = initial.xy.copy()
    for index, value in anchors.items():
        point = np.asarray(value, dtype=np.float32)
        if point.shape != (2,) or not np.isfinite(point).all() or (point < 0).any() or (point > bound).any():
            raise ValueError("Confirmed corner must be a finite coordinate inside the image")
        manual[index] = True
        confirmed[index] = point
    crop, geometry, side = feature_input(context, initial, confirmed, manual)
    geometry = geometry.to(device)
    local = corrector.image(crop[None].to(device))[0]
    hidden = corrector.refine[:-1](torch.cat((local, geometry)))
    offset = corrector.refine[-1](hidden).reshape(4, 2).cpu().numpy() * side
    current = np.clip(initial.xy + offset, 0, bound)
    current[manual] = confirmed[manual]
    movement = torch.from_numpy(((current - initial.xy) / side).reshape(-1)).to(device)
    vectors = torch.cat((hidden, geometry, movement))
    return vectors.cpu().numpy(), np.flatnonzero(~manual), current


class ThirdPointRanker(nn.Module):
    """Score each candidate action using the same two-anchor input."""

    def __init__(self, center, scale):
        super().__init__()
        self.register_buffer("center", center)
        self.register_buffer("scale", scale)
        self.network = nn.Sequential(nn.Linear(len(center), 48), nn.SiLU(), nn.Linear(48, 4))

    def forward(self, inputs, candidates):
        values = (inputs - self.center) / self.scale
        return self.network(values.clamp(-10, 10)).gather(1, candidates)


def load_third_point_model(path, corrector_path, detector_path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (checkpoint["version"] != FORMAT_VERSION
            or checkpoint["corrector_sha256"] != checkpoint_digest(corrector_path)
            or checkpoint["detector_sha256"] != checkpoint_digest(detector_path)):
        raise ValueError("Third-point ranker requires the YOLO and LightCorrect checkpoints used to generate its data")
    state = checkpoint["model"]
    model = ThirdPointRanker(state["center"], state["scale"])
    model.load_state_dict(state)
    return model.eval()


@torch.inference_mode()
def recommend_third_point(context, initial, anchors, corrector, ranker):
    inputs, candidates, _ = third_point_input(context, initial, anchors, corrector)
    device = ranker.center.device
    scores = ranker(torch.from_numpy(inputs[None]).to(device), torch.from_numpy(candidates[None]).to(device))
    return int(candidates[scores.argmax().item()])
