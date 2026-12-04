"""Local correction head over frozen YOLO pose-head input features."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from lightcorrect import Vertebra


GRID_SIZE = 8


@dataclass(frozen=True)
class ImageFeatures:
    feature: torch.Tensor
    shape: tuple[int, int]
    imgsz: int


def load_features(path, shape=None, *, dtype=torch.float32):
    data = torch.load(path, map_location="cpu", weights_only=True)
    feature = data["feature"]
    source_shape = tuple(data["shape"])
    if (data.get("version") != 1 or feature.ndim != 3 or not feature.is_floating_point()
            or len(source_shape) != 2 or min(source_shape) < 1 or data["imgsz"] < 1):
        raise ValueError(f"{path}: invalid YOLO P3 feature cache")
    if shape is not None and source_shape != tuple(shape):
        raise ValueError(f"{path}: feature cache image dimensions do not match the prediction")
    return ImageFeatures(feature.to(dtype=dtype), source_shape, data["imgsz"])


def feature_input(context, state, corrected, manual):
    """Crop using only the current prediction and the coordinates confirmed by the user."""
    points = np.vstack((state.xy, corrected[manual]))
    lower, upper = points.min(axis=0), points.max(axis=0)
    side = max(float((upper - lower).max()) * 1.8, 24.)
    origin = (lower + upper - side) / 2
    height, width = context.shape
    gain = context.imgsz / max(height, width)
    left = round((context.imgsz - round(width * gain)) / 2 - .1)
    top = round((context.imgsz - round(height * gain)) / 2 - .1)
    offset = torch.arange(GRID_SIZE, dtype=torch.float32) + .5
    coords = torch.stack(torch.meshgrid(offset, offset, indexing="xy"), dim=-1)
    coords = coords * (side / GRID_SIZE) + torch.from_numpy(origin)
    grid = 2 * (coords.float() * gain + torch.tensor([left, top])) / context.imgsz - 1
    crop = F.grid_sample(context.feature[None], grid[None], align_corners=False)[0]

    displacement = np.zeros((4, 2), dtype=np.float32)
    displacement[manual] = (corrected[manual] - state.xy[manual]) / side
    geometry = np.concatenate((
        ((state.xy - origin) / side).reshape(-1), state.confidence,
        manual, displacement.reshape(-1),
    )).astype(np.float32)
    return crop, torch.from_numpy(geometry), side


class YoloFeatureCorrect(nn.Module):
    """Regress four offsets with a local convolutional head and explicit anchor geometry."""

    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.image = nn.Sequential(
            nn.Conv2d(channels, 32, 1), nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(),
        )
        self.refine = nn.Sequential(nn.Linear(32 * 9 + 24, 64), nn.SiLU(), nn.Linear(64, 8))
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def forward(self, crop, geometry):
        return self.refine(torch.cat((self.image(crop), geometry), dim=1)).reshape(-1, 4, 2)


def load_feature_model(weights, device):
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    if checkpoint.get("version") != 2:
        raise ValueError("Expected a version 2 YOLO-feature LightCorrect checkpoint")
    model = YoloFeatureCorrect(checkpoint["feature_channels"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()


@torch.inference_mode()
def apply_feature_edits(context, state, edits, *, model=None, method="learned"):
    """Make all provided edits known simultaneously, then predict the remaining displacements."""
    manual = state.locked.copy()
    corrected = state.xy.copy()
    bound = np.array(context.shape[::-1], dtype=np.float32)
    for index, xy in edits.items():
        xy = np.asarray(xy, dtype=np.float32)
        if (type(index) is not int or not 0 <= index < 4 or xy.shape != (2,)
                or not np.isfinite(xy).all() or (xy < 0).any() or (xy > bound).any()):
            raise ValueError("Each edit needs a corner index in [0, 3] and two coordinates inside the image")
        corrected[index] = xy
        manual[index] = True
    if not edits or manual.all():
        return Vertebra(corrected, state.confidence.copy(), manual)
    if method == "learned":
        if model is None:
            raise ValueError("Learned correction requires a YOLO-feature model")
        crop, geometry, side = feature_input(context, state, corrected, manual)
        device = next(model.parameters()).device
        displacement = model(crop[None].to(device), geometry[None].to(device))[0].cpu().numpy() * side
    elif method == "translate":
        displacement = (corrected[list(edits)] - state.xy[list(edits)]).mean(axis=0)
    elif method == "manual":
        displacement = np.zeros(2, dtype=np.float32)
    else:
        raise ValueError(f"Unknown correction method: {method}")
    corrected[~manual] = np.clip(state.xy + displacement, 0, bound)[~manual]
    return Vertebra(corrected, state.confidence.copy(), manual)
