"""A local residual model for interactive correction of four vertebral corners."""

from dataclasses import dataclass

import cv2
import numpy as np
import torch
from torch import nn


CORNER_NAMES = ("top_left", "top_right", "bottom_right", "bottom_left")
CROP_SIZE = 96


@dataclass(frozen=True)
class Vertebra:
    xy: np.ndarray
    confidence: np.ndarray
    locked: np.ndarray


def interaction_input(image, state, index, target):
    """Build a square crop and normalized geometric input for one user edit."""
    points = np.vstack((state.xy, target))
    lower, upper = points.min(axis=0), points.max(axis=0)
    side = max(float((upper - lower).max()) * 1.8, 24.0)
    origin = (lower + upper - side) / 2
    scale = CROP_SIZE / side
    affine = np.column_stack((np.eye(2) * scale, -origin * scale))
    patch = cv2.warpAffine(image, affine, (CROP_SIZE, CROP_SIZE), borderMode=cv2.BORDER_REPLICATE)

    edited = np.eye(4, dtype=np.float32)[index]
    geometry = np.concatenate((
        ((state.xy - origin) / side).reshape(-1),
        state.confidence,
        state.locked,
        edited,
        (target - state.xy[index]) / side,
    )).astype(np.float32)
    return torch.from_numpy(patch[None]).float() / 255, torch.from_numpy(geometry), side


class LightCorrect(nn.Module):
    """Predict four local displacements from an image crop and the current state."""

    def __init__(self):
        super().__init__()
        self.image = nn.Sequential(
            nn.Conv2d(1, 16, 5, stride=2, padding=2), nn.SiLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(),
        )
        self.refine = nn.Sequential(nn.Linear(32 * 9 + 22, 64), nn.SiLU(), nn.Linear(64, 8))
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def forward(self, crop, geometry):
        return self.refine(torch.cat((self.image(crop), geometry), dim=1)).reshape(-1, 4, 2)


def load_model(weights, device):
    model = LightCorrect().to(device)
    checkpoint = torch.load(weights, map_location=device, weights_only=True)
    if checkpoint.get("version") != 1:
        raise ValueError("Expected a version 1 LightCorrect checkpoint")
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()


@torch.inference_mode()
def apply_edit(image, state, index, target, *, model=None, method="learned"):
    """Update one vertebra and lock the selected point, including re-edits."""
    if type(index) is not int or not 0 <= index < 4:
        raise ValueError("Corner index must be an integer in [0, 3]")
    target = np.asarray(target, dtype=np.float32)
    height, width = image.shape
    bound = np.array([width, height], dtype=np.float32)
    if target.shape != (2,) or not np.isfinite(target).all() or (target < 0).any() or (target > bound).any():
        raise ValueError("Edit must contain two finite coordinates inside the image")

    if method == "learned":
        if model is None:
            raise ValueError("Learned correction requires a LightCorrect model")
        crop, geometry, side = interaction_input(image, state, index, target)
        device = next(model.parameters()).device
        displacement = model(crop[None].to(device), geometry[None].to(device))[0].cpu().numpy() * side
    elif method == "translate":
        displacement = target - state.xy[index]
    elif method == "manual":
        displacement = np.zeros(2, dtype=np.float32)
    else:
        raise ValueError(f"Unknown correction method: {method}")

    locked = state.locked.copy()
    locked[index] = True
    xy = np.where(locked[:, None], state.xy, np.clip(state.xy + displacement, 0, bound))
    xy[index] = target
    return Vertebra(xy, state.confidence.copy(), locked)
