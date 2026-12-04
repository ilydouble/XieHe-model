"""Full-image YOLO-feature decoder with gated center and shape residuals."""

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from refine_data import LEVELS, encode_predictions, image_geometry
from lightcorrect import Vertebra


@dataclass
class Refined:
    corners: torch.Tensor
    gate: torch.Tensor
    center_logits: torch.Tensor


class SpineRefiner(nn.Module):
    def __init__(self, channels, width=128, layers=3, grid_size=40):
        super().__init__()
        self.projections = nn.ModuleList(nn.Conv2d(c, width, 1) for c in channels)
        self.fuse = nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.GroupNorm(8, width), nn.SiLU())
        self.position = nn.Linear(2, width)
        self.level_embedding = nn.Embedding(LEVELS, width)
        self.geometry = nn.Sequential(nn.Linear(21, width), nn.LayerNorm(width), nn.SiLU())
        block = nn.TransformerDecoderLayer(width, nhead=4, dim_feedforward=width * 3, dropout=.1,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(block, num_layers=layers, norm=nn.LayerNorm(width))
        self.center_query = nn.Linear(width, width)
        self.displacement = nn.Linear(width + 2, 10)
        self.gate = nn.Linear(width, 1)
        nn.init.zeros_(self.displacement.weight)
        nn.init.zeros_(self.displacement.bias)
        nn.init.constant_(self.gate.bias, -1.)
        positions = (torch.arange(grid_size, dtype=torch.float32) + .5) / grid_size
        y, x = torch.meshgrid(positions, positions, indexing="ij")
        self.register_buffer("grid", torch.stack((x, y), dim=-1).flatten(0, 1), persistent=False)
        self.grid_size = grid_size

    def forward(self, pyramid, initial, geometry, present, padding):
        size = (self.grid_size, self.grid_size)
        maps = [F.interpolate(project(feature.float()), size=size, mode="bilinear", align_corners=False)
                for project, feature in zip(self.projections, pyramid, strict=True)]
        visual = self.fuse(torch.stack(maps).mean(0)).flatten(2).transpose(1, 2)
        memory = visual + self.position(self.grid)
        valid = ((self.grid >= padding[:, None]) & (self.grid <= 1 - padding[:, None])).all(dim=-1)
        # A very narrow crop can fall between all the discrete grid centers.
        nearest_center = (self.grid - .5).square().sum(-1).argmin()
        valid[:, nearest_center] |= ~valid.any(dim=1)
        queries = self.geometry(geometry) + self.level_embedding.weight
        hidden = self.decoder(queries, memory, tgt_key_padding_mask=~present, memory_key_padding_mask=~valid)
        logits = self.center_query(hidden) @ memory.transpose(1, 2) / math.sqrt(memory.shape[-1])
        logits = logits.masked_fill(~valid[:, None], torch.finfo(logits.dtype).min)
        coarse_center = logits.softmax(dim=-1) @ self.grid.to(logits.dtype)
        hint = coarse_center - initial.mean(dim=-2)
        motion = self.displacement(torch.cat((hidden, hint), dim=-1))
        translation = .25 * motion[..., :2].tanh().unsqueeze(-2)
        shape = .05 * motion[..., 2:].tanh().reshape(*geometry.shape[:2], 4, 2)
        shape = shape - shape.mean(dim=-2, keepdim=True)
        gate = self.gate(hidden)[..., 0]
        corners = initial + gate.sigmoid()[..., None, None] * (translation + shape)
        return Refined(corners, gate, logits)


def load_refiner(weights, device):
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    if checkpoint.get("version") != 1 or checkpoint.get("architecture") != "spine_refine":
        raise ValueError("Expected a checkpoint from 11-spine_refine/train.py")
    model = SpineRefiner(**checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint.get("detector_sha256")


@torch.inference_mode()
def apply_refiner(model, pyramid, predictions, shape, anchor, confirmed):
    inputs = encode_predictions(predictions, shape, anchor, confirmed)
    device = next(model.parameters()).device
    result = model(tuple(t[None].to(device) for t in pyramid),
                   *(inputs[name][None].to(device) for name in ("initial", "geometry", "present", "padding")))
    scale, padding = image_geometry(shape)
    points = (result.corners[0].cpu().numpy() - padding) * scale
    points = np.clip(points, 0, np.asarray(shape[::-1], dtype=np.float32))
    return {
        level: Vertebra(np.asarray(confirmed, dtype=np.float32).copy() if level == anchor else points[level],
                         state.confidence.copy(), np.full(4, level == anchor, dtype=bool))
        for level, state in predictions.items()
    }
