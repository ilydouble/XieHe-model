"""Full-image YOLO-feature decoder with gated center and shape residuals."""

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from refine_data import LEVELS, encode_predictions, image_geometry
from lightcorrect import Vertebra


RECEIVER_FEATURES = 5


def receiver_evidence(centers, confidence, present):
    """Describe each receiver using the original detections in anatomical order."""
    order = [*range(13), 19, *range(13, 19)]
    ordered = centers[:, order]
    detected = present[:, order]
    upper = ordered.roll(1, dims=1)
    lower = ordered.roll(-1, dims=1)
    above = detected.roll(1, dims=1)
    below = detected.roll(-1, dims=1)
    above[:, 0] = False
    below[:, -1] = False
    # T13 is optional. Connect T12 and L1 directly when T13 is absent.
    has_t13 = present[:, 19]
    lower[:, 12] = torch.where(has_t13[:, None], ordered[:, 13], ordered[:, 14])
    upper[:, 14] = torch.where(has_t13[:, None], ordered[:, 13], ordered[:, 12])
    below[:, 12] = has_t13 | present[:, 13]
    above[:, 14] = has_t13 | present[:, 12]
    both = detected & above & below

    to_upper = ordered - upper
    upper_gap = to_upper.norm(dim=-1)
    lower_gap = (lower - ordered).norm(dim=-1)
    gap_ratio = ((upper_gap + 1e-5) / (lower_gap + 1e-5)).log().clamp(-3, 3)
    axis = lower - upper
    cross = axis[..., 0] * to_upper[..., 1] - axis[..., 1] * to_upper[..., 0]
    deviation = (cross.abs() / axis.norm(dim=-1).clamp_min(1e-5)
                 / (.5 * (upper_gap + lower_gap)).clamp_min(1e-5)).clamp(max=2)
    geometry = torch.stack((gap_ratio.masked_fill(~both, 0), deviation.masked_fill(~both, 0), both), dim=-1)
    geometry = geometry[:, [*range(13), *range(14, 20), 13]]
    return torch.cat((geometry, confidence.mean(dim=-1, keepdim=True),
                      confidence.amin(dim=-1, keepdim=True)), dim=-1)


@dataclass
class Refined:
    corners: torch.Tensor
    gate: torch.Tensor
    center_logits: torch.Tensor
    anchor_gate: torch.Tensor | None = None
    anchor_shift: torch.Tensor | None = None


class SpineRefiner(nn.Module):
    def __init__(self, channels, width=128, layers=3, grid_size=40, anchor_constraints=False,
                 anchor_gate_threshold=0., anchor_receiver_features=False):
        super().__init__()
        if not 0 <= anchor_gate_threshold <= 1 or (anchor_gate_threshold and not anchor_constraints):
            raise ValueError("Anchor gate threshold must be in [0, 1] and requires anchor constraints when nonzero")
        self.anchor_gate_threshold = anchor_gate_threshold
        if anchor_receiver_features and not anchor_constraints:
            raise ValueError("Receiver features require anchor constraints")
        self.anchor_receiver_features = anchor_receiver_features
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
        self.anchor_transfer = None
        if anchor_constraints:
            gate_inputs = width + 4 + RECEIVER_FEATURES * anchor_receiver_features
            self.anchor_transfer = nn.Sequential(nn.Linear(gate_inputs, width // 2), nn.SiLU(),
                                                 nn.Linear(width // 2, 1))
            nn.init.zeros_(self.anchor_transfer[-1].weight)
            nn.init.constant_(self.anchor_transfer[-1].bias, -4.)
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
        base_geometry = geometry
        if self.anchor_transfer is not None:
            base_geometry = geometry.clone()
            base_geometry[..., 13:] = 0
        queries = self.geometry(base_geometry) + self.level_embedding.weight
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
        if self.anchor_transfer is not None:
            centers = initial.mean(dim=-2)
            anchor_center = (centers * geometry[..., 12:13]).sum(dim=1)
            shift = geometry[..., 13:].reshape(initial.shape).mean(dim=-2).sum(dim=1)
            shared = shift[:, None].expand_as(centers)
            relative = centers - (anchor_center[:, None] + shared)
            gate_inputs = [hidden, relative, 10 * shared]
            if self.anchor_receiver_features:
                gate_inputs.append(receiver_evidence(centers, geometry[..., 8:12], present))
            anchor_gate = self.anchor_transfer(torch.cat(gate_inputs, dim=-1))[..., 0]
            transfer = anchor_gate.sigmoid()
            if not self.training and self.anchor_gate_threshold:
                transfer = transfer.masked_fill(transfer < self.anchor_gate_threshold, 0.)
            corners = corners + transfer[..., None, None] * shared[..., None, :]
            return Refined(corners, gate, logits, anchor_gate, shift)
        return Refined(corners, gate, logits)


def anchor_transfer_loss(result, batch, complete, weight, accurate_zero_threshold=0.):
    shift = result.anchor_shift[:, None]
    shift_norm = shift.square().sum(dim=-1)
    eligible = complete & (shift_norm.sqrt() >= .002 * batch["diagonal_in_canvas"][:, None])
    if not eligible.any():
        return result.corners.new_zeros(())
    corner_delta = batch["truth"] - batch["initial"]
    center_delta = corner_delta.mean(dim=-2)
    target = ((center_delta * shift).sum(-1) / shift_norm.clamp_min(1e-8)).clamp(0, 1)
    if accurate_zero_threshold:
        accurate = corner_delta.norm(dim=-1).amax(dim=-1) <= accurate_zero_threshold * batch["diagonal_in_canvas"][:, None]
        target = target.masked_fill(accurate, 0.)
    loss = F.binary_cross_entropy_with_logits(result.anchor_gate[eligible], target[eligible], reduction="none")
    return (loss * weight[eligible]).sum() / weight[eligible].sum()


def neighbor_vector_residual(corners, batch):
    """Compare neighboring center vectors to the current image's annotated vectors."""
    geometry = batch["geometry"]
    anchor = geometry[..., 12].bool()
    center_shift = geometry[..., 13:].reshape_as(corners).mean(dim=-2)
    confirmed = batch["initial"].mean(dim=-2) + center_shift
    predicted = torch.where(anchor[..., None], confirmed, corners.mean(dim=-2))
    truth = torch.where(anchor[..., None], confirmed, batch["truth"].mean(dim=-2))
    complete = anchor | batch["visible"].all(dim=-1)

    start = torch.tensor([*range(18), 12, 19], device=corners.device)
    end = torch.tensor([*range(1, 19), 19, 13], device=corners.device)
    eligible = complete[:, start] & complete[:, end]
    # A labeled T13 (V19) sits between T12 (V12) and L1 (V13).
    eligible[:, 12] &= ~(anchor[:, 19] | batch["visible"][:, 19].any(dim=-1))
    return (predicted[:, end] - predicted[:, start]) - (truth[:, end] - truth[:, start]), eligible


def read_refiner_checkpoint(weights):
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    if checkpoint.get("version") not in (1, 2) or checkpoint.get("architecture") != "spine_refine":
        raise ValueError("Expected a checkpoint from 11-spine_refine/train.py")
    return checkpoint


def load_refiner(weights, device, *, anchor_gate_threshold=None):
    checkpoint = read_refiner_checkpoint(weights)
    config = checkpoint["config"].copy()
    if anchor_gate_threshold is not None:
        config["anchor_gate_threshold"] = anchor_gate_threshold
    model = SpineRefiner(**config)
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
