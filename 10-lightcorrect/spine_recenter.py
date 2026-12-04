"""Two-stage cross-vertebra correction with differentiable local P3 resampling."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from spine_correct import SpineInteractionDataset, initial_predictions, validated_anchor
from yolo_features import load_features


RECENTER_VERSION = 4


def recenter_input(context, predictions, level, confirmed):
    confirmed = validated_anchor(context, predictions, level, confirmed)
    labels = sorted(predictions)
    diagonal = float(np.hypot(*context.shape))
    height, width = context.shape
    gain = context.imgsz / max(context.shape)
    left = round((context.imgsz - round(width * gain)) / 2 - .1)
    top = round((context.imgsz - round(height * gain)) / 2 - .1)
    initial = np.stack([predictions[key].xy for key in labels])
    sides = np.maximum(np.ptp(initial, axis=1).max(axis=-1) * 1.8, 24.)
    data = {
        "feature": context.feature,
        "initial": torch.from_numpy(initial / diagonal),
        "confidence": torch.from_numpy(np.stack([predictions[key].confidence for key in labels])),
        "sides": torch.from_numpy(sides / diagonal),
        "levels": torch.tensor(labels, dtype=torch.float32) / 20,
        "anchor": torch.tensor([key == level for key in labels]),
        "anchor_shift": torch.from_numpy((confirmed - predictions[level].xy).mean(axis=0) / diagonal),
        "bounds": torch.tensor([width / diagonal, height / diagonal], dtype=torch.float32),
        "transform": torch.tensor([diagonal * gain / context.imgsz, left / context.imgsz, top / context.imgsz],
                                  dtype=torch.float32),
        "diagonal": torch.tensor(diagonal, dtype=torch.float32),
    }
    return labels, data


@dataclass
class Recentered:
    corners: torch.Tensor
    coarse_centers: torch.Tensor
    anchor_logit: torch.Tensor


class RecenteredSpineCorrect(nn.Module):
    """Transfer an anchor shift, recenter the crop, then refine local corners."""

    def __init__(self, channels):
        super().__init__()
        width = 128
        self.project = nn.Conv2d(channels, 32, 1, bias=False)
        self.roi = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
                                 nn.AdaptiveAvgPool2d(5), nn.Flatten())
        self.tokens = nn.Sequential(nn.Linear(32 * 25 + 18, width), nn.SiLU())
        layer = nn.TransformerEncoderLayer(width, 4, dim_feedforward=256, batch_first=True,
                                          activation="gelu", norm_first=True)
        self.interaction = nn.TransformerEncoder(layer, num_layers=3, norm=nn.LayerNorm(width),
                                                 enable_nested_tensor=False)
        self.anchor_transfer = nn.Sequential(nn.Linear(width + 4, 64), nn.SiLU(), nn.Linear(64, 1))
        self.geometry = nn.Linear(width, 2)
        self.local_gate = nn.Linear(width, 1)
        self.fine = nn.Sequential(nn.Linear(32 * 25 + width + 2, width), nn.SiLU(), nn.Linear(width, 8))
        for head in (self.anchor_transfer[-1], self.geometry, self.fine[-1]):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        nn.init.constant_(self.anchor_transfer[-1].bias, -4.)
        grid = (torch.arange(8, dtype=torch.float32) + .5) / 8 - .5
        y, x = torch.meshgrid(grid, grid, indexing="ij")
        self.register_buffer("sample_grid", torch.stack((x, y), -1), persistent=False)

    def sample_rois(self, feature, centers, sides, transform):
        points = centers[:, :, None, None] + sides[:, :, None, None, None] * self.sample_grid
        points = points * transform[:, None, None, None, :1] + transform[:, None, None, None, 1:]
        batch, levels = centers.shape[:2]
        crops = F.grid_sample(feature, (2 * points - 1).reshape(batch, levels * 8, 8, 2), align_corners=False)
        crops = crops.reshape(batch, feature.shape[1], levels, 8, 8).transpose(1, 2)
        return self.roi(crops.flatten(0, 1)).reshape(batch, levels, -1)

    def forward(self, data):
        initial, sides, present = data["initial"], data["sides"], data["present"]
        centers = initial.mean(dim=-2)
        shape = (initial - centers[..., None, :]) / sides.clamp_min(1e-6)[..., None, None]
        anchor = data["anchor"][..., None]
        origin = (centers * anchor).sum(dim=1, keepdim=True)
        relative = centers - origin
        geometry = torch.cat((shape.flatten(2), data["confidence"], centers, relative,
                              data["levels"][..., None], anchor), dim=-1)
        feature = self.project(data["feature"].float())
        local = self.sample_rois(feature, centers, sides, data["transform"])
        hidden = self.interaction(self.tokens(torch.cat((local, geometry), dim=-1)),
                                  src_key_padding_mask=~present)

        shift = data["anchor_shift"][:, None].expand_as(centers)
        anchor_logit = self.anchor_transfer(torch.cat((hidden, relative - shift, 10 * shift), dim=-1))[..., 0]
        local_gate = self.local_gate(hidden).sigmoid()
        coarse_delta = anchor_logit.sigmoid()[..., None] * shift + local_gate * .05 * self.geometry(hidden).tanh()
        coarse_centers = centers + coarse_delta
        sampling_centers = torch.minimum(coarse_centers.clamp_min(0), data["bounds"][:, None])
        resampled = self.sample_rois(feature, sampling_centers, sides, data["transform"])
        fine = self.fine(torch.cat((resampled, hidden, 10 * coarse_delta), dim=-1)).reshape_as(initial).tanh()
        fine = fine * (.25 * sides)[..., None, None]
        corners = initial + coarse_delta[..., None, :] + local_gate[..., None] * fine
        return Recentered(corners, coarse_centers, anchor_logit)

    def predict_offsets(self, context, predictions, level, confirmed):
        levels, data = recenter_input(context, predictions, level, confirmed)
        device = next(self.parameters()).device
        data["present"] = torch.ones(len(levels), dtype=torch.bool)
        batch = {name: value[None].to(device) for name, value in data.items()}
        result = self(batch)
        delta = (result.corners - batch["initial"])[0] * batch["diagonal"][0]
        return levels, delta.cpu().numpy()


class RecenteredSpineDataset(SpineInteractionDataset):
    def context(self, case):
        return load_features(self.features / f"{case.image.stem}.pt", case.shape, dtype=torch.float16)

    def __getitem__(self, index):
        case, anchor = self.case_and_anchor(index)
        context = self.context(case)
        labels, data = recenter_input(context, initial_predictions(case), anchor, case.examples[anchor].truth)
        truth = np.zeros((len(labels), 4, 2), dtype=np.float32)
        visible = np.zeros((len(labels), 4), dtype=bool)
        for i, level in enumerate(labels):
            if level != anchor and level in case.examples:
                example = case.examples[level]
                truth[i] = example.truth / float(data["diagonal"])
                visible[i] = example.visible
        return data | {"truth": torch.from_numpy(truth), "visible": torch.from_numpy(visible)}


def collate_recentered(items):
    sizes = torch.tensor([len(item["initial"]) for item in items])
    present = torch.arange(int(sizes.max()))[None] < sizes[:, None]
    per_image = {"feature", "transform", "bounds", "anchor_shift", "diagonal"}
    batch = {}
    for key in items[0]:
        values = [item[key] for item in items]
        batch[key] = torch.stack(values) if key in per_image else nn.utils.rnn.pad_sequence(values, batch_first=True)
    return batch | {"present": present}


def recenter_loss(result, batch, hard_weight, hard_threshold):
    visible = batch["visible"]
    initial, truth = batch["initial"], batch["truth"]
    error_before = (truth - initial).norm(dim=-1).masked_fill(~visible, 0)
    severe = error_before.amax(dim=-1) >= hard_threshold
    weights = torch.where(severe, hard_weight, 1.)
    residual = 100 * (result.corners - truth)[visible]
    corner_weights = weights[..., None].expand_as(visible)[visible]
    loss = F.smooth_l1_loss(residual, torch.zeros_like(residual), reduction="none").mean(-1)
    total = (loss * corner_weights).sum() / corner_weights.sum()

    complete = visible.all(dim=-1)
    if complete.any():
        centers = truth.mean(dim=-2)
        coarse_error = 100 * (result.coarse_centers - centers)[complete]
        coarse_loss = F.smooth_l1_loss(coarse_error, torch.zeros_like(coarse_error), reduction="none").mean(-1)
        total = total + .25 * (coarse_loss * weights[complete]).sum() / weights[complete].sum()
        shift = batch["anchor_shift"][:, None]
        squared = shift.square().sum(dim=-1)
        useful = complete & (squared >= .002**2)
        if useful.any():
            target_delta = centers - initial.mean(dim=-2)
            target = ((target_delta * shift).sum(dim=-1) / squared.clamp_min(1e-8)).clamp(0, 1)
            gate_loss = F.binary_cross_entropy_with_logits(result.anchor_logit[useful], target[useful], reduction="none")
            total = total + .15 * (gate_loss * weights[useful]).sum() / weights[useful].sum()

    accurate = visible & (error_before <= .003)
    if accurate.any():
        after = (result.corners[accurate] - truth[accurate]).norm(dim=-1)
        increase = (after - error_before[accurate] - .0005).clamp_min(0)
        total = total + .25 * (100 * increase).mean()
    return total


def run_recenter_epoch(model, loader, device, optimizer=None, *, progress_label, hard_weight, hard_threshold):
    model.train(optimizer is not None)
    sums = torch.zeros(2)
    count = 0
    with torch.set_grad_enabled(optimizer is not None):
        for step, batch in enumerate(loader, 1):
            batch = {key: tensor.to(device) for key, tensor in batch.items()}
            result = model(batch)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                recenter_loss(result, batch, hard_weight, hard_threshold).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
            with torch.no_grad():
                visible = batch["visible"]
                points = torch.minimum(result.corners.clamp_min(0), batch["bounds"][:, None, None])
                weight = batch["diagonal"][:, None, None]
                after = (points - batch["truth"]).norm(dim=-1) * weight
                before = (batch["initial"] - batch["truth"]).norm(dim=-1) * weight
                sums += torch.stack((after[visible].sum(), before[visible].sum())).cpu()
                count += int(visible.sum())
            if step == 1 or step % 25 == 0 or step == len(loader):
                print(f"[{progress_label}] {step}/{len(loader)} batches, model {sums[0] / count:.3f} px, "
                      f"manual only {sums[1] / count:.3f} px", flush=True)
    return (sums / count).tolist()
