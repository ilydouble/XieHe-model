"""AP corner YOLO Pose with coordinate prompts before the original pose head."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.models.yolo.pose import PoseTrainer
from ultralytics.nn.modules import Pose
from ultralytics.nn.tasks import PoseModel
from ultralytics.utils import LOGGER


class CoordinateFiLM(nn.Module):
    """Encode unordered [vertebra_id, corner_id, x, y] prompts per image."""

    def __init__(self, nc, nkpt, channels, hidden=32):
        super().__init__()
        self.nc = nc
        self.nkpt = nkpt
        self.channels = tuple(channels)
        self.encode = nn.Linear(nc + nkpt + 2, hidden)
        self.modulation = nn.Linear(hidden, 2 * sum(channels))
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, features, points, mask):
        # Mask before encoding so padding can never enter the pooled vector.
        points = points.masked_fill(~mask.unsqueeze(-1), 0)
        vertebra = F.one_hot(points[..., 0].long(), self.nc)
        corner = F.one_hot(points[..., 1].long(), self.nkpt)
        xy = 2 * points[..., 2:] - 1
        inputs = torch.cat((vertebra, corner, xy), dim=-1).to(self.encode.weight.dtype)
        encoded = F.silu(self.encode(inputs)).masked_fill(~mask.unsqueeze(-1), 0)
        pooled = encoded.sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1)
        modulation = self.modulation(pooled).masked_fill(~mask.any(dim=1, keepdim=True), 0)

        output = []
        for feature, scale_and_bias in zip(features, modulation.split([2 * c for c in self.channels], dim=1)):
            scale, bias = scale_and_bias.to(feature.dtype).chunk(2, dim=1)
            output.append(feature * (1 + scale[..., None, None]) + bias[..., None, None])
        return output


def sample_prompts(batch, max_points=3, dropout=0.2):
    """Draw visible labels from the final augmented, normalized keypoint tensor."""
    keypoints = batch["keypoints"]
    batch_size = batch["img"].shape[0]
    objects, corners, _ = keypoints.shape
    device = keypoints.device
    indices = batch["batch_idx"].view(objects, 1).expand(-1, corners).reshape(-1)
    vertebrae = batch["cls"].view(objects, 1).expand(-1, corners)
    corner_ids = torch.arange(corners, device=device).expand(objects, -1)
    xy = keypoints[..., :2]
    valid = (keypoints[..., 2] > 0) & ((xy >= 0) & (xy <= 1)).all(dim=-1)
    candidates = torch.cat((vertebrae[..., None], corner_ids[..., None], xy), dim=-1).reshape(-1, 4)

    # Include invalid padding so topk always has enough entries, even for empty labels.
    eligible = (torch.arange(batch_size, device=device)[:, None] == indices) & valid.reshape(-1)
    scores = torch.rand(eligible.shape, device=device).masked_fill(~eligible, -1)
    scores = F.pad(scores, (0, max_points), value=-1)
    candidates = F.pad(candidates, (0, 0, 0, max_points))
    scores, selected = scores.topk(max_points, dim=1)
    counts = torch.randint(1, max_points + 1, (batch_size, 1), device=device)
    keep = torch.rand((batch_size, 1), device=device) >= dropout
    mask = (scores >= 0) & (torch.arange(max_points, device=device) < counts) & keep
    return candidates[selected], mask


class ConditionPoseModel(PoseModel):
    """Use the standard YOLO graph and head; inject FiLM only into head inputs."""

    def __init__(self, base):
        nn.Module.__init__(self)
        head = base.model[-1]
        if not isinstance(head, Pose) or head.end2end:
            raise ValueError("Expected a standard YOLO11 Pose head")
        if base.model[0].conv.in_channels != 3 or tuple(head.kpt_shape) != (4, 3):
            raise ValueError("Checkpoint must use 3 input channels and four corner keypoints")

        # Preserve checkpoint modules as well as tensors. Rebuilding from the YAML
        # can change parameter-free layers when the checkpoint uses older defaults.
        self.model = deepcopy(base.model)
        self.yaml = deepcopy(base.yaml)
        self.save = list(base.save)
        self.names = dict(base.names)
        self.inplace = base.inplace
        self.end2end = head.end2end
        self.stride = self.model[-1].stride
        self.kpt_shape = head.kpt_shape
        channels = [branch[0].conv.in_channels for branch in head.cv4]
        self.film = deepcopy(base.film) if isinstance(base, ConditionPoseModel) else CoordinateFiLM(
            head.nc, head.kpt_shape[0], channels
        )
        self.train(base.training)

    def predict(self, x, profile=False, visualize=False, augment=False, embed=None, *, prompts=None):
        if prompts is None:
            return super().predict(x, profile=profile, visualize=visualize, augment=augment, embed=embed)
        if profile or visualize or augment or embed is not None:
            raise ValueError("Conditioned forward requires standard pose prediction")
        points, mask = prompts
        if points.ndim != 3 or points.shape[-1] != 4 or points.shape[:2] != mask.shape:
            raise ValueError("Expected prompt points [batch, points, 4] and a matching boolean mask")
        if points.shape[0] != x.shape[0] or mask.dtype != torch.bool:
            raise ValueError("Prompt batch size must match images and the mask must be boolean")

        saved = []
        for layer in self.model[:-1]:
            if layer.f != -1:
                x = saved[layer.f] if isinstance(layer.f, int) else [
                    x if i == -1 else saved[i] for i in layer.f
                ]
            x = layer(x)
            saved.append(x if layer.i in self.save else None)
        head = self.model[-1]
        features = [x if i == -1 else saved[i] for i in head.f]
        return head(self.film(features, points, mask))

    def loss(self, batch, preds=None):
        if preds is None and self.training:
            preds = self.predict(batch["img"], prompts=sample_prompts(batch))
        return super().loss(batch, preds)


class ConditionPoseTrainer(PoseTrainer):
    def __init__(self, *, overrides, fine_tune_yolo=False):
        self.fine_tune_yolo = fine_tune_yolo
        super().__init__(overrides=overrides)

    def get_model(self, cfg=None, weights=None, verbose=True):
        if weights is None:
            raise ValueError("Provide a matching pretrained AP corner checkpoint")
        if self.data["channels"] != 3 or list(self.data["kpt_shape"]) != [4, 3]:
            raise ValueError("AP corner training requires 3 image channels and kpt_shape [4, 3]")
        if weights.names != self.data["names"]:
            raise ValueError("Checkpoint classes must match the dataset's vertebra IDs and names")

        model = ConditionPoseModel(weights)
        if not self.fine_tune_yolo:
            # Ultralytics freezes these layers' parameters and BatchNorm statistics.
            self.args.freeze = len(model.model)
        extra = sum(parameter.numel() for parameter in model.film.parameters())
        LOGGER.info(f"AP coordinate FiLM: {extra:,} added parameters ({extra * 4 / 1024:.1f} KiB in FP32)")
        return model
