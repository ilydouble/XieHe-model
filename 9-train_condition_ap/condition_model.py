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


def sample_prompts(
    batch,
    max_points=3,
    dropout=0.2,
    whole_vertebra_probability=0.0,
    variable_probability=0.0,
    max_variable_points=80,
):
    """Draw visible labels from the final augmented, normalized keypoint tensor."""
    keypoints = batch["keypoints"]
    batch_size = batch["img"].shape[0]
    objects, corners, _ = keypoints.shape
    device = keypoints.device
    in_image = torch.arange(batch_size, device=device)[:, None] == batch["batch_idx"].reshape(-1)
    vertebrae = batch["cls"].view(objects, 1).expand(-1, corners)
    corner_ids = torch.arange(corners, device=device).expand(objects, -1)
    xy = keypoints[..., :2]
    valid = (keypoints[..., 2] > 0) & ((xy >= 0) & (xy <= 1)).all(dim=-1)
    candidates = torch.cat((vertebrae[..., None], corner_ids[..., None], xy), dim=-1)

    # Include invalid padding so topk always has enough entries, even for empty labels.
    eligible = (in_image[..., None] & valid).flatten(1)
    capacity = max_points
    if variable_probability:
        capacity = max(max_points, min(max_variable_points, eligible.shape[1]))
    scores = torch.rand(eligible.shape, device=device).masked_fill(~eligible, -1)
    scores = F.pad(scores, (0, capacity), value=-1)
    padded_points = F.pad(candidates.reshape(-1, 4), (0, 0, 0, capacity))
    scores, selected = scores.topk(capacity, dim=1)
    counts = torch.randint(1, max_points + 1, (batch_size, 1), device=device)
    policy = torch.rand((batch_size, 1), device=device)
    whole_end = dropout + whole_vertebra_probability
    if variable_probability:
        # Keep at least one labeled point out of the variable-size prompt.
        upper = (eligible.sum(dim=1, keepdim=True) - 1).clamp(max=capacity)
        use_variable = (policy >= whole_end) & (policy < whole_end + variable_probability) & (upper >= 3)
        random_counts = 3 + (torch.rand_like(policy) * (upper - 2).clamp_min(1)).long()
        counts = torch.where(use_variable, random_counts, counts)
    mask = (scores >= 0) & (torch.arange(capacity, device=device) < counts) & (policy >= dropout)
    points = padded_points[selected]
    if not whole_vertebra_probability:
        return points, mask

    complete = in_image & valid.all(dim=1)
    vertebra_scores = torch.rand(complete.shape, device=device).masked_fill(~complete, -1)
    best_score, vertebra_index = F.pad(vertebra_scores, (0, 1), value=-1).max(dim=1, keepdim=True)
    use_whole = (policy >= dropout) & (policy < whole_end) & (best_score >= 0)
    whole = F.pad(candidates, (0, 0, 0, 0, 0, 1))[vertebra_index.squeeze(1)]

    # If a crop contains no complete vertebra, fall back to the visible sparse points.
    width = max(corners, capacity)
    points = F.pad(points, (0, 0, 0, width - capacity))
    mask = F.pad(mask, (0, width - capacity))
    whole = F.pad(whole, (0, 0, 0, width - corners))
    whole_mask = torch.arange(width, device=device) < corners
    return torch.where(use_whole[..., None], whole, points), torch.where(use_whole, whole_mask, mask)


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
            prompts = sample_prompts(batch, **getattr(self, "prompt_mix", {}))
            preds = self.predict(batch["img"], prompts=prompts)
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


class StagedConditionPoseTrainer(ConditionPoseTrainer):
    """Use phase-specific prompt sampling and optimizer groups."""

    def __init__(self, *, overrides, film_lr, yolo_lr=None, variable_probability=0.15, max_variable_points=None):
        self.film_lr = film_lr
        self.yolo_lr = yolo_lr
        self.variable_probability = variable_probability
        self.max_variable_points = max_variable_points
        super().__init__(overrides=overrides, fine_tune_yolo=yolo_lr is not None)

    def get_model(self, cfg=None, weights=None, verbose=True):
        if self.yolo_lr is not None and not isinstance(weights, ConditionPoseModel):
            raise ValueError("Joint fine-tuning requires a conditioned stage-one checkpoint")
        model = super().get_model(cfg, weights, verbose)
        if self.yolo_lr is not None:
            # Preserve the original two-to-one balance of single-vertebra and sparse prompts.
            whole_probability = (0.6 - self.variable_probability) * (2 / 3)
            point_limit = self.max_variable_points or model.film.nc * model.film.nkpt
            model.prompt_mix = dict(
                max_points=2, dropout=0.4, whole_vertebra_probability=whole_probability,
                variable_probability=self.variable_probability, max_variable_points=point_limit,
            )
            LOGGER.info(
                f"Stage 2 prompt mix: empty=40%, sparse={0.6 - self.variable_probability - whole_probability:.1%}, "
                f"single vertebra={whole_probability:.1%}, variable count={self.variable_probability:.1%} "
                f"(up to {point_limit} points, keeping one visible point unprompted in variable-count mode)"
            )
        return model

    def build_optimizer(self, model, name="AdamW", lr=0.001, momentum=0.9, decay=0.0, iterations=1e5):
        groups = []
        if self.yolo_lr is not None:
            groups.append({
                "name": "yolo", "lr": self.yolo_lr,
                "params": [p for p in model.model.parameters() if p.requires_grad],
            })
        groups.append({
            "name": "film", "lr": self.film_lr,
            "params": [p for p in model.film.parameters() if p.requires_grad],
        })
        LOGGER.info("AdamW learning rates: " + ", ".join(f'{g["name"]}={g["lr"]:g}' for g in groups))
        return torch.optim.AdamW(groups, betas=(momentum, 0.999), weight_decay=decay)
