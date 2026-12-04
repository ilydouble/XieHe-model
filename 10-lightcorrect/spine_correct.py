"""Propagate one fully confirmed vertebra to the other detections in an AP image."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

from lightcorrect import Vertebra
from yolo_features import feature_input, load_features


SPINE_VERSION = 3


def validated_anchor(context, predictions, level, confirmed):
    if level not in predictions:
        raise ValueError(f"No initial detection for vertebra ID {level}")
    if any(state.locked.any() for state in predictions.values()):
        raise ValueError("Cross-vertebra correction needs the original YOLO predictions before edits")
    bound = np.asarray(context.shape[::-1], dtype=np.float32)
    confirmed = np.asarray(confirmed, dtype=np.float32)
    if (confirmed.shape != (4, 2) or not np.isfinite(confirmed).all()
            or (confirmed < 0).any() or (confirmed > bound).any()):
        raise ValueError("A confirmed vertebra needs four finite (x, y) coordinates inside the image")
    return confirmed


def spine_input(context, predictions, level, confirmed):
    """Encode the original detections and one complete, manually supplied vertebra."""
    confirmed = validated_anchor(context, predictions, level, confirmed)
    levels = sorted(predictions)
    diagonal = float(np.hypot(*context.shape))
    rows = []
    for label in levels:
        initial = predictions[label]
        locked = np.full(4, label == level)
        crop, geometry, side = feature_input(context, initial, confirmed if label == level else initial.xy, locked)
        center = initial.xy.mean(axis=0) / diagonal
        location = torch.tensor([center[0], center[1], np.log(side / diagonal), label / 20], dtype=torch.float32)
        rows.append((crop, torch.cat((geometry, location)), torch.tensor(side, dtype=torch.float32)))
    return levels, tuple(torch.stack(values) for values in zip(*rows))


class SpineFeatureCorrect(nn.Module):
    """Use local P3 image features and attention across the detected vertebrae."""

    def __init__(self, channels):
        super().__init__()
        self.image = nn.Sequential(
            nn.Conv2d(channels, 32, 1), nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(),
        )
        self.embedding = nn.Sequential(nn.Linear(32 * 9 + 28, 64), nn.SiLU())
        self.context = nn.TransformerEncoderLayer(64, 4, dim_feedforward=128, batch_first=True,
                                                  activation="gelu", norm_first=True)
        self.output = nn.Linear(64, 8)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, crops, geometry, present):
        local = self.image(crops.flatten(0, 1)).reshape(*present.shape, -1)
        tokens = self.embedding(torch.cat((local, geometry), dim=-1))
        return self.output(self.context(tokens, src_key_padding_mask=~present)).reshape(*present.shape, 4, 2)


def load_spine_model(weights, device):
    from spine_recenter import RECENTER_VERSION, RecenteredSpineCorrect

    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    models = {SPINE_VERSION: SpineFeatureCorrect, RECENTER_VERSION: RecenteredSpineCorrect}
    builder = models.get(checkpoint.get("version"))
    if builder is None:
        raise ValueError("Expected a cross-vertebra LightCorrect checkpoint trained with --whole-vertebra")
    model = builder(checkpoint["feature_channels"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()


@torch.inference_mode()
def apply_vertebra_edit(context, predictions, level, confirmed, model):
    predict_offsets = getattr(model, "predict_offsets", None)
    if predict_offsets is None:
        levels, (crop, geometry, side) = spine_input(context, predictions, level, confirmed)
        present = torch.ones((1, len(levels)), dtype=torch.bool)
        device = next(model.parameters()).device
        offset = model(crop[None].to(device), geometry[None].to(device), present.to(device))[0].cpu()
        delta = (offset * side[:, None, None]).numpy()
    else:
        levels, delta = predict_offsets(context, predictions, level, confirmed)
    bound = np.asarray(context.shape[::-1], dtype=np.float32)
    corrected = {}
    for name, move in zip(levels, delta):
        initial = predictions[name]
        if name == level:
            corrected[name] = Vertebra(np.array(confirmed, dtype=np.float32, copy=True),
                                       initial.confidence.copy(), np.ones(4, dtype=bool))
        else:
            corrected[name] = Vertebra(np.clip(initial.xy + move, 0, bound),
                                       initial.confidence.copy(), initial.locked.copy())
    return corrected


def anchor_choices(case):
    return sorted(level for level, example in case.examples.items() if example.visible.all()) if len(case.examples) > 1 else []


def center_error(example):
    return float(np.linalg.norm((example.truth - example.prediction.xy).mean(axis=0)))


def initial_predictions(case):
    return case.predictions if case.predictions is not None else {
        level: example.prediction for level, example in case.examples.items()
    }


class SpineInteractionDataset(Dataset):
    def __init__(self, cases, features, *, training, seed, anchor_selection="random"):
        eligible = [(case, anchors) for case in cases if (anchors := anchor_choices(case))]
        if not eligible:
            raise ValueError("No images contain a fully visible confirmed vertebra and another supervised vertebra")
        self.image_count = len(eligible)
        if not training or anchor_selection in ("random", "mixed"):
            self.items = eligible
        elif anchor_selection == "worst":
            self.items = [(case, [max(anchors, key=lambda level: center_error(case.examples[level]))])
                          for case, anchors in eligible]
        elif anchor_selection == "all":
            self.items = [(case, [anchor]) for case, anchors in eligible for anchor in anchors]
        else:
            raise ValueError(f"Unknown training anchor selection: {anchor_selection}")
        self.features = features
        self.training = training
        self.seed = seed
        self.anchor_selection = anchor_selection

    def context(self, case):
        return load_features(self.features / f"{case.image.stem}.pt", case.shape)

    def __len__(self):
        return len(self.items)

    def case_and_anchor(self, index):
        case, available = self.items[index]
        if self.training:
            if self.anchor_selection == "mixed" and torch.rand(()).item() < .30:
                return case, max(available, key=lambda level: center_error(case.examples[level]))
            anchor = available[torch.randint(len(available), ()).item()]
        else:
            anchor = int(np.random.default_rng((self.seed, index)).choice(available))
        return case, anchor

    def __getitem__(self, index):
        case, anchor = self.case_and_anchor(index)
        context = self.context(case)
        detections = initial_predictions(case)
        levels, (crop, geometry, side) = spine_input(context, detections, anchor, case.examples[anchor].truth)
        target = np.zeros((len(levels), 4, 2), dtype=np.float32)
        visible = np.zeros((len(levels), 4), dtype=bool)
        for i, level in enumerate(levels):
            if level != anchor and level in case.examples:
                example = case.examples[level]
                target[i] = (example.truth - detections[level].xy) / float(side[i])
                visible[i] = example.visible
        return crop, geometry, torch.from_numpy(target), torch.from_numpy(visible), side


def collate_spines(items):
    sizes = torch.tensor([len(item[0]) for item in items])
    present = torch.arange(int(sizes.max()))[None] < sizes[:, None]
    padded = tuple(nn.utils.rnn.pad_sequence(values, batch_first=True) for values in zip(*items))
    return (*padded, present)


def run_spine_epoch(model, loader, device, optimizer=None, *, progress_label):
    model.train(optimizer is not None)
    total, points = 0.0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for step, batch in enumerate(loader, 1):
            crop, geometry, target, visible, side, present = (tensor.to(device) for tensor in batch)
            error = model(crop, geometry, present) - target
            pending = error[visible]
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss = F.smooth_l1_loss(pending, torch.zeros_like(pending), beta=.03)
                loss.backward()
                optimizer.step()
            px = error.detach().norm(dim=-1) * side[..., None]
            total += float(px[visible].sum())
            points += int(visible.sum())
            if step == 1 or step % 25 == 0 or step == len(loader):
                print(f"[{progress_label}] Batch {step}/{len(loader)}, mean error {total / points:.3f} px", flush=True)
    return total / points
