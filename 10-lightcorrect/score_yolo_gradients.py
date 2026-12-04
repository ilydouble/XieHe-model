#!/usr/bin/env python3
"""Score frozen YOLO Pose corner-coordinate Jacobians on matching initial predictions."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils import ops

from data import REPO, read_predictions
from third_point import checkpoint_digest


def pose_patch_output(branch, patch, inner_valid):
    """Evaluate a fused Pose branch at the center of its 5x5 receptive field."""
    first, second, final = branch
    out = first.act(F.conv2d(patch[None], first.conv.weight, first.conv.bias))
    # At a feature-map edge, the next convolution pads the intermediate activation with zero.
    out = out * inner_valid
    out = second.act(F.conv2d(out, second.conv.weight, second.conv.bias))
    return final(out)[0, :, 0, 0]


def pose_jacobians(branch, feature, ys, xs):
    height, width = feature.shape[-2:]
    dim = torch.arange(-2, 3, device=feature.device)
    y_grid = ys[:, None] + dim
    x_grid = xs[:, None] + dim
    valid = ((y_grid[:, :, None] >= 0) & (y_grid[:, :, None] < height)
             & (x_grid[:, None, :] >= 0) & (x_grid[:, None, :] < width))
    patches = F.pad(feature, (2, 2, 2, 2))[:, y_grid[:, :, None] + 2, x_grid[:, None, :] + 2]
    patches = patches.permute(1, 0, 2, 3)
    inner_valid = valid[:, 1:-1, 1:-1]
    xy_channels = torch.tensor([0, 1, 3, 4, 6, 7, 9, 10], device=feature.device)

    def output(patch, keep):
        return pose_patch_output(branch, patch, keep)[xy_channels]

    jacobian = torch.func.vmap(torch.func.jacrev(output))(patches, inner_valid)
    return jacobian.reshape(len(ys), 4, 2, *feature.shape[:1], 5, 5) * valid[:, None, None, None]


def score(yolo, head, image, known, imgsz, conf, tolerance, captured):
    resized = LetterBox(new_shape=(imgsz, imgsz), auto=False)(image=image)
    rgb = np.ascontiguousarray(resized[:, :, ::-1].transpose(2, 0, 1))
    inputs = torch.from_numpy(rgb[None]).to(next(yolo.parameters()).device).float() / 255
    with torch.no_grad():
        decoded = yolo(inputs)[0]
        detections, indices = ops.non_max_suppression(
            decoded, conf_thres=conf, iou_thres=.7, nc=head.nc, in_place=False, return_idxs=True
        )
        poses = ops.scale_coords((imgsz, imgsz), detections[0][:, 6:].reshape(-1, 4, 3), image.shape)
        indices = indices[0].flatten()
        cache_ids = {int(row[5]): i for i, row in reversed(list(enumerate(detections[0])))}
        # Matching is against the existing prediction, not against ground-truth labels.
        matched, missing = {}, []
        for level, initial in known.items():
            i = cache_ids.get(level)
            if i is not None and np.max(np.abs(poses[i, :, :2].cpu().numpy() - initial.xy)) <= tolerance:
                matched[level] = int(indices[i])
                continue
            # Different backends may pick another anchor during NMS. Locate the cached estimate
            # among raw candidates whose winning class and confidence agree with the export.
            class_scores, cls = decoded[0, 4:4 + head.nc].max(dim=0)
            eligible = torch.where((cls == level) & (class_scores >= conf))[0]
            if eligible.numel():
                raw = decoded[0, 4 + head.nc:, eligible].T.reshape(-1, 4, 3).contiguous()
                raw = ops.scale_coords((imgsz, imgsz), raw, image.shape)
                diffs = (raw[:, :, :2] - torch.from_numpy(initial.xy).to(raw.device)).abs().amax(dim=(1, 2))
                nearest = int(diffs.argmin())
                if diffs[nearest] <= tolerance:
                    matched[level] = int(eligible[nearest])
                    continue
            missing.append(level)

    start = 0
    result = {}
    for i, feature in enumerate(captured):
        _, channels, height, width = feature.shape
        end = start + height * width
        levels = [level for level, index in matched.items() if start <= index < end]
        if levels:
            location = torch.tensor([matched[level] - start for level in levels], device=feature.device)
            ys, xs = location // width, location % width
            jacobian = pose_jacobians(head.cv4[i], feature[0], ys, xs)
            # 2*stride converts raw XY offsets to model-image pixels. The original-image
            # scale is constant across every point in this image and cancels in the ranking.
            gain = 2 * float(head.stride[i])
            gradient = jacobian.flatten(2).norm(dim=2) * gain
            std = feature[0].flatten(1).std(dim=1, unbiased=False)
            scaled = (jacobian * std.view(1, 1, 1, channels, 1, 1)).flatten(2).norm(dim=2) * gain
            for level, raw, weighted in zip(levels, gradient, scaled):
                result[str(level)] = {
                    "raw": raw.tolist(), "feature_std_weighted": weighted.tolist(), "stride": gain / 2,
                }
        start = end
    return result, missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=REPO / "datasets/pose_corner_data")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=800)
    parser.add_argument("--conf", type=float, default=.25)
    parser.add_argument("--match-tolerance-px", type=float, default=1.)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)
    yolo = YOLO(str(args.weights)).model.cpu().fuse(verbose=False).eval().requires_grad_(False)
    head = yolo.model[-1]
    if tuple(head.kpt_shape) != (4, 3) or any(
        tuple(layer.conv.kernel_size for layer in branch[:2]) != ((3, 3), (3, 3))
        or branch[2].kernel_size != (1, 1) for branch in head.cv4
    ):
        raise ValueError("Expected a four-corner YOLO Pose head with a fused 3x3, 3x3, 1x1 keypoint branch")

    captured = []

    def record_features(_layer, inputs):
        captured[:] = inputs[0]

    handle = head.register_forward_pre_hook(record_features)
    lookup = args.data / "images/test"
    scores, unmatched = {}, {}
    for n, prediction in enumerate(sorted((args.predictions / "test").glob("*.json"))[:args.limit], 1):
        stem = prediction.stem.removesuffix("_result")
        paths = [path for path in lookup.glob(f"{stem}.*") if path.is_file()]
        if len(paths) != 1:
            raise ValueError(f"Expected one image for cached prediction {prediction.name}")
        image = cv2.imread(str(paths[0]))
        if image is None:
            raise ValueError(f"Could not decode image {paths[0]}")
        known = read_predictions(prediction, image.shape[:2])
        scores[stem], missing = score(yolo, head, image, known, args.imgsz, args.conf,
                                      args.match_tolerance_px, captured)
        if missing:
            unmatched[stem] = missing
        if n % 25 == 0:
            print(f"Scored {n} images; {sum(map(len, unmatched.values()))} unmatched detections", flush=True)
    handle.remove()
    result = {
        "weights_sha256": checkpoint_digest(args.weights),
        "imgsz": args.imgsz, "conf": args.conf, "match_tolerance_px": args.match_tolerance_px,
        "images": len(scores), "scores": scores, "unmatched": unmatched,
    }
    if not scores:
        raise ValueError("No cached test images found")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result) + "\n")
    print(f"Scored {len(scores)} images; {sum(map(len, unmatched.values()))} unmatched detections", flush=True)


if __name__ == "__main__":
    main()
