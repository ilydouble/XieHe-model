#!/usr/bin/env python3
"""Run AP corner prediction on one image with optional coordinate prompts."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.engine.results import Results
from ultralytics.utils import ops
from ultralytics.utils.checks import check_imgsz
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.torch_utils import select_device

from condition_model import ConditionPoseModel


def validate_points(points, nc, nkpt):
    if not isinstance(points, list):
        raise ValueError("Expected a JSON array of prompts")
    seen = set()
    for point in points:
        if not isinstance(point, list) or len(point) != 4:
            raise ValueError("Each prompt must be [vertebra_id, corner_id, x, y]")
        vertebra, corner, x, y = point
        if type(vertebra) is not int or not 0 <= vertebra < nc:
            raise ValueError(f"Invalid vertebra ID: {vertebra}")
        if type(corner) is not int or not 0 <= corner < nkpt:
            raise ValueError(f"Invalid corner ID: {corner}")
        if any(type(v) not in (int, float) or not 0 <= v <= 1 for v in (x, y)):
            raise ValueError("Coordinates must be finite numbers normalized to [0, 1]")
        if (vertebra, corner) in seen:
            raise ValueError(f"Repeated vertebra and corner: {vertebra}, {corner}")
        seen.add((vertebra, corner))


def letterbox_geometry(width, height, size):
    gain = min(size / width, size / height)
    left = round((size - round(width * gain)) / 2 - 0.1)
    top = round((size - round(height * gain)) / 2 - 0.1)
    return (gain, gain), (left, top)


@torch.inference_mode()
def predict_image(model, image, points, *, imgsz=640, conf=0.25, iou=0.7, path=""):
    """Return a standard Results object with coordinates in original-image pixels."""
    validate_points(points, model.film.nc, model.film.nkpt)
    stride = int(model.stride.max())
    size = check_imgsz(imgsz, stride=stride, max_dim=1)
    height, width = image.shape[:2]
    ratio_pad = letterbox_geometry(width, height, size)
    (gain, _), (left, top) = ratio_pad
    padded = LetterBox((size, size))(image=image)
    rgb = np.ascontiguousarray(padded[..., ::-1].transpose(2, 0, 1))
    parameter = next(model.parameters())
    tensor = torch.from_numpy(rgb).to(device=parameter.device, dtype=parameter.dtype)[None] / 255

    prompts = None
    if points:
        coordinates = torch.tensor(points, device=tensor.device, dtype=torch.float32)[None]
        coordinates[..., 2] = (coordinates[..., 2] * width * gain + left) / size
        coordinates[..., 3] = (coordinates[..., 3] * height * gain + top) / size
        prompts = coordinates, torch.ones(coordinates.shape[:2], device=tensor.device, dtype=torch.bool)

    head = model.model[-1]
    predictions = model(tensor, prompts=prompts)
    detections = non_max_suppression(predictions, conf, iou, nc=head.nc)[0]
    ops.scale_boxes((size, size), detections[:, :4], image.shape, ratio_pad=ratio_pad)
    keypoints = detections[:, 6:].reshape(len(detections), *head.kpt_shape)
    ops.scale_coords((size, size), keypoints, image.shape, ratio_pad=ratio_pad)
    return Results(image, path=path, names=model.names, boxes=detections[:, :6], keypoints=keypoints)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--points", default="[]", help="JSON array of [vertebra_id, corner_id, x, y]")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    args = parser.parse_args()

    model = YOLO(str(args.weights)).model
    if not isinstance(model, ConditionPoseModel):
        parser.error("--weights must be an AP coordinate-conditioned checkpoint")
    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image is None:
        parser.error(f"Cannot read image: {args.image}")
    try:
        points = json.loads(args.points)
        validate_points(points, model.film.nc, model.film.nkpt)
    except ValueError as error:
        parser.error(str(error))
    model.to(select_device(args.device, verbose=False)).eval()
    result = predict_image(
        model, image, points, imgsz=args.imgsz, conf=args.conf, iou=args.iou, path=str(args.image)
    )
    print(result.to_json())


if __name__ == "__main__":
    main()
