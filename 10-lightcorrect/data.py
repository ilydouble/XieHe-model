"""Read saved detector predictions and match them to AP corner labels."""

from dataclasses import dataclass
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

from lightcorrect import CORNER_NAMES, Vertebra


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from compare_corner_models import find_pairs, parse_corner_label


@dataclass(frozen=True)
class Example:
    prediction: Vertebra
    truth: np.ndarray
    visible: np.ndarray
    nearest_label_matches: bool | None = None


@dataclass(frozen=True)
class Case:
    image: Path
    shape: tuple[int, int]
    examples: dict[int, Example]
    predictions: dict[int, Vertebra] | None = None


def read_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    return image


def read_image_shape(path):
    """Read header dimensions for feature-only training, including EXIF rotation."""
    with Image.open(path) as image:
        if image.format in {"JPEG", "PNG"}:
            width, height = image.size
            # Pillow's PNG override decodes the full image when its header has no EXIF chunk.
            if Image.Image.getexif(image).get(274) in {5, 6, 7, 8}:
                return width, height
            return height, width
    return read_image(path).shape


def read_predictions(path, shape):
    """Accept the existing API's JSON and Ultralytics Results.to_json() output."""
    content = json.loads(Path(path).read_text(encoding="utf-8"))
    result = {}
    if isinstance(content, dict):
        height, width = shape
        for name, expected in (("imageWidth", width), ("imageHeight", height)):
            if name in content and content[name] != expected:
                raise ValueError(f"{path}: {name} does not match the image")
        for name, item in content["vertebrae"].items():
            cls = int(name.removeprefix("V"))
            confidence = item.get("confidence", 1.0)
            locked = item.get("locked_corners", [])
            if not isinstance(locked, list) or any(type(i) is not int or not 0 <= i < 4 for i in locked):
                raise ValueError(f"{path}: invalid locked corner")
            if "corners" in item:
                corners = [item["corners"][corner] for corner in CORNER_NAMES]
                points = [(p["x"], p["y"], p.get("conf", confidence)) for p in corners]
                for index, corner in enumerate(corners):
                    if "manually_corrected" not in corner:
                        continue
                    manual = corner["manually_corrected"]
                    if type(manual) is not bool:
                        raise ValueError(f"{path}: manually_corrected must be a boolean")
                    if "locked_corners" in item and manual != (index in locked):
                        raise ValueError(f"{path}: manually_corrected conflicts with locked_corners")
                    if manual and index not in locked:
                        locked.append(index)
            else:
                points = [(*item[corner], confidence) for corner in ("tl", "tr", "br", "bl")]
            result[cls] = make_vertebra(points, locked)
    elif isinstance(content, list):
        # If YOLO emits multiple candidates for a class, use its highest-confidence detection.
        for item in sorted(content, key=lambda candidate: candidate["confidence"], reverse=True):
            cls = int(item["class"])
            kpts = item["keypoints"]
            points = list(zip(kpts["x"], kpts["y"], kpts.get("visible", [item["confidence"]] * 4), strict=True))
            if cls not in result:
                result[cls] = make_vertebra(points)
    else:
        raise ValueError(f"{path}: expected an API prediction object or Ultralytics detection list")
    return result


def make_vertebra(points, locked=()):
    data = np.array(points, dtype=np.float32)
    if data.shape != (4, 3) or not np.isfinite(data).all():
        raise ValueError("A vertebra prediction needs four finite (x, y, confidence) values")
    mask = np.isin(np.arange(4), locked)
    return Vertebra(data[:, :2], data[:, 2].clip(0, 1), mask)


def prediction_payload(vertebrae, shape):
    height, width = shape
    return {
        "imageWidth": width, "imageHeight": height,
        "vertebrae": {
            f"V{cls}": {
                "class_id": cls,
                "corners": {
                    corner: {"x": float(x), "y": float(y), "conf": float(conf), "manually_corrected": bool(locked)}
                    for corner, (x, y), conf, locked in zip(CORNER_NAMES, state.xy, state.confidence, state.locked)
                },
                "locked_corners": np.flatnonzero(state.locked).tolist(),
            }
            for cls, state in sorted(vertebrae.items())
        },
    }


def read_cases(data, predictions, split, limit=None, *, feature_dir=None, progress=False, check_nearest_level=False):
    pairs = find_pairs(data / "images" / split, data / "labels" / split, limit)
    counts = {"images": len(pairs), "eligible_vertebrae": 0,
              "unmatched_vertebrae": 0, "insufficient_visible_corners": 0}
    cases = []
    if progress:
        print(f"[{split}] Loading labels and cached predictions for {len(pairs)} images", flush=True)
    for index, (image, label) in enumerate(pairs, 1):
        prediction = predictions / split / f"{image.stem}.json"
        if not prediction.is_file():
            prediction = predictions / split / f"{image.stem}_result.json"
        if not prediction.is_file():
            raise FileNotFoundError(f"{split}: no cached prediction for {image.name} in {predictions / split}")
        height, width = read_image_shape(image) if feature_dir is not None else read_image(image).shape
        found = read_predictions(prediction, (height, width))
        labels = {cls: np.asarray(truth.keypoints, dtype=np.float32)
                  for cls, truth in parse_corner_label(label, width, height).items()}
        centers = {
            cls: points[points[:, 2] > 0, :2].mean(axis=0)
            for cls, points in labels.items() if (points[:, 2] > 0).any()
        } if check_nearest_level else {}
        examples = {}
        for cls, target in labels.items():
            if cls not in found:
                counts["unmatched_vertebrae"] += 1
                continue
            visible = target[:, 2] > 0
            if visible.sum() < 2:
                counts["insufficient_visible_corners"] += 1
                continue
            if found[cls].locked.any():
                raise ValueError(f"{prediction}: training and evaluation need the initial prediction")
            nearest_matches = None
            if centers:
                predicted_center = found[cls].xy[visible].mean(axis=0)
                nearest = min(centers, key=lambda level: np.linalg.norm(centers[level] - predicted_center))
                nearest_matches = nearest == cls
            examples[cls] = Example(found[cls], target[:, :2], visible, nearest_matches)
        if examples:
            if feature_dir is not None:
                feature_file = feature_dir / f"{image.stem}.pt"
                if not feature_file.is_file():
                    raise FileNotFoundError(f"{split}: missing YOLO P3 feature cache: {feature_file}")
            cases.append(Case(image, (height, width), examples, found))
            counts["eligible_vertebrae"] += len(examples)
        if progress and (index % 100 == 0 or index == len(pairs)):
            print(f"[{split}] Checked {index}/{len(pairs)} images, "
                  f"{counts['eligible_vertebrae']} eligible vertebrae", flush=True)
    if not cases:
        raise ValueError(f"No eligible vertebrae in {split}")
    return cases, counts
