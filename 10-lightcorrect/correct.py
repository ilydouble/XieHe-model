#!/usr/bin/env python3
"""Apply one or more clinician edits to saved predictions for one image."""

import argparse
import json
from pathlib import Path

from data import prediction_payload, read_image, read_predictions
from lightcorrect import apply_edit, load_model
from yolo_features import apply_feature_edits, load_feature_model, load_features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--features", type=Path, help="YOLO P3 tensor for the input image; apply edits jointly")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--edits", required=True, help='JSON list, e.g. [[3, 0, 451.5, 682.0]] in image pixels')
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    image = read_image(args.image)
    state = read_predictions(args.predictions, image.shape)
    context = load_features(args.features, image.shape) if args.features is not None else None
    model = (load_feature_model if context is not None else load_model)(args.weights, args.device)
    edits = json.loads(args.edits)
    if not isinstance(edits, list):
        parser.error("--edits must be a list of [vertebra_id, corner_id, x, y]")
    grouped = {}
    for edit in edits:
        if not isinstance(edit, list) or len(edit) != 4:
            parser.error("Each edit must contain [vertebra_id, corner_id, x, y]")
        cls, corner, x, y = edit
        if type(cls) is not int or cls not in state:
            parser.error(f"No initial detection for vertebra ID {cls}")
        if type(corner) is not int or not 0 <= corner < 4:
            parser.error("Corner ID must be an integer in [0, 3]")
        if context is None:
            state[cls] = apply_edit(image, state[cls], corner, [x, y], model=model)
        else:
            grouped.setdefault(cls, {})[corner] = (x, y)
    for cls, joint_edits in grouped.items():
        state[cls] = apply_feature_edits(context, state[cls], joint_edits, model=model)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(prediction_payload(state, image.shape), ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")


if __name__ == "__main__":
    main()
