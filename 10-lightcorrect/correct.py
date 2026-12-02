#!/usr/bin/env python3
"""Apply one or more clinician edits to saved predictions for one image."""

import argparse
import json
from pathlib import Path

from data import prediction_payload, read_image, read_predictions
from lightcorrect import apply_edit, load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--edits", required=True, help='JSON list, e.g. [[3, 0, 451.5, 682.0]] in image pixels')
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    image = read_image(args.image)
    state = read_predictions(args.predictions, image.shape)
    model = load_model(args.weights, args.device)
    edits = json.loads(args.edits)
    if not isinstance(edits, list):
        parser.error("--edits must be a list of [vertebra_id, corner_id, x, y]")
    for edit in edits:
        if not isinstance(edit, list) or len(edit) != 4:
            parser.error("Each edit must contain [vertebra_id, corner_id, x, y]")
        cls, corner, x, y = edit
        if type(cls) is not int or cls not in state:
            parser.error(f"No initial detection for vertebra ID {cls}")
        state[cls] = apply_edit(image, state[cls], corner, [x, y], model=model)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(prediction_payload(state, image.shape), ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")


if __name__ == "__main__":
    main()
