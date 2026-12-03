import json

import numpy as np
import pytest
import torch

from data import make_vertebra, prediction_payload, read_predictions
from lightcorrect import LightCorrect, apply_edit, interaction_input


@pytest.fixture
def setup():
    image = np.full((120, 160), 128, dtype=np.uint8)
    points = [[35, 40, .9], [70, 41, .9], [69, 66, .8], [36, 65, .8]]
    return image, make_vertebra(points)


def test_sequential_edit_keeps_anchors_and_uses_current_state(setup, tmp_path):
    image, state = setup
    model = LightCorrect().eval()
    with torch.no_grad():
        model.refine[-1].bias[:] = torch.tensor([.02, -.03] * 4)

    first = apply_edit(image, state, 0, (34, 29), model=model)
    assert list(first.locked) == [True, False, False, False]
    np.testing.assert_array_equal(first.xy[0], (34, 29))
    assert not np.array_equal(first.xy[3], state.xy[3])

    saved = tmp_path / "state.json"
    payload = prediction_payload({3: first}, image.shape)
    corners = payload["vertebrae"]["V3"]["corners"]
    assert corners["top_left"]["manually_corrected"] is True
    assert corners["bottom_left"]["manually_corrected"] is False
    saved.write_text(json.dumps(payload))
    loaded = read_predictions(saved, image.shape)[3]
    np.testing.assert_array_equal(loaded.xy, first.xy)
    second = apply_edit(image, loaded, 1, (68, 30), model=model)
    assert list(second.locked) == [True, True, False, False]
    np.testing.assert_array_equal(second.xy[:2], ((34, 29), (68, 30)))
    assert not np.array_equal(second.xy[3], first.xy[3])
    np.testing.assert_array_equal(state.xy[0], (35, 40))


def test_zero_initialization_and_baselines(setup):
    image, state = setup
    model = LightCorrect().eval()
    edit = (40, 41)
    learned = apply_edit(image, state, 0, edit, model=model)
    manual = apply_edit(image, state, 0, edit, method="manual")
    translate = apply_edit(image, state, 0, edit, method="translate")
    np.testing.assert_array_equal(learned.xy, manual.xy)
    np.testing.assert_array_equal(translate.xy[1:], state.xy[1:] + np.array([5, 1]))
    crop, geometry, _ = interaction_input(image, state, 0, np.asarray(edit))
    assert crop.shape == (1, 96, 96)
    assert geometry.shape == (22,)


def test_reads_ultralytics_predictions_by_native_id(setup, tmp_path):
    image, state = setup
    def item(points, confidence):
        return {"class": 19, "confidence": confidence,
                "keypoints": {"x": points[:, 0].tolist(), "y": points[:, 1].tolist(),
                              "visible": state.confidence.tolist()}}
    path = tmp_path / "detections.json"
    path.write_text(json.dumps([item(state.xy + 2, .4), item(state.xy, .8)]))
    predictions = read_predictions(path, image.shape)
    assert set(predictions) == {19}
    np.testing.assert_array_equal(predictions[19].xy, state.xy)


def test_reads_legacy_api_predictions(setup, tmp_path):
    image, state = setup
    vertebra = {key: xy.tolist() for key, xy in zip(("tl", "tr", "br", "bl"), state.xy)}
    vertebra["confidence"] = .8
    path = tmp_path / "legacy_result.json"
    path.write_text(json.dumps({"vertebrae": {"V3": vertebra}}))
    loaded = read_predictions(path, image.shape)[3]
    np.testing.assert_array_equal(loaded.xy, state.xy)
    np.testing.assert_allclose(loaded.confidence, .8)


def test_rejects_invalid_edit(setup):
    image, state = setup
    with pytest.raises(ValueError, match="inside the image"):
        apply_edit(image, state, 0, (-2, 0), method="manual")


def test_reads_per_corner_manual_flags_and_legacy_locks(setup, tmp_path):
    image, state = setup
    path = tmp_path / "state.json"
    payload = prediction_payload({3: state}, image.shape)
    vertebra = payload["vertebrae"]["V3"]
    del vertebra["locked_corners"]
    vertebra["corners"]["top_left"]["manually_corrected"] = True
    path.write_text(json.dumps(payload))
    assert read_predictions(path, image.shape)[3].locked.tolist() == [True, False, False, False]

    vertebra["locked_corners"] = [2]
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="conflicts"):
        read_predictions(path, image.shape)

    for corner in vertebra["corners"].values():
        del corner["manually_corrected"]
    path.write_text(json.dumps(payload))
    assert read_predictions(path, image.shape)[3].locked.tolist() == [False, False, True, False]
