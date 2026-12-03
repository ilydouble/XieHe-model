import json

import numpy as np
import pytest
import torch
from PIL import Image, PngImagePlugin

from correction_augment import CorrectionNoise
from data import Case, Example, make_vertebra, prediction_payload, read_cases, read_image, read_image_shape
from train import FeatureInteractionDataset, collate_interactions
from yolo_features import ImageFeatures, YoloFeatureCorrect, apply_feature_edits, feature_input


@pytest.fixture
def setup():
    context = ImageFeatures(torch.rand(16, 32, 32), (120, 160), 256)
    state = make_vertebra([[35, 40, .9], [70, 41, .9], [69, 66, .8], [36, 65, .8]])
    truth = state.xy + np.asarray([[3, -4], [0, 2], [1, 1], [2, -1]], dtype=np.float32)
    return context, state, truth


def test_only_known_coordinates_change_features(setup):
    context, state, truth = setup
    anchors = np.array([True, True, False, False])
    first = feature_input(context, state, truth, anchors)
    changed = truth.copy()
    changed[~anchors] += 300
    second = feature_input(context, state, changed, anchors)
    torch.testing.assert_close(first[0], second[0], atol=0, rtol=0)
    torch.testing.assert_close(first[1], second[1], atol=0, rtol=0)
    assert first[2] == second[2]


def test_joint_edits_are_order_independent_and_lock_both_points(setup):
    context, state, truth = setup
    model = YoloFeatureCorrect(context.feature.shape[0])
    with torch.no_grad():
        model.refine[-1].bias.fill_(0.03)
    first = apply_feature_edits(context, state, {0: truth[0], 1: truth[1]}, model=model)
    second = apply_feature_edits(context, state, {1: truth[1], 0: truth[0]}, model=model)
    np.testing.assert_array_equal(first.xy, second.xy)
    np.testing.assert_array_equal(first.xy[:2], truth[:2])
    assert first.locked.tolist() == [True, True, False, False]
    assert not np.array_equal(first.xy[2:], state.xy[2:])


def test_dataset_covers_each_anchor_count_and_masks_supervision(setup, tmp_path):
    context, state, truth = setup
    torch.save({"version": 1, "feature": context.feature.half(), "shape": list(context.shape), "imgsz": context.imgsz},
               tmp_path / "example.pt")
    complete = Example(state, truth, np.ones(4, dtype=bool))
    partial = Example(state, truth, np.array([True, True, False, False]))
    case = Case(tmp_path / "example.jpg", context.shape, {3: complete, 4: partial})
    dataset = FeatureInteractionDataset([case], tmp_path, training=False)
    item = dataset[0]
    _, geometry, _, pending, _, weights = item
    manual = geometry[:, 12:16].bool()
    assert manual.sum(dim=1).tolist() == [1, 2, 3, 1]
    assert pending.sum(dim=1).tolist() == [3, 2, 1, 1]
    assert not (manual & pending).any()
    assert not pending[-1, 2:].any()
    torch.testing.assert_close(weights, torch.ones(4))
    assert collate_interactions([item, item])[0].shape == (8, 16, 8, 8)


def test_correction_augmentation_generates_both_error_patterns(setup, tmp_path):
    context, state, truth = setup
    example = Example(state, truth, np.ones(4, dtype=bool))
    noise = CorrectionNoise(np.asarray([[.4, .2]], dtype=np.float32), np.asarray([[0, -.5]], dtype=np.float32))
    rng = np.random.default_rng(7)
    shared = noise.apply(example, context.shape, rng, kind="shared")
    isolated = noise.apply(example, context.shape, rng, kind="isolated")
    assert ((shared.xy - truth)[:, 0] > 10).all()
    assert (np.linalg.norm(isolated.xy - truth, axis=1) > 10).sum() == 1
    assert not shared.locked.any() and not isolated.locked.any()
    np.testing.assert_array_equal(shared.confidence, state.confidence)

    case = Case(tmp_path / "example.jpg", context.shape, {3: example})
    fitted = CorrectionNoise.fit([case])
    assert fitted.shared.shape == fitted.isolated.shape == (1, 2)
    assert FeatureInteractionDataset([case], tmp_path, training=False, correction_augment=1).noise is None


def test_image_header_matches_exif_adjusted_decode(tmp_path):
    path = tmp_path / "rotated.jpg"
    exif = Image.Exif()
    exif[274] = 6
    Image.new("L", (160, 120)).save(path, exif=exif)
    assert read_image_shape(path) == read_image(path).shape == (160, 120)


def test_png_shape_does_not_decode_pixels(tmp_path, monkeypatch):
    path = tmp_path / "image.png"
    Image.new("L", (160, 120)).save(path)

    def fail(*args, **kwargs):
        pytest.fail("Feature-only dataset scan decoded PNG pixels")

    monkeypatch.setattr(PngImagePlugin.PngImageFile, "load", fail)
    assert read_image_shape(path) == (120, 160)


def test_reports_missing_features_during_dataset_scan(setup, tmp_path, capsys):
    context, state, _ = setup
    for folder in ("images/train", "labels/train", "predictions/train"):
        (tmp_path / folder).mkdir(parents=True)
    Image.new("L", context.shape[::-1]).save(tmp_path / "images/train/example.jpg")
    (tmp_path / "labels/train/example.txt").write_text(
        "3 .4 .4 .2 .2 .3 .3 2 .5 .3 2 .5 .5 2 .3 .5 2\n"
    )
    (tmp_path / "predictions/train/example.json").write_text(json.dumps(prediction_payload({3: state}, context.shape)))
    with pytest.raises(FileNotFoundError, match=r"train: missing YOLO P3 feature cache: .*example\.pt"):
        read_cases(tmp_path, tmp_path / "predictions", "train", feature_dir=tmp_path / "features/train", progress=True)
    assert "[train] Loading labels and cached predictions for 1 images" in capsys.readouterr().out


def test_real_hard_weight_excludes_predictions_near_another_level(setup, tmp_path):
    context, _, _ = setup
    shape = (240, 160)
    for folder in ("images/train", "labels/train", "predictions/train", "features/train"):
        (tmp_path / folder).mkdir(parents=True)
    Image.new("L", shape[::-1]).save(tmp_path / "images/train/example.jpg")
    (tmp_path / "labels/train/example.txt").write_text(
        "3 .4 .2 .2 .1 .3 .15 2 .5 .15 2 .5 .25 2 .3 .25 2\n"
        "4 .4 .6 .2 .1 .3 .55 2 .5 .55 2 .5 .65 2 .3 .65 2\n"
    )
    predictions = {
        3: make_vertebra([[48, 132, .9], [80, 132, .9], [80, 156, .9], [48, 156, .9]]),
        4: make_vertebra([[48, 118, .9], [80, 132, .9], [80, 156, .9], [48, 156, .9]]),
    }
    (tmp_path / "predictions/train/example.json").write_text(json.dumps(prediction_payload(predictions, shape)))
    features = tmp_path / "features/train"
    torch.save({"version": 1, "feature": context.feature, "shape": list(shape), "imgsz": context.imgsz},
               features / "example.pt")
    cases, _ = read_cases(tmp_path, tmp_path / "predictions", "train", feature_dir=features, check_nearest_level=True)
    assert cases[0].examples[3].nearest_label_matches is False
    assert cases[0].examples[4].nearest_label_matches is True
    dataset = FeatureInteractionDataset(cases, features, training=True, hard_weight=2, hard_threshold=.01)
    assert dataset.hard_cases == [{4}]
    assert dataset[0][-1].tolist() == [1., 1., 1., 2., 2., 2.]


def test_third_point_actions_keep_unrevealed_labels_out_of_inputs(setup, tmp_path):
    from prepare_third_point import build_rows
    from third_point import third_point_input

    context, state, truth = setup
    model = YoloFeatureCorrect(context.feature.shape[0]).eval()
    with torch.no_grad():
        model.refine[-1].bias.fill_(.03)
    torch.save({"version": 1, "feature": context.feature, "shape": list(context.shape), "imgsz": context.imgsz},
               tmp_path / "example.pt")
    changed = truth.copy()
    changed[2:] += 7
    first = Example(state, truth, np.ones(4, dtype=bool))
    second = Example(state, changed, np.ones(4, dtype=bool))
    data_a = build_rows([Case(tmp_path / "example.jpg", context.shape, {3: first})], tmp_path, model)
    data_b = build_rows([Case(tmp_path / "example.jpg", context.shape, {3: second})], tmp_path, model)
    assert data_a["candidates"].tolist() == [[2, 3], [1, 3], [1, 2], [0, 3], [0, 2], [0, 1]]
    torch.testing.assert_close(data_a["inputs"][0], data_b["inputs"][0], atol=0, rtol=0)
    assert not torch.equal(data_a["cost_px"][0], data_b["cost_px"][0])
    anchors = {0: truth[0], 1: truth[1]}
    _, candidates, current = third_point_input(context, state, anchors, model)
    np.testing.assert_allclose(current, apply_feature_edits(context, state, anchors, model=model).xy, atol=1e-5)
    for action, leave in zip(candidates, reversed(candidates)):
        updated = apply_feature_edits(context, state, {**anchors, int(action): truth[action]}, model=model)
        expected = np.linalg.norm(updated.xy[leave] - truth[leave])
        actual = data_a["cost_px"][0, list(candidates).index(action)]
        assert actual.item() == pytest.approx(expected)
