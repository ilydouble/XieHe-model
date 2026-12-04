import numpy as np
import pytest
import torch

from data import Case, Example, make_vertebra
from spine_correct import (SpineFeatureCorrect, SpineInteractionDataset, apply_vertebra_edit,
                           collate_spines, spine_input)
from yolo_features import ImageFeatures


@pytest.fixture
def spine():
    context = ImageFeatures(torch.ones(8, 32, 32), (120, 160), 256)
    first = make_vertebra([[35, 24, .9], [70, 25, .9], [69, 40, .8], [36, 39, .8]])
    second = make_vertebra([[35, 52, .9], [70, 53, .9], [69, 70, .8], [36, 69, .8]])
    return context, {3: first, 4: second}


def test_complete_vertebra_locks_and_correction_can_reach_another_level(spine):
    context, predictions = spine
    torch.manual_seed(1)
    model = SpineFeatureCorrect(8).eval()
    confirmed = predictions[3].xy + [2, 4]
    identity = apply_vertebra_edit(context, predictions, 3, confirmed, model)
    np.testing.assert_array_equal(identity[3].xy, confirmed)
    assert identity[3].locked.all() and not identity[4].locked.any()
    np.testing.assert_array_equal(identity[4].xy, predictions[4].xy)
    with torch.no_grad():
        model.output.weight.normal_(0, .01)
    first = apply_vertebra_edit(context, predictions, 3, confirmed, model)
    second = apply_vertebra_edit(context, predictions, 3, confirmed + [0, 9], model)
    assert np.max(np.abs(second[4].xy - first[4].xy)) > 1e-4
    with pytest.raises(ValueError, match="four finite"):
        apply_vertebra_edit(context, predictions, 3, confirmed[:3], model)


def test_only_anchor_labels_enter_inputs(spine, tmp_path):
    context, predictions = spine
    torch.save({"version": 1, "feature": context.feature, "shape": list(context.shape), "imgsz": context.imgsz},
               tmp_path / "sample.pt")
    anchor = Example(predictions[3], predictions[3].xy + 1, np.ones(4, dtype=bool))
    other_visibility = np.array([True, True, True, False])

    def item(shift):
        other = Example(predictions[4], predictions[4].xy + shift, other_visibility)
        unmatched = predictions[4]
        case = Case(tmp_path / "sample.png", context.shape, {3: anchor, 4: other},
                    {**predictions, 5: unmatched})
        return SpineInteractionDataset([case], tmp_path, training=False, seed=0)[0]

    left, right = item(2), item(7)
    for i in (0, 1, 3, 4):
        torch.testing.assert_close(left[i], right[i], atol=0, rtol=0)
    assert not torch.equal(left[2], right[2])
    assert left[3].tolist() == [[False] * 4, other_visibility.tolist(), [False] * 4]


def test_padding_does_not_change_predictions_for_real_levels(spine):
    context, predictions = spine
    _, (crop, geom, side) = spine_input(context, predictions, 3, predictions[3].xy)
    one = crop, geom, torch.zeros(2, 4, 2), torch.ones(2, 4, dtype=torch.bool), side
    longer = tuple(torch.cat((t, t[:1])) for t in one)
    inputs = collate_spines([one, longer])
    assert inputs[-1].tolist() == [[True, True, False], [True, True, True]]
    model = SpineFeatureCorrect(8).eval()
    with torch.no_grad():
        model.output.weight.normal_(0, .01)
        separate = model(crop[None], geom[None], torch.ones((1, 2), dtype=torch.bool))
        together = model(inputs[0], inputs[1], inputs[-1])
    torch.testing.assert_close(separate[0], together[0, :2], atol=1e-6, rtol=1e-5)


def test_training_anchor_strategies_use_only_eligible_levels(spine, tmp_path):
    context, predictions = spine
    torch.save({"version": 1, "feature": context.feature, "shape": list(context.shape), "imgsz": context.imgsz},
               tmp_path / "sample.pt")
    first = predictions[3]
    second = predictions[4]
    # The first vertebra has a large error at individual corners but no center displacement.
    first_truth = first.xy + np.array([[-12, 0], [12, 0], [12, 0], [-12, 0]], dtype=np.float32)
    second_truth = second.xy + np.array([1, 4], dtype=np.float32)
    case = Case(tmp_path / "sample.png", context.shape, {
        3: Example(first, first_truth, np.ones(4, dtype=bool)),
        4: Example(second, second_truth, np.ones(4, dtype=bool)),
        5: Example(second, second.xy + 25, np.array([True, True, True, False])),
    })
    random, worst, all_levels = [SpineInteractionDataset([case], tmp_path, training=True, seed=3,
                                                       anchor_selection=mode)
                                 for mode in ("random", "worst", "all")]
    assert [len(dataset) for dataset in (random, worst, all_levels)] == [1, 1, 2]
    assert [dataset.image_count for dataset in (random, worst, all_levels)] == [1, 1, 1]
    assert worst[0][3].any(dim=1).tolist() == [True, False, True]
    assert [all_levels[i][3].any(dim=1).tolist() for i in range(2)] == [
        [False, True, True], [True, False, True]
    ]
    validation = [SpineInteractionDataset([case], tmp_path, training=False, seed=7, anchor_selection=mode)
                  for mode in ("random", "worst", "all")]
    assert all(len(dataset) == 1 for dataset in validation)
    for sample in validation[1:]:
        torch.testing.assert_close(validation[0][0][3], sample[0][3])
