import numpy as np
import torch

from refine_data import encode_predictions
from refiner import SpineRefiner, apply_refiner
from data import make_vertebra


def sample():
    shape = (120, 160)
    state = make_vertebra([[35, 24, .9], [70, 25, .9], [69, 40, .8], [36, 39, .8]])
    other = make_vertebra([[35, 52, .9], [70, 53, .9], [69, 70, .8], [36, 69, .8]])
    return shape, {3: state, 4: other}


def test_zero_initialized_refiner_preserves_unedited_points_and_locks_the_anchor():
    shape, predictions = sample()
    model = SpineRefiner((4, 8, 8), width=16, layers=1, grid_size=8).eval()
    pyramid = (torch.rand(4, 10, 10), torch.rand(8, 5, 5), torch.rand(8, 3, 3))
    anchor = predictions[3].xy + [1, 5]
    result = apply_refiner(model, pyramid, predictions, shape, 3, anchor)
    np.testing.assert_allclose(result[4].xy, predictions[4].xy, atol=1e-5)
    np.testing.assert_array_equal(result[3].xy, anchor)
    assert result[3].locked.all() and not result[4].locked.any()


def test_other_queries_respond_to_full_spatial_features_and_anchor_position():
    torch.manual_seed(31)
    shape, predictions = sample()
    model = SpineRefiner((4,), width=16, layers=1, grid_size=8).eval()
    with torch.no_grad():
        model.displacement.weight.normal_(0, .02)
    pyramid = (torch.rand(4, 12, 12),)
    edited_features = (pyramid[0].clone(),)
    edited_features[0][:, 4:, 8:] += 5  # Outside the other vertebra's initial vicinity.
    anchor = predictions[3].xy.copy()
    first = apply_refiner(model, pyramid, predictions, shape, 3, anchor)
    with_anchor = apply_refiner(model, pyramid, predictions, shape, 3, anchor + [6, 14])
    with_image = apply_refiner(model, edited_features, predictions, shape, 3, anchor)
    assert np.max(np.abs(first[4].xy - with_anchor[4].xy)) > 1e-4
    assert np.max(np.abs(first[4].xy - with_image[4].xy)) > 1e-4


def test_only_the_manual_level_supplies_displacements():
    shape, predictions = sample()
    anchor = predictions[3].xy + [2, 6]
    geometry = encode_predictions(predictions, shape, 3, anchor)["geometry"]
    assert geometry[:, 12].nonzero().flatten().tolist() == [3]
    assert torch.count_nonzero(geometry[4, 13:]) == 0
    torch.testing.assert_close(geometry[3, 13:], torch.tensor([2 / 160, 6 / 160] * 4))
