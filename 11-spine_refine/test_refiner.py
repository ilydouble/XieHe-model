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


def test_constrained_model_only_transfers_the_bounded_anchor_translation():
    shape, predictions = sample()
    model = SpineRefiner((4,), width=16, layers=2, grid_size=8, anchor_constraints=True).eval()
    with torch.no_grad():
        model.anchor_transfer[-1].bias.zero_()
        model.displacement.weight.normal_(0, .005)
    pyramid = (torch.rand(4, 12, 12),)
    target = predictions[3].xy.copy()
    # These corner changes have a 4 px vertical shape variation around a (2, 6) translation.
    edited = target + np.array([[2, 2], [2, 2], [2, 10], [2, 10]])
    before = apply_refiner(model, pyramid, predictions, shape, 3, target)
    after = apply_refiner(model, pyramid, predictions, shape, 3, edited)
    np.testing.assert_allclose(after[4].xy - before[4].xy, np.tile([1, 3], (4, 1)), atol=1e-5)
    np.testing.assert_array_equal(after[3].xy, edited)


def test_small_anchor_gate_is_cut_off_only_in_eval():
    shape, predictions = sample()
    model = SpineRefiner((4,), width=16, layers=1, grid_size=8,
                         anchor_constraints=True, anchor_gate_threshold=.2)
    pyramid = (torch.rand(4, 12, 12),)
    edited = predictions[3].xy + [2, 6]
    encoded = encode_predictions(predictions, shape, 3, edited)
    with torch.no_grad():
        model.anchor_transfer[-1].bias.fill_(torch.tensor(.1).logit().item())
        trained = model(tuple(feature[None] for feature in pyramid), **{
            name: value[None] for name, value in encoded.items()
        })
    shift = (trained.corners[0, 4] - encoded["initial"][4]) * max(shape)
    torch.testing.assert_close(shift, torch.tensor([[.2, .6]]).expand(4, 2), atol=1e-5, rtol=0)
    result = apply_refiner(model.eval(), pyramid, predictions, shape, 3, edited)
    np.testing.assert_allclose(result[4].xy, predictions[4].xy, atol=1e-5)
    np.testing.assert_array_equal(result[3].xy, edited)


def test_anchor_transfer_targets_never_copy_an_opposite_shift():
    from refiner import Refined, anchor_transfer_loss

    logits = torch.tensor([[1., -1.]])
    initial = torch.zeros((1, 2, 4, 2))
    shift = torch.tensor([[.1, 0.]])
    truth = initial.clone()
    truth[0, 0, :, 0] = .05
    truth[0, 1, :, 0] = -.1
    result = Refined(initial, logits, logits, logits, shift)
    batch = {"truth": truth, "initial": initial, "diagonal_in_canvas": torch.ones(1)}
    actual = anchor_transfer_loss(result, batch, torch.ones((1, 2), dtype=torch.bool), torch.ones_like(logits))
    expected = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.tensor([[.5, 0.]]))
    torch.testing.assert_close(actual, expected)


def test_receiver_features_follow_anatomical_order_and_handle_missing_t13():
    from refiner import receiver_evidence

    centers = torch.zeros(2, 20, 2)
    centers[:, [11, 12, 19, 13, 14]] = torch.tensor([[0., .2], [0., .4], [.1, .5], [0., .6], [0., .8]])
    present = torch.zeros(2, 20, dtype=torch.bool)
    present[:, [11, 12, 13, 14]] = True
    present[0, 19] = True
    confidence = torch.zeros(2, 20, 4)
    confidence[:, 12] = torch.tensor([.9, .8, .7, .4])
    evidence = receiver_evidence(centers, confidence, present)
    torch.testing.assert_close(evidence[1, 12], torch.tensor([0., 0., 1., .7, .4]), atol=1e-6, rtol=0)
    assert evidence[0, 12, 0] > 0 and evidence[0, 19, 1] > 0
    assert evidence[0, 11, 2] == 0


def test_zero_target_is_supervised_only_for_complete_accurate_receivers():
    from refiner import Refined, anchor_transfer_loss

    logits = torch.ones(1, 3)
    initial = torch.zeros(1, 3, 4, 2)
    truth = initial.clone()
    truth[0, :, :, 0] = .002
    truth[0, 1, 0, 0] = .006
    shift = torch.tensor([[.004, 0.]])
    result = Refined(initial, logits, logits, logits, shift)
    batch = {"truth": truth, "initial": initial, "diagonal_in_canvas": torch.ones(1)}
    actual = anchor_transfer_loss(result, batch, torch.tensor([[True, True, False]]),
                                  torch.ones_like(logits), accurate_zero_threshold=.003)
    expected = torch.nn.functional.binary_cross_entropy_with_logits(logits[0, :2], torch.tensor([0., .75]))
    torch.testing.assert_close(actual, expected)


def test_neighbor_vectors_use_manual_anchor_and_insert_t13_between_t12_and_l1():
    from refiner import neighbor_vector_residual

    initial = torch.zeros(1, 20, 4, 2)
    initial[0, 12, :, 1] = .20
    truth = initial.clone()
    truth[0, 19, :, 1] = .40
    truth[0, 13, :, 1] = .64
    predicted = truth.clone()
    predicted[0, 12, :, 1] = .90  # Ignored because the doctor supplied the V12 center.
    predicted[0, 19, :, 1] = .43
    geometry = torch.zeros(1, 20, 21)
    geometry[0, 12, 12] = 1
    geometry[0, 12, 13:] = torch.tensor([0., .05] * 4)
    visible = torch.zeros(1, 20, 4, dtype=torch.bool)
    visible[0, (13, 19)] = True
    batch = {"initial": initial, "truth": truth, "geometry": geometry, "visible": visible}
    residual, pairs = neighbor_vector_residual(predicted, batch)
    assert pairs.nonzero().tolist() == [[0, 18], [0, 19]]
    torch.testing.assert_close(residual[pairs], torch.tensor([[0., .03], [0., -.03]]))
    visible[0, 19, 1:] = False
    _, pairs = neighbor_vector_residual(predicted, batch)
    assert not pairs.any()
    visible[0, 19] = False
    residual, pairs = neighbor_vector_residual(predicted, batch)
    assert pairs.nonzero().tolist() == [[0, 12]]
    torch.testing.assert_close(residual[pairs], torch.zeros(1, 2))
