import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

from ultralytics.nn.tasks import PoseModel

from condition_model import ConditionPoseModel, sample_prompts
from predict import letterbox_geometry, predict_image, validate_points


def test_sampling_respects_image_and_visibility():
    batch = {
        "img": torch.zeros(3, 3, 64, 64),
        "cls": torch.tensor([[3], [7]]),
        "batch_idx": torch.tensor([0, 1]),
        "keypoints": torch.tensor([
            [[0.45, 0.62, 2], [0.3, 0.5, 0], [1.2, 0.5, 2], [0.3, -0.1, 2]],
            [[0.2, 0.3, 0], [0.4, 0.7, 2], [0.3, 0.6, 0], [0.9, 0.8, 0]],
        ]),
    }
    points, mask = sample_prompts(batch, dropout=0)
    torch.testing.assert_close(mask.sum(dim=1), torch.tensor([1, 1, 0]))
    torch.testing.assert_close(points[mask], torch.tensor([[3, 0, 0.45, 0.62], [7, 1, 0.4, 0.7]]))
    assert not sample_prompts(batch, dropout=1)[1].any()

    for key in ("cls", "batch_idx", "keypoints"):
        batch[key] = batch[key][:0]
    assert not sample_prompts(batch, dropout=0)[1].any()


def test_whole_vertebra_sampling_and_sparse_fallback():
    visible = [[0.2, 0.3, 2], [0.4, 0.3, 2], [0.4, 0.5, 2], [0.2, 0.5, 2]]
    batch = {
        "img": torch.zeros(3, 3, 64, 64),
        "cls": torch.tensor([[3], [7]]),
        "batch_idx": torch.tensor([0, 1]),
        "keypoints": torch.tensor([visible, [visible[0], [0, 0, 0], [0, 0, 0], [0, 0, 0]]]),
    }
    points, mask = sample_prompts(batch, max_points=2, dropout=0, whole_vertebra_probability=1)
    torch.testing.assert_close(mask.sum(dim=1), torch.tensor([4, 1, 0]))
    torch.testing.assert_close(points[0, :, 0], torch.full((4,), 3.0))
    torch.testing.assert_close(points[0, :, 1], torch.arange(4, dtype=torch.float32))
    torch.testing.assert_close(points[1, mask[1]], torch.tensor([[7, 0, 0.2, 0.3]]))

    for key in ("cls", "batch_idx", "keypoints"):
        batch[key] = batch[key][:0]
    assert not sample_prompts(batch, max_points=2, dropout=0.4, whole_vertebra_probability=0.4)[1].any()


def test_variable_prompts_cover_all_counts_and_keep_one_corner():
    visible = torch.tensor([[0.2, 0.3, 2], [0.4, 0.3, 2], [0.4, 0.5, 2], [0.2, 0.5, 2]])
    images = 256
    batch = {
        "img": torch.empty(images, 3, 1, 1),
        "cls": torch.arange(4).repeat(images).view(-1, 1),
        "batch_idx": torch.arange(images).repeat_interleave(4),
        "keypoints": visible.repeat(images * 4, 1, 1),
    }
    with torch.random.fork_rng():
        torch.manual_seed(23)
        points, mask = sample_prompts(batch, max_points=2, dropout=0, variable_probability=1)
        assert set(mask.sum(dim=1).tolist()) == set(range(3, 16))
        prompt_ids = 4 * points[..., 0] + points[..., 1]
        assert all(ids[selected].unique().numel() == selected.sum()
                   for ids, selected in zip(prompt_ids, mask))

        _, capped = sample_prompts(batch, max_points=2, dropout=0, variable_probability=1, max_variable_points=8)
        assert set(capped.sum(dim=1).tolist()) == set(range(3, 9))

    empty_labels = {**batch, "img": batch["img"][:1], "cls": batch["cls"][:0],
                    "batch_idx": batch["batch_idx"][:0], "keypoints": batch["keypoints"][:0]}
    assert not sample_prompts(empty_labels, max_points=2, dropout=0, variable_probability=1)[1].any()


def test_condition_forward_and_prediction():
    base = PoseModel("yolo11n-pose.yaml", nc=20, data_kpt_shape=[4, 3], verbose=False).eval()
    # Parameter-free module differences from older checkpoints must be preserved.
    base.model[9].cv1.act = torch.nn.Identity()
    model = ConditionPoseModel(base)
    images = torch.rand(2, 3, 64, 64)
    points = torch.tensor([
        [[3, 0, 0.45, 0.62], [6, 1, 0.5, 0.7]],
        [[99, 99, float("nan"), 0], [0, 0, 0, 0]],
    ])
    mask = torch.tensor([[True, True], [False, False]])

    with torch.no_grad():
        baseline = base(images)[0]
        torch.testing.assert_close(model(images)[0], baseline, atol=0, rtol=0)
        torch.testing.assert_close(model(images, prompts=(points, mask))[0], baseline, atol=0, rtol=0)

        model.film.modulation.weight.normal_(std=0.1)
        conditioned = model(images, prompts=(points, mask))[0]
        assert not torch.equal(conditioned[0], baseline[0])
        torch.testing.assert_close(conditioned[1], baseline[1], atol=0, rtol=0)
        torch.testing.assert_close(
            conditioned, model(images, prompts=(points.flip(1), mask.flip(1)))[0], atol=0, rtol=0
        )

    result = predict_image(model, np.zeros((57, 93, 3), dtype=np.uint8), [[3, 0, 0.45, 0.62]], imgsz=64)
    assert result.orig_shape == (57, 93)
    assert result.keypoints.data.shape[1:] == (4, 3)
    assert letterbox_geometry(93, 57, 64) == ((64 / 93, 64 / 93), (0, 12))


@pytest.mark.parametrize("points", [
    [[20, 0, 0.5, 0.5]],
    [[3, -1, 0.5, 0.5]],
    [[3, 0, float("nan"), 0.5]],
    [[3, 0, 0.5, 0.5], [3, 0, 0.6, 0.6]],
])
def test_invalid_prompt_rejected(points):
    with pytest.raises(ValueError):
        validate_points(points, nc=20, nkpt=4)
