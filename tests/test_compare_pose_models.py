import importlib.util
import csv
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location("compare_pose_models", SCRIPTS / "compare_pose_models.py")
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class ComparePoseModelsTests(unittest.TestCase):
    def prediction(self, confidence=0.9, points=None):
        return MODULE.PosePrediction(
            1000,
            2000,
            (100.0, 100.0, 900.0, 1900.0),
            confidence,
            points or ((200.0, 300.0), (800.0, 300.0), (200.0, 1100.0), (800.0, 1100.0), (250.0, 1700.0), (750.0, 1700.0)),
            (0.9,) * 6,
        )

    def test_online_accepts_well_spread_prediction(self):
        accepted, reason = MODULE.online_accept_prediction(self.prediction())
        self.assertIsNone(reason)
        self.assertEqual(accepted.box_confidence, 0.9)

    def test_online_rejects_low_box_and_collapsed_y(self):
        accepted, reason = MODULE.online_accept_prediction(self.prediction(confidence=0.49))
        self.assertEqual(reason, "box_confidence")
        self.assertFalse(accepted.has_keypoints)
        collapsed = tuple((100.0 + index * 120.0, 500.0 + index) for index in range(6))
        accepted, reason = MODULE.online_accept_prediction(self.prediction(points=collapsed))
        self.assertEqual(reason, "collapsed_y")
        self.assertFalse(accepted.has_keypoints)

    def test_legacy_swap_exchanges_each_lr_pair(self):
        prediction = self.prediction()
        swapped = MODULE.apply_lr_swap(prediction)
        self.assertEqual(swapped.keypoints_xy[0], prediction.keypoints_xy[1])
        self.assertEqual(swapped.keypoints_xy[2], prediction.keypoints_xy[3])
        self.assertEqual(swapped.keypoints_xy[4], prediction.keypoints_xy[5])

    def test_truth_span_uses_shoulder_and_lower_group_means(self):
        label = MODULE.PoseLabel(((0.2, 0.1, 2), (0.8, 0.1, 2), (0.2, 0.5, 2), (0.8, 0.5, 2), (0.2, 0.7, 2), (0.8, 0.7, 2)))
        self.assertAlmostEqual(MODULE.truth_span_px(label, 1000), 500.0)

    def metrics(self, errors):
        return {
            "points": [
                {"name": name, "distance_px": error}
                for name, error in zip(MODULE.KEYPOINT_NAMES, errors)
            ]
        }

    def test_point_comparison_exposes_local_regressions(self):
        result = MODULE.compare_point_metrics(
            self.metrics((10, 20, 30, 40, 50, 60)),
            self.metrics((12, 18, 45, 40, 57, 55)),
        )
        self.assertEqual(result["worsened_point_count"], 3)
        self.assertEqual(result["improved_point_count"], 2)
        self.assertEqual(result["worst_point"], "IR")
        self.assertEqual(result["worst_point_delta_px"], 15)
        self.assertEqual(result["sr_delta_px"], 7)
        self.assertEqual(result["sl_delta_px"], -5)

    def test_comparison_counts_hidden_local_regressions(self):
        samples = [
            {
                "improvement_px": 5,
                "worsened_point_count": 1,
                "sr_delta_px": 2,
                "sl_delta_px": -2,
            },
            {
                "improvement_px": -12,
                "worsened_point_count": 4,
                "sr_delta_px": -1,
                "sl_delta_px": 3,
            },
        ]
        result = MODULE.compare_samples(samples)
        self.assertEqual(result["images_with_any_point_worse"], 2)
        self.assertEqual(result["images_with_3plus_points_worse"], 1)
        self.assertEqual(result["improved_images_with_any_point_worse"], 1)
        self.assertEqual(result["worsened_over_10px_images"], 1)
        self.assertEqual(result["sr_worsened_images"], 1)
        self.assertEqual(result["sl_worsened_images"], 1)

    def test_csv_and_html_include_local_review_fields(self):
        point_changes = [
            {"name": name, "delta_px": index + 1}
            for index, name in enumerate(MODULE.KEYPOINT_NAMES)
        ]
        metrics = {
            "mean_error_px": 10,
            "shoulder_mean_dy_px": 1,
            "lower_mean_dy_px": 2,
            "span_bias_px": 3,
        }
        sample = {
            "filename": "sample.jpg", "source": "old", "improvement_px": -1,
            "worsened_point_count": 6, "improved_point_count": 0,
            "worst_point": "SL", "worst_point_delta_px": 6,
            "point_changes": point_changes,
            "old_metrics": metrics, "new_metrics": metrics,
            "old_rejection": None, "new_rejection": None,
            "old_inference_ms": 1, "new_inference_ms": 2, "preview": "previews/sample.jpg",
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "comparison.csv"
            MODULE.write_csv(path, [sample])
            with path.open(encoding="utf-8-sig", newline="") as handle:
                row = next(csv.DictReader(handle))
        self.assertEqual(row["worsened_point_count"], "6")
        self.assertEqual(row["sr_delta_px"], "5")
        self.assertIn("value=pointworse", MODULE.HTML)
        self.assertIn("导出人工复核CSV", MODULE.HTML)


if __name__ == "__main__":
    unittest.main()
