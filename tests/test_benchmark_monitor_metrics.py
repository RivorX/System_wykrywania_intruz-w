from types import SimpleNamespace
import unittest

# Import ORT-facing code before benchmark_monitor imports Qt, matching the
# project's Windows test startup order.
from utils.onnx_engine import OnnxModel  # noqa: F401
from benchmark_monitor import _BatchWindow, _camera_fairness


def fake_model(size=8, backend="TensorRT"):
    return SimpleNamespace(
        batch_size=size,
        batch_backend=backend,
        batch_calls=0,
        batch_frames=0,
        plan_calls={},
    )


class BenchmarkMonitorMetricsTests(unittest.TestCase):
    def test_batch_window_excludes_baseline_and_counts_mixed_tensor_rt_tails(self):
        model = fake_model()
        window = SimpleNamespace(model=model, day_seg_model=None)
        # Simulate warmup calls before collect() opens its measurement window.
        model.batch_calls, model.batch_frames, model.plan_calls = 20, 160, {8: 20}
        model.batch_slots = 160
        stats = _BatchWindow()
        stats.sample(window)

        model.batch_calls += 3
        model.batch_frames += 14
        model.batch_slots += 14
        # Previously unseen tail-plan counters start at zero in the warmup snapshot.
        model.plan_calls = {8: 21, 4: 1, 2: 1}
        stats.sample(window)

        self.assertEqual(stats.report(), {
            "successful_batch_calls": 3,
            "processed_images": 14,
            "configured_slot_capacity": 24,
            "actual_slot_capacity": 14,
            "filled_slots": 14,
            "utilization_pct": 100.0,
            "trt_calls_by_size": {2: 1, 4: 1, 8: 1},
            "trt_slot_capacity": 14,
        })

    def test_directml_single_bypass_and_fallback_are_not_batch_slots(self):
        model = fake_model(size=1, backend="single")
        window = SimpleNamespace(model=model, day_seg_model=None)
        stats = _BatchWindow()
        stats.sample(window)
        # Single-path inferences/fallbacks do not change these batch counters.
        self.assertEqual(stats.report()["filled_slots"], 0)
        self.assertIsNone(stats.report()["utilization_pct"])

        model.batch_backend = "DirectML"
        model.batch_size = 4
        model.batch_calls = 2
        model.batch_frames = 7
        stats.sample(window)
        report = stats.report()
        self.assertEqual(report["processed_images"], 7)
        self.assertEqual(report["configured_slot_capacity"], 8)
        self.assertEqual(report["actual_slot_capacity"], 8)
        self.assertEqual(report["utilization_pct"], 87.5)
        self.assertEqual(report["trt_calls_by_size"], {})

        # New engine counter reports actual capacity for DirectML tails.
        model = fake_model(size=4, backend="DirectML")
        model.batch_slots = 0
        window.model = model
        stats = _BatchWindow()
        stats.sample(window)
        model.batch_calls, model.batch_frames, model.batch_slots = 2, 7, 7
        stats.sample(window)
        report = stats.report()
        self.assertEqual(report["actual_slot_capacity"], 7)
        self.assertEqual(report["utilization_pct"], 100.0)

    def test_model_replacement_and_counter_reset_are_tracked(self):
        first = fake_model(size=4)
        window = SimpleNamespace(model=first, day_seg_model=None)
        stats = _BatchWindow()
        stats.sample(window)
        first.batch_calls, first.batch_frames = 2, 7
        stats.sample(window)

        replacement = fake_model(size=2)
        window.model = replacement
        stats.sample(window)  # baseline the newly selected model
        replacement.batch_calls, replacement.batch_frames = 1, 2
        stats.sample(window)
        # Reconfiguration can reset counters; count the new epoch, not a negative delta.
        replacement.batch_calls, replacement.batch_frames = 1, 1
        stats.sample(window)
        report = stats.report()
        self.assertEqual(report["successful_batch_calls"], 4)
        self.assertEqual(report["processed_images"], 10)
        self.assertEqual(report["configured_slot_capacity"], 12)
        self.assertEqual(report["actual_slot_capacity"], 12)

    def test_fairness_handles_zero_camera_and_reports_jain_index(self):
        report = _camera_fairness({"cam0": 4, "cam1": 2, "cam2": 0})
        self.assertEqual(report["min_mean_max"], [0, 2, 4])
        self.assertEqual(report["jain_index"], 0.6)
        self.assertIsNone(_camera_fairness({"cam0": 0})["jain_index"])


if __name__ == "__main__":
    unittest.main()
