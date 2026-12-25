from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import utils.onnx_engine  # noqa: F401 - load the native runtime before Qt on Windows
from monitor.adaptive import AdaptiveMixin, portable_model_config
from monitor.models import ModelsMixin
from monitor.common import SourceRuntime


class Monitor(AdaptiveMixin, ModelsMixin):
    def __init__(self):
        self._init_quality_scheduler()
        self._provider_state = ("DmlExecutionProvider", "DmlExecutionProvider")
        self.inference_cfg = {"model_selection": "auto"}
        self.runtime_cfg = {}
        self.uniform_cfg = {"enabled": True}
        self.model_target_fps = 0
        self.settings_dirty = False
        self.model_selection_status_label = Mock()
        self._log = Mock()
        self._stop_inference_worker = Mock()
        self.runtimes = {}
        self.model_cfg = {"local_weights_dir": ""}


class AdaptationTests(unittest.TestCase):
    def test_external_selection_not_required_for_restart(self):
        model = {
            "name": "yolo26m.onnx",
            "selected_model_path": "d:/old/pack.onnx",
            "day_segmentation": {"enabled": False, "name": "yolo26m-seg.onnx"},
        }
        saved = portable_model_config(model, {"model_selection": "auto"})
        self.assertEqual(saved["name"], "yolo26n.onnx")
        self.assertEqual(saved["selected_model_path"], "")
        self.assertFalse(saved["day_segmentation"]["enabled"])
        self.assertEqual(portable_model_config(model, {"model_selection": "manual"}), model)
        self.assertEqual(model["name"], "yolo26m.onnx")

    def test_inflight_calibration_superseded_by_new_camera_count(self):
        w = Monitor()
        w._tick_quality(1, 1.0)
        job = Future()
        w._quality_job = w._quality_key, job
        job.set_result((("m", 15.0, 1), object()))
        w._tick_quality(16, 1.1)
        w._stop_inference_worker.assert_not_called()
        self.assertIsNone(w._quality_job)
        self.assertGreater(w._quality_deadline, 1.1)

    def test_manual_mode_does_not_start_probe(self):
        w = Monitor()
        w.inference_cfg["model_selection"] = "manual"
        w._tick_quality(8, 10)
        w._tick_quality(8, 30)
        self.assertIsNone(w._quality_job)

    def test_late_tensorrt_activation_cancels_pending_512_switch(self):
        w = Monitor()
        w._quality_step = "n512"
        w.model = Mock(batch_backend="single")
        w._tick_quality(8, 1.0)
        job = Future()
        w._quality_job = w._quality_key, job
        job.set_result((("n512", 4., 8), object()))
        w.model.batch_backend = "TensorRT"
        w._tick_quality(8, 1.1)
        w._stop_inference_worker.assert_not_called()
        self.assertIsNone(w._quality_job)
        self.assertGreater(w._quality_deadline, 1.1)

    def test_bad_latency_never_selects_a_model_under_pressure(self):
        with TemporaryDirectory() as root:
            w = Monitor()
            w.model_cfg = {"local_weights_dir": root}
            w.uniform_cfg["enabled"] = False
            for size in "ns":
                (Path(root) / f"yolo26{size}.onnx").touch()
            with patch.object(w, "_measure_model_pair_latency",
                              side_effect=[(float("nan"), "cpu"), (30., "cpu")]):
                self.assertEqual(w._calibrate_auto_model_pair(16)[0], "s")

    def test_hardware_choice_and_failed_optional_probe(self):
        with TemporaryDirectory() as root:
            w = Monitor()
            w.model_cfg = {"local_weights_dir": root}
            for size in "nsm":
                for suffix in ("", "-seg"):
                    (Path(root) / f"yolo26{size}{suffix}.onnx").touch()

            def latency(detect, seg):
                if detect.stem.endswith("s"):
                    raise RuntimeError("unavailable")
                return (8 if detect.stem.endswith("n") else 35), "DmlExecutionProvider"

            with patch.object(w, "_measure_model_pair_latency", side_effect=latency):
                self.assertEqual(w._calibrate_auto_model_pair(1)[0], "m")
                self.assertEqual(w._calibrate_auto_model_pair(8)[0], "n")
                w._quality_cancel.set()
                self.assertIsNone(w._calibrate_auto_model_pair(1))

    def test_auto_uses_n640_when_it_meets_budget(self):
        with TemporaryDirectory() as root:
            w = Monitor()
            w.model_cfg = {"local_weights_dir": root}
            w.uniform_cfg["enabled"] = False
            for name in ("yolo26n.onnx", "yolo26n-512.onnx"):
                (Path(root) / name).touch()
            with patch.object(w, "_measure_model_pair_latency", return_value=(8.0, "CPUExecutionProvider")):
                choice = w._calibrate_auto_model_pair(1)
            self.assertEqual(choice[0], "n")

    def test_n512_is_used_when_n640_cannot_meet_multi_camera_budget(self):
        with TemporaryDirectory() as root:
            w = Monitor()
            w.model_cfg = {"local_weights_dir": root}
            w.uniform_cfg["enabled"] = False
            w._auto_allow_512 = True
            for name in ("yolo26n.onnx", "yolo26n-512.onnx"):
                (Path(root) / name).touch()
            def latency(detect, _seg):
                return (10.0 if "512" not in detect.stem else 6.0), "CPUExecutionProvider"
            with patch.object(w, "_measure_model_pair_latency", side_effect=latency):
                choice = w._calibrate_auto_model_pair(8)
            self.assertEqual(choice[0], "n512")

    def test_tensor_rt_blocks_auto_512_fallback(self):
        w = Monitor()
        w.model = Mock(batch_backend="TensorRT")
        w._quality_pressure = True
        self.assertFalse(w._auto_512_allowed())

    def test_pressure_hysteresis_keeps_512_at_10_1_fps_without_oscillation(self):
        w = Monitor()
        runtime = SourceRuntime(source={"name": "cam"})
        runtime.infer_fps = 9.0
        runtime.source_fps = 30.0
        w.runtimes["cam"] = runtime
        w.settings_dirty = True
        w.current_model_path = Path("yolo26n.onnx")
        for now in (1.0, 6.1):
            w._tick_quality(1, now)
        self.assertTrue(w._quality_pressure)
        runtime.infer_fps = 10.1
        for now in (7.0, 22.0, 40.0):
            w._tick_quality(1, now)
        self.assertTrue(w._quality_pressure)
