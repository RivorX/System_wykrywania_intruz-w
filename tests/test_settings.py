from pathlib import Path
import sys
from types import SimpleNamespace
from types import ModuleType
import unittest
from unittest.mock import patch

# Model resolution is unit-tested with a fake session constructor; importing
# the native ONNX Runtime DLL is intentionally outside this unit's scope.
onnx_engine_stub = ModuleType("utils.onnx_engine")
onnx_engine_stub.OnnxModel = object
sys.modules.setdefault("utils.onnx_engine", onnx_engine_stub)

from monitor import models
from monitor.models import ModelsMixin
from monitor.model_quality import choose_model_size


class _App(ModelsMixin):
    def __init__(self, base: Path, seg_name: str):
        self.model_cfg = {
            "name": "detect.onnx",
            "local_weights_dir": str(base),
            "day_segmentation": {
                "enabled": True,
                "name": seg_name,
                "local_weights_dir": str(base),
            },
        }
        self.inference_cfg = {"device": "auto", "device_id": 2, "conf": 0.3, "max_det": 40}
        self.uniform_cfg = {"enabled": True}
        self._loaded_device = ("auto", 2)
        self.model = object()
        self.model_reference = "previous"
        self.current_model_path = Path("previous.onnx")
        self.day_seg_model = object()
        self.day_seg_model_reference = "previous-seg"
        self.current_day_seg_model_path = Path("previous-seg.onnx")
        self.logs = []

    def _device_request(self):
        return self.inference_cfg["device"], self.inference_cfg["device_id"]

    def _refresh_provider_status(self):
        pass

    def _log_active_model_runtime(self, *, reason):
        pass

    def _log(self, message):
        self.logs.append(message)


class ModelSwitchingTests(unittest.TestCase):
    def test_bad_segmentation_model_keeps_both_previous_models(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            (base / "detect.onnx").touch()
            (base / "wrong-seg.onnx").touch()
            created = []

            def fake_model(path, device, device_id):
                created.append((Path(path).name, device, device_id))
                return SimpleNamespace(task="detect", provider="DmlExecutionProvider", fallback_reason=None,
                                       configure_batch=lambda size: self.assertEqual(size, 8))

            app = _App(base, "wrong-seg.onnx")
            old_model, old_seg = app.model, app.day_seg_model
            with patch.object(models, "OnnxModel", fake_model):
                with self.assertRaisesRegex(ValueError, "Expected a segmentation model"):
                    app._load_model()

            self.assertIs(app.model, old_model)
            self.assertIs(app.day_seg_model, old_seg)
            self.assertEqual(app.model_reference, "previous")
            self.assertEqual(app.current_model_path, Path("previous.onnx"))
            self.assertEqual(created, [("detect.onnx", "auto", 2), ("wrong-seg.onnx", "auto", 2)])

    def test_valid_models_commit_together_and_keep_directml_request(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            detect = base / "detect.onnx"
            seg = base / "person-seg.onnx"
            detect.touch()
            seg.touch()

            def fake_model(path, device, device_id):
                return SimpleNamespace(
                    task="segment" if "-seg" in Path(path).name else "detect",
                    provider="DmlExecutionProvider",
                    fallback_reason=None,
                    configure_batch=lambda size: self.assertEqual(size, 8),
                )

            app = _App(base, seg.name)
            with patch.object(models, "OnnxModel", fake_model):
                app._load_model()

            self.assertEqual(app.current_model_path, detect)
            self.assertEqual(app.current_day_seg_model_path, seg)
            self.assertTrue(app.model_cfg["selected_model_path"].endswith("detect.onnx"))
            self.assertTrue(
                app.model_cfg["day_segmentation"]["selected_model_path"].endswith("person-seg.onnx")
            )
            self.assertEqual(app._loaded_device, ("auto", 2))
            self.assertEqual(app.predict_kwargs["imgsz"], 640)


class ModelQualitySelectionTests(unittest.TestCase):
    def test_selects_highest_pair_within_multi_camera_budget(self):
        measured = {"n": 8.0, "s": 15.0, "m": 45.0}
        self.assertEqual(
            choose_model_size(measured, enabled_source_count=2, target_fps_per_source=20),
            "s",
        )

    def test_chooses_fastest_when_no_pair_meets_budget(self):
        measured = {"n": 90.0, "s": 150.0, "m": 220.0}
        self.assertEqual(
            choose_model_size(measured, enabled_source_count=4, target_fps_per_source=30),
            "n",
        )

    def test_ignores_missing_sizes_and_returns_none_when_empty(self):
        self.assertEqual(
            choose_model_size({"s": 20.0}, enabled_source_count=1, target_fps_per_source=10),
            "s",
        )
        self.assertIsNone(choose_model_size({}, enabled_source_count=1, target_fps_per_source=10))
