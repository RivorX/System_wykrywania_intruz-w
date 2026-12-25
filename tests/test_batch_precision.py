import hashlib
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from utils.onnx_engine import OnnxModel
from utils.trt_batch import trusted_plan


class PrecisionTests(unittest.TestCase):
    def test_external_plan_requires_embedded_digest_and_matching_weights(self):
        with TemporaryDirectory() as tmp, patch.object(sys, "frozen", True, create=True), \
                patch.object(sys, "_MEIPASS", tmp, create=True), \
                patch.object(sys, "executable", str(Path(tmp) / "dist/monitor.exe")), \
                patch("utils.pyav_capture._cuda_driver_available", return_value=True):
            root = Path(tmp)
            base = root / "dist/models/base/yolo26m.onnx"
            base.parent.mkdir(parents=True)
            base.write_bytes(b"weights")
            plan = root / "dist/accelerator/yolo26m.b1.fp32.plan"
            plan.parent.mkdir()
            plan.write_bytes(b"engine")
            manifest = root / "build/extra-plans/plans.json"
            manifest.parent.mkdir(parents=True)
            data = json.dumps({plan.name: {"model": hashlib.sha256(b"weights").hexdigest(),
                                           "engine": hashlib.sha256(b"engine").hexdigest()}})
            (plan.parent / "plans.json").write_text(data)
            self.assertIsNone(trusted_plan(base, 1))
            manifest.write_text(data)
            self.assertEqual(trusted_plan(base, 1), (b"engine", "fp32"))
            base.write_bytes(b"other")
            self.assertIsNone(trusted_plan(base, 1))
            base.write_bytes(b"weights")
            plan.write_bytes(b"other")
            with self.assertRaises(ValueError):
                trusted_plan(base, 1)
            plan.unlink()
            self.assertIsNone(trusted_plan(base, 1))

    def test_single_plan_and_failure_preserve_frame_order_and_precision(self):
        model = OnnxModel.__new__(OnnxModel)
        model.provider, model.path, model.device_id = "DmlExecutionProvider", "test.onnx", 0
        model.trt_enabled, model.input_name = True, "images"
        model.session = Mock()
        model.session.get_outputs.return_value = [SimpleNamespace(shape=[1, 300, 6])]
        model.batch_calls = model.batch_frames = model.prepare_seconds = model.run_seconds = 0
        model.configure_batch(1)
        frames = [np.full((8, 16, 3), (0, 0, red), np.uint8) for red in (12, 34, 56)]
        outputs = [np.zeros((1, 300, 6), np.float32)]
        colors = []
        def gpu(tensor):
            if colors:
                raise RuntimeError("Device lost")
            colors.append(int(tensor[0, 320, 320, 0]))
            return outputs
        def fallback(inputs):
            colors.append(round(float(inputs["images"][0, 0, 320, 320]) * 255))
            return outputs
        model._run = fallback
        with patch("utils.trt_batch.trusted_plan", return_value=(b"plan", "fp32")) as load, \
                patch("utils.trt_batch.LeanBatch", return_value=SimpleNamespace(run=gpu)):
            self.assertEqual(len(list(model._forward(frames))), 3)
            load.assert_called_once()
        self.assertEqual(colors, [12, 34, 56])
        self.assertEqual((model.batch_backend, model.batch_precision), ("single", "fp32"))
        self.assertFalse(model.trt_enabled)

    def test_no_single_plan_probes_only_once_and_directml_opt_out_never_probes(self):
        model = OnnxModel.__new__(OnnxModel)
        model.provider, model.path, model.device_id = "DmlExecutionProvider", "test.onnx", 0
        model.session, model.input_name = Mock(), "images"
        model.session.get_outputs.return_value = [SimpleNamespace(shape=[1, 300, 6])]
        model._run = Mock(return_value=[np.zeros((1, 300, 6), np.float32)])
        frames = [np.zeros((8, 16, 3), np.uint8)] * 3
        for enabled in (False, True):
            model.trt_enabled = enabled
            model.configure_batch(1)
            with patch("utils.trt_batch.trusted_plan", return_value=None) as load:
                self.assertEqual(len(list(model._forward(frames))), 3)
                self.assertEqual(load.call_count, int(enabled))
        self.assertEqual(model._run.call_count, 6)

    def test_only_authenticated_manifest_pair_is_loaded(self):
        with TemporaryDirectory() as tmp, patch.object(sys, "frozen", True, create=True), \
                patch.object(sys, "_MEIPASS", tmp, create=True), \
                patch("utils.pyav_capture._cuda_driver_available", return_value=True):
            base = Path(tmp) / "models/base/n.onnx"
            base.parent.mkdir(parents=True)
            base.write_bytes(b"weights")
            directory = Path(tmp) / "build/accelerator"
            directory.mkdir(parents=True)
            manifest = directory / "plans.json"
            for mode in ("fp32", "bf16", "fp16"):
                plan = directory / f"n.b8.{mode}.plan"
                plan.write_bytes(b"engine")
                manifest.write_text(json.dumps({plan.name: {
                    "model": hashlib.sha256(base.read_bytes()).hexdigest(),
                    "engine": hashlib.sha256(plan.read_bytes()).hexdigest(),
                }}))
                self.assertEqual(trusted_plan(base, 8), (b"engine", mode))
                self.assertIsNone(trusted_plan(base, 4))
                plan.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    trusted_plan(base, 8)
            base.write_bytes(b"other weights")
            self.assertIsNone(trusted_plan(base, 8))

    def test_incompatible_gpu_reverts_to_fp32_directml(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp) / "n.onnx"
            base.write_bytes(b"weights")
            model = OnnxModel.__new__(OnnxModel)
            model.path, model.device_id, model.imgsz = str(base), 0, 640
            model._dml_graphs = {}
            model.batch_path, model.batch_size, model.trt_enabled = None, 8, True
            model.session = Mock()
            model.session.get_outputs.return_value = [SimpleNamespace(shape=[1, 300, 6])]
            dml = Mock()
            dml.get_providers.return_value = ["DmlExecutionProvider"]
            dml.get_modelmeta.return_value.custom_metadata_map = {
                "base_sha256": hashlib.sha256(base.read_bytes()).hexdigest(), "precision": "fp32"}
            dml.get_inputs.return_value = [SimpleNamespace(name="rgb", type="tensor(uint8)", shape=[8,640,640,3])]
            dml.get_outputs.return_value = [SimpleNamespace(shape=[8,300,6])]
            model._create_session = Mock(return_value=dml)
            with patch("utils.trt_batch.trusted_plan", return_value=(b"plan", "fp16")), \
                    patch("utils.trt_batch.LeanBatch") as lean:
                model._load_batch()
                self.assertEqual((model.batch_backend, model.batch_precision), ("TensorRT", "fp16"))
                lean.side_effect = RuntimeError("unsupported")
                model._load_batch()
                self.assertEqual((model.batch_backend, model.batch_precision), ("DirectML", "fp32"))
                model.batch_session = None
                model._load_batch()
                self.assertIs(model.batch_session, dml)
                model._create_session.assert_called_once()
