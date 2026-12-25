from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from utils.onnx_engine import OnnxModel


class FakeSession:
    def __init__(self, fail_run=False):
        self.fail_run = fail_run

    def get_providers(self):
        return ["DmlExecutionProvider", "CPUExecutionProvider"] if self.fail_run else ["CPUExecutionProvider"]

    def get_inputs(self):
        return [SimpleNamespace(type="tensor(float)", shape=[1, 3, 640, 640], name="images")]

    def get_outputs(self):
        return [SimpleNamespace(shape=[1, 300, 6])]

    def get_modelmeta(self):
        return SimpleNamespace(custom_metadata_map={})

    def run(self, _outputs, _inputs):
        if self.fail_run:
            raise RuntimeError("DML device lost")
        return [np.zeros((1, 300, 6), dtype=np.float32)]


class ProviderTests(unittest.TestCase):
    def test_auto_uses_cpu_when_dml_unavailable(self):
        with (
            patch("utils.onnx_engine.ort.get_available_providers", return_value=["CPUExecutionProvider"]),
            patch("utils.onnx_engine.ort.InferenceSession", return_value=FakeSession()) as create,
        ):
            model = OnnxModel("model.onnx")
        self.assertEqual(model.provider, "CPUExecutionProvider")
        self.assertIn("unavailable", model.fallback_reason)
        self.assertEqual(create.call_args.kwargs["providers"], ["CPUExecutionProvider"])

    def test_auto_falls_back_when_dml_initialization_fails(self):
        with (
            patch("utils.onnx_engine.ort.get_available_providers", return_value=["DmlExecutionProvider"]),
            patch(
                "utils.onnx_engine.ort.InferenceSession",
                side_effect=[RuntimeError("adapter unavailable"), FakeSession()],
            ) as create,
        ):
            model = OnnxModel("model.onnx", device_id=2)
        self.assertEqual(model.provider, "CPUExecutionProvider")
        self.assertIn("adapter unavailable", model.fallback_reason)
        first = create.call_args_list[0].kwargs
        self.assertEqual(first["providers"], [("DmlExecutionProvider", {"device_id": 2})])
        self.assertFalse(first["sess_options"].enable_mem_pattern)

    def test_run_failure_retries_once_on_cpu_and_records_fallback(self):
        dml = FakeSession(fail_run=True)
        cpu = FakeSession()
        with (
            patch("utils.onnx_engine.ort.get_available_providers", return_value=["DmlExecutionProvider"]),
            patch("utils.onnx_engine.ort.InferenceSession", side_effect=[dml, cpu]),
        ):
            model = OnnxModel("model.onnx")
            outputs = model._run({"images": np.zeros((1, 3, 640, 640), dtype=np.float32)})
        self.assertEqual(outputs[0].shape, (1, 300, 6))
        self.assertEqual(model.provider, "CPUExecutionProvider")
        self.assertIn("device lost", model.fallback_reason)
        self.assertIs(model.session, cpu)

    def test_auto_reports_silent_cpu_selection(self):
        with (
            patch("utils.onnx_engine.ort.get_available_providers", return_value=["DmlExecutionProvider"]),
            patch("utils.onnx_engine.ort.InferenceSession", return_value=FakeSession()),
        ):
            model = OnnxModel("model.onnx")
        self.assertEqual(model.provider, "CPUExecutionProvider")
        self.assertIn("selected CPU", model.fallback_reason)

    def test_cpu_is_fixed_opt_out(self):
        with (
            patch("utils.onnx_engine.ort.get_available_providers") as available,
            patch("utils.onnx_engine.ort.InferenceSession", return_value=FakeSession()),
        ):
            model = OnnxModel("model.onnx", device="cpu")
        available.assert_not_called()
        self.assertEqual(model.provider, "CPUExecutionProvider")
        self.assertIsNone(model.fallback_reason)


if __name__ == "__main__":
    unittest.main()
