import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from monitor.capture import CaptureMixin
from monitor.live import LiveMixin
from monitor.worker import WorkerMixin
from monitor.common import SourceRuntime
from utils.onnx_engine import OnnxModel, cpu_parallelism


class HardwareProfiles(unittest.TestCase):
    def test_auto_fps_allows_fresh_frames_and_respects_manual_cap(self):
        worker = WorkerMixin()
        worker.model_target_fps = 0
        worker.view_target_fps = 30
        worker._writer_warning_ts = worker._writer_pressure_count = 0
        worker._log = lambda message: None
        worker._register_event_writer_pressure()
        self.assertEqual(worker._effective_view_target_fps(), 30)
        self.assertEqual(worker._effective_model_target_fps(), float("inf"))
        worker.model_target_fps = 7
        self.assertEqual(worker._effective_model_target_fps(), 7)

    def test_capture_pressure_is_observed_and_clears(self):
        monitor = LiveMixin()
        model = SimpleNamespace()
        rt = SourceRuntime({"name": "a"})
        rt.source_fps = 25
        monitor.runtimes = {"a": rt}
        for t, seq, expected in [(10, 10, False), (12, 30, True), (14, 80, False)]:
            rt.capture_latest_seq = seq
            monitor._sample_capture_pressure(model, t)
            self.assertEqual(model._capture_pressure, expected)

    def test_alternating_input_sizes_preserve_pixels_and_padding(self):
        frame = np.full((720, 1280, 3), (0, 100, 255), np.uint8)
        for side in (640, 512, 640):
            tensor, scale, x, y = OnnxModel._prepare_input(frame, side)
            self.assertEqual(tensor.shape, (1, 3, side, side))
            self.assertEqual((scale, x, y), (side / 1280, 0, (side - round(720 * scale)) // 2))
            np.testing.assert_allclose(tensor[0, :, 0, 0], 114 / 255, rtol=1e-6)
            np.testing.assert_allclose(tensor[0, :, y, 0], [1, 100 / 255, 0], rtol=1e-6)

    def test_cpu_uses_available_affinity_and_reacts_to_sustained_slowdown(self):
        for count in (1, 2, 4, 8, 12, 64):
            self.assertEqual(cpu_parallelism(count), (count, 1))
        model = OnnxModel.__new__(OnnxModel)
        model._workload = model._cpu_capacity = model.cpu_workers = 12
        model._cpu_samples = []
        model._capture_pressure = False
        with patch("utils.onnx_engine.time.monotonic", return_value=50):
            for _ in range(8):
                model._time_cpu_batch(12, 0.4)
            self.assertEqual(model.cpu_workers, 9)
            for _ in range(8):
                model._time_cpu_batch(9, 0.1)
            self.assertEqual(model.cpu_workers, 9)
        with patch("utils.onnx_engine.time.monotonic", return_value=70):
            for _ in range(8):
                model._time_cpu_batch(9, 0.1)
            self.assertEqual(model.cpu_workers, 10)

    def test_batch_adapts_to_sources_and_does_not_retry_rejected_size(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp) / "model.onnx"
            for n in (2, 4, 8):
                base.with_suffix(f".b{n}.fp32.onnx").touch()
            model = OnnxModel.__new__(OnnxModel)
            model.path = str(base)
            model.provider = "DmlExecutionProvider"
            model.configure_batch(8)
            for count, size in [(1, 1), (3, 2), (6, 4), (32, 8)]:
                model._workload = count
                model._adapt_batch()
                self.assertEqual(model.batch_size, size)
            model._reduce_batch()
            self.assertEqual(model.batch_size, 4)
            model._workload = 31
            model._adapt_batch()
            self.assertEqual(model.batch_size, 4)
            model.configure_batch(1)
            self.assertEqual(model.batch_size, 1)

    def test_smaller_batch_reprepares_staged_frames_in_order(self):
        with TemporaryDirectory() as tmp:
            model = OnnxModel.__new__(OnnxModel)
            model.provider = "DmlExecutionProvider"
            model.path = str(Path(tmp) / "model.onnx")
            for n in (2, 4):
                Path(model.path).with_suffix(f".b{n}.fp32.onnx").touch()
            model.configure_batch(4)
            model._workload = 4
            model.batch_calls = model.batch_frames = model.prepare_seconds = model.run_seconds = 0
            seen = []
            def run(names, feed):
                self.assertEqual(feed["rgb"].shape, (2, 640, 640, 3))
                seen.extend(feed["rgb"][:, 320, 320, 0].tolist())
                return [np.zeros((2, 300, 6), np.float32)]
            def load():
                if model.batch_size == 4:
                    raise RuntimeError("insufficient memory")
                model.batch_backend = "DirectML"
                model.batch_session = SimpleNamespace(run=run)
            frames = [np.full((16, 16, 3), n, np.uint8) for n in range(4)]
            with patch.object(model, "_load_batch", side_effect=load):
                results = list(model._forward(model.stage(frames, 0)))
            self.assertEqual(len(results), 4)
            self.assertEqual(seen, [0, 1, 2, 3])
            self.assertEqual(model.batch_size, 2)

    def test_short_hardware_sessions_switch_only_failed_camera_to_cpu(self):
        owner = CaptureMixin()
        owner._queue_async_notice = lambda _: None
        rt = SourceRuntime({"type": "stream", "name": "a"})
        other = SourceRuntime({"type": "stream", "name": "b"})
        remote = SimpleNamespace(acceleration=2, service=SimpleNamespace(closed=False), sequence=2)
        owner._note_stream_failure(rt, remote)
        self.assertEqual(rt.decoder_cpu_until, 0)
        owner._note_stream_failure(rt, remote)
        self.assertGreater(rt.decoder_cpu_until, 0)
        self.assertEqual(other.decoder_cpu_until, 0)
        rt.release()
        self.assertEqual(rt.decoder_cpu_until, 0)
