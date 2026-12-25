from types import SimpleNamespace
import ctypes
import gc
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import cv2
import numpy as np
from utils.onnx_engine import OnnxModel
from utils.trt_batch import LeanBatch


class FakeBatch:
    def __init__(self):
        self.calls = 0

    def run(self, names, feed):
        self.calls += 1
        images = feed["rgb"]
        rows = np.zeros((len(images), 300, 6), np.float32)
        rows[:, 0, :4] = (120, 130, 500, 530)
        rows[:, 0, 4] = images[:, 320, 320, 0] / 255
        return [rows]


def model():
    m = OnnxModel.__new__(OnnxModel)
    m.batch_size = 8
    m.batch_backend = "DirectML"
    m.batch_session = FakeBatch()
    m._dml_graphs = {}
    m.provider = "DmlExecutionProvider"
    m.names, m.task = {0: "person"}, "detect"
    m.batch_calls = m.batch_frames = m.prepare_seconds = m.run_seconds = 0
    m.input_name = "images"
    return m


class GpuBatchTests(unittest.TestCase):
    def test_directml_repeated_partial_loads_once_and_preserves_input_order(self):
        for fail in (False, True):
            with self.subTest(fail=fail):
                m = model()
                m._workload, m._slow_batches = None, 0
                m.batch_size, m._partial_calls = 4, 0
                m._tail_plans, m._batch_paths = {}, {2: Path("half.onnx")}
                half = FakeBatch()
                m._directml_graph = Mock(return_value=half)
                if fail:
                    m._directml_graph.side_effect = ValueError("invalid graph")
                frames = [np.full((8, 8, 3), (0, 0, red), np.uint8) for red in (120, 171)]
                for _ in range(5):
                    results = m.predict(m.stage(frames, 0))
                    self.assertEqual([round(float(r.boxes.conf[0])*255) for r in results], [120, 171])
                m._directml_graph.assert_called_once_with(Path("half.onnx"), 2)
                self.assertEqual((m.batch_session.calls, half.calls), (5, 0) if fail else (3, 2))
                self.assertEqual((m.batch_frames, m.batch_slots), (10, 20 if fail else 16))

    def test_tensor_rt_download_only_live_rows_of_all_outputs(self):
        session = LeanBatch.__new__(LeanBatch)
        tensor = np.zeros((4, 2, 2, 3), np.uint8)
        outputs = [np.zeros((4, 300, 6), np.float32), np.zeros((4, 32, 8, 8), np.float32)]
        session.shapes = [tensor.shape] + [o.shape for o in outputs]
        session.staging = [SimpleNamespace(acquire=Mock(return_value=o)) for o in outputs]
        session.warmed, session.graph, session.stream, session.done = True, 1, 2, 3
        session.buffers = [4, 5, 6]
        session.cuda = Mock()
        for method in ("cudaMemcpyAsync", "cudaGraphLaunch", "cudaEventRecord", "cudaEventSynchronize"):
            getattr(session.cuda, method).return_value = 0
        result = session.run_prefix(tensor, 3)
        self.assertEqual([r.shape for r in result], [o[:3].shape for o in outputs])
        sizes = [c.args[2].value for c in session.cuda.cudaMemcpyAsync.call_args_list]
        self.assertEqual(sizes, [tensor.nbytes] + [o[:3].nbytes for o in outputs])
        for invalid in (0, 5):
            with self.assertRaises(ValueError):
                session.run_prefix(tensor, invalid)

    def test_pinned_input_survives_sliced_batch_and_allocation_failure_falls_back(self):
        memory = (ctypes.c_ubyte * 24)()
        def allocate(address, size, flags):
            self.assertEqual(size.value, 24)
            ctypes.cast(address, ctypes.POINTER(ctypes.c_void_p))[0] = ctypes.addressof(memory)
            return 0
        session = LeanBatch.__new__(LeanBatch)
        session.cuda = SimpleNamespace(cudaHostAlloc=allocate, cudaFreeHost=Mock())
        shape = (2, 2, 2, 3)
        view = session.allocate_input(shape)[:1]
        view.fill(17)
        self.assertEqual(memory[0], 17)
        session.cuda.cudaFreeHost.assert_not_called()
        del view
        gc.collect()
        session.cuda.cudaFreeHost.assert_called_once()
        session.cuda.cudaHostAlloc = Mock(return_value=2)
        fallback = session.allocate_input(shape)
        self.assertEqual((fallback.shape, fallback.dtype), (shape, np.uint8))
        self.assertTrue(fallback.flags.c_contiguous)

    def test_directml_single_rgb_validates_weights_and_replays_on_failure(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "test.onnx"
            path.write_bytes(b"weights")
            path.with_suffix(".b1.fp32.onnx").touch()
            for valid in (True, False):
                m = model()
                m.path, m.device_id, m.trt_enabled = str(path), 0, False
                m.session = Mock()
                m.session.get_outputs.return_value = [SimpleNamespace(shape=[1, 300, 6])]
                rgb = Mock()
                rgb.get_providers.return_value = [m.provider]
                rgb.get_inputs.return_value = [
                    SimpleNamespace(name="rgb", type="tensor(uint8)", shape=[1, 640, 640, 3])
                ]
                rgb.get_outputs.return_value = m.session.get_outputs()
                rgb.get_modelmeta.return_value.custom_metadata_map = {
                    "base_sha256": hashlib.sha256(b"weights").hexdigest() if valid else "wrong",
                    "precision": "fp32",
                }
                reds = []
                def run_rgb(names, feed):
                    if reds:
                        raise RuntimeError("device lost")
                    reds.append(int(feed["rgb"][0, 320, 320, 0]))
                    return FakeBatch().run(names, feed)

                def run_float(feed):
                    reds.append(round(float(feed["images"][0, 0, 320, 320]) * 255))
                    return [np.zeros((1, 300, 6), np.float32)]

                rgb.run.side_effect = run_rgb
                m._create_session = Mock(return_value=rgb)
                m._run = Mock(side_effect=run_float)
                m.configure_batch(1)
                frames = [np.full((8, 16, 3), (3, 5, r), np.uint8) for r in (12, 34, 56)]
                self.assertEqual(len(list(m._forward(frames))), 3)
                self.assertEqual(reds, [12, 34, 56])
                m._create_session.assert_called_once()
                self.assertEqual(rgb.run.call_count, 2 if valid else 0)
                self.assertEqual(m._run.call_count, 2 if valid else 3)
                self.assertEqual(m.batch_backend, "single")

    def test_partial_trt_dispatch_uses_smallest_plan_without_changing_primary(self):
        m = model()
        m.batch_backend, m.batch_precision = "TensorRT", "fp16"
        m.plan_calls, m._tail_plans = {}, {}
        sizes = []
        def run(images):
            sizes.append(len(images))
            return FakeBatch().run(None, {"rgb": images})
        m.batch_session = SimpleNamespace(run=run)
        m._open_plan = Mock(return_value=(SimpleNamespace(run=run), "fp32"))
        for count in (1, 2, 3, 4, 8, 2):
            frames = [np.full((8, 8, 3), (0, 0, 100+i), np.uint8) for i in range(count)]
            results = m.predict(m.stage(frames, 0))
            self.assertEqual([round(float(r.boxes.conf[0])*255) for r in results], list(range(100, 100+count)))
        self.assertEqual(sizes, [1, 2, 4, 8, 8, 2])
        self.assertEqual(m._open_plan.call_count, 3)
        self.assertEqual(m.plan_calls, {1: 1, 2: 2, 4: 1, 8: 2})
        self.assertEqual((m.batch_size, m.batch_precision), (8, "fp16"))

    def test_failed_tail_retries_original_batch_and_quarantines_only_bad_size(self):
        m = model()
        m.batch_size, m.batch_backend = 4, "TensorRT"
        m.plan_calls, m._tail_plans = {}, {}
        m.batch_session = SimpleNamespace(run=lambda rgb: FakeBatch().run(None, {"rgb": rgb}))
        bad = Mock(side_effect=RuntimeError("tail failed"))
        m._open_plan = Mock(return_value=(SimpleNamespace(run=bad), "fp32"))
        frames = [np.full((8, 8, 3), (0, 0, v), np.uint8) for v in (120, 130)]
        for _ in range(2):
            results = m.predict(m.stage(frames, 0))
            self.assertEqual([round(float(r.boxes.conf[0])*255) for r in results], [120, 130])
        bad.assert_called_once()
        self.assertEqual(m.plan_calls, {4: 2})
        self.assertEqual(m.batch_backend, "TensorRT")

    def test_capacity_change_during_staging_rechunks_all_frames(self):
        m = model()
        frames = [np.zeros((16, 16, 3), np.uint8)] * 8
        prepare = m._batch_input

        def shrink(*args, **kwargs):
            m.batch_size = 4
            return prepare(*args, **kwargs)

        m._batch_input = shrink
        staged = m.stage(frames, 0)
        self.assertEqual(staged.prepared[0].shape[0], 8)
        self.assertIs(m.stage(frames, 1), frames)
        self.assertEqual(len(m.predict(staged)), 8)
        self.assertEqual(m.batch_session.calls, 2)

    def test_partial_batch_returns_only_requested_slots_and_preserves_geometry(self):
        m = model()
        frames = [np.full((h, w, 3), (2, 77, v), np.uint8)
                  for (h, w), v in zip([(720, 1280), (641, 319), (320, 640), (640, 640), (480, 640)],
                                       [120, 130, 140, 150, 160])]
        staged = m.stage(frames, 0)
        other = m.stage([np.zeros_like(frame) for frame in frames], 1)
        self.assertFalse(np.shares_memory(staged.prepared[0], other.prepared[0]))
        results = m.predict(staged)
        self.assertEqual(len(results), len(frames))
        self.assertEqual(m.batch_session.calls, 1)
        for i, (frame, result) in enumerate(zip(frames, results)):
            expected = cv2.cvtColor(m._letterbox(frame)[0], cv2.COLOR_BGR2RGB)
            np.testing.assert_array_equal(staged.prepared[0][i], expected)
            self.assertEqual(result.orig_shape, frame.shape[:2])
            self.assertAlmostEqual(result.boxes.conf[0], (120+i*10)/255, places=6)

    def test_batch_failure_replays_each_image_once_and_disables_bad_sidecar(self):
        m = model()
        m.batch_session = SimpleNamespace(run=lambda *_: (_ for _ in ()).throw(RuntimeError("bad plan")))
        calls = []
        def run(feed):
            calls.append(feed["images"].shape)
            return [np.zeros((1, 300, 6), np.float32)]
        m._run = run
        self.assertEqual(len(m.predict([np.zeros((64, 64, 3), np.uint8)] * 8)), 8)
        self.assertEqual(calls, [(1, 3, 640, 640)] * 8)
        self.assertEqual(m.batch_size, 1)
        self.assertEqual(m.batch_reason, "bad plan")
