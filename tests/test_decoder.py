import unittest
from types import ModuleType
from unittest.mock import patch
import sys

import numpy as np
import cv2

from utils.inference_utils import _PrefetchedCapture, open_capture
from utils.pyav_capture import PyAVCapture


class FakeCapture:
    def __init__(self, *, opened=True, acceleration=2, read_ok=True):
        self.opened = opened
        self.acceleration = acceleration
        self.read_ok = read_ok
        self.released = False
        self.reads = 0
        self.grabs = 0
        self.set_calls = []

    def isOpened(self):
        return self.opened

    def get(self, prop):
        return self.acceleration if prop == cv2.CAP_PROP_HW_ACCELERATION else 0

    def read(self):
        self.reads += 1
        return self.read_ok, np.ones((2, 2, 3), np.uint8) if self.read_ok else None

    def release(self):
        self.released = True

    def set(self, prop, value):
        self.set_calls.append((prop, value))
        return True

    def grab(self):
        self.grabs += 1
        return True


class VideoDecoderTests(unittest.TestCase):
    def test_pyav_auto_uses_cuda_only_when_nvidia_driver_is_present(self):
        av_module = ModuleType("av")
        av_module.__path__ = []
        av_module.open = lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("no decoder"))
        codec_module = ModuleType("av.codec")
        codec_module.__path__ = []
        hwaccel_module = ModuleType("av.codec.hwaccel")

        class HWAccel:
            def __init__(self, name, **kwargs):
                requested_accelerations.append(name)

        requested_accelerations = []
        hwaccel_module.HWAccel = HWAccel
        with patch.dict(sys.modules, {
            "av": av_module,
            "av.codec": codec_module,
            "av.codec.hwaccel": hwaccel_module,
        }), patch("utils.pyav_capture._cuda_driver_available", return_value=False):
            self.assertIsNone(PyAVCapture.open({"type": "video", "value": "clip.mp4"}))
        self.assertEqual(requested_accelerations, ["d3d11va"])

        requested_accelerations.clear()
        with patch.dict(sys.modules, {
            "av": av_module,
            "av.codec": codec_module,
            "av.codec.hwaccel": hwaccel_module,
        }), patch("utils.pyav_capture._cuda_driver_available", return_value=True):
            self.assertIsNone(PyAVCapture.open({"type": "video", "value": "clip.mp4"}))
        self.assertEqual(requested_accelerations, ["cuda", "d3d11va"])

    def test_pyav_nv12_conversion_matches_opencv_reference(self):
        from types import SimpleNamespace
        class Plane(bytearray):
            line_size = 8

        frame = SimpleNamespace(
            height=4, width=4, format=SimpleNamespace(name="nv12"), colorspace=2, color_range=1,
            planes=[Plane([80] * 32), Plane([90, 150] * 8)],
        )
        dst = np.empty((4, 4, 3), np.uint8)
        result = PyAVCapture._convert(frame, dst)
        reference = cv2.cvtColor(
            np.array([[80] * 4] * 4 + [[90, 150] * 2] * 2, np.uint8), cv2.COLOR_YUV2BGR_NV12
        )
        self.assertIs(result, dst)
        self.assertTrue(np.array_equal(result, reference))

    def test_pyav_adapter_seek_and_prefetched_frame_contract(self):
        class Stream:
            average_rate = 25
            base_rate = 25
            frames = 100
            time_base = 1 / 25
            codec_context = type("Codec", (), {"width": 4, "height": 2})()

        class Container:
            def __init__(self):
                self.seeks = []
                self.closed = False

            def decode(self, _stream):
                yield from []

            def seek(self, offset, **kwargs):
                self.seeks.append((offset, kwargs))

            def close(self):
                self.closed = True

        container = Container()
        capture = PyAVCapture(container, Stream(), hardware_name="d3d11va")
        capture._prefetched = np.ones((2, 4, 3), np.uint8)
        self.assertEqual(capture.get(cv2.CAP_PROP_HW_ACCELERATION), 2)
        self.assertEqual(capture.get(cv2.CAP_PROP_FPS), 25)
        self.assertTrue(capture.read()[0])
        self.assertTrue(capture.set(cv2.CAP_PROP_POS_FRAMES, 0))
        self.assertEqual(container.seeks[0][0], 0)
        capture.release()
        self.assertTrue(container.closed)

    def test_prefetch_survives_buffer_size_set_and_supports_read_dst(self):
        underlying = FakeCapture()
        first = np.full((2, 2, 3), 9, np.uint8)
        capture = _PrefetchedCapture(underlying, first)
        self.assertTrue(capture.set(cv2.CAP_PROP_BUFFERSIZE, 1))
        destination = np.zeros_like(first)
        ok, frame = capture.read(destination)
        self.assertTrue(ok)
        self.assertIs(frame, destination)
        self.assertTrue(np.array_equal(destination, first))
        self.assertEqual(underlying.reads, 0)

    def test_prefetch_seek_and_grab_advance_past_validated_frame(self):
        first = np.ones((2, 2, 3), np.uint8)
        seek_capture = FakeCapture()
        capture = _PrefetchedCapture(seek_capture, first)
        self.assertTrue(capture.set(cv2.CAP_PROP_POS_FRAMES, 0))
        capture.read()
        self.assertEqual(seek_capture.reads, 1)

        grab_capture = FakeCapture()
        capture = _PrefetchedCapture(grab_capture, first)
        self.assertTrue(capture.grab())
        self.assertEqual(grab_capture.grabs, 1)
        capture.read()
        self.assertEqual(grab_capture.reads, 1)

    @patch("utils.pyav_capture.PyAVCapture.open", return_value=None)
    def test_stream_auto_validates_d3d11_and_preserves_probe_frame(self, _pyav):
        hardware = FakeCapture()
        with patch("utils.inference_utils.cv2.VideoCapture", return_value=hardware) as open_video:
            capture = open_capture({"type": "stream", "value": "rtsp://camera.local/live"})
        self.assertEqual(open_video.call_count, 1)
        self.assertEqual(open_video.call_args.args[1], cv2.CAP_FFMPEG)
        self.assertIn(cv2.CAP_PROP_HW_ACCELERATION, open_video.call_args.args[2])
        ok, frame = capture.read()
        self.assertTrue(ok)
        self.assertEqual(frame.shape, (2, 2, 3))
        self.assertEqual(hardware.reads, 1)
        capture.release()

    @patch("utils.pyav_capture.PyAVCapture.open", return_value=None)
    def test_stream_auto_falls_back_when_hw_backend_is_not_active(self, _pyav):
        hardware = FakeCapture(acceleration=0)
        software = FakeCapture(acceleration=0)
        with patch("utils.inference_utils.cv2.VideoCapture", side_effect=[hardware, software]):
            capture = open_capture({"type": "stream", "value": "rtsp://camera.local/live"})
        self.assertTrue(hardware.released)
        self.assertIs(capture, software)

    def test_stream_cpu_skips_hw_attempt(self):
        software = FakeCapture(acceleration=0)
        with patch("utils.inference_utils.cv2.VideoCapture", return_value=software) as open_video:
            capture = open_capture({"type": "stream", "value": "rtsp://camera.local/live", "video_decoder": "cpu"})
        self.assertEqual(open_video.call_count, 1)
        self.assertNotIn(cv2.CAP_PROP_HW_ACCELERATION, open_video.call_args.args[2])
        self.assertIs(capture, software)

    def test_camera_path_is_unchanged(self):
        camera = FakeCapture(acceleration=0)
        with patch("utils.inference_utils._open_camera_capture", return_value=camera) as open_camera:
            result = open_capture({"type": "camera", "value": 0, "video_decoder": "cpu"})
        open_camera.assert_called_once_with(0, preferred_backend=None)
        self.assertIs(result, camera)


if __name__ == "__main__":
    unittest.main()
