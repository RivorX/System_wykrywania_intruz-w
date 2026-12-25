import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from monitor.capture_service import CaptureService, RemoteCapture, _Ring, _SLOTS, _read_source


class CaptureBackpressureTests(unittest.TestCase):
    def test_video_waits_for_a_released_ring_slot_instead_of_grabbing_to_eof(self):
        class Ring:
            name = "test"
            mapping = None
            frames = [np.zeros((2, 2, 3), np.uint8)]

            def __init__(self):
                self.slots = iter((None, 0))

            def available(self):
                return next(self.slots, None)

            def decode(self, _capture, _slot):
                return True

        capture = Mock()
        capture.isOpened.return_value = True
        capture.get.side_effect = lambda prop: 10.0 if prop == cv2.CAP_PROP_FPS else 0
        capture.grab.return_value = False
        stop = threading.Event()
        sent = []

        def send(*message):
            sent.append(message)
            if message[0] == "frame":
                stop.set()

        with patch("monitor.capture_service.open_capture", return_value=capture), patch(
            "monitor.capture_service._Ring", Ring
        ):
            _read_source(
                {"type": "video"},
                {"rejected": False, "loop": False, "video_fps_fallback": 25, "camera_fps": 30},
                stop,
                send,
                threading.Event(),
            )

        self.assertEqual([message[0] for message in sent], ["open", "frame"])
        capture.grab.assert_not_called()
        capture.release.assert_called_once()


@unittest.skipUnless(os.name == "nt", "Windows named shared memory")
class CaptureProcessTests(unittest.TestCase):
    def test_ring_does_not_reuse_frame_held_by_numpy_view(self):
        class Decoder:
            def read(self, dst=None):
                if dst is None:
                    dst = np.empty((48, 64, 3), np.uint8)
                dst.fill(43)
                return True, dst

        ring = _Ring()
        remote = RemoteCapture(None, 1)
        views = []
        for i in range(_SLOTS):
            self.assertEqual(ring.available(), i)
            self.assertTrue(ring.decode(Decoder(), i))
            remote.publish(ring.name, i, ring.frames[i].shape, time.perf_counter())
            image = remote.latest[2]
            self.assertFalse(image.flags.writeable)
            views.append(image[1:3])
        self.assertIsNone(ring.available())
        del views[0]
        self.assertEqual(ring.available(), 0)
        self.assertTrue(np.all(views[-1] == 43))

    def test_process_loop_cancel_and_shutdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "probe.avi")
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 48))
            self.assertTrue(writer.isOpened())
            for value in (45, 80, 110):
                writer.write(np.full((48, 64, 3), value, np.uint8))
            writer.release()
            service = CaptureService()
            try:
                self.assertNotEqual(service.pid, os.getpid())
                source = dict(type="video", value=path, video_decoder="cpu")
                future = service.open(source, {}, True, False)
                cancelled = service.open(source, {}, True, False)
                cancelled.cancel()
                handle = future.result(timeout=12)
                deadline = time.monotonic() + 4
                while (handle.sequence < 7 or len(service.handles) > 1) and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertGreaterEqual(handle.sequence, 7)
                self.assertEqual(len(service.handles), 1)
                self.assertGreaterEqual(service.cpu_seconds(), 0)
                image = handle.latest[2]
                reference = image.copy()
                handle.release()
            finally:
                service.stop()
            self.assertFalse(service.process.is_alive())
            self.assertFalse(service.receiver.is_alive())
            np.testing.assert_array_equal(image, reference)
