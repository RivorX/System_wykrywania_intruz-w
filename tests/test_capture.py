import threading
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2

from monitor.capture import CaptureMixin
from utils.inference_utils import open_video_file_capture


class CaptureEnsureHarness(CaptureMixin):
    def __init__(self):
        self.runtimes = {}
        self._capture_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._infer_pending_frames = {}
        self._infer_results = {}
        self.trackers = {}
        self.tracker_enabled = False
        self.runtime_cfg = {}
        self.loop_videos = False
        self.camera_backend = ""
        self.notices = []
        self.tracker_enabled = False
        self.trackers = {}
        self.loop_videos = False
        self.runtime_cfg = {}

    def _finalize_event_clip(self, *_args):
        pass

    def _queue_async_notice(self, message):
        self.notices.append(message)

    def _profile_add(self, *_args):
        pass

    def _reset_tracker_for_source(self, *_args):
        pass

    def _clear_async_state_for_source(self, *_args):
        pass


def make_runtime():
    return SimpleNamespace(
        source={"name": "cam", "type": "stream", "url": "fake"},
        capture=None,
        capture_open_future=None,
        capture_retry_after_ts=0.0,
        capture_eof=False,
    )


class AsyncCaptureTests(unittest.TestCase):
    def test_real_file_capture_opens_and_reads_with_constrained_ffmpeg_decoder(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "capture.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (32, 24))
            if not writer.isOpened():
                self.skipTest("MJPG video writer is unavailable")
            for value in (20, 80, 140):
                writer.write(__import__("numpy").full((24, 32, 3), value, dtype="uint8"))
            writer.release()
            capture = open_video_file_capture(path)
            try:
                self.assertTrue(capture.isOpened())
                ok, frame = capture.read()
                self.assertTrue(ok)
                self.assertEqual(frame.shape[:2], (24, 32))
            finally:
                capture.release()

    def test_open_runs_in_background_and_failed_open_backs_off(self):
        entered = threading.Event()
        unblock = threading.Event()

        def blocking_open(_source):
            entered.set()
            unblock.wait(2)
            return None

        harness = CaptureEnsureHarness()
        runtime = make_runtime()
        with patch("monitor.capture.open_capture", side_effect=blocking_open):
            started = time.perf_counter()
            self.assertFalse(harness._ensure_capture(runtime))
            self.assertLess(time.perf_counter() - started, 0.2)
            self.assertTrue(entered.wait(1))
            self.assertFalse(harness._ensure_capture(runtime))
            unblock.set()
            self.assertTrue(runtime.capture_open_future.result(timeout=1) is None)
            self.assertFalse(harness._ensure_capture(runtime))
            self.assertGreater(runtime.capture_retry_after_ts, time.perf_counter())
            self.assertFalse(harness._ensure_capture(runtime))

    def test_cancelled_open_future_is_not_installed(self):
        harness = CaptureEnsureHarness()
        runtime = make_runtime()
        future = __import__("concurrent.futures").futures.Future()
        runtime.capture_open_future = future
        self.assertTrue(future.cancel())
        self.assertFalse(harness._ensure_capture(runtime))
        self.assertIsNone(runtime.capture)
        self.assertIsNone(runtime.capture_open_future)

    def test_empty_file_with_successful_seek_stops_after_one_retry(self):
        from monitor.common import SourceRuntime
        from unittest.mock import Mock

        harness = CaptureEnsureHarness()
        harness.loop_videos = True
        capture = Mock()
        capture.isOpened.return_value = True
        capture.read.return_value = (False, None)
        capture.set.side_effect = [True, False]
        runtime = SourceRuntime({"name": "cam", "type": "video"}, capture=capture)
        runtime.capture_reader_stop_event = threading.Event()
        harness.runtimes["cam"] = runtime
        harness._capture_reader_loop("cam", runtime.capture_reader_stop_event)
        self.assertTrue(runtime.capture_eof)
        self.assertEqual(capture.read.call_count, 2)

    def test_seek_failure_on_looping_video_marks_eof_and_drops_stale_frame(self):
        class Capture:
            def isOpened(self):
                return True

            def read(self):
                return False, None

            def set(self, *_args):
                return False

            def release(self):
                pass

        harness = CaptureEnsureHarness()
        runtime = make_runtime()
        runtime.source = {"name": "cam", "type": "video"}
        runtime.capture = Capture()
        runtime.capture_latest_frame = object()
        runtime.capture_latest_seq = 4
        runtime.capture_reader_stop_event = threading.Event()
        runtime.playback_interval_sec = 0.0
        runtime.last_capture_frame_ts = 0.0
        runtime.source_fps = 0.0
        harness.runtimes["cam"] = runtime
        harness.loop_videos = True
        harness._capture_reader_loop("cam", runtime.capture_reader_stop_event)
        self.assertTrue(runtime.capture_eof)
        self.assertEqual(runtime.status, "eof")
        self.assertIsNone(runtime.capture_latest_frame)
        self.assertFalse(harness._ensure_capture(runtime))

    def test_frame_timestamp_is_stamped_with_consumed_frame(self):
        harness = CaptureEnsureHarness()
        runtime = make_runtime()
        frame = object()
        runtime.capture_latest_frame = frame
        runtime.capture_latest_seq = 8
        runtime.capture_last_consumed_seq = 7
        runtime.last_capture_frame_ts = time.perf_counter()
        runtime.playback_interval_sec = 0
        runtime.frame_ts = 0.0
        runtime.last_input = None
        harness._ensure_capture = lambda _runtime: True
        result, fresh = harness._read_frame(runtime)
        self.assertIs(result, frame)
        self.assertTrue(fresh)
        self.assertEqual(runtime.frame_ts, runtime.last_capture_frame_ts)

    def test_detached_reader_cannot_publish_frame(self):
        class Capture:
            def __init__(self, runtime):
                self.runtime = runtime

            def isOpened(self):
                return True

            def read(self):
                self.runtime.capture = object()
                return True, __import__("numpy").zeros((2, 2, 3), dtype="uint8")

        harness = CaptureEnsureHarness()
        runtime = make_runtime()
        stop = threading.Event()
        runtime.capture_reader_stop_event = stop
        runtime.capture_latest_frame = None
        runtime.capture_latest_seq = 0
        harness.runtimes["cam"] = runtime
        runtime.capture = Capture(runtime)
        harness._capture_reader_loop("cam", stop)
        self.assertIsNone(runtime.capture_latest_frame)
        self.assertEqual(runtime.capture_latest_seq, 0)

    def test_failed_stream_read_detaches_capture_and_sets_reconnect_backoff(self):
        class Capture:
            released = False
            opened_checks = 0

            def isOpened(self):
                self.opened_checks += 1
                return True

            def read(self):
                return False, None

            def release(self):
                self.released = True

        harness = CaptureEnsureHarness()
        runtime = make_runtime()
        runtime.capture = Capture()
        runtime.capture_reader_stop_event = threading.Event()
        runtime.capture_retry_delay = 1.0
        runtime.playback_interval_sec = 0.0
        runtime.capture_latest_frame = object()
        runtime.capture_latest_seq = 2
        harness.runtimes["cam"] = runtime
        capture = runtime.capture
        harness._capture_reader_loop("cam", runtime.capture_reader_stop_event)
        self.assertTrue(capture.released)
        self.assertEqual(capture.opened_checks, 0)
        self.assertIsNone(runtime.capture)
        self.assertGreater(runtime.capture_retry_after_ts, time.perf_counter() - 0.1)
