import tempfile
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import av
import numpy as np

from monitor.common import PendingAnnotation, SourceRuntime
from monitor.events_recording import EventsRecordingMixin, _Clip
from monitor.video_writer import EventWriter


class EventWriterTests(unittest.TestCase):
    def test_retained_encoder_frame_prevents_buffer_reuse(self):
        writer = EventWriter(Path("unused.mp4"), 12, (32, 24))
        writer.backend = "h264_nvenc"
        writer.container = Mock()
        held = []
        writer.stream = Mock()
        writer.stream.encode.side_effect = lambda frame: held.append(frame)
        writer.write(np.full((24, 32, 3), 27, np.uint8))
        original = writer._pixels
        writer.write(np.full((24, 32, 3), 188, np.uint8))
        self.assertIsNot(writer._pixels, original)
        self.assertEqual(int(held[0].to_ndarray(format="bgra")[0, 0, 0]), 27)

    def test_conversion_buffer_is_reused_and_frames_stay_distinct(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "buffer.mp4"
            writer = EventWriter(path, 12, (320, 240))
            writer._start("libx264")
            first = np.full((240, 320, 3), (30, 70, 200), np.uint8)
            second = np.full((240, 320, 3), (180, 90, 20), np.uint8)
            writer.write(first)
            pixels = writer._pixels
            writer.write(second)
            self.assertIs(writer._pixels, pixels)
            writer.release()
            with av.open(str(path)) as clip:
                frames = list(clip.decode(video=0))
            self.assertEqual(len(frames), 2)
            np.testing.assert_allclose(frames[0].to_ndarray(format="bgr24")[0, 0], first[0, 0], atol=5)
            np.testing.assert_allclose(frames[1].to_ndarray(format="bgr24")[0, 0], second[0, 0], atol=5)

    def test_slow_release_does_not_block_reopening_same_camera(self):
        owner = EventsRecordingMixin()
        owner._closing_clips = deque()
        owner._wait_for_event_clip_flush = Mock()
        owner._publish_clip = Mock()
        started = threading.Event()
        unblock = threading.Event()
        writer = Mock()
        writer.release.side_effect = lambda: (started.set(), unblock.wait(3))
        rt = SourceRuntime(source={}, event_clip_writer=writer, event_clip_generation=1,
                           event_clip_temp_path=Path("first.mp4"), mode="day", alert=True)
        owner._sessions = {("cam", 1): _Clip(writer, (320, 240), 12, frames=3)}
        with ThreadPoolExecutor(max_workers=1) as pool:
            owner._clip_closer = pool
            try:
                owner._finalize_event_clip("cam", rt, 10.0)
                self.assertTrue(started.wait(1))
                self.assertIsNone(rt.event_clip_writer)
                second = Mock()
                rt.event_clip_writer = second
                rt.event_clip_generation = 2
                rt.mode = "night"
                owner._publish_finished_clips()
                owner._publish_clip.assert_not_called()
            finally:
                unblock.set()
            owner._publish_finished_clips(wait=True)
            self.assertIs(rt.event_clip_writer, second)
            self.assertEqual(owner._publish_clip.call_args.args[8], "day")
            self.assertTrue(owner._publish_clip.call_args.kwargs["valid"])
            second.release.assert_not_called()

    def test_finalization_drains_pending_frames_before_releasing_writer(self):
        owner = EventsRecordingMixin()
        owner._event_writer_cond = threading.Condition()
        owner._event_writer_inflight_keys = {("cam", 1)}
        owner._event_writer_latest_frames = {}
        owner._event_writer_prebuffer_frames = {}
        owner._event_writer_queued_keys = set()
        owner._sessions = {("cam", 1): None}
        writer = Mock()
        clip = _Clip(writer, (32, 24), 12, frames=1)

        def finish_write():
            with owner._event_writer_cond:
                owner._event_writer_inflight_keys.remove(("cam", 1))
                owner._event_writer_cond.notify_all()

        finish = threading.Timer(0.05, finish_write)
        finish.start()
        self.assertTrue(owner._finish_clip(("cam", 1), clip))
        finish.join()
        writer.release.assert_called_once_with()

    def test_closer_does_not_discard_queued_tail_after_five_seconds(self):
        owner = EventsRecordingMixin()
        key = ("cam", 2)
        owner._event_writer_cond = threading.Condition()
        owner._event_writer_inflight_keys = set()
        owner._event_writer_latest_frames = {key: (1., object())}
        owner._event_writer_prebuffer_frames = {}
        owner._event_writer_queued_keys = {key}
        owner._event_writer_queue = deque([key])
        writer = Mock()
        clip = _Clip(writer, (32, 24), 12, frames=1)
        owner._sessions = {key: clip}

        def finish_tail(timeout):
            writer.release.assert_not_called()
            owner._event_writer_queued_keys.remove(key)
            owner._event_writer_queue.popleft()
            owner._event_writer_latest_frames.pop(key)
            clip.frames += 1

        with patch("monitor.events_recording.time.perf_counter", side_effect=[1., 7.]), \
                patch.object(owner._event_writer_cond, "wait", side_effect=finish_tail), \
                patch.object(owner._event_writer_cond, "notify_all") as wake:
            self.assertTrue(owner._finish_clip(key, clip))
            wake.assert_called_once()
        self.assertEqual(clip.frames, 2)
        writer.release.assert_called_once()

    def test_driver_limit_falls_back_before_first_packet_and_retries_later(self):
        attempts = []
        original = EventWriter._start

        def start(writer, codec):
            attempts.append(codec)
            if codec == "h264_nvenc":
                raise RuntimeError("no free hardware session")
            return original(writer, codec)

        with tempfile.TemporaryDirectory() as root, patch.object(EventWriter, "_start", start), \
                patch("monitor.video_writer._cuda_driver_available", return_value=True), \
                patch("monitor.video_writer._retry_after", 0.0), \
                patch("monitor.video_writer.time.monotonic", return_value=10) as clock:
            for index in range(3):
                if index == 2:
                    clock.return_value = 22
                path = Path(root) / f"{index}.mp4"
                writer = EventWriter(path, 12, (321, 239))
                self.assertIsNone(writer.backend)
                self.assertFalse(path.exists())
                image = np.full((239, 321, 3), (30, 70, 200), np.uint8)
                image.setflags(write=False)
                writer.write(image, 3)
                writer.write(image, 4)
                writer.release()
                writer.release()
                with av.open(str(path)) as clip:
                    stream = clip.streams.video[0]
                    self.assertEqual(stream.codec_context.name, "h264")
                    frames = list(clip.decode(stream))
                    self.assertEqual(len(frames), 7)
                    self.assertAlmostEqual(float(stream.duration * stream.time_base), 7/12, places=4)
                    self.assertEqual((frames[-1].width, frames[-1].height), (322, 240))
                    np.testing.assert_allclose(frames[-1].to_ndarray(format="bgr24")[0, 0],
                                               (30, 70, 200), atol=5)
        self.assertEqual(attempts, ["h264_nvenc", "libx264", "libx264", "h264_nvenc", "libx264"])

    def test_prebuffer_does_not_retain_capture_slots(self):
        owner = EventsRecordingMixin()
        owner.events_enabled = owner.events_save_annotated = True
        owner.events_prebuffer_seconds = 2
        owner.events_clip_fps = 12
        owner.runtimes = {"a": SourceRuntime(source={})}
        rt = owner.runtimes["a"]
        frame = np.ones((24, 32, 3), np.uint8)
        frame.setflags(write=False)
        lazy = PendingAnnotation.capture(frame, lambda data: data)
        owner._store_event_prebuffer_frame(rt, frame, lazy)
        saved = rt.event_prebuffer_frames[0][1]
        self.assertFalse(np.shares_memory(saved.frame, frame))
        np.testing.assert_array_equal(saved.render(), frame)
