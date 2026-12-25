"""Decision, scheduling and cross-camera isolation checks without camera hardware."""

from collections import deque
from concurrent.futures import Future
from unittest.mock import Mock
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

import monitor.rendering as rendering
from monitor.common import AsyncInferenceResult, PersonDetection, SourceRuntime
from monitor.live import LiveMixin, advance_deadline
from monitor.worker import WorkerMixin
from monitor.frame_queue import PendingFrames
from monitor.events import EventsMixin


class Harness(WorkerMixin):
    def __init__(self):
        self.runtimes = {name: SourceRuntime({"name": name}) for name in ("left", "right")}
        self._infer_lock = threading.RLock()
        self._infer_pending_frames = PendingFrames()
        self._infer_results = {}
        self._infer_notices = deque()
        self._infer_has_work_event = threading.Event()
        self._infer_stop_event = threading.Event()
        self._infer_thread = None
        self._detection_box_hold_sec = 0.5
        self.trackers = {}
        self.security_cfg = {}
        self.logs = []
        self._log = self.logs.append

    def _get_or_build_ignore_mask(self, *args):
        return None

    def _predict_batch_for_mode(self, frames, mode):
        if not frames[0].any():
            raise ValueError("broken input")
        return frames

    def _extract_mode_detections(self, *args):
        return [], 1, 1


class LiveTests(unittest.TestCase):
    def test_returning_camera_cannot_starve_other_mode_or_replay_stale_pixels(self):
        h = Harness()
        h.runtimes["left"].inference_turn = 500
        h.runtimes["right"].mode = "night"
        h._enqueue_inference_frame("left", np.array([1]), 1.)
        h._enqueue_inference_frame("right", np.array([2]), 1.)
        self.assertEqual(h._next_frame()[0], "right")
        h._enqueue_inference_frame("right", np.array([3]), 2.)
        self.assertEqual(h._next_frame()[0], "left")
        h.runtimes["right"].reset_analysis()
        self.assertIsNone(h._next_frame())
        self.assertFalse(h._infer_has_work_event.is_set())
        h._enqueue_inference_frame("right", np.array([4]), 3.)
        h._clear_async_state_for_source("right")
        h.runtimes["right"].mode = "day"
        h._enqueue_inference_frame("right", np.array([5]), 4.)
        self.assertEqual(h._next_frame()[1].image.item(), 5)
        self.assertFalse(h._infer_pending_frames)

    def test_alarm_transition_repaints_even_without_a_new_camera_frame(self):
        owner = LiveMixin()
        owner._update_event_visibility_state = Mock()
        owner._refresh_tile = Mock()
        owner._is_fullscreen_visible = lambda: False
        owner.isMinimized = lambda: False
        owner.tiles = {"cam": Mock()}
        owner.tiles["cam"].canvas.width.return_value = 32
        owner.tiles["cam"].canvas.height.return_value = 24
        owner.zoom_levels = {}
        frame = np.zeros((96, 128, 3), np.uint8)
        owner._grid_preview = Mock(return_value=frame)
        rt = SourceRuntime({"name": "cam"}, last_output=frame, status="ok", last_render_ts=10.)
        for i, alarm in enumerate((True, True, False), 1):
            rt.last_infer_ts = 10. + .01 * i
            rt.alert = alarm
            owner._present_live_source("cam", rt, "day", frame, False, rt.last_infer_ts)
            self.assertEqual(owner._refresh_tile.call_count, (1, 1, 2)[i - 1])

    def test_single_isolated_source_has_polling_headroom(self):
        h = Harness()
        h.runtimes.pop("right")
        h.runtimes["left"].source_fps = 25
        h._get_enabled_sources = lambda: [{"name": "left"}]
        h._capture_service = object()
        h.view_target_fps, h.frame_interval_ms, h.runtime_cfg = 30, 16, {}
        self.assertEqual(h._compute_live_timer_interval_ms(), 20)
        h.view_target_fps = 10
        self.assertEqual(h._compute_live_timer_interval_ms(), 100)

    def test_decoration_calculates_annotation_style_once(self):
        class Owner(LiveMixin):
            annotation_reference_height = 720
            annotation_label_font_scale = 0.48
            annotation_status_font_scale = 0.46
            annotation_min_resolution_scale = 0.45
            annotation_max_resolution_scale = 4.0

            def _profile_add(self, *_args):
                pass

        owner = Owner()
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        with patch(
            "monitor.rendering._scaled_annotation_style",
            wraps=rendering._scaled_annotation_style,
        ) as style:
            rendered = owner._decorate_live_frame(
                frame, source_name="cam", mode="day", person_count=0,
                intruder_count=0, alert=False,
            )
        self.assertEqual(style.call_count, 1)
        self.assertEqual(rendered.shape, frame.shape)
        self.assertTrue(np.array_equal(frame, np.zeros_like(frame)))

    def test_deadlines_keep_phase_and_skip_backlog(self):
        due = 0
        count = 0
        for index in range(300):
            now = 1 + index / 30
            if now + 1e-8 >= due:
                count += 1
                due = advance_deadline(due, now, 1 / 24)
        self.assertEqual(count, 240)
        self.assertAlmostEqual(advance_deadline(due, 90, 1 / 24), 90 + 1 / 24)

    def test_held_box_is_never_a_person_or_an_alarm(self):
        h = Harness()
        rt = h.runtimes["left"]
        now = time.perf_counter()
        box = PersonDetection(0, 0, 10, 10, 0.9, track_id=3, is_intruder=True)
        for t, boxes in [(now - 0.1, [box]), (now, [])]:
            h._infer_results["left"] = AsyncInferenceResult(
                rt.analysis_epoch, t, t, len(boxes), len(boxes), "day", bool(boxes), boxes
            )
            h._apply_async_inference_updates("day", 1)
        self.assertTrue(rt.last_boxes[0].held)
        self.assertFalse(rt.alert)
        self.assertEqual((rt.person_count, rt.intruder_count), (0, 0))
        self.assertFalse(h._stabilize_detection_boxes(rt, [], now + 0.6))

    def test_stale_or_reconfigured_prediction_cannot_raise_alarm(self):
        h = Harness()
        rt = h.runtimes["left"]
        now = time.perf_counter()
        for token, t, mode in [
            (object(), now, "day"),
            (rt.analysis_epoch, now, "night"),
            (rt.analysis_epoch, now - 4, "day"),
        ]:
            h._infer_results["left"] = AsyncInferenceResult(token, t, now, 1, 1, mode, True, [])
            h._apply_async_inference_updates("day", 1)
            self.assertFalse(rt.alert)
            self.assertEqual(rt.last_infer_ts, 0)
        self.assertEqual(rt.inference_error, "AI timeout")

    def test_latest_frame_per_source_preserves_turns(self):
        h = Harness()
        for i, name in enumerate(["left", "right", "left"]):
            h._enqueue_inference_frame(name, np.array([i]), time.perf_counter())
        name, item, rt = h._next_frame()
        self.assertEqual((name, item.image.item(), rt.replaced_frames), ("left", 2, 1))
        self.assertEqual(h._next_frame()[0], "right")
        self.assertIsNone(h._next_frame())

    def test_partial_batch_stays_replaceable_only_while_gpu_is_busy(self):
        h = Harness()
        h.model = type("Model", (), {"batch_size": 2})()
        busy = Future()
        h._enqueue_inference_frame("left", np.array([1]), 1)
        self.assertEqual(h._next_batch(in_flight=busy), [])
        self.assertFalse(h._infer_has_work_event.is_set())
        self.assertEqual(h.runtimes["left"].inference_turn, 0)
        h._enqueue_inference_frame("left", np.array([2]), 2)
        h._enqueue_inference_frame("right", np.array([3]), 3)
        batch = h._next_batch(in_flight=busy)
        self.assertEqual([item.image.item() for _, item, _ in batch], [2, 3])
        h._enqueue_inference_frame("right", np.array([4]), 4)
        busy.set_result(None)
        self.assertEqual(h._next_batch(in_flight=busy)[0][1].image.item(), 4)

    def test_completed_gpu_batch_wakes_partial_batch_without_another_frame(self):
        h = Harness()
        h.model = type("Model", (), {"batch_size": 2})()
        entered, release, finished = threading.Event(), threading.Event(), threading.Event()
        calls = []

        def predict(frames, mode):
            calls.append([f.item() for f in frames])
            if len(calls) == 1:
                entered.set()
                release.wait(2)
            else:
                finished.set()
            return frames

        h._predict_batch_for_mode = predict
        h._start_inference_worker()
        try:
            with h._infer_lock:
                h._enqueue_inference_frame("left", np.array([1]), 1)
                h._enqueue_inference_frame("right", np.array([2]), 1)
            self.assertTrue(entered.wait(2))
            h._enqueue_inference_frame("left", np.array([3]), 2)
            deadline = time.monotonic() + 1
            while h._infer_has_work_event.is_set() and time.monotonic() < deadline:
                time.sleep(.001)
            self.assertIn("left", h._infer_pending_frames)
            release.set()
            self.assertTrue(finished.wait(2))
            self.assertEqual(calls, [[1, 2], [3]])
        finally:
            release.set()
            h._stop_inference_worker()

    def test_microbatch_takes_same_mode_without_skipping_other_mode(self):
        h = Harness()
        h.model = type("Model", (), {"batch_size": 2})()
        h.day_seg_model = None
        h.runtimes["left"].mode = "night"
        h.runtimes["right"].mode = "day"
        h._enqueue_inference_frame("left", np.array([1]), time.perf_counter())
        h._enqueue_inference_frame("right", np.array([2]), time.perf_counter())
        h._enqueue_inference_frame("left", np.array([3]), time.perf_counter())
        batch = h._next_batch()
        self.assertEqual([(name, item.image.item()) for name, item, _ in batch], [("left", 3)])
        self.assertEqual(h._next_frame()[0], "right")

    def test_day_batch_limit_uses_active_segmentation_model(self):
        h = Harness()
        h.model = type("Model", (), {"batch_size": 1})()
        h.day_seg_model = type("DayModel", (), {"batch_size": 2})()
        h._enqueue_inference_frame("left", np.array([1]), time.perf_counter())
        h._enqueue_inference_frame("right", np.array([2]), time.perf_counter())
        self.assertEqual(len(h._next_batch()), 2)

    def test_lagging_camera_gets_the_next_free_turn(self):
        h = Harness()
        h.runtimes["left"].inference_turn = 50
        h.runtimes["right"].inference_turn = 10
        for name in ("left", "right"):
            h._enqueue_inference_frame(name, np.ones(1), time.perf_counter())
        self.assertEqual(h._next_frame()[0], "right")
        self.assertEqual(h.runtimes["right"].inference_turn, 50)
        self.assertEqual(h._next_frame()[0], "left")

    def test_bad_source_does_not_stop_healthy_source(self):
        h = Harness()
        h._start_inference_worker()
        try:
            for i, name in enumerate(h.runtimes):
                h._enqueue_inference_frame(name, np.array([i]), time.perf_counter())
            until = time.perf_counter() + 2
            while time.perf_counter() < until and len(h._infer_results) < 2:
                time.sleep(0.005)
            h._apply_async_inference_updates("day", 2)
            self.assertTrue(h._infer_thread.is_alive())
            self.assertEqual(h.runtimes["left"].inference_error, "broken input")
            self.assertTrue(h.runtimes["right"].alert)
        finally:
            h._stop_inference_worker()

    def test_pipeline_consumer_preserves_prediction_order(self):
        h = Harness()
        h.model = type("Model", (), {"batch_size": 1})()
        order = []
        h._extract_mode_detections = lambda name, *_args: (order.append(name) or [], 1, 1)
        h._start_inference_worker()
        try:
            h._enqueue_inference_frame("left", np.array([1]), time.perf_counter())
            h._enqueue_inference_frame("right", np.array([2]), time.perf_counter())
            until = time.perf_counter() + 2
            while time.perf_counter() < until and len(order) < 2:
                time.sleep(0.005)
            self.assertEqual(order, ["left", "right"])
        finally:
            h._stop_inference_worker()
        self.assertIsNone(h._infer_thread)
        self.assertIsNone(h._infer_consumer_thread)

    def test_stop_while_consumer_queue_is_full_joins_both_threads(self):
        h = Harness()
        h.model = type("Model", (), {"batch_size": 1})()
        entered = threading.Event()
        release = threading.Event()
        def slow_extract(*_args):
            entered.set()
            release.wait(1)
            return [], 1, 1
        h._extract_mode_detections = slow_extract
        h._start_inference_worker()
        h._enqueue_inference_frame("left", np.array([1]), time.perf_counter())
        self.assertTrue(entered.wait(1))
        h._enqueue_inference_frame("right", np.array([2]), time.perf_counter())
        time.sleep(0.03)
        release.set()
        h._stop_inference_worker()
        self.assertIsNone(h._infer_thread)
        self.assertIsNone(h._infer_consumer_thread)

    def test_negative_gap_does_not_inflate_visibility(self):
        owner = EventsMixin()
        owner.events_min_person_count = 1
        owner.events_linger_seconds = 3
        rt = SourceRuntime({"name": "test"})
        for t, present in [(1, 1), (1.2, 1), (1.3, 0), (1.6, 1), (1.8, 1), (2, 0)]:
            rt.intruder_count = present
            rt.last_infer_ts = rt.evidence_ts = t
            owner._update_event_visibility_state("test", rt, t)
        self.assertAlmostEqual(rt.person_visible_duration_sec, 0.4)
