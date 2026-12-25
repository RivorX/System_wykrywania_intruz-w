"""Pass ordered camera observations through tracking, garment bands and alarm counts."""
import threading
import unittest
from collections import deque
from types import SimpleNamespace

import numpy as np

from monitor.common import SourceRuntime
from monitor.detection import DetectionMixin
from monitor.native_uniform import _load
from monitor.tracking import IoUTracker
from monitor.worker import WorkerMixin
from utils.onnx_engine import _MaskProjection


class Cameras(DetectionMixin, WorkerMixin):
    tracker_enabled = True

    def __init__(self):
        self._infer_lock = threading.RLock()
        self.tracker_cfg = {}
        self._tracker_warn_last_ts = {}
        self._infer_notices = deque()
        self.trackers = {name: IoUTracker() for name in ("a", "b")}
        self.sources = {name: SourceRuntime({"name": name}) for name in self.trackers}
        self.uniform_cfg = {"color_tolerance": 55, "min_mask_pixels": 50}

    def _profile_add(self, *args):
        pass

    def _uniform_detection_enabled(self):
        return True

    def see(self, t, *, camera="a", mode="day", crop=(20, 220), mask_crop=None,
            upper=(168, 95, 47), lower=(48, 36, 31), confidence=.95, native=False, missing=False):
        frame = np.zeros((256, 256, 3), np.uint8)
        frame[:120] = upper
        frame[120:] = lower
        boxes = SimpleNamespace(xyxy=[[70, crop[0], 150, crop[1]]], conf=[confidence], cls=[0])
        masks = None
        if native:
            rows = np.zeros((1, 38), np.float32)
            rows[0, 6] = 1
            proto = np.ones((32, 128, 128), np.float32)
            masks = _MaskProjection(rows, proto, (2., 0, 0), frame.shape[:2], True, 512)
        elif not missing:
            data = np.zeros((1, 256, 256), np.uint8)
            start, end = mask_crop or crop
            data[:, start:end, 70:150] = 1
            masks = SimpleNamespace(data=data)
        result = SimpleNamespace(boxes=boxes, masks=masks)
        (person,), count, alarms = self._extract_mode_detections(camera, self.sources[camera], result, frame, mode, t)
        assert count == 1 and alarms == int(person.is_intruder)
        if native:
            assert masks.proto is proto
        return person

    def establish(self, **kwargs):
        for t in (1., 1.1, 1.2):
            person = self.see(t, **kwargs)
            assert person.uniform_match is True and not person.is_intruder
        return person


class UniformTrackingTests(unittest.TestCase):
    def test_only_confirmed_tracks_can_bridge_a_cropped_shirt_or_trousers(self):
        for crop in [(20, 120), (120, 220)]:
            with self.subTest(crop=crop):
                cameras = Cameras()
                self.assertTrue(cameras.see(.5, crop=crop, camera="b").is_intruder)
                full = cameras.establish()
                for t in (1.3, 1.4, 1.5):
                    partial = cameras.see(t, crop=crop)
                    self.assertEqual(partial.track_id, full.track_id)
                    self.assertTrue(partial.uniform_inferred, partial)
                    self.assertFalse(partial.is_intruder)
                    self.assertIsNone(partial.uniform_match)
                    self.assertEqual(partial.label, "pracownik*")
                    self.assertEqual(partial.visible_section_count, 1)
                    self.assertEqual(partial.upper_match, True if crop[0] == 20 else None)
                recovered = cameras.see(1.6)
                self.assertEqual(recovered.track_id, full.track_id)
                self.assertEqual(recovered.label, "pracownik")

    def test_mask_occlusion_without_changing_detector_box(self):
        cameras = Cameras()
        cameras.establish()
        self.assertTrue(cameras.see(1.3, mask_crop=(20, 120)).uniform_inferred)
        self.assertTrue(cameras.see(1.4, mask_crop=(90, 150)).is_intruder)

    def test_gradually_entering_occlusion_does_not_move_the_waist(self):
        for hide_top in (False, True):
            cameras = Cameras()
            cameras.establish()
            for step in range(1, 11):
                crop = (20 + step * 10, 220) if hide_top else (20, 220 - step * 10)
                person = cameras.see(1.2 + step / 10, crop=crop)
                self.assertFalse(person.is_intruder, person)
            self.assertTrue(person.uniform_inferred)

    def test_overlap_with_another_detection_cannot_transfer_worker_status(self):
        cameras = Cameras()
        cameras.establish()
        frame = np.full((256, 256, 3), (168, 95, 47), np.uint8)
        boxes = SimpleNamespace(xyxy=[[70, 20, 150, 120], [80, 20, 160, 120]],
                                conf=[.95, .95], cls=[0, 0])
        masks = SimpleNamespace(data=np.ones((2, 256, 256), np.uint8))
        people, count, alarms = cameras._extract_mode_detections(
            "a", cameras.sources["a"], SimpleNamespace(boxes=boxes, masks=masks), frame, "day", 1.3
        )
        self.assertEqual((count, alarms), (2, 2))
        self.assertFalse(any(person.uniform_inferred for person in people))

    def test_same_id_on_another_camera_has_no_access_to_history(self):
        cameras = Cameras()
        full = cameras.establish()
        other = cameras.see(1.3, crop=(20, 120), camera="b")
        self.assertEqual(full.track_id, other.track_id)
        self.assertTrue(other.is_intruder)
        self.assertTrue(cameras.see(1.3, crop=(20, 120)).uniform_inferred)

    def test_another_shade_within_broad_configured_range_is_not_enough(self):
        cameras = Cameras()
        cameras.establish()
        # Still blue enough for the configured tolerance, unlike the last observed shirt.
        changed = cameras.see(1.3, crop=(20, 120), upper=(168, 132, 47))
        self.assertTrue(changed.upper_match)
        self.assertTrue(changed.is_intruder)

    def test_color_conflict_or_missing_mask_revokes_history_immediately(self):
        for change in (dict(upper=(50, 80, 190)), dict(missing=True), dict(confidence=.35)):
            with self.subTest(change=change):
                cameras = Cameras()
                cameras.establish()
                self.assertTrue(cameras.see(1.3, crop=(20, 120)).uniform_inferred)
                self.assertTrue(cameras.see(1.4, crop=(20, 120), **change).is_intruder)
                self.assertTrue(cameras.see(1.5, crop=(20, 120)).is_intruder)

    def test_partial_frames_never_refresh_confirmation(self):
        cameras = Cameras()
        cameras.establish()
        for step in range(1, 15):
            self.assertTrue(cameras.see(1.2 + step / 10, mask_crop=(20, 120)).uniform_inferred)
        self.assertTrue(cameras.see(2.8, mask_crop=(20, 120)).is_intruder)

    def test_new_ids_short_history_mode_changes_and_stale_observations(self):
        for action in ("short", "reset", "night", "gap", "duplicate", "change", "off", "new", "missed"):
            with self.subTest(action=action):
                cameras = Cameras()
                if action == "off":
                    cameras.uniform_cfg["partial_hold_seconds"] = 0
                if action == "short":
                    cameras.see(1.1)
                    cameras.see(1.2)
                else:
                    cameras.establish()
                t = 1.4
                if action == "reset":
                    cameras.sources["a"].reset_analysis()
                elif action == "night":
                    self.assertTrue(cameras.see(1.3, mode="night").is_intruder)
                elif action == "gap":
                    t = 2.
                elif action == "duplicate":
                    t = 1.2
                elif action == "change":
                    cameras.uniform_cfg["color_tolerance"] = 50
                elif action == "new":
                    cameras.trackers["a"] = IoUTracker()
                elif action == "missed":
                    empty = SimpleNamespace(boxes=None)
                    cameras._extract_mode_detections(
                        "a", cameras.sources["a"], empty, np.zeros((256, 256, 3), np.uint8), "day", 1.3
                    )
                self.assertTrue(cameras.see(t, crop=(20, 120)).is_intruder)

    @unittest.skipUnless(_load(), "Compile uniform_kernel.dll to check native history")
    def test_compact_masks_use_the_same_reference_as_opencv(self):
        for crop in [(20, 120), (120, 220)]:
            fast, slow = Cameras(), Cameras()
            fast.establish(native=True)
            slow.establish()
            observed = fast.see(1.3, crop=crop, native=True)
            self.assertEqual(observed, slow.see(1.3, crop=crop))
            self.assertTrue(observed.uniform_inferred)
