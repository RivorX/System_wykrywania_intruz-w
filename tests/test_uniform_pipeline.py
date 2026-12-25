"""Exercise the actual day-mode label and alarm path, including compact YOLO masks."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from monitor.detection import DetectionMixin
from monitor.native_uniform import _load, classify
from monitor.rendering import _uniform_detail
from monitor.uniform_color import region_evidence
from utils.onnx_engine import _MaskProjection


class Monitor(DetectionMixin):
    tracker_enabled = False

    def __init__(self, **overrides):
        self.uniform_cfg = {"color_tolerance": 55, "min_mask_pixels": 50, **overrides}

    def _uniform_detection_enabled(self):
        return True

    def _profile_add(self, *args):
        pass


TOP = (168, 95, 47)
BOTTOM = (48, 36, 31)


def outfit(upper=TOP, lower=BOTTOM):
    frame = np.empty((200, 80, 3), np.uint8)
    frame[:100] = upper
    frame[100:] = lower
    return frame


def analyze(frame, masks, **overrides):
    boxes = SimpleNamespace(xyxy=[[0, 0, 80, 200]], conf=[.95], cls=[0])
    return Monitor(**overrides)._extract_mode_detections(
        "cam", None, SimpleNamespace(boxes=boxes, masks=masks), frame, "day"
    )


class DayUniformTests(unittest.TestCase):
    mask = SimpleNamespace(data=np.ones((1, 200, 80), np.uint8))

    def test_exact_shadow_print_and_wrong_garments(self):
        frame = outfit()
        frame[40:50] = 255
        frame[115:162] = np.rint(np.array(BOTTOM) * .62)
        (person,), count, alarms = analyze(frame, self.mask)
        self.assertEqual((person.label, count, alarms), ("pracownik", 1, 0))
        self.assertTrue(.68 < person.upper_support < 1)
        self.assertEqual(person.lower_support, 1)
        self.assertIn("D 100%", _uniform_detail(person))
        for wrong in [outfit(BOTTOM, TOP), outfit(lower=(36, 36, 36)), outfit(upper=(50, 90, 160))]:
            (person,), _, alarms = analyze(wrong, self.mask)
            self.assertEqual((person.label, alarms), ("intruz", 1))

    def test_same_fabric_inside_both_ranges_cannot_clear_alarm(self):
        shared = (80, 50, 31)
        (person,), _, alarms = analyze(outfit(shared, shared), self.mask)
        self.assertEqual((person.upper_support, person.lower_support), (1, 1))
        self.assertTrue(person.uniform_ambiguous)
        self.assertEqual(_uniform_detail(person), "brak kontrastu")
        self.assertEqual((person.label, person.uniform_match, alarms), ("nieznany", None, 1))
        # A deliberately single-color uniform is still a valid configuration.
        (person,), _, alarms = analyze(outfit(TOP, TOP), self.mask, bottom_color="#2F5FA8")
        self.assertEqual((person.label, alarms), ("pracownik", 0))

    def test_missing_and_insufficient_evidence_still_count_toward_alarm(self):
        for masks, minimum in [(None, 50), (self.mask, 5000)]:
            (person,), count, alarms = analyze(outfit(), masks, min_mask_pixels=minimum)
            self.assertEqual((person.label, count, alarms), ("nieznany", 1, 1))
            self.assertIsNone(person.upper_support)
            self.assertEqual(person.visible_section_count, 0)
            self.assertEqual(_uniform_detail(person), "brak maski" if masks is None else "G -  D -")

    def test_only_same_hue_highlights_on_mostly_matching_fabric_get_credit(self):
        target = (107, 71, 44)
        frame = np.full((90, 100, 3), target, np.uint8)
        mask = np.ones(frame.shape[:2], np.uint8)
        for width, color, expected in [
            (40, (250, 210, 170), True), (40, (255, 255, 255), False),
            (40, (170, 210, 250), False), (50, (250, 210, 170), False),
        ]:
            frame[:] = target
            frame[:, :width] = color
            result = region_evidence(frame, mask, 0, 90, target, 55, center_band_fraction=1)
            self.assertIs(result.match, expected, (width, color, result))
            if expected:
                self.assertEqual(result.mean_bgr, target)
                self.assertLess(result.support, .75)

    def test_dark_noise_does_not_turn_neutral_or_red_into_navy(self):
        rng = np.random.default_rng(216)
        noise = rng.normal(0, 5, (80, 60, 3))
        for observed, target, expected in [
            (np.array(BOTTOM) * .62, BOTTOM, True), ((0, 0, 0), (0, 0, 0), True),
            ((30, 30, 30), BOTTOM, False), ((25, 30, 45), BOTTOM, False),
            (BOTTOM, (0, 0, 0), False), ((18, 19, 47), (0, 0, 0), False),
        ]:
            frame = np.clip(np.rint(noise + observed), 0, 255).astype(np.uint8)
            before = frame.copy()
            result = region_evidence(frame, np.ones((80, 60), np.uint8), 0, 80, target, 55)
            self.assertIs(result.match, expected, (observed, target, result))
            np.testing.assert_array_equal(frame, before)

    def test_navy_exposure_and_noise_sweep(self):
        rng = np.random.default_rng(313)
        mask = np.ones((100, 60), np.uint8)
        for fabric in [BOTTOM, (45, 45, 45), (31, 36, 48), (31, 48, 36), (0, 0, 0), TOP]:
            matched = 0
            for exposure in (.62, .75, 1, 1.15, 1.32):
                for sigma in (0, 2, 4, 6, 8):
                    for _ in range(4):
                        noisy = np.array(fabric) * exposure + rng.normal(0, sigma, (100, 60, 3))
                        frame = np.clip(np.rint(noisy), 0, 255).astype(np.uint8)
                        matched += region_evidence(frame, mask, 0, 100, BOTTOM, 55, min_pixels=50).match
            if fabric == BOTTOM:
                self.assertGreaterEqual(matched, 95)
            else:
                self.assertEqual(matched, 0, fabric)

    @unittest.skipUnless(_load(), "Compile uniform_kernel.dll to check end-to-end parity")
    def test_compact_mask_and_opencv_have_identical_labels_support_and_alarms(self):
        # 80x200 at 2x scale, centered on a 512x512 canvas.
        rows = np.zeros((1, 38), np.float32)
        rows[0, 6] = 1
        proto = np.ones((32, 128, 128), np.float32)
        proto[0, 60:69, 60:64] = -1
        rng = np.random.default_rng(72)
        for upper, lower, override in [
            (TOP, BOTTOM, {}), (TOP, (0, 0, 0), {"bottom_color": "#000000"}),
            (TOP, (50, 50, 50), {}), ((80, 50, 31), (80, 50, 31), {}),
            (TOP, (107, 71, 44), {"bottom_color": "#2C476B"}),
        ]:
            frame = outfit(upper, lower)
            if lower == (107, 71, 44):
                frame[100:, :34] = (250, 210, 170)
            frame = np.clip(np.rint(frame + rng.normal(0, 5, frame.shape)), 0, 255).astype(np.uint8)
            masks = _MaskProjection(rows, proto, (2., 176, 56), (200, 80), True, 512)
            with patch("monitor.detection.classify", wraps=classify) as fast:
                native = analyze(frame, masks, **override)
                self.assertEqual(fast.call_count, 1)
                # Materialization in the fallback consumes the prototype.
                self.assertIs(masks.proto, proto)
            reference = analyze(frame, SimpleNamespace(data=masks.data), **override)
            self.assertEqual(native, reference)
