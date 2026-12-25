import unittest

from monitor.detection import _classify_uniform_evidence
from monitor.uniform_color import region_color_support
import numpy as np


class UniformTemporalTests(unittest.TestCase):
    def test_conflicting_visible_color_is_immediately_intruder(self):
        self.assertEqual(_classify_uniform_evidence(True, False), (True, False))

    def test_partial_or_missing_evidence_stays_conservative(self):
        self.assertEqual(_classify_uniform_evidence(True, None), (True, None))
        self.assertEqual(_classify_uniform_evidence(None, None), (True, None))

    def test_both_visible_regions_matching_identifies_worker(self):
        self.assertEqual(_classify_uniform_evidence(True, True), (False, True))


class UniformColorSupportTests(unittest.TestCase):
    target = (47, 95, 168)

    @staticmethod
    def region(colors):
        row = np.asarray(colors, dtype=np.uint8)
        frame = np.tile(row[None, :, :], (40, 1, 1))
        mask = np.ones(frame.shape[:2], dtype=np.uint8)
        return frame, mask

    def test_target_color_under_shadow_and_brightening_is_supported(self):
        dark = np.clip(np.asarray(self.target) * 0.62, 0, 255).astype(np.uint8)
        bright = np.clip(np.asarray(self.target) * 1.28, 0, 255).astype(np.uint8)
        colors = np.vstack((np.tile(dark, (30, 1)), np.tile(bright, (30, 1))))
        frame, mask = self.region(colors)
        matched, ratio, count = region_color_support(frame, mask, 0, 40, self.target, 42, min_pixels=100)
        self.assertTrue(matched)
        self.assertGreaterEqual(ratio, 0.68)
        self.assertGreaterEqual(count, 1400)

    def test_mixed_unrelated_colors_do_not_pass_from_a_misleading_median(self):
        target = np.tile(np.asarray(self.target, dtype=np.uint8), (1200, 1))
        red = np.tile(np.array([30, 30, 220], dtype=np.uint8), (1200, 1))
        frame, mask = self.region(np.vstack((target, red)))
        matched, ratio, _ = region_color_support(frame, mask, 0, 40, self.target, 42, min_pixels=100)
        self.assertFalse(matched)
        self.assertLess(ratio, 0.68)

    def test_red_wraparound_and_excluded_background(self):
        frame, mask = self.region([(9, 0, 255), (0, 9, 255), (255, 0, 0)])
        mask[:, 2] = 0
        self.assertEqual(
            region_color_support(frame, mask, 0, 40, (0, 0, 255), 20, min_pixels=20, center_band_fraction=1),
            (True, 1.0, 80),
        )

    def test_partial_pixel_support_is_unknown(self):
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        mask = np.ones((8, 8), dtype=np.uint8)
        matched, ratio, count = region_color_support(frame, mask, 0, 8, self.target, 42, min_pixels=100)
        self.assertIsNone(matched)
        self.assertEqual(count, 64)
        self.assertEqual(ratio, 0.0)

    def test_neutral_target_rejects_saturated_color_at_same_brightness(self):
        frame, mask = self.region(np.tile(np.array([0, 0, 128], dtype=np.uint8), (40, 1)))
        matched, ratio, _ = region_color_support(frame, mask, 0, 40, (128, 128, 128), 42, min_pixels=100)
        self.assertFalse(matched)
        self.assertEqual(ratio, 0.0)


class RegionTests(unittest.TestCase):
    def test_histogram_matches_reference_pixel_sampling(self):
        import numpy as np
        from monitor.common import _compute_region_color, _bgr_to_hex

        rng = np.random.default_rng(42)
        for h, w in ((6, 4), (25, 23), (120, 60), (256, 512)):
            frame = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
            mask = rng.random((h, w)) > 0.4
            for fraction in (0.3, 0.6, 1.0):
                ys, xs = np.where(mask)
                if len(xs) >= 16:
                    trim = (1 - fraction) * 50
                    left, right = np.percentile(xs, [trim, 100 - trim]).astype(int)
                    if right > left:
                        keep = (xs >= left) & (xs <= right)
                        ys, xs = ys[keep], xs[keep]
                median = np.rint(np.median(frame[ys, xs], axis=0)).astype(int)
                self.assertEqual(
                    _compute_region_color(frame, mask, 0, h, center_band_fraction=fraction),
                    (_bgr_to_hex(tuple(median)), len(xs)),
                )
