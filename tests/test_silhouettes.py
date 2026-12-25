import unittest

import cv2
import numpy as np

from monitor.common import PersonDetection
from monitor.native_uniform import _load, classify
from monitor.outlines import silhouette
from utils.onnx_engine import _MaskProjection


class SilhouetteTests(unittest.TestCase):
    def test_truncated_ends_reach_frame_without_stretching_interior(self):
        mask = np.ones((354, 634), np.uint8)
        mask[:80, :80] = 0
        path, = silhouette(mask, (3, 3, 637, 357), (360, 640))
        self.assertEqual(cv2.boundingRect(path), (0, 0, 640, 360))
        self.assertTrue(any(x == 83 and y == 0 for x, y in path[:, 0]))
        self.assertFalse(path.flags.writeable)
        mask[:10] = 0
        path, = silhouette(mask, (3, 3, 637, 357), (360, 640))
        self.assertEqual(path[:, 0, 1].min(), 13)

    def test_disconnected_limb_and_noise(self):
        mask = np.zeros((90, 50), bool)
        mask[2:80, 5:32] = True
        mask[45:56, 38:44] = True
        mask[88, 49] = True
        paths = silhouette(mask, (100, 40, 200, 220), (480, 640))
        self.assertEqual(len(paths), 2)
        self.assertEqual(silhouette(~np.ones_like(mask), (0, 0, 50, 90), mask.shape), ())

    def test_odd_padding_preserves_pixel_alignment(self):
        for h, w in [(357, 640), (640, 357)]:
            left, top = (640-w)//2, (640-h)//2
            proto = np.random.default_rng(42).standard_normal((1, 160, 160)).astype(np.float32)
            masks = _MaskProjection(np.ones((1, 7), np.float32), proto,
                                    (1, left, top), (h, w), True)
            expected = cv2.resize(proto[0], (640, 640))[top:top+h, left:left+w] > 0
            np.testing.assert_array_equal(masks.data[0], expected)

    @unittest.skipUnless(_load(), "Native kernel unavailable")
    def test_packed_masks_keep_instance_order_and_skip_empty_rois(self):
        for side in (512, 640):
            proto = np.zeros((32, side//4, side//4), np.float32)
            proto[0, :, :side//8] = 1
            proto[0, :, side//8:] = -1
            rows = np.zeros((3, 38), np.float32)
            rows[:, 6] = [1, 0, -1]
            masks = _MaskProjection(rows, proto, (side/640, 0, 0), (640, 640), True, side)
            boxes = [PersonDetection(0, 0, 640, 640, .9) for _ in rows]
            result = classify(np.zeros((640, 640, 3), np.uint8), masks, np.array([2, 1, 0]),
                              boxes, (0, 0, 0), (0, 0, 0), 42., .6, 20)
            self.assertIsNotNone(result)
            self.assertEqual(boxes[1].outline, ())
            self.assertGreaterEqual(boxes[0].outline[0][:, 0, 0].min(), 320)
            self.assertLess(boxes[2].outline[0][:, 0, 0].max(), 320)
            self.assertIs(masks.proto, proto)
