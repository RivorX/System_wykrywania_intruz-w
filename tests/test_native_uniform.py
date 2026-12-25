import unittest

import numpy as np
from monitor.common import PersonDetection, _extract_mask_roi_for_detection, _mask_row_percentile_bounds
from monitor.native_uniform import _load, classify
from monitor.uniform_color import region_evidence
from utils.onnx_engine import _MaskProjection


@unittest.skipUnless(_load(), "Compile uniform_kernel.dll to run native parity checks")
class NativeTests(unittest.TestCase):
    @staticmethod
    def _partial_case(mask_start, mask_end, reference=(0, 128)):
        h = w = 128
        frame = np.zeros((h, w, 3), np.uint8)
        frame[:] = (0, 0, 255)
        rows = np.zeros((1, 38), np.float32)
        proto = np.full((32, h, w), -1, np.float32)
        proto[:, mask_start:mask_end, :] = 1
        rows[0, 6:] = 1
        projection = _MaskProjection(rows, proto, (1., 0, 0), (h, w), True, imgsz=h)
        box = PersonDetection(0, 0, w, h, .9)
        box.uniform_reference = reference
        result = classify(frame, projection, np.array([0]), [box], (0, 0, 255),
                          (0, 0, 255), 42., 1., 1)
        return box, result

    def test_partial_upper_occlusion_reconstructs_bands_and_records_span(self):
        box, result = self._partial_case(6, 32)
        self.assertIsNotNone(result)
        self.assertEqual(box.uniform_span, (25, 127))
        self.assertTrue(box.uniform_partial)
        self.assertGreater(result[0][1].count, 0)
        self.assertGreater(result[0][2].count, 0)

    def test_partial_lower_occlusion_reconstructs_bands_and_records_span(self):
        box, result = self._partial_case(0, 21)
        self.assertIsNotNone(result)
        self.assertEqual(box.uniform_span, (0, 84))
        self.assertTrue(box.uniform_partial)
        self.assertGreater(result[0][1].count, 0)
        self.assertGreater(result[0][2].count, 0)

    def test_native_roi_matches_compact_reference(self):
        rng = np.random.default_rng(42)
        for model_size in (640, 512):
            for h, w in [(720, 1280), (640, 640), (480, 640), (1080, 1920), (1280, 720)]:
                frame = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
                scale = model_size / max(h, w)
                geometry = (scale, (model_size - round(scale * w)) // 2,
                            (model_size - round(scale * h)) // 2)
                for i in range(5):
                    rows = rng.normal(size=(12, 38)).astype(np.float32)
                    proto_size = model_size // 4
                    proto = rng.normal(size=(32, proto_size, proto_size)).astype(np.float32)
                    masks = _MaskProjection(rows, proto, geometry, (h, w), True, imgsz=model_size)
                    boxes = []
                    for j in range(len(rows)):
                        x, y = int(rng.integers(w)), int(rng.integers(h))
                        boxes.append(PersonDetection(x, y, min(w,x+int(rng.integers(1,270))),
                                                     min(h,y+int(rng.integers(1,450))), .9))
                    colors = ((0, 0, 255), (125, 125, 125))
                    fraction = (.3, .45, .6, .99, 1.)[i]
                    results = classify(frame, masks, np.arange(len(rows)), boxes, *colors, 42., fraction, 20)
                    self.assertIsNotNone(results)
                    for box, mask, result in zip(boxes, masks.data, results):
                        info = _extract_mask_roi_for_detection(mask, box, frame.shape)
                        if info is None:
                            self.assertEqual(result[0], 0)
                            continue
                        roi, (x, y, right, bottom) = info
                        bounds = _mask_row_percentile_bounds(roi)
                        expected = [True]
                        for channel in range(2):
                            evidence = region_evidence(frame[y:bottom, x:right], roi,
                                *bounds[2*channel:2*channel+2], colors[channel], 42.,
                                center_band_fraction=fraction, min_pixels=20)
                            expected.append(evidence)
                        self.assertEqual(result, tuple(expected), (model_size, h, w, box))
