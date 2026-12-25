"""Deterministic checks for YOLO26 ONNX compact mask decoding."""

import unittest
from pathlib import Path

import cv2
import numpy as np

from scripts.utils.onnx_engine import OnnxModel


ROOT = Path(__file__).resolve().parents[1]


class InputParityTests(unittest.TestCase):
    def test_padding_channels_strides_and_alternating_aspects(self):
        rng = np.random.default_rng(42)
        for h, w in [(720, 1280), (641, 319), (640, 640), (479, 639), (360, 640), (720, 1280)]:
            frame = rng.integers(0, 256, (h, w * 2, 3), dtype=np.uint8)[:, ::2]
            canvas, scale, left, top = OnnxModel._letterbox(frame)
            expected = cv2.dnn.blobFromImage(canvas, scalefactor=1 / 255, swapRB=True)
            actual, *geometry = OnnxModel._prepare_input(frame)
            self.assertEqual(geometry, [scale, left, top])
            np.testing.assert_array_equal(actual, expected)

    def test_postprocess_preserves_unique_and_tied_score_order(self):
        rng = np.random.default_rng(23)
        frame = np.zeros((32, 48, 3), np.uint8)
        for tied in (False, True):
            pred = np.zeros((1, 300, 6), np.float32)
            pred[0, :, 4] = rng.random(300, dtype=np.float32)
            if tied:
                pred[0, 40:44, 4] = 0.9
            model = OnnxModel.__new__(OnnxModel)
            model.task, model.names = "detect", {0: "person"}
            model._forward = lambda frames, out=pred: iter(
                (frames[0], (1.0, 0, 0), [out], 0) for _ in [None]
            )
            result = model.predict(frame, max_det=100)[0].boxes.data
            scores = pred[0, :, 4]
            expected = np.flatnonzero(scores >= 0.25)
            expected = expected[np.argsort(scores[expected])[::-1]][:100]
            np.testing.assert_array_equal(result[:, 4], scores[expected])
            self.assertEqual(len(model.predict(frame, max_det=0)[0].boxes.data), 0)


class OnnxCompactMaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model_path = ROOT / "models" / "base" / "yolo26n-seg.onnx"
        cls.image = cv2.imread(str(ROOT / "docs" / "kamera-z-maska.png"))
        if not cls.model_path.is_file() or cls.image is None:
            raise unittest.SkipTest("Local YOLO26 segmentation model or sample image is unavailable")
        cls.model = OnnxModel(cls.model_path, device="cpu")

    def test_compact_masks_align_to_unpadded_non_square_frame(self):
        frame = self.image
        canvas, scale, left, top = self.model._letterbox(frame)
        tensor = cv2.dnn.blobFromImage(canvas, scalefactor=1 / 255, swapRB=True)
        pred, proto = self.model._run({self.model.input_name: tensor})
        rows = pred[0]
        rows = rows[(rows[:, 4] >= 0.27) & (rows[:, 5].astype(np.int64) == 0)]
        h, w = frame.shape[:2]
        rh, rw = round(h * scale), round(w * scale)
        reference = []
        for row in rows:
            logits = np.einsum("c,chw->hw", row[6:], proto[0])
            logits = cv2.resize(logits, (640, 640), interpolation=cv2.INTER_LINEAR)
            reference.append(logits[top : top + rh, left : left + rw] > 0)
        compact = self.model.predict(frame, conf=0.27, classes=[0], compact_masks=True)[0]
        self.assertEqual(compact.masks.data.shape, (len(rows), rh, rw))
        ious = []
        for expected, actual in zip(reference, compact.masks.data):
            union = np.logical_or(expected, actual).sum()
            ious.append(np.logical_and(expected, actual).sum() / max(1, union))
        self.assertGreater(float(np.mean(ious)), 0.98)
        full = self.model.predict(frame, conf=0.27, classes=[0])[0]
        self.assertEqual(full.masks.data.shape[1:], frame.shape[:2])


if __name__ == "__main__":
    unittest.main()
