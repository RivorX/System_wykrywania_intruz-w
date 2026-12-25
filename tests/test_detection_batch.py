import threading
import unittest

import numpy as np

from monitor.detection import DetectionMixin


class _Predictor:
    def __init__(self, results):
        self.results = results
        self.calls = []

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        return self.results


class _DetectionHarness(DetectionMixin):
    def __init__(self):
        self.model = _Predictor(["detect-1", "detect-2"])
        self.day_seg_model = _Predictor(["seg-1", "seg-2"])
        self.predict_kwargs = {"conf": 0.4}
        self.day_seg_predict_kwargs = {"conf": 0.6, "retina_masks": True}
        self._model_lock = threading.Lock()
        self.uniform_enabled = True

    def _uniform_detection_enabled(self):
        return self.uniform_enabled

    def _profile_add(self, *_args, **_kwargs):
        pass


class DetectionBatchTests(unittest.TestCase):
    def test_day_uniform_passes_frame_list_once_to_segmentation_model(self):
        harness = _DetectionHarness()
        frames = [np.zeros((4, 5, 3), dtype=np.uint8) for _ in range(2)]

        self.assertEqual(harness._predict_batch_for_mode(frames, "day"), ["seg-1", "seg-2"])
        self.assertEqual(len(harness.day_seg_model.calls), 1)
        call = harness.day_seg_model.calls[0]
        self.assertIs(call["source"], frames)
        self.assertEqual({key: value for key, value in call.items() if key != "source"},
                         {"conf": 0.6, "retina_masks": True})
        self.assertEqual(harness.model.calls, [])

    def test_other_modes_pass_frame_list_once_to_detection_model(self):
        harness = _DetectionHarness()
        frames = [np.zeros((4, 5, 3), dtype=np.uint8) for _ in range(2)]

        self.assertEqual(harness._predict_batch_for_mode(frames, "night"), ["detect-1", "detect-2"])
        self.assertEqual(len(harness.model.calls), 1)
        call = harness.model.calls[0]
        self.assertIs(call["source"], frames)
        self.assertEqual(call["conf"], 0.4)
        self.assertEqual(harness.day_seg_model.calls, [])

    def test_empty_batch_skips_detection_model_call(self):
        harness = _DetectionHarness()

        self.assertEqual(harness._predict_batch_for_mode([], "night"), [])
        self.assertEqual(harness.model.calls, [])


if __name__ == "__main__":
    unittest.main()
