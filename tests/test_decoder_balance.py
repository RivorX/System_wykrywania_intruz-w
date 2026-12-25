import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from monitor.decoder_balance import DecoderBalance, try_software_decoder
from monitor.model_quality import quality_signal


def camera(kind="video", rate=25):
    return SimpleNamespace(
        capture=Mock(acceleration=5, cpu_requested=False),
        source={"type": kind},
        source_fps=rate,
        infer_fps=7.8,
        capture_latest_seq=1,
    )


class BalancingTests(unittest.TestCase):
    def test_quality_does_not_penalize_slow_decoding(self):
        slow, fast = camera(), camera()
        fast.infer_fps = 15
        sources = {"a": slow, "b": fast}
        self.assertEqual(quality_signal(sources, {"a": 8, "b": 25}, 0), 1)
        self.assertEqual(quality_signal(sources, {"a": 24, "b": 25}, 0), -1)
        slow.source["enabled"] = False
        self.assertEqual(quality_signal(sources, {}, 0), 1)

    def test_sustained_backlog_moves_a_subset_only_with_spare_cpu(self):
        for idle, expected in ((10, 0), (18, 1), (65, 2)):
            policy = DecoderBalance()
            sources = {str(i): camera("stream" if i == 0 else "video") for i in range(8)}
            model = SimpleNamespace(provider="DmlExecutionProvider")
            with patch(
                "monitor.decoder_balance.system_times", side_effect=[(i * idle, i * 100) for i in range(3)]
            ):
                for i in range(3):
                    for rt in sources.values():
                        rt.capture_latest_seq += 20
                    moved = policy.sample(sources, 10 + i * 2, model, automatic=True)
                    self.assertEqual(len(moved), expected if i == 2 else 0)
            sources["0"].capture.request_cpu.assert_not_called()
            self.assertTrue(model._capture_pressure)
            self.assertEqual(policy.prefer_cpu_on_open(), idle == 65)
            self.assertFalse(policy.prefer_cpu_on_open())

    def test_handoff_keeps_next_frame_and_releases_failed_candidate(self):
        active = Mock()
        active.get.side_effect = {
            cv2.CAP_PROP_POS_FRAMES: 42,
            cv2.CAP_PROP_FRAME_WIDTH: 4,
            cv2.CAP_PROP_FRAME_HEIGHT: 3,
        }.get
        frame = np.ones((3, 4, 3), np.uint8)
        with patch("monitor.decoder_balance.open_capture") as opener:
            cap = opener.return_value
            cap.read.return_value = (True, frame)
            cap.get.return_value = 43
            cap.set.return_value = False
            self.assertIsNone(try_software_decoder({"type": "video"}, active))
            cap.release.assert_called_once()
            cap.set.return_value = True
            replacement = try_software_decoder({"type": "video"}, active)
            cap.set.assert_called_with(cv2.CAP_PROP_POS_FRAMES, 42)
            self.assertIs(replacement.read()[1], frame)
            active.release.assert_not_called()
            self.assertIsNone(try_software_decoder({"type": "stream"}, active))
            self.assertEqual(opener.call_count, 2)
