import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from utils.inference_utils import open_capture, redact_stream_url, protect_stream_url, unprotect_stream_url
from monitor.sources import SourcesMixin


class SourceValidationTests(unittest.TestCase):
    def test_fullscreen_tint_matches_original_pixels_after_mask_or_size_change(self):
        owner = SourcesMixin()
        owner._ignore_mask_cache = {}
        owner.runtimes = {}
        rng = np.random.default_rng(42)
        for source, shape in [
            ({"ignore_rect": [.1, .2, .5, .8]}, (120, 171)),
            ({"ignore_polys": [[(.1, .1), (.8, .2), (.3, .9)]]}, (120, 171)),
            ({"ignore_rect": [0, 0, 1, 1]}, (48, 65)),
            ({"ignore_rect": [.8, .8, .1, .1]}, (48, 65)),
        ]:
            owner._get_source_by_name = lambda _: source
            frame = rng.integers(0, 256, (*shape, 3), dtype=np.uint8)
            frame.flags.writeable = False
            mask = owner._get_or_build_ignore_mask("A", source, frame)
            overlay = frame.copy()
            overlay[mask == 0] = (70, 95, 220)
            expected = cv2.addWeighted(overlay, .30, frame, .70, 0.)
            for _ in range(2):
                np.testing.assert_array_equal(owner._build_fullscreen_display_frame("A", frame), expected)

    def test_normalization_rejects_unknown_type_and_invalid_stream_url(self) -> None:
        owner = object.__new__(SourcesMixin)
        normalized = owner._normalize_sources_entries(
            [
                {"type": "other", "value": "abc"},
                {"type": "stream", "value": "camera.local/live"},
                {"type": "stream", "value": "rtsp://user:secret@camera.local/live"},
            ]
        )
        self.assertEqual(len(normalized), 1)
        self.assertEqual(normalized[0]["type"], "stream")

    def test_url_credentials_are_redacted(self) -> None:
        self.assertEqual(
            redact_stream_url("failed rtsp://alice:secret@camera.local/live"),
            "failed rtsp://[REDACTED]@camera.local/live",
        )
        self.assertEqual(
            redact_stream_url("failed https://camera.local/live?token=topsecret&quality=hd"),
            "failed https://camera.local/live?token=[REDACTED]&quality=hd",
        )

    def test_dpapi_protection_roundtrips_or_is_identity_off_windows(self) -> None:
        secret_url = "rtsp://alice:p%40ss@camera.local/live?token=abc123"
        stored = protect_stream_url(secret_url)
        self.assertNotEqual(stored, secret_url) if __import__("os").name == "nt" else self.assertEqual(
            stored, secret_url
        )
        self.assertEqual(unprotect_stream_url(stored), secret_url)

    def test_open_capture_rejects_invalid_stream_and_passes_timeouts(self) -> None:
        with self.assertRaises(ValueError):
            open_capture({"type": "stream", "value": "camera.local/live"})
        fake_capture = Mock()
        fake_capture.isOpened.return_value = True
        params = [
            cv
            for cv in (
                getattr(__import__("cv2"), "CAP_PROP_OPEN_TIMEOUT_MSEC"),
                12000,
                getattr(__import__("cv2"), "CAP_PROP_READ_TIMEOUT_MSEC"),
                7000,
            )
        ]
        with patch("utils.inference_utils.cv2.VideoCapture", return_value=fake_capture) as capture:
            open_capture(
                {
                    "type": "stream",
                    "value": "rtsp://camera.local/live",
                    "video_decoder": "cpu",
                    "open_timeout_ms": 12000,
                    "read_timeout_ms": 7000,
                }
            )
            capture.assert_called_once_with("rtsp://camera.local/live", __import__("cv2").CAP_FFMPEG, params)


if __name__ == "__main__":
    unittest.main()
