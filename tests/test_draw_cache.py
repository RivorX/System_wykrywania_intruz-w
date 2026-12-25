import unittest
from unittest.mock import patch

import cv2

from monitor.draw_cache import text_size


class DrawCacheTests(unittest.TestCase):
    def test_text_metrics_are_cached_without_changing_result(self):
        text_size.cache_clear()
        expected = cv2.getTextSize("intruz#7 0.91", cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        with patch("monitor.draw_cache.cv2.getTextSize", wraps=cv2.getTextSize) as measure:
            first = text_size("intruz#7 0.91", cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            second = text_size("intruz#7 0.91", cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        self.assertEqual(first, expected)
        self.assertEqual(second, expected)
        self.assertEqual(measure.call_count, 1)
