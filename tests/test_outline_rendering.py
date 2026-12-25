import unittest
from types import SimpleNamespace

import numpy as np

from monitor.common import PersonDetection
from monitor.rendering import RenderingMixin


def contour(points):
    return np.asarray(points, dtype=np.int32).reshape((-1, 1, 2))


class OutlineRenderingTests(unittest.TestCase):
    def test_overlapping_people_keep_both_labels_clear_of_camera_status(self):
        from unittest.mock import patch
        frame = np.zeros((200, 320, 3), np.uint8)
        people = [PersonDetection(x, 32, x + 80, 175, .93) for x in (10, 28)]
        style = dict(label_font_scale=.5, text_thickness=1, box_thickness=2, pad_x=2, pad_y=2, gap=2)
        with patch("monitor.rendering.person_label", side_effect=[
                np.full((18, 110, 3), value, np.uint8) for value in (81, 93)]):
            output = RenderingMixin()._draw_person_boxes(frame, people, style, header=(260, 28))
        for value in (81, 93):
            rows, _ = np.where((output == value).all(axis=2))
            self.assertEqual(len(rows), 18 * 110)
            self.assertGreaterEqual(rows.min(), 28)

    def test_full_frame_uses_contour_and_preserves_input(self):
        frame = np.zeros((40, 50, 3), np.uint8)
        person = PersonDetection(5, 5, 40, 35, .9, is_intruder=True)
        person.outline = (contour([(8, 8), (34, 8), (30, 30), (10, 28)]),)
        style = dict(label_font_scale=.5, text_thickness=1, box_thickness=2, pad_x=2, pad_y=2, gap=1)
        result = RenderingMixin()._draw_person_boxes(frame, [person], style)
        self.assertTrue(result[8, 20, 2] > 0)  # contour top edge
        self.assertEqual(int(result[5, 20].sum()), 0)  # no detector rectangle
        self.assertFalse(frame.any())

    def test_outline_is_clipped_and_rectangle_fallback_uses_last_pixel(self):
        frame = np.zeros((10, 12, 3), np.uint8)
        person = PersonDetection(8, 7, 12, 10, .9, is_intruder=True)
        person.outline = (contour([(8, 7), (15, 7), (15, 14), (8, 14)]),)
        RenderingMixin._draw_detection_shape(frame, person, (0, 0, 255), 1)
        self.assertTrue(frame[7, 11, 2] > 0)
        self.assertTrue(frame[9, 8, 2] > 0)
        fallback = np.zeros_like(frame)
        person.outline = None
        RenderingMixin._draw_detection_shape(fallback, person, (0, 255, 0), 1)
        self.assertTrue(fallback[9, 11, 1] > 0)
        self.assertEqual(int(fallback[9, 6, 1]), 0)

    def test_grid_scales_contour_to_preview_geometry(self):
        frame = np.zeros((40, 60, 3), np.uint8)
        person = PersonDetection(10, 10, 50, 35, .9, is_intruder=True)
        person.outline = (contour([(20, 12), (40, 12), (40, 30), (20, 30)]),)
        runtime = SimpleNamespace(last_boxes=[person], mode="day", person_count=1,
                                  intruder_count=1, alert=True, last_infer_ts=1.0, status="ok")
        canvas = SimpleNamespace(width=lambda: 30, height=lambda: 20)
        renderer = RenderingMixin()
        renderer.live_tile_header_visible = True
        preview = renderer._grid_preview(frame, canvas, runtime, "cam", None)
        self.assertEqual(preview.shape[:2], (20, 30))
        self.assertTrue(preview[6, 15, 2] > 0)
        self.assertEqual(int(preview[10, 6].sum()), 0)
        first = runtime.grid_paths
        again = renderer._grid_preview(frame, canvas, runtime, "cam", None)
        self.assertIs(again, preview)
        self.assertIs(first, runtime.grid_paths)
        canvas.width = lambda: 24
        resized = renderer._grid_preview(frame, canvas, runtime, "cam", None)
        self.assertIsNot(resized, preview)
        self.assertFalse(np.shares_memory(resized, frame))
        self.assertIsNot(first, runtime.grid_paths)
        runtime.last_boxes = []
        cleared = renderer._grid_preview(frame, canvas, runtime, "cam", None)
        self.assertFalse(cleared.any())

    def test_held_detection_uses_grey_rectangle_even_with_outline(self):
        frame = np.zeros((20, 20, 3), np.uint8)
        person = PersonDetection(4, 4, 15, 16, .9, held=True)
        person.outline = (contour([(8, 8), (12, 8), (12, 12), (8, 12)]),)
        renderer = RenderingMixin()
        style = dict(label_font_scale=.5, text_thickness=1, box_thickness=2, pad_x=2, pad_y=2, gap=1)
        result = renderer._draw_person_boxes(frame, [person], style)
        self.assertTrue(result[4, 8, 0] > 0)
        self.assertEqual(int(result[8, 8].sum()), 0)

    def test_inferred_partial_confirmation_keeps_blue_outline_in_both_previews(self):
        person = PersonDetection(5, 5, 40, 35, .9, is_intruder=False, label="pracownik*")
        person.uniform_inferred = True
        person.outline = (contour([(8, 8), (34, 8), (30, 30), (10, 28)]),)
        style = dict(label_font_scale=.5, text_thickness=1, box_thickness=2, pad_x=2, pad_y=2, gap=1)

        full = RenderingMixin()._draw_person_boxes(np.zeros((40, 50, 3), np.uint8), [person], style)
        self.assertGreater(int(full[8, 20, 0]), 0)
        self.assertEqual(int(full[8, 20, 2]), 0)

        runtime = SimpleNamespace(last_boxes=[person], mode="day", person_count=1,
                                  intruder_count=0, alert=False, last_infer_ts=1.0, status="ok")
        renderer = RenderingMixin()
        renderer.live_tile_header_visible = True
        grid = renderer._grid_preview(np.zeros((40, 60, 3), np.uint8),
                                      SimpleNamespace(width=lambda: 30, height=lambda: 20),
                                      runtime, "cam", None)
        self.assertGreater(int(grid[4, 15, 0]), 0)
        self.assertEqual(int(grid[4, 15, 2]), 0)


if __name__ == "__main__":
    unittest.main()
