import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt6.QtWidgets import QApplication, QWidget

from monitor.color_picker import ColorPickerDialog, _representative_color


class ColorPickerQualityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_isolated_highlights_do_not_replace_dominant_fabric_color(self):
        frame = np.full((13, 13, 3), (35, 90, 170), dtype=np.uint8)
        frame[::2, ::2] = (255, 255, 255)
        color, support = _representative_color(frame, 6, 6)
        self.assertIn(color, {"#AA5A23", "#AB5A24"})
        self.assertGreater(support, 0.70)

    def test_mixed_patch_returns_an_existing_dominant_color_and_low_support(self):
        frame = np.empty((13, 13, 3), dtype=np.uint8)
        frame[:, :6] = (20, 40, 190)
        frame[:, 6:] = (170, 80, 20)
        color, support = _representative_color(frame, 6, 6)
        self.assertIn(color, {"#BE2814", "#1450AA"})
        self.assertLess(support, 0.58)

    def test_click_near_garment_edge_ignores_larger_background_area(self):
        frame = np.full((13, 13, 3), (150, 150, 150), dtype=np.uint8)
        frame[:, :5] = (35, 90, 170)
        color, support = _representative_color(frame, 4, 6)
        self.assertIn(color, {"#AA5A23", "#AB5A24"})
        self.assertGreater(support, 0.30)
        self.assertLess(support, 0.50)

    def test_small_print_color_under_pointer_is_sampled_and_flagged(self):
        frame = np.full((13, 13, 3), (170, 80, 20), dtype=np.uint8)
        frame[4:9, 4:9] = (20, 40, 190)
        color, support = _representative_color(frame, 6, 6)
        self.assertIn(color, {"#BE2814", "#BD2914"})
        self.assertLess(support, 0.58)

    def test_navy_next_to_charcoal_is_not_reported_as_one_fabric(self):
        frame = np.full((17, 17, 3), (70, 70, 70), np.uint8)
        frame[:, :8] = (48, 36, 31)
        color, support = _representative_color(frame, 7, 8)
        self.assertEqual(color, "#1F2430")
        self.assertAlmostEqual(support, 7 / 13)

    def test_shadowed_and_lit_fabric_match_as_one_color(self):
        lit = np.array((35, 90, 170), dtype=np.uint8)
        frame = np.empty((13, 13, 3), dtype=np.uint8)
        frame[:, :6] = lit
        frame[:, 6:] = (lit.astype(np.float32) * 0.55).astype(np.uint8)
        color, support = _representative_color(frame, 6, 6)
        self.assertGreater(support, 0.85)
        # A patch spanning shadow and light should report the fabric's more
        # visible lit tone, not average it into an unrelated muddy color.
        self.assertLess(abs(int(color[1:3], 16) - 0xAA), 35)

    def test_ambiguous_sample_warns_but_operator_can_apply_it(self):
        parent = QWidget()
        parent.runtimes = {}
        dialog = ColorPickerDialog(parent, "upper", ["camera"], "camera")
        # Exercise the feedback path directly; selection remains available.
        from monitor.color_picker import _FramePicker

        frame = np.full((8, 8, 3), (10, 20, 30), dtype=np.uint8)
        dialog.picker = _FramePicker(frame, dialog.picker_host)
        dialog.picker.selected_support = 0.5
        dialog.picker.selected_color = "#1E140A"
        dialog._preview_color("#1E140A")
        self.assertIn("mieszana", dialog.quality_label.text())
        self.assertTrue(dialog.apply_button.isEnabled())
        self.assertEqual(dialog.selected_color, "#1E140A")
        dialog.picker.selected_support = 1.0
        for color, hint in [("#CAEBFE", "prześwietlenie"), ("#09090A", "ciemna"), ("#2F5FA8", "100%")]:
            dialog._preview_color(color)
            self.assertIn(hint, dialog.quality_label.text())
            self.assertTrue(dialog.apply_button.isEnabled())
        dialog.close()
        parent.close()


if __name__ == "__main__":
    unittest.main()
