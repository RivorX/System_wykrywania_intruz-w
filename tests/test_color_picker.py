import os
import unittest
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QWidget

from monitor.color_picker import (
    ColorPickerDialog,
    _FramePicker,
    _live_frame,
    _median_color_hex,
    pick_uniform_color,
)


class ColorPickerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_missing_live_frame_returns_none(self):
        self.assertIsNone(pick_uniform_color(SimpleNamespace(runtimes={}), "upper"))
        self.assertIsNone(pick_uniform_color(SimpleNamespace(), "lower"))

    def test_prefers_focused_source_and_copies_frame(self):
        first = np.zeros((4, 5, 3), dtype=np.uint8)
        focused = np.full((4, 5, 3), (10, 20, 30), dtype=np.uint8)
        parent = SimpleNamespace(
            focused_source="cam-b",
            runtimes={
                "cam-a": SimpleNamespace(last_input=first),
                "cam-b": SimpleNamespace(last_input=focused),
            },
        )
        selected = _live_frame(parent)
        self.assertTrue(np.array_equal(selected, focused))
        selected[0, 0] = 0
        self.assertTrue(np.all(focused[0, 0] == (10, 20, 30)))

    def test_explicit_offline_source_does_not_sample_the_other_camera(self):
        parent = SimpleNamespace(
            runtimes={
                "live": SimpleNamespace(last_input=np.ones((5, 5, 3))),
                "lost": SimpleNamespace(last_input=None),
            }
        )
        self.assertIsNone(_live_frame(parent, "lost"))

    def test_median_sample_returns_rgb_hex(self):
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        frame[:, :] = (20, 80, 160)
        frame[0, 0] = (10, 20, 30)
        self.assertEqual(_median_color_hex(frame, 4, 4), "#A05014")

    def test_mouse_move_paints_contiguous_magnifier_without_crashing(self):
        frame = np.zeros((90, 120, 3), dtype=np.uint8)[:, ::-1]
        widget = _FramePicker(frame)
        widget.resize(720, 440)
        widget.show()
        self.app.processEvents()
        QTest.mouseMove(widget, QPoint(360, 220))
        self.app.processEvents()
        self.assertEqual(widget.cursor_image_pos, (60, 45))
        self.assertTrue(widget.frame.flags.c_contiguous)
        widget.close()

    def test_camera_switch_freezes_newest_frame_and_requires_apply(self):
        first = np.zeros((50, 70, 3), dtype=np.uint8)
        second = np.full((50, 70, 3), (10, 20, 30), dtype=np.uint8)
        parent = QWidget()
        parent.focused_source = "cam-a"
        parent.runtimes = {
            "cam-a": SimpleNamespace(last_input=first),
            "cam-b": SimpleNamespace(last_input=second),
        }
        dialog = ColorPickerDialog(parent, "upper", ["cam-a", "cam-b"], "cam-a")
        self.assertTrue(np.array_equal(dialog.picker.frame, first))
        first[:] = 255
        self.assertFalse(np.array_equal(dialog.picker.frame, first))
        dialog.combo.setCurrentText("cam-b")
        self.assertTrue(np.array_equal(dialog.picker.frame, second))
        dialog.show()
        self.app.processEvents()
        QTest.mouseClick(dialog.picker, Qt.MouseButton.LeftButton, pos=QPoint(360, 220))
        self.app.processEvents()
        self.assertTrue(dialog.apply_button.isEnabled())
        self.assertEqual(dialog.result(), 0)
        QTest.mouseClick(dialog.apply_button, Qt.MouseButton.LeftButton)
        self.assertEqual(dialog.result(), dialog.DialogCode.Accepted)
        dialog.close()
        parent.close()
