import unittest
from unittest.mock import Mock, patch

import numpy as np
from PyQt6.QtWidgets import QApplication

from monitor.widgets import VideoCanvas, VideoTile, MaskEditorWidget
from monitor.recordings import RecordingsMixin


APP = QApplication.instance() or QApplication([])


class PreviewFrameTests(unittest.TestCase):
    def test_dense_tile_elides_long_camera_name_and_keeps_status_text(self):
        tile = VideoTile("Magazyn północny — kamera wejściowa 04")
        tile.resize(180, 110)
        tile.show()
        APP.processEvents()
        tile.set_alert_state(True)
        tile.update_view(None, meta_text="ALARM · 3 os.", zoom=1, pan_x=0, pan_y=0)
        APP.processEvents()

        self.assertIn("…", tile.title_label.text())
        self.assertIn("ALARM", tile.meta_label.text())
        self.assertEqual(tile.title_label.toolTip(), "Magazyn północny — kamera wejściowa 04")
        self.assertEqual(tile.meta_label.toolTip(), "ALARM · 3 os.")
        tile.close()

    def test_seek_reuses_nearby_frames_and_rejects_failed_backward_seek(self):
        owner = RecordingsMixin()
        owner.recording_capture = capture = Mock()
        capture.read.return_value = (True, np.zeros((2, 2, 3), np.uint8))
        capture.get.side_effect = [0, 1, 5]
        capture.set.return_value = False
        owner.recording_frame_count, owner.recording_fps = 100, 25
        owner.recording_duration_sec, owner.recording_playing = 4, False
        owner.recording_canvas, owner.recording_slider, owner.recording_time_label = Mock(), Mock(), Mock()
        owner.recording_zoom = 1
        owner.recording_pan_x = owner.recording_pan_y = 0
        self.assertTrue(owner._seek_recording(0))
        self.assertTrue(owner._seek_recording(4))
        capture.set.assert_not_called()
        self.assertEqual(capture.grab.call_count, 3)
        self.assertFalse(owner._seek_recording(2))
        self.assertEqual(owner.recording_current_frame, 4)
        self.assertEqual(capture.read.call_count, 2)

    def test_held_box_in_recorded_frame_keeps_input_immutable(self):
        from monitor.common import PersonDetection
        from monitor.live import LiveMixin
        frame = np.zeros((48, 64, 3), np.uint8)
        frame.setflags(write=False)
        held = PersonDetection(5, 6, 40, 35, 0.9, held=True)
        style = dict(label_font_scale=0.5, text_thickness=1, box_thickness=2, pad_x=2, pad_y=2, gap=1)
        result = LiveMixin()._draw_person_boxes(frame, [held], style)
        self.assertTrue(np.all(result[35, 40] == 160))
        self.assertFalse(frame.any())


    def test_same_buffer_mutation_refreshes_canvas_pixels(self) -> None:
        canvas = VideoCanvas("test")
        canvas.resize(32, 24)
        frame = np.zeros((24, 32, 3), dtype=np.uint8)
        canvas.set_frame(frame)
        first = canvas.pixmap().toImage().pixelColor(12, 12)
        frame[:] = (0, 0, 255)
        canvas.set_frame(frame)
        second = canvas.pixmap().toImage().pixelColor(12, 12)
        self.assertNotEqual(first, second)

    def test_coalesced_repaint_and_detached_snapshot(self):
        canvas = VideoCanvas("test")
        canvas.resize(160, 90)
        canvas.show()
        APP.processEvents()
        frame = np.zeros((180, 320, 3), np.uint8)
        import cv2
        with patch("monitor.widgets.cv2.resize", wraps=cv2.resize) as resize:
            for red in (30, 80, 120):
                frame[:, :, 2] = red
                canvas.set_frame(frame)
            APP.processEvents()
            self.assertEqual(resize.call_count, 1)
        snapshot = canvas.pixmap()
        self.assertEqual(canvas.grab().toImage().pixelColor(20, 20).red(), 120)
        frame[:] = 0
        canvas.set_frame(frame)
        self.assertEqual(canvas.grab().toImage().pixelColor(20, 20).red(), 0)
        self.assertEqual(snapshot.toImage().pixelColor(20, 20).red(), 120)
        canvas.set_frame(None)
        self.assertTrue(canvas.pixmap().isNull())
        canvas.close()

    def test_mask_clear_can_be_undone(self):
        mask = [[(0.0, 0.0), (0.8, 0.1), (0.1, 0.8)]]
        editor = MaskEditorWidget(np.zeros((12, 12, 3), np.uint8), mask)
        editor.clear_rect()
        self.assertEqual(editor.get_rect(), [])
        editor.undo_polygon()
        self.assertEqual(editor.get_rect(), mask)

    def test_zoom_crops_before_resizing(self):
        frame = np.zeros((200, 400, 3), np.uint8)
        frame[:, 300:] = (0, 0, 255)
        canvas = VideoCanvas("test")
        canvas.resize(200, 100)
        canvas.set_frame(frame)
        canvas.set_transform(8, 1, 0)
        self.assertEqual(canvas.pixmap().width(), 200)
        self.assertEqual(canvas.pixmap().toImage().pixelColor(100, 50).red(), 255)


class RecordingClockTests(unittest.TestCase):
    def test_delayed_timer_seeks_to_wall_clock_frame(self) -> None:
        class Capture:
            def __init__(self):
                self.position = 0
                self.set_positions = []

            def read(self):
                return True, np.zeros((4, 4, 3), dtype=np.uint8)

            def set(self, prop, value):
                self.position = int(value)
                self.set_positions.append(int(value))

            def get(self, prop):
                return self.position + 1

        class Slider:
            def setValue(self, value):
                self.value = value

        class Label:
            def setText(self, text):
                self.text = text

        class Timer:
            def stop(self):
                pass

        class Owner:
            _tick_recording = RecordingsMixin._tick_recording
            _recording_stop = lambda self: None

        owner = Owner()
        owner.recording_capture = Capture()
        owner.recording_play_started_ts = 10.0
        owner.recording_play_start_frame = 0
        owner.recording_current_frame = 0
        owner.recording_fps = 30.0
        owner.recording_frame_count = 60
        owner.recording_duration_sec = 2.0
        owner.recording_timer = Timer()
        owner.recording_playing = True
        owner.recording_canvas = type("Canvas", (), {"set_frame": lambda *a, **k: None})()
        owner.recording_zoom = 1.0
        owner.recording_pan_x = owner.recording_pan_y = 0.0
        owner.recording_slider = Slider()
        owner.recording_slider_internal = False
        owner.recording_time_label = Label()
        with patch("monitor.recordings.time.perf_counter", return_value=11.0):
            owner._tick_recording()
        self.assertEqual(owner.recording_capture.set_positions, [30])
        self.assertEqual(owner.recording_current_frame, 30)


if __name__ == "__main__":
    unittest.main()
