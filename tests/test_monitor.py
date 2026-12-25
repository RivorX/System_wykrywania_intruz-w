"""Run in a fresh process so ONNX Runtime initializes before Qt on Windows."""

import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


class MonitorIntegration(unittest.TestCase):
    @unittest.skipUnless(
        all((ROOT / "models/base" / name).is_file() for name in ("yolo26n.onnx", "yolo26n-seg.onnx")),
        "Export both local ONNX models before the end-to-end test",
    )
    def test_video_mask_alarm_clip_and_restart(self):
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--probe"],
            env={**os.environ, "PYTHONPATH": str(ROOT / "scripts"), "QT_QPA_PLATFORM": "offscreen"},
            check=True,
            timeout=45,
        )


def exercise_video():
    from unittest.mock import patch
    import tempfile
    import time
    from inference_app import InferenceWindow
    from PyQt6.QtWidgets import QApplication
    import cv2

    app = QApplication([])
    with tempfile.TemporaryDirectory() as temp:
        os.environ["INTRUSION_DATA_DIR"] = temp
        window = InferenceWindow("config/inference.yaml")
        try:
            window.show()
            app.processEvents()
            assert not window.monitor_button.isEnabled()
            for width in (870, 1330):
                window.resize(width, 760)
                app.processEvents()
                for button in window.main_navigation_buttons:
                    assert button.isVisible() and button.width() >= 40 and button.accessibleName()
                    assert window.main_navigation_widget.rect().contains(button.geometry())
                    assert bool(button.text()) == (width == 1330)
            window.resize(1000, 760)
            app.processEvents()
            assert len(window.main_navigation_buttons) == window.main_tabs.count()
            for index, button in enumerate(window.main_navigation_buttons):
                button.click()
                assert window.main_tabs.currentIndex() == index
                assert window.main_tabs.currentWidget().isVisible()
            window.logs_text.setPlainText("first match\nsecond match")
            window.logs_search_edit.setText("match")
            window.logs_find_next_btn.click()
            assert window.logs_text.textCursor().blockNumber() == 0
            assert not window.logs_follow_checkbox.isChecked()
            window._find_next_log(backwards=True)
            assert window.logs_text.textCursor().blockNumber() == 1
            window.logs_search_edit.setText("missing")
            window.logs_find_next_btn.click()
            assert window.logs_feedback.text()
            window.logs_follow_checkbox.click()
            from monitor.landing import SourceChoice
            choices = window.setup_choices.findChildren(SourceChoice)
            assert len(choices) == 3
            for index, choice in enumerate(choices):
                window.main_tabs.setCurrentIndex(0)
                choice.click()
                assert window.main_tabs.currentIndex() == window.camera_tab_index
                assert window.source_type_tabs.currentIndex() == index
                assert window.source_add_stack.currentIndex() == index
            window._camera_indices = (1, 12)
            window._populate_camera_choices()
            window.camera_combo.setEditText("12")
            assert window._camera_choice() == 12
            window.camera_combo.setEditText("17")
            assert not window.camera_add_btn.isEnabled()
            window.stream_show_credentials_checkbox.click()
            window.main_tabs.setCurrentIndex(0)
            assert not window.stream_show_credentials_checkbox.isChecked()
            assert not window.playback_controls.isEnabled()
            assert not window.events_open_btn.isEnabled()
            window.navigation_toggle_btn.click()
            app.processEvents()
            assert not window.navigation_tabs_visible
            assert not window.main_navigation_widget.isVisible()
            assert window.navigation_toggle_btn.isVisible()
            toggle = window.navigation_toggle_btn
            assert window.childAt(toggle.mapTo(window, toggle.rect().center())) is toggle
            window.navigation_toggle_btn.click()
            app.processEvents()
            assert window.navigation_tabs_visible
            assert window.main_navigation_widget.isVisible()
            assert window.navigation_toggle_btn.isVisible()
            window.preview_tabs.setCurrentIndex(1)
            assert not window.live_header_toggle_btn.isVisible()
            window.preview_tabs.setCurrentIndex(0)
            assert window.live_header_toggle_btn.isVisible()
            initial = window.live_tile_header_visible
            for expected in (not initial, initial):
                window.live_header_toggle_btn.click()
                assert window.live_tile_header_visible == expected
                assert window.live_header_toggle_btn.isChecked() == expected
            window.events_min_visible_spin.setValue(0.3)
            assert window.settings_dirty
            window.events_clip_fps_spin.setValue(10)
            window.security_mode_combo.setCurrentIndex(window.security_mode_combo.findData("day"))
            assert window._commit_pending_settings()
            assert not window.settings_dirty
            frame = cv2.resize(cv2.imread(str(ROOT / "docs/kamera-z-maska.png")), (960, 540))
            path = Path(temp) / "probe.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (960, 540))
            try:
                assert writer.isOpened()
                for _ in range(25):
                    writer.write(frame)
            finally:
                writer.release()
            window._add_source("video", str(path), "visible")
            first_toggle = window.source_table.cellWidget(0, 5)
            window._add_source(
                "video",
                str(path),
                "masked",
                extra={
                    "ignore_polys": [[[0, 0], [0, 1], [1, 1], [1, 0]]],
                },
            )
            assert first_toggle is window.source_table.cellWidget(0, 5)
            window._log("hidden-log-probe")
            assert "hidden-log-probe" not in window.logs_text.toPlainText()
            window.main_tabs.setCurrentIndex(window.logs_index)
            assert "hidden-log-probe" in window.logs_text.toPlainText()
            window.monitor_jump.click()
            assert window.main_tabs.currentIndex() == 0
            window.monitor_button.click()
            visible, masked = window.runtimes["visible"], window.runtimes["masked"]
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                app.processEvents()
                if visible.person_visible_duration_sec >= 0.6 and masked.last_infer_ts > 0:
                    break
                time.sleep(0.01)
            assert visible.alert and visible.person_count > 0
            assert masked.last_infer_ts > 0 and not masked.alert and masked.person_count == 0
            window._populate_camera_overview()
            actions = [a for a in window.camera_overview.menu().actions() if a.isEnabled() and not a.isSeparator()]
            assert len(actions) == 2 and "ALARM" in actions[0].text()
            actions[0].trigger()
            assert window.focused_source == "visible"
            window._switch_to_grid_view()
            old_dir = window.events_output_dir
            old_index = window.events_index_path
            old_fps = window.events_clip_fps
            bad_dir = Path(temp) / "broken"
            bad_dir.mkdir()
            (bad_dir / "events_index.json").write_text("bad json")
            window.events_output_dir_edit.setText(str(bad_dir))
            window.events_clip_fps_spin.setValue(20)
            with patch("monitor.settings.QMessageBox.warning") as warn:
                assert not window._commit_pending_settings()
                warn.assert_called_once()
            assert window.live_running and window._infer_thread.is_alive()
            assert window.events_output_dir == old_dir and window.events_index_path == old_index
            assert window.events_clip_fps == old_fps and visible.event_clip_writer is not None
            window._discard_pending_settings()
            window.events_clip_fps_spin.setValue(15)
            with patch.object(window, "_persist_config", return_value=False):
                assert not window._commit_pending_settings()
            assert window.events_clip_fps == old_fps and window.live_running
            window.monitor_button.click()
            assert not window.live_running
            assert [e["source"] for e in window.event_entries] == ["visible"]
            window.main_navigation_buttons[2].click()
            assert window.events_stack.currentIndex() == 0
            assert window.events_camera_combo.findData("visible") >= 0
            window.events_mode_combo.setCurrentIndex(2)
            window._refresh_events_table()
            assert window.events_stack.currentIndex() == 1
            window._reset_event_filters()
            window._refresh_events_table(select_newest=True)
            assert window.events_stack.currentIndex() == 0
            assert window.events_open_btn.isEnabled()
            window.events_open_btn.click()
            assert window.preview_tabs.currentIndex() == 1 and window.main_tabs.currentIndex() == 0
            assert window.recording_playing and window.playback_controls.isEnabled()
            window.recording_pause_btn.click()
            assert not window.recording_playing
            window.recording_play_btn.click()
            assert window.recording_playing
            window.preview_tabs.setCurrentIndex(0)
            assert not window.recording_playing
            window.recording_stop_btn.click()
            window._release_recording_capture()
            cap = cv2.VideoCapture(window.event_entries[0]["file"])
            try:
                assert cap.read()[0]
            finally:
                cap.release()
        finally:
            window._discard_pending_settings()
            window.close()
        restored = InferenceWindow("config/inference.yaml")
        try:
            assert len(restored.event_entries) == 1
            assert len(restored.sources) == 2 and restored.sources[1]["ignore_polys"]
            assert restored.security_cfg["mode"] == "day"
        finally:
            restored.close()


if __name__ == "__main__" and "--probe" in sys.argv:
    exercise_video()
