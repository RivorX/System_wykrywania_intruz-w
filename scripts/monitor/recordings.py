from __future__ import annotations
from pathlib import Path
import time
import cv2
from PyQt6.QtWidgets import QFileDialog, QMessageBox
from utils.config_utils import resolve_path
from utils.inference_utils import open_video_file_capture
from monitor.common import _clamp, _to_relative_or_abs, _format_seconds


class RecordingsMixin:
    def _browse_recording_file(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Wybierz nagranie",
            str(resolve_path("data/videos")),
            "Pliki wideo (*.mp4 *.avi *.mkv *.mov *.wmv *.m4v);;Wszystkie pliki (*.*)",
        )
        if file_path:
            self.recording_path_edit.setText(file_path)
            self._load_recording_from_input()

    def _release_recording_capture(self) -> None:
        if self.recording_capture is not None:
            self.recording_capture.release()
            self.recording_capture = None

    def _load_recording_from_input(self) -> None:
        raw_path = self.recording_path_edit.text().strip()
        if not raw_path:
            QMessageBox.warning(self, "Nagranie", "Wskaż plik nagrania.")
            return

        path = resolve_path(raw_path)
        if not path.exists():
            QMessageBox.warning(self, "Nagranie", f"Plik nie istnieje:\n{path}")
            return

        self._open_recording(path)

    def _open_recording(self, path: Path) -> None:
        self._recording_pause()
        self._release_recording_capture()

        self.playback_controls.setEnabled(False)
        self.recording_canvas.set_frame(None)
        self.recording_time_label.setText("00:00 / 00:00")
        self.recording_slider.setRange(0, 0)
        capture = open_video_file_capture(path)
        if not capture.isOpened():
            self.recording_status_label.setText("Nie udało się otworzyć tego pliku. Wybierz inne nagranie.")
            QMessageBox.warning(self, "Nagranie", f"Nie można otworzyć nagrania:\n{path}")
            return

        self.recording_capture = capture
        self.playback_controls.setEnabled(True)
        self.recording_frame_count = max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        self.recording_fps = fps if fps > 1e-3 else 25.0
        self.recording_duration_sec = (
            float(self.recording_frame_count) / self.recording_fps if self.recording_frame_count > 0 else 0.0
        )
        self.recording_status_label.setText(
            f"{path.name} · {_format_seconds(self.recording_duration_sec)} · {self.recording_fps:.1f} kl./s"
        )
        self.recording_current_frame = 0
        self.recording_play_started_ts = 0.0
        self.recording_play_start_frame = 0
        self.recording_zoom = 1.0
        self.recording_pan_x = 0.0
        self.recording_pan_y = 0.0

        self.recording_slider_internal = True
        self.recording_slider.setRange(0, max(0, self.recording_frame_count - 1))
        self.recording_slider.setValue(0)
        self.recording_slider_internal = False

        if not self._seek_recording(0):
            self._release_recording_capture()
            self.playback_controls.setEnabled(False)
            self.recording_status_label.setText("Nie udało się odczytać obrazu. Sprawdź plik lub wybierz inne nagranie.")
            return

        self.runtime_cfg["last_recording_path"] = _to_relative_or_abs(path)
        self._persist_config(show_message=False)
        self._log(f"Wczytano nagranie: {path}")

    def _seek_recording(self, frame_index: int) -> bool:
        if self.recording_capture is None:
            return False

        frame_index = int(_clamp(float(frame_index), 0.0, float(max(0, self.recording_frame_count - 1))))
        # A newly opened decoder is already at zero. Short forward slider
        # steps can also reuse the decoder instead of seeking to a keyframe.
        next_frame = self.recording_capture.get(cv2.CAP_PROP_POS_FRAMES)
        distance = frame_index - next_frame
        if 0 <= distance <= 4 and next_frame == int(next_frame):
            for _ in range(int(distance)):
                if not self.recording_capture.grab():
                    return False
        elif not self.recording_capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index):
            return False
        ok, frame = self.recording_capture.read()
        if not ok or frame is None:
            return False

        self.recording_current_frame = frame_index
        if self.recording_playing:
            self.recording_play_start_frame = frame_index
            self.recording_play_started_ts = time.perf_counter()
        self.recording_canvas.set_frame(
            frame,
            zoom=self.recording_zoom,
            pan_x=self.recording_pan_x,
            pan_y=self.recording_pan_y,
        )

        self.recording_slider_internal = True
        self.recording_slider.setValue(frame_index)
        self.recording_slider_internal = False

        current_sec = float(frame_index) / self.recording_fps
        self.recording_time_label.setText(
            f"{_format_seconds(current_sec)} / {_format_seconds(self.recording_duration_sec)}"
        )
        return True

    def _recording_play(self) -> None:
        if self.recording_capture is None:
            self._load_recording_from_input()
            if self.recording_capture is None:
                return

        interval_ms = max(10, int(1000.0 / max(1.0, self.recording_fps)))
        self.recording_play_start_frame = self.recording_current_frame
        self.recording_play_started_ts = time.perf_counter()
        self.recording_timer.start(interval_ms)
        self.recording_playing = True
        self.recording_play_btn.setEnabled(False)
        self.recording_pause_btn.setEnabled(True)
        self._log("Rozpoczęto odtwarzanie.")

    def _recording_pause(self) -> None:
        if not self.recording_playing:
            return
        self.recording_timer.stop()
        self.recording_playing = False
        self.recording_play_btn.setEnabled(True)
        self.recording_pause_btn.setEnabled(False)
        self._log("Wstrzymano odtwarzanie.")

    def _recording_stop(self) -> None:
        was_playing = self.recording_playing
        self.recording_timer.stop()
        self.recording_playing = False
        self.recording_play_btn.setEnabled(True)
        self.recording_pause_btn.setEnabled(False)
        if self.recording_capture is not None:
            self._seek_recording(0)
        if was_playing:
            self._log("Zakończono odtwarzanie.")

    def _tick_recording(self) -> None:
        if self.recording_capture is None:
            self.recording_timer.stop()
            self.recording_playing = False
            return

        if getattr(self, "recording_slider_user_drag", False):
            return
        elapsed = max(0.0, time.perf_counter() - self.recording_play_started_ts)
        target_frame = self.recording_play_start_frame + int(elapsed * self.recording_fps)
        if target_frame <= self.recording_current_frame:
            return
        if self.recording_frame_count > 0 and target_frame >= self.recording_frame_count:
            self._recording_stop()
            return
        # A delayed GUI timer must catch up to wall-clock playback instead of
        # permanently slowing the recording by one frame per late callback.
        skipped = target_frame - self.recording_current_frame - 1
        if 0 < skipped <= 4:
            # Small skips can decode sequentially without restarting at a keyframe.
            for _ in range(skipped):
                if not self.recording_capture.grab():
                    self._recording_stop()
                    return
        elif skipped > 4:
            self.recording_capture.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        ok, frame = self.recording_capture.read()
        if not ok or frame is None:
            self._recording_stop()
            return

        current_frame = int(self.recording_capture.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        if current_frame < 0:
            current_frame = 0
        self.recording_current_frame = current_frame

        self.recording_canvas.set_frame(
            frame,
            zoom=self.recording_zoom,
            pan_x=self.recording_pan_x,
            pan_y=self.recording_pan_y,
        )

        self.recording_slider_internal = True
        self.recording_slider.setValue(current_frame)
        self.recording_slider_internal = False

        current_sec = float(current_frame) / self.recording_fps
        self.recording_time_label.setText(
            f"{_format_seconds(current_sec)} / {_format_seconds(self.recording_duration_sec)}"
        )

    def _on_recording_slider_pressed(self) -> None:
        self.recording_slider_user_drag = True

    def _on_recording_slider_released(self) -> None:
        self.recording_slider_user_drag = False
        self._seek_recording(self.recording_slider.value())

    def _on_recording_slider_changed(self, value: int) -> None:
        if self.recording_slider_internal:
            return
        if self.recording_capture is None:
            return
        if not self.recording_slider_user_drag:
            self._seek_recording(value)
        else:
            current_sec = float(value) / max(1.0, self.recording_fps)
            self.recording_time_label.setText(
                f"{_format_seconds(current_sec)} / {_format_seconds(self.recording_duration_sec)}"
            )

    def _change_recording_zoom(self, direction: int) -> None:
        scale = 1.12 if direction > 0 else (1.0 / 1.12)
        self.recording_zoom = _clamp(self.recording_zoom * scale, 1.0, 8.0)
        if self.recording_zoom <= 1.01:
            self.recording_pan_x = 0.0
            self.recording_pan_y = 0.0
        self.recording_canvas.set_transform(self.recording_zoom, self.recording_pan_x, self.recording_pan_y)

    def _reset_recording_zoom(self) -> None:
        self.recording_zoom = 1.0
        self.recording_pan_x = 0.0
        self.recording_pan_y = 0.0
        self.recording_canvas.set_transform(self.recording_zoom, self.recording_pan_x, self.recording_pan_y)

    def _on_recording_zoom_delta(self, _source_name: str, delta: int) -> None:
        self._change_recording_zoom(1 if delta > 0 else -1)

    def _on_recording_pan_delta(self, _source_name: str, dx: float, dy: float) -> None:
        if self.recording_zoom <= 1.01:
            return

        width = max(1, self.recording_canvas.width())
        height = max(1, self.recording_canvas.height())

        self.recording_pan_x = _clamp(
            self.recording_pan_x - (dx / float(width)) * (2.0 / self.recording_zoom), -1.0, 1.0
        )
        self.recording_pan_y = _clamp(
            self.recording_pan_y - (dy / float(height)) * (2.0 / self.recording_zoom), -1.0, 1.0
        )
        self.recording_canvas.set_transform(self.recording_zoom, self.recording_pan_x, self.recording_pan_y)

    # ---------- events ----------
