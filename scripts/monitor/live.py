from __future__ import annotations
import time
import os
from monitor.decoder_balance import DecoderBalance
from monitor.capture_service import CaptureService, HIGH, set_priority
import numpy as np
from monitor.common import (
    PendingAnnotation,
    SourceRuntime,
)
from utils.inference_utils import resolve_security_mode
from monitor.rendering import RenderingMixin
from monitor.camera_overview import CameraOverviewMixin


def advance_deadline(due: float, now: float, interval: float) -> float:
    """Keep fractional frame periods without accumulating a backlog after a stall."""
    return (now if due <= 0 or now - due >= interval else due) + interval


class LiveMixin(CameraOverviewMixin, RenderingMixin):
    def _tick_live(self) -> None:
        self._publish_finished_clips()
        self._refresh_provider_status()
        now_ts = time.perf_counter()
        self._maybe_adjust_live_timer_interval(now_ts)
        self._maybe_flush_debug_profile()

        mode = resolve_security_mode(self.security_cfg)
        effective_target = self._effective_model_target_fps()
        # Auto mode may request every fresh camera frame. A zero interval keeps
        # the existing bounded inference queue fed at source cadence.
        interval = 0.0 if np.isinf(effective_target) else 1.0 / max(1.0, effective_target)
        max_age = max(1.0, 2 * interval)
        self._apply_async_inference_updates(mode, max_age)
        enabled = self._get_enabled_sources()
        model = self._active_inference_model(mode)
        if model is not None:
            model._workload = len(enabled)
            self._sample_capture_pressure(model, now_ts)
        self._tick_quality(len(enabled), now_ts)
        # Submit all ready cameras before OpenCV releases the GIL to resize
        # the first preview. This lets the GPU see the whole tick's work
        # without waiting for another frame or introducing a batching timer.
        previews, submissions = [], []
        for source in enabled:
            name = str(source.get("name", "source"))
            runtime = self.runtimes.get(name)
            if runtime is not None:
                self._process_live_source(name, runtime, mode, interval, max_age, previews, submissions)
        if submissions:
            self._publish_inference_frames(submissions)
        for preview in previews:
            self._present_live_source(*preview)
        self._refresh_camera_overview(enabled, now_ts)

    def _sample_capture_pressure(self, model, now):
        if getattr(self, "_decoder_balance", None) is None:
            self._decoder_balance = DecoderBalance()
        switched = self._decoder_balance.sample(
            self.runtimes,
            now,
            model,
            automatic=getattr(self, "runtime_cfg", {}).get("video_decoder", "auto") == "auto",
        )
        if switched:
            self._log(f"Auto · Próba przeniesienia dekodowania na CPU dla {len(switched)} źródeł wideo.")

    def _invalidate_scene(self, name: str, runtime: SourceRuntime) -> None:
        self._finalize_event_clip(name, runtime, time.perf_counter())
        self._clear_async_state_for_source(name)
        runtime.person_visible_since_ts = runtime.person_visible_duration_sec = 0.0
        runtime.event_last_seen_ts = runtime.event_prebuffer_last_store_ts = 0.0
        runtime.event_prebuffer_frames.clear()
        runtime.event_prebuffer_bytes = 0
        runtime.event_saved_in_streak = False

    def _process_live_source(
        self, name: str, runtime: SourceRuntime, mode: str, interval: float, max_age: float,
        previews: list | None = None, submissions: list | None = None,
    ) -> None:
        previous_shape = runtime.last_input.shape if runtime.last_input is not None else None
        frame, fresh = self._read_frame(runtime)
        if frame is None:
            if runtime.no_frame_refresh_needed:
                self._invalidate_scene(name, runtime)
                runtime.status = "eof" if runtime.capture_eof else "no-frame"
                runtime.fps = runtime.last_tick_ts = 0.0
                self._refresh_tile(name)
                runtime.no_frame_refresh_needed = False
            return
        runtime.no_frame_refresh_needed = True
        now = time.perf_counter()
        if runtime.mode != mode or (previous_shape and frame.shape != previous_shape):
            self._invalidate_scene(name, runtime)
            runtime.mode = mode
        if runtime.evidence_ts and now - runtime.evidence_ts > max_age:
            self._clear_async_state_for_source(name)
            runtime.inference_error = "AI timeout"
        if fresh:
            if runtime.last_tick_ts:
                runtime.fps = 1.0 / max(1e-6, now - runtime.last_tick_ts)
            runtime.last_tick_ts = now
            if now + 1e-8 >= runtime.next_infer_ts:
                runtime.next_infer_ts = advance_deadline(runtime.next_infer_ts, now, interval)
                if submissions is None:
                    self._enqueue_inference_frame(name, frame, now)
                else:
                    submissions.append(self._prepare_camera_frame(name, runtime, frame, now))
        ai_changed = runtime.last_infer_ts != runtime.last_decorated_infer_ts
        if not fresh and not ai_changed:
            if runtime.last_output is not None or self.isMinimized():
                return
            tile = self.tiles.get(name)
            if tile is None or not tile.isVisible():
                return
        if previews is None:
            self._present_live_source(name, runtime, mode, frame, fresh, now)
        else:
            previews.append((name, runtime, mode, frame, fresh, now))

    def _present_live_source(self, name, runtime, mode, frame, fresh, now):
        was_alert = runtime.status == "alert"
        if runtime.last_infer_ts:
            runtime.status = "alert" if runtime.alert else "ok"
        elif runtime.inference_error:
            runtime.status = "AI timeout" if runtime.inference_error == "AI timeout" else "AI error"
        else:
            runtime.status = "AI ..."
        self._update_event_visibility_state(name, runtime, now)
        # A quick AI result may be the only update before a slow camera stalls.
        # Never mark an alarm transition as rendered without updating the tile.
        if (not fresh and was_alert == runtime.alert and runtime.last_output is not None
                and now - runtime.last_render_ts < 0.04):
            runtime.last_decorated_infer_ts = runtime.last_infer_ts
            return
        tile = self.tiles.get(name)
        fullscreen = self._is_fullscreen_visible()
        visible = (
            self.focused_source == name
            if fullscreen
            else (tile is not None and tile.isVisible() and not self.isMinimized())
        )
        annotate = fresh and self._event_needs_annotation(runtime)
        decorated = None
        tile_ratio = 0.0
        if visible and tile is not None and frame.shape[1] > 0 and frame.shape[0] > 0:
            tile_ratio = min(
                tile.canvas.width() / frame.shape[1],
                tile.canvas.height() / frame.shape[0],
                1.0,
            )
        large_view = visible and (
            fullscreen or self.zoom_levels.get(name, 1.0) > 1.01 or tile_ratio > 0.75
        )
        clip = None
        if annotate or large_view:
            # Snapshot metadata before handing this frame to another thread.
            options = dict(
                source_name=name,
                mode=mode,
                person_count=runtime.person_count,
                intruder_count=runtime.intruder_count,
                alert=runtime.alert,
                boxes=list(runtime.last_boxes or ()),
                pending="" if runtime.last_infer_ts else runtime.status,
            )
            if large_view:
                decorated = clip = self._decorate_live_frame(frame, **options)
            else:
                clip = PendingAnnotation.capture(frame, self._decorate_live_frame, **options)
        if fresh and self.events_enabled:
            self._maybe_capture_event_snapshot(name, runtime, frame, clip)
            self._store_event_prebuffer_frame(runtime, frame, clip)
        runtime.last_decorated_capture_seq = runtime.capture_last_consumed_seq
        runtime.last_decorated_infer_ts = runtime.last_infer_ts
        if visible:
            if fullscreen or self.zoom_levels.get(name, 1.0) > 1.01:
                runtime.last_output = decorated
            else:
                runtime.last_output = self._grid_preview(frame, tile.canvas, runtime, name, decorated)
            self._refresh_tile(name)
        else:
            runtime.last_output = None

    def _toggle_monitor(self) -> None:
        if self.live_running:
            self.stop_live()
        else:
            self.start_live()

    def _sync_monitor_controls(self) -> None:
        enabled = self._get_enabled_sources()
        count = len(enabled)
        self._refresh_camera_overview(enabled, time.perf_counter(), force=True)
        missing_mask = self._uniform_detection_enabled() and self.day_seg_model is None
        signature = (
            count,
            self.live_running,
            missing_mask,
            tuple(self._provider_state),
            self._provider_label,
            self.current_model_path,
        )
        if getattr(self, "_monitor_ui_state", None) == signature:
            return
        self._monitor_ui_state = signature
        if not self.live_running or not count:
            self.monitor_jump.setProperty("attention", "")
            self.monitor_jump.setText("Brak kamer" if self.live_running else "○  Zatrzymany")
        self.monitor_jump.setProperty("running", self.live_running)
        self.monitor_jump.style().unpolish(self.monitor_jump)
        self.monitor_jump.style().polish(self.monitor_jump)
        self.monitor_button.setEnabled(bool(count) or self.live_running)
        self.monitor_button.setIcon(self.monitor_icons[int(self.live_running)])
        self.monitor_button.setText("Zatrzymaj" if self.live_running else "Uruchom")
        self.monitor_button.setObjectName("monitorStop" if self.live_running else "monitorStart")
        self.monitor_button.style().unpolish(self.monitor_button)
        self.monitor_button.style().polish(self.monitor_button)
        status = f"● Aktywny ({count})" if self.live_running else "○ Zatrzymany"
        providers = {p for p in self._provider_state if p}
        backend = (
            "GPU + CPU" if len(providers) > 1 else ("GPU" if "DmlExecutionProvider" in providers else "CPU")
        )
        model_name = self.current_model_path.stem.upper() if self.current_model_path else "BRAK MODELU"
        details = "Brak segmentacji stroju" if missing_mask else f"{backend}  ·  {model_name}"
        self.monitor_status.setText(f"{status}  ·  {details}")
        self.monitor_status.setToolTip(f"{status}\n{self._provider_label}\nModel: {model_name}")
        color = "#f4c078" if missing_mask else ("#67d8ac" if self.live_running else "#a4b5cb")
        self.monitor_status.setStyleSheet(f"color: {color};")
        self.monitor_controls.updateGeometry()

    def start_live(self) -> None:
        if self.live_running:
            return

        self._rebuild_predict_kwargs()
        self._capture_service = None
        self._previous_priority = None
        if os.name == "nt" and self.runtime_cfg.get("isolated_capture", True):
            try:
                self._capture_service = CaptureService()
            except OSError as exc:
                self._log(f"Nie udało się uruchomić procesu kamer ({exc}). Odbiór lokalny.")
            else:
                try:
                    self._previous_priority = set_priority(HIGH)
                    self._log(f"Wysoki priorytet interfejsu · Proces kamer {self._capture_service.pid}")
                except OSError as exc:
                    self._log(f"Nie udało się podnieść priorytetu okna ({exc}).")
        self._recording_service = None
        if os.name == "nt" and self.events_enabled and len(self._get_enabled_sources()) >= 8:
            from monitor.recording_service import RecordingService
            try:
                self._recording_service = RecordingService(self, min(self._writer_capacity, 6))
                while len(self._event_writer_threads) < min(len(self._recording_service.lanes),
                                                           (len(self._get_enabled_sources()) + 7) // 8):
                    self._add_event_writer()
            except OSError as exc:
                self._log(f"Zapis lokalny, proces nagrywania niedostępny ({exc}).")
        self._start_inference_worker()
        self._live_timer_interval_ms = self._compute_live_timer_interval_ms()
        self._live_timer_last_adjust_ts = time.perf_counter()
        self.live_timer.start(self._live_timer_interval_ms)
        self.live_running = True
        self._sync_monitor_controls()
        self._log(
            "Uruchomiono monitoring "
            f"(view_target_fps={self.view_target_fps:.1f}, timer={self._live_timer_interval_ms}ms)."
        )

    def stop_live(self) -> None:
        if not self.live_running:
            return

        self.live_timer.stop()
        if self._previous_priority is not None:
            try:
                set_priority(self._previous_priority)
            except OSError as exc:
                self._log(f"Nie udało się przywrócić priorytetu ({exc}).")
        if self._capture_service is not None:
            self._capture_service.stop()
            self._capture_service = None
        self._quality_cancel.set()
        self._quality_key = None
        self._quality_step = None
        self._quality_pressure = False
        self._quality_pressure_since = self._quality_recovery_since = 0.0
        self._decoder_balance = None
        self._stop_inference_worker()
        self.live_running = False
        self._sync_monitor_controls()
        self._live_timer_last_adjust_ts = 0.0
        stop_ts = time.perf_counter()
        for source_name, runtime in self.runtimes.items():
            self._finalize_event_clip(source_name, runtime, stop_ts)
            runtime.release()
            runtime.status = "stop"
            runtime.last_output = None
            runtime.alert = False
            runtime.person_count = runtime.intruder_count = 0
            self._refresh_tile(source_name)
        with self._infer_lock:
            self.trackers.clear()

        self._publish_finished_clips(wait=True)
        if getattr(self, "_recording_service", None) is not None:
            self._recording_service.stop()
            self._recording_service = None
        self._log("Zatrzymano monitoring.")

    # ---------- recordings ----------
    def _noop_click(self, _source_name: str) -> None:
        return
