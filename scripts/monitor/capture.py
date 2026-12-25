"""Capture opening, reader lifecycle, and latest-frame handoff for monitor workers."""

from __future__ import annotations

import threading
import time
from concurrent.futures import Future

import cv2
import numpy as np

from utils.inference_utils import open_capture
from monitor.capture_service import RemoteCapture
from monitor.common import _ema, SourceRuntime


class CaptureMixin:
    def _start_capture_reader(self, source_name: str, runtime: SourceRuntime) -> None:
        capture = runtime.capture
        if capture is None:
            return
        thread = runtime.capture_reader_thread
        if thread is not None and thread.is_alive():
            # Do not replace capture resources while a detached reader is still in read().
            return
        stop_event = threading.Event()
        runtime.capture_reader_stop_event = stop_event
        runtime.capture_latest_frame = None
        runtime.capture_latest_seq = 0
        runtime.capture_last_consumed_seq = 0
        runtime.capture_reader_thread = threading.Thread(
            target=self._capture_reader_loop,
            args=(source_name, stop_event),
            name=f"capture-reader-{source_name}",
            daemon=True,
        )
        runtime.capture_reader_thread.start()

    def _drop_capture_frame(self, runtime: SourceRuntime) -> None:
        with self._capture_lock:
            runtime.capture_latest_frame = None
            runtime.capture_latest_seq += 1

    def _capture_reader_loop(self, source_name: str, stop_event: threading.Event) -> None:
        next_due_ts = time.perf_counter()
        rewound = False
        last_error_log_ts = 0.0
        source_type = None
        while not stop_event.is_set():
            runtime = self.runtimes.get(source_name)
            if runtime is None:
                return
            capture = runtime.capture
            if capture is None:
                return
            try:
                if runtime.capture_reader_stop_event is not stop_event:
                    return
                if source_type is None:
                    source_type = str(runtime.source.get("type", "video")).lower()
                if source_type == "video" and runtime.playback_interval_sec > 1e-6:
                    now = time.perf_counter()
                    if now < next_due_ts:
                        stop_event.wait(next_due_ts - now)
                        continue
                    interval = runtime.playback_interval_sec
                    frames_to_advance = min(
                        max(1, 1 + int(max(0.0, now - next_due_ts) / interval)),
                        max(1, int(max(1.0, runtime.source_fps) * 2.0)),
                    )
                    for _ in range(frames_to_advance - 1):
                        if not capture.grab():
                            break
                    next_due_ts = max(now, next_due_ts + frames_to_advance * interval)

                ok, frame = capture.read()
                if (
                    stop_event.is_set()
                    or runtime.capture_reader_stop_event is not stop_event
                    or runtime.capture is not capture
                ):
                    return
                if not ok or frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
                    if source_type == "video" and self.loop_videos and not rewound:
                        try:
                            seek_ok = capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            if seek_ok and capture.isOpened():
                                rewound = True
                                next_due_ts = time.perf_counter()
                                stop_event.wait(0.01)
                                continue
                        except Exception:  # noqa: BLE001
                            pass
                    self._drop_capture_frame(runtime)
                    if source_type == "video":
                        runtime.status = "eof"
                        runtime.capture_eof = True
                        return
                    try:
                        capture.release()
                    except Exception:  # noqa: BLE001
                        pass
                    with self._capture_lock:
                        if runtime.capture is capture:
                            runtime.capture = None
                    runtime.capture_retry_after_ts = time.perf_counter() + max(
                        1.0, float(getattr(runtime, "capture_retry_delay", 1.0))
                    )
                    runtime.capture_retry_delay = min(
                        30.0, max(1.0, float(getattr(runtime, "capture_retry_delay", 1.0))) * 2.0
                    )
                    return

                now_ts = time.perf_counter()
                rewound = False
                if source_type != "video" and runtime.last_capture_frame_ts > 0.0:
                    measured = 1.0 / max(1e-6, now_ts - runtime.last_capture_frame_ts)
                    runtime.source_fps = (
                        measured if runtime.source_fps <= 0.0 else _ema(runtime.source_fps, measured, 0.35)
                    )
                with self._capture_lock:
                    if runtime.capture is not capture or runtime.capture_reader_stop_event is not stop_event:
                        return
                    runtime.last_capture_frame_ts = now_ts
                    runtime.capture_retry_delay = 1.0
                    runtime.capture_latest_frame = frame
                    runtime.capture_latest_seq += 1
            except cv2.error as exc:
                if stop_event.is_set():
                    return
                now = time.perf_counter()
                if now - last_error_log_ts >= 2.0:
                    self._queue_async_notice(f"[warn] capture-reader '{source_name}' OpenCV error: {exc}")
                    last_error_log_ts = now
                self._drop_capture_frame(runtime)
                try:
                    capture.release()
                except Exception:  # noqa: BLE001
                    pass
                with self._capture_lock:
                    if runtime.capture is capture:
                        runtime.capture = None
                runtime.capture_retry_after_ts = time.perf_counter() + max(
                    1.0, float(getattr(runtime, "capture_retry_delay", 1.0))
                )
                return
            except Exception as exc:  # noqa: BLE001
                if stop_event.is_set():
                    return
                now = time.perf_counter()
                if now - last_error_log_ts >= 2.0:
                    self._queue_async_notice(f"[warn] capture-reader '{source_name}' error: {exc}")
                    last_error_log_ts = now
                self._drop_capture_frame(runtime)
                runtime.capture_retry_after_ts = now + 1.0
                return

    def _ensure_capture(self, runtime: SourceRuntime) -> bool:
        source_name = str(runtime.source.get("name", "source"))
        source_type = str(runtime.source.get("type", "video")).lower()
        thread = getattr(runtime, "capture_reader_thread", None)
        if runtime.capture is not None:
            if bool(getattr(runtime, "capture_eof", False)):
                return False
            if thread is None or thread.is_alive():
                return True
            runtime.capture = None

        future = getattr(runtime, "capture_open_future", None)
        if future is not None:
            if not future.done():
                return False
            runtime.capture_open_future = None
            if future.cancelled():
                return False
            try:
                capture = future.result()
                ok = capture is not None and capture.isOpened()
            except Exception as exc:  # noqa: BLE001
                capture = None
                ok = False
                self._queue_async_notice(f"[warn] Capture open failed for '{source_name}': {exc}")
            if not ok:
                self._queue_async_notice(f"[warn] Brak obrazu: {source_name}. Ponawiam połączenie.")
                if isinstance(capture, RemoteCapture):
                    self._note_stream_failure(runtime, capture)
                if capture is not None:
                    capture.release()
                runtime.capture_retry_after_ts = time.perf_counter() + min(
                    30.0, max(1.0, float(getattr(runtime, "capture_retry_delay", 1.0)))
                )
                runtime.capture_retry_delay = min(
                    30.0, max(1.0, float(getattr(runtime, "capture_retry_delay", 1.0))) * 2.0
                )
                runtime.status = "failed"
                return False
            runtime.capture = capture
        else:
            if time.perf_counter() < float(getattr(runtime, "capture_retry_after_ts", 0.0)):
                return False
            self._finalize_event_clip(source_name, runtime, time.perf_counter())
            capture_source = dict(runtime.source)
            capture_source.setdefault("video_decoder", self.runtime_cfg.get("video_decoder", "auto"))
            if source_type == "stream" and capture_source["video_decoder"] == "auto":
                balance = getattr(self, "_decoder_balance", None)
                if getattr(runtime, "decoder_cpu_until", 0) > time.perf_counter() or (
                    balance is not None and balance.prefer_cpu_on_open()
                ):
                    capture_source["video_decoder"] = "cpu"
            if source_type == "stream" and "decoder_threads" not in capture_source:
                capture_source["decoder_threads"] = 1
            if (
                source_type == "camera"
                and not capture_source.get("backend")
                and not capture_source.get("camera_backend")
            ):
                capture_source["backend"] = self.camera_backend
            service = getattr(self, "_capture_service", None)
            if service is not None:
                if service.closed:
                    service.stop()
                    try:
                        self._capture_service = service = type(service)()
                    except OSError as exc:
                        runtime.capture_retry_after_ts = time.perf_counter() + 5.0
                        self._queue_async_notice(f"[warn] Błąd procesu kamer ({exc}). Ponawiam za 5 s.")
                        return False
                    self._queue_async_notice("[warn] Ponownie uruchomiono proces kamer.")
                runtime.capture_open_future = service.open(
                    capture_source, self.runtime_cfg, self.loop_videos, runtime.camera_settings_rejected
                )
                return False
            future = Future()
            runtime.capture_open_future = future

            def open_capture_task() -> None:
                try:
                    handle = open_capture(capture_source)
                    if future.cancelled():
                        if handle is not None:
                            handle.release()
                        return
                    future.set_result(handle)
                except BaseException as exc:
                    if not future.cancelled():
                        future.set_exception(exc)

            threading.Thread(
                target=open_capture_task, name=f"capture-open-{source_name}", daemon=True
            ).start()
            return False

        runtime.capture_retry_after_ts = 0.0
        runtime.capture_eof = False
        runtime.source_fps = 0.0
        runtime.last_capture_frame_ts = 0.0
        runtime.frame_ts = 0.0
        runtime.playback_interval_sec = 0.0
        runtime.last_frame_due_ts = runtime.last_tick_ts = runtime.last_infer_ts = 0.0
        runtime.fps = runtime.infer_fps = runtime.ui_fps = 0.0
        runtime.smoothed_source_fps = runtime.smoothed_view_fps = runtime.smoothed_infer_fps = 0.0
        runtime.display_source_fps = runtime.display_view_fps = runtime.display_infer_fps = 0.0
        runtime.last_meta_fps_update_ts = runtime.last_render_ts = 0.0
        runtime.person_count = runtime.intruder_count = 0
        runtime.last_boxes = None
        runtime.detection_box_memory.clear()
        runtime.last_decorated_capture_seq = 0
        runtime.last_decorated_infer_ts = 0.0
        runtime.no_frame_refresh_needed = True
        runtime.event_prebuffer_frames.clear()
        runtime.event_prebuffer_bytes = 0
        runtime.event_prebuffer_last_store_ts = 0.0
        runtime.person_visible_since_ts = runtime.person_visible_duration_sec = 0.0
        runtime.last_event_capture_ts = 0.0
        runtime.event_saved_in_streak = False
        runtime.event_last_seen_ts = 0.0
        runtime.event_max_person_count = runtime.event_max_intruder_count = 0
        self._clear_async_state_for_source(source_name)
        with self._infer_lock:
            self.trackers.pop(source_name, None)
        with self._capture_lock:
            runtime.capture_latest_frame = None
            runtime.capture_latest_seq = runtime.capture_last_consumed_seq = 0
        if source_type == "video":
            raw_fps = float(runtime.capture.get(cv2.CAP_PROP_FPS))
            fallback_fps = max(1.0, float(self.runtime_cfg.get("video_fps_fallback", 25.0)))
            runtime.source_fps = raw_fps if raw_fps > 1e-3 else fallback_fps
            runtime.playback_interval_sec = 1.0 / max(1.0, runtime.source_fps)
        if isinstance(runtime.capture, RemoteCapture):
            runtime.source_fps = runtime.capture.fps
            if source_type != "camera":
                decoder = {2: "GPU D3D11", 5: "GPU CUDA"}.get(runtime.capture.acceleration, "CPU")
                self._queue_async_notice(f"{source_name} · Dekodowanie obrazu · {decoder}")
        elif source_type in {"camera", "stream", "video"}:
            buffer_size = int(self.runtime_cfg.get("capture_buffer_size", 1))
            if buffer_size > 0:
                try:
                    runtime.capture.set(cv2.CAP_PROP_BUFFERSIZE, buffer_size)
                except Exception:  # noqa: BLE001
                    pass
            if source_type == "camera":
                for key, prop in (
                    ("camera_width", cv2.CAP_PROP_FRAME_WIDTH),
                    ("camera_height", cv2.CAP_PROP_FRAME_HEIGHT),
                    ("camera_fps", cv2.CAP_PROP_FPS),
                ):
                    value = float(self.runtime_cfg.get(key, 0))
                    if value > 0 and not runtime.camera_settings_rejected:
                        try:
                            runtime.capture.set(prop, value)
                        except Exception:  # noqa: BLE001
                            pass
                try:
                    actual = float(runtime.capture.get(cv2.CAP_PROP_FPS))
                except Exception:  # noqa: BLE001
                    actual = 0.0
                runtime.source_fps = (
                    actual if actual > 1e-3 else max(1.0, float(self.runtime_cfg.get("camera_fps", 30)))
                )
            self._start_capture_reader(source_name, runtime)
        self._reset_tracker_for_source(source_name, runtime)
        runtime.status = "open"
        return True

    def _note_stream_failure(self, runtime, remote):
        # Only repeated short hardware sessions trigger a software retry.
        # Never disconnect a healthy software stream just to re-probe the GPU.
        if runtime.source["type"] != "stream" or not remote.acceleration or remote.service.closed:
            return
        if remote.sequence >= 30:
            runtime.decoder_failures = 0
            return
        runtime.decoder_failures += 1
        if runtime.decoder_failures >= 2:
            runtime.decoder_failures = 0
            runtime.decoder_cpu_until = time.perf_counter() + 120
            self._queue_async_notice(f"[warn] {runtime.source.get('name', '')} · Ponawiam na dekoderze CPU.")

    def _read_frame(self, runtime: SourceRuntime) -> tuple[np.ndarray | None, bool]:
        started = time.perf_counter()
        if not self._ensure_capture(runtime):
            runtime.last_input = None
            self._profile_add("capture", time.perf_counter() - started)
            return None, False
        remote = runtime.capture
        if isinstance(remote, RemoteCapture):
            latest = remote.latest
            if latest is not None and latest[0] != runtime.capture_latest_seq:
                seq, timestamp, frame = latest
                if runtime.last_capture_frame_ts and runtime.source["type"] != "video":
                    measured = (seq - runtime.capture_latest_seq) / max(
                        1e-6, timestamp - runtime.last_capture_frame_ts
                    )
                    runtime.source_fps = _ema(runtime.source_fps, measured, 0.35)
                runtime.capture_latest_seq = seq
                runtime.capture_latest_frame = frame
                runtime.last_capture_frame_ts = timestamp
                runtime.capture_retry_delay = 1.0
            elif remote.ended:
                self._note_stream_failure(runtime, remote)
                self._drop_capture_frame(runtime)
                if runtime.source["type"] == "video" and not remote.service.closed:
                    runtime.capture_eof = True
                else:
                    runtime.capture = None
                    runtime.capture_retry_after_ts = time.perf_counter() + runtime.capture_retry_delay
                    runtime.capture_retry_delay = min(30.0, runtime.capture_retry_delay * 2)
                remote.release()
        with self._capture_lock:
            frame = runtime.capture_latest_frame
            seq = int(runtime.capture_latest_seq)
            consumed = int(runtime.capture_last_consumed_seq)
            if frame is not None and seq != consumed:
                runtime.capture_last_consumed_seq = seq
                runtime.frame_ts = float(runtime.last_capture_frame_ts)
            frame_ts = float(runtime.last_capture_frame_ts)
        if frame is not None:
            if frame_ts <= 0.0 or time.perf_counter() - frame_ts > max(
                3.0, runtime.playback_interval_sec * 3
            ):
                runtime.last_input = None
                with self._capture_lock:
                    if runtime.capture_latest_seq == seq:
                        runtime.capture_latest_frame = None
                self._profile_add("capture", time.perf_counter() - started)
                return None, False
            fresh = seq != consumed
            runtime.last_input = frame
            self._profile_add("capture", time.perf_counter() - started)
            return frame, fresh
        runtime.last_input = None
        self._profile_add("capture", time.perf_counter() - started)
        return None, False
