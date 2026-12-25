from __future__ import annotations
from collections import deque
from dataclasses import dataclass, replace
from concurrent.futures import ThreadPoolExecutor
from itertools import count
import os
import threading
import time
from pathlib import Path
import cv2
import numpy as np
from monitor.common import (
    ClipFrame,
    PendingAnnotation,
    _safe_file_part,
    _to_relative_or_abs,
    SourceRuntime,
)
from monitor.video_writer import EventWriter
from monitor.recording_service import RemoteWriter
from monitor.events_common import (
    _EVENT_PREBUFFER_MAX_BYTES,
    _available_physical_memory_bytes,
    _event_prebuffer_budget,
    _sample_cursor,
)


@dataclass
class _Clip:
    writer: EventWriter | RemoteWriter
    size: tuple[int, int]
    fps: float
    frames: int = 0
    last_ts: float = 0.0
    remainder: float = 0.0
    failed: bool = False


class EventsRecordingMixin:
    _generations = count(1)

    def _event_prebuffer_source_limit(self) -> int:
        runtimes = getattr(self, "runtimes", None)
        source_count = len(runtimes) if isinstance(runtimes, dict) else 1
        now = time.monotonic()
        if now >= getattr(self, "_memory_deadline", 0):
            self._prebuffer_ram = _available_physical_memory_bytes()
            self._memory_deadline = now + 5.0
        total_budget = _event_prebuffer_budget(source_count, self._prebuffer_ram)
        return min(_EVENT_PREBUFFER_MAX_BYTES, max(1, total_budget // max(1, source_count)))

    def _event_needs_annotation(self, runtime: SourceRuntime) -> bool:
        if not self.events_enabled or not self.events_save_annotated:
            return False
        frame_ts = float(getattr(runtime, "frame_ts", 0.0) or time.perf_counter())
        if runtime.person_visible_since_ts > 0.0:
            sample_interval = 1.0 / max(1.0, float(self.events_clip_fps))
            if (
                runtime.event_clip_last_enqueue_ts <= 0.0
                or frame_ts - runtime.event_clip_last_enqueue_ts >= sample_interval
            ):
                return True
        keep_sec = max(0.0, float(self.events_prebuffer_seconds))
        if keep_sec <= 0.0:
            return False
        last_store_ts = float(runtime.event_prebuffer_last_store_ts or 0.0)
        input_frame = runtime.last_input
        if input_frame is None:
            return True
        frame_bytes = int(input_frame.nbytes)
        limit = self._event_prebuffer_source_limit()
        if frame_bytes <= 0 or frame_bytes > limit:
            return False
        max_frames = max(1, limit // frame_bytes)
        interval = max(1.0 / max(1.0, float(self.events_clip_fps)), keep_sec / max_frames)
        return last_store_ts <= 0.0 or frame_ts - last_store_ts >= interval

    @staticmethod
    def _event_frame_repeat_schedule(
        last_ts: float, frame_ts: float, fps: float, remainder: float
    ) -> tuple[int, float]:
        fps = max(1.0, float(fps))
        if last_ts <= 0.0 or frame_ts <= last_ts:
            return 1, 0.0
        elapsed = frame_ts - last_ts
        if elapsed > 1.5:
            return 1, 0.0
        accumulated = elapsed * fps + float(remainder or 0.0)
        repeats = max(1, min(int(round(accumulated)), int(fps * 1.5)))
        return repeats, accumulated - repeats

    def _start_event_writer_thread(self) -> None:
        if any(thread.is_alive() for thread in self._event_writer_threads):
            return
        with self._event_writer_cond:
            self._event_writer_stop = False
            self._event_writer_queue.clear()
            self._event_writer_latest_frames.clear()
            self._event_writer_prebuffer_frames.clear()
            self._event_writer_queued_keys.clear()
            self._event_writer_inflight_keys.clear()
        # Different clips can be encoded in parallel. Each writer is owned by
        # exactly one worker from dequeue through completion of the native call.
        from utils.onnx_engine import available_cpus

        self._sessions = {}
        self._closing_clips = deque()
        self._clip_closer = ThreadPoolExecutor(max_workers=2, thread_name_prefix="clip-close")
        self._writer_capacity = available_cpus()
        self._event_writer_threads = []
        self._writer_next_growth = 0.0
        self._writer_pressure_start = self._writer_pressure_last = 0.0
        self._add_event_writer()

    def _add_event_writer(self):
        thread = threading.Thread(
            target=self._event_writer_loop,
            name=f"event-clip-writer-{len(self._event_writer_threads)}",
            daemon=True,
        )
        thread.start()
        self._event_writer_threads.append(thread)

    def _event_writer_schedule_key_locked(self, key: tuple[str, int]) -> None:
        if key in self._event_writer_queued_keys or key in self._event_writer_inflight_keys:
            return
        self._event_writer_queue.append(key)
        self._event_writer_queued_keys.add(key)

    def _stop_event_writer_thread(self) -> None:
        self._publish_finished_clips(wait=True)
        self._clip_closer.shutdown(wait=True)
        with self._event_writer_cond:
            self._event_writer_stop = True
            self._event_writer_cond.notify_all()
        deadline = time.monotonic() + 1.5
        for worker in self._event_writer_threads:
            worker.join(timeout=max(0.0, deadline - time.monotonic()))
        if any(worker.is_alive() for worker in self._event_writer_threads):
            # Keep ownership of pending state while an in-flight codec call unwinds.
            return
        with self._event_writer_cond:
            self._event_writer_queue.clear()
            self._event_writer_latest_frames.clear()
            self._event_writer_prebuffer_frames.clear()
            self._event_writer_queued_keys.clear()
            self._event_writer_inflight_keys.clear()

    def _event_writer_loop(self) -> None:
        while True:
            with self._event_writer_cond:
                while not self._event_writer_stop and not self._event_writer_queue:
                    self._event_writer_cond.wait()
                if self._event_writer_stop and not self._event_writer_queue:
                    return
                source_name, generation = self._event_writer_queue.popleft()
                key = (source_name, generation)
                self._event_writer_queued_keys.discard(key)
                prebuffer = self._event_writer_prebuffer_frames.get(key)
                frame = None
                frame_ts = 0.0
                if prebuffer:
                    frame_ts, frame = prebuffer.popleft()
                    if not prebuffer:
                        self._event_writer_prebuffer_frames.pop(key, None)
                if frame is None:
                    latest = self._event_writer_latest_frames.pop(key, None)
                    if latest is not None:
                        frame_ts, frame = latest
                if frame is None:
                    continue
                self._event_writer_inflight_keys.add(key)

            clip = self._sessions.get(key)
            if clip is not None and not clip.failed:
                try:
                    writer = clip.writer
                    target_size = clip.size
                    if isinstance(frame, PendingAnnotation) and (
                        not isinstance(writer, RemoteWriter) or frame.shape[1::-1] != target_size
                    ):
                        frame = frame.render()
                    frame_to_write = frame
                    if frame.shape[1::-1] != target_size:
                        frame_to_write = cv2.resize(frame, target_size, interpolation=cv2.INTER_LINEAR)
                    last_ts = clip.last_ts
                    repeat_count, clip.remainder = (
                        self._event_frame_repeat_schedule(
                            last_ts,
                            frame_ts,
                            clip.fps,
                            clip.remainder,
                        )
                    )
                    first = writer.backend is None
                    writer.write(frame_to_write, repeat_count)
                    if first:
                        self._queue_async_notice(f"{source_name} | H.264 · {writer.backend}")
                    clip.frames += repeat_count
                    clip.last_ts = frame_ts
                except Exception as exc:
                    clip.failed = True
                    self._queue_async_notice(
                        f"[warn] Błąd zapisu klipu dla '{source_name}': {exc}"
                    )

            with self._event_writer_cond:
                # Waiting workers must not retain leases on capture ring slots.
                frame = frame_to_write = latest = None
                self._event_writer_inflight_keys.discard(key)
                if key in self._event_writer_latest_frames or key in self._event_writer_prebuffer_frames:
                    self._event_writer_schedule_key_locked(key)
                self._event_writer_cond.notify_all()

    def _enqueue_event_clip_frame(self, source_name: str, runtime: SourceRuntime, frame: ClipFrame) -> None:
        generation = int(runtime.event_clip_generation)
        key = (source_name, generation)
        with self._event_writer_cond:
            # Keep only the newest pending frame per clip so the writer never falls
            # behind by encoding stale history when the UI/inference outruns disk/codec.
            frame_ts = float(getattr(runtime, "frame_ts", 0.0) or time.perf_counter())
            replaced = (
                key in self._event_writer_latest_frames and key not in self._event_writer_prebuffer_frames
            )
            runtime.event_writer_overruns = runtime.event_writer_overruns + 1 if replaced else 0
            self._event_writer_latest_frames[key] = (frame_ts, frame)
            self._event_writer_schedule_key_locked(key)
            # Grow only when different clips compete for workers. A single
            # slow camera must never have two threads writing its file.
            if (
                (replaced or len(self._event_writer_queued_keys) >= 8 * len(self._event_writer_threads))
                and not self._event_writer_stop
                and time.monotonic() >= self._writer_next_growth
                and len(self._event_writer_threads)
                < min(
                    min(self._writer_capacity, len(self._recording_service.lanes))
                    if getattr(self, "_recording_service", None) else self._writer_capacity,
                    len(self._event_writer_inflight_keys) + len(self._event_writer_queued_keys),
                )
            ):
                self._add_event_writer()
                self._writer_next_growth = time.monotonic() + 0.25
            self._event_writer_cond.notify()
        if runtime.event_writer_overruns >= 3:
            runtime.event_writer_overruns = 0
            now = time.monotonic()
            if now - self._writer_pressure_last > 1.0:
                self._writer_pressure_start = now
            self._writer_pressure_last = now
            # Coalesce simultaneous alarms across cameras and tolerate the
            # initial burst of pre-event frames without slowing the live grid.
            if now - self._writer_pressure_start >= 2.0:
                self._register_event_writer_pressure()
                self._writer_pressure_start = now

    def _wait_for_event_clip_flush(
        self, source_name: str, generation: int, timeout_sec: float | None = 0.35
    ) -> None:
        key = (source_name, int(generation))
        deadline = (
            None if timeout_sec is None
            else time.perf_counter() + max(0.01, timeout_sec)
        )
        with self._event_writer_cond:
            # A different clip closer can consume the last notify() on this
            # shared condition. Wake a writer even if no more frames arrive.
            if key in self._event_writer_queued_keys:
                self._event_writer_cond.notify_all()
            while (
                key in self._event_writer_inflight_keys
                or key in self._event_writer_latest_frames
                or key in self._event_writer_prebuffer_frames
                or key in self._event_writer_queued_keys
            ):
                remaining = None if deadline is None else deadline - time.perf_counter()
                if remaining is not None and remaining <= 0.0:
                    break
                wait_time = 0.05 if remaining is None else min(0.05, remaining)
                self._event_writer_cond.wait(timeout=wait_time)
            if (
                key in self._event_writer_inflight_keys
                or key in self._event_writer_latest_frames
                or key in self._event_writer_prebuffer_frames
                or key in self._event_writer_queued_keys
            ):
                # Discard queued work, then wait for the active write before the
                # caller releases its writer. Never race VideoWriter.write/release.
                self._event_writer_latest_frames.pop(key, None)
                self._event_writer_prebuffer_frames.pop(key, None)
                self._event_writer_queue = deque(item for item in self._event_writer_queue if item != key)
                self._event_writer_queued_keys.discard(key)
                while key in self._event_writer_inflight_keys:
                    self._event_writer_cond.wait(timeout=0.1)

    def _trim_event_prebuffer_locked(self, runtime: SourceRuntime, now_ts: float) -> None:
        if not runtime.event_prebuffer_frames:
            runtime.event_prebuffer_bytes = 0
            return
        if not hasattr(runtime, "event_prebuffer_bytes"):
            runtime.event_prebuffer_bytes = sum(
                int(stored.nbytes) for _ts, stored in runtime.event_prebuffer_frames
            )
        keep_sec = max(0.0, float(self.events_prebuffer_seconds))
        if keep_sec <= 0.0:
            runtime.event_prebuffer_frames.clear()
            runtime.event_prebuffer_bytes = 0
            return
        cutoff_ts = now_ts - keep_sec
        limit = self._event_prebuffer_source_limit()
        while runtime.event_prebuffer_frames and (
            float(runtime.event_prebuffer_frames[0][0]) < cutoff_ts or runtime.event_prebuffer_bytes > limit
        ):
            _stored_ts, stored_frame = runtime.event_prebuffer_frames.popleft()
            runtime.event_prebuffer_bytes = max(0, runtime.event_prebuffer_bytes - int(stored_frame.nbytes))

    def _store_event_prebuffer_frame(
        self,
        runtime: SourceRuntime,
        raw_frame: np.ndarray,
        decorated_frame: ClipFrame | None,
    ) -> None:
        if not self.events_enabled:
            runtime.event_prebuffer_frames.clear()
            runtime.event_prebuffer_last_store_ts = 0.0
            runtime.event_prebuffer_bytes = 0
            return
        keep_sec = max(0.0, float(self.events_prebuffer_seconds))
        if keep_sec <= 0.0:
            runtime.event_prebuffer_frames.clear()
            runtime.event_prebuffer_last_store_ts = 0.0
            runtime.event_prebuffer_bytes = 0
            return

        now_ts = float(getattr(runtime, "frame_ts", 0.0) or time.perf_counter())
        frame_to_store = decorated_frame if self.events_save_annotated else raw_frame
        if frame_to_store is None:
            if runtime.event_prebuffer_frames:
                self._trim_event_prebuffer_locked(runtime, now_ts)
            return
        frame_bytes = int(frame_to_store.nbytes)
        source_limit = self._event_prebuffer_source_limit()
        if frame_bytes <= 0 or frame_bytes > source_limit:
            self._trim_event_prebuffer_locked(runtime, now_ts)
            return
        max_frames = max(1, source_limit // frame_bytes)
        adaptive_interval = keep_sec / max_frames
        sample_interval_sec = max(1.0 / max(1.0, float(self.events_clip_fps)), adaptive_interval)
        if (
            runtime.event_prebuffer_last_store_ts > 0.0
            and (now_ts - runtime.event_prebuffer_last_store_ts) < sample_interval_sec
        ):
            self._trim_event_prebuffer_locked(runtime, now_ts)
            return

        if not hasattr(runtime, "event_prebuffer_bytes"):
            runtime.event_prebuffer_bytes = sum(
                int(stored.nbytes) for _ts, stored in runtime.event_prebuffer_frames
            )
        # A long prebuffer must not pin the camera process's rolling frame slots.
        if isinstance(frame_to_store, np.ndarray) and not frame_to_store.flags.writeable:
            frame_to_store = frame_to_store.copy()
        elif isinstance(frame_to_store, PendingAnnotation) and not frame_to_store.frame.flags.writeable:
            frame_to_store = replace(frame_to_store, frame=frame_to_store.frame.copy())
        runtime.event_prebuffer_frames.append((now_ts, frame_to_store))
        runtime.event_prebuffer_bytes += frame_bytes
        runtime.event_prebuffer_last_store_ts = _sample_cursor(
            runtime.event_prebuffer_last_store_ts, now_ts, sample_interval_sec
        )
        self._trim_event_prebuffer_locked(runtime, now_ts)

    def _prime_event_prebuffer_for_clip(self, source_name: str, runtime: SourceRuntime) -> None:
        keep_sec = max(0.0, float(self.events_prebuffer_seconds))
        if not self.events_enabled or keep_sec <= 0.0 or not runtime.event_prebuffer_frames:
            return

        key = (source_name, int(runtime.event_clip_generation))
        with self._event_writer_cond:
            if key in self._event_writer_prebuffer_frames:
                return
            buffered_frames = deque(runtime.event_prebuffer_frames)
            if not buffered_frames:
                return
            self._event_writer_prebuffer_frames[key] = buffered_frames
            self._event_writer_schedule_key_locked(key)
            self._event_writer_cond.notify()

    def _clear_event_clip_state(
        self, runtime: SourceRuntime, *, delete_temp_file: bool, source_name: str | None = None
    ) -> Path | None:
        if source_name is not None and runtime.event_clip_writer is not None:
            self._wait_for_event_clip_flush(source_name, int(runtime.event_clip_generation))
            self._sessions.pop((source_name, runtime.event_clip_generation), None)
        if runtime.event_clip_writer is not None:
            try:
                runtime.event_clip_writer.release()
            except Exception as exc:
                delete_temp_file = True
                self._queue_async_notice(f"[warn] Nie udało się zamknąć klipu: {exc}")
        runtime.event_clip_writer = None

        temp_path = runtime.event_clip_temp_path
        runtime.event_clip_temp_path = None
        if delete_temp_file and temp_path is not None:
            try:
                if temp_path.exists():
                    temp_path.unlink()
            except Exception:  # noqa: BLE001
                pass

        runtime.event_clip_frame_size = None
        runtime.event_clip_last_enqueue_ts = 0.0
        runtime.event_writer_overruns = 0
        runtime.event_clip_started_wall_ts = 0.0
        return None if delete_temp_file else temp_path

    def _finish_clip(self, key, clip):
        # Wait off the GUI thread. Writes for a different generation use a
        # different session, even when a camera reconnects under the same name.
        # A timed drain could discard the final queued frames yet still publish
        # the file as valid. This runs on the clip closer, so let the writer
        # finish the generation before releasing and publishing it.
        self._wait_for_event_clip_flush(*key, timeout_sec=None)
        self._sessions.pop(key, None)
        try:
            clip.writer.release()
        except Exception as exc:
            self._queue_async_notice(f"[warn] H.264 {key[0]}: {exc}")
            return False
        return clip.frames > 0 and not clip.failed

    def _publish_finished_clips(self, wait=False):
        pending = getattr(self, "_closing_clips", None)
        while pending and (wait or pending[0][0].done()):
            future, metadata = pending.popleft()
            self._publish_clip(*metadata, valid=future.result())

    def _finalize_event_clip(self, source_name: str, runtime: SourceRuntime, now_ts: float) -> None:
        if runtime.event_clip_writer is None:
            return
        key = (source_name, runtime.event_clip_generation)
        clip = self._sessions[key]
        metadata = (
            source_name, runtime, now_ts, runtime.event_clip_started_wall_ts or time.time(),
            float(runtime.person_visible_duration_sec), int(runtime.event_max_person_count),
            int(runtime.event_max_intruder_count), runtime.event_clip_temp_path,
            runtime.mode, bool(runtime.alert), runtime.event_saved_in_streak,
        )
        runtime.event_clip_writer = runtime.event_clip_temp_path = None
        runtime.event_clip_frame_size = None
        runtime.event_clip_last_enqueue_ts = runtime.event_clip_started_wall_ts = 0.0
        runtime.event_writer_overruns = 0
        future = self._clip_closer.submit(self._finish_clip, key, clip)
        self._closing_clips.append((future, metadata))

    def _publish_clip(self, source_name, runtime, now_ts, wall_ts, visible_sec,
                      max_person_count, max_intruder_count, temp_path, mode, alert, saved, *, valid):
        cooldown_ok = (
            runtime.last_event_capture_ts <= 0.0
            or self.events_cooldown_seconds <= 0.0
            or (now_ts - runtime.last_event_capture_ts) >= self.events_cooldown_seconds
        )
        should_save = (
            self.events_enabled
            and valid
            and temp_path.exists()
            and visible_sec >= self.events_min_visible_seconds
            and cooldown_ok
            and (not self.events_once_per_streak or not saved)
        )

        if not should_save:
            try:
                if temp_path.exists():
                    temp_path.unlink()
            except Exception:  # noqa: BLE001
                pass
            return

        safe_source = _safe_file_part(source_name, fallback="source")
        timestamp_text = time.strftime("%Y%m%d_%H%M%S", time.localtime(wall_ts))
        millis = int((wall_ts - int(wall_ts)) * 1000.0)
        suffix = temp_path.suffix.lower() if temp_path.suffix else ".mp4"
        output_path = self.events_output_dir / f"{timestamp_text}_{millis:03d}_{safe_source}{suffix}"
        collision_index = 2
        while output_path.exists():
            output_path = (
                self.events_output_dir
                / f"{timestamp_text}_{millis:03d}_{safe_source}_{collision_index}{suffix}"
            )
            collision_index += 1

        moved = False
        try:
            temp_path.replace(output_path)
            moved = True
        except Exception:  # noqa: BLE001
            moved = False

        if not moved:
            self._queue_async_notice(
                f"[warn] Nie udalo sie zapisac klipu zdarzenia dla '{source_name}'; plik tymczasowy zachowano: {temp_path}"
            )
            return

        entry = {
            "timestamp": float(wall_ts),
            "source": source_name,
            "mode": mode,
            "persons": max_person_count,
            "intruders": max_intruder_count,
            "visible_sec": visible_sec,
            "alert": alert,
            "file": _to_relative_or_abs(output_path),
        }
        self.event_entries.append(entry)
        self._enforce_event_retention_limit()
        self._save_event_entries_index()

        runtime.last_event_capture_ts = now_ts

        # Avoid constructing hundreds of hidden cells while cameras are active.
        self._archive_dirty = True
        if hasattr(self, "events_tab_page") and self.events_tab_page.isVisible():
            self._events_filter_timer.start(120)
        self._log(
            f"Event saved: {source_name}, visible={visible_sec:.1f}s, "
            f"persons={max_person_count}, intruders={max_intruder_count}, file={output_path}"
        )

    def _ensure_event_clip_writer(self, source_name: str, runtime: SourceRuntime, frame: ClipFrame) -> bool:
        if runtime.event_clip_writer is not None and runtime.event_clip_temp_path is not None:
            return True

        self.events_output_dir.mkdir(parents=True, exist_ok=True)
        height, width = frame.shape[:2]
        frame_size = (int(width), int(height))
        clip_fps = max(1.0, float(self.events_clip_fps))

        wall_ts = (
            runtime.event_clip_started_wall_ts if runtime.event_clip_started_wall_ts > 0.0 else time.time()
        )
        runtime.event_clip_started_wall_ts = wall_ts
        safe_source = _safe_file_part(source_name, fallback="source")
        timestamp_text = time.strftime("%Y%m%d_%H%M%S", time.localtime(wall_ts))
        millis = int((wall_ts - int(wall_ts)) * 1000.0)
        generation = next(self._generations)
        temp_base = self.events_output_dir / (
            f".tmp_{timestamp_text}_{millis:03d}_{safe_source}_{os.getpid()}_{generation}"
        )

        temp_path = Path(str(temp_base) + ".mp4")
        service = getattr(self, "_recording_service", None)
        runtime.event_clip_writer = (
            RemoteWriter(service, temp_path, clip_fps, frame_size)
            if service is not None and service.process.is_alive() else EventWriter(temp_path, clip_fps, frame_size)
        )
        runtime.event_clip_temp_path = temp_path
        runtime.event_clip_frame_size = frame_size
        runtime.event_clip_last_enqueue_ts = 0.0
        runtime.event_writer_overruns = 0
        runtime.event_clip_generation = generation
        self._sessions[(source_name, generation)] = _Clip(runtime.event_clip_writer, frame_size, clip_fps)
        self._prime_event_prebuffer_for_clip(source_name, runtime)
        return True

    def _update_event_visibility_state(self, source_name: str, runtime: SourceRuntime, now_ts: float) -> None:
        visible_count = runtime.intruder_count if runtime.mode == "day" else runtime.person_count
        evidence_ts = float(getattr(runtime, "evidence_ts", 0.0) or runtime.last_infer_ts or 0.0)
        inference_age = (
            now_ts - float(runtime.last_infer_ts or 0.0) if runtime.last_infer_ts > 0 else float("inf")
        )
        expected_interval = 1.0 / max(1.0, float(runtime.infer_fps or 0.0))
        fresh_limit = max(0.75, min(2.0, expected_interval * 3.0))
        suspicious_present = (
            visible_count >= self.events_min_person_count
            and evidence_ts > 0.0
            and 0.0 <= inference_age <= fresh_limit
        )
        if suspicious_present:
            previous_evidence_ts = float(getattr(runtime, "event_last_visibility_infer_ts", 0.0) or 0.0)
            if runtime.person_visible_since_ts <= 0.0:
                runtime.person_visible_since_ts = evidence_ts
                runtime.person_visible_duration_sec = 0.0
                runtime.event_saved_in_streak = False
                runtime.event_clip_started_wall_ts = time.time()
                runtime.event_last_seen_ts = evidence_ts
                runtime.event_max_person_count = int(visible_count)
                runtime.event_max_intruder_count = int(runtime.intruder_count)
            elif evidence_ts > previous_evidence_ts:
                delta = evidence_ts - runtime.event_last_seen_ts
                if 0.0 < delta <= 1.5:
                    if previous_evidence_ts == runtime.event_last_seen_ts:
                        runtime.person_visible_duration_sec += delta
                else:
                    self._finalize_event_clip(source_name, runtime, now_ts)
                    runtime.person_visible_since_ts = evidence_ts
                    runtime.person_visible_duration_sec = 0.0
                    runtime.event_clip_started_wall_ts = time.time()
                    runtime.event_saved_in_streak = False
                    runtime.event_max_person_count = runtime.event_max_intruder_count = 0
                runtime.event_last_seen_ts = evidence_ts
                runtime.event_max_person_count = max(runtime.event_max_person_count, int(visible_count))
                runtime.event_max_intruder_count = max(
                    runtime.event_max_intruder_count, int(runtime.intruder_count)
                )
            runtime.event_last_visibility_infer_ts = max(previous_evidence_ts, evidence_ts)
            return

        if runtime.person_visible_since_ts > 0.0:
            # A negative observation ends the continuous evidence interval.
            # Linger keeps the clip open without counting the gap as visibility.
            runtime.event_last_visibility_infer_ts = max(runtime.event_last_visibility_infer_ts, evidence_ts)
            linger_ok = bool(self.events_linger_seconds > 0.0) and (
                now_ts - (runtime.event_last_seen_ts or now_ts) <= self.events_linger_seconds
            )
            if linger_ok:
                return
            self._finalize_event_clip(source_name, runtime, now_ts)
        else:
            self._clear_event_clip_state(runtime, delete_temp_file=True, source_name=source_name)

        runtime.person_visible_since_ts = 0.0
        runtime.person_visible_duration_sec = 0.0
        runtime.event_saved_in_streak = False
        runtime.event_last_seen_ts = 0.0
        runtime.event_max_person_count = 0
        runtime.event_max_intruder_count = 0

    def _maybe_capture_event_snapshot(
        self,
        source_name: str,
        runtime: SourceRuntime,
        raw_frame: np.ndarray,
        decorated_frame: ClipFrame | None,
    ) -> None:
        if not self.events_enabled:
            self._clear_event_clip_state(runtime, delete_temp_file=True, source_name=source_name)
            return
        if runtime.person_visible_since_ts <= 0.0:
            return

        clip_frame = decorated_frame if self.events_save_annotated else raw_frame
        if clip_frame is None:
            return

        now_ts = float(getattr(runtime, "frame_ts", 0.0) or time.perf_counter())
        clip_interval_sec = 1.0 / max(1.0, float(self.events_clip_fps))
        if (
            runtime.event_clip_last_enqueue_ts > 0.0
            and (now_ts - runtime.event_clip_last_enqueue_ts) < clip_interval_sec
        ):
            return

        try:
            if not self._ensure_event_clip_writer(source_name, runtime, clip_frame):
                return
        except OSError as exc:
            self.events_enabled = False
            self.events_enabled_checkbox.setChecked(False)
            self._log(f"[warn] Zapis klipów wyłączony: {exc}")
            return

        if runtime.event_clip_writer is None:
            return
        runtime.event_clip_last_enqueue_ts = _sample_cursor(
            runtime.event_clip_last_enqueue_ts, now_ts, clip_interval_sec
        )
        self._enqueue_event_clip_frame(source_name, runtime, clip_frame)
