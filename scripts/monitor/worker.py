from __future__ import annotations
import threading
import time
import queue
from dataclasses import replace
import cv2
import numpy as np
from monitor.capture import CaptureMixin
from utils.inference_utils import should_raise_alert
from monitor.common import PersonDetection, _clamp, InferenceFrame, SourceRuntime, AsyncInferenceResult
from monitor.tracking import IoUTracker


class WorkerMixin(CaptureMixin):
    def _queue_async_notice(self, message: str) -> None:
        with self._infer_lock:
            self._infer_notices.append(str(message))

    def _drain_async_notices(self) -> None:
        with self._infer_lock:
            if not self._infer_notices:
                return
            pending = list(self._infer_notices)
            self._infer_notices.clear()
        for message in pending:
            self._log(message)

    def _clear_async_state_for_source(self, source_name: str) -> None:
        with self._infer_lock:
            self._infer_pending_frames.discard(source_name)
            self._infer_results.pop(source_name, None)
            self.trackers.pop(source_name, None)
            runtime = self.runtimes.get(source_name)
            if runtime is not None:
                runtime.reset_analysis()

    def _enqueue_inference_frame(self, source_name: str, frame: np.ndarray, submit_ts: float) -> None:
        self._publish_inference_frames([self._prepare_camera_frame(
            source_name, self.runtimes[source_name], frame, submit_ts
        )])

    def _prepare_camera_frame(self, source_name, runtime, frame, submit_ts):
        mask = self._get_or_build_ignore_mask(source_name, runtime.source, frame)
        item = InferenceFrame(
            frame, mask, runtime.analysis_epoch, runtime.frame_ts or submit_ts, runtime.mode
        )
        return source_name, item, runtime

    def _publish_inference_frames(self, ready):
        # Publish one UI tick atomically. No timer, wait for a slow camera,
        # or lock held over capture, mask preparation or drawing.
        with self._infer_lock:
            for name, item, runtime in ready:
                self._infer_pending_frames.offer(name, item, runtime)
            if not self._infer_has_work_event.is_set():
                self._infer_has_work_event.set()

    def _next_frame(self) -> tuple[str, InferenceFrame, SourceRuntime] | None:
        batch = self._next_batch(single=True)
        return batch[0] if batch else None

    def _active_inference_model(self, mode):
        day_model = getattr(self, "day_seg_model", None)
        if mode == "day" and day_model is not None and getattr(self, "_uniform_detection_enabled", lambda: True)():
            return day_model
        return getattr(self, "model", None)

    def _next_batch(self, *, single=False, in_flight=None) -> list[tuple[str, InferenceFrame, SourceRuntime]]:
        """Prefer the least-served ready cameras, preserving order for ties."""
        with self._infer_lock:
            ready = self._infer_pending_frames
            if not ready:
                self._infer_has_work_event.clear()
                return []
            mode = ready.next_mode()
            model = self._active_inference_model(mode)
            cpu = getattr(model, "provider", None) == "CPUExecutionProvider"
            capacity = getattr(model, "cpu_workers" if cpu else "batch_size", 1)
            limit = 1 if single else max(1, int(capacity))
            # While a fixed-size graph is busy, leave a partial batch replaceable.
            # New camera frames and GPU completion both wake the worker. Never
            # wait for a missing camera once the GPU can accept another batch.
            if (in_flight is not None and not cpu and ready.ready_count(mode) < limit
                    and not in_flight.done()):
                self._infer_has_work_event.clear()
                if not in_flight.done() and not self._infer_stop_event.is_set():
                    return []
                self._infer_has_work_event.set()
            batch = ready.take(mode, limit, self.runtimes)
            if not ready:
                self._infer_has_work_event.clear()
            return batch

    def _start_inference_worker(self) -> None:
        if self._infer_thread is not None and self._infer_thread.is_alive():
            return

        with self._infer_lock:
            self._infer_stop_event.clear()
            self._infer_has_work_event.clear()
            self._infer_pending_frames.clear()
            self._infer_results.clear()
            self._infer_notices.clear()

        self._infer_thread = threading.Thread(
            target=self._inference_worker_loop,
            name="live-inference-worker",
            daemon=True,
        )
        self._infer_result_queue = queue.Queue(maxsize=1)
        self._infer_consumer_thread = threading.Thread(
            target=self._inference_result_loop,
            name="live-inference-consumer",
            daemon=True,
        )
        self._infer_consumer_thread.start()
        self._infer_thread.start()

    def _stop_inference_worker(self) -> None:
        self._infer_stop_event.set()
        self._infer_has_work_event.set()
        worker = self._infer_thread
        self._infer_thread = None
        if worker is not None and worker.is_alive():
            worker.join()
        consumer = getattr(self, "_infer_consumer_thread", None)
        self._infer_consumer_thread = None
        if consumer is not None and consumer.is_alive():
            consumer.join()
        for model in (getattr(self, "model", None), getattr(self, "day_seg_model", None)):
            if hasattr(model, "close_cpu_pool"):
                model.close_cpu_pool()

        with self._infer_lock:
            self._infer_pending_frames.clear()
            self._infer_results.clear()
            self._infer_notices.clear()
            self._infer_has_work_event.clear()

    def _stabilize_detection_boxes(
        self,
        runtime: SourceRuntime,
        boxes: list[PersonDetection],
        now_ts: float,
    ) -> list[PersonDetection]:
        # Historical boxes are drawing hints only. Never feed them back to alarm logic.
        hold = self._detection_box_hold_sec
        if hold <= 0:
            runtime.detection_box_memory.clear()
            return boxes
        ids = {box.track_id for box in boxes if box.track_id is not None}
        memory = [(box, now_ts) for box in boxes]
        visible = list(boxes)
        for old, seen in runtime.detection_box_memory:
            if now_ts - seen > hold or old.track_id in ids:
                continue
            if any(self._bbox_iou(old, box) >= 0.25 for box in boxes):
                continue
            visible.append(replace(old, held=True))
            memory.append((old, seen))
        runtime.detection_box_memory = memory
        return visible

    def _dispatch_batch(self, ready, frames):
        if self._infer_stop_event.is_set():
            return
        try:
            results = self._predict_batch_for_mode(frames, ready[0][1].mode)
            if len(results) != len(ready):
                raise ValueError(f"model returned {len(results)} results for {len(ready)} frames")
        except Exception as exc:
            # Retry a failed batch one camera at a time to isolate malformed inputs.
            results = [exc] * len(ready)
            if len(ready) > 1:
                for index, entry in enumerate(ready):
                    try:
                        results[index] = self._predict_batch_for_mode([entry[3]], entry[1].mode)[0]
                    except Exception as item_exc:
                        results[index] = item_exc
        if not self._infer_stop_event.is_set():
            self._infer_result_queue.put((ready, results))

    def _inference_worker_loop(self) -> None:
        # Prepare at most one batch ahead. A single GPU thread owns the stream.
        from concurrent.futures import ThreadPoolExecutor
        try:
            with ThreadPoolExecutor(1, thread_name_prefix="monitor-gpu") as gpu:
                previous = None
                slot = 0
                while not self._infer_stop_event.is_set():
                    self._infer_has_work_event.wait()
                    if self._infer_stop_event.is_set():
                        return
                    batch = self._next_batch(in_flight=previous)
                    if not batch:
                        continue
                    ready = []
                    for name, item, runtime in batch:
                        frame = item.image
                        if item.mask is not None:
                            frame = cv2.copyTo(frame, item.mask)
                        ready.append((name, item, runtime, frame))
                    frames = [entry[3] for entry in ready]
                    model = self._active_inference_model(ready[0][1].mode)
                    if len(frames) > 1 and hasattr(model, "stage"):
                        try:
                            frames = model.stage(frames, slot)
                        except (cv2.error, ValueError):
                            pass  # Dispatch will isolate the individual source.
                    if previous is not None:
                        previous.result()
                    if getattr(model, "provider", None) == "CPUExecutionProvider":
                        # CPU parallelism is inside predict. Fetch the newest frame
                        # only when that pool is free instead of buffering a stale batch.
                        previous = None
                        self._dispatch_batch(ready, frames)
                    elif len(frames) == 1 and previous is None:
                        self._dispatch_batch(ready, frames)
                    else:
                        previous = gpu.submit(self._dispatch_batch, ready, frames)
                        previous.add_done_callback(lambda _: self._infer_has_work_event.set())
                        slot ^= 1
        finally:
            self._infer_result_queue.put(None)

    def _inference_result_loop(self) -> None:
        while True:
            packet = self._infer_result_queue.get()
            if packet is None:
                return
            ready, results = packet
            for (name, item, runtime, frame), result in zip(ready, results):
                if self._infer_stop_event.is_set():
                    continue
                if runtime.analysis_epoch is not item.epoch:
                    with self._infer_lock:
                        self.trackers.pop(name, None)
                    continue
                try:
                    if isinstance(result, Exception):
                        raise result
                    boxes, people, intruders = self._extract_mode_detections(
                        name, runtime, result, frame, item.mode, item.captured
                    )
                    count = intruders if item.mode == "day" else people
                    payload = AsyncInferenceResult(
                        item.epoch, item.captured, time.perf_counter(), people, intruders,
                        item.mode, should_raise_alert(count, item.mode, self.security_cfg), boxes,
                    )
                except Exception as exc:
                    runtime.uniform_history = None
                    payload = AsyncInferenceResult(
                        item.epoch, item.captured, time.perf_counter(), 0, 0,
                        item.mode, False, [], str(exc) or type(exc).__name__,
                    )
                with self._infer_lock:
                    if self.runtimes.get(name) is runtime and runtime.analysis_epoch is item.epoch:
                        self._infer_results[name] = payload
                    else:
                        self.trackers.pop(name, None)

    def _apply_async_inference_updates(self, mode: str, max_age: float) -> None:
        self._drain_async_notices()
        with self._infer_lock:
            updates, self._infer_results = self._infer_results, {}
        now = time.perf_counter()
        for name, result in updates.items():
            runtime = self.runtimes.get(name)
            if runtime is None or result.epoch is not runtime.analysis_epoch or result.mode != mode:
                continue
            if result.error or now - result.captured > max_age:
                error = result.error or "AI timeout"
                if runtime.inference_error != error:
                    self._log(f"{name} | AI: {error}")
                self._clear_async_state_for_source(name)
                runtime.inference_error = error
                runtime.next_infer_ts = now + (1.0 if result.error else 0.0)
                continue
            times = runtime.result_times
            times.append(result.infer_ts)
            while len(times) > 2 and times[1] < result.infer_ts - 1.0:
                times.popleft()
            if len(times) >= 2:
                runtime.infer_fps = (len(times) - 1) / max(1e-6, times[-1] - times[0])
            if runtime.inference_error:
                self._log(f"{name} | AI OK")
            runtime.inference_error = ""
            runtime.last_infer_ts = result.infer_ts
            runtime.evidence_ts = result.captured
            runtime.person_count = result.person_count
            runtime.intruder_count = result.intruder_count
            runtime.alert = result.alert
            runtime.last_boxes = self._stabilize_detection_boxes(runtime, result.boxes, result.captured)

    def _register_event_writer_pressure(self) -> None:
        # The writer coalesces pending samples per clip. Slowing all cameras
        # here used to compound overload by starving detection and preview.
        self._writer_pressure_count += 1
        now = time.monotonic()
        if now - self._writer_warning_ts >= 5:
            self._writer_warning_ts = now
            self._log("[warn] Zapis nie nadąża. Klipy mogą zawierać powtórzone klatki.")

    def _effective_view_target_fps(self) -> float:
        return float(_clamp(float(self.view_target_fps), 1.0, 60.0))

    def _effective_model_target_fps(self) -> float:
        return float(self.model_target_fps) if self.model_target_fps > 0 else float("inf")

    def _compute_effective_view_fps_cap(self) -> float:
        configured_cap = self._effective_view_target_fps()
        if not bool(self.runtime_cfg.get("view_cap_to_source_fps", True)):
            return configured_cap
        enabled_sources = self._get_enabled_sources()
        if not enabled_sources:
            return configured_cap

        source_fps_values: list[float] = []
        # camera_fps=0 means automatic negotiation, not a 1 FPS preview.
        default_live_fps = float(self.runtime_cfg.get("camera_fps", 0)) or configured_cap

        for source in enabled_sources:
            source_name = str(source.get("name", "source"))
            runtime = self.runtimes.get(source_name)
            if runtime is None:
                continue
            if runtime.source_fps > 1e-3:
                source_fps_values.append(float(runtime.source_fps))
            else:
                source_fps_values.append(default_live_fps)

        if not source_fps_values:
            return configured_cap

        source_cap = max(1.0, min(float(max(source_fps_values)), 60.0))
        return min(configured_cap, source_cap)

    def _compute_live_timer_interval_ms(self) -> int:
        effective_cap = self._compute_effective_view_fps_cap()
        # Even one camera can drift across a Qt tick at exactly its period.
        # Poll between frames too; only fresh sequences trigger inference.
        if (getattr(self, "_capture_service", None) is not None
                and effective_cap < self._effective_view_target_fps()):
            effective_cap = min(60.0, effective_cap * 2)
        target_interval_ms = max(1, int(round(1000.0 / max(1.0, effective_cap))))
        return max(1, max(int(self.frame_interval_ms), target_interval_ms))

    def _maybe_adjust_live_timer_interval(self, now_ts: float) -> None:
        if not self.live_running:
            return
        if self._live_timer_last_adjust_ts > 0.0 and (now_ts - self._live_timer_last_adjust_ts) < 0.5:
            return

        desired_ms = self._compute_live_timer_interval_ms()
        self._live_timer_last_adjust_ts = now_ts
        if desired_ms == self._live_timer_interval_ms:
            return

        self._live_timer_interval_ms = desired_ms
        self.live_timer.setInterval(desired_ms)

    # ---------- live inference ----------
    def _reset_tracker_for_source(self, source_name: str, runtime: SourceRuntime | None = None) -> None:
        with self._infer_lock:
            self.trackers.pop(source_name, None)
        if not self.tracker_enabled:
            return
        tracker = IoUTracker(
            iou_threshold=float(_clamp(float(self.tracker_cfg.get("iou_threshold", 0.3)), 0.0, 1.0)),
            max_age=max(1, int(self.tracker_cfg.get("track_buffer", 8))),
        )
        with self._infer_lock:
            self.trackers[source_name] = tracker
