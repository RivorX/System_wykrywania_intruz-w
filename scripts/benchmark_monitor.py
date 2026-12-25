"""Reproducible, isolated multi-stream stress test of the actual Qt monitor."""

import argparse
import json
import os
import sys
from pathlib import Path
import tempfile
import time
from collections import Counter

import av

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import cv2
import numpy as np
from inference_app import InferenceWindow, QApplication
from PyQt6.QtCore import QTimer, Qt
from monitor.capture_service import priority_class
from utils.onnx_engine import available_cpus
from utils.config_utils import resolve_path
from monitor.video_writer import encoder_stats


_slot_errors = []


def _remember_error(kind, value, tb):
    if not _slot_errors:
        _slot_errors.append(value.with_traceback(tb))


def _pump(app):
    app.processEvents()
    if _slot_errors:
        raise _slot_errors.pop()


def percentile(values):
    return np.percentile(values, [50, 95, 99]).round(2).tolist() if values else None


def worker_cpu_seconds(window):
    service = getattr(window, "_capture_service", None)
    method = getattr(service, "cpu_seconds", None)
    try:
        return float(method()) if callable(method) else 0.0
    except (OSError, RuntimeError, TypeError, ValueError):
        return 0.0


def _batch_models(window):
    """Return unique configured models, including ones selected during a run."""
    models = []
    for model in (getattr(window, "model", None), getattr(window, "day_seg_model", None)):
        if model is not None and all(model is not existing for existing in models):
            models.append(model)
    return models


class _BatchWindow:
    """Accumulate successful engine counter deltas only within one timed window."""

    def __init__(self):
        self._last = {}
        self.calls = 0
        self.images = 0
        self.capacity = 0
        self.actual_capacity = 0
        self.trt_calls = Counter()

    def sample(self, window):
        for model in _batch_models(window):
            key = id(model)
            current_calls = max(0, int(getattr(model, "batch_calls", 0)))
            current_images = max(0, int(getattr(model, "batch_frames", 0)))
            current_plans = {int(size): max(0, int(count))
                             for size, count in (getattr(model, "plan_calls", {}) or {}).items()}
            has_actual_slots = hasattr(model, "batch_slots")
            current_slots = max(0, int(getattr(model, "batch_slots", 0))) if has_actual_slots else None
            previous = self._last.get(key)
            if previous is None:
                previous = (current_calls, current_images, current_plans, current_slots)
            old_calls, old_images, old_plans, old_slots = previous
            # Counter decreases mean the engine was reconfigured/reset in-window.
            reset = (current_calls < old_calls or current_images < old_images
                     or any(current_plans.get(size, 0) < count for size, count in old_plans.items()))
            call_delta = current_calls if reset else current_calls - old_calls
            image_delta = current_images if reset else current_images - old_images
            plan_deltas = {
                size: (count if reset else count - old_plans.get(size, 0))
                for size, count in current_plans.items()
            }
            trt_slots = sum(size * count for size, count in plan_deltas.items())
            self.calls += call_delta
            self.images += image_delta
            nominal_size = max(1, int(getattr(model, "batch_size", 1)))
            self.capacity += call_delta * nominal_size
            if has_actual_slots:
                slots_delta = (current_slots if old_slots is None or current_slots < old_slots
                               else current_slots - old_slots)
            else:
                # Older engine snapshots lack batch_slots: infer exact TensorRT
                # capacities from plan size and nominal capacity for other batches.
                slots_delta = trt_slots + max(0, call_delta - sum(plan_deltas.values())) * nominal_size
            self.actual_capacity += slots_delta
            if reset:
                for size, count in current_plans.items():
                    self.trt_calls[size] += count
            else:
                for size, count in current_plans.items():
                    self.trt_calls[size] += count - old_plans.get(size, 0)
            self._last[key] = (current_calls, current_images, current_plans, current_slots)

    def report(self):
        return {
            "successful_batch_calls": self.calls,
            "processed_images": self.images,
            "configured_slot_capacity": self.capacity,
            "actual_slot_capacity": self.actual_capacity,
            "filled_slots": self.images,
            "utilization_pct": round(100.0 * self.images / self.actual_capacity, 2) if self.actual_capacity else None,
            "trt_calls_by_size": dict(sorted(self.trt_calls.items())),
            "trt_slot_capacity": sum(size * count for size, count in self.trt_calls.items()),
        }


def _camera_fairness(counts):
    values = [max(0, int(value)) for value in counts.values()]
    total = sum(values)
    squares = sum(value * value for value in values)
    return {
        "samples_per_source": dict(counts),
        "min_mean_max": ([min(values), round(total / len(values), 2), max(values)] if values else None),
        "jain_index": round((total * total) / (len(values) * squares), 4) if values and squares else None,
    }


def wait_until_ready(app, window, timeout_seconds):
    start = time.monotonic()
    while time.monotonic() - start < timeout_seconds:
        _pump(app)
        if window.runtimes and all(rt.capture_latest_frame is not None for rt in window.runtimes.values()):
            return True, time.monotonic() - start
        time.sleep(0.005)
    return False, time.monotonic() - start


def inspect_recorded_clips(entries):
    """Decode each saved clip once, verifying both endpoints and counting frames."""
    codec_counts = Counter()
    durations = []
    frame_counts = []
    endpoint_ok = 0
    verified = 0
    for entry in entries:
        path = resolve_path(str(entry["file"]))
        with av.open(str(path), mode="r") as container:
            video_streams = [stream for stream in container.streams if stream.type == "video"]
            if not video_streams:
                continue
            stream = video_streams[0]
            codec_counts[str(stream.codec_context.name or "unknown")] += 1
            first = last = None
            frame_count = 0
            for frame in container.decode(stream):
                if frame_count == 0:
                    first = frame
                last = frame
                frame_count += 1
            if frame_count:
                verified += 1
                if first is not None and last is not None:
                    endpoint_ok += 1
                frame_counts.append(frame_count)
            duration = None
            if stream.duration is not None and stream.time_base is not None:
                duration = float(stream.duration * stream.time_base)
            elif container.duration is not None:
                duration = float(container.duration) / av.time_base
            if duration is not None and duration > 0:
                durations.append(duration)
    span = lambda values: [round(min(values), 2), round(sum(values) / len(values), 2)] if values else None
    return {
        "readable_clips": verified,
        "first_last_frame_decodable_clips": endpoint_ok,
        "clip_codec_counts": dict(sorted(codec_counts.items())),
        "clip_duration_seconds_min_mean": span(durations),
        "clip_frame_count_min_mean": span(frame_counts),
    }


def collect(app, window, seconds):
    source_names = list(window.runtimes)
    start_seq = {name: int(getattr(rt, "capture_latest_seq", 0)) for name, rt in window.runtimes.items()}
    seen_evidence = {n: rt.evidence_ts for n, rt in window.runtimes.items()}
    seen_seq = {n: rt.capture_last_consumed_seq for n, rt in window.runtimes.items()}
    unique_counts = dict.fromkeys(source_names, 0)
    seen_render = {n: rt.last_render_ts for n, rt in window.runtimes.items()}
    ai_counts = {name: 0 for name in source_names}
    view_counts = {name: 0 for name in source_names}
    latency = []
    heartbeat_gaps_ms = []
    heartbeat_last = [None]
    batch_window = _BatchWindow()
    timer = QTimer()
    timer.setTimerType(Qt.TimerType.PreciseTimer)
    timer.setInterval(16)

    def heartbeat():
        now = time.perf_counter()
        if heartbeat_last[0] is not None:
            heartbeat_gaps_ms.append((now - heartbeat_last[0]) * 1000.0)
        heartbeat_last[0] = now

    timer.timeout.connect(heartbeat)
    timer.start()
    cpu_start = time.process_time()
    worker_cpu_start = worker_cpu_seconds(window)
    recording = getattr(window, "_recording_service", None)
    recording_start = recording.cpu_seconds() if recording else 0.0
    # Snapshot before the first event pump so all later inference deltas belong
    # strictly to the timed window.
    batch_window.sample(window)
    start = time.monotonic()
    try:
        while time.monotonic() - start < seconds:
            _pump(app)
            batch_window.sample(window)
            for name, runtime in window.runtimes.items():
                evidence_ts = float(getattr(runtime, "evidence_ts", 0.0) or 0.0)
                if evidence_ts and evidence_ts != seen_evidence.get(name):
                    seen_evidence[name] = evidence_ts
                    ai_counts[name] += 1
                    infer_ts = float(getattr(runtime, "last_infer_ts", 0.0) or 0.0)
                    if infer_ts >= evidence_ts:
                        latency.append((infer_ts - evidence_ts) * 1000.0)
                render_ts = float(getattr(runtime, "last_render_ts", 0.0) or 0.0)
                if render_ts and render_ts != seen_render.get(name):
                    seen_render[name] = render_ts
                    view_counts[name] += 1
                    if runtime.capture_last_consumed_seq != seen_seq[name]:
                        unique_counts[name] += 1
                        seen_seq[name] = runtime.capture_last_consumed_seq
            time.sleep(0.002)
    finally:
        timer.stop()
        timer.deleteLater()

    batch_window.sample(window)

    elapsed = max(1e-6, time.monotonic() - start)
    ui_cpu = max(0.0, time.process_time() - cpu_start)
    worker_cpu = max(0.0, worker_cpu_seconds(window) - worker_cpu_start)
    recording_cpu = max(0.0, recording.cpu_seconds() - recording_start) if recording else 0.0
    capture_fps = {
        name: round(max(0, int(getattr(rt, "capture_latest_seq", 0)) - start_seq[name]) / elapsed, 2)
        for name, rt in window.runtimes.items()
    }
    view_fps = {name: round(view_counts[name] / elapsed, 2) for name in source_names}
    gaps = np.asarray(heartbeat_gaps_ms, dtype=float)
    heartbeat = {
        "samples": len(gaps),
        "p50_p95_p99_max_ms": [round(float(np.percentile(gaps, p)), 2) for p in (50, 95, 99)] + [round(float(gaps.max()), 2)]
        if len(gaps) else None,
    }
    captures = [getattr(rt, "capture", None) for rt in window.runtimes.values()]
    hw_accel = []
    for capture in captures:
        if capture is None:
            continue
        try:
            hw_accel.append(int(capture.get(cv2.CAP_PROP_HW_ACCELERATION)))
        except (cv2.error, TypeError, ValueError):
            hw_accel.append(None)

    service = getattr(window, "_capture_service", None)
    result = {
        "priority_class_ui_capture": [priority_class(), priority_class(service.process.sentinel)] if service else None,
        "seconds": round(elapsed, 2),
        "all_ready": all(value > 0 for value in start_seq.values()),
        "cpu_logical_cores": round((ui_cpu + worker_cpu + recording_cpu) / elapsed, 2),
        "recording_cpu_logical_cores": round(recording_cpu / elapsed, 2),
        "ui_process_cpu_logical_cores": round(ui_cpu / elapsed, 2),
        "capture_worker_cpu_logical_cores": round(worker_cpu / elapsed, 2),
        "capture_worker_pid": getattr(getattr(window, "_capture_service", None), "pid", None),
        "backend": window._provider_state,
        "model": window.current_model_path.name,
        "capture_fps_per_source": capture_fps,
        "view_fps_min_mean": [round(min(view_fps.values()), 2), round(sum(view_fps.values()) / max(1, len(view_fps)), 2)] if view_fps else None,
        "view_fps_per_source": view_fps,
        "distinct_view_fps_min_mean": [round(min(unique_counts.values()) / elapsed, 2),
                                       round(sum(unique_counts.values()) / len(source_names) / elapsed, 2)],
        "ai_fps_total": round(sum(ai_counts.values()) / elapsed, 2),
        "ai_fps_per_source": [round(ai_counts[name] / elapsed, 2) for name in source_names],
        "capture_to_prediction_ms_p50_p95_p99": percentile(latency),
        "qt_heartbeat_gap": heartbeat,
        "capture_hw_acceleration_values": hw_accel,
        "capture_hw_acceleration_counts": {str(value): hw_accel.count(value) for value in sorted(set(hw_accel), key=lambda x: str(x))},
        "batch_window": batch_window.report(),
        "ai_fairness": _camera_fairness(ai_counts),
    }
    return result


def main():
    # Qt terminates the process on an uncaught slot exception on Windows.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="New JSON report file for a console-free EXE")
    parser.add_argument("--sources", type=int, default=8)
    parser.add_argument("--seconds", type=float, default=6)
    parser.add_argument("--warmup", type=float, default=2, help="Measurement-free warmup after all streams are ready")
    parser.add_argument("--ready-timeout", type=float, default=30, help="Maximum wait for every source to capture a frame")
    parser.add_argument("--input", type=Path, help="Use an existing local video instead of generating a probe clip")
    parser.add_argument("--decoder", choices=["auto", "cpu"], default="auto")
    parser.add_argument("--directml-only", action="store_true")
    parser.add_argument("--auto-quality", action="store_true", help="Exercise live automatic model selection")
    parser.add_argument("--batch", type=int, choices=(1, 2, 4, 8, 16), default=8)
    parser.add_argument("--min-ai-fps", type=float, default=0)
    parser.add_argument("--in-process", action="store_true", help="Disable isolated capture workers")
    parser.add_argument("--record", action="store_true", help="Record annotated clips at 12 FPS")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--cpu-limit", type=int, help="Restrict this Windows benchmark and its child to N logical CPUs")
    parser.add_argument("--mode", choices=["day", "night"], default="day")
    args = parser.parse_args()
    if args.sources < 1 or args.seconds <= 0 or args.warmup < 0 or args.ready_timeout <= 0:
        parser.error("Use positive source count, duration and readiness timeout; warmup cannot be negative")
    if args.cpu_limit is not None:
        if os.name != "nt" or not 1 <= args.cpu_limit <= available_cpus():
            parser.error("--cpu-limit requires an available Windows processor count")
        import ctypes as ct
        kernel = ct.WinDLL("kernel32", use_last_error=True)
        allowed, system = ct.c_size_t(), ct.c_size_t()
        if not kernel.GetProcessAffinityMask(ct.c_void_p(-1), ct.byref(allowed), ct.byref(system)):
            raise ct.WinError(ct.get_last_error())
        mask = allowed.value
        while mask.bit_count() > args.cpu_limit:
            mask &= mask - 1
        if not kernel.SetProcessAffinityMask(ct.c_void_p(-1), ct.c_size_t(mask)):
            raise ct.WinError(ct.get_last_error())
    root = Path(__file__).resolve().parents[1]
    if args.input is not None and not args.input.is_file():
        parser.error(f"Input clip does not exist: {args.input}")
    with tempfile.TemporaryDirectory(prefix="intrusion-bench-") as directory:
        os.environ["INTRUSION_DATA_DIR"] = directory
        app = QApplication([])
        window = InferenceWindow("config/inference.yaml")
        try:
            window.runtime_cfg["video_decoder"] = args.decoder
            window.runtime_cfg["isolated_capture"] = not args.in_process
            window.resize(1440, 900)
            window.show()
            _pump(app)
            window.security_mode_combo.setCurrentIndex(window.security_mode_combo.findData(args.mode))
            window.model_selection_mode_combo.setCurrentIndex(
                window.model_selection_mode_combo.findData("auto" if args.auto_quality else "manual")
            )
            if args.cpu:
                window.device_combo.setCurrentIndex(window.device_combo.findData("cpu"))
            window.events_enabled_checkbox.setChecked(args.record)
            window.events_min_visible_spin.setValue(0.5)
            window.events_clip_fps_spin.setValue(12)
            if not window._commit_pending_settings():
                raise RuntimeError("Cannot configure benchmark")
            for model in (window.model, window.day_seg_model):
                if model is not None:
                    model.trt_enabled = not args.directml_only
                    model.batch_size = 1
                    model.configure_batch(args.batch)
            path = args.input.resolve() if args.input else Path(directory) / "probe.avi"
            if args.input is None:
                image = cv2.imread(str(root / "docs/kamera-z-maska.png"))
                if image is None:
                    raise RuntimeError("Benchmark probe image docs/kamera-z-maska.png is unavailable")
                frame = cv2.resize(image, (1280, 720))
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (1280, 720))
                try:
                    if not writer.isOpened():
                        raise RuntimeError("MJPG unavailable")
                    for _ in range(75):
                        writer.write(frame)
                finally:
                    writer.release()
            for i in range(args.sources):
                window._add_source("video", str(path), f"cam{i}")
            encoders_before = encoder_stats()
            window.start_live()
            all_ready, ready_seconds = wait_until_ready(app, window, args.ready_timeout)
            if not all_ready:
                raise RuntimeError(f"Not all sources became ready within {ready_seconds:.1f}s")
            warmup_start = time.monotonic()
            while time.monotonic() - warmup_start < args.warmup:
                _pump(app)
                time.sleep(0.005)
            warmup_seconds = time.monotonic() - warmup_start
            stats = collect(app, window, args.seconds)
            stats["ready_wait_seconds"] = round(ready_seconds, 2)
            stats["warmup_seconds"] = round(warmup_seconds, 2)
            model = window.day_seg_model if args.mode == "day" and window._uniform_detection_enabled() else window.model
            stats["available_cpus"] = available_cpus()
            stats["auto_quality"] = args.auto_quality
            stats["active_model"] = Path(model.path).name
            stats["input_size"] = model.imgsz
            stats["writer_workers"] = len(window._event_writer_threads)
            stats["active_recording_encoders"] = dict(Counter(
                rt.event_clip_writer.backend for rt in window.runtimes.values()
                if rt.event_clip_writer is not None and rt.event_clip_writer.backend
            ))
            stats["writer_pressure"] = window._writer_pressure_count
            stats["decoder_switch_requests"] = getattr(getattr(window, "_decoder_balance", None), "moved", 0)
            if args.auto_quality:
                stats["quality_status"] = window.model_selection_status_label.text()
                stats["quality_pressure"] = window._quality_pressure
            stats["cpu_workers"] = model.cpu_workers if model.provider == "CPUExecutionProvider" else 0
            stats["batch"] = {"backend": model.batch_backend,
                              "trt_calls_by_size": model.plan_calls,
                              "pre_ms": round(model.prepare_seconds * 1000 / max(model.batch_calls-1, 1), 2),
                              "run_ms": round(model.run_seconds * 1000 / max(model.batch_calls-1, 1), 2),
                              "graph": bool(getattr(model.batch_session, "graph", None)), "size": model.batch_size, "precision": getattr(model, "batch_precision", None),
                              "calls": model.batch_calls, "images": model.batch_frames, "fallback": model.batch_reason}
            window.stop_live()
            stats["clips"] = len(window.event_entries)
            if args.record:
                clip_report = inspect_recorded_clips(window.event_entries)
                stats.update(clip_report)
                encoders_after = encoder_stats()
                stats["encoder_backend_creation_counts"] = {
                    key: max(0, int(encoders_after.get(key, 0)) - int(encoders_before.get(key, 0)))
                    for key in sorted(set(encoders_before) | set(encoders_after))
                }
                verified = stats["readable_clips"]
                if verified != stats["clips"]:
                    raise RuntimeError(f"Only {verified} recorded clips could be opened")
                if stats["first_last_frame_decodable_clips"] != stats["clips"]:
                    raise RuntimeError("Not every recorded clip had decodable first and last frames")
            if args.report:
                with args.report.open("x", encoding="utf8") as report:
                    json.dump(stats, report, indent=2)
            if sys.stdout is not None:
                print(json.dumps(stats, indent=2))
            if min(stats["ai_fps_per_source"]) < args.min_ai_fps:
                # Windowed PyInstaller displays a modal dialog for uncaught exceptions.
                # A failed performance target is a normal benchmark result.
                if getattr(sys, "frozen", False):
                    raise SystemExit(1)
                raise RuntimeError(f"Minimum per-camera rate below {args.min_ai_fps} FPS")
            if not all(stats["ai_fps_per_source"]):
                raise RuntimeError("At least one source did not receive any prediction")
        finally:
            window._discard_pending_settings()
            window.close()


if __name__ == "__main__":
    sys.excepthook = _remember_error
    try:
        main()
    finally:
        sys.excepthook = sys.__excepthook__
