"""Move a fraction of slow local decoders off the GPU when the CPU has room."""

from __future__ import annotations

import ctypes
import os
from statistics import median

import cv2

from utils.inference_utils import _PrefetchedCapture, open_capture


def system_times():
    """Windows kernel time includes idle time. Use deltas across sampling windows."""
    if os.name != "nt":
        return None
    idle, kernel, user = (ctypes.c_ulonglong() for _ in range(3))
    if not ctypes.windll.kernel32.GetSystemTimes(
        ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
    ):
        return None
    return idle.value, kernel.value + user.value


def free_fraction(previous, current):
    if not previous or not current or current[1] <= previous[1]:
        return 0.0
    return max(0.0, min(1.0, (current[0] - previous[0]) / (current[1] - previous[1])))


class DecoderBalance:
    """Use actual delivered FPS. Never restart a live RTSP session to probe CPU."""

    def __init__(self):
        self.started = 0.0
        self.previous = {}
        self.times = None
        self.slow_windows = 0
        self.moved = 0
        self.capture_limited = False
        self.delivered = {}
        self._stream_slots = 0

    def prefer_cpu_on_open(self):
        """Assign only new or reconnecting streams, never interrupt live feeds."""
        if self._stream_slots <= 0:
            return False
        self._stream_slots -= 1
        return True

    def sample(self, runtimes, now, model, *, automatic):
        elapsed = now - self.started
        if elapsed < 1.5:
            return []
        latest, ratios, candidates = {}, [], []
        hardware_streams = 0
        self.delivered = {}
        for name, rt in runtimes.items():
            if rt.source_fps <= 0 or not rt.capture_latest_seq:
                continue
            latest[name] = rt.capture_latest_seq
            delta = latest[name] - self.previous.get(name, latest[name])
            if delta <= 0:
                continue
            ratio = delta / (elapsed * rt.source_fps)
            self.delivered[name] = delta / elapsed
            ratios.append(ratio)
            handle = rt.capture
            if rt.source.get("type") == "stream" and getattr(handle, "acceleration", 0):
                hardware_streams += 1
            if (
                rt.source.get("type") == "video"
                and getattr(handle, "acceleration", 0)
                and not getattr(handle, "cpu_requested", False)
                and ratio < 0.90
                and rt.source.get("video_decoder", "auto") == "auto"
                and hasattr(handle, "request_cpu")
            ):
                candidates.append((ratio, name, handle))
        current = system_times()
        free = free_fraction(self.times, current)
        self.started, self.previous, self.times = now, latest, current
        self.capture_limited = bool(ratios) and median(ratios) < 0.80
        model._capture_pressure = self.capture_limited
        self._stream_slots = 0
        if (
            not automatic
            or not (candidates or hardware_streams)
            or free < (0.15 if self.capture_limited else 0.25)
            or getattr(model, "provider", "") == "CPUExecutionProvider"
        ):
            self.slow_windows = 0
            return []
        self.slow_windows = self.slow_windows + 1 if median(ratios) < 0.90 else 0
        if self.slow_windows < 2:
            return []
        self._stream_slots = max(1, hardware_streams // 4) if hardware_streams and free >= 0.25 else 0
        if not candidates:
            return []
        self.slow_windows = 0
        # Re-evaluate the effect before moving more. Keep the spare CPU for Qt,
        # the encoder and tracking when other applications are also busy.
        # A saturated video path can starve the AI even when the network is
        # healthy. Probe a small group while reserving CPU for recording.
        reserve = 0.12 if self.capture_limited else 0.20
        count = max(1, int(len(ratios) * min(0.25, free - reserve)))
        selected = sorted(candidates)[:count]
        for _, _, handle in selected:
            handle.request_cpu()
        self.moved += len(selected)
        return [name for _, name, _ in selected]


def try_software_decoder(source, active):
    """Validate the next frame before releasing the current decoder."""
    if source.get("type") != "video" or source.get("video_decoder", "auto") != "auto":
        return None
    candidate = None
    try:
        position = int(active.get(cv2.CAP_PROP_POS_FRAMES))
        if position <= 0:
            return None
        candidate = open_capture(dict(source, video_decoder="cpu", random_start=False))
        if not candidate.isOpened() or not candidate.set(cv2.CAP_PROP_POS_FRAMES, position):
            return None
        ok, frame = candidate.read()
        if (
            not ok
            or frame is None
            or not frame.size
            or abs(candidate.get(cv2.CAP_PROP_POS_FRAMES) - position - 1) > 0.5
            or frame.shape[:2]
            != (int(active.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(active.get(cv2.CAP_PROP_FRAME_WIDTH)))
        ):
            return None
        ready = _PrefetchedCapture(candidate, frame)
        candidate = None
        return ready
    except (OSError, ValueError, TypeError, OverflowError, cv2.error, RuntimeError):
        return None
    finally:
        if candidate is not None:
            candidate.release()
