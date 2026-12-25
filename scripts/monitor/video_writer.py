"""Per-clip H.264 recording. Only the writer worker opens the encoder."""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
from pathlib import Path
import threading
import time
import weakref

import av
import cv2
import numpy as np

from utils.pyav_capture import _cuda_driver_available


_lock = threading.Lock()
_opening = threading.Lock()
_counts = Counter()
_retry_after = 0.0


def encoder_stats() -> dict[str, int]:
    with _lock:
        return dict(_counts)


def count_encoder(name):
    with _lock:
        _counts[name] += 1


class EventWriter:
    """Keep one encoder per camera so reference pictures never cross streams."""

    def __init__(self, path: Path, fps: float, frame_size: tuple[int, int]):
        self.path = path
        self.rate = Fraction(max(1.0, fps)).limit_denominator(10000)
        self.width, self.height = (n + n % 2 for n in frame_size)
        self.container = self.stream = None
        self.backend = None
        self.pts = 0
        self._pixels = None
        self._encoder_view = None

    def _start(self, codec):
        container = av.open(str(self.path), "w", format="mp4")
        try:
            stream = container.add_stream(codec, rate=self.rate)
            stream.width, stream.height = self.width, self.height
            stream.pix_fmt = "bgra" if codec == "h264_nvenc" else "yuv420p"
            ctx = stream.codec_context
            ctx.thread_count = 1
            ctx.gop_size = round(2 * self.rate)
            ctx.max_b_frames = 0
            ctx.time_base = 1 / self.rate
            ctx.options = (
                {"preset": "p2", "tune": "ll", "rc": "constqp", "qp": "21",
                 "zerolatency": "1", "delay": "0", "surfaces": "4"}
                if codec == "h264_nvenc" else
                {"preset": "ultrafast", "crf": "20", "tune": "zerolatency"}
            )
            # Opening here exposes exhausted hardware sessions before the
            # first frame is consumed or any MP4 packets are written.
            ctx.open()
            container.start_encoding()
        except Exception:
            container.close()
            raise
        self.container, self.stream, self.backend = container, stream, codec
        count_encoder(codec)

    def _open(self):
        global _retry_after
        if _cuda_driver_available() and time.monotonic() >= _retry_after:
            # Driver context creation synchronizes other CUDA work. Submit
            # one probe at a time, rechecking after another camera failed.
            with _opening:
                if time.monotonic() >= _retry_after:
                    try:
                        self._start("h264_nvenc")
                        return
                    except (av.error.FFmpegError, OSError, ValueError, RuntimeError):
                        with _lock:
                            _retry_after = time.monotonic() + 10.0
        self._start("libx264")

    def write(self, image, repeats=1):
        if self.stream is None:
            self._open()
        h, w = image.shape[:2]
        if (w, h) != (self.width, self.height):
            image = cv2.copyMakeBorder(image, 0, self.height-h, 0, self.width-w, cv2.BORDER_REPLICATE)
        # NVENC converts RGB to YUV on the device. Share the contiguous
        # OpenCV allocation with PyAV instead of copying each plane again.
        # Reuse the conversion destination: allocating a full-resolution BGRA
        # or I420 array on every sampled frame adds avoidable allocator work.
        # A codec may retain its AVBufferRef after encode returns. Give PyAV a
        # separate view and recycle the storage only after that view is gone.
        if self._encoder_view is not None and self._encoder_view() is not None:
            self._pixels = None
        hardware = self.backend == "h264_nvenc"
        conversion = cv2.COLOR_BGR2BGRA if hardware else cv2.COLOR_BGR2YUV_I420
        self._pixels = cv2.cvtColor(image, conversion, dst=self._pixels)
        pixels = self._pixels.view()
        self._encoder_view = weakref.ref(pixels)
        frame = av.VideoFrame.from_numpy_buffer(pixels, format="bgra" if hardware else "yuv420p")
        for _ in range(repeats):
            frame.pts = self.pts
            self.container.mux(self.stream.encode(frame))
            self.pts += 1

    def release(self):
        global _retry_after
        if self.container is None:
            return
        try:
            self.container.mux(self.stream.encode())
        finally:
            try:
                self.container.close()
            finally:
                self.container = self.stream = None
                if self.backend == "h264_nvenc":
                    with _lock:
                        _retry_after = 0.0
