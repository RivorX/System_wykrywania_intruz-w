"""Optional PyAV D3D11 decode adapter with an OpenCV-compatible read surface."""

from __future__ import annotations

import ctypes
from functools import lru_cache
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@lru_cache(maxsize=1)
def _cuda_driver_available() -> bool:
    """Check for the installed NVIDIA driver without loading CUDA on non-NVIDIA PCs."""
    if os.name != "nt":
        return False
    try:
        buffer = ctypes.create_unicode_buffer(32768)
        length = ctypes.windll.kernel32.GetSystemDirectoryW(buffer, len(buffer))
        if not length or length >= len(buffer):
            return False
        return (Path(buffer.value) / "nvcuda.dll").is_file()
    except (AttributeError, OSError):
        return False


class PyAVCapture:
    def __init__(self, container: Any, stream: Any, *, hardware_name: str):
        self._container = container
        self._stream = stream
        self._hardware_name = hardware_name
        self._decoder = iter(container.decode(stream))
        self._prefetched: np.ndarray | None = None
        self._opened = True
        self._position = 0
        rate = stream.average_rate or stream.base_rate or 0
        self._fps = float(rate) if rate else 0.0
        self._frame_count = int(stream.frames or 0)
        self._width = int(stream.codec_context.width or 0)
        self._height = int(stream.codec_context.height or 0)

    @classmethod
    def open(cls, source: dict[str, Any]) -> "PyAVCapture | None":
        try:
            import av
            from av.codec.hwaccel import HWAccel
        except ImportError:
            return None

        source_type = str(source.get("type", "video")).lower()
        value = source.get("value")
        mode = str(source.get("video_decoder", "auto")).lower()
        if source_type not in {"video", "stream"} or mode != "auto":
            return None
        # Avoid CUDA initialization on PCs without the NVIDIA driver, while
        # retaining CUDA-first decoding where its driver is installed.
        hardware_names = (("cuda", "d3d11va") if _cuda_driver_available() else ("d3d11va",))
        for hardware_name in hardware_names:
            container = None
            try:
                timeout = None
                if source_type == "stream":
                    timeout = (
                        max(1.0, int(source.get("open_timeout_ms", 10000)) / 1000),
                        max(1.0, int(source.get("read_timeout_ms", 10000)) / 1000),
                    )
                container = av.open(
                    str(value), mode="r", timeout=timeout,
                    hwaccel=HWAccel(hardware_name, allow_software_fallback=False,
                                    options={"primary_ctx": "1"} if hardware_name == "cuda" else None),
                )
                stream = next((item for item in container.streams if item.type == "video"), None)
                if stream is None or not stream.codec_context.is_hwaccel:
                    container.close()
                    continue
                capture = cls(container, stream, hardware_name=hardware_name)
                ok, frame = capture.read()
                if not ok or frame is None:
                    capture.release()
                    continue
                capture._prefetched = frame
                capture._position = 0
                return capture
            except Exception:  # noqa: BLE001
                if container is not None:
                    try:
                        container.close()
                    except Exception:  # noqa: BLE001
                        pass
        return None

    @staticmethod
    def _convert(frame: Any, dst: np.ndarray | None = None) -> np.ndarray:
        # Map padded FFmpeg planes directly. OpenCV NV12 uses limited-range
        # BT.601. Keep explicit BT.709, full-range and high bit depth in FFmpeg.
        h, w = int(frame.height), int(frame.width)
        if (frame.format.name != "nv12" or frame.colorspace not in (2, 5, 6)
                or frame.color_range not in (0, 1) or h % 2 or w % 2):
            return frame.to_ndarray(format="bgr24")
        y, uv = frame.planes
        luma = np.ndarray((h, w), np.uint8, y, strides=(y.line_size, 1))
        chroma = np.ndarray((h // 2, w // 2, 2), np.uint8, uv, strides=(uv.line_size, 2, 1))
        return cv2.cvtColorTwoPlane(luma, chroma, cv2.COLOR_YUV2BGR_NV12, dst=dst)

    def isOpened(self) -> bool:
        return self._opened

    def read(self, dst: np.ndarray | None = None) -> tuple[bool, np.ndarray | None]:
        if not self._opened:
            return False, None
        if self._prefetched is not None:
            image, self._prefetched = self._prefetched, None
        else:
            try:
                image = self._convert(next(self._decoder), dst)
            except StopIteration:
                return False, None
            except Exception:  # noqa: BLE001
                return False, None
        self._position += 1
        if image is not dst and dst is not None and dst.shape == image.shape and dst.dtype == image.dtype:
            np.copyto(dst, image)
            image = dst
        return True, image

    def grab(self) -> bool:
        if not self._opened:
            return False
        if self._prefetched is not None:
            self._prefetched = None
        elif next(self._decoder, None) is None:
            return False
        self._position += 1
        return True

    def set(self, prop: int, value: float) -> bool:
        if prop not in {cv2.CAP_PROP_POS_FRAMES, cv2.CAP_PROP_POS_MSEC}:
            return False
        if self._fps <= 0:
            return False
        seconds = float(value) / 1000 if prop == cv2.CAP_PROP_POS_MSEC else float(value) / self._fps
        try:
            offset = int(seconds / float(self._stream.time_base))
            self._container.seek(max(0, offset), stream=self._stream, backward=True)
            self._decoder = iter(self._container.decode(self._stream))
            self._prefetched = None
            self._position = max(0, int(seconds * self._fps))
            return True
        except Exception:  # noqa: BLE001
            return False

    def get(self, prop: int) -> float:
        if prop == cv2.CAP_PROP_HW_ACCELERATION:
            return 5.0 if self._hardware_name == "cuda" else 2.0
        if prop == cv2.CAP_PROP_FPS:
            return self._fps
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return float(self._frame_count)
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self._width)
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self._height)
        if prop == cv2.CAP_PROP_POS_FRAMES:
            return float(self._position)
        if prop == cv2.CAP_PROP_POS_MSEC and self._fps:
            return 1000.0 * self._position / self._fps
        return 0.0

    def getBackendName(self) -> str:
        return "PYAV-FFMPEG"

    def release(self) -> None:
        if self._opened:
            self._opened = False
            self._prefetched = None
            self._decoder = iter(())
            self._container.close()
