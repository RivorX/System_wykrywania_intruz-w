from __future__ import annotations

import ctypes
import base64
from datetime import datetime
from math import ceil
import os
import random
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import cv2
import numpy as np

from .config_utils import resolve_path


def redact_stream_url(text: str) -> str:
    """Hide URL user-info while preserving the address and diagnostic context."""
    value = str(text)
    pattern = re.compile(r"(?:rtsp|rtsps|https?)://[^\s'\"<>]+", re.IGNORECASE)

    def redact(match: re.Match[str]) -> str:
        candidate = match.group(0).rstrip(")],;.")
        suffix = match.group(0)[len(candidate) :]
        try:
            parts = urlsplit(candidate)
            host = parts.hostname or ""
            if parts.port is not None:
                host = f"{host}:{parts.port}"
            netloc = f"[REDACTED]@{host}" if parts.username is not None else parts.netloc
            query = re.sub(
                r"(?i)(^|&)([^=&]*(?:token|key|secret|password|passwd|auth|credential)[^=&]*)=[^&]*",
                r"\1\2=[REDACTED]",
                parts.query,
            )
            if netloc != parts.netloc or query != parts.query:
                return urlunsplit((parts.scheme, netloc, parts.path, query, parts.fragment)) + suffix
        except ValueError:
            return "[REDACTED]" + suffix
        return match.group(0)

    return pattern.sub(redact, value)


_DPAPI_PREFIX = "dpapi:v1:"


def protect_stream_url(value: str) -> str:
    """Protect a stream URL for the current Windows user using DPAPI."""
    if os.name != "nt":
        return value

    class DataBlob(ctypes.Structure):
        _fields_ = [("cbData", ctypes.c_uint32), ("pbData", ctypes.POINTER(ctypes.c_ubyte))]

    raw = value.encode("utf-8")
    input_buffer = (ctypes.c_ubyte * len(raw)).from_buffer_copy(raw)
    source = DataBlob(len(raw), input_buffer)
    output = DataBlob()
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    if not crypt32.CryptProtectData(
        ctypes.byref(source), "Intrusion monitor stream URL", None, None, None, 0x1, ctypes.byref(output)
    ):
        raise OSError("Windows could not protect stream credentials with DPAPI")
    try:
        encrypted = ctypes.string_at(output.pbData, output.cbData)
        return _DPAPI_PREFIX + base64.b64encode(encrypted).decode("ascii")
    finally:
        kernel32.LocalFree(output.pbData)


def unprotect_stream_url(value: str) -> str:
    """Decrypt a DPAPI URL; propagate errors so callers cannot overwrite it."""
    if not value.startswith(_DPAPI_PREFIX):
        return value
    if os.name != "nt":
        raise OSError("DPAPI-protected stream credentials can only be read on Windows")

    class DataBlob(ctypes.Structure):
        _fields_ = [("cbData", ctypes.c_uint32), ("pbData", ctypes.POINTER(ctypes.c_ubyte))]

    encrypted = base64.b64decode(value[len(_DPAPI_PREFIX) :], validate=True)
    input_buffer = (ctypes.c_ubyte * len(encrypted)).from_buffer_copy(encrypted)
    source = DataBlob(len(encrypted), input_buffer)
    output = DataBlob()
    description = ctypes.c_void_p()
    if not ctypes.windll.crypt32.CryptUnprotectData(
        ctypes.byref(source), ctypes.byref(description), None, None, None, 0x1, ctypes.byref(output)
    ):
        raise OSError("Windows could not decrypt stored stream credentials with DPAPI")
    try:
        return ctypes.string_at(output.pbData, output.cbData).decode("utf-8")
    finally:
        ctypes.windll.kernel32.LocalFree(output.pbData)
        if description:
            ctypes.windll.kernel32.LocalFree(description)


def _to_windows_short_path(path: Path) -> Path:
    if os.name != "nt":
        return path
    try:
        buffer = ctypes.create_unicode_buffer(32768)
        result = ctypes.windll.kernel32.GetShortPathNameW(str(path), buffer, len(buffer))
        if result and result < len(buffer):
            short_value = str(buffer.value).strip()
            if short_value:
                return Path(short_value)
    except Exception:  # noqa: BLE001
        pass
    return path


def _open_video_with_backend(video_path: Path, backend: int | None) -> cv2.VideoCapture | None:
    path_str = str(video_path)
    thread_prop = getattr(cv2, "CAP_PROP_N_THREADS", None)
    params = [int(thread_prop), 1] if backend == getattr(cv2, "CAP_FFMPEG", -1) and thread_prop is not None else []
    try:
        if backend is None:
            capture = cv2.VideoCapture(path_str)
        elif params:
            capture = cv2.VideoCapture(path_str, backend, params)
        else:
            capture = cv2.VideoCapture(path_str, backend)
    except (cv2.error, TypeError):
        capture = cv2.VideoCapture(path_str) if backend is None else cv2.VideoCapture(path_str, backend)
    if not capture.isOpened():
        capture.release()
        return None

    # Validate that decoder can return a frame, not only "open".
    ok, _ = capture.read()
    if not ok:
        # Some codecs need a few reads before a valid frame.
        for _ in range(4):
            ok, _ = capture.read()
            if ok:
                break
    if not ok:
        capture.release()
        return None

    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
    return capture


def _video_decoder_mode(source: dict[str, Any]) -> str:
    mode = str(source.get("video_decoder", "auto")).strip().lower()
    if mode not in {"auto", "cpu"}:
        raise ValueError("video_decoder must be 'auto' or 'cpu'")
    return mode


def _ffmpeg_hw_params(base: list[int]) -> list[int] | None:
    acceleration = getattr(cv2, "CAP_PROP_HW_ACCELERATION", None)
    device = getattr(cv2, "CAP_PROP_HW_DEVICE", None)
    d3d11 = getattr(cv2, "VIDEO_ACCELERATION_D3D11", None)
    if acceleration is None or device is None or d3d11 is None or not hasattr(cv2, "CAP_FFMPEG"):
        return None
    return [*base, int(acceleration), int(d3d11), int(device), 0]


class _PrefetchedCapture:
    """Keep the hardware validation frame visible through the usual capture API."""

    def __init__(self, capture: cv2.VideoCapture, frame: np.ndarray):
        self._capture = capture
        self._frame: np.ndarray | None = frame

    def read(self, dst: np.ndarray | None = None) -> tuple[bool, np.ndarray | None]:
        if self._frame is not None:
            frame, self._frame = self._frame, None
            if dst is not None and dst.shape == frame.shape and dst.dtype == frame.dtype:
                np.copyto(dst, frame)
                frame = dst
            return True, frame
        return self._capture.read() if dst is None else self._capture.read(dst)

    def set(self, prop: int, value: float) -> bool:
        changed = bool(self._capture.set(prop, value))
        seek_props = {
            getattr(cv2, "CAP_PROP_POS_MSEC", -1),
            getattr(cv2, "CAP_PROP_POS_FRAMES", -1),
            getattr(cv2, "CAP_PROP_POS_AVI_RATIO", -1),
        }
        if changed and prop in seek_props:
            self._frame = None
        return changed

    def grab(self) -> bool:
        self._frame = None
        return bool(self._capture.grab())

    def __getattr__(self, name: str) -> Any:
        return getattr(self._capture, name)


def _open_stream_capture(stream_url: str, params: list[int], decoder: str) -> cv2.VideoCapture:
    ffmpeg = getattr(cv2, "CAP_FFMPEG", None)
    if ffmpeg is None:
        return cv2.VideoCapture(stream_url)
    attempts: list[tuple[list[int], bool]] = []
    hw = _ffmpeg_hw_params(params) if decoder == "auto" else None
    if hw is not None:
        attempts.append((hw, True))
    attempts.append((params, False))
    for open_params, verify_hw in attempts:
        try:
            capture = cv2.VideoCapture(stream_url, int(ffmpeg), open_params)
        except (cv2.error, TypeError):
            if verify_hw:
                continue
            try:
                capture = cv2.VideoCapture(stream_url, int(ffmpeg), params)
            except (cv2.error, TypeError):
                break
        if not capture.isOpened():
            capture.release()
            continue
        if verify_hw:
            expected = int(getattr(cv2, "VIDEO_ACCELERATION_D3D11", -999))
            try:
                actual = int(capture.get(cv2.CAP_PROP_HW_ACCELERATION))
                ok, frame = capture.read()
            except (cv2.error, AttributeError):
                ok, frame, actual = False, None, -1
            if actual == expected and ok and frame is not None and frame.size:
                return _PrefetchedCapture(capture, frame)  # type: ignore[return-value]
            capture.release()
            continue
        return capture
    return cv2.VideoCapture()


def _camera_backend_value(name: str) -> int | None:
    normalized = str(name or "").strip().lower()
    if normalized in {"", "auto", "default"}:
        return None

    aliases = {
        "dshow": "CAP_DSHOW",
        "directshow": "CAP_DSHOW",
        "msmf": "CAP_MSMF",
        "mediafoundation": "CAP_MSMF",
        "v4l2": "CAP_V4L2",
        "any": "CAP_ANY",
    }
    backend_attr = aliases.get(normalized, normalized.upper())
    if not backend_attr.startswith("CAP_"):
        backend_attr = f"CAP_{backend_attr}"
    if hasattr(cv2, backend_attr):
        return int(getattr(cv2, backend_attr))
    return None


def _camera_backend_candidates(preferred_backend: str | None = None) -> list[int | None]:
    preferred = str(preferred_backend or "").strip().lower()
    if preferred in {"any", "cap_any"}:
        return [None]

    candidates: list[int | None] = []
    preferred_value = _camera_backend_value(preferred)
    if preferred and preferred_value is not None:
        return [preferred_value]

    if os.name == "nt":
        # MSMF usually opens webcams quietly on Windows. Falling back to CAP_ANY can route
        # through FFmpeg/dshow and produce noisy "Failed list devices" warnings.
        for backend_name in ("CAP_MSMF", "CAP_DSHOW"):
            if hasattr(cv2, backend_name):
                backend_value = int(getattr(cv2, backend_name))
                if backend_value not in candidates:
                    candidates.append(backend_value)
        return candidates

    if hasattr(cv2, "CAP_V4L2"):
        v4l2_value = int(getattr(cv2, "CAP_V4L2"))
        if v4l2_value not in candidates:
            candidates.append(v4l2_value)
    candidates.append(None)
    return candidates


def camera_capture_can_read(capture: cv2.VideoCapture, attempts: int = 6) -> bool:
    for attempt in range(max(1, attempts)):
        try:
            ok, frame = capture.read()
        except cv2.error:
            return False
        if ok and frame is not None and getattr(frame, "size", 0) > 0:
            return True
        if attempt + 1 < attempts:
            time.sleep(0.05)
    return False


def _open_camera_capture(
    camera_index: int,
    *,
    validate_frame: bool = True,
    preferred_backend: str | None = None,
) -> cv2.VideoCapture:
    for backend in _camera_backend_candidates(preferred_backend):
        capture = (
            cv2.VideoCapture(camera_index) if backend is None else cv2.VideoCapture(camera_index, backend)
        )
        if not capture.isOpened():
            capture.release()
            continue
        if not validate_frame or camera_capture_can_read(capture):
            return capture
        capture.release()

    return cv2.VideoCapture()


def scan_available_cameras(max_index: int = 8, *, preferred_backend: str | None = None) -> list[int]:
    available: list[int] = []
    for camera_index in range(max_index + 1):
        capture = _open_camera_capture(camera_index, validate_frame=True, preferred_backend=preferred_backend)

        if capture.isOpened():
            available.append(camera_index)
        capture.release()

    return available


def open_video_file_capture(path_value: str | Path) -> cv2.VideoCapture:
    video_path = resolve_path(path_value)
    candidate_paths = [video_path]

    # Never substitute an unrelated recording with the same basename.
    if os.name == "nt":
        short_path = _to_windows_short_path(video_path)
        if short_path != video_path:
            candidate_paths.append(short_path)

    # Prefer the explicitly constrained FFmpeg decoder when available. This avoids
    # creating a decoder thread pool for every simultaneously open recording.
    backends: list[int | None] = []
    if hasattr(cv2, "CAP_FFMPEG"):
        backends.append(cv2.CAP_FFMPEG)
    backends.append(None)

    for candidate in candidate_paths:
        for backend in backends:
            capture = _open_video_with_backend(candidate, backend)
            if capture is not None:
                return capture

    return cv2.VideoCapture(str(video_path))


def open_capture(source: dict[str, Any]) -> cv2.VideoCapture:
    source_type = str(source.get("type", "video")).lower()
    raw_value = source.get("value")

    if source_type not in {"camera", "video", "stream"}:
        raise ValueError(f"Unsupported source type: {source_type}")

    if source_type == "camera":
        camera_index = int(raw_value)
        preferred_backend = source.get("backend", source.get("camera_backend"))
        return _open_camera_capture(camera_index, preferred_backend=preferred_backend)

    if source_type == "video":
        decoder = _video_decoder_mode(source)
        if decoder == "auto":
            try:
                from .pyav_capture import PyAVCapture

                pyav_capture = PyAVCapture.open({**source, "value": str(resolve_path(str(raw_value)))})
            except ImportError:
                pyav_capture = None
            if pyav_capture is not None:
                if bool(source.get("random_start", False)):
                    _seek_random_start(pyav_capture)  # type: ignore[arg-type]
                return pyav_capture  # type: ignore[return-value]
            path = resolve_path(str(raw_value))
            hw = _ffmpeg_hw_params([])
            capture = None
            if hw is not None:
                try:
                    candidate = cv2.VideoCapture(str(path), int(cv2.CAP_FFMPEG), hw)
                    if candidate.isOpened() and int(candidate.get(cv2.CAP_PROP_HW_ACCELERATION)) == int(cv2.VIDEO_ACCELERATION_D3D11):
                        ok, frame = candidate.read()
                        if ok and frame is not None and frame.size:
                            capture = _PrefetchedCapture(candidate, frame)
                        else:
                            candidate.release()
                    else:
                        candidate.release()
                except (cv2.error, TypeError, AttributeError):
                    capture = None
            if capture is None:
                capture = open_video_file_capture(str(raw_value))
        else:
            capture = open_video_file_capture(str(raw_value))
        if bool(source.get("random_start", False)):
            _seek_random_start(capture)
        return capture

    # Stream URLs use OpenCV's FFmpeg open/read timeout parameters when available.
    stream_url = str(raw_value or "").strip()
    parsed = urlsplit(stream_url)
    if parsed.scheme.lower() not in {"rtsp", "rtsps", "http", "https"} or not parsed.hostname:
        raise ValueError("Stream source must be a valid RTSP or HTTP(S) URL")
    timeout_ms = max(1000, int(source.get("open_timeout_ms", 10000)))
    read_timeout_ms = max(1000, int(source.get("read_timeout_ms", 10000)))
    params: list[int] = []
    for prop_name, value in (
        ("CAP_PROP_OPEN_TIMEOUT_MSEC", timeout_ms),
        ("CAP_PROP_READ_TIMEOUT_MSEC", read_timeout_ms),
    ):
        prop = getattr(cv2, prop_name, None)
        if prop is not None:
            params.extend((int(prop), value))
    threads_prop = getattr(cv2, "CAP_PROP_N_THREADS", None)
    if threads_prop is not None and "decoder_threads" in source:
        decoder_threads = min(4, max(1, int(source["decoder_threads"])))
        params.extend((int(threads_prop), decoder_threads))
    decoder = _video_decoder_mode(source)
    if decoder == "auto":
        try:
            from .pyav_capture import PyAVCapture

            pyav_capture = PyAVCapture.open({**source, "value": stream_url})
        except ImportError:
            pyav_capture = None
        if pyav_capture is not None:
            return pyav_capture  # type: ignore[return-value]
    return _open_stream_capture(stream_url, params, decoder)


def _seek_random_start(capture: cv2.VideoCapture) -> None:
    try:
        frame_count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if frame_count > 1:
            target = random.randint(0, int(frame_count) - 1)
            capture.set(cv2.CAP_PROP_POS_FRAMES, float(target))
            return

        # Fallback: try random ratio if frame count is missing.
        if capture.set(cv2.CAP_PROP_POS_AVI_RATIO, random.random()):
            return

        # Last resort: seek to random ms within first 30s if fps is known.
        if fps > 1.0:
            max_ms = int(30000)
            capture.set(cv2.CAP_PROP_POS_MSEC, float(random.randint(0, max_ms)))
    except Exception:  # noqa: BLE001
        return


def count_detections_for_class(result: Any, class_id: int = 0) -> int:
    boxes = getattr(result, "boxes", None)
    if boxes is None or boxes.cls is None:
        return 0
    return sum(1 for value in boxes.cls.tolist() if int(value) == class_id)


def resolve_security_mode(security_cfg: dict[str, Any]) -> str:
    mode = str(security_cfg.get("mode", "auto")).lower()
    if mode in {"day", "night"}:
        return mode

    start_hour = int(security_cfg.get("night_start_hour", 22))
    end_hour = int(security_cfg.get("night_end_hour", 6))
    current_hour = datetime.now().hour

    if start_hour <= end_hour:
        is_night = start_hour <= current_hour < end_hour
    else:
        is_night = current_hour >= start_hour or current_hour < end_hour

    return "night" if is_night else "day"


def should_raise_alert(person_count: int, mode: str, security_cfg: dict[str, Any]) -> bool:
    if mode == "night":
        threshold = int(security_cfg.get("night_person_threshold", 1))
    else:
        threshold = int(security_cfg.get("day_person_threshold", 1))
    return person_count >= threshold


def build_frame_grid(
    frames: list[np.ndarray],
    columns: int = 2,
    tile_width: int = 640,
    tile_height: int = 360,
) -> np.ndarray | None:
    if not frames:
        return None

    columns = max(1, columns)
    tiles = [cv2.resize(frame, (tile_width, tile_height)) for frame in frames]
    rows = ceil(len(tiles) / columns)

    blank_tile = np.zeros((tile_height, tile_width, 3), dtype=np.uint8)
    while len(tiles) < rows * columns:
        tiles.append(blank_tile.copy())

    row_images: list[np.ndarray] = []
    for row_index in range(rows):
        row_start = row_index * columns
        row_end = row_start + columns
        row_images.append(np.hstack(tiles[row_start:row_end]))

    return np.vstack(row_images)
