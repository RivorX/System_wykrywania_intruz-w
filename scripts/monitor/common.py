from __future__ import annotations
from collections import deque
from concurrent.futures import Future
import math
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
import cv2
from monitor.capture_service import RemoteCapture
from monitor.video_writer import EventWriter
from monitor.uniform_history import UniformHistory
import numpy as np


from utils.config_utils import PROJECT_ROOT

EVENT_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
EVENT_VIDEO_SUFFIXES = {".mp4", ".avi", ".mkv", ".mov", ".wmv", ".m4v"}
DEFAULT_DAY_SEG_MODEL_NAME = "yolo26n-seg.onnx"
UNIFORM_TOP_DEFAULT = "#2F5FA8"
UNIFORM_BOTTOM_DEFAULT = "#1F2430"
UNIFORM_COLOR_TOLERANCE_DEFAULT = 42.0
UNIFORM_COLOR_TOLERANCE_MIN = 0.0
UNIFORM_COLOR_TOLERANCE_MAX = 100.0
UNIFORM_MIN_MASK_PIXELS_DEFAULT = 180


@dataclass
class PersonDetection:
    x1: int
    y1: int
    x2: int
    y2: int
    conf: float
    track_id: int | None = None
    is_intruder: bool = False
    uniform_match: bool | None = None
    upper_match: bool | None = None
    lower_match: bool | None = None
    upper_color_hex: str = ""
    lower_color_hex: str = ""
    has_segmentation: bool = False
    label: str = ""
    visible_section_count: int = 0
    held: bool = False
    outline: tuple[np.ndarray, ...] = field(default=(), compare=False, repr=False)
    upper_support: float | None = None
    lower_support: float | None = None
    uniform_ambiguous: bool = False
    uniform_reference: tuple[int, int] | None = None
    uniform_span: tuple[int, int] | None = None
    uniform_partial: bool = False
    uniform_inferred: bool = False
    track_reliable: bool = False


@dataclass(frozen=True)
class PendingAnnotation:
    """Lazy annotated frame over an immutable, retained capture snapshot."""
    frame: np.ndarray = field(repr=False, compare=False)
    renderer: Callable[..., np.ndarray] = field(repr=False, compare=False)
    options: tuple[tuple[str, Any], ...] = field(repr=False, compare=False)

    @classmethod
    def capture(
        cls, frame: np.ndarray, renderer: Callable[..., np.ndarray], **options: Any
    ) -> PendingAnnotation:
        # Capture arrays have stable ownership: capture readers publish a new
        # ndarray per frame and never mutate a published frame. Snapshot the
        # option mapping so queued clip work cannot observe later UI state.
        snapshot = dict(options)
        if "boxes" in snapshot and snapshot["boxes"] is not None:
            snapshot["boxes"] = tuple(snapshot["boxes"])
        return cls(frame, renderer, tuple(snapshot.items()))

    @property
    def shape(self) -> tuple[int, ...]:
        return self.frame.shape

    @property
    def nbytes(self) -> int:
        return int(self.frame.nbytes)

    def render(self) -> np.ndarray:
        return self.renderer(self.frame, **dict(self.options))


ClipFrame = np.ndarray | PendingAnnotation


def _normalize_hex_color(value: Any, fallback: str) -> str:
    raw = str(value or "").strip().lstrip("#")
    if len(raw) != 6:
        return fallback.upper()
    try:
        int(raw, 16)
    except Exception:  # noqa: BLE001
        return fallback.upper()
    return f"#{raw.upper()}"


def _hex_to_bgr(value: str) -> tuple[int, int, int]:
    normalized = _normalize_hex_color(value, "#000000")
    red = int(normalized[1:3], 16)
    green = int(normalized[3:5], 16)
    blue = int(normalized[5:7], 16)
    return blue, green, red


def _bgr_to_hex(color: tuple[int, int, int] | np.ndarray) -> str:
    blue, green, red = [int(max(0, min(255, channel))) for channel in color]
    return f"#{red:02X}{green:02X}{blue:02X}"


def _compute_region_color(
    frame: np.ndarray,
    mask: np.ndarray,
    y_start: int,
    y_end: int,
    *,
    center_band_fraction: float = 1.0,
) -> tuple[str, int] | None:
    if frame.ndim != 3 or mask.ndim != 2:
        return None
    height = frame.shape[0]
    y1 = max(0, min(height, int(y_start)))
    y2 = max(y1, min(height, int(y_end)))
    if y2 <= y1:
        return None
    region_mask = mask[y1:y2] > 0
    # Compute percentiles from column counts. Avoid creating and sorting one
    # column index per foreground pixel twice for every garment.
    band_fraction = _clamp(float(center_band_fraction), 0.2, 1.0)
    if band_fraction < 0.999 and region_mask.size:
        cumulative = np.cumsum(np.count_nonzero(region_mask, axis=0))
        count = int(cumulative[-1])
        if count >= 16:
            trim = (1.0 - band_fraction) * 0.5

            def percentile(fraction: float) -> int:
                rank = (count - 1) * fraction
                lower = int(rank)
                start = int(cumulative.searchsorted(lower, side="right"))
                if lower == rank:
                    return start
                end = int(cumulative.searchsorted(lower + 1, side="right"))
                return int(start + (end - start) * (rank - lower))

            left, right = percentile(trim), percentile(1 - trim)
            if right > left:
                region_mask[:, :left] = False
                region_mask[:, right + 1 :] = False
    region_pixels = frame[y1:y2, :, :][region_mask]
    if region_pixels.size == 0:
        return None
    median_color = np.median(region_pixels, axis=0)
    color = tuple(int(max(0, min(255, round(float(channel))))) for channel in median_color)
    return _bgr_to_hex(color), int(region_pixels.shape[0])


def _mask_row_percentile_bounds(
    mask: np.ndarray, detection: PersonDetection | None = None, offset_y: int = 0,
) -> tuple[int, int, int, int] | None:
    if getattr(mask, "ndim", 0) != 2 or mask.size == 0:
        return None
    row_counts = np.count_nonzero(mask, axis=1)
    total = int(row_counts.sum())
    if total <= 0:
        return None

    cumulative = np.cumsum(row_counts, dtype=np.int64)

    # Anchor to the foreground height, trimming isolated noise at both ends.
    # Pixel-mass quantiles alone move the waist when arms or legs spread.
    first = int(cumulative.searchsorted(total // 100 + 1))
    last = int(cumulative.searchsorted(total - total // 100))
    start, stop = first, last + 1
    height = stop - start
    if detection is not None:
        detection.uniform_span = (offset_y + first, offset_y + stop)
        reference = detection.uniform_reference
        if reference is not None and height * 100 < 84 * (reference[1] - reference[0]):
            # A shortened silhouette must not turn a shirt into two garments.
            # Align the intact end, then intersect both bands with visible rows.
            detection.uniform_partial = True
            height = reference[1] - reference[0]
            if abs(offset_y + first - reference[0]) > abs(offset_y + stop - reference[1]):
                start = stop - height
    # Leave space for the head, waist/belt and shoes. Keep the integer
    # rounding identical to uniform_kernel.cpp, including on small crops.
    return tuple(max(first, min(stop, start + height * pct // 100)) for pct in (19, 46, 55, 87))


def _clip_box_to_frame(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    frame_shape: tuple[int, ...],
) -> tuple[int, int, int, int] | None:
    if len(frame_shape) < 2:
        return None
    frame_h = int(frame_shape[0])
    frame_w = int(frame_shape[1])
    left = max(0, min(frame_w, int(x1)))
    top = max(0, min(frame_h, int(y1)))
    right = max(left, min(frame_w, int(x2)))
    bottom = max(top, min(frame_h, int(y2)))
    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def _extract_mask_roi_for_detection(
    seg_mask: np.ndarray | None,
    detection: PersonDetection,
    frame_shape: tuple[int, ...],
) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    if seg_mask is None or getattr(seg_mask, "ndim", 0) != 2:
        return None

    clipped = _clip_box_to_frame(detection.x1, detection.y1, detection.x2, detection.y2, frame_shape)
    if clipped is None:
        return None
    x1, y1, x2, y2 = clipped

    mask_h, mask_w = seg_mask.shape[:2]
    frame_h = max(1, int(frame_shape[0]))
    frame_w = max(1, int(frame_shape[1]))
    scale_x = float(mask_w) / float(frame_w)
    scale_y = float(mask_h) / float(frame_h)

    mx1 = max(0, min(mask_w, int(math.floor(x1 * scale_x))))
    my1 = max(0, min(mask_h, int(math.floor(y1 * scale_y))))
    mx2 = max(mx1 + 1, min(mask_w, int(math.ceil(x2 * scale_x))))
    my2 = max(my1 + 1, min(mask_h, int(math.ceil(y2 * scale_y))))
    if mx2 <= mx1 or my2 <= my1:
        return None

    roi_mask = seg_mask[my1:my2, mx1:mx2]
    if roi_mask.size == 0:
        return None

    if roi_mask.dtype == np.bool_:
        roi_mask = roi_mask.view(np.uint8)

    target_w = max(1, x2 - x1)
    target_h = max(1, y2 - y1)
    if roi_mask.shape[1] != target_w or roi_mask.shape[0] != target_h:
        try:
            roi_mask = cv2.resize(roi_mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
        except Exception:  # noqa: BLE001
            return None

    if roi_mask.dtype == np.bool_:
        roi_mask = roi_mask.astype(np.uint8) * 255
    elif roi_mask.dtype != np.uint8:
        roi_mask = roi_mask > 0.5 if np.issubdtype(roi_mask.dtype, np.floating) else roi_mask > 0
        roi_mask = roi_mask.astype(np.uint8) * 255
    else:
        roi_mask = cv2.compare(roi_mask, 0, cv2.CMP_GT)
    roi_mask = np.ascontiguousarray(roi_mask)
    if not np.any(roi_mask):
        return None
    return roi_mask, clipped


def _build_day_segmentation_cfg(model_cfg: dict[str, Any]) -> dict[str, Any]:
    base_dir = str(model_cfg.get("local_weights_dir", "models/base"))
    raw_cfg = model_cfg.get("day_segmentation", {}) or {}
    seg_cfg = dict(raw_cfg) if isinstance(raw_cfg, dict) else {}
    seg_cfg.setdefault("enabled", True)
    seg_cfg.setdefault("name", DEFAULT_DAY_SEG_MODEL_NAME)
    seg_cfg.setdefault("local_weights_dir", base_dir)
    seg_cfg.setdefault("selected_model_path", "")
    return seg_cfg


def _safe_name(raw_name: str, fallback: str) -> str:
    candidate = str(raw_name or "").strip()
    if candidate:
        return candidate
    return fallback


def _ensure_unique_name(existing: set[str], base_name: str) -> str:
    if base_name not in existing:
        return base_name
    index = 2
    while True:
        candidate = f"{base_name}_{index}"
        if candidate not in existing:
            return candidate
        index += 1


def _safe_file_part(value: str, fallback: str = "source") -> str:
    raw = str(value or "").strip()
    if not raw:
        return fallback
    allowed = []
    for ch in raw:
        if ch.isalnum() or ch in {"-", "_"}:
            allowed.append(ch)
        else:
            allowed.append("_")
    cleaned = "".join(allowed).strip("_")
    return cleaned or fallback


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def _uniform_color_tolerance(value: Any) -> float:
    try:
        raw = float(value)
    except Exception:  # noqa: BLE001
        raw = UNIFORM_COLOR_TOLERANCE_DEFAULT
    return float(_clamp(raw, UNIFORM_COLOR_TOLERANCE_MIN, UNIFORM_COLOR_TOLERANCE_MAX))


def _ema(previous: float, value: float, alpha: float) -> float:
    if previous <= 0.0:
        return value
    return previous + alpha * (value - previous)


def _quantize_fps(value: float, step: float = 0.5) -> float:
    if value <= 0.0:
        return 0.0
    safe_step = max(0.1, float(step))
    return round(value / safe_step) * safe_step


def _to_relative_or_abs(path_value: Path) -> str:
    try:
        return str(path_value.resolve().relative_to(PROJECT_ROOT.resolve()))
    except Exception:  # noqa: BLE001
        return str(path_value.resolve())


def _scaled_annotation_style(
    frame: np.ndarray,
    *,
    reference_height: float = 720.0,
    label_font_base: float = 0.48,
    status_font_base: float = 0.46,
    min_scale: float = 0.45,
    max_scale: float = 4.0,
) -> dict[str, float | int]:
    frame_h = max(1, int(frame.shape[0]) if getattr(frame, "ndim", 0) >= 2 else 720)
    reference = max(120.0, float(reference_height))
    resolution_scale = float(_clamp(frame_h / reference, float(min_scale), float(max_scale)))
    label_font_scale = float(_clamp(float(label_font_base) * resolution_scale, 0.18, 2.4))
    status_font_scale = float(_clamp(float(status_font_base) * resolution_scale, 0.18, 2.2))
    text_thickness = max(1, int(round(1.25 * resolution_scale)))
    box_thickness = max(1, int(round(1.75 * resolution_scale)))
    pad_x = max(3, int(round(4.0 * resolution_scale)))
    pad_y = max(2, int(round(3.0 * resolution_scale)))
    gap = max(3, int(round(6.0 * resolution_scale)))
    status_x = max(4, int(round(10.0 * resolution_scale)))
    status_y = max(14, int(round(24.0 * resolution_scale)))
    return {
        "label_font_scale": label_font_scale,
        "status_font_scale": status_font_scale,
        "text_thickness": text_thickness,
        "box_thickness": box_thickness,
        "pad_x": pad_x,
        "pad_y": pad_y,
        "gap": gap,
        "status_x": status_x,
        "status_y": status_y,
    }


def _format_seconds(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    minutes, rest = divmod(round(seconds * 100), 6000)
    sec, hundredths = divmod(rest, 100)
    return f"{minutes:02d}:{sec:02d},{hundredths:02d}"


def _configure_opencv_logging(*, silent: bool) -> None:
    target_name = "SILENT" if silent else "ERROR"
    os.environ["OPENCV_LOG_LEVEL"] = target_name

    # OpenCV Python API differs by version, so try both interfaces.
    level_name = "LOG_LEVEL_SILENT" if silent else "LOG_LEVEL_ERROR"
    level_numeric = 0 if silent else 2

    try:
        if hasattr(cv2, level_name):
            level_numeric = int(getattr(cv2, level_name))
    except Exception:  # noqa: BLE001
        pass

    try:
        utils_logging = getattr(getattr(cv2, "utils", None), "logging", None)
        if utils_logging is not None and hasattr(utils_logging, "setLogLevel"):
            if hasattr(utils_logging, level_name):
                level_numeric = int(getattr(utils_logging, level_name))
            utils_logging.setLogLevel(level_numeric)
    except Exception:  # noqa: BLE001
        pass

    try:
        if hasattr(cv2, "setLogLevel"):
            cv2.setLogLevel(level_numeric)
    except Exception:  # noqa: BLE001
        pass


@dataclass
class SourceRuntime:
    source: dict[str, Any]
    capture: cv2.VideoCapture | RemoteCapture | None = None
    capture_open_future: Future | None = None
    capture_retry_delay: float = 1.0
    decoder_failures: int = 0
    decoder_cpu_until: float = 0.0
    capture_retry_after_ts: float = 0.0
    capture_eof: bool = False
    status: str = "idle"
    fps: float = 0.0
    infer_fps: float = 0.0
    result_times: deque[float] = field(default_factory=lambda: deque(maxlen=120))
    last_tick_ts: float = 0.0
    last_infer_ts: float = 0.0
    frame_ts: float = 0.0
    evidence_ts: float = 0.0
    event_last_visibility_infer_ts: float = 0.0
    next_infer_ts: float = 0.0
    analysis_epoch: object = field(default_factory=object)
    inference_error: str = ""
    replaced_frames: int = 0
    inference_turn: int = 0
    source_fps: float = 0.0
    last_capture_frame_ts: float = 0.0
    playback_interval_sec: float = 0.0
    last_frame_due_ts: float = 0.0
    ui_fps: float = 0.0
    smoothed_source_fps: float = 0.0
    smoothed_view_fps: float = 0.0
    smoothed_infer_fps: float = 0.0
    display_source_fps: float = 0.0
    display_view_fps: float = 0.0
    display_infer_fps: float = 0.0
    last_meta_fps_update_ts: float = 0.0
    last_render_ts: float = 0.0
    person_count: int = 0
    intruder_count: int = 0
    alert: bool = False
    mode: str = "day"
    last_boxes: list[PersonDetection] | None = None
    grid_paths: tuple | None = field(default=None, repr=False, compare=False)
    grid_pixels: np.ndarray | None = field(default=None, repr=False, compare=False)
    detection_box_memory: list[tuple[PersonDetection, float]] = field(default_factory=list)
    uniform_history: UniformHistory | None = field(default=None, repr=False, compare=False)
    last_input: np.ndarray | None = None
    last_output: np.ndarray | None = None
    capture_reader_thread: threading.Thread | None = None
    capture_reader_stop_event: threading.Event | None = None
    capture_latest_frame: np.ndarray | None = None
    capture_latest_seq: int = 0
    capture_last_consumed_seq: int = 0
    last_decorated_capture_seq: int = 0
    last_decorated_infer_ts: float = 0.0
    no_frame_refresh_needed: bool = True
    person_visible_since_ts: float = 0.0
    person_visible_duration_sec: float = 0.0
    last_event_capture_ts: float = 0.0
    event_saved_in_streak: bool = False
    event_clip_started_wall_ts: float = 0.0
    event_last_seen_ts: float = 0.0
    event_max_person_count: int = 0
    event_max_intruder_count: int = 0
    event_clip_temp_path: Path | None = None
    event_clip_writer: EventWriter | None = None
    event_clip_frame_size: tuple[int, int] | None = None
    event_clip_last_enqueue_ts: float = 0.0
    event_prebuffer_frames: deque[tuple[float, ClipFrame]] = field(default_factory=deque)
    event_prebuffer_bytes: int = 0
    event_prebuffer_last_store_ts: float = 0.0
    event_clip_generation: int = 0
    event_writer_overruns: int = 0
    camera_settings_rejected: bool = False

    def reset_analysis(self) -> None:
        self.analysis_epoch = object()
        self.inference_turn = 0
        self.result_times.clear()
        self.last_infer_ts = self.evidence_ts = self.next_infer_ts = 0.0
        self.last_decorated_infer_ts = self.event_last_visibility_infer_ts = 0.0
        self.infer_fps = self.smoothed_infer_fps = self.display_infer_fps = 0.0
        self.person_count = self.intruder_count = 0
        self.alert = False
        self.last_boxes = []
        self.grid_paths = None
        self.grid_pixels = None
        self.detection_box_memory.clear()
        self.uniform_history = None
        self.inference_error = ""
        self.last_output = None

    def release(self) -> None:
        self.reset_analysis()
        self.frame_ts = 0.0
        if self.capture_open_future is not None:
            if not self.capture_open_future.cancel():
                def discard_opened(future):
                    if not future.cancelled() and future.exception() is None:
                        handle = future.result()
                        if handle is not None:
                            handle.release()
                self.capture_open_future.add_done_callback(discard_opened)
            self.capture_open_future = None
        self.capture_eof = False
        self.capture_retry_after_ts = 0.0
        self.capture_retry_delay = 1.0
        self.decoder_failures = self.decoder_cpu_until = 0
        if self.capture_reader_stop_event is not None:
            self.capture_reader_stop_event.set()

        if self.capture_reader_thread is not None and self.capture_reader_thread.is_alive():
            self.capture_reader_thread.join(timeout=1.5)

        # Never release a native handle while FFmpeg is still inside read().
        # A detached reader retains the last reference until its read returns.
        if self.capture_reader_thread and self.capture_reader_thread.is_alive():
            self.capture = None
        if self.capture is not None:
            try:
                self.capture.release()
            except Exception:  # noqa: BLE001
                pass
            self.capture = None

        self.capture_reader_thread = None
        self.capture_reader_stop_event = None
        self.last_input = None
        self.capture_latest_frame = None
        self.capture_latest_seq = 0
        self.capture_last_consumed_seq = 0
        if self.event_clip_writer is not None:
            try:
                self.event_clip_writer.release()
            except Exception:  # noqa: BLE001
                pass
        if self.event_clip_temp_path is not None:
            try:
                if self.event_clip_temp_path.exists():
                    self.event_clip_temp_path.unlink()
            except Exception:  # noqa: BLE001
                pass
        self.event_clip_writer = None
        self.event_clip_temp_path = None
        self.event_clip_frame_size = None
        self.event_clip_last_enqueue_ts = 0.0
        self.event_prebuffer_frames.clear()
        self.event_prebuffer_bytes = 0
        self.event_prebuffer_last_store_ts = 0.0
        self.event_clip_started_wall_ts = 0.0
        self.event_max_person_count = 0
        self.event_max_intruder_count = 0


@dataclass(frozen=True)
class InferenceFrame:
    image: np.ndarray
    mask: np.ndarray | None
    epoch: object
    captured: float
    mode: str


@dataclass(frozen=True)
class AsyncInferenceResult:
    epoch: object
    captured: float
    infer_ts: float
    person_count: int
    intruder_count: int
    mode: str
    alert: bool
    boxes: list[PersonDetection]
    error: str = ""
