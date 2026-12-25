from __future__ import annotations
import os

if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()

os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")
from monitor.cli import parse_args, self_test
from collections import deque
import sys
import threading
import time
from pathlib import Path
from typing import Any
import cv2
import numpy as np

# On Windows, load ORT before Qt to avoid native DLL initialization conflicts.
from utils.onnx_engine import OnnxModel
from PyQt6.QtCore import QLockFile, QEvent, Qt, QTimer
from PyQt6.QtWidgets import QApplication, QMainWindow, QMessageBox
from utils.config_utils import load_yaml, resolve_path
from utils.inference_utils import scan_available_cameras, redact_stream_url
from monitor.common import (
    ClipFrame,
    _clamp,
    _configure_opencv_logging,
    SourceRuntime,
    AsyncInferenceResult,
)
from monitor.frame_queue import PendingFrames
from monitor.widgets import VideoTile, FullscreenVideoWindow
from monitor.models import ModelsMixin
from monitor.layout import LayoutMixin
from monitor.settings import SettingsMixin
from monitor.sources import SourcesMixin
from monitor.preview import PreviewMixin
from monitor.worker import WorkerMixin
from monitor.detection import DetectionMixin
from monitor.live import LiveMixin
from monitor.adaptive import AdaptiveMixin
from monitor.recordings import RecordingsMixin
from monitor.events import EventsMixin
from monitor.diagnostics import DiagnosticsMixin
from monitor.settings_apply import SettingsApplyMixin


class InferenceWindow(
    DiagnosticsMixin,
    SettingsApplyMixin,
    AdaptiveMixin,
    ModelsMixin,
    LayoutMixin,
    SettingsMixin,
    SourcesMixin,
    PreviewMixin,
    WorkerMixin,
    DetectionMixin,
    LiveMixin,
    RecordingsMixin,
    EventsMixin,
    QMainWindow,
):
    def __init__(self, config_path: str) -> None:
        super().__init__()
        # Capture, inference and recording already run concurrently.
        cv2.setNumThreads(1)
        self.config_path = resolve_path(config_path)
        self.config = load_yaml(self.config_path)

        self.app_root_dir = resolve_path("logs/app")
        self.app_settings_dir = self.app_root_dir / "settings"
        self.app_config_path = self.app_settings_dir / "config.yaml"
        self._load_app_config_overlay()
        self._init_quality_scheduler()
        self.sources_settings_path = self.app_settings_dir / "sources.yaml"
        self.sources = self._load_sources_config()
        self.source_by_name: dict[str, dict[str, Any]] = {}
        self._rebuild_source_lookup()

        self.model_cfg = dict(self.config.get("model", {}) or {})
        self.inference_cfg = dict(self.config.get("inference", {}) or {})
        self.security_cfg = dict(self.config.get("security", {}) or {})
        self.uniform_cfg = dict(self.config.get("uniform", {}) or {})
        self.runtime_cfg = dict(self.config.get("runtime", {}) or {})
        self.tracker_cfg = dict(self.config.get("tracker", {}) or {})
        self.events_cfg = dict(self.config.get("events", {}) or {})
        self.debug_cfg = dict(self.config.get("debug", {}) or {})
        self.runtime_cfg.setdefault("annotation_reference_height", 720)
        self.runtime_cfg.setdefault("annotation_label_font_scale", 0.48)
        self.runtime_cfg.setdefault("annotation_status_font_scale", 0.46)
        self.runtime_cfg.setdefault("annotation_min_resolution_scale", 0.45)
        self.runtime_cfg.setdefault("annotation_max_resolution_scale", 4.0)
        self.runtime_cfg.setdefault("camera_backend", "msmf")
        self.runtime_cfg.setdefault("detection_box_hold_sec", 0.5)
        self.debug_cfg.setdefault("enabled", False)
        self.debug_cfg.setdefault("console", True)
        self.debug_cfg.setdefault("profiling", True)
        self.debug_cfg.setdefault("profile_interval_sec", 5.0)
        self.console_logs_enabled = bool(self.runtime_cfg.get("console_logs", False))
        self.suppress_opencv_warnings = bool(self.runtime_cfg.get("suppress_opencv_warnings", True))
        self.auto_scan_cameras_on_startup = bool(self.runtime_cfg.get("auto_scan_cameras_on_startup", False))
        self.auto_start_live = bool(self.runtime_cfg.get("auto_start_live", True))
        self.debug_enabled = bool(self.debug_cfg.get("enabled", False))
        self.debug_console_enabled = bool(self.debug_cfg.get("console", True))
        self.debug_profiling_enabled = bool(self.debug_cfg.get("profiling", True))
        self.debug_profile_interval_sec = max(0.5, float(self.debug_cfg.get("profile_interval_sec", 5.0)))
        _configure_opencv_logging(silent=self.suppress_opencv_warnings)
        self.tracker_enabled = bool(self.tracker_cfg.get("enabled", True))
        self.model: OnnxModel | None = None
        self.model_reference = ""
        self.current_model_path: Path | None = None
        self.day_seg_model: OnnxModel | None = None
        self.day_seg_model_reference = ""
        self.current_day_seg_model_path: Path | None = None
        self.predict_kwargs: dict[str, Any] = {}
        self.day_seg_predict_kwargs: dict[str, Any] = {}
        self._last_saved_config_signature = ""

        self.runtimes: dict[str, SourceRuntime] = {}
        self.trackers: dict[str, Any] = {}
        self.tiles: dict[str, VideoTile] = {}
        self.zoom_levels: dict[str, float] = {}
        self.pan_offsets: dict[str, tuple[float, float]] = {}
        self.focused_source: str | None = None
        self.fullscreen_window: FullscreenVideoWindow | None = None

        self.live_running = False
        self.frame_interval_ms = int(self.runtime_cfg.get("frame_interval_ms", 16))
        self.view_target_fps = float(_clamp(float(self.runtime_cfg.get("view_target_fps", 60.0)), 1.0, 60.0))
        self.model_target_fps = max(0, int(round(float(self.runtime_cfg.get("model_target_fps", 0)))))
        self.loop_videos = bool(self.runtime_cfg.get("loop_videos", True))
        self.live_tile_spacing = max(0, int(self.runtime_cfg.get("live_tile_spacing", 4)))
        self.live_tile_header_visible = bool(self.runtime_cfg.get("show_live_tile_headers", True))
        self.camera_backend = str(self.runtime_cfg.get("camera_backend", "msmf")).strip().lower() or "msmf"
        self._detection_box_hold_sec = float(
            _clamp(float(self.runtime_cfg.get("detection_box_hold_sec", 0.5)), 0.0, 5.0)
        )
        self.annotation_reference_height = max(
            120.0, float(self.runtime_cfg.get("annotation_reference_height", 720.0))
        )
        self.annotation_label_font_scale = float(
            _clamp(float(self.runtime_cfg.get("annotation_label_font_scale", 0.48)), 0.20, 1.20)
        )
        self.annotation_status_font_scale = float(
            _clamp(float(self.runtime_cfg.get("annotation_status_font_scale", 0.46)), 0.20, 1.20)
        )
        self.annotation_min_resolution_scale = float(
            _clamp(float(self.runtime_cfg.get("annotation_min_resolution_scale", 0.45)), 0.10, 1.50)
        )
        self.annotation_max_resolution_scale = float(
            _clamp(float(self.runtime_cfg.get("annotation_max_resolution_scale", 4.0)), 1.0, 8.0)
        )
        # Always start with the navigation tabs visible, even if the previous session hid them.
        self.navigation_tabs_visible = True

        self._model_lock = threading.Lock()
        self._capture_lock = threading.RLock()
        self._infer_lock = threading.RLock()
        self._infer_stop_event = threading.Event()
        self._infer_has_work_event = threading.Event()
        self._infer_thread: threading.Thread | None = None
        self._infer_pending_frames = PendingFrames()
        self._infer_results: dict[str, AsyncInferenceResult] = {}
        self._infer_notices: deque[str] = deque(maxlen=500)
        self._tracker_warn_last_ts: dict[str, float] = {}
        self._debug_profile_lock = threading.Lock()
        self._debug_profile_stats: dict[str, dict[str, float]] = {}
        self._debug_uniform_samples_ms: list[float] = []
        self._debug_profile_last_flush_ts = time.perf_counter()
        self._ignore_mask_cache: dict[str, tuple[tuple[int, int], dict[str, Any], np.ndarray]] = {}
        self._event_writer_cond = threading.Condition()
        self._event_writer_queue: deque[tuple[str, int]] = deque()
        self._event_writer_latest_frames: dict[tuple[str, int], tuple[float, ClipFrame]] = {}
        self._event_writer_prebuffer_frames: dict[tuple[str, int], deque[tuple[float, ClipFrame]]] = {}
        self._event_writer_queued_keys: set[tuple[str, int]] = set()
        self._event_writer_inflight_keys: set[tuple[str, int]] = set()
        self._event_writer_stop = False
        self._event_writer_threads: list[threading.Thread] = []
        self._writer_pressure_count = 0
        self._writer_warning_ts = 0.0
        self._live_timer_interval_ms = int(max(1, self.frame_interval_ms))
        self._live_timer_last_adjust_ts = 0.0
        self.events_enabled = bool(self.events_cfg.get("enabled", True))
        self.events_min_visible_seconds = max(0.1, float(self.events_cfg.get("min_visible_seconds", 3.0)))
        self.events_cooldown_seconds = max(0.0, float(self.events_cfg.get("cooldown_seconds", 10.0)))
        self.events_linger_seconds = max(0.0, float(self.events_cfg.get("linger_seconds", 1.5)))
        self.events_min_person_count = max(1, int(self.events_cfg.get("min_person_count", 1)))
        self.events_clip_fps = max(1.0, float(self.events_cfg.get("clip_fps", 30.0)))
        self.events_prebuffer_seconds = max(0.0, float(self.events_cfg.get("prebuffer_seconds", 2.0)))
        self.events_save_annotated = bool(self.events_cfg.get("save_annotated_frame", True))
        self.events_once_per_streak = bool(self.events_cfg.get("once_per_streak", True))
        self.events_max_saved = max(0, int(self.events_cfg.get("max_saved_events", 300)))
        self.events_output_dir_raw = str(self.events_cfg.get("output_dir", "logs/app/events")).strip()
        self.events_output_dir = resolve_path(self.events_output_dir_raw or "logs/app/events")
        self.events_index_path = self.events_output_dir / "events_index.json"
        self.event_entries: list[dict[str, Any]] = []
        self._event_table_updating = False

        self._table_updating = False
        self._log_entries: deque[str] = deque(maxlen=5000)
        self._pending_log_lines: deque[str] = deque(maxlen=5000)
        self._log_flush_interval_ms = max(20, int(self.runtime_cfg.get("log_flush_interval_ms", 120)))
        self._log_flush_batch_size = max(1, int(self.runtime_cfg.get("log_flush_batch_size", 200)))
        self.settings_dirty = False
        self._settings_change_tracking_ready = False
        self._last_main_tab_index = 0
        self._suppress_main_tab_change_handler = False
        self._settings_tab_index = -1
        self.model_catalog: list[dict[str, Any]] = []
        self._source_table_min_visible_rows = 8
        self._source_table_max_visible_rows = 15

        self.recording_capture: cv2.VideoCapture | None = None
        self.recording_playing = False
        self.recording_frame_count = 0
        self.recording_fps = 25.0
        self.recording_duration_sec = 0.0
        self.recording_current_frame = 0
        self.recording_slider_internal = False
        self.recording_slider_user_drag = False
        self.recording_zoom = 1.0
        self.recording_pan_x = 0.0
        self.recording_pan_y = 0.0
        self._suppress_setting_autosave = True
        self._load_event_entries()

        self.live_timer = QTimer(self)
        self.live_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.live_timer.timeout.connect(self._tick_live)

        self.recording_timer = QTimer(self)
        self.recording_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.recording_timer.timeout.connect(self._tick_recording)

        self._log_flush_timer = QTimer(self)
        self._log_flush_timer.setSingleShot(True)
        self._log_flush_timer.timeout.connect(self._flush_logs_widget)

        self._load_model()
        self._build_ui()
        self._sync_runtimes_with_sources()
        self._rebuild_source_table()
        self._rebuild_live_layout()
        self._refresh_model_catalog()
        self._suppress_setting_autosave = False
        self._settings_change_tracking_ready = True
        self._clear_settings_dirty()

        self.logs_text.setMaximumBlockCount(5001)  # includes the trailing empty line
        self._start_event_writer_thread()
        self._log("Uruchomiono aplikację.")
        if self.auto_start_live:
            QTimer.singleShot(200, self._auto_start_live_if_possible)

    def _auto_start_live_if_possible(self) -> None:
        if self.live_running:
            return
        if not self._get_enabled_sources():
            self._log("Brak aktywnych źródeł. Automatyczny start pominięty.")
            return
        self.start_live()

    def eventFilter(self, watched: Any, event: Any) -> bool:  # noqa: ANN401
        if event.type() == QEvent.Type.Resize:
            if watched is self.live_scroll.viewport():
                self._rebuild_live_layout()
        return super().eventFilter(watched, event)

    def keyPressEvent(self, event: Any) -> None:  # noqa: ANN401
        if event.key() == Qt.Key.Key_Escape and self._is_fullscreen_visible():
            self._switch_to_grid_view()
            event.accept()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event: Any) -> None:  # noqa: ANN401
        if self.settings_dirty:
            answer = QMessageBox.question(
                self,
                "Niezapisane ustawienia",
                "Zapisać zmiany przed zamknięciem?",
                QMessageBox.StandardButton.Save
                | QMessageBox.StandardButton.Discard
                | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer == QMessageBox.StandardButton.Cancel or (
                answer == QMessageBox.StandardButton.Save and not self._commit_pending_settings()
            ):
                event.ignore()
                return
            if answer == QMessageBox.StandardButton.Discard:
                self._discard_pending_settings()
        self._close_fullscreen_source()
        self.stop_live()
        self._stop_inference_worker()
        self._stop_event_writer_thread()
        self._recording_pause()
        self._release_recording_capture()

        for runtime in self.runtimes.values():
            runtime.release()

        self._persist_config(show_message=False)
        self._log("Application closed.")
        super().closeEvent(event)


def main() -> int:
    if sys.argv[1:2] == ["--benchmark"]:
        from benchmark_monitor import main as benchmark
        del sys.argv[1]
        benchmark()
        return 0
    args = parse_args()
    if args.measure_pair:
        cv2.setNumThreads(1)
        return ModelsMixin._probe_model_pair(*args.measure_pair)
    if args.self_test:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        gpu_active = self_test(QApplication([sys.argv[0]]), InferenceWindow, args.check_model_pack, args.require_video_gpu, args.require_batch)
        return 3 if args.require_gpu and not gpu_active else 0
    if args.scan_cameras:
        runtime = load_yaml(args.config).get("runtime", {})
        cameras = scan_available_cameras(
            max_index=int(runtime.get("scan_max_index", 8)),
            preferred_backend=runtime.get("camera_backend", "msmf"),
        )
        if sys.stdout is None:
            app = QApplication([sys.argv[0]])
            QMessageBox.information(None, "Dostępne kamery", str(cameras))
        else:
            print("[camera] Available indexes:", cameras)
        return 0

    app = QApplication(sys.argv)
    try:
        root = resolve_path("logs/app")
        root.mkdir(parents=True, exist_ok=True)
        lock = QLockFile(str(root / "monitor.lock"))
        if not lock.tryLock(0):
            raise RuntimeError("Profil jest już otwarty lub nie można zapisać blokady w " + str(root))
        window = InferenceWindow(args.config)
    except Exception as exc:
        QMessageBox.critical(None, "Błąd uruchamiania", redact_stream_url(str(exc)))
        return 1
    if window.runtime_cfg.get("start_fullscreen", False):
        window.showFullScreen()
    elif window.runtime_cfg.get("start_maximized", True):
        window.showMaximized()
    else:
        window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
