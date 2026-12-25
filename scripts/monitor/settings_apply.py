"""Translate controls into runtime settings and persist the portable profile."""

from __future__ import annotations

import hashlib
import json
from typing import Any
from PyQt6.QtWidgets import QMessageBox
from utils.config_utils import resolve_path, save_yaml
from utils.inference_utils import redact_stream_url
from monitor.adaptive import portable_model_config
from monitor.common import (
    UNIFORM_TOP_DEFAULT,
    UNIFORM_BOTTOM_DEFAULT,
    _normalize_hex_color,
    _uniform_color_tolerance,
)


class SettingsApplyMixin:
    def _pick_camera_color(self, section: str) -> None:
        from monitor.color_picker import pick_uniform_color

        color = pick_uniform_color(self, section)
        if color:
            if section == "top":
                self._selected_uniform_top_color = color
            else:
                self._selected_uniform_bottom_color = color
            self._sync_uniform_preview()
            self._on_setting_changed()

    def _read_settings_controls(self) -> None:
        self.security_cfg["mode"] = self.security_mode_combo.currentData()
        self.security_cfg["night_start_hour"] = int(self.night_start_spin.value())
        self.security_cfg["night_end_hour"] = int(self.night_end_spin.value())
        self.security_cfg["day_person_threshold"] = int(self.day_threshold_spin.value())
        self.security_cfg["night_person_threshold"] = int(self.night_threshold_spin.value())

        self.inference_cfg["model_selection"] = self.model_selection_mode_combo.currentData()
        self.inference_cfg["device"] = self.device_combo.currentData()
        self.inference_cfg["device_id"] = self.device_id_spin.value()
        self.inference_cfg["conf"] = float(self.conf_spin.value())
        self.inference_cfg["max_det"] = int(self.max_det_spin.value())
        current_model_selection = self._current_yolo_model_selection()
        selected_model_name = current_model_selection["model_name"]
        selected_model_path = current_model_selection["selected_model_path"]
        if selected_model_name:
            self.model_cfg["name"] = selected_model_name
        self.model_cfg["selected_model_path"] = selected_model_path

        day_seg_selection = self._current_day_seg_model_selection()
        day_seg_cfg = self._day_segmentation_model_cfg()
        if day_seg_selection["model_name"]:
            day_seg_cfg["name"] = day_seg_selection["model_name"]
        day_seg_cfg["selected_model_path"] = day_seg_selection["selected_model_path"]
        day_seg_cfg["enabled"] = bool(self.uniform_enabled_checkbox.isChecked())
        self.model_cfg["day_segmentation"] = dict(day_seg_cfg)

        self.runtime_cfg["start_maximized"] = bool(self.start_maximized_checkbox.isChecked())
        self.runtime_cfg["loop_videos"] = bool(self.loop_videos)
        self.runtime_cfg["frame_interval_ms"] = int(self.frame_interval_ms)
        self.runtime_cfg["view_target_fps"] = float(self.view_target_fps)
        self.runtime_cfg["model_target_fps"] = int(self.model_target_fps_spin.value())
        self.runtime_cfg["live_tile_spacing"] = int(self.live_tile_spacing)
        self.runtime_cfg["show_live_tile_headers"] = bool(self.live_tile_header_visible)
        self.runtime_cfg["show_navigation_tabs"] = bool(self.navigation_tabs_visible)
        self.runtime_cfg["console_logs"] = bool(self.console_logs_enabled)
        self.runtime_cfg["suppress_opencv_warnings"] = bool(self.suppress_opencv_warnings)
        self.runtime_cfg["camera_backend"] = str(
            getattr(self, "camera_backend", self.runtime_cfg.get("camera_backend", "msmf"))
        )
        self.runtime_cfg["detection_box_hold_sec"] = float(self._detection_box_hold_sec)
        self.runtime_cfg["auto_scan_cameras_on_startup"] = bool(self.auto_scan_cameras_on_startup)
        self.runtime_cfg["auto_start_live"] = bool(self.auto_start_live)

        self.uniform_cfg["enabled"] = bool(self.uniform_enabled_checkbox.isChecked())
        self.uniform_cfg["top_color"] = _normalize_hex_color(
            getattr(
                self, "_selected_uniform_top_color", self.uniform_cfg.get("top_color", UNIFORM_TOP_DEFAULT)
            ),
            UNIFORM_TOP_DEFAULT,
        )
        self.uniform_cfg["bottom_color"] = _normalize_hex_color(
            getattr(
                self,
                "_selected_uniform_bottom_color",
                self.uniform_cfg.get("bottom_color", UNIFORM_BOTTOM_DEFAULT),
            ),
            UNIFORM_BOTTOM_DEFAULT,
        )
        self.uniform_cfg["color_tolerance"] = _uniform_color_tolerance(self.uniform_tolerance_spin.value())
        self.uniform_cfg["min_mask_pixels"] = int(self.uniform_min_pixels_spin.value())
        self.uniform_cfg["partial_hold_seconds"] = float(self.uniform_partial_hold_spin.value())

        self.events_cfg["enabled"] = bool(self.events_enabled_checkbox.isChecked())
        self.events_cfg["min_visible_seconds"] = float(self.events_min_visible_spin.value())
        self.events_cfg["cooldown_seconds"] = float(self.events_cooldown_spin.value())
        self.events_cfg["linger_seconds"] = float(self.events_linger_spin.value())
        self.events_cfg["min_person_count"] = int(self.events_min_person_spin.value())
        self.events_cfg["clip_fps"] = int(self.events_clip_fps_spin.value())
        self.events_cfg["prebuffer_seconds"] = float(self.events_prebuffer_spin.value())
        self.events_cfg["max_saved_events"] = int(self.events_max_saved_spin.value())
        self.events_cfg["save_annotated_frame"] = bool(self.events_save_annotated_checkbox.isChecked())
        self.events_cfg["once_per_streak"] = bool(self.events_once_per_streak_checkbox.isChecked())
        output_dir_raw = self.events_output_dir_edit.text().strip() or "logs/app/events"
        self.events_cfg["output_dir"] = output_dir_raw

    def _activate_recording_settings(self) -> None:
        previous_output_dir = self.events_output_dir
        previous_output_raw = self.events_output_dir_raw
        output_dir_raw = self.events_cfg["output_dir"]

        self.events_enabled = bool(self.events_cfg["enabled"])
        self.events_min_visible_seconds = max(0.1, float(self.events_cfg["min_visible_seconds"]))
        self.events_cooldown_seconds = max(0.0, float(self.events_cfg["cooldown_seconds"]))
        self.events_linger_seconds = max(0.0, float(self.events_cfg["linger_seconds"]))
        self.events_min_person_count = max(1, int(self.events_cfg["min_person_count"]))
        self.events_clip_fps = max(1.0, float(self.events_cfg["clip_fps"]))
        self.events_prebuffer_seconds = max(0.0, float(self.events_cfg["prebuffer_seconds"]))
        self.events_max_saved = max(0, int(self.events_cfg["max_saved_events"]))
        self.events_save_annotated = bool(self.events_cfg["save_annotated_frame"])
        self.events_once_per_streak = bool(self.events_cfg["once_per_streak"])
        self.events_output_dir_raw = output_dir_raw
        self.events_output_dir = resolve_path(output_dir_raw)
        self.events_index_path = self.events_output_dir / "events_index.json"

        output_changed = (
            previous_output_raw != self.events_output_dir_raw
            or previous_output_dir.resolve() != self.events_output_dir.resolve()
        )
        if output_changed:
            self._load_event_entries()
        else:
            if self._enforce_event_retention_limit():
                self._save_event_entries_index()
            if hasattr(self, "events_table"):
                self._refresh_events_table()

    def _persist_config(
        self,
        *,
        show_message: bool,
        previous_settings: dict[str, dict[str, Any]] | None = None,
    ) -> bool:
        if previous_settings is None:
            previous_settings = self._snapshot_settings_state()
        self.runtime_cfg["show_live_tile_headers"] = self.live_tile_header_visible
        self.runtime_cfg["show_navigation_tabs"] = self.navigation_tabs_visible
        current_settings = self._snapshot_settings_state()
        setting_changes = self._collect_setting_changes(previous_settings, current_settings)

        candidate = dict(self.config)
        candidate["model"] = portable_model_config(self.model_cfg, self.inference_cfg)
        candidate["inference"] = dict(self.inference_cfg)
        candidate["tracker"] = dict(self.tracker_cfg)
        candidate["security"] = dict(self.security_cfg)
        candidate["uniform"] = dict(self.uniform_cfg)
        candidate["events"] = dict(self.events_cfg)
        candidate["runtime"] = dict(self.runtime_cfg)
        candidate["debug"] = dict(self.debug_cfg)
        candidate.pop("sources", None)

        config_signature = json.dumps(candidate, sort_keys=True, ensure_ascii=True, default=str)
        config_changed = config_signature != self._last_saved_config_signature

        try:
            # Source URLs are encrypted on write. Compare the in-memory values
            # before encryption without keeping another copy of credentials.
            source_key = (self.sources_settings_path, hashlib.sha256(
                json.dumps(self.sources, sort_keys=True, default=str).encode("utf-8")
            ).digest())
            if (show_message or source_key != getattr(self, "_saved_source_key", None)
                    or not self.sources_settings_path.is_file()):
                self._save_sources_config()
                self._saved_source_key = source_key
            if (show_message or config_changed or self.app_config_path != getattr(self, "_saved_app_path", None)
                    or not self.app_config_path.is_file()):
                save_yaml(self.app_config_path, candidate)
                self._saved_app_path = self.app_config_path
        except (OSError, ValueError) as exc:
            message = redact_stream_url(str(exc))
            self._log(f"[warn] Settings could not be saved: {message}")
            QMessageBox.warning(self, "Błąd zapisu ustawień", message)
            return False

        self.config = candidate
        self._last_saved_config_signature = config_signature
        if config_changed:
            self._log(f"Zapisano konfigurację: {self.app_config_path} (źródła: {self.sources_settings_path})")
            if setting_changes:
                self._log("Zmiany ustawień:")
                for change in setting_changes:
                    self._log(f"  - {change}")

        if show_message:
            QMessageBox.information(
                self,
                "Konfiguracja",
                f"Zapisano ustawienia:\n{self.app_config_path}\nZapisano źródła:\n{self.sources_settings_path}",
            )

        return True
