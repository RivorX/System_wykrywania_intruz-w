from __future__ import annotations

from pathlib import Path
from typing import Any

from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import QColorDialog, QComboBox, QPushButton
from utils.config_utils import resolve_path
from monitor.common import (
    DEFAULT_DAY_SEG_MODEL_NAME,
    UNIFORM_TOP_DEFAULT,
    UNIFORM_BOTTOM_DEFAULT,
    _normalize_hex_color,
    _to_relative_or_abs,
)


class SettingsModelMixin:
    def _build_model_selection(self, entry: dict[str, Any]) -> dict[str, str]:
        model_name = str(entry.get("model_name", entry.get("name", ""))).strip()
        selected_model_path = ""
        try:
            path_value = Path(entry.get("path", ""))
            if path_value.exists():
                selected_model_path = _to_relative_or_abs(path_value.resolve())
        except Exception:  # noqa: BLE001
            selected_model_path = str(entry.get("path_display", "")).strip()
        return {
            "model_name": model_name,
            "selected_model_path": selected_model_path,
        }

    def _entry_is_segmentation_model(self, entry: dict[str, Any]) -> bool:
        model_name = str(entry.get("model_name", entry.get("name", ""))).strip().lower()
        task_name = str(entry.get("task", "")).strip().lower()
        return model_name.endswith("-seg.onnx") or task_name in {"segment", "seg"}

    def _current_yolo_model_selection(self) -> dict[str, str]:
        data_value = self.yolo_model_combo.currentData()
        if isinstance(data_value, dict):
            return {
                "model_name": str(data_value.get("model_name", "")).strip(),
                "selected_model_path": str(data_value.get("selected_model_path", "")).strip(),
            }
        return {
            "model_name": str(self.model_cfg.get("name", "")).strip(),
            "selected_model_path": str(self.model_cfg.get("selected_model_path", "")).strip(),
        }

    def _current_day_seg_model_selection(self) -> dict[str, str]:
        seg_cfg = self._day_segmentation_model_cfg()
        if hasattr(self, "yolo_day_seg_model_combo") and self.yolo_day_seg_model_combo is not None:
            data_value = self.yolo_day_seg_model_combo.currentData()
            if isinstance(data_value, dict):
                return {
                    "model_name": str(data_value.get("model_name", "")).strip(),
                    "selected_model_path": str(data_value.get("selected_model_path", "")).strip(),
                }
        return {
            "model_name": str(seg_cfg.get("name", DEFAULT_DAY_SEG_MODEL_NAME)).strip(),
            "selected_model_path": str(seg_cfg.get("selected_model_path", "")).strip(),
        }

    def _populate_model_combo(self, combo: QComboBox, segmentation: bool) -> None:
        was_blocked = combo.blockSignals(True)
        try:
            combo.clear()
            for entry in self.model_catalog:
                if self._entry_is_segmentation_model(entry) == segmentation:
                    combo.addItem(entry["name"], self._build_model_selection(entry))
            if not combo.count():
                combo.setPlaceholderText("Brak lokalnego modelu ONNX")
        finally:
            combo.blockSignals(was_blocked)

    def _populate_yolo_model_combo(self) -> None:
        selection = self._current_yolo_model_selection()
        self._populate_model_combo(self.yolo_model_combo, False)
        self._set_model_combo_value(selection)

    def _populate_day_seg_model_combo(self) -> None:
        selection = self._current_day_seg_model_selection()
        self._populate_model_combo(self.yolo_day_seg_model_combo, True)
        self._set_day_seg_model_combo_value(selection)

    def _set_model_combo_value(self, selection: dict[str, str] | str) -> None:
        if isinstance(selection, str):
            target_model_name = str(selection).strip()
            target_path = ""
        else:
            target_model_name = str(selection.get("model_name", "")).strip()
            target_path = str(selection.get("selected_model_path", "")).strip()

        for index in range(self.yolo_model_combo.count()):
            data_value = self.yolo_model_combo.itemData(index)
            if not isinstance(data_value, dict):
                continue
            candidate_model_name = str(data_value.get("model_name", "")).strip()
            candidate_path = str(data_value.get("selected_model_path", "")).strip()
            if target_path and candidate_path == target_path:
                self.yolo_model_combo.setCurrentIndex(index)
                return
            if candidate_model_name == target_model_name and (
                not target_path or candidate_path == target_path
            ):
                self.yolo_model_combo.setCurrentIndex(index)
                return

        for index in range(self.yolo_model_combo.count()):
            if isinstance(self.yolo_model_combo.itemData(index), dict):
                self.yolo_model_combo.setCurrentIndex(index)
                return

    def _set_day_seg_model_combo_value(self, selection: dict[str, str] | str) -> None:
        if not hasattr(self, "yolo_day_seg_model_combo") or self.yolo_day_seg_model_combo is None:
            return
        if isinstance(selection, str):
            target_model_name = str(selection).strip()
            target_path = ""
        else:
            target_model_name = str(selection.get("model_name", "")).strip()
            target_path = str(selection.get("selected_model_path", "")).strip()

        for index in range(self.yolo_day_seg_model_combo.count()):
            data_value = self.yolo_day_seg_model_combo.itemData(index)
            if not isinstance(data_value, dict):
                continue
            candidate_model_name = str(data_value.get("model_name", "")).strip()
            candidate_path = str(data_value.get("selected_model_path", "")).strip()
            if target_path and candidate_path == target_path:
                self.yolo_day_seg_model_combo.setCurrentIndex(index)
                return
            if candidate_model_name == target_model_name and (
                not target_path or candidate_path == target_path
            ):
                self.yolo_day_seg_model_combo.setCurrentIndex(index)
                return

        for index in range(self.yolo_day_seg_model_combo.count()):
            if isinstance(self.yolo_day_seg_model_combo.itemData(index), dict):
                self.yolo_day_seg_model_combo.setCurrentIndex(index)
                return

    def _on_yolo_manual_control_changed(self, *_args: Any) -> None:
        if not self._suppress_setting_autosave:
            self._on_setting_changed()

    def _update_uniform_color_button(self, button: QPushButton, color_hex: str, label: str) -> None:
        normalized = _normalize_hex_color(color_hex, UNIFORM_TOP_DEFAULT)
        rgb = QColor(normalized)
        brightness = (rgb.red() * 299 + rgb.green() * 587 + rgb.blue() * 114) / 1000.0
        text_color = "#0E1117" if brightness >= 150 else "#F7FAFF"
        button.setText(normalized)
        button.setAccessibleName(f"{label} stroju, kolor {normalized}")
        button.setStyleSheet(
            "QPushButton {"
            f"background: {normalized};"
            f"color: {text_color};"
            "font-weight: 700;"
            "border: 1px solid #3b4657;"
            "border-radius: 6px;"
            "padding: 6px 10px;"
            "}"
        )

    def _sync_uniform_preview(self) -> None:
        top_hex = str(
            getattr(
                self, "_selected_uniform_top_color", self.uniform_cfg.get("top_color", UNIFORM_TOP_DEFAULT)
            )
        )
        bottom_hex = str(
            getattr(
                self,
                "_selected_uniform_bottom_color",
                self.uniform_cfg.get("bottom_color", UNIFORM_BOTTOM_DEFAULT),
            )
        )
        self._update_uniform_color_button(self.uniform_top_color_btn, top_hex, "Góra")
        self._update_uniform_color_button(self.uniform_bottom_color_btn, bottom_hex, "Dół")
        self.uniform_preview_widget.set_colors(top_hex, bottom_hex)

    def _update_uniform_controls_enabled(self) -> None:
        enabled = bool(self.uniform_enabled_checkbox.isChecked())
        for widget in (
            self.uniform_top_color_btn,
            self.uniform_bottom_color_btn,
            self.uniform_top_camera_btn,
            self.uniform_bottom_camera_btn,
            self.uniform_tolerance_spin,
            self.uniform_min_pixels_spin,
            self.uniform_partial_hold_spin,
            self.uniform_preview_widget,
        ):
            widget.setEnabled(enabled)
        self.yolo_day_seg_model_combo.setEnabled(
            enabled and self.model_selection_mode_combo.currentData() == "manual"
        )

    def _choose_uniform_color(self, section: str) -> None:
        current_value = (
            getattr(
                self, "_selected_uniform_top_color", self.uniform_cfg.get("top_color", UNIFORM_TOP_DEFAULT)
            )
            if section == "top"
            else getattr(
                self,
                "_selected_uniform_bottom_color",
                self.uniform_cfg.get("bottom_color", UNIFORM_BOTTOM_DEFAULT),
            )
        )
        picked = QColorDialog.getColor(
            QColor(_normalize_hex_color(current_value, UNIFORM_TOP_DEFAULT)), self, "Wybierz kolor ubioru"
        )
        if not picked.isValid():
            return
        normalized = picked.name(QColor.NameFormat.HexRgb).upper()
        if section == "top":
            self._selected_uniform_top_color = normalized
        else:
            self._selected_uniform_bottom_color = normalized
        self._sync_uniform_preview()
        self._on_setting_changed()

    def _on_day_seg_manual_control_changed(self, *_args: Any) -> None:
        if self._suppress_setting_autosave:
            return
        self._on_setting_changed()

    def _on_uniform_enabled_toggled(self, checked: bool) -> None:
        _ = checked
        self._update_uniform_controls_enabled()
        self._on_setting_changed()

    def _model_config_requires_reload(self) -> bool:
        def requested(cfg: dict[str, Any]) -> Path:
            selected = cfg.get("selected_model_path")
            return (
                resolve_path(selected) if selected else resolve_path(cfg["local_weights_dir"]) / cfg["name"]
            )

        if (
            self._device_request() != self._loaded_device
            or requested(self.model_cfg) != self.current_model_path
        ):
            return True
        seg = self._day_segmentation_model_cfg()
        enabled = self._uniform_detection_enabled() and seg.get("enabled", True)
        return (requested(seg) if enabled else None) != self.current_day_seg_model_path
