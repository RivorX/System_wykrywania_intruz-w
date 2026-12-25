from __future__ import annotations
from pathlib import Path
import sys
from typing import Any
from PyQt6.QtWidgets import QInputDialog, QMessageBox
from utils.config_utils import load_yaml, resolve_path, save_yaml
from monitor.common import (
    DEFAULT_DAY_SEG_MODEL_NAME,
    UNIFORM_TOP_DEFAULT,
    UNIFORM_BOTTOM_DEFAULT,
    UNIFORM_COLOR_TOLERANCE_DEFAULT,
    UNIFORM_MIN_MASK_PIXELS_DEFAULT,
    _normalize_hex_color,
    _safe_file_part,
    _uniform_color_tolerance,
    _to_relative_or_abs,
)


from monitor.settings_models import SettingsModelMixin


class SettingsMixin(SettingsModelMixin):
    def _set_controls_from_config(self) -> None:
        previous = self._suppress_setting_autosave
        self._suppress_setting_autosave = True
        try:
            self._populate_controls_from_config()
        finally:
            self._suppress_setting_autosave = previous

    def _populate_controls_from_config(self) -> None:
        self.security_mode_combo.setCurrentIndex(
            max(0, self.security_mode_combo.findData(self.security_cfg.get("mode", "auto")))
        )
        self.night_start_spin.setValue(int(self.security_cfg.get("night_start_hour", 22)))
        self.night_end_spin.setValue(int(self.security_cfg.get("night_end_hour", 6)))
        self.day_threshold_spin.setValue(int(self.security_cfg.get("day_person_threshold", 1)))
        self.night_threshold_spin.setValue(int(self.security_cfg.get("night_person_threshold", 1)))

        device, device_id = self._device_request()
        self.device_combo.setCurrentIndex(self.device_combo.findData(device))
        self.device_id_spin.setValue(device_id)
        mode = str(self.inference_cfg.get("model_selection", "auto")).lower()
        if mode not in {"auto", "manual"}:
            mode = "manual"
        was_blocked = self.model_selection_mode_combo.blockSignals(True)
        try:
            self.model_selection_mode_combo.setCurrentIndex(
                max(0, self.model_selection_mode_combo.findData(mode))
            )
        finally:
            self.model_selection_mode_combo.blockSignals(was_blocked)
        self._update_model_selection_controls()
        self.conf_spin.setValue(float(self.inference_cfg.get("conf", 0.35)))
        self._populate_yolo_model_combo()
        self._set_model_combo_value(
            {
                "model_name": str(self.model_cfg.get("name", "yolo26n.onnx")),
                "selected_model_path": str(self.model_cfg.get("selected_model_path", "")).strip(),
            }
        )
        self._populate_day_seg_model_combo()
        day_seg_cfg = self._day_segmentation_model_cfg()
        self._set_day_seg_model_combo_value(
            {
                "model_name": str(day_seg_cfg.get("name", DEFAULT_DAY_SEG_MODEL_NAME)),
                "selected_model_path": str(day_seg_cfg.get("selected_model_path", "")).strip(),
            }
        )
        self.max_det_spin.setValue(int(self.inference_cfg.get("max_det", 100)))
        self.model_target_fps_spin.setValue(
            int(round(float(self.runtime_cfg.get("model_target_fps", self.model_target_fps))))
        )
        self.start_maximized_checkbox.setChecked(bool(self.runtime_cfg.get("start_maximized", True)))
        self.events_enabled_checkbox.setChecked(bool(self.events_cfg.get("enabled", True)))
        self.events_min_visible_spin.setValue(float(self.events_cfg.get("min_visible_seconds", 3.0)))
        self.events_cooldown_spin.setValue(float(self.events_cfg.get("cooldown_seconds", 10.0)))
        self.events_linger_spin.setValue(float(self.events_cfg.get("linger_seconds", 1.5)))
        self.events_min_person_spin.setValue(int(self.events_cfg.get("min_person_count", 1)))
        self.events_clip_fps_spin.setValue(int(round(float(self.events_cfg.get("clip_fps", 30.0)))))
        self.events_prebuffer_spin.setValue(float(self.events_cfg.get("prebuffer_seconds", 2.0)))
        self.events_max_saved_spin.setValue(int(self.events_cfg.get("max_saved_events", 300)))
        self.events_save_annotated_checkbox.setChecked(
            bool(self.events_cfg.get("save_annotated_frame", True))
        )
        self.events_once_per_streak_checkbox.setChecked(bool(self.events_cfg.get("once_per_streak", True)))
        self.events_output_dir_edit.setText(str(self.events_cfg.get("output_dir", "logs/app/events")))
        self.uniform_enabled_checkbox.setChecked(bool(self.uniform_cfg.get("enabled", True)))
        self.uniform_tolerance_spin.setValue(
            _uniform_color_tolerance(self.uniform_cfg.get("color_tolerance", UNIFORM_COLOR_TOLERANCE_DEFAULT))
        )
        self.uniform_min_pixels_spin.setValue(
            int(self.uniform_cfg.get("min_mask_pixels", UNIFORM_MIN_MASK_PIXELS_DEFAULT))
        )
        self.uniform_partial_hold_spin.setValue(float(self.uniform_cfg.get("partial_hold_seconds", 1.5)))
        self._selected_uniform_top_color = _normalize_hex_color(
            self.uniform_cfg.get("top_color", UNIFORM_TOP_DEFAULT),
            UNIFORM_TOP_DEFAULT,
        )
        self._selected_uniform_bottom_color = _normalize_hex_color(
            self.uniform_cfg.get("bottom_color", UNIFORM_BOTTOM_DEFAULT),
            UNIFORM_BOTTOM_DEFAULT,
        )
        self._sync_uniform_preview()
        self._update_uniform_controls_enabled()

        last_recording = str(self.runtime_cfg.get("last_recording_path", "")).strip()
        if last_recording:
            self.recording_path_edit.setText(last_recording)

    def _bind_setting_autosave(self) -> None:
        self.security_mode_combo.currentTextChanged.connect(self._on_setting_changed)
        self.night_start_spin.valueChanged.connect(self._on_setting_changed)
        self.night_end_spin.valueChanged.connect(self._on_setting_changed)
        self.day_threshold_spin.valueChanged.connect(self._on_setting_changed)
        self.night_threshold_spin.valueChanged.connect(self._on_setting_changed)
        self.model_target_fps_spin.valueChanged.connect(self._on_setting_changed)
        self.yolo_model_combo.currentIndexChanged.connect(self._on_yolo_manual_control_changed)
        self.device_combo.currentIndexChanged.connect(self._on_setting_changed)
        self.device_id_spin.valueChanged.connect(self._on_setting_changed)
        self.model_selection_mode_combo.currentIndexChanged.connect(self._on_model_selection_mode_changed)
        self.conf_spin.valueChanged.connect(self._on_yolo_manual_control_changed)
        self.max_det_spin.valueChanged.connect(self._on_yolo_manual_control_changed)
        self.yolo_day_seg_model_combo.currentIndexChanged.connect(self._on_day_seg_manual_control_changed)
        self.start_maximized_checkbox.toggled.connect(self._on_setting_changed)
        self.uniform_enabled_checkbox.toggled.connect(self._on_uniform_enabled_toggled)
        self.uniform_tolerance_spin.valueChanged.connect(self._on_setting_changed)
        self.uniform_min_pixels_spin.valueChanged.connect(self._on_setting_changed)
        self.uniform_partial_hold_spin.valueChanged.connect(self._on_setting_changed)
        self.events_enabled_checkbox.toggled.connect(self._on_setting_changed)
        self.events_min_visible_spin.valueChanged.connect(self._on_setting_changed)
        self.events_cooldown_spin.valueChanged.connect(self._on_setting_changed)
        self.events_linger_spin.valueChanged.connect(self._on_setting_changed)
        self.events_min_person_spin.valueChanged.connect(self._on_setting_changed)
        self.events_clip_fps_spin.valueChanged.connect(self._on_setting_changed)
        self.events_prebuffer_spin.valueChanged.connect(self._on_setting_changed)
        self.events_max_saved_spin.valueChanged.connect(self._on_setting_changed)
        self.events_save_annotated_checkbox.toggled.connect(self._on_setting_changed)
        self.events_once_per_streak_checkbox.toggled.connect(self._on_setting_changed)
        self.events_output_dir_edit.editingFinished.connect(self._on_setting_changed)

    def _update_model_selection_controls(self) -> None:
        manual = str(self.model_selection_mode_combo.currentData() or "auto") == "manual"
        self.yolo_model_combo.setEnabled(manual)
        self.yolo_day_seg_model_combo.setEnabled(manual and self.uniform_enabled_checkbox.isChecked())
        if not manual:
            if hasattr(self, "model_selection_status_label"):
                self.model_selection_status_label.setText("Auto dopasowuje model do sprzętu i liczby źródeł")
        elif hasattr(self, "model_selection_status_label"):
            self.model_selection_status_label.setText("Ręczny wybór modeli")

    def _on_model_selection_mode_changed(self, *_args: Any) -> None:
        if self._suppress_setting_autosave:
            return
        self._update_model_selection_controls()
        self._on_setting_changed()

    def _on_setting_changed(self, *_args: Any) -> None:
        if self._suppress_setting_autosave:
            return
        if not self._settings_change_tracking_ready:
            return

        self.settings_dirty = True
        if hasattr(self, "settings_unsaved_label") and self.settings_unsaved_label is not None:
            self.settings_unsaved_label.setVisible(True)

    def _clear_settings_dirty(self) -> None:
        self.settings_dirty = False
        if hasattr(self, "settings_unsaved_label") and self.settings_unsaved_label is not None:
            self.settings_unsaved_label.setVisible(False)

    def _confirm_and_save_settings(self) -> None:
        self._commit_pending_settings()

    def _discard_pending_settings(self) -> None:
        self._suppress_setting_autosave = True
        try:
            self._set_controls_from_config()
        finally:
            self._suppress_setting_autosave = False
        self._clear_settings_dirty()
        self._log("Niezapisane zmiany ustawien zostaly odrzucone.")

    def _reset_settings_to_defaults(self) -> None:
        reply = QMessageBox.question(
            self,
            "Reset ustawień",
            "Przywrócić domyślne ustawienia z pliku konfiguracyjnego?\nZmiany będą wymagały potwierdzenia zapisu.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        try:
            defaults = load_yaml(self.config_path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Reset ustawień", f"Nie można wczytać domyślnych ustawień:\n{exc}")
            return

        if not isinstance(defaults, dict):
            QMessageBox.critical(self, "Reset ustawień", "Domyślny plik ustawień ma nieprawidłowy format.")
            return

        previous = self._snapshot_settings_state()
        self._suppress_setting_autosave = True
        try:
            for key in previous:
                setattr(self, f"{key}_cfg", dict(defaults.get(key, {})))
            self._set_controls_from_config()
        finally:
            for key, section in previous.items():
                setattr(self, f"{key}_cfg", section)
            self._suppress_setting_autosave = False
        self._on_setting_changed()
        self._log("Przywrócono ustawienia domyślne. Zapisz zmiany, aby je zastosować.")

    def _save_settings_preset(self) -> None:
        preset_name, ok = QInputDialog.getText(self, "Zapisz profil", "Nazwa profilu:")
        if not ok:
            return
        preset_name = str(preset_name).strip()
        if not preset_name:
            QMessageBox.information(self, "Profil", "Podaj nazwę profilu.")
            return

        if not self._commit_pending_settings():
            return
        from monitor.adaptive import portable_model_config

        payload = {
            "model": portable_model_config(self.model_cfg, self.inference_cfg),
            "inference": dict(self.inference_cfg),
            "tracker": dict(self.tracker_cfg),
            "security": dict(self.security_cfg),
            "uniform": dict(self.uniform_cfg),
            "events": dict(self.events_cfg),
            "runtime": dict(self.runtime_cfg),
        }

        presets_dir = self.app_settings_dir / "presets"
        preset_file = presets_dir / f"{_safe_file_part(preset_name, fallback='preset')}.yaml"
        try:
            presets_dir.mkdir(parents=True, exist_ok=True)
            save_yaml(preset_file, payload)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Profil", f"Nie można zapisać profilu:\n{exc}")
            return

        previous_settings = self._snapshot_settings_state()
        self.runtime_cfg["active_settings_preset"] = _to_relative_or_abs(preset_file)
        if not self._persist_config(show_message=False, previous_settings=previous_settings):
            return
        self._clear_settings_dirty()

        self._log(f"Profil zapisany i aktywowany: {preset_file}")
        QMessageBox.information(self, "Profil", f"Zapisano i aktywowano profil:\n{preset_file}")

    def _available_settings_presets(self) -> list[Path]:
        presets_dir = self.app_settings_dir / "presets"
        if not presets_dir.exists():
            return []
        return sorted(presets_dir.glob("*.yaml"), key=lambda path: path.name.lower())

    def _load_settings_preset(self) -> None:
        preset_files = self._available_settings_presets()
        if not preset_files:
            QMessageBox.information(self, "Profil", "Brak zapisanych profili.")
            return

        options = [preset_file.stem for preset_file in preset_files]
        selected_name, ok = QInputDialog.getItem(
            self,
            "Wczytaj profil",
            "Wybierz profil:",
            options,
            0,
            False,
        )
        if not ok:
            return

        selected_name = str(selected_name).strip()
        selected_file = next((path for path in preset_files if path.stem == selected_name), None)
        if selected_file is None:
            QMessageBox.critical(self, "Profil", "Nie znaleziono wybranego profilu.")
            return

        try:
            payload = load_yaml(selected_file)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Profil", f"Nie można wczytać profilu:\n{exc}")
            return
        if not isinstance(payload, dict):
            QMessageBox.critical(self, "Profil", "Plik profilu ma nieprawidłowy format.")
            return

        # Presets use the same validation and rollback path as manual edits.
        payload.setdefault("runtime", {})
        if not isinstance(payload["runtime"], dict):
            QMessageBox.warning(self, "Profil", "Nieprawidłowa sekcja runtime.")
            return
        payload["runtime"]["active_settings_preset"] = _to_relative_or_abs(selected_file)
        if self._commit_pending_settings(payload):
            self._clear_settings_dirty()
            self._log(f"Profil wczytany i aktywowany: {selected_file}")
            QMessageBox.information(self, "Profil", f"Wczytano profil:\n{selected_file}")
        else:
            self._log(f"[warn] Wczytano profil, ale nie udało się zapisać zmian: {selected_file}")
            QMessageBox.warning(
                self,
                "Profil",
                "Profil został wczytany do formularza, ale zapis się nie powiódł. "
                "Sprawdź komunikaty o modelach i zapisz ponownie.",
            )

    def _on_main_tab_changed(self, index: int) -> None:
        if self._suppress_main_tab_change_handler:
            self._last_main_tab_index = index
            return
        if self._settings_tab_index < 0:
            self._last_main_tab_index = index
            return

        leaving_settings = (
            self._last_main_tab_index == self._settings_tab_index and index != self._settings_tab_index
        )
        if leaving_settings and self.settings_dirty:
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Warning)
            box.setWindowTitle("Niezapisane zmiany")
            box.setText("Masz niezapisane zmiany w Ustawieniach.")
            box.setInformativeText("Czy zapisać zmiany przed opuszczeniem zakładki?")
            save_btn = box.addButton("Zapisz zmiany", QMessageBox.ButtonRole.AcceptRole)
            discard_btn = box.addButton("Odrzuć zmiany", QMessageBox.ButtonRole.DestructiveRole)
            box.addButton("Wróć", QMessageBox.ButtonRole.RejectRole)
            box.setDefaultButton(save_btn)
            box.exec()
            clicked = box.clickedButton()

            if clicked == save_btn:
                self._confirm_and_save_settings()
            if clicked == discard_btn:
                self._discard_pending_settings()
            elif clicked != save_btn or self.settings_dirty:
                self._suppress_main_tab_change_handler = True
                try:
                    self.main_tabs.setCurrentIndex(self._settings_tab_index)
                finally:
                    self._suppress_main_tab_change_handler = False
                self._last_main_tab_index = self._settings_tab_index
                return

        self._last_main_tab_index = index

    def _commit_pending_settings(self, preset: dict | None = None) -> bool:
        previous = self._snapshot_settings_state()
        running = self.live_running
        if running:
            self.live_timer.stop()
            self._stop_inference_worker()
        committed = False
        try:
            for key, section in previous.items():
                values = preset.get(key, {}) if preset is not None else {}
                if not isinstance(values, dict):
                    raise ValueError(f"Nieprawidłowa sekcja: {key}")
                setattr(self, f"{key}_cfg", {**section, **values})
            if preset is not None:
                self._set_controls_from_config()
            self._read_settings_controls()
            bundle = self._prepare_model_bundle() if self._model_config_requires_reload() else None
            self._rebuild_predict_kwargs()
            destination = resolve_path(self.events_cfg["output_dir"])
            destination.mkdir(parents=True, exist_ok=True)
            if destination != self.events_output_dir:
                self._read_event_index(destination / "events_index.json")
            if not self._persist_config(show_message=False, previous_settings=previous):
                return False
            committed = True
            # A clip belongs to its original directory, codec rate and alarm policy.
            if running and (bundle is not None or previous != self._snapshot_settings_state()):
                for name, runtime in self.runtimes.items():
                    self._invalidate_scene(name, runtime)
            if bundle is not None:
                self._activate_model_bundle(bundle)
            self.model_target_fps = self.runtime_cfg["model_target_fps"]
            self._activate_recording_settings()
            self._clear_settings_dirty()
            return True
        except Exception as exc:
            QMessageBox.warning(self, "Błąd konfiguracji", str(exc))
            return False
        finally:
            if not committed:
                for key, section in previous.items():
                    setattr(self, f"{key}_cfg", section)
                self._rebuild_predict_kwargs()
                if preset is not None:
                    self._discard_pending_settings()
            if running:
                self._start_inference_worker()
                self.live_timer.start(self._live_timer_interval_ms)

    # ---------- model list ----------
    def _refresh_model_catalog(self) -> None:
        directories = {
            resolve_path(self.model_cfg.get("local_weights_dir", "models/base")),
            resolve_path(self._day_segmentation_model_cfg()["local_weights_dir"]),
            resolve_path("logs/app/models"),
        }
        if getattr(sys, "frozen", False):
            directories.add(Path(sys.executable).resolve().parent / "models" / "base")
        paths = {
            path
            for folder in directories
            for path in folder.glob("*.onnx")
            if path.is_file() and not path.name.endswith((".fp32.onnx", ".fp16.onnx"))
        }
        for path in (self.current_model_path, self.current_day_seg_model_path):
            if path is not None:
                paths.add(path)
        self.model_catalog = [
            {"name": path.name, "path": path, "task": "segment" if "-seg" in path.stem else "detect"}
            for path in sorted(paths)
        ]
        self._populate_yolo_model_combo()
        self._populate_day_seg_model_combo()
