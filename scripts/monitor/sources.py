from __future__ import annotations
import threading
from concurrent.futures import Future
import os
import time
from pathlib import Path
from typing import Any
import cv2
import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (
    QFileDialog,
    QDialog,
    QHBoxLayout,
    QMessageBox,
    QCheckBox,
    QTableWidgetItem,
    QWidget,
)
from utils.config_utils import resolve_path
from utils.inference_utils import (
    scan_available_cameras,
    redact_stream_url,
)
from monitor.common import _safe_name, _ensure_unique_name, _clamp, SourceRuntime
from monitor.widgets import MaskEditorDialog
from monitor.source_config import SourceConfigMixin


class SourcesMixin(SourceConfigMixin):
    def _refresh_camera_list(self) -> None:
        if getattr(self, "_camera_scan", None) is not None:
            return
        max_index = min(64, max(0, int(self.runtime_cfg.get("scan_max_index", 8))))
        backend = self.camera_backend
        self._camera_indices = ()
        self.camera_combo.clear()
        self.camera_combo.addItem("Trwa wyszukiwanie kamer…", -1)
        future = Future()
        self._camera_scan = future

        def scan() -> None:
            try:
                future.set_result(scan_available_cameras(max_index=max_index, preferred_backend=backend))
            except Exception as exc:
                future.set_exception(exc)

        threading.Thread(target=scan, name="camera-scan", daemon=True).start()
        self._scan_timer = QTimer(self)
        self._scan_timer.timeout.connect(self._finish_camera_scan)
        self._scan_timer.start(100)

    def _finish_camera_scan(self) -> None:
        if not self._camera_scan.done():
            return
        self._scan_timer.stop()
        self._scan_timer.deleteLater()
        future, self._camera_scan = self._camera_scan, None
        self.camera_combo.clear()
        try:
            available = future.result()
        except Exception as exc:
            self._log(f"[warn] Wyszukiwanie kamer nie powiodło się: {exc}")
            available = []
        if not available:
            self.camera_combo.addItem("Brak dostępnych kamer", -1)
            model = self.camera_combo.model()
            item = model.item(0) if model is not None else None
            if item is not None:
                item.setEnabled(False)
            return

        self._camera_indices = tuple(available)
        self._populate_camera_choices()

    def _populate_camera_choices(self) -> None:
        existing = self._existing_source_values("camera")
        self.camera_combo.clear()
        for index in self._camera_indices:
            used = str(index) in existing
            self.camera_combo.addItem(f"Kamera {index}" + (" (już dodana)" if used else ""), index)
            if used:
                self.camera_combo.model().item(self.camera_combo.count() - 1).setEnabled(False)
        self.camera_combo.setCurrentIndex(
            next((i for i, index in enumerate(self._camera_indices) if str(index) not in existing), -1)
        )
        self.camera_combo.lineEdit().setPlaceholderText(
            "Wszystkie wykryte kamery są już dodane"
            if self.camera_combo.currentIndex() < 0
            else "Wyszukaj numer kamery…"
        )
        self._sync_camera_choice()

    def _camera_choice(self):
        value = self.camera_combo.currentText().strip().casefold()
        for row in range(self.camera_combo.count()):
            index = self.camera_combo.itemData(row)
            if index is not None and int(index) >= 0 and value in (str(index), f"kamera {index}"):
                if self.camera_combo.model().item(row).isEnabled():
                    return int(index)
        return None

    def _sync_camera_choice(self):
        self.camera_add_btn.setEnabled(self._camera_choice() is not None)

    def _browse_video_file(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Wybierz plik wideo",
            str(resolve_path("data/videos")),
            "Pliki wideo (*.mp4 *.avi *.mkv *.mov *.wmv *.m4v);;Wszystkie pliki (*.*)",
        )
        if file_path:
            self.video_path_edit.setText(file_path)
            self._update_video_duplicate_hint()

    def _browse_events_output_dir(self) -> None:
        selected_dir = QFileDialog.getExistingDirectory(
            self,
            "Wybierz folder zapisanych zdarzeń",
            str(self.events_output_dir),
        )
        if selected_dir:
            self.events_output_dir_edit.setText(selected_dir)

    def _existing_source_names(self) -> set[str]:
        return {str(source.get("name", "")) for source in self.sources}

    def _existing_source_values(self, source_type: str) -> set[str]:
        values: set[str] = set()
        for source in self.sources:
            if str(source.get("type", "")) == source_type:
                values.add(self._normalize_source_value(source_type, source.get("value", "")))
        return values

    def _normalize_source_value(self, source_type: str, value: Any) -> str:
        raw = "" if value is None else str(value)
        if source_type == "video":
            try:
                return os.path.normcase(str(Path(raw).resolve()))
            except Exception:  # noqa: BLE001
                return os.path.normcase(raw)
        if source_type == "stream":
            return raw.strip()
        if source_type == "camera":
            return str(raw).strip()
        return raw

    def _add_source(
        self,
        source_type: str,
        value: Any,
        name_hint: str,
        *,
        extra: dict[str, Any] | None = None,
    ) -> None:
        source_name = _ensure_unique_name(
            self._existing_source_names(), _safe_name(name_hint, f"{source_type}_source")
        )
        source = {
            "name": source_name,
            "type": source_type,
            "value": value,
            "enabled": True,
        }
        if extra:
            source.update(extra)
        self.sources.append(source)
        self._archive_dirty = True
        self._sync_runtimes_with_sources()
        self._rebuild_source_table(append_last=True)
        self._rebuild_live_layout()
        self._persist_config(show_message=False)
        self._log(f"Dodano źródło: {source_name} ({source_type})")

    def _add_camera_source(self) -> None:
        if self.camera_combo.count() <= 0:
            QMessageBox.warning(self, "Kamera", "Nie wykryto kamer.")
            return

        camera_data = self._camera_choice()
        if camera_data is None or int(camera_data) < 0:
            QMessageBox.information(self, "Kamera", "Kliknij Odśwież, aby wyszukać kamery.")
            return

        camera_index = int(camera_data)
        if self._normalize_source_value("camera", camera_index) in self._existing_source_values("camera"):
            QMessageBox.information(self, "Kamera", "Ta kamera jest już dodana.")
            return
        base_name = self.camera_name_edit.text().strip() or f"camera_{camera_index}"
        self._add_source("camera", camera_index, base_name)
        self.camera_name_edit.clear()
        self._populate_camera_choices()

    def _add_video_source(self) -> None:
        raw_path = self.video_path_edit.text().strip()
        if not raw_path:
            QMessageBox.warning(self, "Wideo", "Wskaż plik wideo.")
            return

        video_path = resolve_path(raw_path)
        if not video_path.exists():
            QMessageBox.warning(self, "Wideo", f"Plik nie istnieje:\n{video_path}")
            return

        duplicate = self._normalize_source_value("video", video_path) in self._existing_source_values("video")
        if duplicate:
            reply = QMessageBox.question(
                self,
                "Wideo",
                "To źródło wideo jest już dodane. Czy na pewno chcesz dodać duplikat?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        base_name = self.video_name_edit.text().strip() or video_path.stem
        extra: dict[str, Any] = {}
        if hasattr(self, "video_random_start_checkbox") and self.video_random_start_checkbox.isChecked():
            extra["random_start"] = True
        self._add_source("video", str(video_path), base_name, extra=extra or None)
        self.video_name_edit.clear()
        if hasattr(self, "video_random_start_checkbox"):
            self.video_random_start_checkbox.setChecked(False)
        self._update_video_duplicate_hint()

    def _add_stream_source(self) -> None:
        stream_url = self.stream_url_edit.text().strip()
        if not stream_url:
            QMessageBox.warning(self, "Strumień", "Wpisz adres strumienia.")
            return

        if not self._normalize_sources_entries([{"type": "stream", "value": stream_url}]):
            QMessageBox.warning(self, "Strumień", "Podaj adres RTSP lub HTTP(S) z nazwą hosta.")
            return
        if self._normalize_source_value("stream", stream_url) in self._existing_source_values("stream"):
            QMessageBox.information(self, "Strumień", "To źródło strumienia jest już dodane.")
            return

        base_name = self.stream_name_edit.text().strip() or "stream_source"
        self._add_source("stream", stream_url, base_name)
        self.stream_name_edit.clear()
        self.stream_url_edit.clear()
        self.stream_show_credentials_checkbox.setChecked(False)

    def _get_source_by_name(self, source_name: str) -> dict[str, Any] | None:
        return self.source_by_name.get(source_name)

    def _get_or_build_ignore_mask(
        self,
        source_name: str,
        source: dict[str, Any] | None,
        frame: np.ndarray,
    ) -> np.ndarray | None:
        if source is None:
            return None

        h, w = frame.shape[:2]
        if not (source.get("ignore_rect") or source.get("ignore_poly") or source.get("ignore_polys")):
            return None
        # Runtime source dictionaries are replaced on edit. Retain the snapshot
        # instead of serializing every vertex of a freehand mask on every frame.
        cached = self._ignore_mask_cache.get(source_name)
        if cached is not None:
            cached_size, cached_signature, cached_mask = cached
            if cached_size == (h, w) and cached_signature is source:
                return cached_mask

        rect = source.get("ignore_rect")
        polys = source.get("ignore_polys")
        if not polys:
            legacy_poly = source.get("ignore_poly")
            if legacy_poly:
                polys = [legacy_poly]

        if rect is None and not polys:
            self._ignore_mask_cache.pop(source_name, None)
            return None

        mask = np.full((h, w), 255, dtype=np.uint8)
        if rect is not None:
            try:
                x0, y0, x1, y1 = rect
                left = int(_clamp(float(x0), 0.0, 1.0) * w)
                right = int(_clamp(float(x1), 0.0, 1.0) * w)
                top = int(_clamp(float(y0), 0.0, 1.0) * h)
                bottom = int(_clamp(float(y1), 0.0, 1.0) * h)
                if right > left and bottom > top:
                    mask[top:bottom, left:right] = 0
            except Exception:  # noqa: BLE001
                pass

        if polys:
            for poly in polys:
                if not isinstance(poly, (list, tuple)) or len(poly) < 3:
                    continue
                pts: list[list[int]] = []
                for point in poly:
                    if not isinstance(point, (list, tuple)) or len(point) != 2:
                        continue
                    try:
                        x = int(_clamp(float(point[0]), 0.0, 1.0) * w)
                        y = int(_clamp(float(point[1]), 0.0, 1.0) * h)
                    except Exception:  # noqa: BLE001
                        continue
                    pts.append([x, y])
                if len(pts) < 3:
                    continue
                contour = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
                cv2.fillPoly(mask, [contour], 0)

        self._ignore_mask_cache[source_name] = ((h, w), source, mask)
        return mask

    def _build_fullscreen_display_frame(
        self, source_name: str, frame: np.ndarray | None
    ) -> np.ndarray | None:
        if frame is None:
            return None

        runtime = self.runtimes.get(source_name)
        source = runtime.source if runtime is not None else self._get_source_by_name(source_name)
        if source is None:
            return frame
        if not bool(source.get("ignore_polys") or source.get("ignore_poly") or source.get("ignore_rect")):
            return frame

        mask = self._get_or_build_ignore_mask(source_name, source, frame)
        if mask is None:
            return frame

        # Only one camera is fullscreen. Cache its tint and bounds by mask
        # identity, so editing the mask or changing resolution invalidates both.
        cache = getattr(self, "_fullscreen_tint", None)
        if cache is None or cache[0] is not mask:
            x, y, w, h = cv2.boundingRect(cv2.bitwise_not(mask))
            roi = (slice(y, y + h), slice(x, x + w))
            tint = np.full((h, w, 3), (70, 95, 220), dtype=np.uint8)
            self._fullscreen_tint = mask, roi, tint
        _, roi, tint = self._fullscreen_tint
        if not tint.size:
            return frame

        output = frame.copy()
        cv2.addWeighted(tint, 0.30, frame[roi], 0.70, 0.0, dst=output[roi])
        cv2.copyTo(frame[roi], mask[roi], output[roi])
        return output

    def _update_video_duplicate_hint(self) -> None:
        if not hasattr(self, "video_duplicate_label"):
            return
        raw_path = self.video_path_edit.text().strip() if hasattr(self, "video_path_edit") else ""
        if not raw_path:
            self.video_duplicate_label.setVisible(False)
            self.video_duplicate_label.setText("")
            return
        video_path = resolve_path(raw_path)
        duplicate = self._normalize_source_value("video", video_path) in self._existing_source_values("video")
        if duplicate:
            self.video_duplicate_label.setText("To wideo jest już dodane.")
            self.video_duplicate_label.setVisible(True)
        else:
            self.video_duplicate_label.setVisible(False)
            self.video_duplicate_label.setText("")

    def _open_source_mask_editor(self) -> None:
        row = self.source_table.currentRow()
        if row < 0 or row >= len(self.sources):
            QMessageBox.information(self, "Maska", "Wybierz źródło w tabeli.")
            return

        source = self.sources[row]
        source_name = str(source.get("name", "source"))
        runtime = self.runtimes.get(source_name)
        if runtime is None or runtime.last_input is None:
            QMessageBox.information(self, "Maska", "Brak klatki do edycji. Uruchom podgląd źródła.")
            return

        poly_norm = source.get("ignore_polys")
        if not poly_norm:
            legacy_poly = source.get("ignore_poly")
            if legacy_poly:
                poly_norm = [legacy_poly]
        rect = source.get("ignore_rect")
        if rect and not poly_norm:
            x0, y0, x1, y1 = rect
            poly_norm = [[(x0, y0), (x1, y0), (x1, y1), (x0, y1)]]

        dialog = MaskEditorDialog(runtime.last_input, poly_norm, parent=self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        new_poly = dialog.get_rect()
        if not new_poly:
            source.pop("ignore_polys", None)
        else:
            source["ignore_polys"] = new_poly
        source.pop("ignore_poly", None)
        source.pop("ignore_rect", None)

        self._invalidate_scene(source_name, runtime)
        runtime.status = "AI ..." if self.live_running else "stop"
        runtime.source = dict(source)
        self._ignore_mask_cache.pop(source_name, None)
        self._rebuild_source_lookup()

        if self.live_running and runtime.last_input is not None:
            self._enqueue_inference_frame(source_name, runtime.last_input, time.perf_counter())

        self._persist_config(show_message=False)
        self._rebuild_source_table()
        self._refresh_tile(source_name)

    def _remove_selected_source(self) -> None:
        row = self.source_table.currentRow()
        if row < 0 or row >= len(self.sources):
            return

        source = self.sources.pop(row)
        self._archive_dirty = True
        if source.get("type") == "camera" and getattr(self, "_camera_indices", ()):
            self._populate_camera_choices()
        source_name = str(source.get("name", ""))

        runtime = self.runtimes.get(source_name)
        if runtime is not None:
            self._finalize_event_clip(source_name, runtime, time.perf_counter())
            runtime.release()
            del self.runtimes[source_name]
        self._clear_async_state_for_source(source_name)
        self._ignore_mask_cache.pop(source_name, None)
        self._rebuild_source_lookup()
        with self._infer_lock:
            self.trackers.pop(source_name, None)

        self.tiles.pop(source_name, None)
        self.zoom_levels.pop(source_name, None)
        self.pan_offsets.pop(source_name, None)

        if self.focused_source == source_name:
            self._close_fullscreen_source()
            self.focused_source = None

        self._rebuild_source_table()
        self._rebuild_live_layout()
        self._persist_config(show_message=False)
        self._log(f"Usunięto źródło: {source_name}")

    def _sync_runtimes_with_sources(self) -> None:
        self._rebuild_source_lookup()
        source_names = {str(source.get("name", "")) for source in self.sources}

        for name in list(self.runtimes):
            if name in source_names:
                continue
            self._finalize_event_clip(name, self.runtimes[name], time.perf_counter())
            self.runtimes[name].release()
            del self.runtimes[name]
            self._clear_async_state_for_source(name)
            self._ignore_mask_cache.pop(name, None)
            with self._infer_lock:
                self.trackers.pop(name, None)

        for source in self.sources:
            source_name = str(source.get("name", ""))
            runtime = self.runtimes.get(source_name)
            if runtime is None:
                runtime = SourceRuntime(source=dict(source))
                self.runtimes[source_name] = runtime
                self._reset_tracker_for_source(source_name, runtime)
            else:
                runtime.source = dict(source)

            if source_name not in self.zoom_levels:
                self.zoom_levels[source_name] = 1.0
            if source_name not in self.pan_offsets:
                self.pan_offsets[source_name] = (0.0, 0.0)

    def _rebuild_source_table(self, *, append_last: bool = False) -> None:
        start = self.source_table.rowCount() if append_last else 0
        if start != len(self.sources) - 1:
            start = 0
        self._table_updating = True
        try:
            self.source_table.setRowCount(len(self.sources))
            self.sources_table_box.setVisible(bool(self.sources))
            self.source_table.setVisible(bool(self.sources))
            active_count = sum(1 for source in self.sources if bool(source.get("enabled", True)))
            self.sources_summary_label.setText(f"Aktywne źródła: {active_count} z {len(self.sources)}")
            for row in range(start, len(self.sources)):
                source = self.sources[row]
                name = str(source.get("name", "source"))
                source_type = str(source.get("type", "video"))
                value = str(source.get("value", ""))
                enabled = bool(source.get("enabled", True))
                masks = source.get("ignore_polys") or source.get("ignore_poly") or source.get("ignore_rect")
                mask_count = 0
                if isinstance(masks, list):
                    if masks and isinstance(masks[0], (list, tuple)) and len(masks) > 0:
                        first = masks[0]
                        if first and isinstance(first, (list, tuple)) and len(first) == 2:
                            mask_count = 1
                        else:
                            mask_count = len(masks)
                elif masks:
                    mask_count = 1

                self.source_table.setItem(row, 0, QTableWidgetItem(name))
                self.source_table.setItem(
                    row,
                    1,
                    QTableWidgetItem(
                        {"camera": "Kamera", "video": "Plik wideo", "stream": "Strumień"}.get(
                            source_type, source_type
                        )
                    ),
                )
                self.source_table.setItem(
                    row, 2, QTableWidgetItem(redact_stream_url(value) if source_type == "stream" else value)
                )
                mask_label = "tak" if mask_count > 0 else "nie"
                if mask_count > 1:
                    mask_label = f"tak ({mask_count})"
                self.source_table.setItem(row, 3, QTableWidgetItem(mask_label))

                random_enabled = bool(source.get("random_start", False)) if source_type == "video" else False
                if source_type == "video":
                    random_checkbox = QCheckBox()
                    random_checkbox.setAccessibleName(f"Losowy start {name}")
                    random_checkbox.setChecked(random_enabled)
                    random_checkbox.toggled.connect(
                        lambda checked, r=row: self._on_source_random_toggled(r, checked)
                    )
                    random_cell = QWidget()
                    random_layout = QHBoxLayout(random_cell)
                    random_layout.setContentsMargins(0, 0, 0, 0)
                    random_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
                    random_layout.addWidget(random_checkbox)
                    self.source_table.setCellWidget(row, 4, random_cell)
                else:
                    self.source_table.removeCellWidget(row, 4)
                    item = QTableWidgetItem("—")
                    item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    self.source_table.setItem(row, 4, item)

                enabled_checkbox = QCheckBox()
                enabled_checkbox.setAccessibleName(f"Aktywne źródło {name}")
                enabled_checkbox.setChecked(enabled)
                enabled_checkbox.toggled.connect(
                    lambda checked, r=row: self._on_source_enabled_toggled(r, checked)
                )
                cell = QWidget()
                cell_layout = QHBoxLayout(cell)
                cell_layout.setContentsMargins(0, 0, 0, 0)
                cell_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
                cell_layout.addWidget(enabled_checkbox)
                self.source_table.setCellWidget(row, 5, cell)
        finally:
            self._table_updating = False
            self._filter_source_rows()
            self._update_source_table_height()

    def _update_source_table_height(self) -> None:
        if not hasattr(self, "source_table") or self.source_table is None:
            return

        row_count = int(self.source_table.rowCount())
        # Keep the add-source controls visible on compact laptop windows. A
        # populated list expands with content, while a large list scrolls in-place.
        visible_rows = min(max(row_count, 2), 8)

        header_h = self.source_table.horizontalHeader().height()
        row_h = self.source_table.verticalHeader().defaultSectionSize()
        frame_h = self.source_table.frameWidth() * 2
        target_height = int(header_h + frame_h + (visible_rows * row_h) + 4)

        self.source_table.setFixedHeight(target_height)

    def _on_source_enabled_toggled(self, row: int, enabled: bool) -> None:
        if self._table_updating:
            return
        if row < 0 or row >= len(self.sources):
            return
        self.sources[row]["enabled"] = enabled
        self._rebuild_source_lookup()
        if hasattr(self, "sources_summary_label"):
            active_count = sum(1 for source in self.sources if bool(source.get("enabled", True)))
            self.sources_summary_label.setText(f"Aktywne źródła: {active_count} z {len(self.sources)}")

        source_name = str(self.sources[row].get("name", ""))
        if not enabled:
            runtime = self.runtimes.get(source_name)
            if runtime is not None:
                self._finalize_event_clip(source_name, runtime, time.perf_counter())
                runtime.release()
            self._clear_async_state_for_source(source_name)
            with self._infer_lock:
                self.trackers.pop(source_name, None)
            if self.focused_source == source_name:
                self._close_fullscreen_source()
                self.focused_source = None

        self._rebuild_live_layout()
        self._persist_config(show_message=False)

    def _on_source_random_toggled(self, row: int, enabled: bool) -> None:
        if self._table_updating:
            return
        if row < 0 or row >= len(self.sources):
            return
        if str(self.sources[row].get("type", "")) != "video":
            return
        self.sources[row]["random_start"] = enabled
        self._rebuild_source_lookup()

        source_name = str(self.sources[row].get("name", ""))
        runtime = self.runtimes.get(source_name)
        if runtime is not None:
            self._finalize_event_clip(source_name, runtime, time.perf_counter())
            runtime.release()
            runtime.source = dict(self.sources[row])
            self._clear_async_state_for_source(source_name)
        self._persist_config(show_message=False)

    # ---------- live layout ----------
    def _get_enabled_sources(self) -> list[dict[str, Any]]:
        return [source for source in self.sources if bool(source.get("enabled", True))]
