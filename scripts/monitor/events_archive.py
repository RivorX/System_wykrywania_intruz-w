from __future__ import annotations
from datetime import datetime
import json
import math
import os
from pathlib import Path
from typing import Any
import cv2
import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import QMessageBox, QTableWidgetItem
from utils.config_utils import resolve_path, save_json
from utils.inference_utils import open_video_file_capture
from monitor.common import EVENT_IMAGE_SUFFIXES, EVENT_VIDEO_SUFFIXES, _to_relative_or_abs

_EVENTS_INITIAL_RENDER_LIMIT = 300
_EVENTS_RENDER_PAGE_SIZE = 300


class EventsArchiveMixin:
    def _managed_event_path(self, file_value: str | Path) -> Path | None:
        """Return an event media path only when it stays inside the event folder."""
        if not str(file_value).strip():
            return None
        try:
            path = resolve_path(file_value).resolve()
            root = self.events_output_dir.resolve()
            path.relative_to(root)
            if path.suffix.lower() not in EVENT_IMAGE_SUFFIXES | EVENT_VIDEO_SUFFIXES:
                return None
            return path
        except (OSError, ValueError, RuntimeError):
            return None

    @staticmethod
    def _read_event_index(path: Path) -> list:
        if not path.exists():
            return []
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Cannot read event index {path}: {exc}") from exc
        entries = payload.get("events") if isinstance(payload, dict) else payload
        if not isinstance(entries, list):
            raise ValueError(f"Invalid event index: {path}")
        return entries

    def _load_event_entries(self) -> None:
        self.events_output_dir.mkdir(parents=True, exist_ok=True)
        self.event_entries = []

        if not self.events_index_path.exists():
            if hasattr(self, "events_period_combo"):
                self._refresh_events_filter_controls()
            if hasattr(self, "events_table"):
                self._refresh_events_table()
            return

        raw_entries = self._read_event_index(self.events_index_path)
        loaded_entries: list[dict[str, Any]] = []
        for raw in raw_entries:
            if not isinstance(raw, dict):
                continue
            file_value = str(raw.get("file", "")).strip()
            if not file_value:
                continue
            file_path = self._managed_event_path(file_value)
            if file_path is None or not file_path.is_file():
                continue
            try:
                timestamp = float(raw.get("timestamp", 0.0) or 0.0)
            except (TypeError, ValueError, OverflowError):
                timestamp = 0.0
            if not math.isfinite(timestamp):
                timestamp = 0.0
            if timestamp <= 0.0:
                timestamp = file_path.stat().st_mtime
            loaded_entries.append(
                {
                    "timestamp": timestamp,
                    "source": str(raw.get("source", "source")),
                    "mode": str(raw.get("mode", "day")),
                    "persons": self._event_int(raw.get("persons", 0)),
                    "intruders": self._event_int(raw.get("intruders", raw.get("persons", 0))),
                    "visible_sec": self._event_float(raw.get("visible_sec", 0.0)),
                    "alert": bool(raw.get("alert", False)),
                    "file": _to_relative_or_abs(file_path),
                }
            )

        loaded_entries.sort(key=lambda item: float(item.get("timestamp", 0.0)))
        self.event_entries = loaded_entries
        if self._enforce_event_retention_limit():
            self._save_event_entries_index()
        if hasattr(self, "events_period_combo"):
            self._refresh_events_filter_controls()
        if hasattr(self, "events_table"):
            self._refresh_events_table()

    def _save_event_entries_index(self) -> None:
        try:
            save_json(self.events_index_path, {"version": 1, "events": self.event_entries})
        except OSError as exc:
            self._log(f"[warn] Nie zapisano indeksu zdarzeń: {exc}")

    @staticmethod
    def _event_int(value: Any) -> int:
        try:
            return int(value or 0)
        except (TypeError, ValueError, OverflowError):
            return 0

    @staticmethod
    def _event_float(value: Any) -> float:
        try:
            result = float(value or 0.0)
        except (TypeError, ValueError, OverflowError):
            return 0.0
        return result if math.isfinite(result) else 0.0

    def _event_datetime(self, entry: dict[str, Any]) -> datetime | None:
        timestamp = float(entry.get("timestamp", 0.0) or 0.0)
        if timestamp <= 0.0:
            return None
        try:
            return datetime.fromtimestamp(timestamp)
        except Exception:  # noqa: BLE001
            return None

    def _event_period_options(self) -> list[tuple[str, dict[str, str]]]:
        now_date = datetime.now().date()
        seen_weeks: set[str] = set()
        seen_months: set[str] = set()
        seen_years: set[str] = set()
        day_items: list[tuple[str, dict[str, str]]] = []
        week_items: list[tuple[str, dict[str, str]]] = []
        month_items: list[tuple[str, dict[str, str]]] = []
        year_items: list[tuple[str, dict[str, str]]] = []

        # Period choices depend on local calendar dates, not individual clips.
        dates = {dt.date() for entry in self.event_entries if (dt := self._event_datetime(entry))}
        for event_date in sorted(dates, reverse=True):
            diff_days = (now_date - event_date).days
            iso_date = event_date.isoformat()
            if 0 <= diff_days <= 6:
                if diff_days == 0:
                    label = f"Dzisiaj ({iso_date})"
                elif diff_days == 1:
                    label = f"Wczoraj ({iso_date})"
                else:
                    label = f"{iso_date} ({diff_days} dni temu)"
                day_items.append((label, {"kind": "day", "value": iso_date}))
                continue

            iso_year, iso_week, _iso_weekday = event_date.isocalendar()
            week_key = f"{iso_year}-W{iso_week:02d}"
            if week_key not in seen_weeks:
                seen_weeks.add(week_key)
                week_items.append((f"Tydzien {week_key}", {"kind": "week", "value": week_key}))

            month_key = iso_date[:7]
            if month_key not in seen_months:
                seen_months.add(month_key)
                month_items.append((f"Miesiac {month_key}", {"kind": "month", "value": month_key}))

            year_key = iso_date[:4]
            if year_key not in seen_years:
                seen_years.add(year_key)
                year_items.append((f"Rok {year_key}", {"kind": "year", "value": year_key}))

        items: list[tuple[str, dict[str, str]]] = [("Wszystkie zdarzenia", {"kind": "all", "value": "all"})]
        items.extend(day_items)
        items.extend(week_items)
        items.extend(month_items)
        items.extend(year_items)
        return items

    def _refresh_events_filter_controls(self) -> None:
        if not hasattr(self, "events_period_combo") or self.events_period_combo is None:
            return

        current_period = self.events_period_combo.currentData()
        current_camera = (
            self.events_camera_combo.currentData() if hasattr(self, "events_camera_combo") else None
        )

        self.events_period_combo.blockSignals(True)
        self.events_camera_combo.blockSignals(True)
        try:
            self.events_period_combo.clear()
            for label, payload in self._event_period_options():
                self.events_period_combo.addItem(label, payload)

            self.events_camera_combo.clear()
            self.events_camera_combo.addItem("Wszystkie kamery", "all")
            camera_names = {
                str(entry.get("source", "")).strip()
                for entry in self.event_entries
                if str(entry.get("source", "")).strip()
            }
            camera_names.update(
                str(source.get("name", "")).strip()
                for source in self.sources
                if str(source.get("name", "")).strip()
            )
            for camera_name in sorted(camera_names):
                self.events_camera_combo.addItem(camera_name, camera_name)

            period_index = self.events_period_combo.findData(current_period)
            self.events_period_combo.setCurrentIndex(0 if period_index < 0 else period_index)
            camera_index = self.events_camera_combo.findData(current_camera)
            self.events_camera_combo.setCurrentIndex(0 if camera_index < 0 else camera_index)
        finally:
            self.events_period_combo.blockSignals(False)
            self.events_camera_combo.blockSignals(False)

    def _event_matches_period(self, entry_dt: datetime, period_payload: dict[str, str] | None) -> bool:
        if not isinstance(period_payload, dict):
            return True
        kind = str(period_payload.get("kind", "all"))
        value = str(period_payload.get("value", "all"))
        if kind == "all":
            return True
        if kind == "day":
            return entry_dt.strftime("%Y-%m-%d") == value
        if kind == "week":
            iso_year, iso_week, _weekday = entry_dt.isocalendar()
            return f"{iso_year}-W{iso_week:02d}" == value
        if kind == "month":
            return entry_dt.strftime("%Y-%m") == value
        if kind == "year":
            return entry_dt.strftime("%Y") == value
        return True

    @staticmethod
    def _event_matches_hour_filter(entry_dt: datetime, from_time, to_time) -> bool:
        entry_time = entry_dt.time()
        if from_time <= to_time:
            return from_time <= entry_time <= to_time
        return entry_time >= from_time or entry_time <= to_time

    def _event_group_header_label(self, entry_dt: datetime) -> str:
        weekday_names = {
            0: "Poniedzialek",
            1: "Wtorek",
            2: "Sroda",
            3: "Czwartek",
            4: "Piatek",
            5: "Sobota",
            6: "Niedziela",
        }
        month_names = {
            1: "Styczen",
            2: "Luty",
            3: "Marzec",
            4: "Kwiecien",
            5: "Maj",
            6: "Czerwiec",
            7: "Lipiec",
            8: "Sierpien",
            9: "Wrzesien",
            10: "Pazdziernik",
            11: "Listopad",
            12: "Grudzien",
        }

        now_date = datetime.now().date()
        event_date = entry_dt.date()
        diff_days = (now_date - event_date).days
        if diff_days == 0:
            return f"Dzisiaj - {event_date.strftime('%Y-%m-%d')}"
        if diff_days == 1:
            return f"Wczoraj - {event_date.strftime('%Y-%m-%d')}"
        if 0 <= diff_days <= 6:
            return f"{weekday_names.get(entry_dt.weekday(), event_date.strftime('%A'))} - {event_date.strftime('%Y-%m-%d')}"
        return month_names.get(entry_dt.month, entry_dt.strftime("%Y-%m"))

    def _event_group_key(self, entry_dt: datetime) -> str:
        now_date = datetime.now().date()
        event_date = entry_dt.date()
        diff_days = (now_date - event_date).days
        if 0 <= diff_days <= 6:
            return f"day:{event_date.isoformat()}"
        return f"month:{entry_dt.strftime('%Y-%m')}"

    def _filtered_event_rows(self) -> list[tuple[int, dict[str, Any], datetime]]:
        selected_camera = (
            str(self.events_camera_combo.currentData() or "all")
            if hasattr(self, "events_camera_combo")
            else "all"
        )
        selected_mode = (
            str(self.events_mode_combo.currentData() or "all")
            if hasattr(self, "events_mode_combo")
            else "all"
        )
        period_payload = (
            self.events_period_combo.currentData()
            if hasattr(self, "events_period_combo")
            else {"kind": "all", "value": "all"}
        )
        exact_day_enabled = (
            hasattr(self, "events_exact_day_checkbox") and self.events_exact_day_checkbox.isChecked()
        )
        exact_day_value = (
            self.events_exact_day_edit.date().toString("yyyy-MM-dd") if exact_day_enabled else ""
        )
        hours = None
        if hasattr(self, "events_hour_filter_checkbox") and self.events_hour_filter_checkbox.isChecked():
            hours = (self.events_hour_from_edit.time().toPyTime(), self.events_hour_to_edit.time().toPyTime())

        filtered: list[tuple[int, dict[str, Any], datetime]] = []
        for entry_index in range(len(self.event_entries) - 1, -1, -1):
            entry = self.event_entries[entry_index]
            source_text = str(entry.get("source", "")).strip()
            if selected_camera not in {"", "all"} and source_text != selected_camera:
                continue

            mode_text = str(entry.get("mode", "day")).strip().lower()
            if selected_mode not in {"", "all"} and mode_text != selected_mode:
                continue

            dt = self._event_datetime(entry)
            if dt is None:
                continue

            if exact_day_enabled and dt.date().isoformat() != exact_day_value:
                continue
            if not self._event_matches_period(dt, period_payload):
                continue
            if hours and not self._event_matches_hour_filter(dt, *hours):
                continue
            filtered.append((entry_index, entry, dt))
        return filtered

    def _filtered_event_entries(self) -> list[tuple[int, dict[str, Any]]]:
        """Compatibility view for callers that only need the indexed entries."""
        return [(entry_index, entry) for entry_index, entry, _dt in self._filtered_event_rows()]

    def _schedule_events_table_refresh(self, *_args: Any) -> None:
        self._events_render_limit = _EVENTS_INITIAL_RENDER_LIMIT
        if not hasattr(self, "_events_filter_timer") or self._events_filter_timer is None:
            self._refresh_events_table()
            return
        self._events_filter_timer.start(120)

    def _show_more_events(self) -> None:
        self._events_render_limit = (
            getattr(self, "_events_render_limit", _EVENTS_INITIAL_RENDER_LIMIT) + _EVENTS_RENDER_PAGE_SIZE
        )
        self._refresh_events_table()

    def _enforce_event_retention_limit(self) -> bool:
        max_saved = int(self.events_max_saved)
        if max_saved <= 0:
            return False
        excess = len(self.event_entries) - max_saved
        if excess <= 0:
            return False

        removed = self.event_entries[:excess]
        failed = self._remove_indexed_files(removed)
        self.event_entries = failed + self.event_entries[excess:]
        return len(failed) != len(removed)

    def _remove_indexed_files(self, entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
        failed = []
        for entry in entries:
            path = self._managed_event_path(entry.get("file", ""))
            if path is None:
                continue
            try:
                path.unlink(missing_ok=True)
            except OSError as exc:
                failed.append(entry)
                self._log(f"[warn] Nie usunięto nagrania {path}: {exc}")
        return failed

    def _refresh_events_table(self, *_args: Any, select_newest: bool = False) -> None:
        if not hasattr(self, "events_table"):
            return
        if hasattr(self, "_events_filter_timer") and self._events_filter_timer.isActive():
            self._events_filter_timer.stop()

        if getattr(self, "_archive_dirty", False):
            self._refresh_events_filter_controls()
            self._archive_dirty = False
        self.events_table.blockSignals(True)
        self._event_table_updating = True
        try:
            ordered = self._filtered_event_rows()
            render_limit = max(
                _EVENTS_INITIAL_RENDER_LIMIT,
                int(getattr(self, "_events_render_limit", _EVENTS_INITIAL_RENDER_LIMIT)),
            )
            visible_entries = ordered[:render_limit]
            self.events_table.clearSpans()
            self.events_table.clearSelection()
            self.events_table.setCurrentCell(-1, -1)
            rows_to_render: list[tuple[str, Any]] = []
            previous_group_key = ""
            for entry_index, entry, dt in visible_entries:
                group_key = self._event_group_key(dt)
                if group_key != previous_group_key:
                    rows_to_render.append(("group", self._event_group_header_label(dt)))
                    previous_group_key = group_key
                rows_to_render.append(("event", (entry_index, entry, dt)))

            self.events_table.setRowCount(len(rows_to_render))
            for row, (row_kind, payload) in enumerate(rows_to_render):
                if row_kind == "group":
                    header_item = QTableWidgetItem(str(payload))
                    header_item.setFlags(Qt.ItemFlag.ItemIsEnabled)
                    header_item.setForeground(QColor("#d9e7ff"))
                    header_item.setBackground(QColor("#243041"))
                    header_item.setTextAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
                    header_font = header_item.font()
                    header_font.setPointSize(max(12, header_font.pointSize() + 2))
                    header_font.setBold(True)
                    header_item.setFont(header_font)
                    self.events_table.setSpan(row, 0, 1, self.events_table.columnCount())
                    self.events_table.setItem(row, 0, header_item)
                    for col in range(1, self.events_table.columnCount()):
                        filler_item = QTableWidgetItem("")
                        filler_item.setFlags(Qt.ItemFlag.NoItemFlags)
                        filler_item.setBackground(QColor("#243041"))
                        self.events_table.setItem(row, col, filler_item)
                    continue

                entry_index, entry, dt = payload
                date_text = dt.strftime("%Y-%m-%d")
                hour_text = dt.strftime("%H:%M:%S")
                source_text = str(entry.get("source", "source"))
                mode_raw = str(entry.get("mode", "day")).strip().lower()
                mode_text = "Dzień" if mode_raw == "day" else "Noc" if mode_raw == "night" else mode_raw
                persons_text = str(int(entry.get("persons", 0) or 0))
                visible_text = f"{float(entry.get('visible_sec', 0.0) or 0.0):.1f}"
                file_text = str(entry.get("file", ""))

                values = [
                    date_text,
                    hour_text,
                    source_text,
                    mode_text,
                    persons_text,
                    visible_text + " s",
                    Path(file_text).name,
                ]
                for col, text in enumerate(values):
                    item = QTableWidgetItem(text)
                    if col == 6:
                        item.setToolTip(file_text)
                    item.setData(Qt.ItemDataRole.UserRole, int(entry_index))
                    if row % 2 == 0:
                        item.setBackground(QColor("#141b25"))
                    else:
                        item.setBackground(QColor("#101722"))
                    item.setForeground(QColor("#edf2fb"))
                    self.events_table.setItem(row, col, item)

            if hasattr(self, "events_status_label"):
                self.events_status_label.setText(
                    f"Widoczne: {len(visible_entries)} / {len(ordered)} · Archiwum: {len(self.event_entries)}"
                )
        finally:
            self._event_table_updating = False
            self.events_table.blockSignals(False)

        if hasattr(self, "events_empty_label"):
            self.events_empty_label.setText(
                "Brak zapisanych zdarzeń. Sprawdź opcję zapisu w ustawieniach monitoringu."
                if not self.event_entries
                else "Brak wyników dla wybranych filtrów. Zmień zakres, kamerę lub tryb."
            )
            self.events_stack.setCurrentIndex(0 if ordered else 1)
            self.events_preview.setVisible(bool(ordered))
            self._sync_event_actions()
            if hasattr(self, "events_show_more_btn"):
                self.events_show_more_btn.setVisible(len(visible_entries) < len(ordered))
                self.events_show_more_btn.setEnabled(len(visible_entries) < len(ordered))

        if select_newest and self.events_table.rowCount() > 0:
            for row in range(self.events_table.rowCount()):
                item = self.events_table.item(row, 0)
                if item is not None and item.data(Qt.ItemDataRole.UserRole) is not None:
                    self.events_table.setCurrentCell(row, 0)
                    break
        elif self.events_table.rowCount() > 0:
            self.events_preview.set_frame(None)
            self.events_preview.setText("Wybierz zdarzenie z listy, aby wyświetlić podgląd.")
        elif self.events_table.rowCount() <= 0:
            self.events_preview.set_frame(None)
            self.events_preview.setText(
                "Brak zapisanych zdarzeń."
                if not self.event_entries
                else "Brak wyników dla wybranych filtrów."
            )

    def _get_selected_event_entry(self) -> dict[str, Any] | None:
        if not hasattr(self, "events_table"):
            return None
        row = self.events_table.currentRow()
        if row < 0:
            return None
        item = self.events_table.item(row, 0)
        if item is None:
            return None
        index_value = item.data(Qt.ItemDataRole.UserRole)
        if index_value is None:
            return None
        try:
            entry_index = int(index_value)
        except Exception:  # noqa: BLE001
            return None
        if entry_index < 0 or entry_index >= len(self.event_entries):
            return None
        return self.event_entries[entry_index]

    def _on_event_table_selection_changed(self) -> None:
        if self._event_table_updating:
            return
        entry = self._get_selected_event_entry()
        if entry is None:
            self.events_preview.set_frame(None)
            self.events_preview.setText("Brak wybranego zdarzenia.")
            return

        file_path = self._managed_event_path(str(entry.get("file", "")))
        if file_path is None or not file_path.is_file():
            self.events_preview.set_frame(None)
            self.events_preview.setText("Plik zdarzenia nie istnieje.")
            return

        frame: np.ndarray | None = None
        suffix = file_path.suffix.lower()
        if suffix in EVENT_IMAGE_SUFFIXES:
            try:
                raw_data = np.fromfile(str(file_path), dtype=np.uint8)
                frame = cv2.imdecode(raw_data, cv2.IMREAD_COLOR)
            except Exception:  # noqa: BLE001
                frame = None
        else:
            capture = open_video_file_capture(file_path)
            try:
                if capture.isOpened():
                    ok, first_frame = capture.read()
                    if ok and first_frame is not None:
                        frame = first_frame
            except Exception:  # noqa: BLE001
                frame = None
            finally:
                try:
                    capture.release()
                except Exception:  # noqa: BLE001
                    pass
        if frame is None:
            self.events_preview.set_frame(None)
            self.events_preview.setText("Nie można wczytać pliku zdarzenia.")
            return
        self.events_preview.set_frame(frame)

    def _play_selected_event(self) -> None:
        entry = self._get_selected_event_entry()
        if entry is None:
            return
        path = self._managed_event_path(str(entry.get("file", "")))
        if path is None or not path.is_file():
            QMessageBox.warning(self, "Zdarzenia", "Plik nagrania nie jest dostępny.")
            return
        self.recording_path_edit.setText(str(path))
        self._open_recording(path)
        if self.recording_capture is not None:
            self.main_tabs.setCurrentIndex(0)
            self.preview_tabs.setCurrentIndex(1)
            self._recording_play()

    def _open_selected_event_file(self) -> None:
        entry = self._get_selected_event_entry()
        if entry is None:
            QMessageBox.information(self, "Zdarzenia", "Wybierz zdarzenie z listy.")
            return

        file_path = self._managed_event_path(str(entry.get("file", "")))
        if file_path is None or not file_path.is_file():
            QMessageBox.warning(self, "Zdarzenia", f"Plik nie istnieje:\n{file_path}")
            return

        try:
            if hasattr(os, "startfile"):
                os.startfile(str(file_path))  # type: ignore[attr-defined]
            else:
                QMessageBox.information(self, "Zdarzenia", f"Ścieżka pliku:\n{file_path}")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Zdarzenia", f"Nie można otworzyć pliku:\n{exc}")

    def _clear_all_events(self) -> None:
        if not self.event_entries and not self.events_output_dir.exists():
            QMessageBox.information(self, "Zdarzenia", "Brak zapisanych zdarzeń.")
            return

        reply = QMessageBox.question(
            self,
            "Zdarzenia",
            "Usunąć wszystkie zapisane zdarzenia?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        self.event_entries = self._remove_indexed_files(self.event_entries)
        self._save_event_entries_index()
        if hasattr(self, "events_period_combo"):
            self._refresh_events_filter_controls()
        self._refresh_events_table()
        self._log(f"Po czyszczeniu pozostało nagrań: {len(self.event_entries)}")
