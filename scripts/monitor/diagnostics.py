"""Bounded log display, export and live timing summaries."""

from __future__ import annotations

import math
import time
from PyQt6.QtGui import QTextCursor
from PyQt6.QtWidgets import QMessageBox
from utils.config_utils import resolve_path
from utils.inference_utils import redact_stream_url


class DiagnosticsMixin:
    def _log(self, message: str) -> None:
        timestamp = time.strftime("%H:%M:%S")
        line = f"[{timestamp}] {redact_stream_url(message)}"
        self._log_entries.append(line)
        if self.console_logs_enabled:
            print(line)
        if hasattr(self, "logs_text") and self.logs_text is not None:
            self._pending_log_lines.append(line)
            if self.main_tabs.currentIndex() == self.logs_index and not self._log_flush_timer.isActive():
                self._log_flush_timer.start(self._log_flush_interval_ms)

    def _debug_console(self, message: str) -> None:
        if not self.debug_enabled or not self.debug_console_enabled:
            return
        timestamp = time.strftime("%H:%M:%S")
        print(f"[debug {timestamp}] {redact_stream_url(message)}")

    def _profile_add(self, stage: str, elapsed_sec: float, *, units: int = 1) -> None:
        if not self.debug_enabled or not self.debug_profiling_enabled:
            return
        safe_units = max(1, int(units))
        safe_elapsed = max(0.0, float(elapsed_sec))
        with self._debug_profile_lock:
            entry = self._debug_profile_stats.setdefault(
                stage,
                {"total_sec": 0.0, "count": 0.0, "max_ms": 0.0},
            )
            entry["total_sec"] += safe_elapsed
            entry["count"] += float(safe_units)
            entry["max_ms"] = max(float(entry.get("max_ms", 0.0)), (safe_elapsed * 1000.0) / safe_units)
            if stage == "uniform":
                self._debug_uniform_samples_ms.append((safe_elapsed * 1000.0) / safe_units)

    def _maybe_flush_debug_profile(self) -> None:
        if not self.debug_enabled or not self.debug_profiling_enabled:
            return
        now_ts = time.perf_counter()
        if (now_ts - self._debug_profile_last_flush_ts) < self.debug_profile_interval_sec:
            return

        with self._debug_profile_lock:
            snapshot = dict(self._debug_profile_stats)
            self._debug_profile_stats.clear()
            uniform_samples = sorted(float(value) for value in self._debug_uniform_samples_ms)
            self._debug_uniform_samples_ms.clear()
            self._debug_profile_last_flush_ts = now_ts

        if not snapshot:
            return

        parts: list[str] = []
        for stage in sorted(snapshot.keys()):
            entry = snapshot[stage]
            count = max(1.0, float(entry.get("count", 0.0)))
            total_ms = float(entry.get("total_sec", 0.0)) * 1000.0
            avg_ms = total_ms / count
            max_ms = float(entry.get("max_ms", 0.0))
            parts.append(f"{stage}: avg={avg_ms:.2f}ms max={max_ms:.2f}ms n={int(round(count))}")

        if uniform_samples:
            p95_index = min(len(uniform_samples) - 1, max(0, int(math.ceil(len(uniform_samples) * 0.95)) - 1))
            parts.append(f"uniform_p95={uniform_samples[p95_index]:.2f}ms")

        self._debug_console("profile | " + " | ".join(parts))

    def _flush_logs_widget(self) -> None:
        if not hasattr(self, "logs_text") or self.logs_text is None:
            return
        if not self._pending_log_lines or self.main_tabs.currentIndex() != self.logs_index:
            return

        if (
            len(self._pending_log_lines) > self._log_flush_batch_size
            and self.logs_follow_checkbox.isChecked()
        ):
            # Rebuild once after a long hidden interval instead of replaying timers.
            self._pending_log_lines.clear()
            self.logs_text.setPlainText("".join(f"{line}\n" for line in self._log_entries))
            self.logs_text.moveCursor(QTextCursor.MoveOperation.End)
            return
        n = min(len(self._pending_log_lines), self._log_flush_batch_size)
        chunk = [self._pending_log_lines.popleft() for _ in range(n)]
        cursor = self.logs_text.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertText("".join(f"{line}\n" for line in chunk))
        if self.logs_follow_checkbox.isChecked():
            self.logs_text.setTextCursor(cursor)
            self.logs_text.ensureCursorVisible()

        if self._pending_log_lines:
            self._log_flush_timer.start(self._log_flush_interval_ms)

    def _clear_logs(self) -> None:
        self._log_entries.clear()
        self._pending_log_lines.clear()
        if self._log_flush_timer.isActive():
            self._log_flush_timer.stop()
        self.logs_text.clear()
        self._log("Wyczyszczono dziennik.")

    def _export_logs(self) -> None:
        if not self._log_entries:
            QMessageBox.information(self, "Logi", "Brak wpisów do wyeksportowania.")
            return

        logs_dir = resolve_path("logs/app/logs")
        output_path = logs_dir / f"app_{time.strftime('%Y%m%d_%H%M%S')}.log"

        try:
            logs_dir.mkdir(parents=True, exist_ok=True)
            output_path.write_text("\n".join(self._log_entries) + "\n", encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Logi", f"Nie udało się zapisać dziennika:\n{exc}")
            return

        QMessageBox.information(self, "Logi", f"Zapisano dziennik w pliku:\n{output_path}")
