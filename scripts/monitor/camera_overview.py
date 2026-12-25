"""Operator overview. Build the per-source list only when the operator opens it."""

from __future__ import annotations

import time
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QMenu, QToolButton


_STATUS = {
    "eof": "Koniec nagrania", "no-frame": "Brak obrazu", "AI timeout": "Brak wyniku AI",
    "AI error": "Błąd AI", "stop": "Zatrzymana", "idle": "Łączenie", "AI ...": "Oczekiwanie na AI",
}


def camera_state(runtime):
    """Sort alarms first, then unavailable cameras, then pending and healthy."""
    if runtime is None:
        return 2, "Łączenie"
    if runtime.alert:
        return 0, "ALARM"
    if runtime.status in ("no-frame", "eof", "AI error", "AI timeout"):
        return 1, _STATUS[runtime.status]
    if runtime.status == "ok" and runtime.last_infer_ts:
        return 3, "OK"
    return 2, _STATUS.get(runtime.status, "Oczekiwanie na AI")


class CameraOverviewMixin:
    def _make_camera_overview(self):
        button = QToolButton(self.monitor_controls)
        button.setObjectName("cameraOverview")
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        button.setStyleSheet("""
            QToolButton#cameraOverview { background: #123631; color: #a0f1d7;
                border: 1px solid #27675c; border-radius: 6px; padding: 5px 16px 5px 9px;
                font-weight: 600; }
            QToolButton#cameraOverview[level="alarm"] { background: #49232f;
                color: #ffc0c9; border-color: #9c4354; }
            QToolButton#cameraOverview[level="pending"] { background: #3b3020;
                color: #ffda95; border-color: #81643a; }
            QToolButton#cameraOverview:hover, QToolButton#cameraOverview:focus {
                border-color: #aae9ff; }
        """)
        menu = QMenu(button)
        menu.setStyleSheet("""
            QMenu { background: #101e2c; color: #e7f2fc; border: 1px solid #375167; padding: 5px;
                menu-scrollable: 1; }
            QMenu::item { padding: 7px 16px; }
            QMenu::item:selected { background: #215465; color: white; }
            QMenu::item:disabled { color: #a0b7cb; }
            QMenu::separator { height: 1px; background: #344a5c; margin: 4px; }
        """)
        menu.aboutToShow.connect(self._populate_camera_overview)
        button.setMenu(menu)
        button.hide()
        return button

    def _refresh_camera_overview(self, sources, now, *, force=False):
        button = getattr(self, "camera_overview", None)
        if button is None or (not force and now < getattr(self, "_overview_due", 0.)):
            return
        self._overview_due = now + .25
        if not self.live_running or not sources:
            button.hide()
            self._overview_signature = None
            return
        counts = [0, 0, 0, 0]
        for source in sources:
            counts[camera_state(self.runtimes.get(source["name"]))[0]] += 1
        alarms, failures, pending, healthy = counts
        total = len(sources)
        level = "alarm" if alarms else "pending" if failures or pending else "ok"
        compact = self.width() < 1050
        signature = (*counts, compact)
        if signature != getattr(self, "_overview_signature", None):
            self._overview_signature = signature
            text = f"Alarmy: {alarms}" if alarms else f"Kamery OK: {healthy}/{total}"
            if failures:
                text = (text + "  ·  " if alarms else "") + f"Problemy: {failures}"
            if compact:
                text = (f"Alarmy: {alarms}" if alarms else
                        f"Problemy: {failures}" if failures else f"OK: {healthy}/{total}")
            description = (f"Alarmy: {alarms}   •   Problemy: {failures}\n"
                           f"Oczekiwanie: {pending}   •   OK: {healthy}\n"
                           "Wybierz kamerę z listy, aby powiększyć obraz.")
            if button.property("level") != level:
                button.setProperty("level", level)
                button.style().unpolish(button)
                button.style().polish(button)
            button.setText(text)
            jump = self.monitor_jump
            jump.setText(f"Alarmy: {alarms}" if alarms else
                         f"Problemy: {failures}" if failures else f"●  Aktywny ({total})")
            jump.setProperty("attention", level)
            jump.style().unpolish(jump)
            jump.style().polish(jump)
            button.setAccessibleName("Stan kamer. " + description)
            button.setToolTip(description)
        if button.isHidden():
            button.show()

    def _populate_camera_overview(self):
        menu = self.camera_overview.menu()
        menu.clear()
        rows = []
        modes = set()
        for source in self._get_enabled_sources():
            name = source["name"]
            rt = self.runtimes.get(name)
            priority, state = camera_state(rt)
            info = state
            if rt is not None and rt.last_infer_ts:
                modes.add(rt.mode)
                delay = max(0, round((rt.last_infer_ts - rt.evidence_ts) * 1000))
                info += f"  ·  {rt.person_count} os.  ·  AI {rt.infer_fps:.0f} kl./s  ·  {delay} ms"
            rows.append((priority, name, info))
        menu.addAction("Stan kamer  ·  " + time.strftime("%H:%M:%S")).setEnabled(False)
        if len(modes) == 1:
            model = self._active_inference_model(next(iter(modes)))
            slots = getattr(model, "batch_slots", 0)
            if slots and model.batch_backend in ("DirectML", "TensorRT"):
                fill = min(100, 100 * model.batch_frames / slots)
                menu.addAction(
                    f"{model.batch_backend}  ·  do {model.batch_size} kl.  ·  "
                    f"wypełnienie paczek od wczytania modelu: {fill:.0f}%"
                ).setEnabled(False)
        previous = None
        for priority, name, info in sorted(rows, key=lambda row: row[0]):
            if priority != previous:
                menu.addSeparator()
                previous = priority
            title = name.replace("&", "&&").replace("\t", " ").replace("\n", " ")
            action = menu.addAction(f"{title}\t{info}")
            action.triggered.connect(lambda _checked=False, target=name: self._inspect_camera(target))

    def _inspect_camera(self, name):
        if not self.live_running or name not in self.runtimes:
            return
        if not any(s["name"] == name for s in self._get_enabled_sources()):
            return
        self._show_live_preview()
        if self.main_tabs.currentIndex() == 0:
            self._on_tile_clicked(name)
