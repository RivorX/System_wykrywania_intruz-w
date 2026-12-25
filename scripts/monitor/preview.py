from __future__ import annotations
import math
from monitor.common import _clamp
from monitor.widgets import VideoTile, FullscreenVideoWindow


class PreviewMixin:
    def _ensure_tile(self, source_name: str) -> VideoTile:
        tile = self.tiles.get(source_name)
        if tile is not None:
            tile.set_header_visibility(self.live_tile_header_visible)
            return tile

        tile = VideoTile(source_name)
        tile.clicked.connect(self._on_tile_clicked)
        tile.right_clicked.connect(self._on_tile_right_clicked)
        tile.zoom_delta.connect(self._on_tile_zoom_delta)
        tile.pan_delta.connect(self._on_tile_pan_delta)
        tile.set_header_visibility(self.live_tile_header_visible)
        self.tiles[source_name] = tile
        return tile

    def _clear_live_grid(self) -> None:
        while self.live_grid_layout.count() > 0:
            item = self.live_grid_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)

    def _auto_grid_dimensions(self, count: int) -> tuple[int, int]:
        if count <= 1:
            return 1, 1

        viewport = self.live_scroll.viewport().size()
        width = max(1, viewport.width())
        height = max(1, viewport.height())
        spacing_x = max(0, int(self.live_grid_layout.horizontalSpacing()))
        spacing_y = max(0, int(self.live_grid_layout.verticalSpacing()))
        target_aspect = 16.0 / 9.0

        best_cols = 1
        best_rows = count
        best_score = -1.0
        best_empty = count

        for cols in range(1, count + 1):
            rows = int(math.ceil(count / cols))
            tile_w = (width - max(0, cols - 1) * spacing_x) / float(cols)
            tile_h = (height - max(0, rows - 1) * spacing_y) / float(rows)
            if tile_w <= 1 or tile_h <= 1:
                continue

            fit_w = min(tile_w, tile_h * target_aspect)
            fit_h = min(tile_h, tile_w / target_aspect)
            visible_area = max(1.0, fit_w * fit_h)

            empty_slots = max(0, cols * rows - count)
            empty_penalty = 0.08 * empty_slots * visible_area
            score = visible_area - empty_penalty

            if (
                score > best_score + 1e-6
                or (abs(score - best_score) <= 1e-6 and empty_slots < best_empty)
                or (abs(score - best_score) <= 1e-6 and empty_slots == best_empty and rows < best_rows)
            ):
                best_cols = cols
                best_rows = rows
                best_score = score
                best_empty = empty_slots

        return best_cols, best_rows

    def _apply_grid_tile_sizes(self, names_to_show: list[str], columns: int, rows: int) -> None:
        viewport = self.live_scroll.viewport().size()
        margins = self.live_grid_layout.contentsMargins()
        spacing_x = max(0, int(self.live_grid_layout.horizontalSpacing()))
        spacing_y = max(0, int(self.live_grid_layout.verticalSpacing()))

        avail_w = max(1, viewport.width() - margins.left() - margins.right())
        avail_h = max(1, viewport.height() - margins.top() - margins.bottom())

        cell_w = max(1, int((avail_w - max(0, columns - 1) * spacing_x) / max(1, columns)))
        cell_h = max(1, int((avail_h - max(0, rows - 1) * spacing_y) / max(1, rows)))

        used_w = (cell_w * columns) + (max(0, columns - 1) * spacing_x)
        used_h = (cell_h * rows) + (max(0, rows - 1) * spacing_y)
        target_w = max(viewport.width(), used_w + margins.left() + margins.right())
        target_h = max(viewport.height(), used_h + margins.top() + margins.bottom())

        self.live_grid_widget.setMinimumSize(target_w, target_h)
        self.live_grid_widget.resize(target_w, target_h)

        for source_name in names_to_show:
            tile = self.tiles.get(source_name)
            if tile is None:
                continue
            tile.setFixedSize(cell_w, cell_h)

    def _rebuild_live_layout(self) -> None:
        enabled_sources = self._get_enabled_sources()
        enabled_names = [str(source.get("name", "")) for source in enabled_sources]

        if self.focused_source and self.focused_source not in enabled_names:
            self._close_fullscreen_source()
            self.focused_source = None

        self._sync_monitor_controls()
        if not enabled_names:
            configured = bool(self.sources)
            self.setup_choices.setVisible(not configured)
            self.live_configure.setVisible(configured)
            self.live_empty_title.setText(
                "Wszystkie źródła są wyłączone" if configured else "Skąd chcesz pobrać obraz?"
            )
            self.live_empty_hint.setText(
                "Włącz wybrane źródło na liście, aby rozpocząć monitoring."
                if configured
                else "Wybierz źródło, aby skonfigurować monitoring. Kolejne dodasz w zakładce Źródła."
            )
            self.live_configure.setText("Przejdź do źródeł" if configured else "Dodaj źródło")
        configured_columns = self.runtime_cfg.get("grid_columns", "auto")
        viewport_size = self.live_scroll.viewport().size()
        layout_signature = (
            tuple(enabled_names),
            str(configured_columns),
            int(self.live_tile_spacing),
            int(viewport_size.width()),
            int(viewport_size.height()),
        )
        if getattr(self, "_live_layout_signature", None) == layout_signature:
            return
        self._live_layout_signature = layout_signature

        if not enabled_names:
            self._clear_live_grid()
            self._grid_cells = None
            self.live_scroll.hide()
            self.live_placeholder.show()
            return

        self.live_placeholder.hide()
        self.live_scroll.show()

        names_to_show = enabled_names
        self.live_grid_layout.setContentsMargins(0, 0, 0, 0)
        self.live_grid_layout.setHorizontalSpacing(self.live_tile_spacing)
        self.live_grid_layout.setVerticalSpacing(self.live_tile_spacing)
        if isinstance(configured_columns, int):
            columns = max(1, min(len(names_to_show), configured_columns))
            rows = max(1, int(math.ceil(len(names_to_show) / columns)))
        else:
            text = str(configured_columns).strip().lower()
            if text in {"", "auto", "0"}:
                columns, rows = self._auto_grid_dimensions(len(names_to_show))
            else:
                try:
                    columns = max(1, min(len(names_to_show), int(text)))
                    rows = max(1, int(math.ceil(len(names_to_show) / columns)))
                except ValueError:
                    columns, rows = self._auto_grid_dimensions(len(names_to_show))

        # A window resize rarely changes the grid topology. Keep existing widgets
        # parented to avoid rebuilding every canvas and losing their paint state.
        cells = (tuple(names_to_show), columns, rows)
        if getattr(self, "_grid_cells", None) == cells:
            self._apply_grid_tile_sizes(names_to_show, columns, rows)
            return
        self._clear_live_grid()
        self._grid_cells = cells
        for col in range(self.live_grid_layout.columnCount()):
            self.live_grid_layout.setColumnStretch(col, 0)
        for row in range(self.live_grid_layout.rowCount()):
            self.live_grid_layout.setRowStretch(row, 0)
        for index, source_name in enumerate(names_to_show):
            row = index // columns
            column = index % columns
            tile = self._ensure_tile(source_name)
            tile.set_focus_state(False)
            self.live_grid_layout.addWidget(tile, row, column)

        for col in range(columns):
            self.live_grid_layout.setColumnStretch(col, 1)
        for row in range(rows):
            self.live_grid_layout.setRowStretch(row, 1)
        self._apply_grid_tile_sizes(names_to_show, columns, rows)

    def _on_tile_clicked(self, source_name: str) -> None:
        if self.focused_source == source_name and self._is_fullscreen_visible():
            self._switch_to_grid_view()
            return
        self.focused_source = source_name
        self._open_fullscreen_source(source_name)

    def _on_tile_right_clicked(self, source_name: str) -> None:
        if self.focused_source == source_name and self._is_fullscreen_visible():
            self._switch_to_grid_view()

    def _switch_to_grid_view(self) -> None:
        previous_source = self.focused_source
        self._close_fullscreen_source()
        if previous_source:
            self.zoom_levels[previous_source] = 1.0
            self.pan_offsets[previous_source] = (0.0, 0.0)
        self.focused_source = None
        self._rebuild_live_layout()

    def _ensure_fullscreen_window(self) -> FullscreenVideoWindow:
        if self.fullscreen_window is None:
            self.fullscreen_window = FullscreenVideoWindow()
            self.fullscreen_window.request_close.connect(self._switch_to_grid_view)
            self.fullscreen_window.zoom_delta.connect(
                lambda delta: self._change_focus_zoom(1 if delta > 0 else -1)
            )
            self.fullscreen_window.pan_delta.connect(self._on_fullscreen_pan_delta)
        return self.fullscreen_window

    def _is_fullscreen_visible(self) -> bool:
        return bool(self.fullscreen_window is not None and self.fullscreen_window.isVisible())

    def _open_fullscreen_source(self, source_name: str) -> None:
        window = self._ensure_fullscreen_window()
        window.set_source_name(source_name)
        runtime = self.runtimes.get(source_name)
        if runtime is not None:
            zoom = self.zoom_levels.get(source_name, 1.0)
            pan_x, pan_y = self.pan_offsets.get(source_name, (0.0, 0.0))
            fullscreen_frame = self._build_fullscreen_display_frame(source_name, runtime.last_output)
            window.set_frame(fullscreen_frame, zoom=zoom, pan_x=pan_x, pan_y=pan_y)
        window.showFullScreen()
        window.raise_()
        window.activateWindow()

    def _close_fullscreen_source(self) -> None:
        self._fullscreen_tint = None
        if self.fullscreen_window is not None and self.fullscreen_window.isVisible():
            self.fullscreen_window.hide()

    def _on_fullscreen_pan_delta(self, dx: float, dy: float) -> None:
        if not self.focused_source:
            return

        zoom = self.zoom_levels.get(self.focused_source, 1.0)
        if zoom <= 1.01:
            return

        if self.fullscreen_window is not None and self.fullscreen_window.isVisible():
            width = max(1, self.fullscreen_window.canvas.width())
            height = max(1, self.fullscreen_window.canvas.height())
        else:
            tile = self.tiles.get(self.focused_source)
            if tile is None:
                return
            width = max(1, tile.canvas.width())
            height = max(1, tile.canvas.height())

        pan_x, pan_y = self.pan_offsets.get(self.focused_source, (0.0, 0.0))
        pan_x -= (dx / float(width)) * (2.0 / zoom)
        pan_y -= (dy / float(height)) * (2.0 / zoom)

        self.pan_offsets[self.focused_source] = (
            _clamp(pan_x, -1.0, 1.0),
            _clamp(pan_y, -1.0, 1.0),
        )
        self._refresh_tile(self.focused_source)

    def _update_live_header_toggle_button(self) -> None:
        if not hasattr(self, "live_header_toggle_btn") or self.live_header_toggle_btn is None:
            return
        if self.live_tile_header_visible:
            self.live_header_toggle_btn.setChecked(True)
            self.live_header_toggle_btn.setToolTip("Ukryj górny pasek informacji nad kafelkami kamer.")
        else:
            self.live_header_toggle_btn.setChecked(False)
            self.live_header_toggle_btn.setToolTip("Pokaż górny pasek informacji nad kafelkami kamer.")

    def _update_navigation_toggle_button(self) -> None:
        if not hasattr(self, "navigation_toggle_btn") or self.navigation_toggle_btn is None:
            return
        if self.navigation_tabs_visible:
            tooltip = "Ukryj główne zakładki aplikacji i podzakładki podglądu."
        else:
            tooltip = "Pokaż główne zakładki aplikacji i podzakładki podglądu."
        self.navigation_toggle_btn.setToolTip(tooltip)

    def _set_navigation_tabs_visibility(self, visible: bool, *, persist: bool) -> None:
        visible = bool(visible)
        self.navigation_tabs_visible = visible
        self.main_navigation_widget.setVisible(visible)
        if hasattr(self, "preview_tabs") and self.preview_tabs is not None:
            self.preview_tabs.tabBar().setVisible(visible)
            self.monitor_controls.setVisible(visible)
        if hasattr(self, "navigation_corner_widget") and self.navigation_corner_widget is not None:
            self.navigation_corner_widget.show()
        if hasattr(self, "exit_app_btn") and self.exit_app_btn is not None:
            self.exit_app_btn.show()
        self._update_navigation_toggle_button()

        if persist:
            self._persist_config(show_message=False)

    def _toggle_navigation_tabs_visibility(self) -> None:
        self._set_navigation_tabs_visibility(not self.navigation_tabs_visible, persist=True)

    def _set_live_tile_header_visibility(self, visible: bool, *, persist: bool) -> None:
        visible = bool(visible)
        if self.live_tile_header_visible == visible:
            self._update_live_header_toggle_button()
            return

        self.live_tile_header_visible = visible
        for tile in self.tiles.values():
            tile.set_header_visibility(visible)
        self._update_live_header_toggle_button()

        if self.focused_source:
            self._refresh_tile(self.focused_source)

        if persist:
            self._persist_config(show_message=False)

    def _toggle_live_tile_header_visibility(self) -> None:
        self._set_live_tile_header_visibility(not self.live_tile_header_visible, persist=True)

    def _on_preview_subtab_changed(self, index: int) -> None:
        is_live = int(index) == 0
        if is_live and self.recording_playing:
            self._recording_pause()
        if hasattr(self, "live_header_toggle_btn") and self.live_header_toggle_btn is not None:
            self.live_header_toggle_btn.setVisible(is_live)

    def _update_live_overlay_margin(self) -> None:
        if not hasattr(self, "live_view_layout"):
            return
        self.live_view_layout.setContentsMargins(0, 0, 0, 0)

    def _on_tile_zoom_delta(self, source_name: str, delta: int) -> None:
        if self.focused_source != source_name:
            return
        self._change_focus_zoom(1 if delta > 0 else -1)

    def _change_focus_zoom(self, direction: int) -> None:
        if not self.focused_source:
            return

        current = self.zoom_levels.get(self.focused_source, 1.0)
        scale = 1.12 if direction > 0 else (1.0 / 1.12)
        updated = _clamp(current * scale, 1.0, 8.0)
        self.zoom_levels[self.focused_source] = updated

        if updated <= 1.01:
            self.pan_offsets[self.focused_source] = (0.0, 0.0)

        self._refresh_tile(self.focused_source)

    def _on_tile_pan_delta(self, source_name: str, dx: float, dy: float) -> None:
        if self.focused_source != source_name:
            return

        zoom = self.zoom_levels.get(source_name, 1.0)
        if zoom <= 1.01:
            return

        tile = self.tiles.get(source_name)
        if tile is None:
            return

        width = max(1, tile.canvas.width())
        height = max(1, tile.canvas.height())

        pan_x, pan_y = self.pan_offsets.get(source_name, (0.0, 0.0))
        pan_x -= (dx / float(width)) * (2.0 / zoom)
        pan_y -= (dy / float(height)) * (2.0 / zoom)

        self.pan_offsets[source_name] = (
            _clamp(pan_x, -1.0, 1.0),
            _clamp(pan_y, -1.0, 1.0),
        )
        self._refresh_tile(source_name)
