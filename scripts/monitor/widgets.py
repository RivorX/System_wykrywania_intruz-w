from __future__ import annotations
from typing import Any
import cv2
import numpy as np
from PyQt6.QtCore import QPoint, QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFontMetrics, QImage, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PyQt6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from monitor.common import (
    UNIFORM_TOP_DEFAULT,
    UNIFORM_BOTTOM_DEFAULT,
    _normalize_hex_color,
    _clamp,
)


class VideoCanvas(QLabel):
    clicked = pyqtSignal(str)
    right_clicked = pyqtSignal(str)
    zoom_delta = pyqtSignal(str, int)
    pan_delta = pyqtSignal(str, float, float)

    def __init__(self, source_name: str) -> None:
        super().__init__()
        self.source_name = source_name
        self._frame: np.ndarray | None = None
        self._zoom = 1.0
        self._pan_x = 0.0
        self._pan_y = 0.0
        self._expand_mode = False
        self._scaled = None
        self._pixels = None
        self._image = QImage()
        self._dirty = False
        self._drag_active = False
        self._drag_last_pos: QPoint | None = None
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(64, 36)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setStyleSheet("background-color: #0a111d; color: #a4b7ce; border: 0px;")
        self.empty_message = f"{source_name}\nBrak obrazu"
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setText(self.empty_message)

    def set_expand_mode(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if self._expand_mode == enabled:
            return
        self._expand_mode = enabled
        self._dirty = True
        self.update()

    def set_frame(
        self,
        frame: np.ndarray | None,
        *,
        zoom: float = 1.0,
        pan_x: float = 0.0,
        pan_y: float = 0.0,
    ) -> None:
        self._frame = frame if frame is not None and frame.size else None
        if self._frame is None:
            self._image = QImage()
            self._pixels = self._scaled = None
            self.setText(self.empty_message)
        self.set_transform(zoom, pan_x, pan_y)

    def set_transform(self, zoom: float, pan_x: float, pan_y: float) -> None:
        self._zoom = _clamp(float(zoom), 1.0, 8.0)
        self._pan_x = _clamp(float(pan_x), -1.0, 1.0)
        self._pan_y = _clamp(float(pan_y), -1.0, 1.0)
        self._dirty = True
        self.update()

    def _prepare_image(self) -> None:
        # Qt merges update requests. Resize only the last frame actually painted.
        if not self._dirty or self._frame is None:
            return
        self._dirty = False

        # Crop the visible region before scaling. Even at 8x zoom the intermediate
        # image never exceeds the viewport, regardless of camera resolution.
        frame = self._frame
        height, width = frame.shape[:2]
        if not width or not height:
            self.clear()
            return
        vw, vh = max(1, self.width()), max(1, self.height())
        scale = min(vw / width, vh / height) * self._zoom
        target = min(vw, max(1, round(width * scale))), min(vh, max(1, round(height * scale)))
        cw = min(width, max(1, round(vw / scale)))
        ch = min(height, max(1, round(vh / scale)))
        x = round((width - cw) * (1 + self._pan_x) / 2)
        y = round((height - ch) * (1 + self._pan_y) / 2)
        roi = frame[y : y + ch, x : x + cw]
        if target != (cw, ch):
            self._scaled = cv2.resize(roi, target, dst=self._scaled, interpolation=cv2.INTER_LINEAR)
            roi = self._scaled
        # The QImage borrows the canvas-owned buffer, never a capture thread buffer.
        # RGB32 is BGRA on Windows and avoids Qt converting BGR888 per repaint.
        pixels = cv2.cvtColor(roi, cv2.COLOR_BGR2BGRA, dst=self._pixels)
        if pixels is not self._pixels:
            self._image = QImage(pixels.data, *target, pixels.strides[0], QImage.Format.Format_RGB32)
            self._pixels = pixels

    def pixmap(self) -> QPixmap:
        """Return a detached snapshot for callers that need a pixmap."""
        self._prepare_image()
        return QPixmap.fromImage(self._image.copy())

    def paintEvent(self, event):
        if self._frame is None:
            super().paintEvent(event)
            return
        self._prepare_image()
        painter = QPainter(self)
        x = (self.width() - self._image.width()) // 2
        y = (self.height() - self._image.height()) // 2
        if x or y or self.width() != self._image.width() or self.height() != self._image.height():
            painter.fillRect(event.rect(), QColor("#080f19"))
        painter.drawImage(x, y, self._image)
        painter.end()

    def resizeEvent(self, event: Any) -> None:  # noqa: ANN401
        super().resizeEvent(event)
        self._dirty = True
        self.update()

    def mousePressEvent(self, event: Any) -> None:  # noqa: ANN401
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.source_name)
            self._drag_active = True
            self._drag_last_pos = event.position().toPoint()
            event.accept()
            return
        if event.button() == Qt.MouseButton.RightButton:
            self.right_clicked.emit(self.source_name)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: Any) -> None:  # noqa: ANN401
        if self._drag_active and self._drag_last_pos is not None:
            point = event.position().toPoint()
            dx = point.x() - self._drag_last_pos.x()
            dy = point.y() - self._drag_last_pos.y()
            if dx != 0 or dy != 0:
                self.pan_delta.emit(self.source_name, float(dx), float(dy))
                self._drag_last_pos = point
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: Any) -> None:  # noqa: ANN401
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_active = False
            self._drag_last_pos = None
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event: Any) -> None:  # noqa: ANN401
        self._drag_active = False
        self._drag_last_pos = None
        super().leaveEvent(event)

    def wheelEvent(self, event: Any) -> None:  # noqa: ANN401
        self.zoom_delta.emit(self.source_name, int(event.angleDelta().y()))
        event.accept()


class VideoTile(QWidget):
    clicked = pyqtSignal(str)
    right_clicked = pyqtSignal(str)
    zoom_delta = pyqtSignal(str, int)
    pan_delta = pyqtSignal(str, float, float)

    def __init__(self, source_name: str) -> None:
        super().__init__()
        self.source_name = source_name
        self._is_focused = False
        self._is_alert = False
        self._header_visible = True
        self._border_width = 2
        self._last_meta_text = "Stop"
        self.setObjectName("videoTile")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self.title_label = QLabel(source_name)
        self._full_title_text = source_name
        self.title_label.setTextFormat(Qt.TextFormat.PlainText)
        self.title_label.setToolTip(source_name)
        self.title_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.title_label.setStyleSheet("color: #f1f4fa; font-weight: 700; padding-left: 1px;")

        self.status_dot = QLabel()
        self.status_dot.setFixedSize(7, 7)
        self.status_dot.setStyleSheet("background: #8094af; border-radius: 3px;")
        self._dot_color = "#8094af"
        self.meta_label = QLabel("Stop")
        self.meta_label.setTextFormat(Qt.TextFormat.PlainText)
        self.meta_label.setToolTip("Stop")
        self.meta_label.setAccessibleName("Status kamery")
        self.meta_label.setMinimumWidth(0)
        self.meta_label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self.meta_label.setStyleSheet("color: #d0d7e4; padding-right: 6px;")

        self.canvas = VideoCanvas(source_name)
        self.canvas.setCursor(Qt.CursorShape.PointingHandCursor)
        self.canvas.setToolTip("Kliknij, aby powiększyć obraz. Klawisz Esc przywraca siatkę.")
        self.canvas.clicked.connect(self.clicked.emit)
        self.canvas.right_clicked.connect(self.right_clicked.emit)
        self.canvas.zoom_delta.connect(self.zoom_delta.emit)
        self.canvas.pan_delta.connect(self.pan_delta.emit)

        self.header_widget = QWidget(self)
        self.header_widget.setObjectName("videoHeader")
        top_row = QHBoxLayout()
        top_row.setContentsMargins(10, 0, 5, 0)
        top_row.setSpacing(6)
        top_row.addWidget(self.status_dot)
        top_row.addWidget(self.title_label, 1)
        top_row.addWidget(self.meta_label)
        self.header_widget.setLayout(top_row)
        self.header_widget.setFixedHeight(27)
        self.header_widget.setStyleSheet("QWidget#videoHeader {background: #142238;border: 0px;}")

        self.root_layout = QVBoxLayout(self)
        self.root_layout.setContentsMargins(0, 0, 0, 0)
        self.root_layout.setSpacing(0)
        self.root_layout.addWidget(self.header_widget)
        self.root_layout.addWidget(self.canvas, stretch=1)

        self._refresh_style()
        self._update_header_text()

    def _update_header_text(self) -> None:
        """Keep the status legible while shortening long camera names in narrow cells."""
        if not hasattr(self, "title_label"):
            return
        # Use the whole available header width. Basing elision on the prior
        # label size can leave a short "Stop" label permanently clipped.
        available = max(0, self.width() - 42)
        meta_width = max(52, available - min(100, available // 2))
        metrics = QFontMetrics(self.meta_label.font())
        text = self._last_meta_text
        if metrics.horizontalAdvance(text) > meta_width:
            text = text.split("  ·  AI ")[0]
        if self._is_alert and metrics.horizontalAdvance(text) > meta_width:
            text = "ALARM"
        status = metrics.elidedText(text, Qt.TextElideMode.ElideRight, meta_width)
        title_width = max(0, available - metrics.horizontalAdvance(status))
        self.title_label.setText(
            QFontMetrics(self.title_label.font()).elidedText(
                self._full_title_text, Qt.TextElideMode.ElideRight, title_width
            )
        )
        self.meta_label.setText(status)

    def resizeEvent(self, event: Any) -> None:  # noqa: ANN401
        super().resizeEvent(event)
        self._update_header_text()

    def _sync_header_visibility(self) -> None:
        self.header_widget.setVisible(self._header_visible and not self._is_focused)

    def set_focus_state(self, focused: bool) -> None:
        focused = bool(focused)
        if self._is_focused == focused:
            return
        self._is_focused = focused
        self.canvas.set_expand_mode(self._is_focused)
        self._sync_header_visibility()
        self.root_layout.setContentsMargins(0, 0, 0, 0)
        self.root_layout.setSpacing(0)
        self._refresh_style()

    def set_alert_state(self, alert: bool) -> None:
        alert = bool(alert)
        if self._is_alert == alert:
            return
        self._is_alert = alert
        # Preserve the complete alarm word in narrow grids; the trailing
        # people count can be elided while the status remains unambiguous.
        self.meta_label.setMinimumWidth(52 if alert else 0)
        self.meta_label.setStyleSheet(
            "color:#ffabab; font-weight:700; padding-right:6px;"
            if alert
            else "color:#b9c9de; padding-right:6px;"
        )
        self.header_widget.setStyleSheet(
            "QWidget#videoHeader {background:#491f2b; border:0;}"
            if alert
            else "QWidget#videoHeader {background:#111b2b; border:0;}"
        )
        self._update_header_text()
        self._refresh_style()

    def set_header_visibility(self, visible: bool) -> None:
        visible = bool(visible)
        if self._header_visible == visible:
            return
        self._header_visible = visible
        self._sync_header_visibility()

    def _refresh_style(self) -> None:
        border_width = self._border_width
        if self._is_alert:
            border_color = "#e53935"
        elif self._is_focused:
            border_color = "#4ea7ff"
        else:
            border_color = "#293d57"
        self.setStyleSheet(
            "QWidget#videoTile {"
            "background: #0b0d11;"
            f"border: {border_width}px solid {border_color};"
            "border-radius: 6px;"
            "}"
        )

    def update_view(
        self,
        frame: np.ndarray | None,
        *,
        meta_text: str,
        zoom: float,
        pan_x: float,
        pan_y: float,
    ) -> None:
        if meta_text != self._last_meta_text:
            self._last_meta_text = meta_text
            if not getattr(self, "_details_ts", 0.):
                self.meta_label.setToolTip(meta_text)
            if self._is_alert:
                color = "#ff8590"
            elif meta_text.startswith("OK"):
                color = "#58dcb5"
            elif meta_text.startswith("Stop"):
                color = "#8094af"
            else:
                color = "#edbc68"
            if color != self._dot_color:
                self._dot_color = color
                self.status_dot.setStyleSheet(f"background: {color}; border-radius: 3px;")
            self._update_header_text()
        self.canvas.set_frame(frame, zoom=zoom, pan_x=pan_x, pan_y=pan_y)


class MaskEditorWidget(QWidget):
    def __init__(
        self, frame: np.ndarray, poly_norm: list[list[tuple[float, float]]] | list[tuple[float, float]] | None
    ) -> None:
        super().__init__()
        self._undo = []
        self._polys_norm: list[list[tuple[float, float]]] = []
        if poly_norm:
            if poly_norm and isinstance(poly_norm[0], (list, tuple)) and len(poly_norm) > 0:
                # Either list of points or list of polygons; normalize.
                first = poly_norm[0]  # type: ignore[index]
                if (
                    first
                    and isinstance(first, (list, tuple))
                    and len(first) == 2
                    and isinstance(first[0], (int, float))
                ):
                    self._polys_norm = [list(poly_norm)]  # type: ignore[list-item]
                else:
                    self._polys_norm = [list(poly) for poly in poly_norm]  # type: ignore[arg-type]
        self._current_poly: list[tuple[float, float]] = []
        self._dragging = False
        self._drag_start: tuple[float, float] | None = None
        self._last_point: tuple[float, float] | None = None
        self._pixmap: QPixmap | None = None
        self._img_w = 0
        self._img_h = 0
        self.setMinimumSize(480, 270)
        self.set_frame(frame)

    def set_frame(self, frame: np.ndarray) -> None:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        image = QImage(rgb.data, width, height, width * 3, QImage.Format.Format_RGB888)
        self._pixmap = QPixmap.fromImage(image)
        self._img_w = width
        self._img_h = height
        self.update()

    def undo_polygon(self) -> None:
        if self._undo:
            self._polys_norm = self._undo.pop()
            self.update()
        elif self._polys_norm:
            self._polys_norm.pop()
            self.update()

    def clear_rect(self) -> None:
        if self._polys_norm:
            self._undo.append(self._polys_norm)
        self._polys_norm = []
        self._current_poly = []
        self.update()

    def get_rect(self) -> list[list[tuple[float, float]]]:
        return [list(poly) for poly in self._polys_norm]

    def _display_rect(self) -> tuple[float, float, float, float, float]:
        if self._pixmap is None or self._pixmap.isNull():
            return 0.0, 0.0, 0.0, 0.0, 1.0
        w = max(1, self.width())
        h = max(1, self.height())
        scale = min(w / float(self._img_w), h / float(self._img_h))
        disp_w = self._img_w * scale
        disp_h = self._img_h * scale
        offset_x = (w - disp_w) / 2.0
        offset_y = (h - disp_h) / 2.0
        return offset_x, offset_y, disp_w, disp_h, scale

    def _widget_to_image(self, x: float, y: float) -> tuple[float, float] | None:
        offset_x, offset_y, disp_w, disp_h, scale = self._display_rect()
        if disp_w <= 0 or disp_h <= 0:
            return None
        clamped_x = _clamp(x, offset_x, offset_x + disp_w)
        clamped_y = _clamp(y, offset_y, offset_y + disp_h)
        img_x = (clamped_x - offset_x) / scale
        img_y = (clamped_y - offset_y) / scale
        return _clamp(img_x, 0.0, float(self._img_w)), _clamp(img_y, 0.0, float(self._img_h))

    def paintEvent(self, event: Any) -> None:  # noqa: ANN401
        super().paintEvent(event)
        if self._pixmap is None or self._pixmap.isNull():
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        offset_x, offset_y, disp_w, disp_h, _ = self._display_rect()
        target = QRectF(offset_x, offset_y, disp_w, disp_h)
        painter.drawPixmap(target, self._pixmap, QRectF(self._pixmap.rect()))

        if self._polys_norm:
            painter.setPen(QPen(QColor(255, 80, 80), 2))
            painter.setBrush(QColor(255, 80, 80, 40))
            for poly_norm in self._polys_norm:
                if len(poly_norm) < 3:
                    continue
                points = [QPointF(offset_x + x * disp_w, offset_y + y * disp_h) for x, y in poly_norm]
                painter.drawPolygon(QPolygonF(points))

        if self._current_poly and len(self._current_poly) >= 2:
            painter.setPen(QPen(QColor(255, 120, 120), 2))
            painter.setBrush(QColor(255, 120, 120, 20))
            points = [QPointF(offset_x + x * disp_w, offset_y + y * disp_h) for x, y in self._current_poly]
            painter.drawPolyline(QPolygonF(points))

    def mousePressEvent(self, event: Any) -> None:  # noqa: ANN401
        if event.button() != Qt.MouseButton.LeftButton:
            return
        point = event.position().toPoint()
        img_pos = self._widget_to_image(float(point.x()), float(point.y()))
        if img_pos is None:
            return
        self._dragging = True
        self._drag_start = img_pos
        self._last_point = img_pos
        x0, y0 = img_pos
        self._current_poly = [(_clamp(x0 / self._img_w, 0.0, 1.0), _clamp(y0 / self._img_h, 0.0, 1.0))]

    def mouseMoveEvent(self, event: Any) -> None:  # noqa: ANN401
        if not self._dragging or self._drag_start is None:
            return
        point = event.position().toPoint()
        img_pos = self._widget_to_image(float(point.x()), float(point.y()))
        if img_pos is None:
            return
        if self._last_point is not None:
            dx = img_pos[0] - self._last_point[0]
            dy = img_pos[1] - self._last_point[1]
            if (dx * dx + dy * dy) < 9.0:
                return
        self._last_point = img_pos
        x1, y1 = img_pos
        self._current_poly.append((_clamp(x1 / self._img_w, 0.0, 1.0), _clamp(y1 / self._img_h, 0.0, 1.0)))
        self.update()

    def mouseReleaseEvent(self, event: Any) -> None:  # noqa: ANN401
        if event.button() != Qt.MouseButton.LeftButton:
            return
        self._dragging = False
        self._drag_start = None
        self._last_point = None
        if len(self._current_poly) >= 3:
            self._undo.append(list(self._polys_norm))
            self._polys_norm.append(list(self._current_poly))
        self._current_poly = []
        self.update()


class UniformPreviewWidget(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self._top_color = QColor(UNIFORM_TOP_DEFAULT)
        self._bottom_color = QColor(UNIFORM_BOTTOM_DEFAULT)
        self.setFixedSize(184, 232)
        self.setAccessibleName("Kolory koszulki i spodni")

    def set_colors(self, top_hex: str, bottom_hex: str) -> None:
        top = QColor(_normalize_hex_color(top_hex, UNIFORM_TOP_DEFAULT))
        bottom = QColor(_normalize_hex_color(bottom_hex, UNIFORM_BOTTOM_DEFAULT))
        if (top, bottom) != (self._top_color, self._bottom_color):
            self._top_color, self._bottom_color = top, bottom
            self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor("#2b425c"), 1))
        p.setBrush(QColor("#0c1726"))
        p.drawRoundedRect(QRectF(1, 1, 182, 230), 14, 14)
        p.setPen(QPen(QColor("#1d3046"), 1))
        for x in range(12, 180, 10):
            for y in range(12, 228, 10):
                p.drawPoint(x, y)
        if not self.isEnabled():
            p.setOpacity(0.48)

        # Flat garment cut-outs preserve the actual selected fill colors.
        outline = QPen(QColor(193, 215, 243, 125), 1.2)
        outline.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        p.setPen(outline)
        shirt = QPainterPath(QPointF(78, 17))
        shirt.cubicTo(80, 34, 104, 34, 106, 17)
        for x, y in (
            (130, 24),
            (158, 56),
            (137, 72),
            (126, 58),
            (126, 105),
            (58, 105),
            (58, 58),
            (47, 72),
            (26, 56),
            (54, 24),
        ):
            shirt.lineTo(x, y)
        shirt.closeSubpath()
        p.setBrush(self._top_color)
        p.drawPath(shirt)
        p.setBrush(self._bottom_color)
        p.drawPolygon(
            QPolygonF(
                [
                    QPointF(x, y)
                    for x, y in (
                        (59, 113),
                        (125, 113),
                        (131, 214),
                        (101, 214),
                        (92, 150),
                        (83, 214),
                        (53, 214),
                    )
                ]
            )
        )
        p.setBrush(Qt.BrushStyle.NoBrush)
        for color, lines in (
            (
                self._top_color,
                (
                    (58, 99, 126, 99),
                    (32, 51, 51, 66),
                    (152, 51, 133, 66),
                    (101, 49, 116, 49),
                    (101, 49, 101, 63),
                    (116, 49, 116, 63),
                    (101, 63, 109, 67),
                    (109, 67, 116, 63),
                ),
            ),
            (
                self._bottom_color,
                (
                    (59, 121, 125, 121),
                    (54, 208, 83, 208),
                    (101, 208, 130, 208),
                    (92, 121, 92, 141),
                    (60, 138, 76, 121),
                    (108, 121, 125, 138),
                ),
            ),
        ):
            p.setPen(QPen(QColor(255, 255, 255, 80) if color.lightness() < 140 else QColor(0, 0, 0, 75), 1.3))
            for line in lines:
                p.drawLine(*line)
        p.end()


class MaskEditorDialog(QDialog):
    def __init__(
        self,
        frame: np.ndarray,
        poly_norm: list[list[tuple[float, float]]] | list[tuple[float, float]] | None,
        *,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Strefy pomijane przez AI")
        self.editor = MaskEditorWidget(frame, poly_norm)
        self.setMinimumSize(900, 520)
        self.resize(1000, 640)
        self.setWindowState(self.windowState() | Qt.WindowState.WindowFullScreen)

        info = QLabel(
            "Przytrzymaj lewy przycisk myszy i obrysuj obszar do pominięcia. Możesz zaznaczyć kilka obszarów."
        )
        info.setStyleSheet("color: #bfc9da;")

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        back_btn = QPushButton("Cofnij")
        buttons.addButton(back_btn, QDialogButtonBox.ButtonRole.ActionRole)
        clear_btn = QPushButton("Wyczyść")
        buttons.addButton(clear_btn, QDialogButtonBox.ButtonRole.ResetRole)

        buttons.button(QDialogButtonBox.StandardButton.Save).setText("Zapisz maskę")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("Anuluj")
        back_btn.clicked.connect(self.editor.undo_polygon)
        clear_btn.clicked.connect(self.editor.clear_rect)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(info)
        layout.addWidget(self.editor, stretch=1)
        layout.addWidget(buttons)

    def get_rect(self) -> list[list[tuple[float, float]]]:
        return self.editor.get_rect()


class FullscreenVideoWindow(QWidget):
    request_close = pyqtSignal()
    zoom_delta = pyqtSignal(int)
    pan_delta = pyqtSignal(float, float)

    def __init__(self) -> None:
        super().__init__(None)
        self.setWindowFlags(Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint)
        self.setStyleSheet("background: #000;")

        self.canvas = VideoCanvas("fullscreen")
        self.canvas.setMinimumSize(1, 1)
        self.canvas.set_expand_mode(True)
        self.canvas.clicked.connect(lambda _name: None)
        self.canvas.right_clicked.connect(lambda _name: self.request_close.emit())
        self.canvas.zoom_delta.connect(lambda _name, delta: self.zoom_delta.emit(delta))
        self.canvas.pan_delta.connect(lambda _name, dx, dy: self.pan_delta.emit(dx, dy))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.canvas, stretch=1)

        self.source_label = QLabel("", self)
        self.source_label.setStyleSheet(
            "QLabel {"
            "background: rgba(20, 24, 31, 210);"
            "color: #ecf2ff;"
            "border: 1px solid #4f6078;"
            "border-radius: 8px;"
            "padding: 4px 10px;"
            "font-weight: 600;"
            "}"
        )

        self.close_btn = QPushButton("✕", self)
        self.close_btn.setFixedSize(42, 34)
        self.close_btn.clicked.connect(self.request_close.emit)
        self.close_btn.setStyleSheet(
            "QPushButton {"
            "background: rgba(160, 38, 38, 220);"
            "color: #fff;"
            "border: 1px solid #7a2a2a;"
            "border-radius: 8px;"
            "font-size: 18px;"
            "font-weight: 700;"
            "}"
            "QPushButton:hover { background: rgba(190, 46, 46, 240); }"
        )

    def set_source_name(self, source_name: str) -> None:
        if self.source_label.text() != source_name:
            self.source_label.setText(source_name)
        self.source_label.adjustSize()
        self._position_overlay()

    def set_frame(self, frame: np.ndarray | None, *, zoom: float, pan_x: float, pan_y: float) -> None:
        self.canvas.set_frame(frame, zoom=zoom, pan_x=pan_x, pan_y=pan_y)

    def _position_overlay(self) -> None:
        margin = 16
        self.close_btn.move(self.width() - self.close_btn.width() - margin, margin)
        self.source_label.move(margin, margin)
        self.close_btn.raise_()
        self.source_label.raise_()

    def resizeEvent(self, event: Any) -> None:  # noqa: ANN401
        super().resizeEvent(event)
        self._position_overlay()

    def keyPressEvent(self, event: Any) -> None:  # noqa: ANN401
        if event.key() in {Qt.Key.Key_Escape, Qt.Key.Key_F11}:
            self.request_close.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def mouseDoubleClickEvent(self, event: Any) -> None:  # noqa: ANN401
        if event.button() == Qt.MouseButton.LeftButton:
            self.request_close.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)
