from __future__ import annotations

from typing import Any

import numpy as np
import cv2
from PyQt6.QtCore import QLineF, QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QLabel,
    QMessageBox,
    QVBoxLayout,
    QWidget,
)


def _available_frame(runtime: Any) -> np.ndarray | None:
    frame = getattr(runtime, "last_input", None)
    if isinstance(frame, np.ndarray) and frame.ndim == 3 and frame.shape[2] >= 3 and frame.size:
        return frame[:, :, :3]
    return None


def _live_source_names(parent: Any) -> list[str]:
    runtimes = getattr(parent, "runtimes", None)
    if not isinstance(runtimes, dict):
        return []
    return [str(name) for name, runtime in runtimes.items() if _available_frame(runtime) is not None]


def _live_frame(parent: Any, source_name: str | None = None) -> np.ndarray | None:
    runtimes = getattr(parent, "runtimes", None)
    if not isinstance(runtimes, dict):
        return None
    # Never substitute a different camera if the selected stream drops out.
    if source_name is not None:
        frame = _available_frame(runtimes.get(source_name))
        return frame.copy() if frame is not None else None
    preferred = getattr(parent, "focused_source", None)
    for name in [preferred, *runtimes]:
        frame = _available_frame(runtimes.get(name))
        if frame is not None:
            return frame.copy()
    return None


def _median_color_hex(frame: np.ndarray, x: int, y: int, radius: int = 6) -> str:
    color, _ = _representative_color(frame, x, y, radius)
    return color


def _representative_color(frame: np.ndarray, x: int, y: int, radius: int = 6) -> tuple[str, float]:
    """Return a click-anchored local fabric color and its patch support.

    The small area under the pointer chooses the color. This keeps a large
    neighboring background or another print color from taking over the sample.
    Matching mostly on Lab chroma also groups the same fabric across moderate
    shadows; when the patch contains both lit and shaded pixels, the result is
    taken from its brighter fabric pixels. Support still describes how much of
    the full patch matched, so ambiguous clicks remain visible to the operator.
    """
    height, width = frame.shape[:2]
    x1, x2 = max(0, x - radius), min(width, x + radius + 1)
    y1, y2 = max(0, y - radius), min(height, y + radius + 1)
    pixels = np.ascontiguousarray(frame[y1:y2, x1:x2, :3]).reshape((-1, 3))
    if not len(pixels):
        return "#000000", 0.0
    lab_image = cv2.cvtColor(frame[y1:y2, x1:x2, :3], cv2.COLOR_BGR2LAB).astype(np.int16)
    lab = lab_image.reshape((-1, 3))
    # Anchor to a 5x5 region around the actual click instead of letting the
    # largest region anywhere in the 13x13 patch dictate the selected color.
    cy, cx = y - y1, x - x1
    anchor = lab_image[max(0, cy - 2) : cy + 3, max(0, cx - 2) : cx + 3].reshape((-1, 3))
    anchor_bins = (anchor[:, 1:3] // 10).astype(np.int16)
    keys, counts = np.unique(anchor_bins, axis=0, return_counts=True)
    chosen = keys[int(np.argmax(counts))]
    chroma = chosen.astype(np.float32) * 10 + 5
    # Ignore L here: fabric in shade can be much darker while retaining similar
    # chroma. Keep a generous lightness bound to avoid merging unrelated colors.
    chroma_distance = np.linalg.norm(lab[:, 1:3].astype(np.float32) - chroma, axis=1)
    cluster = (chroma_distance <= 28.0) & (np.abs(lab[:, 0] - np.median(anchor[:, 0])) <= 58)
    # Dark navy, charcoal and brown can be close in Lab. Cross-check against
    # the actual clicked fabric before reporting a homogeneous sample.
    patch = pixels.reshape(lab_image.shape)
    center = patch[max(0, cy - 2) : cy + 3, max(0, cx - 2) : cx + 3].reshape((-1, 3))
    fabric = np.median(center[np.all(anchor_bins == chosen, axis=1)], axis=0).astype(np.uint8)
    hue, sat, value = map(int, cv2.cvtColor(fabric.reshape(1, 1, 3), cv2.COLOR_BGR2HSV)[0, 0])
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.int16)
    if value < 16:
        cluster &= hsv[:, 2] <= 32
    elif sat >= 45:
        distance = np.abs(hsv[:, 0] - hue)
        cluster &= (np.minimum(distance, 180 - distance) <= 16) & (hsv[:, 1] >= max(30, sat // 3))
    elif sat <= 28:
        cluster &= (hsv[:, 1] <= 55) | (hsv[:, 2] < 16)
    if not np.any(cluster):
        distances = np.linalg.norm(lab.astype(np.float32) - np.median(anchor, axis=0), axis=1)
        cluster[np.argmin(distances)] = True
    lightness = lab[cluster, 0]
    samples = pixels[cluster]
    if np.ptp(lightness) >= 20:
        # Sample a real lit shade. Combining lit L with shaded chroma can
        # invent a desaturated color that matches neither side of the fold.
        level = np.percentile(lightness, 70, method="nearest")
        samples = samples[np.abs(lightness - level) <= 8]
    output = np.median(samples, axis=0)
    b, g, r = output.round().astype(int)
    return f"#{r:02X}{g:02X}{b:02X}", float(np.count_nonzero(cluster) / len(pixels))


class _FramePicker(QWidget):
    color_selected = pyqtSignal(str)

    def __init__(self, frame: np.ndarray, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.frame = np.ascontiguousarray(frame[:, :, :3]).copy()
        self.selected_color: str | None = None
        self.selected_support = 0.0
        self.cursor_image_pos: tuple[int, int] | None = None
        self.setMinimumSize(720, 440)
        self.setMouseTracking(True)
        image = QImage(
            self.frame.data,
            self.frame.shape[1],
            self.frame.shape[0],
            self.frame.strides[0],
            QImage.Format.Format_BGR888,
        ).copy()
        self.pixmap = QPixmap.fromImage(image)

    def _image_rect(self) -> QRectF:
        size = self.size()
        scale = min(size.width() / self.frame.shape[1], size.height() / self.frame.shape[0])
        width, height = self.frame.shape[1] * scale, self.frame.shape[0] * scale
        return QRectF((size.width() - width) / 2, (size.height() - height) / 2, width, height)

    def _image_position(self, point: QPointF) -> tuple[int, int] | None:
        rect = self._image_rect()
        if not rect.contains(point):
            return None
        x = int((point.x() - rect.left()) * self.frame.shape[1] / rect.width())
        y = int((point.y() - rect.top()) * self.frame.shape[0] / rect.height())
        return min(self.frame.shape[1] - 1, x), min(self.frame.shape[0] - 1, y)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        self.cursor_image_pos = self._image_position(event.position())
        self.update()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            position = self._image_position(event.position())
            if position is not None:
                self.selected_color, self.selected_support = _representative_color(self.frame, *position)
                self.color_selected.emit(self.selected_color)
                self.update()

    def _magnifier_rect(self, x: float, y: float) -> QRectF:
        width, height, margin = 148.0, 148.0, 12.0
        corners = [
            QRectF(margin, margin, width, height),
            QRectF(self.width() - width - margin, margin, width, height),
            QRectF(margin, self.height() - height - margin, width, height),
            QRectF(self.width() - width - margin, self.height() - height - margin, width, height),
        ]
        return max(corners, key=lambda rect: (rect.center().x() - x) ** 2 + (rect.center().y() - y) ** 2)

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(25, 28, 33))
        image_rect = self._image_rect()
        painter.drawPixmap(image_rect.toRect(), self.pixmap)
        if self.cursor_image_pos is not None:
            x, y = self.cursor_image_pos
            screen_x = image_rect.left() + (x + 0.5) * image_rect.width() / self.frame.shape[1]
            screen_y = image_rect.top() + (y + 0.5) * image_rect.height() / self.frame.shape[0]
            painter.setPen(QPen(QColor("white"), 2))
            painter.drawEllipse(QPointF(screen_x, screen_y), 7, 7)
            radius = 4
            crop = self.frame[
                max(0, y - radius) : min(self.frame.shape[0], y + radius + 1),
                max(0, x - radius) : min(self.frame.shape[1], x + radius + 1),
            ]
            crop = np.ascontiguousarray(crop)
            if crop.size:
                image = QImage(
                    crop.data, crop.shape[1], crop.shape[0], crop.strides[0], QImage.Format.Format_BGR888
                ).copy()
                zoom = QPixmap.fromImage(image).scaled(
                    132, 132, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.FastTransformation
                )
                magnifier_rect = self._magnifier_rect(screen_x, screen_y)
                painter.fillRect(magnifier_rect, QColor(15, 17, 20))
                inner = magnifier_rect.adjusted(8, 8, -8, -8)
                painter.drawPixmap(inner.toRect(), zoom)
                painter.setPen(QPen(QColor("red"), 2))
                painter.drawLine(
                    QLineF(
                        inner.center().x() - 7, inner.center().y(), inner.center().x() + 7, inner.center().y()
                    )
                )
                painter.drawLine(
                    QLineF(
                        inner.center().x(), inner.center().y() - 7, inner.center().x(), inner.center().y() + 7
                    )
                )


class ColorPickerDialog(QDialog):
    def __init__(self, parent: Any, section: str, source_names: list[str], initial_source: str) -> None:
        super().__init__(parent if isinstance(parent, QWidget) else None)
        section_name = "górnego ubrania" if section.lower() in {"upper", "top"} else "dolnego ubrania"
        self.setWindowTitle(f"Wybierz kolor {section_name}")
        self.parent_window = parent
        self.combo = QComboBox(self)
        self.combo.addItems(source_names)
        if initial_source in source_names:
            self.combo.setCurrentText(initial_source)
        self.help_label = QLabel(
            "Wybierz kamerę, najedź na tkaninę i kliknij. Próbka wybiera dominujący kolor z otoczenia kursora."
        )
        self.color_label = QLabel("Próbka: brak")
        self.quality_label = QLabel("")
        self.picker: _FramePicker | None = None
        self.empty_label: QLabel | None = None
        self.picker_host = QWidget(self)
        self.picker_layout = QVBoxLayout(self.picker_host)
        self.picker_layout.setContentsMargins(0, 0, 0, 0)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel, self)
        self.apply_button = self.buttons.addButton("Zastosuj", QDialogButtonBox.ButtonRole.AcceptRole)
        self.apply_button.setEnabled(False)
        self.buttons.rejected.connect(self.reject)
        self.apply_button.clicked.connect(self.accept)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Kamera:"))
        layout.addWidget(self.combo)
        layout.addWidget(self.help_label)
        layout.addWidget(self.picker_host, 1)
        layout.addWidget(self.color_label)
        layout.addWidget(self.quality_label)
        layout.addWidget(self.buttons)
        self.combo.currentTextChanged.connect(self._select_source)
        self._select_source(self.combo.currentText())
        self.resize(960, 720)

    def _select_source(self, source_name: str) -> None:
        frame = _live_frame(self.parent_window, source_name)
        if self.picker is not None:
            self.picker_layout.removeWidget(self.picker)
            self.picker.deleteLater()
            self.picker = None
        if self.empty_label is not None:
            self.picker_layout.removeWidget(self.empty_label)
            self.empty_label.deleteLater()
            self.empty_label = None
        self.color_label.setStyleSheet("")
        self.color_label.setText("Próbka: brak")
        self.quality_label.setText("")
        self.apply_button.setEnabled(False)
        if frame is None:
            self.empty_label = QLabel("Dla tej kamery nie ma jeszcze obrazu.")
            self.picker_layout.addWidget(self.empty_label)
            return
        self.picker = _FramePicker(frame, self.picker_host)
        self.picker.color_selected.connect(self._preview_color)
        self.picker_layout.addWidget(self.picker)

    def _preview_color(self, color: str) -> None:
        self.color_label.setText(f"Próbka: {color}")
        ink = "#101820" if QColor(color).lightness() > 145 else "white"
        self.color_label.setStyleSheet(f"background-color: {color}; color: {ink}; padding: 6px")
        assert self.picker is not None
        support = self.picker.selected_support
        sample = QColor(color)
        if support < 0.58:
            warning = f"Próbka jest mieszana ({support:.0%} dominującego koloru). Kliknij jednolitą część ubrania."
        elif sample.value() >= 250 and sample.saturation() < 100:
            warning = "Możliwe prześwietlenie. Sprawdź kolor tkaniny poza odblaskiem."
        elif sample.value() < 20:
            warning = "Bardzo ciemna próbka. Sprawdź kolor poza głębokim cieniem."
        else:
            warning = ""
        self.quality_label.setText(warning or f"Dominujący kolor obejmuje {support:.0%} próbki.")
        self.quality_label.setStyleSheet("color: #a64b00" if warning else "color: #28643a")
        self.apply_button.setEnabled(True)

    @property
    def selected_color(self) -> str | None:
        return self.picker.selected_color if self.picker is not None else None


def pick_uniform_color(parent: Any, section: str) -> str | None:
    """Wybierz kolor ubrania z zamrożonej klatki jednej z kamer."""
    names = _live_source_names(parent)
    if not names:
        if isinstance(parent, QWidget):
            QMessageBox.information(
                parent,
                "Brak obrazu",
                "Nie ma dostępnej klatki z kamery. Poczekaj na obraz i spróbuj ponownie.",
            )
        return None
    focused = getattr(parent, "focused_source", None)
    initial = focused if focused in names else names[0]
    dialog = ColorPickerDialog(parent, section, names, initial)
    if dialog.exec() == QDialog.DialogCode.Accepted:
        return dialog.selected_color
    return None
