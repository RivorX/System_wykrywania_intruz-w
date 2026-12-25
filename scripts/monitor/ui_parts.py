"""Shared navigation glyphs and page headings."""

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap, QPolygonF
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
    QStyle,
    QStyleOptionSpinBox,
    QDoubleSpinBox,
    QSpinBox,
    QTimeEdit,
)


def header_icon(kind: str) -> QIcon:
    canvas = QPixmap(36, 36)
    canvas.fill(Qt.GlobalColor.transparent)
    canvas.setDevicePixelRatio(2)
    pen = QPainter(canvas)
    pen.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen.setPen(
        QPen(QColor("#a8c9d8"), 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
    )
    if kind == "grid":
        for x in (2, 10):
            for y in (2, 10):
                pen.drawRoundedRect(QRectF(x, y, 5.5, 5.5), 1, 1)
    elif kind == "camera":
        pen.drawRoundedRect(QRectF(1.5, 4, 10, 10), 2, 2)
        pen.drawPolyline(
            QPolygonF(
                [QPointF(12, 7), QPointF(16, 4.5), QPointF(16, 13.5), QPointF(12, 11)]
            )
        )
    elif kind == "history":
        pen.drawEllipse(QRectF(2, 2, 14, 14))
        pen.drawLine(9, 5, 9, 9)
        pen.drawLine(9, 9, 12, 11)
    elif kind == "settings":
        for x, y in ((6, 5), (12, 13)):
            pen.drawLine(2, y, x - 2, y)
            pen.drawLine(x + 2, y, 16, y)
            pen.drawEllipse(QPointF(x, y), 2, 2)
    elif kind == "logs":
        for y in (4, 9, 14):
            pen.drawPoint(2, y)
            pen.drawLine(6, y, 16, y)
    else:
        pen.setBrush(QColor("white"))
        pen.setPen(Qt.PenStyle.NoPen)
        if kind == "play":
            pen.drawPolygon(QPolygonF([QPointF(5, 2), QPointF(16, 9), QPointF(5, 16)]))
        else:
            pen.drawRoundedRect(QRectF(3, 3, 12, 12), 2, 2)
    pen.end()
    return QIcon(canvas)


def page_header(title: str, description: str, icon: str) -> QWidget:
    header = QWidget()
    header.setObjectName("pageHeader")
    row = QHBoxLayout(header)
    row.setContentsMargins(0, 0, 0, 3)
    row.setSpacing(12)
    mark = QLabel()
    mark.setObjectName("pageMark")
    mark.setFixedSize(40, 40)
    mark.setAlignment(Qt.AlignmentFlag.AlignCenter)
    mark.setPixmap(header_icon(icon).pixmap(22, 22))
    row.addWidget(mark)
    lines = QVBoxLayout()
    lines.setSpacing(2)
    heading = QLabel(title)
    heading.setObjectName("pageTitle")
    lines.addWidget(heading)
    detail = QLabel(description)
    detail.setObjectName("mutedText")
    detail.setWordWrap(True)
    lines.addWidget(detail)
    row.addLayout(lines, 1)
    return header


class _StepperArrows:
    """Paint the chevrons inside Qt's actual hit rectangles, also at high DPI."""

    def paintEvent(self, event):
        super().paintEvent(event)
        option = QStyleOptionSpinBox()
        self.initStyleOption(option)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        color = QColor("#c1d5ec" if self.isEnabled() else "#73869d")
        painter.setPen(QPen(color, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        for sub, direction in (
            (QStyle.SubControl.SC_SpinBoxUp, -1),
            (QStyle.SubControl.SC_SpinBoxDown, 1),
        ):
            bounds = self.style().subControlRect(
                QStyle.ComplexControl.CC_SpinBox, option, sub, self
            )
            center = QPointF(bounds.center())
            painter.drawPolyline(
                QPolygonF(
                    [
                        center + QPointF(-3, -direction),
                        center + QPointF(0, 2 * direction),
                        center + QPointF(3, -direction),
                    ]
                )
            )


class IntegerField(_StepperArrows, QSpinBox):
    pass


class DecimalField(_StepperArrows, QDoubleSpinBox):
    pass


class TimeField(_StepperArrows, QTimeEdit):
    pass
