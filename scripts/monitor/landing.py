"""Lightweight vector artwork and keyboard-accessible choices for the live view."""

from PyQt6.QtCore import Qt, QPointF, QRectF
from PyQt6.QtGui import QColor, QPainter, QPen, QPolygonF, QLinearGradient
from PyQt6.QtWidgets import QPushButton, QWidget


class CameraMark(QWidget):
    """Lens with framing brackets, shared by the masthead and setup screen."""

    def __init__(self, parent=None, *, compact=False):
        super().__init__(parent)
        self.compact = compact
        self.setFixedSize(*((36, 36) if compact else (270, 114)))
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.translate(self.width() / 2, self.height() / 2)
        if self.compact:
            p.scale(0.48, 0.48)
        else:
            for r in (47, 55):
                p.setPen(QPen(QColor("#213b53"), 1))
                p.drawEllipse(QPointF(), r, r)
            for x in (-1, 1):
                for i in range(4):
                    p.setPen(QPen(QColor("#264662"), 2, cap=Qt.PenCapStyle.RoundCap))
                    p.drawPoint(x * (72 + i * 12), 0)
                for y in (-1, 1):
                    p.setPen(QPen(QColor("#264662"), 1))
                    p.drawPolyline(
                        QPolygonF(
                            [
                                QPointF(x * 55, y * 22),
                                QPointF(x * 76, y * 22),
                                QPointF(x * 91, y * 37),
                                QPointF(x * 120, y * 37),
                            ]
                        )
                    )
                    p.setPen(QPen(QColor("#46b9c9"), 4, cap=Qt.PenCapStyle.RoundCap))
                    p.drawPoint(x * 120, y * 37)
        gradient = QLinearGradient(-34, -34, 34, 34)
        gradient.setColorAt(0, QColor("#155b70"))
        gradient.setColorAt(1, QColor("#123342"))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(gradient)
        p.drawRoundedRect(QRectF(-34, -34, 68, 68), 18, 18)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for i in range(4):
            p.setPen(QPen(QColor("#8fe6dc"), 3.5, cap=Qt.PenCapStyle.RoundCap))
            p.drawPolyline(QPolygonF([QPointF(-22, -12), QPointF(-22, -22), QPointF(-12, -22)]))
            p.rotate(90)
        p.setPen(QPen(QColor("#ddf8fa"), 3.5))
        p.drawEllipse(QPointF(), 13, 13)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#52dfc9"))
        p.drawEllipse(QPointF(), 6, 6)
        p.end()


class SourceChoice(QPushButton):
    def __init__(self, kind, title, caption):
        super().__init__()
        self.kind, self.title, self.caption = kind, title, caption
        self.setObjectName("sourceChoice")
        self.setAccessibleName(title)
        self.setAccessibleDescription(caption)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(206, 126)

    def paintEvent(self, event):
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.translate(18, 18)
        accent = QColor(("#7bd8e7", "#61dfc7", "#92c9ff")[self.kind])
        p.setPen(QPen(accent, 1.8, cap=Qt.PenCapStyle.RoundCap))
        if self.kind == 0:
            p.drawRoundedRect(QRectF(1, 3, 28, 18), 6, 6)
            p.drawEllipse(QPointF(15, 12), 5, 5)
            p.drawLine(15, 21, 15, 26)
            p.drawLine(9, 26, 21, 26)
        elif self.kind == 1:
            p.drawRoundedRect(QRectF(1, 3, 28, 22), 5, 5)
            p.drawPolygon(QPolygonF([QPointF(12, 9), QPointF(20, 14), QPointF(12, 19)]))
        else:
            p.drawEllipse(QPointF(15, 14), 13, 13)
            p.drawEllipse(QPointF(15, 14), 6, 13)
            p.drawLine(2, 14, 28, 14)
        p.setPen(QPen(accent if self.underMouse() else QColor("#68859e"), 1.6))
        p.drawPolyline(QPolygonF([QPointF(162, 8), QPointF(168, 14), QPointF(162, 20)]))
        font = p.font()
        font.setPixelSize(16)
        font.setBold(True)
        p.setFont(font)
        p.setPen(QColor("#edf5ff"))
        p.drawText(0, 64, self.title)
        font.setPixelSize(13)
        font.setBold(False)
        p.setFont(font)
        p.setPen(QColor("#a6bacf"))
        p.drawText(0, 87, self.caption)
        p.end()
