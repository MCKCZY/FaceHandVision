"""Custom high-FPS QPainter widgets for probability bars and live confidence timeline."""

from __future__ import annotations

from collections import deque
from typing import Sequence

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget


class ProbabilityBarsWidget(QWidget):
    """Smooth horizontal probability bar chart rendered with QPainter."""

    def __init__(self, row_height: int = 24, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.row_height = row_height
        self._items: list[tuple[str, float, str]] = []  # (label, prob, hex_color)
        self.setMinimumHeight(row_height * 6)

    def set_data(self, items: Sequence[tuple[str, float, str]]) -> None:
        self._items = list(items)
        desired_h = max(self.row_height * 3, len(self._items) * self.row_height + 8)
        if self.minimumHeight() != desired_h:
            self.setMinimumHeight(desired_h)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = self.width()
        label_w = 112
        pct_w = 48
        bar_x = label_w + 6
        bar_w = max(20, w - label_w - pct_w - 14)

        font = QFont(self.font())
        font.setPointSize(9)
        p.setFont(font)

        if not self._items:
            p.setPen(QColor("#64748b"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "等待检测目标...")
            return

        for idx, (label, prob, hex_color) in enumerate(self._items):
            y = idx * self.row_height + 4
            cy = y + self.row_height * 0.5
            is_top = idx == 0 and prob > 0.05

            p.setPen(QColor("#f8fafc" if is_top else "#cbd5e1"))
            p.drawText(QRectF(2, y, label_w, self.row_height), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, label)

            track_rect = QRectF(bar_x, cy - 6, bar_w, 12)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#1e293b"))
            p.drawRoundedRect(track_rect, 5, 5)

            fill_w = max(0.0, min(1.0, float(prob))) * bar_w
            if fill_w > 1.5:
                fill_rect = QRectF(bar_x, cy - 6, fill_w, 12)
                c = QColor(hex_color)
                grad = QLinearGradient(fill_rect.left(), 0, fill_rect.right(), 0)
                grad.setColorAt(0.0, c.darker(125))
                grad.setColorAt(1.0, c.lighter(115))
                p.setBrush(grad)
                p.drawRoundedRect(fill_rect, 5, 5)

            p.setPen(QColor("#f8fafc" if is_top else "#94a3b8"))
            p.drawText(QRectF(bar_x + bar_w + 6, y, pct_w, self.row_height), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, f"{prob*100:.1f}%")


class ConfidenceTimelineWidget(QWidget):
    """Scrolling 20-second dual confidence curve for expression & gesture streams."""

    def __init__(self, max_points: int = 180, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._expr_vals: deque[float] = deque(maxlen=max_points)
        self._gest_vals: deque[float] = deque(maxlen=max_points)
        self.setMinimumHeight(180)

    def set_history(self, expr_vals: Sequence[float], gest_vals: Sequence[float]) -> None:
        self._expr_vals.clear()
        self._gest_vals.clear()
        self._expr_vals.extend(expr_vals[-self._expr_vals.maxlen:])
        self._gest_vals.extend(gest_vals[-self._gest_vals.maxlen:])
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect().adjusted(36, 22, -12, -24)

        # Background card
        p.setPen(QPen(QColor("#243047"), 1))
        p.setBrush(QColor("#0d1526"))
        p.drawRoundedRect(self.rect().adjusted(1, 1, -1, -1), 10, 10)

        # Grid lines
        p.setPen(QPen(QColor("#1e293b"), 1, Qt.PenStyle.DashLine))
        font = QFont(self.font())
        font.setPointSize(8)
        p.setFont(font)
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            yy = rect.bottom() - frac * rect.height()
            p.drawLine(QPointF(rect.left(), yy), QPointF(rect.right(), yy))
            p.setPen(QColor("#64748b"))
            p.drawText(QRectF(2, yy - 8, 30, 16), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"{int(frac*100)}")
            p.setPen(QPen(QColor("#1e293b"), 1, Qt.PenStyle.DashLine))

        # Legend
        p.setPen(QColor("#22c55e"))
        p.drawText(QRectF(rect.left(), 4, 120, 16), Qt.AlignmentFlag.AlignLeft, "● 表情置信度")
        p.setPen(QColor("#38bdf8"))
        p.drawText(QRectF(rect.left() + 100, 4, 120, 16), Qt.AlignmentFlag.AlignLeft, "● 手势置信度")

        def draw_series(vals: Sequence[float], color_hex: str) -> None:
            if len(vals) < 2:
                return
            path = QPainterPath()
            n = len(vals)
            for i, v in enumerate(vals):
                x = rect.left() + (i / max(1, n - 1)) * rect.width()
                y = rect.bottom() - max(0.0, min(1.0, v)) * rect.height()
                if i == 0:
                    path.moveTo(x, y)
                else:
                    path.lineTo(x, y)
            pen = QPen(QColor(color_hex), 2.2)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)

        draw_series(list(self._expr_vals), "#22c55e")
        draw_series(list(self._gest_vals), "#38bdf8")

        p.setPen(QColor("#64748b"))
        p.drawText(QRectF(rect.left(), rect.bottom() + 4, rect.width(), 16), Qt.AlignmentFlag.AlignCenter, "实时滚动窗口（置信度 %）")
