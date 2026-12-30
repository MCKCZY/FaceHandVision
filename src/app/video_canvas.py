"""Zero-copy QPainter VideoCanvasWidget with Multi-Face Tracking, Head Pose, Trajectory Trails & PiP Radar."""

from __future__ import annotations

import math

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QImage,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
)
from PySide6.QtWidgets import QWidget

from src.common.config import DEFAULT_CONF_THRESHOLD
from src.common.labels import EXPRESSION_CLASSES, GESTURE_CLASSES
from src.inference.detector import (
    FACE_OVAL_IDX,
    HAND_CONNECTIONS,
    LEFT_BROW_IDX,
    LEFT_EYE_IDX,
    LIPS_OUTER_IDX,
    NOSE_IDX,
    RIGHT_BROW_IDX,
    RIGHT_EYE_IDX,
)
from src.inference.engine import FaceResult, FrameAnalysis, HandResult


def _draw_corner_brackets(
    p: QPainter,
    rect: QRectF,
    color: QColor,
    line_w: float = 2.6,
    frac: float = 0.22,
    dashed: bool = False,
) -> None:
    """Draw sleek tactical corner brackets around a bounding box."""
    pen = QPen(color, line_w)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    if dashed:
        pen.setStyle(Qt.PenStyle.DashLine)
        pen.setDashPattern([5.0, 4.0])
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)

    l = max(12.0, min(rect.width(), rect.height()) * frac)
    x1, y1, x2, y2 = rect.left(), rect.top(), rect.right(), rect.bottom()

    # Subtle outer frame
    thin = QColor(color)
    thin.setAlpha(95 if not dashed else 140)
    thin_pen = QPen(thin, 1.1)
    if dashed:
        thin_pen.setStyle(Qt.PenStyle.DashLine)
    p.setPen(thin_pen)
    p.drawRoundedRect(rect, 4, 4)

    p.setPen(pen)
    # Top-left
    p.drawLine(QPointF(x1, y1), QPointF(x1 + l, y1))
    p.drawLine(QPointF(x1, y1), QPointF(x1, y1 + l))
    # Top-right
    p.drawLine(QPointF(x2, y1), QPointF(x2 - l, y1))
    p.drawLine(QPointF(x2, y1), QPointF(x2, y1 + l))
    # Bottom-left
    p.drawLine(QPointF(x1, y2), QPointF(x1 + l, y2))
    p.drawLine(QPointF(x1, y2), QPointF(x1, y2 - l))
    # Bottom-right
    p.drawLine(QPointF(x2, y2), QPointF(x2 - l, y2))
    p.drawLine(QPointF(x2, y2), QPointF(x2, y2 - l))


def _draw_pill_badge(
    p: QPainter,
    x: float,
    y: float,
    text: str,
    border_color: QColor,
    bg_alpha: int = 215,
    font_size: int = 10,
    bold: bool = True,
    max_right: float | None = None,
) -> QRectF:
    f = QFont(p.font())
    f.setPointSize(font_size)
    f.setBold(bold)
    p.setFont(f)
    fm = QFontMetricsF(f)
    tw = fm.horizontalAdvance(text)
    th = fm.height()
    bw = tw + 16.0
    bh = th + 8.0
    if max_right is not None and x + bw > max_right:
        x = max(4.0, max_right - bw)
    y = max(4.0, y)
    r = QRectF(x, y, bw, bh)
    p.setPen(QPen(border_color, 1.5))
    p.setBrush(QColor(9, 14, 27, bg_alpha))
    p.drawRoundedRect(r, 6.0, 6.0)
    p.setPen(QColor("#f8fafc"))
    p.drawText(r, Qt.AlignmentFlag.AlignCenter, text)
    return r


def _draw_arrow(p: QPainter, start: QPointF, end: QPointF, color: QColor, width: float = 2.6) -> None:
    dx, dy = end.x() - start.x(), end.y() - start.y()
    length = math.hypot(dx, dy)
    if length < 4.0:
        return
    pen = QPen(color, width)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    p.setPen(pen)
    p.drawLine(start, end)
    angle = math.atan2(dy, dx)
    head_len = min(14.0, max(7.0, length * 0.25))
    a1 = angle + math.radians(150)
    a2 = angle - math.radians(150)
    p1 = QPointF(end.x() + head_len * math.cos(a1), end.y() + head_len * math.sin(a1))
    p2 = QPointF(end.x() + head_len * math.cos(a2), end.y() + head_len * math.sin(a2))
    p.setBrush(color)
    p.drawPolygon(QPolygonF([end, p1, p2]))


class VideoCanvasWidget(QWidget):
    """High-FPS zero-copy QPainter display canvas with interactive face lock & PiP radar."""

    faceClicked = Signal(int)         # emitted with track_id
    backgroundClicked = Signal()      # emitted when clicking outside any face

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(700, 480)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setStyleSheet("background-color: #050914; border: 1px solid #243047; border-radius: 12px;")

        self._frame_bgr: np.ndarray | None = None
        self._analysis: FrameAnalysis | None = None
        self._capture_fps: float = 0.0
        self._infer_fps: float = 0.0
        self._stream_label: str = ""

        # Display flags
        self.show_mesh: bool = True
        self.show_skeleton: bool = True
        self.show_gradcam: bool = False
        self.show_tracking: bool = True
        self.show_trajectory: bool = True
        self.show_head_pose: bool = True
        self.show_minimap: bool = True
        self.auto_follow_active: bool = False
        self.auto_follow_zoom: float = 1.65
        self.conf_threshold: float = DEFAULT_CONF_THRESHOLD

        # Latest transform for mouse hit-testing
        self._last_dest_rect = QRectF(0, 0, 1, 1)
        self._last_vp = (0, 0, 1, 1)

    def set_frame(
        self,
        frame_bgr: np.ndarray,
        analysis: FrameAnalysis,
        capture_fps: float = 0.0,
        infer_fps: float = 0.0,
        stream_label: str = "",
    ) -> None:
        self._frame_bgr = frame_bgr
        self._analysis = analysis
        self._capture_fps = capture_fps
        self._infer_fps = infer_fps
        if stream_label:
            self._stream_label = stream_label
        self.update()

    def clear_frame(self) -> None:
        self._frame_bgr = None
        self._analysis = None
        self.update()

    def _prepare_display_bgr(self, frame_bgr: np.ndarray, analysis: FrameAnalysis) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        fh, fw = frame_bgr.shape[:2]
        vx1, vy1, vx2, vy2 = analysis.follow_viewport
        vx1 = max(0, min(fw - 1, int(vx1)))
        vy1 = max(0, min(fh - 1, int(vy1)))
        vx2 = max(vx1 + 1, min(fw, int(vx2)))
        vy2 = max(vy1 + 1, min(fh, int(vy2)))
        vp = (vx1, vy1, vx2, vy2)

        if self.show_gradcam:
            # Copy only when blending Grad-CAM ROIs so raw frame remains untouched
            work = frame_bgr.copy()
            for fr in analysis.faces:
                if fr.track.is_predicted:
                    continue
                x1, y1, x2, y2 = fr.track.bbox_xyxy
                if x2 > x1 + 4 and y2 > y1 + 4:
                    cam = cv2.resize(fr.cam_overlay_bgr, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR)
                    work[y1:y2, x1:x2] = cv2.addWeighted(work[y1:y2, x1:x2], 0.25, cam, 0.75, 0.0)
            for hr in analysis.hands:
                x1, y1, x2, y2 = hr.detection.bbox_xyxy
                if x2 > x1 + 4 and y2 > y1 + 4:
                    cam = cv2.resize(hr.cam_overlay_bgr, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR)
                    work[y1:y2, x1:x2] = cv2.addWeighted(work[y1:y2, x1:x2], 0.25, cam, 0.75, 0.0)
        else:
            work = frame_bgr

        if vp != (0, 0, fw, fh):
            cropped = np.ascontiguousarray(work[vy1:vy2, vx1:vx2])
            return cropped, vp
        return np.ascontiguousarray(work), vp

    def _compute_dest_rect(self, view_w: int, view_h: int, target_w: float, target_h: float) -> QRectF:
        if view_w <= 0 or view_h <= 0:
            return QRectF(0, 0, target_w, target_h)
        scale = min(target_w / float(view_w), target_h / float(view_h))
        dw = view_w * scale
        dh = view_h * scale
        dx = (target_w - dw) * 0.5
        dy = (target_h - dh) * 0.5
        return QRectF(dx, dy, dw, dh)

    def _render_to_painter(self, p: QPainter, target_w: float, target_h: float, save_hit_info: bool = False) -> None:
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        # Background
        p.fillRect(QRectF(0, 0, target_w, target_h), QColor("#050914"))

        if self._frame_bgr is None or self._analysis is None:
            p.setPen(QColor("#94a3b8"))
            f = QFont(self.font())
            f.setPointSize(13)
            p.setFont(f)
            p.drawText(QRectF(0, 0, target_w, target_h), Qt.AlignmentFlag.AlignCenter, "点击「启动摄像头」或「导入图片/视频」开始实时视觉分析")
            return

        analysis = self._analysis
        fh, fw = self._frame_bgr.shape[:2]
        disp_bgr, vp = self._prepare_display_bgr(self._frame_bgr, analysis)
        vx1, vy1, vx2, vy2 = vp
        vw, vh = disp_bgr.shape[1], disp_bgr.shape[0]

        # Zero-copy QImage using native Format_BGR888 (no BGR->RGB or PIL round-trip!)
        qimg = QImage(disp_bgr.data, vw, vh, vw * 3, QImage.Format.Format_BGR888)
        dest = self._compute_dest_rect(vw, vh, target_w, target_h)
        p.drawImage(dest, qimg)

        if save_hit_info:
            self._last_dest_rect = dest
            self._last_vp = vp

        sx = dest.width() / float(vw)
        sy = dest.height() / float(vh)

        def to_px(fx: float, fy: float) -> QPointF:
            return QPointF(dest.left() + (fx - vx1) * sx, dest.top() + (fy - vy1) * sy)

        # Clip vector overlays to video surface rect
        p.save()
        p.setClipRect(dest)

        # 1. Draw tracked faces (trajectory -> mesh -> reticle -> gaze -> badge)
        hide_bottom_chip = analysis.hold_state.progress > 0.02
        for fr in analysis.faces:
            self._draw_face(p, fr, to_px, sx, sy, dest, hide_bottom_chip=hide_bottom_chip)

        # 2. Draw hands (skeleton -> box -> badge)
        for hr in analysis.hands:
            self._draw_hand(p, hr, to_px, sx, sy, dest)

        # 3. Top-left glassmorphism performance HUD
        n_faces = len(analysis.faces)
        n_hands = len(analysis.hands)
        lock_txt = f"锁定 ID#{analysis.locked_track_id}" if analysis.locked_track_id is not None else "自动主目标"
        hud_parts = [
            f"采集 {self._capture_fps:4.1f} FPS",
            f"推理 {self._infer_fps:4.1f} FPS",
            f"检测 {analysis.detect_ms:4.1f}ms",
            f"追踪 {analysis.track_ms:3.1f}ms",
            f"ONNX {analysis.onnx_ms:4.1f}ms",
            f"人脸 {n_faces} · 手部 {n_hands} · {lock_txt}",
        ]
        if self._stream_label:
            hud_parts.insert(0, self._stream_label)
        hud_text = "  |  ".join(hud_parts)
        _draw_pill_badge(p, dest.left() + 12, dest.top() + 12, hud_text, QColor("#38bdf8"), bg_alpha=195, font_size=9, bold=False, max_right=dest.right() - 12)

        if self.auto_follow_active and vp != (0, 0, fw, fh):
            _draw_pill_badge(
                p,
                dest.right() - 150,
                dest.top() + 12,
                f"🎯 智能跟随 {self.auto_follow_zoom:.2f}x",
                QColor("#f59e0b"),
                bg_alpha=205,
                font_size=9,
                bold=True,
                max_right=dest.right() - 12,
            )

        # 4. Bottom hold-command progress bar
        hold = analysis.hold_state
        if hold.progress > 0.02 and hold.description:
            pw = min(380.0, dest.width() - 40.0)
            px = dest.left() + (dest.width() - pw) * 0.5
            py = dest.bottom() - 46.0
            bar_card = QRectF(px, py, pw, 34.0)
            p.setPen(QPen(QColor("#38bdf8"), 1.5))
            p.setBrush(QColor(9, 14, 27, 220))
            p.drawRoundedRect(bar_card, 8.0, 8.0)
            f = QFont(self.font())
            f.setPointSize(9)
            f.setBold(True)
            p.setFont(f)
            p.setPen(QColor("#f8fafc"))
            p.drawText(QRectF(px + 10, py + 2, pw - 20, 20), Qt.AlignmentFlag.AlignCenter, f"长按触发: {hold.description}")
            fill_w = max(6.0, (pw - 16.0) * hold.progress)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#22c55e"))
            p.drawRoundedRect(QRectF(px + 8, py + 24, fill_w, 6.0), 3.0, 3.0)

        # 5. PiP Radar Minimap when Auto-Follow is active
        if self.show_minimap and self.auto_follow_active and vp != (0, 0, fw, fh):
            self._draw_minimap(p, dest, fw, fh, vp, analysis)

        p.restore()

    def _draw_face(self, p: QPainter, fr: FaceResult, to_px, sx: float, sy: float, dest: QRectF, hide_bottom_chip: bool = False) -> None:
        tr = fr.track
        spec = EXPRESSION_CLASSES[fr.top_idx]
        is_locked = tr.is_locked
        is_pred = tr.is_predicted

        if is_pred:
            box_color = QColor("#f59e0b")
        elif is_locked:
            box_color = QColor("#38bdf8")
        else:
            box_color = QColor(spec.color_hex)

        # Trajectory trail (fading polyline)
        if self.show_trajectory and len(tr.trajectory) >= 2:
            pts = tr.trajectory
            n = len(pts)
            for i in range(1, n):
                frac = i / float(n - 1)
                tc = QColor(box_color)
                tc.setAlpha(int(25 + 190 * frac))
                pen = QPen(tc, 1.5 + 2.4 * frac)
                pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                p.setPen(pen)
                p.drawLine(to_px(pts[i - 1][0], pts[i - 1][1]), to_px(pts[i][0], pts[i][1]))
            # Anchor dot on current center
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(box_color)
            p.drawEllipse(to_px(tr.center_xy[0], tr.center_xy[1]), 4.0, 4.0)

        # Face contour mesh (visible only on non-occluded frames)
        if self.show_mesh and not is_pred and fr.detection is not None:
            lm = fr.detection.landmarks_px
            mesh_pen = QPen(QColor(200, 235, 255, 165), 1.0)
            p.setPen(mesh_pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            for idxs in (FACE_OVAL_IDX, LEFT_EYE_IDX, RIGHT_EYE_IDX, LEFT_BROW_IDX, RIGHT_BROW_IDX, LIPS_OUTER_IDX, NOSE_IDX):
                if max(idxs) < len(lm):
                    path = QPainterPath()
                    for k, li in enumerate(idxs):
                        pt = to_px(float(lm[li, 0]), float(lm[li, 1]))
                        if k == 0:
                            path.moveTo(pt)
                        else:
                            path.lineTo(pt)
                    p.drawPath(path)

        # Corner-bracket tracking reticle
        x1, y1, x2, y2 = tr.raw_bbox_xyxy
        tl = to_px(x1, y1)
        br = to_px(x2, y2)
        rect = QRectF(tl, br)
        if self.show_tracking:
            _draw_corner_brackets(p, rect, box_color, line_w=3.0 if is_locked else 2.3, dashed=is_pred)
            if is_locked:
                # Subtle gold inner lock ring at top-right corner
                _draw_corner_brackets(p, rect.adjusted(-5, -5, 5, 5), QColor(250, 204, 21, 180), line_w=1.4, frac=0.14)
        else:
            p.setPen(QPen(box_color, 2.0))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(rect)

        # 3D Head Pose nose direction arrow
        if self.show_head_pose and tr.gaze_start is not None and tr.gaze_end is not None:
            _draw_arrow(
                p,
                to_px(tr.gaze_start[0], tr.gaze_start[1]),
                to_px(tr.gaze_end[0], tr.gaze_end[1]),
                QColor("#facc15" if is_locked else "#38bdf8"),
                width=2.6,
            )

        # Top badge: ID + lock/occlusion + expression + confidence
        if self.show_tracking:
            prefix = f"★ ID#{tr.track_id} · " if is_locked else f"ID#{tr.track_id} · "
        else:
            prefix = ""
        if is_pred:
            label = f"{prefix}遮挡预测 ({spec.zh} {fr.confidence*100:.0f}%)"
        elif fr.confidence >= self.conf_threshold:
            label = f"{prefix}{spec.zh} {fr.confidence*100:.1f}%"
        else:
            label = f"{prefix}低置信度 ({spec.zh} {fr.confidence*100:.0f}%)"
        _draw_pill_badge(p, rect.left(), rect.top() - 32.0, label, box_color, font_size=10, bold=True, max_right=dest.right() - 8)

        # Bottom micro-telemetry chip for tracked face (avoid overlap with active hold-command bar)
        if self.show_tracking and rect.width() > 90 and not hide_bottom_chip:
            sub = f"Y:{tr.yaw:+.0f}° P:{tr.pitch:+.0f}° R:{tr.roll:+.0f}° · {tr.dwell_sec:.1f}s"
            _draw_pill_badge(p, rect.left(), min(dest.bottom() - 28.0, rect.bottom() + 4.0), sub, QColor("#475569"), bg_alpha=185, font_size=8, bold=False, max_right=dest.right() - 8)

    def _draw_hand(self, p: QPainter, hr: HandResult, to_px, sx: float, sy: float, dest: QRectF) -> None:
        spec = GESTURE_CLASSES[hr.top_idx]
        color = QColor(spec.color_hex)
        x1, y1, x2, y2 = hr.detection.raw_bbox_xyxy
        rect = QRectF(to_px(x1, y1), to_px(x2, y2))

        _draw_corner_brackets(p, rect, color, line_w=2.2, frac=0.20)

        if self.show_skeleton:
            lm = hr.detection.landmarks_px
            bone_pen = QPen(QColor(226, 232, 240, 220), 2.2)
            bone_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(bone_pen)
            for a, b in HAND_CONNECTIONS:
                p.drawLine(to_px(float(lm[a, 0]), float(lm[a, 1])), to_px(float(lm[b, 0]), float(lm[b, 1])))
            for i in range(len(lm)):
                pt = to_px(float(lm[i, 0]), float(lm[i, 1]))
                is_tip = i in (4, 8, 12, 16, 20)
                p.setPen(QPen(QColor("#0f172a"), 1.0))
                p.setBrush(color if is_tip else QColor("#f8fafc"))
                p.drawEllipse(pt, 5.2 if is_tip else 3.2, 5.2 if is_tip else 3.2)

        hand_tag = "右手" if hr.detection.handedness.lower().startswith("r") else "左手"
        if hr.confidence >= self.conf_threshold:
            label = f"{hand_tag} · {spec.zh} {hr.confidence*100:.1f}%"
        else:
            label = f"{hand_tag} · 待定 ({spec.zh} {hr.confidence*100:.0f}%)"
        _draw_pill_badge(p, rect.left(), rect.top() - 32.0, label, color, font_size=10, bold=True, max_right=dest.right() - 8)

    def _draw_minimap(
        self,
        p: QPainter,
        dest: QRectF,
        fw: int,
        fh: int,
        vp: tuple[int, int, int, int],
        analysis: FrameAnalysis,
    ) -> None:
        mw = min(192.0, dest.width() * 0.25)
        mh = mw * (fh / float(max(1, fw)))
        mx = dest.right() - mw - 14.0
        my = dest.bottom() - mh - 14.0
        card = QRectF(mx, my, mw, mh)

        p.setPen(QPen(QColor("#38bdf8"), 1.3))
        p.setBrush(QColor(8, 13, 25, 210))
        p.drawRoundedRect(card, 6.0, 6.0)

        # Active viewport rectangle
        vx1, vy1, vx2, vy2 = vp
        vr = QRectF(
            mx + (vx1 / fw) * mw,
            my + (vy1 / fh) * mh,
            ((vx2 - vx1) / fw) * mw,
            ((vy2 - vy1) / fh) * mh,
        )
        p.setPen(QPen(QColor("#f59e0b"), 1.6))
        p.setBrush(QColor(245, 158, 11, 35))
        p.drawRect(vr)

        # Tracked face dots
        for fr in analysis.faces:
            tr = fr.track
            dx = mx + (tr.center_xy[0] / fw) * mw
            dy = my + (tr.center_xy[1] / fh) * mh
            dot_c = QColor("#38bdf8" if tr.is_locked else ("#f59e0b" if tr.is_predicted else "#22c55e"))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(dot_c)
            p.drawEllipse(QPointF(dx, dy), 4.0 if tr.is_locked else 3.0, 4.0 if tr.is_locked else 3.0)

        f = QFont(self.font())
        f.setPointSize(7)
        p.setFont(f)
        p.setPen(QColor("#cbd5e1"))
        p.drawText(QRectF(mx + 5, my + 2, mw - 10, 14), Qt.AlignmentFlag.AlignLeft, "全景雷达")

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        self._render_to_painter(p, float(self.width()), float(self.height()), save_hit_info=True)
        p.end()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._analysis is not None:
            pos = event.position()
            dest = self._last_dest_rect
            if dest.width() > 2 and dest.height() > 2 and dest.contains(pos):
                vx1, vy1, vx2, vy2 = self._last_vp
                fx = vx1 + ((pos.x() - dest.left()) / dest.width()) * (vx2 - vx1)
                fy = vy1 + ((pos.y() - dest.top()) / dest.height()) * (vy2 - vy1)
                # Hit-test tracked faces (locked or smallest containing)
                best_id: int | None = None
                best_area = float("inf")
                for fr in self._analysis.faces:
                    x1, y1, x2, y2 = fr.track.raw_bbox_xyxy
                    if (x1 - 20) <= fx <= (x2 + 20) and (y1 - 20) <= fy <= (y2 + 20):
                        area = max(1.0, (x2 - x1) * (y2 - y1))
                        if area < best_area:
                            best_area = area
                            best_id = fr.track_id
                if best_id is not None:
                    self.faceClicked.emit(best_id)
                    return
                self.backgroundClicked.emit()
        super().mousePressEvent(event)

    def render_snapshot_qimage(self) -> QImage | None:
        """Render full vector-sharp annotated frame offscreen as a QImage for snapshots."""
        if self._frame_bgr is None or self._analysis is None:
            return None
        vx1, vy1, vx2, vy2 = self._analysis.follow_viewport
        out_w = max(640, int(vx2 - vx1))
        out_h = max(360, int(vy2 - vy1))
        img = QImage(out_w, out_h, QImage.Format.Format_ARGB32)
        p = QPainter(img)
        self._render_to_painter(p, float(out_w), float(out_h), save_hit_info=False)
        p.end()
        return img
