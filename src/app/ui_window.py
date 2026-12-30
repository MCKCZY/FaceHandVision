"""Interactive dark-studio PySide6 main window with multithreaded capture, Face Tracking & Smart Auto-Follow."""

from __future__ import annotations

import src.common.env_setup  # noqa: F401

import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from src.app.charts import ConfidenceTimelineWidget, ProbabilityBarsWidget
from src.app.theme import DARK_STUDIO_QSS
from src.app.video_canvas import VideoCanvasWidget
from src.app.worker import CameraCaptureThread, InferenceWorkerThread
from src.common.config import (
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_EMA_ALPHA,
    SNAPSHOTS_DIR,
    TRAINING_RUNS_DIR,
)
from src.common.io_utils import (
    format_camera_label,
    imread_unicode,
    list_camera_choices,
)
from src.common.labels import (
    EXPRESSION_CLASSES,
    GESTURE_CLASSES,
    GESTURE_HOLD_COMMANDS,
)
from src.inference.engine import FrameAnalysis, VisionEngine


def _bgr_to_pixmap(bgr: np.ndarray, max_w: int | None = None, max_h: int | None = None, keep_aspect: bool = True) -> QPixmap:
    c_bgr = np.ascontiguousarray(bgr)
    h, w, ch = c_bgr.shape
    qimg = QImage(c_bgr.data, w, h, ch * w, QImage.Format.Format_BGR888).copy()
    pix = QPixmap.fromImage(qimg)
    if max_w and max_h:
        mode = Qt.AspectRatioMode.KeepAspectRatio if keep_aspect else Qt.AspectRatioMode.IgnoreAspectRatio
        pix = pix.scaled(max_w, max_h, mode, Qt.TransformationMode.SmoothTransformation)
    return pix


class MainWindow(QMainWindow):
    def __init__(self, engine: VisionEngine | None = None, auto_start_camera: bool = False) -> None:
        super().__init__()
        self.setWindowTitle("FaceHandVision Studio — 实时人脸跟踪、表情与手势视觉分析系统")
        self.resize(1420, 860)
        self.setMinimumSize(1160, 700)
        self.setStyleSheet(DARK_STUDIO_QSS)

        self.engine = engine or VisionEngine()
        self.source_mode: str = "idle"  # "idle" | "camera" | "video" | "image"
        self.static_frame_bgr: np.ndarray | None = None
        self.last_analysis: FrameAnalysis | None = None
        self.is_paused: bool = False
        self.mirror_enabled: bool = True
        self._stream_label: str = ""
        self._updating_lock_combo: bool = False

        self.capture_thread: CameraCaptureThread | None = None
        self.infer_thread: InferenceWorkerThread | None = None

        self._toast_timer = QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.timeout.connect(lambda: self.toast_label.setVisible(False))

        self._build_ui()
        self._setup_shortcuts()
        self._load_model_insights()
        self._populate_cameras()

        if auto_start_camera:
            QTimer.singleShot(250, self._start_camera)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(12, 10, 12, 10)
        root_layout.setSpacing(10)

        # --- Top Toolbar ---
        toolbar = QFrame()
        toolbar.setObjectName("ToolbarFrame")
        tb_layout = QHBoxLayout(toolbar)
        tb_layout.setContentsMargins(12, 8, 12, 8)
        tb_layout.setSpacing(7)

        title_lbl = QLabel("👁️✋ FaceHandVision Studio")
        title_lbl.setStyleSheet("font-size: 16px; font-weight: bold; color: #38bdf8; padding-right: 6px;")
        tb_layout.addWidget(title_lbl)

        self.cam_combo = QComboBox()
        self.cam_combo.setMinimumWidth(135)
        tb_layout.addWidget(self.cam_combo)

        self.res_combo = QComboBox()
        self.res_combo.setMinimumWidth(122)
        self.res_combo.addItem("720p HD (MJPG)", (1280, 720, 30))
        self.res_combo.addItem("480p 极速", (640, 480, 30))
        tb_layout.addWidget(self.res_combo)

        self.btn_camera = QPushButton("▶ 启动摄像头")
        self.btn_camera.setObjectName("PrimaryBtn")
        self.btn_camera.clicked.connect(self._toggle_camera)
        tb_layout.addWidget(self.btn_camera)

        self.btn_follow = QPushButton("🎯 智能跟随")
        self.btn_follow.setCheckable(True)
        self.btn_follow.toggled.connect(self._on_follow_toggled)
        tb_layout.addWidget(self.btn_follow)

        self.btn_unlock = QPushButton("🔓 解除锁定")
        self.btn_unlock.setEnabled(False)
        self.btn_unlock.clicked.connect(self._unlock_target)
        tb_layout.addWidget(self.btn_unlock)

        self.btn_mirror = QPushButton("镜像: 开")
        self.btn_mirror.clicked.connect(self._toggle_mirror)
        tb_layout.addWidget(self.btn_mirror)

        self.btn_open_file = QPushButton("📂 导入")
        self.btn_open_file.clicked.connect(self._open_media_file)
        tb_layout.addWidget(self.btn_open_file)

        self.btn_pause = QPushButton("⏸ 暂停")
        self.btn_pause.clicked.connect(self._toggle_pause)
        tb_layout.addWidget(self.btn_pause)

        self.btn_snapshot = QPushButton("📸 抓拍")
        self.btn_snapshot.clicked.connect(self._save_snapshot)
        tb_layout.addWidget(self.btn_snapshot)

        tb_layout.addStretch(1)
        self.status_badge = QLabel("就绪 · ONNX 批处理")
        self.status_badge.setObjectName("StatusBadge")
        tb_layout.addWidget(self.status_badge)
        root_layout.addWidget(toolbar)

        # --- Toast notification banner ---
        self.toast_label = QLabel("")
        self.toast_label.setObjectName("ToastBanner")
        self.toast_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.toast_label.setVisible(False)
        root_layout.addWidget(self.toast_label)

        # --- Main Split Content ---
        content = QHBoxLayout()
        content.setSpacing(12)
        root_layout.addLayout(content, stretch=1)

        # Left Video Viewport (zero-copy QPainter canvas)
        left_col = QVBoxLayout()
        left_col.setSpacing(6)
        self.video_canvas = VideoCanvasWidget()
        self.video_canvas.faceClicked.connect(self._on_canvas_face_clicked)
        self.video_canvas.backgroundClicked.connect(self._unlock_target)
        left_col.addWidget(self.video_canvas, stretch=1)

        hint_bar = QLabel(
            "💡 点击人脸锁定目标  |  快捷键: [Space]暂停 [F]跟随 [G]热力图 [T]轨迹 [M]镜像 [S]抓拍 [Esc]解锁  |  手势: ✌️抓拍 👌热力图 🖐暂停 👍标记"
        )
        hint_bar.setStyleSheet("color: #94a3b8; font-size: 11.5px; padding: 2px 6px;")
        left_col.addWidget(hint_bar)
        content.addLayout(left_col, stretch=3)

        # Right Interactive Analytics Tabs
        self.tabs = QTabWidget()
        self.tabs.setFixedWidth(455)
        self.tabs.addTab(self._build_live_tab(), "实时分析")
        self.tabs.addTab(self._build_trends_tab(), "趋势统计")
        self.tabs.addTab(self._build_controls_tab(), "交互控制")
        self.tabs.addTab(self._build_model_tab(), "模型看板")
        content.addWidget(self.tabs, stretch=0)

    def _build_live_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(9)

        # Face Tracking Status Card
        track_card = QFrame()
        track_card.setObjectName("HeroCard")
        tc_l = QVBoxLayout(track_card)
        tc_l.setContentsMargins(10, 8, 10, 8)
        tc_l.setSpacing(6)
        top_row = QHBoxLayout()
        top_row.addWidget(self._section_lbl("人脸跟踪与姿态 (FACE TRACKING)"))
        top_row.addStretch(1)
        self.lbl_track_state = QLabel("待机")
        self.lbl_track_state.setStyleSheet(
            "background-color: #1e293b; color: #94a3b8; border: 1px solid #334155; border-radius: 6px; padding: 2px 8px; font-size: 11px; font-weight: bold;"
        )
        top_row.addWidget(self.lbl_track_state)
        tc_l.addLayout(top_row)

        lock_row = QHBoxLayout()
        lock_row.addWidget(QLabel("目标锁定:"))
        self.combo_lock = QComboBox()
        self.combo_lock.addItem("自动追踪主目标", None)
        self.combo_lock.currentIndexChanged.connect(self._on_lock_combo_changed)
        lock_row.addWidget(self.combo_lock, stretch=1)
        tc_l.addLayout(lock_row)

        self.lbl_track_metrics = QLabel("活跃人脸: 0  |  累计轨迹: 0  |  停留时长: --  |  移速: --")
        self.lbl_track_metrics.setStyleSheet("color: #cbd5e1; font-size: 11.5px;")
        tc_l.addWidget(self.lbl_track_metrics)

        self.lbl_head_pose = QLabel("3D 头部姿态  偏航 Yaw: --  |  俯仰 Pitch: --  |  滚转 Roll: --")
        self.lbl_head_pose.setStyleSheet("color: #38bdf8; font-size: 11.5px; font-weight: 500;")
        tc_l.addWidget(self.lbl_head_pose)
        layout.addWidget(track_card)

        # Hero Cards Row
        heroes = QHBoxLayout()
        heroes.setSpacing(8)

        expr_card = QFrame()
        expr_card.setObjectName("HeroCard")
        ec_l = QVBoxLayout(expr_card)
        ec_l.setContentsMargins(10, 8, 10, 8)
        ec_l.addWidget(self._section_lbl("人脸表情 (EXPRESSION)"))
        self.lbl_expr_hero = QLabel("😐 等待检测")
        self.lbl_expr_hero.setObjectName("HeroTitle")
        ec_l.addWidget(self.lbl_expr_hero)
        self.lbl_expr_sub = QLabel("置信度: --  |  效价: --")
        self.lbl_expr_sub.setObjectName("HeroSub")
        ec_l.addWidget(self.lbl_expr_sub)
        self.bar_expr_conf = QProgressBar()
        self.bar_expr_conf.setRange(0, 100)
        self.bar_expr_conf.setStyleSheet("QProgressBar::chunk { background-color: #22c55e; border-radius: 4px; }")
        ec_l.addWidget(self.bar_expr_conf)
        heroes.addWidget(expr_card)

        gest_card = QFrame()
        gest_card.setObjectName("HeroCard")
        gc_l = QVBoxLayout(gest_card)
        gc_l.setContentsMargins(10, 8, 10, 8)
        gc_l.addWidget(self._section_lbl("手部手势 (GESTURE)"))
        self.lbl_gest_hero = QLabel("🤚 等待检测")
        self.lbl_gest_hero.setObjectName("HeroTitle")
        gc_l.addWidget(self.lbl_gest_hero)
        self.lbl_gest_sub = QLabel("置信度: --")
        self.lbl_gest_sub.setObjectName("HeroSub")
        gc_l.addWidget(self.lbl_gest_sub)
        self.bar_gest_conf = QProgressBar()
        self.bar_gest_conf.setRange(0, 100)
        gc_l.addWidget(self.bar_gest_conf)
        heroes.addWidget(gest_card)
        layout.addLayout(heroes)

        # ROI + Live Grad-CAM Previews
        roi_card = QFrame()
        roi_card.setObjectName("PanelCard")
        roi_l = QVBoxLayout(roi_card)
        roi_l.setContentsMargins(10, 8, 10, 8)
        roi_l.addWidget(self._section_lbl("ROI 裁剪与实时 Grad-CAM 热力图"))
        thumbs = QHBoxLayout()
        thumbs.setSpacing(8)
        self.lbl_face_roi = self._make_roi_box("人脸热力图")
        self.lbl_hand_roi = self._make_roi_box("手势热力图")
        thumbs.addWidget(self.lbl_face_roi)
        thumbs.addWidget(self.lbl_hand_roi)
        roi_l.addLayout(thumbs)
        self.lbl_fusion_info = QLabel("融合诊断: 等待检测手部目标...")
        self.lbl_fusion_info.setStyleSheet("color: #94a3b8; font-size: 11px;")
        roi_l.addWidget(self.lbl_fusion_info)
        layout.addWidget(roi_card)

        # Expression Probability Bars
        e_bar_card = QFrame()
        e_bar_card.setObjectName("PanelCard")
        eb_l = QVBoxLayout(e_bar_card)
        eb_l.setContentsMargins(10, 8, 10, 8)
        eb_l.addWidget(self._section_lbl("7 类人脸表情概率分布"))
        self.expr_bars = ProbabilityBarsWidget(row_height=21)
        eb_l.addWidget(self.expr_bars)
        layout.addWidget(e_bar_card)

        # Gesture Probability Bars (top 8)
        g_bar_card = QFrame()
        g_bar_card.setObjectName("PanelCard")
        gb_l = QVBoxLayout(g_bar_card)
        gb_l.setContentsMargins(10, 8, 10, 8)
        gb_l.addWidget(self._section_lbl("13 类手势识别 Top-8 概率分布"))
        self.gest_bars = ProbabilityBarsWidget(row_height=21)
        gb_l.addWidget(self.gest_bars)
        layout.addWidget(g_bar_card)

        layout.addStretch(1)
        scroll.setWidget(container)
        return scroll

    def _build_trends_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        layout.addWidget(self._section_lbl("最近窗口置信度变化曲线"))
        self.timeline_chart = ConfidenceTimelineWidget(max_points=200)
        layout.addWidget(self.timeline_chart)

        stat_card = QFrame()
        stat_card.setObjectName("PanelCard")
        sl = QVBoxLayout(stat_card)
        sl.setContentsMargins(12, 10, 12, 10)
        sl.addWidget(self._section_lbl("当前会话统计摘要"))
        self.lbl_session_stats = QLabel("已分析帧数: 0\n累计追踪人脸 ID 数: 0\n主导表情: --\n主导手势: --\n已触发指令事件: 0 次")
        self.lbl_session_stats.setStyleSheet("color: #e2e8f0; line-height: 1.6;")
        sl.addWidget(self.lbl_session_stats)

        btn_row = QHBoxLayout()
        btn_export = QPushButton("📄 导出会话报告 (JSON/CSV)")
        btn_export.setObjectName("PrimaryBtn")
        btn_export.clicked.connect(self._export_report)
        btn_reset = QPushButton("重置统计")
        btn_reset.clicked.connect(self._reset_session_stats)
        btn_row.addWidget(btn_export)
        btn_row.addWidget(btn_reset)
        sl.addLayout(btn_row)
        layout.addWidget(stat_card)

        ev_card = QFrame()
        ev_card.setObjectName("PanelCard")
        el = QVBoxLayout(ev_card)
        el.setContentsMargins(12, 10, 12, 10)
        el.addWidget(self._section_lbl("最近触发的手势指令日志"))
        self.lbl_event_log = QLabel("暂无触发记录")
        self.lbl_event_log.setWordWrap(True)
        self.lbl_event_log.setStyleSheet("color: #cbd5e1; font-size: 12px;")
        el.addWidget(self.lbl_event_log)
        layout.addWidget(ev_card)
        layout.addStretch(1)
        return w

    def _build_controls_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        disp_card = QFrame()
        disp_card.setObjectName("PanelCard")
        dl = QVBoxLayout(disp_card)
        dl.setContentsMargins(12, 10, 12, 10)
        dl.addWidget(self._section_lbl("画面叠加与人脸跟踪开关"))

        self.chk_tracking = QCheckBox("显示人脸追踪框与 ID (Kalman)")
        self.chk_tracking.setChecked(True)
        self.chk_trajectory = QCheckBox("显示人脸运动轨迹尾迹")
        self.chk_trajectory.setChecked(True)
        self.chk_head_pose = QCheckBox("显示 3D 头部姿态朝向箭头")
        self.chk_head_pose.setChecked(True)
        self.chk_mesh = QCheckBox("显示人脸轮廓网格 (Face Mesh)")
        self.chk_mesh.setChecked(True)
        self.chk_skeleton = QCheckBox("显示手部 21 点骨架 (Hand Skeleton)")
        self.chk_skeleton.setChecked(True)
        self.chk_gradcam = QCheckBox("在主画面叠加实时 Grad-CAM 热力图")
        self.chk_gradcam.setChecked(False)
        self.chk_follow = QCheckBox("启用智能云台跟随 (Center-Stage)")
        self.chk_follow.setChecked(False)
        self.chk_follow.toggled.connect(self._on_follow_toggled)
        self.chk_commands = QCheckBox("启用手势长按交互指令 (1.2s 触发)")
        self.chk_commands.setChecked(True)
        self.chk_commands.toggled.connect(lambda v: setattr(self.engine, "commands_enabled", v))

        for chk in (self.chk_tracking, self.chk_trajectory, self.chk_head_pose, self.chk_mesh, self.chk_skeleton, self.chk_gradcam, self.chk_follow, self.chk_commands):
            chk.toggled.connect(self._sync_canvas_flags)
            dl.addWidget(chk)
        layout.addWidget(disp_card)

        follow_card = QFrame()
        follow_card.setObjectName("PanelCard")
        fl = QVBoxLayout(follow_card)
        fl.setContentsMargins(12, 10, 12, 10)
        fl.setSpacing(7)
        fl.addWidget(self._section_lbl("智能云台跟随参数"))

        self.lbl_zoom = QLabel("跟随变焦倍率: 1.65x")
        fl.addWidget(self.lbl_zoom)
        self.slider_zoom = QSlider(Qt.Orientation.Horizontal)
        self.slider_zoom.setRange(120, 220)
        self.slider_zoom.setValue(165)
        self.slider_zoom.valueChanged.connect(self._on_zoom_changed)
        fl.addWidget(self.slider_zoom)

        self.lbl_smooth = QLabel("跟随平滑阻尼: 0.85")
        fl.addWidget(self.lbl_smooth)
        self.slider_smooth = QSlider(Qt.Orientation.Horizontal)
        self.slider_smooth.setRange(50, 95)
        self.slider_smooth.setValue(85)
        self.slider_smooth.valueChanged.connect(self._on_smooth_changed)
        fl.addWidget(self.slider_smooth)
        layout.addWidget(follow_card)

        algo_card = QFrame()
        algo_card.setObjectName("PanelCard")
        al = QVBoxLayout(algo_card)
        al.setContentsMargins(12, 10, 12, 10)
        al.setSpacing(7)
        al.addWidget(self._section_lbl("推理与融合参数"))

        al.addWidget(QLabel("手势识别模式:"))
        self.combo_fusion = QComboBox()
        self.combo_fusion.addItem("视觉 CNN + 关键点 MLP 融合 (推荐)", "fused")
        self.combo_fusion.addItem("仅视觉 CNN (FaceHandNet)", "cnn")
        self.combo_fusion.addItem("仅 91-D 关键点 MLP", "landmark")
        self.combo_fusion.currentIndexChanged.connect(self._on_fusion_changed)
        al.addWidget(self.combo_fusion)

        self.lbl_thresh = QLabel(f"置信度显示阈值: {DEFAULT_CONF_THRESHOLD:.2f}")
        al.addWidget(self.lbl_thresh)
        self.slider_thresh = QSlider(Qt.Orientation.Horizontal)
        self.slider_thresh.setRange(20, 90)
        self.slider_thresh.setValue(int(DEFAULT_CONF_THRESHOLD * 100))
        self.slider_thresh.valueChanged.connect(self._on_thresh_changed)
        al.addWidget(self.slider_thresh)

        self.lbl_ema = QLabel(f"EMA 时序平滑系数: {DEFAULT_EMA_ALPHA:.2f}")
        al.addWidget(self.lbl_ema)
        self.slider_ema = QSlider(Qt.Orientation.Horizontal)
        self.slider_ema.setRange(0, 85)
        self.slider_ema.setValue(int(DEFAULT_EMA_ALPHA * 100))
        self.slider_ema.valueChanged.connect(self._on_ema_changed)
        al.addWidget(self.slider_ema)
        layout.addWidget(algo_card)

        cmd_card = QFrame()
        cmd_card.setObjectName("PanelCard")
        cl = QVBoxLayout(cmd_card)
        cl.setContentsMargins(12, 10, 12, 10)
        cl.addWidget(self._section_lbl("交互手势指令速查"))
        lines = [f"• {desc}" for _, desc in GESTURE_HOLD_COMMANDS.values()]
        cmd_lbl = QLabel("\n".join(lines))
        cmd_lbl.setStyleSheet("color: #cbd5e1; font-size: 12px; line-height: 1.7;")
        cl.addWidget(cmd_lbl)
        self.bar_hold = QProgressBar()
        self.bar_hold.setRange(0, 100)
        self.bar_hold.setValue(0)
        cl.addWidget(self.bar_hold)
        layout.addWidget(cmd_card)
        layout.addStretch(1)
        scroll.setWidget(container)
        return scroll

    def _build_model_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        meta_card = QFrame()
        meta_card.setObjectName("PanelCard")
        ml = QVBoxLayout(meta_card)
        ml.setContentsMargins(12, 10, 12, 10)
        ml.addWidget(self._section_lbl("模型训练与测试集评估指标"))
        self.lbl_model_summary = QLabel("加载模型信息中...")
        self.lbl_model_summary.setWordWrap(True)
        self.lbl_model_summary.setStyleSheet("color: #e2e8f0; font-size: 12px; line-height: 1.6;")
        ml.addWidget(self.lbl_model_summary)
        layout.addWidget(meta_card)

        self.lbl_curve_img = QLabel()
        self.lbl_curve_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._section_lbl("训练收敛曲线"))
        layout.addWidget(self.lbl_curve_img)

        self.lbl_cm_img = QLabel()
        self.lbl_cm_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._section_lbl("混淆矩阵评估"))
        layout.addWidget(self.lbl_cm_img)

        layout.addStretch(1)
        scroll.setWidget(container)
        return scroll

    def _setup_shortcuts(self) -> None:
        QShortcut(QKeySequence(Qt.Key.Key_Space), self, activated=self._toggle_pause)
        QShortcut(QKeySequence("F"), self, activated=lambda: self.btn_follow.setChecked(not self.btn_follow.isChecked()))
        QShortcut(QKeySequence("G"), self, activated=lambda: self.chk_gradcam.setChecked(not self.chk_gradcam.isChecked()))
        QShortcut(QKeySequence("T"), self, activated=lambda: self.chk_trajectory.setChecked(not self.chk_trajectory.isChecked()))
        QShortcut(QKeySequence("M"), self, activated=self._toggle_mirror)
        QShortcut(QKeySequence("S"), self, activated=self._save_snapshot)
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, activated=self._unlock_target)

    def _section_lbl(self, text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setObjectName("SectionTitle")
        return lbl

    def _make_roi_box(self, placeholder: str) -> QLabel:
        lbl = QLabel(placeholder)
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl.setFixedSize(192, 136)
        lbl.setStyleSheet("background-color: #090f1d; border: 1px solid #243047; border-radius: 8px; color: #64748b; font-size: 12px;")
        return lbl

    def _load_model_insights(self) -> None:
        m = self.engine.metadata.get("metrics") or {}
        expr = m.get("expression_test", {})
        gest = m.get("gesture_test", {})
        lat = m.get("onnx_latency_ms", {})
        txt = (
            f"<b>骨干网络:</b> EfficientNet-B0 (共享) + TaskSEAdapter + 双精确 CAM 头<br>"
            f"<b>跟踪管线:</b> 多线程采集/推理 + 并行 MediaPipe VIDEO + Kalman 追踪 + 批处理 ONNX<br>"
            f"<b>融合分支:</b> GestureLandmarkMLP (91-D 归一化几何关键点)<br>"
            f"<b>参数量:</b> CNN {m.get('facehand_params', 0):,} | MLP {m.get('landmark_mlp_params', 0):,}<br>"
            f"<b>实际训练耗时:</b> {m.get('training_duration_min', '--')} 分钟<br>"
            f"<b>RAF-DB 表情测试集:</b> Acc <b>{expr.get('accuracy', 0)*100:.2f}%</b> | Macro-F1 <b>{expr.get('macro_f1', 0)*100:.2f}%</b><br>"
            f"<b>HaGRID 手势测试集 (融合):</b> Acc <b>{gest.get('fused_accuracy', 0)*100:.2f}%</b> | Macro-F1 <b>{gest.get('fused_macro_f1', 0)*100:.2f}%</b><br>"
            f"<b>单分支对比:</b> CNN {gest.get('cnn_only_accuracy', 0)*100:.2f}% | MLP {gest.get('landmark_only_accuracy', 0)*100:.2f}%<br>"
            f"<b>ONNX CPU 延迟:</b> CNN {lat.get('facehand_net', '--')} ms | MLP {lat.get('landmark_mlp', '--')} ms"
        )
        self.lbl_model_summary.setText(txt)
        for lbl, fname in ((self.lbl_curve_img, "training_curves.png"), (self.lbl_cm_img, "confusion_matrices.png")):
            p = TRAINING_RUNS_DIR / fname
            if p.exists():
                pix = QPixmap(str(p)).scaledToWidth(410, Qt.TransformationMode.SmoothTransformation)
                lbl.setPixmap(pix)

    def _populate_cameras(self) -> None:
        self.cam_combo.clear()
        for idx, name in list_camera_choices():
            self.cam_combo.addItem(name, idx)

    def _sync_canvas_flags(self) -> None:
        self.video_canvas.show_tracking = self.chk_tracking.isChecked()
        self.video_canvas.show_trajectory = self.chk_trajectory.isChecked()
        self.video_canvas.show_head_pose = self.chk_head_pose.isChecked()
        self.video_canvas.show_mesh = self.chk_mesh.isChecked()
        self.video_canvas.show_skeleton = self.chk_skeleton.isChecked()
        self.video_canvas.show_gradcam = self.chk_gradcam.isChecked()
        self.video_canvas.auto_follow_active = self.engine.auto_follow.enabled
        self.video_canvas.auto_follow_zoom = self.engine.auto_follow.zoom_level
        self.video_canvas.conf_threshold = self.engine.conf_threshold
        self.video_canvas.update()

    def _on_follow_toggled(self, enabled: bool) -> None:
        self.engine.auto_follow.enabled = bool(enabled)
        if self.btn_follow.isChecked() != bool(enabled):
            self.btn_follow.blockSignals(True)
            self.btn_follow.setChecked(bool(enabled))
            self.btn_follow.blockSignals(False)
        if self.chk_follow.isChecked() != bool(enabled):
            self.chk_follow.blockSignals(True)
            self.chk_follow.setChecked(bool(enabled))
            self.chk_follow.blockSignals(False)
        self._sync_canvas_flags()
        if not enabled:
            self.engine.auto_follow.reset()
        self._show_toast("🎯 智能云台跟随已开启" if enabled else "智能云台跟随已关闭", 1600)

    def _on_zoom_changed(self, value: int) -> None:
        z = value / 100.0
        self.engine.auto_follow.zoom_level = z
        self.lbl_zoom.setText(f"跟随变焦倍率: {z:.2f}x")
        self._sync_canvas_flags()

    def _on_smooth_changed(self, value: int) -> None:
        s = value / 100.0
        self.engine.auto_follow.smoothness = s
        self.lbl_smooth.setText(f"跟随平滑阻尼: {s:.2f}")

    def _on_canvas_face_clicked(self, track_id: int) -> None:
        self.engine.tracker.lock_track(track_id)
        self.btn_unlock.setEnabled(True)
        self._show_toast(f"🎯 已锁定追踪目标 ID #{track_id}（按 Esc 或点击空白处解除）", 2000)

    def _unlock_target(self) -> None:
        if self.engine.tracker.locked_id is not None:
            self.engine.tracker.unlock()
            self.btn_unlock.setEnabled(False)
            self._updating_lock_combo = True
            self.combo_lock.setCurrentIndex(0)
            self._updating_lock_combo = False
            self._show_toast("🔓 已解除锁定，恢复自动主目标追踪", 1600)

    def _on_lock_combo_changed(self) -> None:
        if self._updating_lock_combo:
            return
        tid = self.combo_lock.currentData()
        if tid is None:
            self.engine.tracker.unlock()
            self.btn_unlock.setEnabled(False)
        else:
            self.engine.tracker.lock_track(int(tid))
            self.btn_unlock.setEnabled(True)

    def _show_toast(self, msg: str, ms: int = 2400) -> None:
        self.toast_label.setText(msg)
        self.toast_label.setVisible(True)
        self._toast_timer.start(ms)

    def _toggle_camera(self) -> None:
        if self.source_mode == "camera":
            self._stop_stream()
        else:
            self._start_camera()

    def _start_camera(self) -> None:
        self._stop_stream()
        cam_idx = int(self.cam_combo.currentData() or 0)
        w, h, fps = self.res_combo.currentData() or (1280, 720, 30)
        self.engine.reset_temporal(reset_tracker=True)
        self.is_paused = False
        self.source_mode = "camera"
        self._stream_label = f"{w}×{h}"

        self.capture_thread = CameraCaptureThread(cam_idx=cam_idx, width=w, height=h, fps=fps, mirror=self.mirror_enabled, parent=self)
        self.capture_thread.streamInfoReady.connect(self._on_stream_info)
        self.capture_thread.captureError.connect(self._on_capture_error)
        self.infer_thread = InferenceWorkerThread(self.capture_thread, self.engine, parent=self)
        self.infer_thread.frameReady.connect(self._on_worker_frame_ready)

        self.capture_thread.start()
        self.infer_thread.start()

        self.btn_camera.setText("■ 停止摄像头")
        self.btn_camera.setObjectName("DangerBtn")
        self.btn_camera.style().polish(self.btn_camera)
        self.btn_pause.setText("⏸ 暂停")
        self.status_badge.setText(f"启动中 · 摄像头 {cam_idx}")

    def _stop_stream(self) -> None:
        if self.infer_thread is not None:
            self.infer_thread.stop()
            self.infer_thread = None
        if self.capture_thread is not None:
            self.capture_thread.stop()
            self.capture_thread = None
        self.source_mode = "idle"
        self._stream_label = ""
        self.btn_camera.setText("▶ 启动摄像头")
        self.btn_camera.setObjectName("PrimaryBtn")
        self.btn_camera.style().polish(self.btn_camera)
        self.status_badge.setText("就绪 · ONNX 批处理")

    def _on_stream_info(self, info: dict[str, Any]) -> None:
        self._stream_label = f"{info.get('width')}×{info.get('height')} {info.get('fourcc', '')}".strip()
        self.status_badge.setText(f"运行中 · {self._stream_label}")

    def _on_capture_error(self, msg: str) -> None:
        self._stop_stream()
        QMessageBox.warning(self, "采集失败", msg)

    def _toggle_mirror(self) -> None:
        self.mirror_enabled = not self.mirror_enabled
        self.btn_mirror.setText(f"镜像: {'开' if self.mirror_enabled else '关'}")
        if self.capture_thread is not None:
            self.capture_thread.set_mirror(self.mirror_enabled)

    def _toggle_pause(self) -> None:
        self.is_paused = not self.is_paused
        self.btn_pause.setText("▶ 恢复" if self.is_paused else "⏸ 暂停")
        if self.capture_thread is not None:
            self.capture_thread.set_paused(self.is_paused)
        if self.infer_thread is not None:
            self.infer_thread.set_paused(self.is_paused)
        self._show_toast("⏸ 已暂停实时分析" if self.is_paused else "▶ 已恢复实时分析", 1500)

    def _open_media_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择图片或视频文件",
            str(Path.home()),
            "媒体文件 (*.jpg *.jpeg *.png *.bmp *.webp *.mp4 *.avi *.mov *.mkv);;所有文件 (*)",
        )
        if not path:
            return
        p = Path(path)
        if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
            self._stop_stream()
            img = imread_unicode(p)
            if img is None:
                QMessageBox.warning(self, "读取失败", f"无法读取图片：{p}")
                return
            self.source_mode = "image"
            self.static_frame_bgr = img
            self.engine.reset_temporal(reset_tracker=True)
            self.process_and_display_frame(img, update_stats=True)
            self.status_badge.setText(f"图片模式 · {p.name}")
        else:
            self._stop_stream()
            self.engine.reset_temporal(reset_tracker=True)
            self.source_mode = "video"
            self.is_paused = False
            self._stream_label = p.name
            self.capture_thread = CameraCaptureThread(video_path=str(p), mirror=False, parent=self)
            self.capture_thread.streamInfoReady.connect(self._on_stream_info)
            self.capture_thread.captureError.connect(self._on_capture_error)
            self.infer_thread = InferenceWorkerThread(self.capture_thread, self.engine, parent=self)
            self.infer_thread.frameReady.connect(self._on_worker_frame_ready)
            self.capture_thread.start()
            self.infer_thread.start()
            self.status_badge.setText(f"视频模式 · {p.name}")

    def _on_fusion_changed(self) -> None:
        self.engine.fusion_mode = str(self.combo_fusion.currentData() or "fused")
        self._reprocess_static_if_needed()

    def _on_thresh_changed(self, value: int) -> None:
        self.engine.conf_threshold = value / 100.0
        self.lbl_thresh.setText(f"置信度显示阈值: {self.engine.conf_threshold:.2f}")
        self._sync_canvas_flags()
        self._reprocess_static_if_needed()

    def _on_ema_changed(self, value: int) -> None:
        self.engine.ema_alpha = value / 100.0
        self.lbl_ema.setText(f"EMA 时序平滑系数: {self.engine.ema_alpha:.2f}")

    def _reprocess_static_if_needed(self) -> None:
        if self.source_mode == "image" and self.static_frame_bgr is not None:
            self.process_and_display_frame(self.static_frame_bgr, update_stats=False)

    def _on_worker_frame_ready(self, frame_bgr: np.ndarray, analysis: FrameAnalysis, cap_fps: float, infer_fps: float) -> None:
        self.last_analysis = analysis
        self._sync_canvas_flags()
        self.video_canvas.set_frame(frame_bgr, analysis, capture_fps=cap_fps, infer_fps=infer_fps, stream_label=self._stream_label)
        if cap_fps > 0 or infer_fps > 0:
            self.status_badge.setText(f"{self._stream_label} · 采集 {cap_fps:.0f} / 推理 {infer_fps:.0f} FPS")
        self._update_panels(analysis)
        self._handle_hold_command(analysis)

    def process_and_display_frame(self, frame_bgr: np.ndarray, update_stats: bool = True, use_video_mode: bool = False) -> FrameAnalysis:
        analysis = self.engine.analyze(frame_bgr, update_stats=update_stats, use_video_mode=use_video_mode)
        self.last_analysis = analysis
        est_fps = 1000.0 / max(1.0, analysis.total_ms)
        self._sync_canvas_flags()
        self.video_canvas.set_frame(frame_bgr, analysis, capture_fps=est_fps, infer_fps=est_fps, stream_label=self._stream_label or "静态图")
        self._update_panels(analysis)
        self._handle_hold_command(analysis)
        return analysis

    def _handle_hold_command(self, analysis: FrameAnalysis) -> None:
        act = analysis.hold_state.triggered_action
        if not act:
            return
        if act == "snapshot":
            self._save_snapshot()
            self._show_toast("✌️ 手势触发：已自动抓拍保存截图！")
        elif act == "toggle_gradcam":
            self.chk_gradcam.setChecked(not self.chk_gradcam.isChecked())
            self._show_toast(f"👌 手势触发：Grad-CAM 热力图已{'开启' if self.chk_gradcam.isChecked() else '关闭'}")
        elif act == "toggle_pause":
            self._toggle_pause()
        elif act == "cheer":
            self._show_toast("👍 收到点赞！已记录精彩时刻到会话日志", 2500)

    def _refresh_lock_combo(self, analysis: FrameAnalysis) -> None:
        current_ids = [fr.track_id for fr in analysis.faces]
        combo_ids = [self.combo_lock.itemData(i) for i in range(1, self.combo_lock.count())]
        if current_ids != combo_ids or self.combo_lock.currentData() != analysis.locked_track_id:
            self._updating_lock_combo = True
            self.combo_lock.clear()
            self.combo_lock.addItem("自动追踪主目标", None)
            for fr in analysis.faces:
                suffix = " (遮挡)" if fr.track.is_predicted else ""
                self.combo_lock.addItem(f"锁定 ID #{fr.track_id}{suffix}", fr.track_id)
            if analysis.locked_track_id is not None:
                idx = self.combo_lock.findData(analysis.locked_track_id)
                self.combo_lock.setCurrentIndex(idx if idx >= 0 else 0)
            else:
                self.combo_lock.setCurrentIndex(0)
            self._updating_lock_combo = False
        self.btn_unlock.setEnabled(analysis.locked_track_id is not None)

    def _update_panels(self, analysis: FrameAnalysis) -> None:
        self._refresh_lock_combo(analysis)
        pf = analysis.get_primary_face()

        if pf is not None:
            tr = pf.track
            spec = EXPRESSION_CLASSES[pf.top_idx]
            if tr.is_predicted:
                self.lbl_track_state.setText(f"ID#{tr.track_id} · 遮挡预测")
                self.lbl_track_state.setStyleSheet("background-color:#451a03;color:#fbbf24;border:1px solid #f59e0b;border-radius:6px;padding:2px 8px;font-size:11px;font-weight:bold;")
            elif tr.is_locked:
                self.lbl_track_state.setText(f"★ ID#{tr.track_id} · 已锁定")
                self.lbl_track_state.setStyleSheet("background-color:#0c4a6e;color:#38bdf8;border:1px solid #38bdf8;border-radius:6px;padding:2px 8px;font-size:11px;font-weight:bold;")
            else:
                self.lbl_track_state.setText(f"ID#{tr.track_id} · 追踪中")
                self.lbl_track_state.setStyleSheet("background-color:#052e16;color:#4ade80;border:1px solid #22c55e;border-radius:6px;padding:2px 8px;font-size:11px;font-weight:bold;")

            self.lbl_track_metrics.setText(
                f"活跃人脸: {len(analysis.faces)}  |  累计轨迹: {analysis.total_tracks_seen}  |  停留: {tr.dwell_sec:.1f}s  |  移速: {tr.speed_px_s:.0f} px/s"
            )
            self.lbl_head_pose.setText(
                f"3D 头部姿态  偏航 Yaw: {tr.yaw:+.1f}°  |  俯仰 Pitch: {tr.pitch:+.1f}°  |  滚转 Roll: {tr.roll:+.1f}°"
            )

            self.lbl_expr_hero.setText(f"{spec.emoji} {spec.zh}")
            self.lbl_expr_sub.setText(f"ID#{tr.track_id} · {spec.en}  |  {spec.valence}  |  {pf.confidence*100:.1f}%")
            self.bar_expr_conf.setValue(int(pf.confidence * 100))
            self.lbl_face_roi.setPixmap(_bgr_to_pixmap(pf.cam_overlay_bgr, 184, 130, keep_aspect=True))
            order = np.argsort(-pf.probs)
            self.expr_bars.set_data(
                [(f"{EXPRESSION_CLASSES[i].emoji} {EXPRESSION_CLASSES[i].zh}", float(pf.probs[i]), EXPRESSION_CLASSES[i].color_hex) for i in order]
            )
        else:
            self.lbl_track_state.setText("待机")
            self.lbl_track_state.setStyleSheet("background-color:#1e293b;color:#94a3b8;border:1px solid #334155;border-radius:6px;padding:2px 8px;font-size:11px;font-weight:bold;")
            self.lbl_track_metrics.setText(f"活跃人脸: 0  |  累计轨迹: {analysis.total_tracks_seen}  |  停留: --  |  移速: --")
            self.lbl_head_pose.setText("3D 头部姿态  偏航 Yaw: --  |  俯仰 Pitch: --  |  滚转 Roll: --")
            self.lbl_expr_hero.setText("😐 未检测到人脸")
            self.lbl_expr_sub.setText("置信度: --  |  效价: --")
            self.bar_expr_conf.setValue(0)
            self.lbl_face_roi.clear()
            self.lbl_face_roi.setText("人脸热力图")
            self.expr_bars.set_data([])

        # Hand panels
        if analysis.hands:
            h0 = analysis.hands[0]
            spec = GESTURE_CLASSES[h0.top_idx]
            hand_zh = "右手" if h0.detection.handedness.lower().startswith("r") else "左手"
            self.lbl_gest_hero.setText(f"{spec.emoji} {spec.zh}")
            self.lbl_gest_sub.setText(f"{hand_zh} · {spec.en}  |  {h0.confidence*100:.1f}%")
            self.bar_gest_conf.setValue(int(h0.confidence * 100))
            self.lbl_hand_roi.setPixmap(_bgr_to_pixmap(h0.cam_overlay_bgr, 184, 130, keep_aspect=True))
            cnn_top = int(np.argmax(h0.cnn_probs))
            lm_top = int(np.argmax(h0.landmark_probs))
            self.lbl_fusion_info.setText(
                f"融合诊断 · CNN: {GESTURE_CLASSES[cnn_top].zh}({h0.cnn_probs[cnn_top]*100:.0f}%)  "
                f"MLP: {GESTURE_CLASSES[lm_top].zh}({h0.landmark_probs[lm_top]*100:.0f}%)"
            )
            order = np.argsort(-h0.probs)[:8]
            self.gest_bars.set_data(
                [(f"{GESTURE_CLASSES[i].emoji} {GESTURE_CLASSES[i].zh}", float(h0.probs[i]), GESTURE_CLASSES[i].color_hex) for i in order]
            )
        else:
            self.lbl_gest_hero.setText("🤚 未检测到手部")
            self.lbl_gest_sub.setText("置信度: --")
            self.bar_gest_conf.setValue(0)
            self.lbl_hand_roi.clear()
            self.lbl_hand_roi.setText("手势热力图")
            self.lbl_fusion_info.setText("融合诊断: 等待检测手部目标...")
            self.gest_bars.set_data([])

        self.bar_hold.setValue(int(analysis.hold_state.progress * 100))

        # Trends & stats
        tl = list(self.engine.timeline)
        self.timeline_chart.set_history([x["expr_conf"] for x in tl], [x["gest_conf"] for x in tl])
        dom_e = self.engine.expr_counts.most_common(1)
        dom_g = self.engine.gesture_counts.most_common(1)
        e_txt = next((c.zh for c in EXPRESSION_CLASSES if c.key == dom_e[0][0]), "--") if dom_e else "--"
        g_txt = next((c.zh for c in GESTURE_CLASSES if c.key == dom_g[0][0]), "--") if dom_g else "--"
        self.lbl_session_stats.setText(
            f"已分析帧数: {self.engine.total_frames}\n"
            f"累计追踪人脸 ID 数: {analysis.total_tracks_seen}\n"
            f"主导表情: {e_txt}\n"
            f"主导手势: {g_txt}\n"
            f"已触发指令事件: {len(self.engine.events)} 次"
        )
        if self.engine.events:
            recent = self.engine.events[-6:][::-1]
            self.lbl_event_log.setText("\n".join(f"[{ev['timestamp']}] {ev['gesture']} → {ev['action']} ({ev['confidence']*100:.0f}%)" for ev in recent))

    def _save_snapshot(self) -> None:
        img = self.video_canvas.render_snapshot_qimage()
        if img is None:
            self._show_toast("当前没有可抓拍的画面", 1500)
            return
        SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = SNAPSHOTS_DIR / f"snapshot_{ts}.png"
        if img.save(str(out)):
            self._show_toast(f"📸 高清矢量截图已保存: {out.name}", 2500)
        else:
            self._show_toast(f"截图保存失败: {out.name}", 2500)

    def _export_report(self) -> None:
        jp, _cp = self.engine.export_session_report()
        self._show_toast(f"📄 报告已导出至 outputs/reports/{jp.name}", 3000)

    def _reset_session_stats(self) -> None:
        self.engine.expr_counts.clear()
        self.engine.gesture_counts.clear()
        self.engine.events.clear()
        self.engine.timeline.clear()
        self.engine.total_frames = 0
        self.engine.session_start = time.time()
        self.lbl_event_log.setText("暂无触发记录")
        self._show_toast("统计数据已重置", 1500)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._stop_stream()
        self.engine.close()
        super().closeEvent(event)
