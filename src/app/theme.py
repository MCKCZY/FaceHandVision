"""Modern dark-studio QSS theme for FaceHandVision Studio."""

DARK_STUDIO_QSS = """
QMainWindow, QWidget {
    background-color: #0b1120;
    color: #e2e8f0;
    font-size: 13px;
}

QFrame#ToolbarFrame {
    background-color: #111827;
    border: 1px solid #1f2937;
    border-radius: 12px;
}

QFrame#PanelCard {
    background-color: #131c31;
    border: 1px solid #243047;
    border-radius: 12px;
}

QFrame#HeroCard {
    background-color: #17223a;
    border: 1px solid #2f4263;
    border-radius: 12px;
}

QLabel#VideoSurface {
    background-color: #050914;
    border: 1px solid #243047;
    border-radius: 12px;
}

QLabel#SectionTitle {
    color: #93c5fd;
    font-size: 12px;
    font-weight: bold;
    letter-spacing: 0.5px;
}

QLabel#HeroTitle {
    color: #f8fafc;
    font-size: 19px;
    font-weight: bold;
}

QLabel#HeroSub {
    color: #94a3b8;
    font-size: 12px;
}

QLabel#StatusBadge {
    background-color: #1e293b;
    color: #38bdf8;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 4px 10px;
    font-size: 12px;
}

QLabel#ToastBanner {
    background-color: rgba(16, 185, 129, 220);
    color: #052e16;
    font-weight: bold;
    border-radius: 8px;
    padding: 6px 14px;
    font-size: 13px;
}

QPushButton {
    background-color: #1e293b;
    color: #e2e8f0;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 6px 13px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #2c3c56;
    border-color: #38bdf8;
}
QPushButton:pressed {
    background-color: #0f172a;
}
QPushButton:checked {
    background-color: #0369a1;
    color: #f8fafc;
    border: 1px solid #38bdf8;
    font-weight: bold;
}
QPushButton#PrimaryBtn {
    background-color: #0284c7;
    color: #f8fafc;
    border: 1px solid #38bdf8;
    font-weight: bold;
}
QPushButton#PrimaryBtn:hover {
    background-color: #0369a1;
}
QPushButton#DangerBtn {
    background-color: #991b1b;
    color: #fef2f2;
    border: 1px solid #ef4444;
    font-weight: bold;
}
QPushButton#DangerBtn:hover {
    background-color: #7f1d1d;
}

QComboBox {
    background-color: #1e293b;
    color: #f1f5f9;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 5px 10px;
    min-width: 110px;
}
QComboBox::drop-down {
    border: none;
    width: 22px;
}
QComboBox QAbstractItemView {
    background-color: #1e293b;
    color: #f1f5f9;
    selection-background-color: #0284c7;
    border: 1px solid #334155;
}

QTabWidget::pane {
    border: 1px solid #243047;
    border-radius: 12px;
    background-color: #111827;
    top: -1px;
}
QTabBar::tab {
    background-color: #0f172a;
    color: #94a3b8;
    border: 1px solid #1f2937;
    border-bottom: none;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    padding: 7px 14px;
    margin-right: 3px;
    font-weight: 500;
}
QTabBar::tab:selected {
    background-color: #111827;
    color: #38bdf8;
    border-color: #243047;
    font-weight: bold;
}
QTabBar::tab:hover {
    color: #f8fafc;
}

QProgressBar {
    background-color: #0f172a;
    border: 1px solid #334155;
    border-radius: 5px;
    height: 10px;
    text-align: center;
    color: transparent;
}
QProgressBar::chunk {
    background-color: #38bdf8;
    border-radius: 4px;
}

QCheckBox {
    spacing: 8px;
    color: #e2e8f0;
    padding: 3px 0px;
}
QCheckBox::indicator {
    width: 17px;
    height: 17px;
    border-radius: 4px;
    border: 1px solid #475569;
    background-color: #0f172a;
}
QCheckBox::indicator:checked {
    background-color: #0284c7;
    border-color: #38bdf8;
}

QSlider::groove:horizontal {
    height: 6px;
    background: #1e293b;
    border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background: #0284c7;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #38bdf8;
    border: 2px solid #0b1120;
    width: 16px;
    height: 16px;
    margin: -5px 0;
    border-radius: 8px;
}

QScrollArea {
    border: none;
    background: transparent;
}
QScrollBar:vertical {
    background: #0f172a;
    width: 8px;
    border-radius: 4px;
}
QScrollBar::handle:vertical {
    background: #334155;
    border-radius: 4px;
    min-height: 24px;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
"""
