"""Modern dark studio QSS stylesheet and icon helpers for STTTS."""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QLinearGradient, QPainter, QPen, QPixmap

DARK_QSS = """
* {
    font-family: "Segoe UI", "Microsoft YaHei UI", "Meiryo UI", sans-serif;
    font-size: 13px;
}

QMainWindow, QWidget {
    background-color: #13161c;
    color: #e2e8f0;
}

QSplitter::handle {
    background-color: #232836;
    width: 2px;
    height: 2px;
}

QFrame#TopBar {
    background-color: #191d26;
    border-bottom: 1px solid #262c3a;
}

QFrame#Card {
    background-color: #191d26;
    border: 1px solid #262c3a;
    border-radius: 10px;
}

QGroupBox {
    background-color: #191d26;
    border: 1px solid #262c3a;
    border-radius: 9px;
    margin-top: 14px;
    padding: 12px 10px 10px 10px;
    font-weight: 600;
    color: #94a3b8;
}

QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
    color: #cbd5e1;
}

QTabWidget::pane {
    border: 1px solid #262c3a;
    border-radius: 8px;
    background-color: #151921;
    top: -1px;
}

QTabBar::tab {
    background-color: #191d26;
    color: #94a3b8;
    border: 1px solid #262c3a;
    border-bottom: none;
    border-top-left-radius: 7px;
    border-top-right-radius: 7px;
    padding: 7px 14px;
    margin-right: 3px;
    font-weight: 600;
}

QTabBar::tab:selected {
    background-color: #232938;
    color: #f8fafc;
    border-color: #3b82f6;
}

QTabBar::tab:hover:!selected {
    background-color: #1e2330;
    color: #e2e8f0;
}

QLabel {
    background-color: transparent;
    color: #cbd5e1;
}

QLabel#Muted {
    color: #7c8aa0;
    font-size: 12px;
}

QLabel#SectionTitle {
    color: #f1f5f9;
    font-size: 14px;
    font-weight: 700;
}

QLabel#Telemetry {
    background-color: #11141a;
    border: 1px solid #262c3a;
    border-radius: 6px;
    padding: 4px 10px;
    color: #93c5fd;
    font-family: "Cascadia Mono", "Consolas", monospace;
    font-size: 12px;
}

QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #101319;
    color: #f1f5f9;
    border: 1px solid #2b3245;
    border-radius: 6px;
    padding: 5px 8px;
    min-height: 22px;
    selection-background-color: #2563eb;
}

QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border: 1px solid #3b82f6;
}

QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {
    background-color: #151820;
    color: #5b667a;
}

QComboBox::drop-down {
    border: none;
    width: 22px;
}

QComboBox QAbstractItemView {
    background-color: #191d26;
    color: #f1f5f9;
    border: 1px solid #334155;
    selection-background-color: #2563eb;
    outline: 0;
}

QPushButton {
    background-color: #232a38;
    color: #e2e8f0;
    border: 1px solid #333d52;
    border-radius: 7px;
    padding: 6px 13px;
    font-weight: 600;
}

QPushButton:hover {
    background-color: #2d3648;
    border-color: #475569;
}

QPushButton:pressed {
    background-color: #1c222e;
}

QPushButton:disabled {
    background-color: #171b24;
    color: #525e73;
    border-color: #222735;
}

QPushButton#PrimaryBtn {
    background-color: #2563eb;
    color: #ffffff;
    border: 1px solid #3b82f6;
}

QPushButton#PrimaryBtn:hover {
    background-color: #1d4ed8;
}

QPushButton#SuccessBtn {
    background-color: #15803d;
    color: #ffffff;
    border: 1px solid #22c55e;
}

QPushButton#SuccessBtn:hover {
    background-color: #166534;
}

QPushButton#DangerBtn {
    background-color: #b91c1c;
    color: #ffffff;
    border: 1px solid #ef4444;
}

QPushButton#DangerBtn:hover {
    background-color: #991b1b;
}

QPushButton#KeyBtn {
    background-color: #101319;
    border: 1px solid #3b82f6;
    color: #93c5fd;
    font-family: "Cascadia Mono", "Consolas", monospace;
    min-width: 90px;
}

QPushButton#KeyBtn[capturing="true"] {
    background-color: #7c2d12;
    border-color: #f97316;
    color: #ffedd5;
}

QCheckBox, QRadioButton {
    spacing: 7px;
    color: #e2e8f0;
    background-color: transparent;
}

QCheckBox::indicator, QRadioButton::indicator {
    width: 16px;
    height: 16px;
}

QSlider::groove:horizontal {
    height: 5px;
    background: #262c3a;
    border-radius: 3px;
}

QSlider::sub-page:horizontal {
    background: #3b82f6;
    border-radius: 3px;
}

QSlider::handle:horizontal {
    background: #f8fafc;
    border: 2px solid #3b82f6;
    width: 14px;
    height: 14px;
    margin: -6px 0;
    border-radius: 8px;
}

QPlainTextEdit {
    background-color: #0e1116;
    color: #cbd5e1;
    border: 1px solid #222735;
    border-radius: 7px;
    font-family: "Cascadia Mono", "Consolas", monospace;
    font-size: 12px;
    padding: 6px;
}

QListWidget {
    background-color: #0e1116;
    border: 1px solid #222735;
    border-radius: 8px;
    padding: 4px;
    outline: 0;
}

QListWidget::item {
    background-color: #161b24;
    border: 1px solid #232a38;
    border-radius: 7px;
    margin: 3px 2px;
    padding: 4px;
}

QListWidget::item:selected {
    background-color: #1d283d;
    border-color: #3b82f6;
}

QScrollArea {
    border: none;
    background-color: transparent;
}

QScrollBar:vertical {
    background: #13161c;
    width: 9px;
    margin: 0;
}

QScrollBar::handle:vertical {
    background: #2f384d;
    min-height: 24px;
    border-radius: 4px;
}

QScrollBar::handle:vertical:hover {
    background: #475569;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
"""


def build_app_icon() -> QIcon:
    """Create a crisp vector-drawn application/tray icon without external assets."""
    size = 64
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)

    grad = QLinearGradient(0, 0, size, size)
    grad.setColorAt(0.0, QColor("#2563eb"))
    grad.setColorAt(1.0, QColor("#7c3aed"))
    p.setBrush(grad)
    p.setPen(Qt.PenStyle.NoPen)
    p.drawRoundedRect(QRectF(4, 4, 56, 56), 14, 14)

    # Draw stylized waveform bars
    p.setPen(QPen(QColor("#ffffff"), 5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    bars = [(18, 26, 38), (27, 17, 47), (37, 22, 42), (46, 28, 36)]
    for x, y1, y2 in bars:
        p.drawLine(x, y1, x, y2)

    p.end()
    return QIcon(pm)
