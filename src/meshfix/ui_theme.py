from __future__ import annotations

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPalette, QPen, QPixmap

BACKGROUND = "#2b2b2b"
SURFACE = "#262626"
SURFACE_ALT = "#232323"
BORDER = "#3c3c3c"
TEXT = "#e8edf2"
TEXT_MUTED = "#9aa4ad"
TEXT_DIM = "#6b7785"
ACCENT = "#1976d2"
ACCENT_HOVER = "#1e88e5"
ACCENT_PRESSED = "#0d47a1"
GREEN = "#2e7d32"
GREEN_HOVER = "#388e3c"
GREEN_PRESSED = "#1b5e20"
ORANGE = "#ffb74d"
WARNING = "#b45309"
DISABLED_BG = "#353535"
DISABLED_TEXT = "#8a8a8a"

BUTTON_RADIUS = 6
CARD_RADIUS = 8
INPUT_RADIUS = 6
ARROW_SIZE = 36
ARROW_RADIUS = ARROW_SIZE // 2


def chevron_icon(direction: str, color: str = TEXT, size: int = 20) -> QIcon:
    side = size * 2
    pm = QPixmap(side, side)
    pm.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    pen = QPen(QColor(color), 3.6)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    path = QPainterPath()
    if direction == "back":
        path.moveTo(QPointF(side * 0.62, side * 0.26))
        path.lineTo(QPointF(side * 0.36, side * 0.5))
        path.lineTo(QPointF(side * 0.62, side * 0.74))
    else:
        path.moveTo(QPointF(side * 0.38, side * 0.26))
        path.lineTo(QPointF(side * 0.64, side * 0.5))
        path.lineTo(QPointF(side * 0.38, side * 0.74))
    painter.drawPath(path)
    painter.end()
    return QIcon(pm)


def apply(app) -> None:
    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(BACKGROUND))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(TEXT))
    palette.setColor(QPalette.ColorRole.Base, QColor(SURFACE_ALT))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(SURFACE))
    palette.setColor(QPalette.ColorRole.Text, QColor(TEXT))
    palette.setColor(QPalette.ColorRole.Button, QColor("#3a3a3a"))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(TEXT))
    palette.setColor(QPalette.ColorRole.Highlight, QColor("#2c4a6b"))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor("#1f1f1f"))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor(TEXT))
    palette.setColor(QPalette.ColorRole.PlaceholderText, QColor(TEXT_DIM))
    palette.setColor(QPalette.ColorRole.Link, QColor(ACCENT_HOVER))
    app.setPalette(palette)


def stylesheet(check_icon: str = "") -> str:
    return f"""
QWidget {{ background: {BACKGROUND}; color: {TEXT}; }}
QLabel {{ background: transparent; }}
QLabel[hint="true"] {{ color: {TEXT_MUTED}; font-size: 11px; }}
QLabel[warn="true"] {{ color: {ORANGE}; font-size: 11px; font-weight: 600; }}
QLabel[statuswarn="true"] {{ color: {ORANGE}; font-weight: 600; padding: 0 6px; }}
QLabel#panel_title {{ font-size: 20px; font-weight: 700; }}
QLabel#file_label {{ color: #b8c2cc; }}
QLabel#history_label {{ color: {TEXT_MUTED}; }}
QLabel#preview_label {{ color: #d7e0e8; }}
QLabel#busy_spin {{ font-size: 18px; }}
QLabel#empty_hint {{ color: {TEXT_DIM}; font-size: 15px; background: transparent; }}
QPushButton {{
    background: #3a3a3a; color: {TEXT}; border: 1px solid {BORDER};
    border-radius: {BUTTON_RADIUS}px; padding: 5px 10px;
}}
QPushButton:hover {{ background: #454545; border-color: #4d4d4d; }}
QPushButton:pressed {{ background: {ACCENT_PRESSED}; border-color: {ACCENT_PRESSED}; color: white; }}
QPushButton:checked {{ background: {ACCENT}; border-color: {ACCENT_PRESSED}; color: white; }}
QPushButton:checked:hover {{ background: {ACCENT_HOVER}; }}
QPushButton:disabled {{ background: {DISABLED_BG}; color: {DISABLED_TEXT}; border-color: #3a3a3a; }}
QPushButton:checked:disabled, QPushButton:pressed:disabled {{ background: #555555; color: #cfcfcf; }}
QPushButton#repair_btn {{
    background: {GREEN}; color: white; font-size: 16px; font-weight: 700;
    border: 1px solid {GREEN_PRESSED}; border-radius: {CARD_RADIUS}px;
}}
QPushButton#repair_btn:hover {{ background: {GREEN_HOVER}; }}
QPushButton#repair_btn:pressed {{ background: {GREEN_PRESSED}; }}
QPushButton#repair_btn:disabled {{ background: #4a4a4a; color: #9a9a9a; border-color: #444444; }}
QPushButton#save_btn {{
    background: {ACCENT}; color: white; font-weight: 700; border: 1px solid {ACCENT_PRESSED};
}}
QPushButton#save_btn:hover {{ background: {ACCENT_HOVER}; }}
QPushButton#save_btn:pressed {{ background: {ACCENT_PRESSED}; }}
QPushButton#save_btn:disabled {{ background: #4a4a4a; color: #9a9a9a; border-color: #444444; }}
QPushButton#history_arrow {{
    background: #353535; border: 1px solid {BORDER}; border-radius: {ARROW_RADIUS}px;
    padding: 0;
}}
QPushButton#history_arrow:hover {{ background: #454545; }}
QPushButton#history_arrow:pressed {{ background: {ACCENT_PRESSED}; }}
QPushButton#history_arrow:disabled {{ background: #2f2f2f; border-color: #333333; }}
QPushButton#section_header, QPushButton#flat_toggle {{
    text-align: left; font-weight: 600; color: {TEXT_MUTED}; background: transparent;
    border: none; border-radius: 0; padding: 2px 0;
}}
QPushButton#section_header:hover, QPushButton#flat_toggle:hover {{ color: #cccccc; }}
QPushButton#section_header:pressed, QPushButton#flat_toggle:pressed {{ background: transparent; color: white; }}
QPushButton#section_header:checked, QPushButton#flat_toggle:checked {{
    background: transparent; color: #cccccc; border: none;
}}
QPushButton#section_header:checked:hover, QPushButton#flat_toggle:checked:hover {{ background: transparent; color: white; }}
QFrame#topbar {{ background: {SURFACE}; border-bottom: 1px solid {BORDER}; }}
QFrame#busybar {{ background: {BACKGROUND}; border-bottom: 1px solid {BORDER}; }}
QFrame#aipanel {{ background: {SURFACE_ALT}; border-top: 1px solid {BORDER}; }}
QFrame#toolstrip {{ background: {SURFACE}; border-right: 1px solid {BORDER}; }}
QFrame#comparebar {{ background: #1f2a36; border-bottom: 1px solid {BORDER}; }}
QFrame#reportpanel {{ background: #f7f9fb; border: 1px solid #c9d3dd; border-radius: {CARD_RADIUS}px; }}
QFrame#reportpanel QLabel {{ background: transparent; color: #1f2933; padding: 4px; }}
QFrame#reportpanel QPushButton {{ background: #e3e9f0; color: #1f2933; border: 1px solid #c9d3dd; }}
QFrame#reportpanel QPushButton:hover {{ background: #d3dce6; }}
QTabWidget::pane {{ border: none; }}
QTabBar::tab {{
    padding: 6px 10px; background: transparent; color: #999999;
    border: none; border-bottom: 2px solid transparent;
}}
QTabBar::tab:selected {{ color: white; border-bottom: 2px solid {ACCENT}; }}
QTabBar::tab:hover {{ color: #dddddd; }}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit {{
    background: {SURFACE_ALT}; color: {TEXT}; border: 1px solid {BORDER};
    border-radius: {INPUT_RADIUS}px; padding: 3px 6px; selection-background-color: #2c4a6b;
}}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus {{
    border-color: {ACCENT};
}}
QComboBox QAbstractItemView {{
    background: {SURFACE_ALT}; color: {TEXT}; border: 1px solid {BORDER};
    selection-background-color: #2c4a6b;
}}
QListWidget, QTreeWidget {{
    background: {SURFACE_ALT}; border: 1px solid {BORDER};
    border-radius: {CARD_RADIUS}px; padding: 4px;
}}
QListWidget::item, QTreeWidget::item {{ padding: 4px 6px; border-radius: 4px; }}
QListWidget::item:selected, QTreeWidget::item:selected {{ background: #2c4a6b; }}
QGroupBox {{
    border: 1px solid {BORDER}; border-radius: {CARD_RADIUS}px;
    margin-top: 8px; padding-top: 8px;
}}
QGroupBox::title {{
    subcontrol-origin: margin; left: 8px; padding: 0 4px; color: {TEXT_MUTED};
}}
QProgressBar {{ background: #1f1f1f; border: 1px solid {BORDER}; border-radius: 4px; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 3px; }}
QScrollArea {{ border: none; background: transparent; }}
QSplitter::handle {{ background: {BORDER}; }}
QStatusBar {{ background: {SURFACE}; border-top: 1px solid {BORDER}; }}
QStatusBar QLabel {{ color: {TEXT_MUTED}; }}
QStatusBar::item {{ border: none; }}
QToolTip {{ background: #1f1f1f; color: {TEXT}; border: 1px solid {BORDER}; padding: 4px; }}
QMenu {{ background: {SURFACE_ALT}; border: 1px solid {BORDER}; border-radius: 6px; padding: 4px; }}
QMenu::item {{ padding: 5px 18px 5px 10px; border-radius: 4px; }}
QMenu::item:selected {{ background: #2c4a6b; }}
QCheckBox {{ background: transparent; }}
QCheckBox::indicator {{
    width: 14px; height: 14px; border: 1px solid #6b7785;
    border-radius: 4px; background: {BACKGROUND};
}}
QCheckBox::indicator:checked {{
    background: {ACCENT}; border-color: {ACCENT_PRESSED}; image: url("{check_icon}");
}}
QCheckBox::indicator:checked:disabled {{
    background: #607d8b; border-color: #455a64; image: url("{check_icon}");
}}
QCheckBox::indicator:disabled {{ border-color: #555555; background: #333333; }}
QMessageBox {{ background: {BACKGROUND}; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar::handle:vertical {{ background: #4a4a4a; border-radius: 5px; min-height: 24px; }}
QScrollBar::handle:vertical:hover {{ background: #5a5a5a; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 0; }}
QScrollBar::handle:horizontal {{ background: #4a4a4a; border-radius: 5px; min-width: 24px; }}
QScrollBar::handle:horizontal:hover {{ background: #5a5a5a; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}
"""
