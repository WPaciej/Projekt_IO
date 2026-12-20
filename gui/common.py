from datetime import datetime
import logging
from pathlib import Path

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QButtonGroup, QFileDialog, QFrame, QHBoxLayout, QLabel,
    QMessageBox, QPushButton, QTableWidget, QVBoxLayout, QWidget,
)

from gui import theme
from services.analysis_service import AnalysisService


# Line icons share a 24 x 24 view box.
ICONS = {
    "sun": "M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0 M12 1v2 M12 21v2 M1 12h2 M21 12h2 M4 4l1.5 1.5 M18.5 18.5 20 20 M4 20l1.5-1.5 M18.5 5.5 20 4",
    "moon": "M21 13a9 9 0 1 1-10-10 8 8 0 0 0 10 10Z",
    "grip": "M9 5v.5 M9 12v.5 M9 19v.5 M15 5v.5 M15 12v.5 M15 19v.5",
    "expand": "M4 10V4h6 M14 4h6v6 M20 14v6h-6 M10 20H4v-6",
    "save": "M4 3h12l4 4v14H4Z M8 3v6h8V3 M8 21v-7h8v7",
    "layers": "M2 7 12 2 22 7 12 12Z M2 12 12 17 22 12 M2 17 12 22 22 17",
    "open": "M3 19V5h7l2 3h8v3 M3 19l3-8h16l-3 8Z",
    "run": "M6 4 20 12 6 20Z",
    "export": "M12 3v12 M6 9l6 6 6-6 M4 15v5h16v-5",
    "refresh": "M20 10a8 8 0 1 0-1 7 M20 4v6h-6",
    "plus": "M12 4v16 M4 12h16",
    "delete": "M4 6h16 M9 6V3h6v3 M6 6l1 15h10l1-15 M10 10v7 M14 10v7",
    "edit": "M4 16 17 3l4 4L8 20l-5 1Z M14 6l4 4",
    "up": "M12 20V4 M5 11l7-7 7 7",
    "down": "M12 4v16 M5 13l7 7 7-7",
    "image": "M3 4h18v16H3Z M3 17l5-5 4 4 4-5 5 6 M8 8h1v1H8Z",
}


def icon(name, color="#176856", size=16):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size * 2}" '
           f'height="{size * 2}" viewBox="0 0 24 24"><path d="{ICONS[name]}" '
           f'fill="none" stroke="{color}" stroke-width="1.8" '
           'stroke-linecap="round" stroke-linejoin="round"/></svg>')
    pixmap = QPixmap()
    pixmap.loadFromData(svg.encode(), "SVG")
    return QIcon(pixmap)

def logo_icon(color="#93e8c1", size=32, badge=None):
    svg = Path(__file__).with_name("logo.svg").read_text(encoding="utf-8")
    svg = svg.replace('width="128" height="128"', f'width="{size * 2}" height="{size * 2}"')
    svg = svg.replace('fill="#93e8c1"', f'fill="{color}"')
    if badge:
        bg = f'<rect x="86" y="80" width="852" height="852" rx="180" fill="{badge}"/>'
        svg = svg.replace(">\n", f">\n  {bg}\n", 1)
    pixmap = QPixmap()
    pixmap.loadFromData(svg.encode("utf-8"), "SVG")
    return QIcon(pixmap)


class ActionButton(QPushButton):
    def __init__(self, text, symbol=None, role=""):
        super().__init__(text)
        self.setObjectName(role)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.symbol = symbol
        self.setIconSize(QSize(17, 17))
        self.apply_theme(theme.current_theme())

    def apply_theme(self, colors):
        if self.symbol:
            key = {"primary": "icon_primary", "danger": "icon_danger"}.get(self.objectName(), "icon_default")
            self.setIcon(icon(self.symbol, colors[key]))


def button(text, symbol=None, role=""):
    return ActionButton(text, symbol, role)


class ThemeSwitch(QWidget):
    def __init__(self):
        super().__init__()
        self.setObjectName("switchArea")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 13, 24, 13)
        frame = QFrame()
        frame.setObjectName("modeSwitch")
        layout.addWidget(frame)
        row = QHBoxLayout(frame)
        row.setContentsMargins(3, 3, 3, 3)
        row.setSpacing(0)
        self.group = QButtonGroup(self)
        for mode in ("light", "dark"):
            control = QPushButton(mode.title())
            control.setObjectName("mode")
            control.setCursor(Qt.CursorShape.PointingHandCursor)
            control.setCheckable(True)
            self.group.addButton(control)
            control.clicked.connect(lambda checked, choice=mode: theme.apply_theme(choice))
            row.addWidget(control)
        self.apply_theme(theme.current_theme())

    def apply_theme(self, colors):
        for control, symbol in zip(self.group.buttons(), ("sun", "moon")):
            selected = control.text().lower() == theme.current_mode()
            control.setChecked(selected)
            control.setIcon(icon(symbol, "#0b342a" if selected else colors["tab_text"]))


def label(text, role=""):
    widget = QLabel(text)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setObjectName(role)
    return widget


def card(title, *actions):
    frame = QFrame()
    frame.setObjectName("card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(20, 18, 20, 20)
    layout.setSpacing(14)
    row = QHBoxLayout()
    row.addWidget(label(title, "title"))
    row.addStretch()
    for action in actions:
        row.addWidget(action)
    layout.addLayout(row)
    return frame, layout


def table(headers):
    widget = QTableWidget(0, len(headers))
    widget.setHorizontalHeaderLabels(headers)
    widget.verticalHeader().hide()
    widget.verticalHeader().setDefaultSectionSize(38)
    widget.horizontalHeader().setDefaultAlignment(
        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
    )
    widget.setShowGrid(False)
    widget.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    widget.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    widget.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    widget.setTextElideMode(Qt.TextElideMode.ElideMiddle)
    return widget


def local_time(timestamp):
    return datetime.fromisoformat(timestamp).astimezone().strftime("%Y-%m-%d  %H:%M:%S")


def report_error(parent, title, message):
    logging.exception(title)
    QMessageBox.warning(parent, title, message)


def confirm_delete(parent, message):
    return QMessageBox.question(
        parent, "Confirm deletion", message,
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        QMessageBox.StandardButton.No,
    ) == QMessageBox.StandardButton.Yes


def export_csv(parent, result):
    if result is None:
        return
    filename = f"{Path(result.image_name).stem}_analysis.csv"
    dialog = QFileDialog(parent, "Export analysis", filename, "CSV files (*.csv)")
    dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
    dialog.setDefaultSuffix("csv")
    files = dialog.selectedFiles() if dialog.exec() else []
    dialog.deleteLater()
    if not files:
        return
    try:
        path = AnalysisService.export_result_to_csv(result, files[0])
    except (OSError, ValueError):
        report_error(parent, "Export failed", "Check the file name and write permissions.")
        return
    QMessageBox.information(parent, "Export complete", f"Saved results to {path}")
