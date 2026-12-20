# gui/theme.py
from pathlib import Path
from PySide6.QtCore import Qt, QSettings
from PySide6.QtWidgets import QApplication

THEMES = {
    "light": {
        "header_bg": "#0f3e35", "tab_text": "#c4d9d3", "tab_hover": "#1b5144",
        "tab_accent": "#93e8c1", "pane_bg": "#f0f5f3", "text": "#173a33",
        "card_bg": "#ffffff", "card_border": "#d8e5e0", "title": "#12392e",
        "divider": "#e3ebe8", "muted": "#526e66", "coverage": "#a1480a",
        "error": "#a0342e", "input_bg": "#ffffff", "input_border": "#c8d9d3",
        "btn_text": "#176856", "btn_hover_bg": "#f0faf6", "btn_hover_border": "#60a995",
        "btn_pressed_bg": "#d3efe5", "primary_bg": "#13745c", "primary_hover": "#0e604c",
        "primary_pressed": "#094438", "danger_text": "#a73430", "danger_border": "#ead1d0",
        "danger_hover_bg": "#fff3f1", "disabled_text": "#778d86", "disabled_bg": "#edf2f0",
        "disabled_border": "#dce5e2", "focus_border": "#309f7d", "selection_bg": "#d9f3e8",
        "selection_text": "#114f40", "table_border": "#e0eae6", "row_border": "#edf2f0",
        "header_sec_bg": "#eef5f2", "header_sec_text": "#426057", "tooltip_bg": "#173a33",
        "tooltip_text": "#ffffff", "chevron": "chevron.svg",
        # Non-QSS colors (common.py, preview.py, results.py)
        "icon_default": "#176856", "icon_primary": "#ffffff", "icon_danger": "#ae3c37",
        "canvas_empty_bg": "#143732", "canvas_bg": "#102724",
        "canvas_rings": "#225047", "canvas_icon": "#89e3bc",
        "chart_bg": "#ffffff", "chart_grid": "#e2ece9", "chart_ticks": "#536e69",
        "chart_bar": "#168366", "chart_axis": "#c5d6d1",
    },
    "dark": {
        "header_bg": "#0b1f1b", "tab_text": "#9ab8b0", "tab_hover": "#15352e",
        "tab_accent": "#5eead4", "pane_bg": "#0f1715", "text": "#e2f0ec",
        "card_bg": "#162220", "card_border": "#263b36", "title": "#ecfaf5",
        "divider": "#263b36", "muted": "#8fa9a2", "coverage": "#f59e0b",
        "error": "#f87171", "input_bg": "#1c2b28", "input_border": "#2f4742",
        "btn_text": "#7ee0c3", "btn_hover_bg": "#213631", "btn_hover_border": "#489983",
        "btn_pressed_bg": "#28443d", "primary_bg": "#147d64", "primary_hover": "#199476",
        "primary_pressed": "#0f634f", "danger_text": "#f87171", "danger_border": "#5c2b29",
        "danger_hover_bg": "#361c1c", "disabled_text": "#5e756f", "disabled_bg": "#1a2624",
        "disabled_border": "#243531", "focus_border": "#34d399", "selection_bg": "#1d453b",
        "selection_text": "#d9f7ed", "table_border": "#263b36", "row_border": "#20322e",
        "header_sec_bg": "#1b2b28", "header_sec_text": "#a6c2ba", "tooltip_bg": "#243a35",
        "tooltip_text": "#f0faf7", "chevron": "chevron_dark.svg",
        # Non-QSS colors
        "icon_default": "#7ee0c3", "icon_primary": "#ffffff", "icon_danger": "#f87171",
        "canvas_empty_bg": "#111c1a", "canvas_bg": "#0b1211",
        "canvas_rings": "#1e3631", "canvas_icon": "#5eead4",
        "chart_bg": "#162220", "chart_grid": "#243834", "chart_ticks": "#9ab5ae",
        "chart_bar": "#2dd4a8", "chart_axis": "#35524b",
    },
}

_current = "light"

def current_theme() -> dict:
    return THEMES[_current]

def current_mode() -> str:
    return _current

def saved_mode() -> str:
    return QSettings("HyperviewSoil", "HyperviewSoil").value("theme", "light")


def apply_theme(mode: str, *, remember=True):
    global _current
    _current = mode if mode in THEMES else "light"
    palette = THEMES[_current]
    gui_dir = Path(__file__).parent

    qss = (gui_dir / "style.qss").read_text(encoding="utf-8")
    qss = qss.replace("@assets", gui_dir.as_posix())
    for key, value in palette.items():
        qss = qss.replace(f"{{{{{key}}}}}", value)

    app = QApplication.instance()
    app.setStyleSheet(qss)

    # Optional (Qt 6.8+): makes native Windows titlebar, QMessageBox & QFileDialog match
    if hasattr(app.styleHints(), "setColorScheme"):
        scheme = Qt.ColorScheme.Dark if _current == "dark" else Qt.ColorScheme.Light
        app.styleHints().setColorScheme(scheme)

    # Refresh all live non-QSS widgets (button icons, ImageCanvas, Results charts)
    for widget in app.allWidgets():
        if hasattr(widget, "apply_theme"):
            widget.apply_theme(palette)

    if remember:
        QSettings("HyperviewSoil", "HyperviewSoil").setValue("theme", _current)