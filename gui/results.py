from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QHBoxLayout, QHeaderView, QSizePolicy,
    QTableWidgetItem, QVBoxLayout, QWidget,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from domain.soil_parameters import SOIL_PARAMETER_LABELS, SOIL_PARAMETER_NAMES
from gui.theme import current_theme
from gui.common import button, card, export_csv, label, table


class Results(QWidget):
    """The live analysis and the history detail view share the same rendering."""

    def __init__(self):
        super().__init__()
        self.result = None
        self.export = button("Export CSV", "export")
        self.export.clicked.connect(lambda: export_csv(self, self.result))
        frame, layout = card("Soil parameters", self.export)
        layout.setContentsMargins(18, 14, 18, 16)
        layout.setSpacing(9)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(frame)

        self.caption = label("", "muted")
        self.caption.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        layout.addWidget(self.caption)
        row = QHBoxLayout()
        row.setSpacing(16)
        self.values = table(["Element", "mg/kg"])
        self.values.setObjectName("values")
        self.values.setWordWrap(False)
        self.values.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.values.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.values.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.values.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.values.setRowCount(len(SOIL_PARAMETER_NAMES))
        self.values.setMinimumSize(221, 202)
        for index, name in enumerate(SOIL_PARAMETER_NAMES):
            element = SOIL_PARAMETER_LABELS[name].split(" (")[0]
            self.values.setItem(index, 0, QTableWidgetItem(f"{name}  {element}"))
        row.addWidget(self.values, 5)

        figure = Figure(figsize=(3, 2), dpi=100)
        self.chart = FigureCanvasQTAgg(figure)
        self.chart.setMinimumSize(205, 202)
        self.chart.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.chart.setAccessibleName("Soil concentration in milligrams per kilogram")
        self.axes = figure.subplots()
        figure.subplots_adjust(left=0.20, right=0.98, bottom=0.14, top=0.91)
        row.addWidget(self.chart, 6)
        layout.addLayout(row, 1)
        self.display(None)

    def display(self, result, caption="Run an analysis to see the concentrations."):
        self.result = result
        self.caption.setText(caption)
        self.caption.setToolTip(caption)
        self.export.setEnabled(result is not None)
        for index, value in enumerate(self.concentrations()):
            text = str(value) if result else "—"
            cell = QTableWidgetItem(text if len(text) <= 11 else f"{value:.8g}")
            cell.setToolTip(text)
            self.values.setItem(index, 1, cell)

        self.apply_theme(current_theme())

    def concentrations(self):
        return self.result.prediction.to_array() if self.result else [0] * len(SOIL_PARAMETER_NAMES)

    def apply_theme(self, colors):
        result = self.result
        values = self.concentrations()
        axes = self.axes
        axes.clear()
        axes.figure.set_facecolor(colors["chart_bg"])
        axes.set_facecolor(colors["chart_bg"])
        axes.spines[:].set_visible(False)
        axes.set_axisbelow(True)
        axes.grid(axis="y", color=colors["chart_grid"], linewidth=0.8)
        axes.tick_params(length=0, pad=6, labelsize=9, colors=colors["chart_ticks"], labelleft=bool(result))
        axes.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
        axes.bar(SOIL_PARAMETER_NAMES, values, width=0.62, color=colors["chart_bar"])
        axes.axhline(0, color=colors["chart_axis"], linewidth=0.9)
        if not result:
            axes.set_ylim(0, 1)
        self.chart.draw_idle()
