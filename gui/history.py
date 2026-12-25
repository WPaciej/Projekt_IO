from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHeaderView, QTableWidgetItem, QVBoxLayout, QWidget

from gui.common import button, card, confirm_delete, label, local_time, report_error, table
from gui.pipelines import summarize
from gui.results import Results
from storage.database import DatabaseError


class History(QWidget):
    deleted = Signal(int)

    def __init__(self, database):
        super().__init__()
        self.database = database
        self.records = []
        self.remove = button("Delete", "delete", "danger")
        self.remove.clicked.connect(self.delete_selected)
        refresh = button("Refresh", "refresh")
        refresh.clicked.connect(self.refresh)
        frame, layout = card("Analysis history", refresh, self.remove)
        outer = QVBoxLayout(self)
        outer.setSpacing(16)
        outer.addWidget(frame, 2)
        self.listing = table(["Date and time", "Source image", "Algorithm", "Preprocessing steps"])
        self.listing.setColumnWidth(0, 186)
        self.listing.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.listing.setColumnWidth(2, 188)
        self.listing.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.listing.currentCellChanged.connect(self.show_selected)
        layout.addWidget(self.listing)
        self.empty = label("No saved analyses. Run an analysis to see it here.", "muted")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.empty, 1)
        self.details = Results()
        outer.addWidget(self.details, 3)

    def refresh(self):
        try:
            self.records = self.database.list_analysis_results()
        except (DatabaseError, ValueError):
            report_error(self, "History unavailable", "Could not read the saved analyses.")
            return
        self.listing.setRowCount(len(self.records))
        self.listing.setVisible(bool(self.records))
        self.empty.setVisible(not self.records)
        self.details.setVisible(bool(self.records))
        for row, record in enumerate(self.records):
            columns = (local_time(record.created_at), record.image_name,
                       record.algorithm_name, summarize(record.pipeline_steps))
            for col, value in enumerate(columns):
                item = QTableWidgetItem(value)
                item.setToolTip(value)
                self.listing.setItem(row, col, item)
        if self.records:
            self.listing.setCurrentCell(0, 0)
        self.show_selected()

    def show_selected(self):
        row = self.listing.currentRow()
        record = self.records[row] if 0 <= row < len(self.records) else None
        self.remove.setEnabled(record is not None)
        caption = f"{record.image_name}   /   {record.algorithm_name}" if record else ""
        self.details.display(record, caption)

    def delete_selected(self):
        result = self.details.result
        if not result or not confirm_delete(
            self, f"Delete the analysis of “{result.image_name}” from {local_time(result.created_at)}?"
        ):
            return
        try:
            self.database.delete_analysis_result(result.id)
            self.deleted.emit(result.id)
            self.refresh()
        except DatabaseError:
            report_error(self, "Delete failed", "Check database access and try again.")